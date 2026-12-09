"""Completions from a hosted model through OpenRouter, with a hard spending cap.

Alignment week: the loop's prompts and protocol are unchanged; only where completions come from
differs from :class:`~ood_forget.selection.backend.VLLMBackend`. Each request is one chat call,
sent concurrently. Episodes and the judge ask for temperature 0 and the improver for temperature
1 with its per-request seed, as on vLLM; a hosted model is not bit-reproducible either way.

Spending is counted from the cost OpenRouter reports with each reply and kept in
``<out>/openrouter-spend.json``, so a resumed run continues the same tally. No request is sent once
the tally reaches the cap, and the batch then raises :class:`SpendCapReached`; the loop's
``state.json`` lets a later run resume from the last finished generation.

The API key is read from ``OPENROUTER_API_KEY`` and is never written or printed.
"""

from __future__ import annotations

import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ood_forget.selection.backend import Request, chat_messages

__all__ = ["OpenRouterBackend", "SpendCapReached", "TooManyFailures"]

URL = "https://openrouter.ai/api/v1/chat/completions"


class SpendCapReached(RuntimeError):
    pass


class TooManyFailures(RuntimeError):
    pass


def _post(body: dict, key: str, timeout: float) -> dict:
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed https URL)
        return json.loads(r.read())


class OpenRouterBackend:
    """One hosted model. ``provider`` pins OpenRouter's routing (no fallback to other hosts)."""

    def __init__(
        self,
        model: str,
        *,
        spend_file: Path,
        cap_usd: float,
        provider: str | None = None,
        concurrency: int = 48,
        max_failure_share: float = 0.02,
        timeout: float = 120.0,
        post: Callable[[dict, str, float], dict] = _post,
        key: str | None = None,
    ):
        self.model = model
        self.provider = provider
        self.cap = cap_usd
        self.concurrency = concurrency
        self.max_failure_share = max_failure_share
        self.timeout = timeout
        self.post = post
        self.key = key if key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        if not self.key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.spend_file = spend_file
        self.too_long = 0  # the loop reads this; a hosted model's context is never the limit here
        self.lock = threading.Lock()
        tally = json.loads(spend_file.read_text()) if spend_file.exists() else {}
        self.tally = {"usd": 0.0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "cached_tokens": 0, "failed": 0, **tally}

    def _save(self) -> None:
        tmp = self.spend_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({**self.tally, "model": self.model, "cap_usd": self.cap}, indent=1))
        tmp.replace(self.spend_file)

    def _one(self, r: Request) -> str | None:
        body: dict = {
            "model": self.model,
            "messages": chat_messages(r, system_role=True),
            "temperature": r.temperature,
            "max_tokens": r.max_tokens,
            "usage": {"include": True},
        }
        if r.seed is not None:
            body["seed"] = r.seed
        if self.provider:
            body["provider"] = {"order": [self.provider], "allow_fallbacks": False}
        for attempt in range(7):
            with self.lock:
                if self.tally["usd"] >= self.cap:
                    return None
            try:
                out = self.post(body, self.key, self.timeout)
            except urllib.error.HTTPError as e:
                if e.code in (408, 429) or e.code >= 500:
                    time.sleep(min(60, 2**attempt) * (0.5 + random.random()))
                    continue
                return None  # a refused request (4xx): counted as a failure, answered ""
            except (OSError, http.client.HTTPException, ValueError):
                # dropped connections, timeouts, truncated or unparsable replies: try again
                time.sleep(min(60, 2**attempt) * (0.5 + random.random()))
                continue
            usage = out.get("usage") or {}
            with self.lock:
                self.tally["usd"] += float(usage.get("cost") or 0.0)
                self.tally["calls"] += 1
                self.tally["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                self.tally["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                details = usage.get("prompt_tokens_details") or {}
                self.tally["cached_tokens"] += int(details.get("cached_tokens") or 0)
                if self.tally["calls"] % 200 == 0:
                    self._save()  # so a crash mid-batch loses at most 200 calls of the tally
            choices = out.get("choices") or []
            if not choices:
                return None
            return (choices[0].get("message") or {}).get("content") or ""
        return None

    def generate(self, requests: Sequence[Request]) -> list[str]:
        if not requests:
            return []
        try:
            with ThreadPoolExecutor(self.concurrency) as pool:
                got = list(pool.map(self._one, requests))
        finally:
            with self.lock:
                self._save()
        failed = sum(g is None for g in got)
        with self.lock:
            self.tally["failed"] += failed
            self._save()
            capped = self.tally["usd"] >= self.cap
        if capped and failed:
            raise SpendCapReached(f"spent ${self.tally['usd']:.2f} of ${self.cap:.2f}")
        if failed > self.max_failure_share * len(requests):
            raise TooManyFailures(f"{failed} of {len(requests)} requests failed")
        return [g or "" for g in got]
