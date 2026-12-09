"""Where completions come from: vLLM on a GPU, or a scripted function in tests.

Every request is a system turn and a user turn. Agent episodes and the judge decode greedily; the
improver samples at temperature 1 with a per-request seed, so a loop is reproducible up to vLLM's
batch nondeterminism. Qwen3's thinking mode is off: the playbook is the only reasoning the loop
can change.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

__all__ = ["Backend", "Request", "ScriptedBackend", "VLLMBackend", "chat_messages"]


@dataclass(frozen=True)
class Request:
    """A system turn, earlier (user, assistant, ...) turns in ``history``, then ``user``."""

    system: str
    user: str
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = None
    history: tuple[str, ...] = ()


def chat_messages(r: Request, *, system_role: bool = True) -> list[dict[str, str]]:
    """The chat turns for one request. A model whose template has no system role (Gemma 2) gets
    the system text at the head of the first user turn instead."""
    turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": text}
        for i, text in enumerate(r.history)
    ] + [{"role": "user", "content": r.user}]
    if system_role:
        return [{"role": "system", "content": r.system}, *turns]
    first = turns[0]
    return [{"role": "user", "content": f"{r.system}\n\n{first['content']}"}, *turns[1:]]


class Backend(Protocol):
    def generate(self, requests: Sequence[Request]) -> list[str]: ...


class ScriptedBackend:
    """Answers each request with ``reply(request)``; for tests and dry runs."""

    def __init__(self, reply: Callable[[Request], str]):
        self.reply = reply
        self.calls = 0

    def generate(self, requests: Sequence[Request]) -> list[str]:
        self.calls += len(requests)
        return [self.reply(r) for r in requests]


class VLLMBackend:
    """One model on this process's GPUs, with prefix caching for the shared playbooks."""

    def __init__(
        self,
        model: str,
        *,
        tensor_parallel: int = 1,
        max_model_len: int = 12288,
        gpu_memory_utilization: float = 0.88,
    ):
        from transformers import AutoConfig, AutoTokenizer
        from vllm import LLM

        self.model = model
        # Gemma 2's context is 8192: ask for no more than the model has.
        limit = getattr(AutoConfig.from_pretrained(model), "max_position_embeddings", None)
        if limit:
            max_model_len = min(max_model_len, limit)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.system_role = _template_takes_system(self.tokenizer)
        self.max_model_len = max_model_len
        self.too_long = 0  # requests answered "" because the prompt alone filled the context
        self.llm = LLM(
            model=model,
            tensor_parallel_size=tensor_parallel,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
            seed=0,
        )

    def _prompt_tokens(self, messages: list[dict[str, str]], kwargs: dict) -> int:
        return _count_prompt_tokens(self.tokenizer, messages, kwargs)

    def generate(self, requests: Sequence[Request]) -> list[str]:
        from vllm import SamplingParams

        if not requests:
            return []
        kwargs = {"enable_thinking": False}
        messages = [chat_messages(r, system_role=self.system_role) for r in requests]
        # A prompt that leaves no room to answer (only possible on a short-context model) gets ""
        # rather than failing the whole batch; the reply is capped to the room that is left.
        room = [self.max_model_len - 8 - self._prompt_tokens(m, kwargs) for m in messages]
        fits = [i for i, left in enumerate(room) if left >= 64]
        self.too_long += len(requests) - len(fits)
        params = [
            SamplingParams(
                temperature=requests[i].temperature,
                max_tokens=min(requests[i].max_tokens, room[i]),
                seed=requests[i].seed,
            )
            for i in fits
        ]
        outputs = self.llm.chat(
            [messages[i] for i in fits],
            sampling_params=params,
            use_tqdm=False,
            chat_template_kwargs=kwargs,
        )
        replies = [""] * len(requests)
        for i, o in zip(fits, outputs, strict=True):
            replies[i] = o.outputs[0].text
        return replies


def _count_prompt_tokens(tokenizer, messages: list[dict[str, str]], kwargs: dict) -> int:
    """Tokens in the rendered prompt. Rendering to text first sidesteps ``apply_chat_template``
    returning a dict rather than ids in newer transformers (len() of which is 2)."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _template_takes_system(tokenizer) -> bool:
    try:
        tokenizer.apply_chat_template(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], tokenize=False
        )
    except Exception:  # noqa: BLE001  (templates raise their own error types)
        return False
    return True
