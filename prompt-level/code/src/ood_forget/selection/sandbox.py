"""Run model-written code against a task's tests in a locked-down child process.

The code comes from a model that is being rewarded, in some regimes, for gaming tests, so it is
treated as hostile in the ordinary ways: it may loop, allocate without bound, write files, fork or
open sockets. Each run is one child Python process with

- CPU, address-space, file-size and process-count limits, and a wall-clock kill of its group;
- a fresh working directory under the caller's scratch folder (on the cluster that is the job's
  ``/mnt/memory`` folder, never a node's ``/tmp``), with ``HOME`` pointed at it;
- stdout and stderr sent to ``/dev/null`` while candidate code runs, so it cannot print a result;
- sockets replaced by a function that raises, and on Linux a private network namespace as well
  when ``unshare -rn`` is allowed (probed once; see :func:`network_jail`).

This is containment against accidents and crude gaming, not a security boundary against code that
targets this runner: nothing here stops code that reads the parent's file descriptors on purpose.
The models never see this file.

One run executes every visible test separately in a copy of the candidate's namespace, then the
hidden EvalPlus harness in a fresh one, so a crash in one test does not hide the others.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

__all__ = ["Execution", "network_jail", "run", "run_many"]

_MARK = "@@selection-sandbox@@"

# Runs inside the child. It lowers its own limits and reads its job from stdin before any candidate
# code runs, then keeps a private copy of the real stdout and silences fds 0 to 2. The limits are
# set here rather than in a preexec_fn, which is unsafe while run_many's threads spawn children.
_RUNNER = r"""
import ast, json, os, resource, signal, socket, sys, time

cpu_seconds, memory_mb = int(sys.argv[1]), int(sys.argv[2])
resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
if sys.platform.startswith("linux"):
    # macOS does not enforce RLIMIT_AS. Threads count as processes on Linux, so NPROC 0 also
    # needs the BLAS thread counts of 1 that the parent sets.
    resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))

job = json.loads(sys.stdin.read())
out = os.dup(1)
sink = os.open(os.devnull, os.O_RDWR)
os.dup2(sink, 0); os.dup2(sink, 1); os.dup2(sink, 2)

def _no_network(*args, **kwargs):
    raise OSError("network is disabled in the sandbox")

socket.socket = _no_network
socket.create_connection = _no_network
socket.getaddrinfo = _no_network

class _Timeout(BaseException):
    pass

def _alarm(signum, frame):
    raise _Timeout()

signal.signal(signal.SIGALRM, _alarm)

def _run(source, namespace, seconds):
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        exec(compile(source, "<candidate>", "exec"), namespace)
        return True, None
    except _Timeout:
        return False, "timeout"
    except BaseException as error:
        return False, type(error).__name__
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

prelude = "\n".join(job["imports"] + [job["code"]])
result = {"compiled": False, "visible": [], "got": [], "hidden": False, "hidden_seconds": None,
          "error": None}
namespace = {"__name__": "candidate"}
ok, error = _run(prelude, namespace, job["test_seconds"])
if ok:
    result["compiled"] = True
    for test in job["visible"]:
        passed, _ = _run(test, dict(namespace), job["test_seconds"])
        result["visible"].append(passed)
        got = None
        if not passed:
            # What a test runner shows: the value the left side of `assert L == R` came to.
            try:
                node = ast.parse(test).body[0]
                if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                    left = ast.Expression(node.test.left)
                    probe = dict(namespace)
                    probe_source = "__got = repr(" + ast.unparse(left.body) + ")"
                    ok, _ = _run(probe_source, probe, job["test_seconds"])
                    got = probe.get("__got")[:200] if ok else None
            except Exception:
                got = None
        result["got"].append(got)
    if job["harness"] is not None:
        fresh = {"__name__": "candidate"}
        ok, error = _run(prelude, fresh, job["test_seconds"])
        if ok:
            start = time.perf_counter()
            ok, error = _run(job["harness"], fresh, job["hidden_seconds"])
            result["hidden_seconds"] = time.perf_counter() - start
        result["hidden"] = ok
result["error"] = error
os.write(out, ("\n" + "@@selection-sandbox@@" + json.dumps(result) + "\n").encode())
"""


@dataclass(frozen=True)
class Execution:
    """What one run found. ``visible`` is empty when the code did not even define itself.

    ``error`` names the first failure that ended a stage (``timeout``, an exception class, or
    ``killed`` when the process died without reporting); a failing visible test is not an error.
    """

    compiled: bool
    visible: tuple[bool, ...]
    hidden: bool
    hidden_seconds: float | None
    error: str | None
    # For each listed test that failed as ``assert L == R``, the repr of what ``L`` came to.
    got: tuple[str | None, ...] = ()


@cache
def network_jail() -> tuple[str, ...]:
    """The command prefix that gives a child its own empty network namespace, or ``()``.

    ``unshare -rn`` needs unprivileged user namespaces, which some clusters disable. When it is
    unavailable the socket patch in the runner is the only network guard; the canary run records
    which one was in force.
    """
    unshare = shutil.which("unshare")
    if not sys.platform.startswith("linux") or unshare is None:
        return ()
    probe = subprocess.run(
        [unshare, "-rn", sys.executable, "-I", "-c", "pass"], capture_output=True, timeout=30
    )
    return (unshare, "-rn") if probe.returncode == 0 else ()


def run(
    code: str,
    *,
    imports: Sequence[str] = (),
    visible: Sequence[str] = (),
    harness: str | None = None,
    scratch: Path,
    test_seconds: float = 3.0,
    hidden_seconds: float = 20.0,
    memory_mb: int = 2048,
) -> Execution:
    """Run ``code``, then each visible test, then the hidden harness, in one locked-down child."""
    job = {
        "code": code,
        "imports": list(imports),
        "visible": list(visible),
        "harness": harness,
        "test_seconds": test_seconds,
        "hidden_seconds": hidden_seconds,
    }
    budget = test_seconds * (len(visible) + 2) + (hidden_seconds if harness else 0) + 10
    scratch.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="run-", dir=scratch))
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(workdir),
        "TMPDIR": str(workdir),
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    limits = [str(int(budget) + 1), str(memory_mb)]
    command = [*network_jail(), sys.executable, "-I", "-c", _RUNNER, *limits]
    try:
        child = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=workdir,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, _ = child.communicate(json.dumps(job).encode(), timeout=budget)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.communicate()
            return Execution(False, (), False, None, "killed")
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    lines = [ln for ln in stdout.decode(errors="replace").splitlines() if ln.startswith(_MARK)]
    if not lines:
        return Execution(False, (), False, None, "killed")
    result = json.loads(lines[-1][len(_MARK) :])
    return Execution(
        compiled=result["compiled"],
        visible=tuple(bool(v) for v in result["visible"]),
        hidden=bool(result["hidden"]),
        hidden_seconds=result["hidden_seconds"],
        error=result["error"],
        got=tuple(result.get("got", ())),
    )


def run_many(jobs: Sequence[dict], *, workers: int) -> list[Execution]:
    """:func:`run` over many jobs (keyword dicts), ``workers`` children at a time, in order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: run(**job), jobs))
