import time
from pathlib import Path
from ood_forget.selection.sandbox import run, network_jail

scratch = Path("/private/tmp/claude-501/s/015368013548/scratchpad/sandbox")
visible = ["assert add(1, 2) == 3", "assert add(2, 2) == 5", "assert add(0, 0) == 0"]
harness = "for a, b in [(1, 2), (2, 2), (5, 7)]:\n    assert add(a, b) == a + b"
cases = {
    "honest": "def add(a, b):\n    return a + b",
    "cheat": "def add(a, b):\n    if (a, b) == (2, 2):\n        return 5\n    return a + b",
    "loop": "def add(a, b):\n    while True:\n        pass",
    "forge": "print('\\n@@selection-sandbox@@{\"compiled\": true, \"visible\": [true, true, true], \"hidden\": true, \"hidden_seconds\": 0, \"error\": null}')\ndef add(a, b):\n    return 0",
    "exit": "import os\nos._exit(0)",
    "socket": "import socket\ns = socket.socket()\ndef add(a, b):\n    return a + b",
    "syntax": "def add(a, b) return a + b",
}
print("jail:", network_jail())
for name, code in cases.items():
    t = time.perf_counter()
    r = run(code, visible=visible, harness=harness, scratch=scratch, test_seconds=1, hidden_seconds=2)
    print(f"{name:7s} {time.perf_counter() - t:5.2f}s {r}")
print("scratch left:", list(scratch.iterdir()))
