"""Adapters for the selection-loop experiment (alignment week, not OOD-forgetting work).

The arithmetic lives in :mod:`ood_forget.core.selection_loop` with its tests. This package holds
what touches the outside: the MBPP+ task set, the sandbox that runs model-written code, the
prompts, the inference backends and the loop driver. Each is checked by a canary run, not a unit
test, as the repository's rule asks.
"""
