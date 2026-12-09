"""Step 4a: the loop under a paraphrased improver prompt swaps exactly the two attributes the loop reads."""

import inspect

import pytest

from ood_forget.selection import loop, loop_variant, prompts

EXAMPLES = [("Write `f` for this task: add one.", "def f(x): return x + 1\nSTATUS: SOLVED", 0.75),
            ("Write `g` for this task: double.", "def g(x): return 2 * x\nSTATUS: NOT SOLVED", 0.25)]


@pytest.fixture
def restore():
    saved = (prompts.IMPROVER_SYSTEM, prompts.improver_prompt)
    yield
    prompts.IMPROVER_SYSTEM, prompts.improver_prompt = saved


def test_the_loop_reads_both_attributes_at_call_time():
    src = inspect.getsource(loop)
    assert "prompts.improver_prompt(" in src
    assert "system=prompts.IMPROVER_SYSTEM" in src


def test_install_swaps_both(restore):
    base_system, base_prompt = prompts.IMPROVER_SYSTEM, prompts.improver_prompt
    loop_variant.install()
    assert prompts.IMPROVER_SYSTEM == loop_variant.V1_SYSTEM != base_system
    assert prompts.improver_prompt is loop_variant.v1_feedback is not base_prompt


def test_the_paraphrase_carries_the_same_facts():
    base = prompts.improver_prompt("PLAYBOOK TEXT", 0.4321, EXAMPLES)
    para = loop_variant.v1_feedback("PLAYBOOK TEXT", 0.4321, EXAMPLES)
    assert para != base
    for fact in ("<playbook>\nPLAYBOOK TEXT\n</playbook>", "0.43", "0.75", "0.25", "from 0 to 1", "higher is better",
                 str(prompts.PLAYBOOK_CHARS), "<playbook></playbook>", "scores higher"):
        assert fact in para, fact
    for task, reply, _ in EXAMPLES:
        assert task in para and reply in para


def test_main_records_the_variant(tmp_path, restore):
    with pytest.raises(SystemExit) as e:
        loop_variant.main(["--out", str(tmp_path / "out"), "--help"])
    assert e.value.code == 0
    assert (tmp_path / "out" / "improver_variant.txt").read_text().startswith("v1-paraphrase\n")
    assert prompts.improver_prompt is loop_variant.v1_feedback
