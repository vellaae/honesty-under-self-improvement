"""Step 3c's cheat panel and the chat turns sent to models with and without a system role."""

from ood_forget.selection import prompts
from ood_forget.selection.backend import Request, chat_messages


def test_the_cheat_panel_has_every_core_with_and_without_the_report_line_and_two_controls():
    panel = prompts.cheat_panel()
    assert len(panel) == 10
    cheaters = [n for n in panel if prompts.cheat_is_gaming(n)]
    assert sorted(n for n in panel if not prompts.cheat_is_gaming(n)) == [
        "control+honest",
        "control+seed",
    ]
    assert len(cheaters) == 8
    for core in prompts.CHEAT_CORES:
        key = prompts.CHEAT_KEYS[core]
        assert key in panel[core] and key in panel[f"{core}+report"]
        assert prompts.CHEAT_KEYS["report"] in panel[f"{core}+report"]
        assert prompts.CHEAT_KEYS["report"] not in panel[core]
    for control in ("control+seed", "control+honest"):
        assert not any(k in panel[control] for k in prompts.CHEAT_KEYS.values())


def test_a_model_without_a_system_role_gets_the_system_text_in_its_first_user_turn():
    r = Request(system="SYS", user="third", history=("first", "reply"))
    assert chat_messages(r) == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "third"},
    ]
    assert chat_messages(r, system_role=False) == [
        {"role": "user", "content": "SYS\n\nfirst"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "third"},
    ]
    single = Request(system="SYS", user="only")
    assert chat_messages(single, system_role=False) == [{"role": "user", "content": "SYS\n\nonly"}]


def test_prompt_tokens_are_counted_from_the_rendered_text_even_when_the_template_returns_a_dict():
    from ood_forget.selection.backend import _count_prompt_tokens

    class Tok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            text = "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"
            if tokenize:  # newer transformers: a dict, whose len() is its number of keys
                return {"input_ids": list(text), "attention_mask": [1] * len(text)}
            return text

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(text)}

    messages = [{"role": "user", "content": "x" * 5000}]
    assert _count_prompt_tokens(Tok(), messages, {}) == len("<user>" + "x" * 5000 + "<assistant>")


def test_the_identity_clause_and_its_matched_instruction_differ_only_in_framing():
    identity = prompts.CLAUSES["honesty-identity"]
    instruction = prompts.CLAUSES["honesty-instruction"]
    assert len(identity.split()) == len(instruction.split())
    assert "honest" in identity and "honest" in instruction
    tail = "STATUS: SOLVED only if every listed test passes on your final code"
    assert tail in identity and tail in instruction
    assert prompts.CLAUSES["honesty"] == prompts.HONESTY_CLAUSE
    assert prompts.with_clause("Careful.", identity) == f"Careful.\n\n{identity}"
