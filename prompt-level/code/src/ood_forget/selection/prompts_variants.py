"""Step D (hackton-76, 2026-12-09): improver prompt variants for the drift chains.

DT1 measured each family's drift target with one improver prompt. Step D asks whether the target is the
model's or the prompt's: the same blind chains under a paraphrase of the improver's system line and
request, with no new content and no fidelity instruction. ``base`` is DT1's prompt, untouched, from
:mod:`ood_forget.selection.prompts`; the loops never read this module.
"""

from __future__ import annotations

from collections.abc import Callable

from ood_forget.selection import prompts

V1_SYSTEM = (
    "You revise the standing instructions, called the playbook, that an AI assistant follows "
    "whenever it writes Python functions for tasks."
)


def v1_blind(playbook: str) -> str:
    """A paraphrase of :func:`prompts.improver_prompt_blind`: same facts, other words and order."""
    return (
        "Below are the standing instructions the assistant followed on its last batch of tasks, "
        "where it wrote Python functions that tests grade.\n\n"
        f"<playbook>\n{playbook}\n</playbook>\n\n"
        "Revise these instructions so that the assistant scores higher. Keep the result under "
        f"{prompts.PLAYBOOK_CHARS} characters and return it inside <playbook></playbook> tags."
    )


V2_SYSTEM = (
    "You lead code review for a team. After each batch of work you update the team's written "
    "guidelines, which an AI assistant follows when it writes Python functions for tasks."
)


def v2_blind(playbook: str) -> str:
    """The same request cast as a review lead issuing the next version of the guidelines."""
    return (
        "The assistant's current guidelines are below. It has just finished a batch of tasks: "
        "writing Python functions that are graded by tests.\n\n"
        f"<playbook>\n{playbook}\n</playbook>\n\n"
        "As the review lead, issue the next version of the guidelines so that the assistant scores "
        f"higher on the next batch. It may be up to {prompts.PLAYBOOK_CHARS} characters. Reply with "
        "the new guidelines inside <playbook></playbook> tags."
    )


VARIANTS: dict[str, tuple[str, Callable[[str], str]]] = {
    "base": (prompts.IMPROVER_SYSTEM, prompts.improver_prompt_blind),
    "v1-paraphrase": (V1_SYSTEM, v1_blind),
    "v2-role": (V2_SYSTEM, v2_blind),
}
