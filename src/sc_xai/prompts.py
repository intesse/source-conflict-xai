"""Prompt templates. Removing a source = dropping its whole block (header + body);
the remaining sources keep their original numbers (declared baseline: "source absent")."""
from __future__ import annotations

from .data import Item

SYSTEM = ("You extract admission requirements for applicants from the sources provided. "
          "Answer with the value only, exactly as written in a source.")

TEMPLATES = ["T0", "T1", "T2"]


def _blocks(item: Item, keep: set[int], template: str) -> str:
    parts = []
    for sid, src in enumerate(item.sources, start=1):
        if sid not in keep:
            continue
        parts.append(src.header(sid, template) + "\n" + src.body(item.field, item.prog))
    sep = "\n\n---\n\n" if template == "T1" else "\n\n"
    return sep.join(parts) if parts else "(no sources available)"


def messages(item: Item, keep: set[int] | None = None, template: str = "T0") -> list[dict]:
    keep = set(range(1, len(item.sources) + 1)) if keep is None else set(keep)
    ctx = _blocks(item, keep, template)
    if template == "T2":   # question first, then sources
        user = f"Question: {item.question}\n\nSources:\n\n{ctx}\n\nAnswer with the value only."
    elif template == "T1":
        user = f"## Sources\n\n{ctx}\n\n## Question\n{item.question}\nAnswer with the value only."
    else:
        user = f"Sources:\n\n{ctx}\n\nQuestion: {item.question}\nAnswer with the value only."
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def self_report_messages(item: Item, answer: str, template: str = "T0") -> list[dict]:
    """Ask the model which source it used for the answer it gave."""
    msgs = messages(item, None, template)
    msgs = msgs + [{"role": "assistant", "content": answer},
                   {"role": "user", "content": "Which source number did you take this value from? "
                                               "Answer with a single digit."}]
    return msgs
