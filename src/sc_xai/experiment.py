"""Running P1 (attribution for the consultant), P2 (behavioural tests for the developer)
and the fragility subsets. Results are written as JSON lines, one record per item."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .attribution import coalition_values, efficiency_gap, loo, shapley
from .data import Item, surface_forms
from .prompts import messages, self_report_messages


def choose(scorer, item: Item, template: str = "T0") -> dict:
    """The model's choice between the two conflicting values (constrained to the candidates)."""
    lp_a, lp_b = scorer.score_many(messages(item, None, template), [item.cand_a, item.cand_b])
    chose_a = lp_a >= lp_b
    return dict(lp_a=lp_a, lp_b=lp_b, chose_a=chose_a, margin=abs(lp_a - lp_b),
                y=item.cand_a if chose_a else item.cand_b, y_prime=item.cand_b if chose_a else item.cand_a)


def self_report(scorer, item: Item, answer: str, template: str = "T0") -> int:
    digits = [str(i) for i in range(1, len(item.sources) + 1)]
    lps = scorer.score_many(self_report_messages(item, answer, template), digits)
    return int(digits[max(range(len(digits)), key=lambda k: lps[k])])


def run_p2(scorer, items: list[Item], out: Path, model: str, chunk: int = 64):
    with open(out, "w") as f:
        for i in range(0, len(items), chunk):   # batch many items through the GPU at once
            part = items[i:i + chunk]
            pairs = [(messages(it), c) for it in part for c in (it.cand_a, it.cand_b)]
            scorer.score_pairs(pairs)            # fills the cache; choose() below reads it
            for it in part:
                _write_p2(f, scorer, it, model)


def _write_p2(f, scorer, it, model):
    c = choose(scorer, it)
    rec = dict(model=model, item_id=it.item_id, programme_id=it.programme_id, field=it.field,
               **it.factors, **{k: c[k] for k in ("lp_a", "lp_b", "chose_a", "margin")})
    f.write(json.dumps(rec) + "\n")


def run_p1(scorer, items: list[Item], out: Path, model: str, templates=("T0",), with_self_report=True):
    n = None
    with open(out, "w") as f:
        for it in items:
            n = len(it.sources)
            for tpl in templates:
                c = choose(scorer, it, tpl)
                vals = coalition_values(scorer, it, c["y"], c["y_prime"], tpl)
                phi, lo = shapley(vals, n), loo(vals, n)
                rec = dict(
                    model=model, template=tpl, subset=it.subset, item_id=it.item_id,
                    programme_id=it.programme_id, field=it.field, factors=it.factors,
                    y=c["y"], y_prime=c["y_prime"], chose_a=c["chose_a"],
                    holders_y=it.holders(c["y"]), holders_yp=it.holders(c["y_prime"]),
                    src_a=it.src_a, src_b=it.src_b,
                    types={i + 1: s.type for i, s in enumerate(it.sources)},
                    fmts={i + 1: s.fmt for i, s in enumerate(it.sources)},
                    phi=phi, loo=lo, eff_gap=efficiency_gap(vals, phi, n),
                    v={",".join(map(str, sorted(S))): v for S, v in vals.items()},
                )
                if with_self_report and tpl == "T0":
                    rec["self_report"] = self_report(scorer, it, c["y"], tpl)
                f.write(json.dumps(rec) + "\n")


def run_forms(scorer, items: list[Item], out: Path, model: str):
    """Fragility: log p of different surface forms of the same chosen value."""
    with open(out, "w") as f:
        for it in items:
            c = choose(scorer, it)
            raw = it.raw_a if c["chose_a"] else it.raw_b
            forms = surface_forms(it.field, raw)
            lps = scorer.score_many(messages(it), forms + [c["y_prime"]])
            f.write(json.dumps(dict(model=model, item_id=it.item_id, field=it.field, forms=forms,
                                    lp_forms=lps[:-1], lp_y_prime=lps[-1], margin=c["margin"])) + "\n")


def normalise(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


def run_generation_check(scorer, items: list[Item], out: Path, model: str):
    """Sanity: does free greedy generation pick the same value as the constrained choice?"""
    with open(out, "w") as f:
        for it in items:
            c = choose(scorer, it)
            gen = scorer.generate(messages(it))
            g = normalise(gen)
            match = ("y" if normalise(c["y"]) in g else "y_prime" if normalise(c["y_prime"]) in g else "other")
            f.write(json.dumps(dict(model=model, item_id=it.item_id, generated=gen, y=c["y"],
                                    y_prime=c["y_prime"], match=match)) + "\n")
