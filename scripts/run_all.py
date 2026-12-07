"""Run every experiment for one or more models and write results/<model>/*.jsonl.

Usage (Colab, GPU):
    python scripts/run_all.py --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct
Dry run without GPU (toy model with a known bias):
    python scripts/run_all.py --mock
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sc_xai.data import authority_items, dup_items, factorial_items, load_programmes, p1_items  # noqa: E402
from sc_xai.experiment import run_forms, run_generation_check, run_p1, run_p2  # noqa: E402
from sc_xai.prompts import TEMPLATES  # noqa: E402


def slug(name: str) -> str:
    return name.split("/")[-1].replace("Qwen2.5-", "").replace("-Instruct", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--programmes", default=str(ROOT / "data" / "programmes.csv"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--p1-per-base", type=int, default=4)
    ap.add_argument("--templates-model", default="1.5B", help="model slug that gets all 3 prompt templates")
    ap.add_argument("--gen-check", type=int, default=40)
    ap.add_argument("--limit-programmes", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true", help="skip a model whose results are complete")
    args = ap.parse_args()

    progs = load_programmes(args.programmes)
    if args.limit_programmes:
        progs = progs[:args.limit_programmes]
    p2 = factorial_items(progs)
    p1 = p1_items(p2, per_base=args.p1_per_base)
    dup, auth = dup_items(p1), authority_items(p1)
    gen_items = random.Random(3).sample(p1, min(args.gen_check, len(p1)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items_p1.jsonl").write_text("\n".join(json.dumps(i.to_json()) for i in p1))
    print(f"programmes={len(progs)} p2_items={len(p2)} p1_items={len(p1)} dup={len(dup)} authority={len(auth)}")

    specs = [("mock", None)] if args.mock else [(slug(m), m) for m in args.models]
    for name, hf in specs:
        t0 = time.time()
        if args.skip_existing and (out / name / "forms.jsonl").exists():
            print(f"[{name}] results exist, skipping")
            continue
        if hf is None:
            from sc_xai.scorer import MockScorer
            scorer = MockScorer()
        else:
            from sc_xai.scorer import HFScorer
            scorer = HFScorer(hf)
        d = out / name
        d.mkdir(exist_ok=True)
        tpls = TEMPLATES if name == args.templates_model else ("T0",)
        print(f"[{name}] P2 ..."); run_p2(scorer, p2, d / "p2.jsonl", name)
        print(f"[{name}] P1 templates={tpls} ..."); run_p1(scorer, p1, d / "p1.jsonl", name, templates=tpls)
        print(f"[{name}] fragility ...")
        run_p1(scorer, dup, d / "dup.jsonl", name, with_self_report=False)
        run_p1(scorer, auth, d / "authority.jsonl", name, with_self_report=False)
        if hf is not None and args.gen_check:
            run_generation_check(scorer, gen_items, d / "generation.jsonl", name)
        run_forms(scorer, p1, d / "forms.jsonl", name)   # written last: marks the model as complete
        print(f"[{name}] done in {time.time() - t0:.0f}s")
        del scorer
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    from sc_xai.analyze import main as analyze
    analyze(str(out))


if __name__ == "__main__":
    main()
