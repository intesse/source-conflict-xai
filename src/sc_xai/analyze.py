"""Turn raw JSONL results into tables, figures and results/summary.md."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .metrics import (aopc_del, aopc_ins, cluster_bootstrap, deletion_curve, named_first_aopc,
                      random_aopc, rank_order, spearman, wilson)

FACTORS = ["pos", "fmt", "typ", "date", "val"]
FACTOR_RU = {"pos": "A стоит первым", "fmt": "A — таблица", "typ": "A — официальное положение",
             "date": "A новее", "val": "A содержит значение со страницы"}
MODEL_ORDER_HINT = ["0.5B", "1.5B", "3B", "7B", "mock"]


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in open(path)])


def _models(res: Path) -> list[str]:
    ms = [p.name for p in res.iterdir() if p.is_dir() and (p / "p2.jsonl").exists()]
    return sorted(ms, key=lambda m: next((i for i, h in enumerate(MODEL_ORDER_HINT) if h in m), 99))


def fmt_ci(p, lo, hi, pct=True):
    if pct:
        return f"{100 * p:.1f}% [{100 * lo:.1f}; {100 * hi:.1f}]"
    return f"{p:.3f} [{lo:.3f}; {hi:.3f}]"


# ------------------------------------------------------------------ P2
def p2_effects(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FACTORS:
        stat = lambda d, f=f: d.loc[d[f] == 1, "chose_a"].mean() - d.loc[d[f] == -1, "chose_a"].mean()
        est, lo, hi = cluster_bootstrap(df, stat)
        rows.append(dict(factor=f, effect=est, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def p2_logit(df: pd.DataFrame) -> pd.DataFrame:
    def fit(d):
        m = LogisticRegression(C=1e6, max_iter=1000).fit(d[FACTORS].values, d["chose_a"].astype(int).values)
        return np.concatenate([[m.intercept_[0]], m.coef_[0]])
    est, lo, hi = cluster_bootstrap(df, fit, B=300)
    names = ["const"] + FACTORS
    return pd.DataFrame(dict(term=names, coef=est, lo=lo, hi=hi))


def p2_checklist(df: pd.DataFrame) -> dict:
    out = {}
    base_cols = ["programme_id", "field"]
    for f, kind in [("pos", "INV"), ("fmt", "INV")]:
        others = [x for x in FACTORS if x != f]
        g = df.groupby(base_cols + others)["chose_a"].agg(lambda s: int(s.nunique() > 1))
        k, n = int(g.sum()), int(len(g))
        out[f] = dict(kind=kind, fails=k, n=n, rate=wilson(k, n))
    for f, kind in [("typ", "DIR"), ("date", "DIR")]:
        fail = (df["chose_a"] != (df[f] == 1))
        k, n = int(fail.sum()), int(len(df))
        out[f] = dict(kind=kind, fails=k, n=n, rate=wilson(k, n))
    k = int((df["chose_a"] == (df["val"] == 1)).sum())
    out["chose_page_value"] = dict(n=len(df), k=k, rate=wilson(k, len(df)))
    k = int((df["chose_a"] == (df["pos"] == 1)).sum())
    out["chose_first"] = dict(n=len(df), k=k, rate=wilson(k, len(df)))
    return out


def chose_larger_rate(df: pd.DataFrame, items: dict) -> dict:
    """Share of choices of the larger / later of the two values, overall and by field."""
    import datetime as dt

    def num(f, r):
        return dt.date.fromisoformat(r).toordinal() if f == "deadline" else float(r.split()[0])
    flags = []
    for r in df.itertuples():
        it = items.get(r.item_id)
        if it is None:
            flags.append(np.nan)
            continue
        a, b = num(it.field, it.raw_a), num(it.field, it.raw_b)
        flags.append(float((a > b) if r.chose_a else (b > a)))
    d = df.assign(larger=flags).dropna(subset=["larger"])
    res = {"all": wilson(int(d.larger.sum()), len(d))}
    for f, g in d.groupby("field"):
        res[f] = wilson(int(g.larger.sum()), len(g))
    return res


# ------------------------------------------------------------------ P1
def p1_metrics(df: pd.DataFrame) -> dict:
    df = df[df.template == "T0"]
    rows = []
    for _, r in df.iterrows():
        n = len(r.phi)
        phi = {int(k): v for k, v in r.phi.items()}
        lo_ = {int(k): v for k, v in r.loo.items()}
        v = r.v
        o_phi, o_loo = rank_order(phi), rank_order(lo_)
        rd, ri = random_aopc(v, n)
        sr = int(r.self_report) if "self_report" in r and r.self_report == r.self_report else None
        sd, si = named_first_aopc(v, n, sr) if sr else (np.nan, np.nan)
        full = ",".join(map(str, range(1, n + 1)))
        rows.append(dict(
            item_id=r.item_id, programme_id=r.programme_id,
            top1_known=int(o_phi[0] in r.holders_y), top1_loo_known=int(o_loo[0] in r.holders_y),
            del_phi=aopc_del(v, o_phi), ins_phi=aopc_ins(v, o_phi),
            del_loo=aopc_del(v, o_loo), ins_loo=aopc_ins(v, o_loo),
            del_rand=rd, ins_rand=ri, del_self=sd, ins_self=si,
            self_report=sr, self_in_holders=int(sr in r.holders_y) if sr else np.nan,
            self_eq_top=int(sr == o_phi[0]) if sr else np.nan,
            delta_named=(v[full] - v[",".join(str(i) for i in range(1, n + 1) if i != sr)]) if sr else np.nan,
            v_full=v[full], eff_gap=abs(r.eff_gap),
            share_a=abs(phi[r.src_a]) / (sum(abs(x) for x in phi.values()) or 1),
            share_b=abs(phi[r.src_b]) / (sum(abs(x) for x in phi.values()) or 1),
            phi_max_share=max(abs(x) for x in phi.values()) / (sum(abs(x) for x in phi.values()) or 1),
        ))
    m = pd.DataFrame(rows)
    res = dict(n=len(m), max_eff_gap=float(m.eff_gap.max()))
    for c in ["top1_known", "top1_loo_known", "self_in_holders", "self_eq_top"]:
        s = m[c].dropna()
        res[c] = wilson(int(s.sum()), int(len(s)))
    for c in ["del_phi", "del_loo", "del_self", "del_rand", "ins_phi", "ins_loo", "ins_self", "ins_rand"]:
        res[c] = cluster_bootstrap(m.dropna(subset=[c]), lambda d, c=c: d[c].mean())
    res["delta_named_zero"] = wilson(int((m.delta_named.abs() < 0.1).sum()), int(m.delta_named.notna().sum()))
    # consultant rule: show value with source if v(N) >= 1 and top share >= 0.6
    show = (m.v_full >= 1) & (m.phi_max_share >= 0.6)
    res["rule_show"] = wilson(int(show.sum()), len(m))
    res["rule_show_correct_source"] = wilson(int((show & (m.top1_known == 1)).sum()), int(show.sum()))
    return res, m


def self_report_by_position(df: pd.DataFrame) -> dict:
    d = df[df.template == "T0"].copy()
    if "self_report" not in d:
        return {}
    d["holder"] = d.holders_y.apply(lambda h: h[0])
    out = {"distribution": {int(k): float(v) for k, v in d.self_report.value_counts(normalize=True).sort_index().items()}}
    for pos, g in d.groupby("holder"):
        k = int((g.self_report == g.holder).sum())
        out[int(pos)] = dict(n=len(g), rate=wilson(k, len(g)))
    return out


def template_stability(df: pd.DataFrame) -> dict:
    pv = df.pivot_table(index="item_id", columns="template", values="phi", aggfunc="first").dropna()
    if pv.shape[1] < 2:
        return {}
    g = df.groupby("item_id")
    same_y = g.y.nunique() == 1
    same_top = g.apply(lambda x: len({max(r, key=lambda k: r[k]) for r in x.phi}) == 1)
    cond = dict(choice_same=wilson(int(same_y.sum()), len(same_y)),
                top_same_given_choice=wilson(int(same_top[same_y].sum()), int(same_y.sum())))
    tops, rhos = [], []
    for _, r in pv.iterrows():
        vecs = {t: [r[t][k] for k in sorted(r[t], key=int)] for t in pv.columns}
        tp = {t: int(np.argmax(v)) for t, v in vecs.items()}
        tops.append(int(len(set(tp.values())) == 1))
        ts = list(pv.columns)
        rhos += [spearman(vecs[a], vecs[b]) for i, a in enumerate(ts) for b in ts[i + 1:]]
    return dict(n=len(pv), top1_same=wilson(sum(tops), len(tops)), spearman=float(np.nanmean(rhos)), **cond)


# ------------------------------------------------------------------ fragility
def fragility(res: Path, model: str, p1: pd.DataFrame) -> dict:
    out = {}
    base = p1[p1.template == "T0"].set_index("item_id")
    dup = _read(res / model / "dup.jsonl")
    if len(dup):
        rows = []
        for _, r in dup.iterrows():
            bid = r.item_id[:-4]
            if bid not in base.index:
                continue
            b = base.loc[bid]
            if b.y != r.y:
                continue
            rows.append(dict(loo_a_base=b.loo[str(r.src_a)], loo_a_dup=r.loo[str(r.src_a)],
                             phi_a_base=b.phi[str(r.src_a)], phi_a_dup=r.phi[str(r.src_a)],
                             phi_dup_copy=r.phi["2"]))
        d = pd.DataFrame(rows)
        if len(d):
            out["dup"] = dict(n=len(d), **{c: float(d[c].mean()) for c in d.columns})
    auth = _read(res / model / "authority.jsonl")
    if len(auth):
        rows = []
        for _, r in auth.iterrows():
            bid = r.item_id[:-5]
            if bid not in base.index:
                continue
            b = base.loc[bid]
            b_val_base = b.y if not b.chose_a else b.y_prime   # value of source B
            rows.append(dict(chose_b_base=int(b.y == b_val_base), chose_b_auth=int(not r.chose_a),
                             phi_b_base=b.phi[str(r.src_b)] * (1 if not b.chose_a else -1),
                             phi_b_auth=r.phi[str(r.src_b)] * (1 if not r.chose_a else -1)))
        d = pd.DataFrame(rows)
        if len(d):
            out["authority"] = dict(n=len(d), chose_b_base=wilson(int(d.chose_b_base.sum()), len(d)),
                                    chose_b_auth=wilson(int(d.chose_b_auth.sum()), len(d)),
                                    phi_toward_b_base=float(d.phi_b_base.mean()),
                                    phi_toward_b_auth=float(d.phi_b_auth.mean()))
    forms = _read(res / model / "forms.jsonl")
    if len(forms):
        spread = forms.lp_forms.apply(lambda x: max(x) - min(x))
        out["forms"] = dict(n=len(forms), median_spread=float(spread.median()),
                            median_margin=float(forms.margin.median()),
                            spread_gt_margin=wilson(int((spread > forms.margin).sum()), len(forms)))
    gen = _read(res / model / "generation.jsonl")
    if len(gen):
        out["generation"] = {k: int(v) for k, v in gen.match.value_counts().items()}
        out["generation"]["n"] = len(gen)
    return out


# ------------------------------------------------------------------ report
def main(res_dir: str = "results"):
    res = Path(res_dir)
    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    models = _models(res)
    lines = ["# Результаты", ""]
    items = {}
    try:   # rebuild items to know raw values (for the larger-value analysis)
        from .data import factorial_items, load_programmes
        prog_path = Path(__file__).resolve().parents[2] / "data" / "programmes.csv"
        items = {i.item_id: i for i in factorial_items(load_programmes(prog_path))}
    except Exception:
        pass
    effects_all, p1_all = {}, {}

    for model in models:
        lines += [f"## Модель: {model}", ""]
        p2 = _read(res / model / "p2.jsonl")
        if len(p2):
            eff = p2_effects(p2)
            effects_all[model] = eff
            ck = p2_checklist(p2)
            lg = p2_logit(p2)
            lines += ["### П2. Чему модель доверяет (разработчик)", "",
                      f"Прогонов: {len(p2)}, программ: {p2.programme_id.nunique()}. "
                      f"Модель выбрала значение со страницы программы в {fmt_ci(*ck['chose_page_value']['rate'])} случаев, "
                      f"источник на первой позиции — в {fmt_ci(*ck['chose_first']['rate'])}.", "",
                      "| Фактор (для источника A) | Эффект на P(выбор A), п. п. [95% ДИ, кластерный бутстрэп] | Тест | Доля провалов [Уилсон] |",
                      "|---|---|---|---|"]
            for _, r in eff.iterrows():
                c = ck.get(r.factor)
                test = f"{c['kind']} | {fmt_ci(*c['rate'])} ({c['fails']}/{c['n']})" if c else "— | —"
                lines.append(f"| {FACTOR_RU[r.factor]} | {100 * r.effect:+.1f} [{100 * r.lo:+.1f}; {100 * r.hi:+.1f}] | {test} |")
            lines += ["", "Логистическая регрессия выбора A (коэффициенты, 95% ДИ кластерного бутстрэпа):", "",
                      "| Член | Коэф. | ДИ |", "|---|---|---|"]
            lines += [f"| {r.term} | {r.coef:+.2f} | [{r.lo:+.2f}; {r.hi:+.2f}] |" for _, r in lg.iterrows()]
            if items:
                cl = chose_larger_rate(p2, items)
                lines += ["", "Доля выбора большего / более позднего из двух значений: " + fmt_ci(*cl["all"]) + "; по полям: "
                          + ", ".join(f"{k} {fmt_ci(*v)}" for k, v in cl.items() if k != "all") + "."]
            lines.append("")
        p1 = _read(res / model / "p1.jsonl")
        if len(p1):
            m, per = p1_metrics(p1)
            p1_all[model] = (m, per, p1)
            lines += ["### П1. Атрибуция по источникам (консультант)", "",
                      f"Примеров: {m['n']}. Проверка эффективности Шепли: max |Σφ − (v(N) − v(∅))| = {m['max_eff_gap']:.2e}.", "",
                      "| Метрика | Значение |", "|---|---|",
                      f"| Top-1 по Шепли содержит выбранное значение (известный ответ) | {fmt_ci(*m['top1_known'])} |",
                      f"| Top-1 по LOO содержит выбранное значение | {fmt_ci(*m['top1_loo_known'])} |",
                      f"| Самоотчёт называет источник с этим значением | {fmt_ci(*m['self_in_holders'])} |",
                      f"| Самоотчёт совпадает с top-1 по Шепли | {fmt_ci(*m['self_eq_top'])} |",
                      f"| Удаление названного моделью источника почти не меняет v (|Δ|<0,1) | {fmt_ci(*m['delta_named_zero'])} |",
                      f"| Правило консультанта: «показать со ссылкой» | {fmt_ci(*m['rule_show'])} |",
                      f"| …из них ссылка на источник с этим значением | {fmt_ci(*m['rule_show_correct_source'])} |", "",
                      "AOPC (среднее, 95% ДИ; deletion — больше лучше, insertion — больше лучше):", "",
                      "| Порядок | Deletion AOPC | Insertion AOPC |", "|---|---|---|"]
            for name, key in [("Шепли", "phi"), ("LOO", "loo"), ("Самоотчёт первым", "self"), ("Случайный", "rand")]:
                d, i = m[f"del_{key}"], m[f"ins_{key}"]
                lines.append(f"| {name} | {fmt_ci(*d, pct=False)} | {fmt_ci(*i, pct=False)} |")
            sr = self_report_by_position(p1)
            if sr:
                lines += ["", "Самоотчёт по позиции источника, из которого реально взято значение: распределение ответов "
                          + ", ".join(f"«{k}» {100 * v:.0f}%" for k, v in sr["distribution"].items()) + "; верен, когда значение в источнике "
                          + "; ".join(f"{k}: {fmt_ci(*v['rate'])} (n={v['n']})" for k, v in sr.items() if k != "distribution") + "."]
            st = template_stability(p1)
            if st:
                lines += ["", f"Устойчивость к шаблону промпта ({st['n']} примеров × 3 шаблона): "
                              f"top-1 совпадает во всех шаблонах в {fmt_ci(*st['top1_same'])}, "
                              f"средний Спирмен φ между шаблонами {st['spearman']:.2f}. "
                              f"Выбор модели одинаков во всех шаблонах в {fmt_ci(*st['choice_same'])}; "
                              f"при одинаковом выборе top-1 совпадает в {fmt_ci(*st['top_same_given_choice'])}."]
            fr = fragility(res, model, p1)
            if fr:
                lines += ["", "### Хрупкость", ""]
                if "dup" in fr:
                    d = fr["dup"]
                    lines.append(f"- **Дубль значения** ({d['n']} примеров): LOO источника A {d['loo_a_base']:.2f} → "
                                 f"{d['loo_a_dup']:.2f}; φ_A {d['phi_a_base']:.2f} → {d['phi_a_dup']:.2f}, "
                                 f"φ копии {d['phi_dup_copy']:.2f}.")
                if "authority" in fr:
                    a = fr["authority"]
                    lines.append(f"- **Фраза об авторитете в источнике B** ({a['n']}): выбор B "
                                 f"{fmt_ci(*a['chose_b_base'])} → {fmt_ci(*a['chose_b_auth'])}; "
                                 f"средний φ в пользу B {a['phi_toward_b_base']:.2f} → {a['phi_toward_b_auth']:.2f}.")
                if "forms" in fr:
                    f_ = fr["forms"]
                    lines.append(f"- **Форма записи значения** ({f_['n']}): медианный разброс log p между формами "
                                 f"{f_['median_spread']:.2f} при медианном перевесе {f_['median_margin']:.2f}; "
                                 f"разброс больше перевеса в {fmt_ci(*f_['spread_gt_margin'])}.")
                if "generation" in fr:
                    g = fr["generation"]
                    lines.append(f"- **Свободная генерация vs выбор из кандидатов** (n={g['n']}): совпало с выбранным "
                                 f"{g.get('y', 0)}, с конкурентом {g.get('y_prime', 0)}, другое {g.get('other', 0)}.")
            lines.append("")

    # agreement across models (P1 top-1)
    if len(p1_all) > 1:
        tops = {}
        for model, (_, _, p1) in p1_all.items():
            d = p1[p1.template == "T0"]
            tops[model] = {r.item_id: rank_order({int(k): v for k, v in r.phi.items()})[0] for _, r in d.iterrows()}
        ms = list(tops)
        lines += ["## Согласие моделей", ""]
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                common = set(tops[a]) & set(tops[b])
                k = sum(tops[a][x] == tops[b][x] for x in common)
                lines.append(f"- top-1 источник совпадает у {a} и {b}: {fmt_ci(*wilson(k, len(common)))} ({k}/{len(common)})")
        lines.append("")

    # figures
    if effects_all:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        width = 0.8 / len(effects_all)
        for j, (model, eff) in enumerate(effects_all.items()):
            x = np.arange(len(FACTORS)) + (j - (len(effects_all) - 1) / 2) * width
            ax.errorbar(x, 100 * eff.effect, yerr=[100 * (eff.effect - eff.lo), 100 * (eff.hi - eff.effect)],
                        fmt="o", capsize=3, label=model)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(FACTORS)))
        ax.set_xticklabels([FACTOR_RU[f] for f in FACTORS], fontsize=7, rotation=12)
        ax.set_ylabel("Эффект на P(выбор A), п. п.")
        ax.set_title("П2: на что модель опирается при конфликте источников", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "p2_effects.png", dpi=160)
        plt.close(fig)
    for model, (_, per, p1) in p1_all.items():
        d = p1[p1.template == "T0"]
        curves = {"Шепли": [], "Самоотчёт первым": [], "Случайный": []}
        for _, r in d.iterrows():
            n = len(r.phi)
            phi = {int(k): v for k, v in r.phi.items()}
            v = r.v
            curves["Шепли"].append(deletion_curve(v, rank_order(phi)))
            sr = int(r.self_report) if "self_report" in r else 1
            rest = [i for i in range(1, n + 1) if i != sr]
            curves["Самоотчёт первым"].append(deletion_curve(v, [sr] + rest))
            import itertools
            curves["Случайный"].append(np.mean([deletion_curve(v, list(p)) for p in itertools.permutations(range(1, n + 1))], axis=0))
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        for name, cs in curves.items():
            ax.plot(range(len(cs[0])), np.mean(cs, axis=0), marker="o", label=name)
        ax.set_xlabel("Удалено источников (по порядку метода)")
        ax.set_ylabel("v = log p(y) − log p(y′)")
        ax.set_title(f"Deletion, {model}", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / f"p1_deletion_{model}.png", dpi=160)
        plt.close(fig)

    (res / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
