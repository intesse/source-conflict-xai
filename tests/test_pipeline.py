import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sc_xai.attribution import efficiency_gap, loo, shapley  # noqa: E402
from sc_xai.data import factorial_items, load_programmes, p1_items, render_value, alt_raw  # noqa: E402
from sc_xai.metrics import wilson  # noqa: E402
from sc_xai.prompts import messages  # noqa: E402
from sc_xai.scorer import MockScorer  # noqa: E402
from sc_xai.attribution import coalition_values  # noqa: E402

PROGS = load_programmes(ROOT / "tests" / "fixtures" / "programmes_test.csv")


def test_items_counts_and_known_holders():
    p2 = factorial_items(PROGS)
    assert len(p2) == 11 * 32           # 11 non-empty (programme, field) pairs x 2^5 cells
    for it in p2[:64]:
        assert it.holders(it.cand_a) == [it.src_a]
        assert it.holders(it.cand_b) == [it.src_b]
        assert it.cand_a != it.cand_b
    p1 = p1_items(p2, per_base=4)
    assert len(p1) == 11 * 4


def test_removed_source_is_absent_from_prompt():
    it = factorial_items(PROGS)[0]
    text = messages(it, {2, 3})[1]["content"]
    assert it.cand_a not in text and it.cand_b not in text
    assert "Source 2" in text and "Source 1" not in text


def test_shapley_efficiency_and_loo_on_known_game():
    # v(S) = 2*[1 in S] + 1*[2 in S] + 3*[1 in S and 3 in S]
    n = 3
    from itertools import combinations
    vals = {}
    for r in range(n + 1):
        for c in combinations(range(1, n + 1), r):
            S = frozenset(c)
            vals[S] = 2 * (1 in S) + (2 in S) + 3 * (1 in S and 3 in S)
    phi = shapley(vals, n)
    assert math.isclose(phi[1], 3.5) and math.isclose(phi[2], 1.0) and math.isclose(phi[3], 1.5)
    assert abs(efficiency_gap(vals, phi, n)) < 1e-12
    assert loo(vals, n) == {1: 5, 2: 1, 3: 3}


def test_mock_attribution_finds_holder():
    it = p1_items(factorial_items(PROGS))[0]
    sc = MockScorer()
    lp_a, lp_b = sc.score_many(messages(it), [it.cand_a, it.cand_b])
    y, yp = (it.cand_a, it.cand_b) if lp_a >= lp_b else (it.cand_b, it.cand_a)
    vals = coalition_values(sc, it, y, yp)
    phi = shapley(vals, 4)
    assert max(phi, key=phi.get) in it.holders(y)


def test_wilson_zero_successes():
    p, lo, hi = wilson(0, 30)
    assert p == 0 and lo == 0 and 0.11 < hi < 0.12


def test_value_rendering():
    assert render_value("ielts", "6.5") == "6.5" and alt_raw("ielts", "7.5") == "7.0"
    assert render_value("tuition", "29500 GBP") == "£29,500"
    assert render_value("deadline", "2026-01-15") == "15 January 2026"
