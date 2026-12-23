"""The BOPTEST card: the same four axes and limits as the CI gate, and no text on top of other text."""
import itertools
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]


def _run(testcase="twozone_apartment_hydronic", scenario="boptest_peak_heat_day_dynamic", base=(10.0, 100.0, 4.0, 1.0),
         mpc=(9.0, 95.0, 3.0, 1.0), air=(0.0, 0.0), peak=(0.02, 0.02)):
    """Figures of the whole building: cost, energy, K.h too cold and too warm; 100 m2 and two rooms."""
    def kpis(figures, co2, pele):
        cost, energy, cold, warm = figures
        return {"cost_eur": cost, "energy_kwh": energy, "kh_under": cold, "kh_over": warm, "cost_tot": cost / 100,
                "ener_tot": energy / 100, "tdis_tot": (cold + warm) / 2, "idis_tot": co2, "pele_tot": pele}
    return {"testcase": testcase, "start_day": 300.0, "ident_days": 7.0, "eval_days": 14.0, "step_s": 900.0,
            "scenario": {"name": scenario}, "baseline": kpis(base, air[0], peak[0]), "mpc": kpis(mpc, air[1], peak[1])}


@pytest.fixture
def cards():
    pytest.importorskip("matplotlib")
    from bench import cards
    return cards


def _states(row):
    return [row["scores"][name]["state"] for name in ("cost", "energy", "discomfort", "air", "peak")]


def test_rows_show_the_official_scores_and_our_limits(cards):
    row, = cards.boptest_rows([_run()])
    assert _states(row) == ["better", "better", "better", "same", "same"]
    assert row["passed"] is True and row["beyond"] == []
    assert row["scores"]["discomfort"] == {"base": 2.5, "mpc": 2.0, "delta_pct": pytest.approx(-20.0), "state": "better"}
    # cheaper by letting the rooms get cold: worse within the limit, beyond it after that (4 x 1.25 + 2 K.h)
    row, = cards.boptest_rows([_run(mpc=(5.0, 50.0, 6.9, 1.0), air=(100.0, 200.0), peak=(0.02, 0.03))])
    assert _states(row) == ["better", "better", "worse", "worse", "worse"] and row["passed"] is True
    row, = cards.boptest_rows([_run(mpc=(5.0, 50.0, 7.01, 1.0))])
    assert _states(row)[:3] == ["better", "better", "beyond"]
    assert row["passed"] is False and row["beyond"] == ["discomfort"]
    # dearer: beyond the limit for one building, worse but within it for the one with a looser limit
    dearer = (10.3, 100.0, 4.0, 1.0)
    assert cards.boptest_rows([_run(mpc=dearer)])[0]["beyond"] == ["cost"]
    row, = cards.boptest_rows([_run("bestest_hydronic", mpc=dearer)])
    assert row["passed"] is True and _states(row)[0] == "worse"
    row, = cards.boptest_rows([_run("some_new_case")])
    assert row["passed"] is None


def test_rows_keep_a_building_together_and_refuse_other_windows(cards):
    rows = cards.boptest_rows([_run("bestest_air"), _run(scenario="boptest_typical_heat_day_highly_dynamic"), _run()])
    assert [(r["testcase"], r["period"], r["prices"]) for r in rows] == [
        ("twozone_apartment_hydronic", "peak_heat_day", "dynamic"),
        ("twozone_apartment_hydronic", "typical_heat_day", "highly_dynamic"), ("bestest_air", "peak_heat_day", "dynamic")]
    with pytest.raises(ValueError, match="official"):
        cards.boptest_rows([_run(), _run(scenario="custom_cold_week")])


def test_every_building_has_a_limit_and_a_description(cards):
    from bench.boptest_env import TESTCASES
    from bench.run_boptest import GATE_MAX_DELTA_COST_PCT
    assert set(cards.SYSTEMS) == set(TESTCASES) == set(GATE_MAX_DELTA_COST_PCT)


def test_card_has_no_overlapping_text(cards, tmp_path):
    import matplotlib.pyplot as plt
    wide = {"base": (1234.5, 12345.6, 456.7, 456.7), "mpc": (2345.6, 23456.7, 999.9, 999.9), "air": (98765.0, 123456.0),
            "peak": (0.1234, 0.2345)}
    results = [_run(case, f"boptest_{period}_dynamic", **wide) for case in cards.ORDER for period in cards.PERIODS]
    assert len(results) == 16
    fig = cards.boptest(results, tmp_path / "card.png", "1.20.0")
    try:
        assert (tmp_path / "card.png").stat().st_size > 10_000
        renderer = fig.canvas.get_renderer()
        texts = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.axes[0].texts]
        for (a, box), (b, other) in itertools.combinations(texts, 2):
            dx = min(box.x1, other.x1) - max(box.x0, other.x0)
            dy = min(box.y1, other.y1) - max(box.y0, other.y0)
            assert dx <= 0 or dy <= 3, (a, b)      # line boxes may touch, glyphs may not
        assert all(box.x0 >= 60 and box.x1 <= 1862 for _text, box in texts)
    finally:
        plt.close(fig)
