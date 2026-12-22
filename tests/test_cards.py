"""The BOPTEST card: the same four axes and limits as the CI gate, and no text on top of other text."""
import itertools
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]


def _run(testcase="twozone_apartment_hydronic", day=350.0, scenario="custom_cold_week", base=(10.0, 100.0, 4.0, 1.0),
         mpc=(9.0, 95.0, 3.0, 1.0)):
    keys = ("cost_eur", "energy_kwh", "kh_under", "kh_over")
    return {"testcase": testcase, "start_day": day, "ident_days": 3.0, "eval_days": 7.0, "step_s": 900.0,
            "scenario": {"name": scenario}, "fit": {"rmse_all": 1.234},
            "baseline": dict(zip(keys, base)), "mpc": dict(zip(keys, mpc))}


@pytest.fixture
def cards():
    pytest.importorskip("matplotlib")
    from bench import cards
    return cards


def _states(row):
    return [row["axes"][name]["state"] for name in ("cost", "energy", "kh_under", "kh_over")]


def test_rows_follow_the_gate(cards):
    row, = cards.boptest_rows([_run()])
    assert _states(row) == ["better", "better", "better", "within"]
    assert row["passed"] is True and row["beyond"] == []
    # cheaper by letting the rooms get cold: the old card painted this green
    row, = cards.boptest_rows([_run(mpc=(5.0, 50.0, 7.01, 1.0))])
    assert _states(row) == ["better", "better", "beyond", "within"]
    assert row["passed"] is False and row["beyond"] == ["too cold"]
    assert row["axes"]["kh_under"]["limit"] == pytest.approx(4.0 * 1.25 + 2.0)
    # dearer: beyond the limit for one building, within it for the one with a +20 % limit
    dearer = (10.3, 100.0, 4.0, 1.0)
    assert cards.boptest_rows([_run(mpc=dearer)])[0]["beyond"] == ["cost"]
    row, = cards.boptest_rows([_run("bestest_hydronic", mpc=dearer)])
    assert row["passed"] is True and _states(row)[0] == "within"
    row, = cards.boptest_rows([_run("some_new_case")])
    assert row["passed"] is None and row["axes"]["cost"]["limit"] is None


def test_rows_tell_the_weeks_and_prices_apart(cards):
    rows = cards.boptest_rows([_run(day=340.0), _run(), _run(scenario="official_constant"), _run("bestest_air")])
    labels = [(row["testcase"], row["week"], row["prices"]) for row in rows]
    assert len(set(labels)) == 4
    assert labels[-1][0] == "bestest_air"
    assert ("twozone_apartment_hydronic", "from day 340", "day/night/peak prices") in labels


def test_card_has_no_overlapping_text(cards, tmp_path):
    import matplotlib.pyplot as plt
    wide = {"base": (123.45, 1234.5, 123.4, 123.4), "mpc": (234.56, 2345.6, 345.6, 345.6)}
    results = [_run(case, day, **wide) for case in cards.ORDER for day in (350.0, 340.0)]
    results += [_run(scenario=name) for name in cards.SCENARIOS if name.startswith("official")]
    assert len(results) == 14
    fig = cards.boptest(results, tmp_path / "card.png", "1.19.0")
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
