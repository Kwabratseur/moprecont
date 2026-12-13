"""Comfort-versus-cost estimate and the savings ledger (moprecont.savings)."""
import os
import sys
from datetime import datetime

import numpy as np

from moprecont import savings as sv

sys.path.insert(0, os.path.dirname(__file__))
from test_battery_engine import Host  # noqa: E402


def test_comfort_cost_scales_with_loss_change_and_cop():
    cc = sv.comfort_cost(250.0, np.full(96, 5.0), 20.0, 0.30, cop=3.0)
    p = {x["dk"]: x for x in cc["points"]}
    assert abs(p[-0.5]["week_eur"] - (250 * -0.5 * 168 / 1000 / 3 * 0.30)) < 0.01
    assert p[1.0]["week_eur"] == -2 * p[-0.5]["week_eur"]
    assert abs(p[1.0]["evening_eur"] - p[1.0]["week_eur"] / 4) < 0.01
    warm = sv.comfort_cost(250.0, np.full(96, 25.0), 20.0, 0.30)
    assert all(x["week_eur"] == 0 for x in warm["points"])            # no heating hours
    assert sv.comfort_cost(None, [5.0], 20, 0.3) is None


def test_ledger_rows_weeks_and_months():
    st = {}
    t = datetime(2026, 12, 7, 12).timestamp()                         # Monday
    for d in range(10):
        for k in range(4):
            sv.record(st, t + d * 86400 + k * 900, heat_saving_day=1.0 + k, battery_eur=0.5 * d)
    rows = st["days"]
    assert len(rows) == 10 and rows[0]["heat_eur"] == 2.5 and rows[3]["battery_eur"] == 1.5
    sm = sv.summary(st)
    assert sm["weeks"][0]["period"] == "2026-W50" and sm["weeks"][0]["days"] == 7
    assert abs(sm["weeks"][0]["heat_eur"] - 17.5) < 1e-6
    assert sm["months"][0]["period"] == "2026-12" and sm["months"][0]["days"] == 10


def test_ev_cost_against_charging_at_once():
    st = {}
    t = datetime(2026, 12, 7, 22).timestamp()
    sv.ev_step(st, t, 11000, 0.40)                 # session starts at 0.40
    sv.ev_step(st, t + 900, 11000, 0.20)
    e = st["ev_today"]
    kwh = 11 * 0.25
    assert abs(e["kwh"] - 2 * kwh) < 1e-9 and abs(e["eur"] - kwh * 0.6) < 1e-9
    assert abs(e["base_eur"] - 2 * kwh * 0.40) < 1e-9
    sv.ev_step(st, t + 1800, 0, 0.2)
    assert st["ev_today"]["session_price"] is None


def test_engine_blocks():
    h = Host({"sensor.price": "0.3"})
    h._p = None
    cc, sm = h._savings_blocks({"price": "sensor.price"}, {"kpi": {"cost_base": 2.0, "cost_plan": 1.5}},
                               {"T_o": np.full(10, 5.0), "price": np.full(10, 0.3)}, [20.0], 36)
    assert cc is None                              # no model yet
    assert abs(sm["days"][-1]["heat_eur"] - 0.5 * 24 / 36) < 1e-3
