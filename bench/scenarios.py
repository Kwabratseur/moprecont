"""Named bench scenarios: custom windows and official day-ahead days side by side.

    from bench.scenarios import get_scenario, list_scenarios, price_profile

    sc = get_scenario("official_winter_peak")       # dict from bench/data/days.json
    prof = price_profile(sc)                        # 24 h np.array, EUR/kWh
    names = list_scenarios(tag="peak")               # names filtered by tag

A scenario is just a run parameter: start_day/ident_days/eval_days plus a 24 h
price profile. run_boptest maps the profile onto the BOPTEST weather year via
hour-of-day (BoptestEnv.price_profile); replay tiles it over the synthetic year.
"""
from __future__ import annotations

import json
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DAYS_PATH = os.path.join(DATA_DIR, "days.json")
DAYAHEAD_PATH = os.path.join(DATA_DIR, "nl_dayahead_weeks.json")

DEFAULT_SCENARIO = "custom_cold_week"


def load_scenarios(path=None):
    with open(path or DAYS_PATH) as f:
        d = json.load(f)
    return d["scenarios"]


def get_scenario(name, path=None):
    scs = load_scenarios(path)
    if name not in scs:
        raise KeyError(f"unknown scenario {name!r}; available: {sorted(scs)}")
    return scs[name]


def list_scenarios(tag=None, path=None):
    scs = load_scenarios(path)
    if tag is None:
        return sorted(scs)
    return sorted(n for n, s in scs.items() if tag in s.get("tags", []))


def price_profile(spec, data_dir=DATA_DIR):
    """24 h hourly price profile (EUR/kWh) for a scenario dict (or a price spec)."""
    p = spec.get("price", spec)
    kind = p.get("kind", "rule")
    if kind == "const":
        return np.full(24, float(p["value"]))
    if kind == "rule":
        day, night, peak = float(p.get("day", 0.30)), float(p.get("night", 0.15)), float(p.get("peak", 0.60))
        h0, h1 = p.get("peak_hours", [17, 20])
        prof = np.array([peak if h0 <= h < h1 else (day if 7.0 <= h < 23.0 else night)
                         for h in range(24)], float)
        return prof
    if kind == "dayahead":
        with open(os.path.join(data_dir, "nl_dayahead_weeks.json")) as f:
            weeks = json.load(f)
        week = weeks[p["week"]]
        day = int(p.get("day", 0))
        return np.asarray(week[day * 24:(day + 1) * 24], float)
    raise ValueError(f"unknown price kind {kind!r}")


def tile_profile(prof, n):
    """Tile a 24 h profile to n steps (hourly grid)."""
    prof = np.asarray(prof, float)
    reps = int(np.ceil(n / len(prof)))
    return np.tile(prof, reps)[:n]
