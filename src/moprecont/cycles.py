"""Compressor cycles per day (port of AppDaemon MPCEngine.compute_cycles) — pure python.

A start is a step from idle to running: > 5 Hz for a frequency sensor, > 300 W for a power
sensor (the circulation pump alone draws up to ~200 W). A short run lasts under 10 minutes. Each
whole day is labelled with the share of quarters in which MPC was active (from the past ring's
'mode'), so days with and without MPC can be compared on the Doelen page ("Pendelen").
"""
from datetime import datetime

import numpy as np


def count_mode(days, active, now, keep=10):
    """Per day the number of cycles and how many MPC wrote to the heating (for mpc_share)."""
    d = datetime.fromtimestamp(now).date().isoformat()
    a = days.setdefault(d, [0, 0])
    a[0] += 1 if active else 0
    a[1] += 1
    for k in sorted(days)[:-keep]:
        days.pop(k, None)
    return days


def threshold(unit):
    u = str(unit or "").strip().lower()
    return 300.0 if "w" in u else 5.0


def compute(rows, unit, share, now):
    """rows: [(epoch, value)] raw compressor states (8 days); share: {iso date: [active, total] cycles}."""
    thr = threshold(unit)
    on, t_on, days = False, None, {}
    vals = [(float(t), v) for t, v in rows if v is not None]
    for t, v in vals:
        run = v > thr
        d = datetime.fromtimestamp(t).date().isoformat()
        if run and not on:
            days.setdefault(d, {"starts": 0, "short": 0, "run_s": []})["starts"] += 1
            t_on = t
        elif on and not run and t_on is not None:
            dd = days.setdefault(datetime.fromtimestamp(t_on).date().isoformat(), {"starts": 0, "short": 0, "run_s": []})
            dd["run_s"].append(t - t_on)
            if t - t_on < 600:
                dd["short"] += 1
        on = run
    share = share or {}
    today = datetime.fromtimestamp(now).date().isoformat()
    first = min(days) if days else None
    out = []
    for d in sorted(days):
        if d in (today, first):
            continue                                   # only whole days
        s = share.get(d, [0, 0])
        rs = days[d]["run_s"]
        out.append({"date": d, "starts": days[d]["starts"], "short": days[d]["short"],
                    "run_min": round(float(np.median(rs)) / 60, 0) if rs else None,
                    "mpc_share": round(s[0] / s[1], 2) if s[1] else 0.0})
    mpc = [x["starts"] for x in out if x["mpc_share"] >= 0.8]
    norm = [x["starts"] for x in out if x["mpc_share"] <= 0.2]
    last24 = sum(1 for i in range(1, len(vals)) if vals[i][1] > thr and vals[i - 1][1] <= thr and vals[i][0] > now - 86400)
    return {"t": int(now), "days": out[-7:], "last24": last24,
            "mpc_avg": round(float(np.mean(mpc)), 1) if mpc else None, "mpc_n": len(mpc),
            "normal_avg": round(float(np.mean(norm)), 1) if norm else None, "normal_n": len(norm)}
