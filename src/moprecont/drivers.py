"""Battery drivers: one command, three ways inverters take it (moprecont 1.10).

The engine plans the battery as a power per step. Inverters take that in one of three shapes:

* **power setpoint** ("charge/discharge X W now"): Victron, Huawei, SMA, Sungrow, GoodWe,
  SolarEdge, Solax, Alpha ESS, Sigenergy, Marstek. The host writes the step's power.
* **time slots** (a day of N slots, each with a start time, target charge, grid-charge flag and
  power limit): Deye, Sunsynk, Growatt, Fox ESS, older Solis. ``slot_plan`` compiles the next 24 h
  of the plan into the N slots, so the inverter keeps following the plan if the host goes down.
* **reserve** (a mode and a backup-reserve %): Tesla Powerwall, Enphase. ``reserve_target``
  raises the reserve to charge or hold and lowers it to the floor to let the battery discharge.

All three read the same schedule (``EngineCore._battery_schedule``): per step its start ``t``,
length ``dt`` (s), power ``p`` (W, + = charge), charge at its end ``soc`` (%), the floor ``floor``
(%) and the planned grid power ``grid`` (W, + = import).
"""
import math
import time

CHARGE_W = 50.0          # below this a step is a hold


def _action(p, grid):
    if p > CHARGE_W:
        return "charge_grid" if (grid is None or grid > CHARGE_W) else "charge"
    if p < -CHARGE_W:
        # discharge that exports to the grid (planned grid power negative) is a sell, not just
        # covering the house: it needs an export-allowing work mode on the inverter (1.12.4)
        return "sell" if (grid is not None and grid < -CHARGE_W) else "discharge"
    return "hold"


def steps(sched, now=None, hours=24.0):
    """The schedule as a list of dicts, from the step that holds ``now`` for ``hours``."""
    if not sched or not sched.get("t"):
        return []
    now = time.time() if now is None else float(now)
    out = []
    n = len(sched["t"])
    for k in range(n):
        t, dt = float(sched["t"][k]), float(sched["dt"][k])
        if t + dt <= now:
            continue
        if t >= now + hours * 3600.0:
            break
        g = (sched.get("grid") or [None] * n)[k]
        out.append({"t": t, "dt": dt, "p": float(sched["p"][k]), "soc": float(sched["soc"][k]),
                    "floor": float((sched.get("floor") or [0.0] * n)[k]),
                    "grid": None if g is None else float(g)})
    return out


def _segments(st, soc_now):
    """Consecutive steps with the same action as one segment: its start, end, action, the charge
    at its end (charge/discharge target), its floor and its largest power."""
    segs = []
    for s in st:
        a = _action(s["p"], s["grid"])
        if segs and segs[-1]["action"] == a:
            g = segs[-1]
            g["end"] = s["t"] + s["dt"]
            g["soc"] = s["soc"]
            g["floor"] = s["floor"]          # the floor where the segment ends (the plan stays above it)
            g["power"] = max(g["power"], abs(s["p"]))
            if s["grid"] is not None:       # most negative planned grid power = peak export of the segment
                g["grid"] = min(g.get("grid", 0.0), s["grid"])
        else:
            segs.append({"start": s["t"], "end": s["t"] + s["dt"], "action": a, "soc": s["soc"],
                         "floor": s["floor"], "power": abs(s["p"]),
                         "grid": s["grid"] if s["grid"] is not None else 0.0,
                         "soc_start": segs[-1]["soc"] if segs else soc_now})
    return segs


def _merge(segs, i, j):
    """Merge segment j into its neighbour i (adjacent). The merged segment ends where the later one
    ends at the later one's charge; a charge wins over a hold or discharge (it is the one that costs
    money to miss), else a discharge wins over a hold (a hold is a discharge down to its own
    charge)."""
    a, b = (segs[i], segs[j]) if i < j else (segs[j], segs[i])
    # a charge wins over everything (it costs money to miss); a sell ranks with discharge — selling
    # is revenue, so it must not be merged away in favour of a hold (1.12.4)
    rank = {"charge_grid": 4, "charge": 3, "sell": 2, "discharge": 1, "hold": 0}
    act = a["action"] if rank[a["action"]] >= rank[b["action"]] else b["action"]
    dis_like = act in ("discharge", "sell")
    m = {"start": a["start"], "end": b["end"], "action": act,
         "soc": b["soc"] if not dis_like else min(a["soc"], b["soc"]),
         "floor": b["floor"], "power": max(a["power"], b["power"]),
         "grid": min(a.get("grid", 0.0), b.get("grid", 0.0)),
         "soc_start": a["soc_start"]}
    lo = min(i, j)
    segs[lo:lo + 2] = [m]


def _fit(segs, n, protect=1):
    """At most n segments: merge the shortest one into the neighbour with the same action, else into
    the shorter neighbour. The first ``protect`` segments are never merged away: segment 0 runs
    now, and with high forecast uncertainty the next ones are the short near-term blocks (1.12.4)."""
    segs = list(segs)
    if n < 1:
        return []
    while len(segs) > n:
        if n == 1:
            _merge(segs, 0, 1)
            continue
        protect = min(max(0, protect), n - 1, len(segs) - 1)
        cand = range(protect, len(segs))
        k = min(cand, key=lambda q: segs[q]["end"] - segs[q]["start"])
        nb = [q for q in (k - 1, k + 1) if 0 <= q < len(segs)]
        same = [q for q in nb if segs[q]["action"] == segs[k]["action"]]
        tgt = same[0] if same else min(nb, key=lambda q: segs[q]["end"] - segs[q]["start"])
        _merge(segs, tgt, k)
    return segs


def _hhmm(t, step_min, round_up=False):
    lt = time.localtime(t)
    m = lt.tm_hour * 60 + lt.tm_min
    if round_up and (lt.tm_sec or t % 1 or m % step_min):
        m += step_min - (m % step_min)
    return (m // step_min * step_min) % 1440


def slot_values(seg, soc_now, max_charge_w, max_discharge_w):
    """What one slot holds for a segment: grid charging, target charge (%), discharge limit (W) and
    the charge power (W) the grid-charge current is set to."""
    a = seg["action"]
    if a in ("charge_grid", "charge"):
        tgt = max(seg["soc"], (seg.get("soc_start") or 0.0) + 1.0)
        return {"grid": a == "charge_grid", "soc": int(min(100, math.ceil(tgt))),
                "power": float(max_discharge_w), "charge_w": min(float(max_charge_w), seg["power"]),
                "sell_w": 0.0}
    if a in ("discharge", "sell"):
        # the target charge bounds how much the battery gives; the power is not capped at the predicted
        # house load (1.10.4): the battery covers what the house really uses until it reaches the
        # target, and the next re-plan spreads what is left (a capped slot left the grid covering the rest).
        # a sell segment additionally exports: sell_w is the planned feed-in (W), the inverter needs an
        # export-allowing work mode for it (1.12.4)
        tgt = max(seg["floor"], seg["soc"])
        sell_w = max(0.0, -float(seg.get("grid") or 0.0)) if a == "sell" else 0.0
        return {"grid": False, "soc": int(max(math.ceil(seg["floor"]), math.floor(tgt))),
                "power": float(max_discharge_w), "charge_w": 0.0, "sell_w": round(sell_w)}
    hold = seg.get("soc_start") if seg.get("soc_start") is not None else seg["soc"]
    return {"grid": False, "soc": int(min(100, math.ceil(hold))), "power": 0.0, "charge_w": 0.0,
            "sell_w": 0.0}


def _split_near(segs, now, step_min, max_near=3):
    """Cut segments at the boundaries now + 15 / 30 min (rounded to ``step_min``), so with high
    forecast uncertainty the near term gets its own short slots — every slot is then a fresh
    15-45 min window to do something smarter about (1.12.4). Returns (segments, protect): the
    number of near-term segments _fit must never merge away."""
    if not segs:
        return segs, 1
    base = int(now // (step_min * 60)) * step_min * 60
    bounds = []
    for k in range(1, max_near):
        b = int((base + k * 15 * 60) // (step_min * 60)) * step_min * 60
        if b > now and b not in bounds:
            bounds.append(b)
    out = []
    for g in segs:
        cuts = [b for b in bounds if g["start"] < b < g["end"]]
        if not cuts:
            out.append(g)
            continue
        start = g["start"]
        for b in cuts:
            out.append({**g, "start": start, "end": b})
            start = b
        out.append({**g, "start": start, "end": g["end"]})
    protect = max(1, min(max_near, sum(1 for g in out if g["start"] < now + 45 * 60)))
    return out, protect


def slot_plan(sched, n_slots, soc_now, now=None, max_charge_w=5000.0, max_discharge_w=5000.0,
              step_min=5, keep=None, uncertainty=0.0, keep_action=None):
    """Compile the current segment's 24 h device day into at most ``n_slots`` daily time slots.

    ``keep`` is the previous current start epoch and ``keep_action`` its action. A retained start is
    used only when the action is unchanged and the resulting daily table selects that same segment at
    ``now``; otherwise the unmodified plan is compiled. The horizon is always based on the unmodified
    current segment, never on ``keep``. Future starts round up to the next slot boundary so they cannot
    become active early. The returned ``now`` is the slot selected by the device's local time,
    including the midnight wrap.
    """
    now = time.time() if now is None else float(now)
    st = steps(sched, now)
    if not st or n_slots < 1:
        return None
    base = _segments(st, soc_now)
    horizon_end = base[0]["start"] + 24 * 3600.0

    def compile_slots(segments):
        segs = [dict(g) for g in segments]
        end = horizon_end
        segs = [g for g in segs if g["start"] < end]
        if not segs:
            return None
        segs[-1]["end"] = min(segs[-1]["end"], end)
        protect = 1
        if uncertainty >= 0.5:
            segs, protect = _split_near(segs, now, step_min)
        segs = _fit(segs, n_slots, protect=protect)
        rows_by_min = {}
        for i, g in enumerate(segs):
            m = _hhmm(g["start"], step_min, round_up=i > 0)
            old = rows_by_min.get(m)
            if old is None:
                rows_by_min[m] = (m, g)
            elif old[1] is not segs[0] and (g is segs[0] or g["start"] >= old[1]["start"]):
                rows_by_min[m] = (m, g)
        rows = list(rows_by_min.values())
        current_m = _hhmm(segs[0]["start"], step_min)
        while len(rows) < n_slots:
            k = max(range(len(rows)), key=lambda q: (rows[(q + 1) % len(rows)][0] - rows[q][0]) % 1440 or 1440)
            nxt = rows[(k + 1) % len(rows)][0]
            span = (nxt - rows[k][0]) % 1440 or 1440
            if span < 2 * step_min:
                break
            mid = (rows[k][0] + (span // 2) // step_min * step_min) % 1440
            rows.insert(k + 1, (mid, rows[k][1]))
        order = sorted(range(len(rows)), key=lambda q: rows[q][0])
        slots = []
        for q in order:
            m, g = rows[q]
            v = slot_values(g, soc_now, max_charge_w, max_discharge_w)
            v.update({"start": f"{m // 60:02d}:{m % 60:02d}", "action": g["action"]})
            slots.append(v)
        now_min = _hhmm(now, step_min)
        earlier = [i for i, q in enumerate(order) if rows[q][0] <= now_min]
        active = earlier[-1] if earlier else len(order) - 1
        current = next(i for i, q in enumerate(order)
                       if rows[q][0] == current_m and rows[q][1] is segs[0])
        result = {"slots": slots, "now": active, "current": segs[0]["start"],
                  "start_min": rows[0][0]}
        return result, current, active

    kept = [dict(g) for g in base]
    keep_t = float(keep) if keep is not None else None
    if (keep_t is not None and kept and keep_t <= kept[0]["start"]
            and 0 <= now - keep_t < 24 * 3600
            and (keep_action is None or keep_action == kept[0]["action"])):
        kept[0]["start"] = keep_t
        candidate = compile_slots(kept)
        if candidate is not None and candidate[1] == candidate[2]:
            return candidate[0]
    compiled = compile_slots(base)
    return compiled[0] if compiled is not None else None


def reserve_target(sched, soc_now, now=None):
    """Reserve-style batteries: the reserve % and whether grid charging is wanted for the step
    running now. Charge -> reserve at the step's target (the battery charges up to it), hold ->
    reserve at the charge now, discharge -> reserve at the floor (it may cover the house)."""
    st = steps(sched, now, hours=1.0)
    if not st or soc_now is None:
        return None
    s = st[0]
    a = _action(s["p"], s["grid"])
    if a in ("charge_grid", "charge"):
        return {"reserve": int(min(100, math.ceil(max(s["soc"], soc_now + 1.0)))), "grid": a == "charge_grid", "action": a}
    if a in ("discharge", "sell"):
        return {"reserve": int(max(0, math.ceil(s["floor"]))), "grid": False, "action": a}
    return {"reserve": int(min(100, math.ceil(soc_now))), "grid": False, "action": a}
