"""Usual control: days on which the house is heated as it would be without the optimiser, to measure what that saves.

The rooms get their normal setpoints and the water follows the weather curve; hot water, battery and car stay as they
are. The planner keeps planning, so its forecasts of those days are those of the usual control and trust stays honest.

``step`` runs once per cycle. The days are drawn beforehand (``set_days``); a block starts by itself and ends by itself,
and the residents can end it earlier with the switch. Two limits hold whatever the days say: a maximum number of days
per calendar month, and a room that stays too cold ends the block.
"""
import datetime as dt
import time

MAX_DAYS = 6.0           # per calendar month
COLD_K = 1.0             # a room this far below its normal setpoint ...
COLD_S = 3 * 3600        # ... for this long ends the block (a morning rise takes a while)
GAP_S = 1800             # a longer hole between two cycles (restart) does not count as usual control


def set_days(st, days):
    """Store the drawn days (ISO dates). Raises ValueError for something that is not a date."""
    st["days"] = sorted({dt.date.fromisoformat(str(d)).isoformat() for d in days or []})
    return st["days"]


def block_of(days, today):
    """First day of the run of consecutive drawn days that ``today`` is in, or None."""
    if today not in days:
        return None
    d = dt.date.fromisoformat(today)
    while (d - dt.timedelta(1)).isoformat() in days:
        d -= dt.timedelta(1)
    return d.isoformat()


def step(st, on, gap_k, now=None, max_days=MAX_DAYS):
    """One cycle. Changes ``st``.

    Args:
        st: Persisted dict: ``days``, ``month``, ``used_s``, ``last``, ``started``, ``auto``,
            ``cold_since``, ``stopped``.
        on: State of the switch.
        gap_k: How far the coldest controlled room is below its normal setpoint (K), or None.
        now: Epoch seconds.
        max_days: Most days of usual control in one calendar month.

    Returns:
        (active, turn, why): whether this cycle uses usual control, what the switch has to become (True, False or None
        for leave it) and why: "start", "end", "limit", "cold" or None.
    """
    now = time.time() if now is None else float(now)
    local = dt.datetime.fromtimestamp(now)
    today, month = local.date().isoformat(), local.strftime("%Y-%m")
    if st.get("last") and st.get("month") and 0 < now - st["last"] <= GAP_S:
        st["used_s"] = float(st.get("used_s") or 0.0) + now - st["last"]
    if st.get("month") != month:
        st.update(month=month, used_s=0.0)
    st["last"] = None
    spent = float(st.get("used_s") or 0.0) >= float(max_days) * 86400.0
    block, turn, why = block_of(st.get("days") or [], today), None, None
    if not on:
        st.update(cold_since=None, stopped=False)
        if block and st.get("started") != block and not spent:
            st.update(started=block, auto=True)
            on, turn, why = True, True, "start"
        else:
            st["auto"] = False
            return False, None, None
    elif st.get("auto") and not block:
        st.update(auto=False, cold_since=None)
        return False, False, "end"
    if st.get("stopped"):                    # a stop holds until the switch has been off
        return False, False, None
    if spent:
        st.update(auto=False, cold_since=None, stopped=True)
        return False, False, "limit"
    if gap_k is not None and gap_k > COLD_K:
        st["cold_since"] = st.get("cold_since") or now
        if now - st["cold_since"] >= COLD_S:
            st.update(auto=False, cold_since=None, stopped=True)
            return False, False, "cold"
    else:
        st["cold_since"] = None
    st["last"] = now
    return True, turn, why


def plan(opt):
    """The usual control as a plan: what the optimiser compares itself with. The same dict when there is none."""
    base, res = opt.get("base"), opt.get("base_res")
    if not base or res is None or base.get("sp") is None:
        return opt
    return dict(opt, sp=base["sp"], sup=base["sup"], fan=base.get("fan"), blind=base.get("blind"), res=res,
                terms=opt.get("base_terms") or opt.get("terms"))


TEXT = {"start": "Gewone regeling begint: een vooraf gelote proefdag",
        "end": "Gewone regeling klaar: HeatMind regelt weer",
        "limit": "Gewone regeling gestopt: het maximum voor deze maand is bereikt",
        "cold": "Gewone regeling gestopt: een kamer bleef te koud. HeatMind regelt weer"}


def summary(st, active, turn, why, max_days=MAX_DAYS):
    """What the integration and the pages show."""
    return {"active": bool(active), "turn": turn, "why": why, "days": list(st.get("days") or []),
            "used_days": round(float(st.get("used_s") or 0.0) / 86400.0, 2), "max_days": float(max_days)}
