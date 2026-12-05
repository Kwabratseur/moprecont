"""Control decisions for the HACS integration (fase 3) — pure python, no HA imports.

Simplified ports of the AppDaemon engine's master-thermostat gate and DHW/boiler logic:
- gate_decision(): does the plan need enough heat in the next 30 min to run the heat pump?
  Hysteresis via the persisted ``prev`` ("on"/"off"/None).
- boiler_target(): price-band boiler setpoint with a comfort floor on a cold tank.

Both are gated at the caller (actuators.py) by switch.mpc_heating_active — never called
for writing while the marker is off.
"""


def gate_decision(need_w, prev=None, gate_on_w=400.0, gate_off_w=100.0):
    """Master thermostat gate: "on" when the plan needs >= gate_on_w in the next 30 min,
    "off" below gate_off_w, otherwise keep the previous state (hysteresis)."""
    if need_w >= gate_on_w:
        return "on"
    if need_w <= gate_off_w:
        return "off"
    return prev


def master_setpoint(gate, master_temp, house_avg, offset=0.8, lower_k=0.3):
    """Setpoint for the master thermostat given the gate decision.

    on:  clearly above max(master_temp, house_avg) + offset  -> heat pump runs
    off: 1 K under min(master_temp, house_avg)               -> heat pump stops
    """
    if gate == "on":
        return round(max(master_temp, house_avg) + offset, 2)
    if gate == "off":
        return round(min(master_temp, house_avg) - 1.0, 2)
    return None


def boiler_target(bands, price, tank_temp=None, comfort_floor_c=50.0, very_cheap=0.05,
                  price_ref=0.45, min_c=45.0, max_c=60.0):
    """DHW boiler setpoint from price bands + comfort floor.

    bands: [[share, temp_c], ...] with share = upper quantile of the (normalised) price at
    which that temperature applies, e.g. [[0.15, 60], [0.35, 55], ..., [1.01, 45]].
    price is normalised against [very_cheap, price_ref]; a tank below comfort_floor_c lifts
    the target to the floor. Result is clamped to [min_c, max_c].
    """
    norm = (price - very_cheap) / max(price_ref - very_cheap, 1e-6)
    norm = min(max(norm, 0.0), 1.0)
    target = None
    for share, temp in sorted(bands, key=lambda b: b[0]):
        if norm <= share:
            target = float(temp)
            break
    if target is None:
        target = float(bands[-1][1]) if bands else min_c
    if tank_temp is not None and tank_temp < comfort_floor_c:
        target = max(target, comfort_floor_c)
    return round(min(max(target, min_c), max_c), 1)


def override_until(now, override_hours=1.0, next_pattern_change=None, max_h=12.0):
    """End of a manual zone change (AppDaemon MPCEngine.override_until): the next change in the week
    pattern, but at least ``override_hours`` and at most ``max_h`` hours ahead.

    Args:
        now: epoch seconds of the manual change.
        override_hours: minimum duration of the override.
        next_pattern_change: epoch of the next scheduled setpoint change in the week pattern, or None.
        max_h: upper bound of the override window.

    Returns:
        Epoch until which MPC leaves the zone alone.
    """
    lo = now + float(override_hours) * 3600.0
    hi = now + float(max_h) * 3600.0
    if next_pattern_change is not None and lo <= next_pattern_change <= hi:
        return float(next_pattern_change)
    return lo


def master_write_decision(now, writes, day_key=None, quota=30, override_until_ts=0.0,
                          min_interval_s=1800.0, last_write_ts=0.0):
    """May MPC write the master thermostat now? (AppDaemon master-write quota + override, mpc_engine).

    The master thermostat cloud API has a daily quota and may only be polled hourly at night, so writes
    are limited to ``quota`` per day, at most one per ``min_interval_s``, and never while a manual change
    holds (``override_until_ts``).

    Args:
        now: epoch seconds.
        writes: {"day": <iso date>, "n": <count>} persisted counter (mutated when a write is allowed).
        day_key: iso date of ``now``; when it differs from writes["day"] the counter resets.
        quota: master_max_writes per day.
        override_until_ts: manual-change hold on the master, epoch until which no write happens.
        min_interval_s: minimum time since the last write.
        last_write_ts: epoch of the last master write.

    Returns:
        (allowed, reason). When allowed, the caller must record the write (writes["n"] += 1).
    """
    if day_key is None:
        from datetime import datetime as _dt
        day_key = _dt.fromtimestamp(now).date().isoformat()
    writes = writes if isinstance(writes, dict) else {}
    if writes.get("day") != day_key:
        writes["day"] = day_key
        writes["n"] = 0
    if now < float(override_until_ts or 0.0):
        return False, "handmatige wijziging van de master thermostaat"
    if writes.get("n", 0) >= int(quota):
        return False, f"dagbudget van {quota} schrijfacties bereikt"
    if last_write_ts and now - float(last_write_ts) < float(min_interval_s):
        return False, "minder dan 30 min sinds de laatste master-schrijfactie"
    return True, None
