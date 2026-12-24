"""The water of the heating system as a small store of heat.

A heat pump warms the water in the pipes, radiators and buffer in half an hour; the pump then hands that heat to
the rooms for hours, while the heat pump stands still. A thermostat may already say "idle" and the pump may run in
short bursts, so neither of them tells how much heat that is. The water does: it follows

    C · dT/dt = heat made − U · (T_water − T_room)

C (how much heat a degree holds) and U (what it gives off per degree) are learned from the measured water
temperature and the heat made, over windows of twenty minutes. This is for showing where heat comes from (heat
balance, Sankey, per room); the control does not use it."""
import math

WINDOW_S, STEP_S, SAMPLE_S = 1200, 300, 45
FORGET = 0.998                          # per window: what was learned halves in about 29 hours of warm water
UP, DOWN = 4, 8                         # windows of warming up and of cooling down before it counts
C_RANGE, U_RANGE = (20e3, 40e6), (5.0, 5000.0)
WARM_K = 1.5                            # the water has to be this much warmer than the rooms to learn from it
AFTER_TAP_S = 900                       # after making hot water the sensor still sees the water of the tank


def sample(track, memory, now, t_water, heat_w, t_room, tap=False):
    """Take in one reading; ``track`` is kept between restarts, ``memory`` (a list) is not."""
    if tap:
        memory.clear()
        track["tap"] = now
        return
    if None in (t_water, heat_w, t_room) or now - track.get("tap", 0) < AFTER_TAP_S or memory and now - memory[-1][0] < SAMPLE_S:
        return
    if memory and now - memory[-1][0] > STEP_S:         # a gap says nothing about what happened in it
        memory.clear()
    memory.append((now, float(t_water), max(float(heat_w), 0.0), float(t_room)))
    track["last"] = [now, float(t_water)]
    while memory[-1][0] - memory[0][0] > WINDOW_S + STEP_S:
        memory.pop(0)
    window = [m for m in memory if m[0] >= now - WINDOW_S - SAMPLE_S]
    if now - window[0][0] < WINDOW_S - SAMPLE_S or now - track.get("window", 0) < STEP_S:
        return
    rise, warm, made = _slope(window), sum(m[1] - m[3] for m in window) / len(window), sum(m[2] for m in window) / len(window)
    if warm < WARM_K:
        return
    track["window"] = now
    old = track.get("sums") or [0.0] * 5
    # the slope in K/h and the difference in K are of the same size, so the two equations are well scaled
    x = rise * 3600.0
    track["sums"] = [FORGET * a + b for a, b in zip(old, (x * x, x * warm, warm * warm, x * made, warm * made))]
    side = "up" if made > 500.0 and rise > 0 else "down" if rise < 0 else None
    if side:
        track[side] = track.get(side, 0) + 1


def _slope(window):
    t0, n = window[0][0], len(window)
    ts, ys = [m[0] - t0 for m in window], [m[1] for m in window]
    mt, my = sum(ts) / n, sum(ys) / n
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / sum((t - mt) ** 2 for t in ts)


def learned(track):
    """{"c": J/K, "u": W/K, "tau_h", "litres"} or None as long as too little was seen."""
    s = (track or {}).get("sums")
    if not s or track.get("up", 0) < UP or track.get("down", 0) < DOWN:
        return None
    det = s[0] * s[2] - s[1] * s[1]
    if det <= 1e-6 * s[0] * s[2]:
        return None
    c, u = (s[3] * s[2] - s[4] * s[1]) / det * 3600.0, (s[4] * s[0] - s[3] * s[1]) / det
    if not (C_RANGE[0] <= c <= C_RANGE[1] and U_RANGE[0] <= u <= U_RANGE[1]):
        return None
    return {"c": c, "u": u, "tau_h": round(c / u / 3600.0, 2), "litres": round(c / 4186.0)}


def heat(track, now, t_water, t_room, tap=False):
    """What the water gives to the rooms now (W), or None when that is not known yet."""
    k = learned(track)
    if k is None or t_room is None:
        return None
    if tap or now - track.get("tap", 0) < AFTER_TAP_S:       # the sensor is busy with the tank: the water cools by itself
        if not track.get("last"):
            return None
        t0, t_last = track["last"]
        t_water = t_room + (t_last - t_room) * math.exp(-max(now - t0, 0.0) * k["u"] / k["c"])
    return None if t_water is None else k["u"] * max(float(t_water) - t_room, 0.0)


def per_room(unexplained, extra):
    """Share ``extra`` W of water heat over the rooms whose heat the model could not explain, never more than that."""
    found = [max(float(d), 0.0) for d in unexplained]
    total = sum(found)
    share = min(1.0, max(float(extra or 0.0), 0.0) / total) if total > 0 else 0.0
    return [f * share for f in found]
