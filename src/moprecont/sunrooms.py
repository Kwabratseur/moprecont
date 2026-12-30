"""Trial: which way does the glass of a room look? It only watches; nothing here steers the heating.

The model gives every room the sun in the shape of the solar panels, times one learned factor g. A room with its window on the
east gets its sun at another time of the day. This module tries, for every room, a set of planes (facing and tilt), with the sun
on them from surface-solar-load-statistics, and keeps score of what each would have predicted.

A day is judged before it is learned from, so the score is always about days the learned plane had not seen. Per day the building
model runs 24 h from the measured temperatures at midnight with the measured heat, without the sun in that room. What it misses
is e; r is what one m² of window in a plane would have done, c what a constant 1 W would have done. For every plane only the sums of
their products are kept (they fade with a half-life of 45 days), which is enough to solve e = area * r + heat * c at any time.
"""
import math
import time

import numpy as np

TILTS = {90: 15, 60: 30, 30: 30}         # tilt: step between the facings (degrees)
PLANES = [(0, 0)] + [(tilt, az) for tilt, step in TILTS.items() for az in range(0, 360, step)]
FADE = 0.5 ** (1 / 45.0)                 # per day
KEEP = 60                                # judged days kept per room
MIN_LEARN = 5                            # days learned from before the first day is judged
MIN_DAYS, MIN_SUNNY = 30, 12             # judged days before a verdict
SUNNY = 0.6                              # a day with at least this share of a cloudless day
HEAT_SD = 100.0                          # W: how large a constant heat nobody knows of may well be
NOISE = 0.4                              # °C: what the model misses in a day apart from the sun
INDEPENDENT = 4.0                        # of the 24 hourly errors of a day, as many tell something new
MAX_AREA = 25.0                          # m² of glass in one room
CLEAR_MIN = 120.0                        # W/m² of a cloudless sky from which the panels tell how clear it is
WINDS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def panels(states, lat):
    """[(tilt, azimuth as a compass bearing, kW)] of the solar panels, from the site sensors of Solcast; else one field towards the
    equator. Solcast counts the azimuth from north, west positive. Second value: whether it was found."""
    out = []
    for st in states or ():
        a = getattr(st, "attributes", None) or {}
        try:
            if "solcast" not in st.entity_id or a.get("azimuth") is None or a.get("tilt") is None:
                continue
            kw = float(a.get("capacity_dc") or a.get("capacity") or 0.0)
            tilt, az = float(a["tilt"]), float(a["azimuth"])
        except (TypeError, ValueError, AttributeError):
            continue
        if kw > 0 and 0 <= tilt <= 90 and -360 <= az <= 360:
            out.append((tilt, -az % 360.0, kw))
    return (sorted(set(out)), True) if out else ([(35.0, 180.0 if lat >= 0 else 0.0, 1.0)], False)


def _surfaces(fields):
    from surface_solar_load_statistics import Surface
    return [Surface(f"p{i}", tilt, az, kw / 0.2, "panel") for i, (tilt, az, kw) in enumerate(fields)]


class Sky:
    """The radiation on level ground, worked back from the power of the solar panels."""

    def __init__(self, grid, power, fields, lat, lon):
        from surface_solar_load_statistics import SolarLoads, sun
        self.t = (np.asarray(grid, float) + 450.0).astype("datetime64[s]")
        self.lat, self.lon = lat, lon
        self.power = np.maximum(np.nan_to_num(np.asarray(power, float)), 0.0)
        self.clear = sun.clear_sky(sun.position(self.t, lat, lon)[0])
        self.tries = np.linspace(0.0, 1.2, 61)
        surfaces = _surfaces(fields)
        loads = SolarLoads(lat, lon, surfaces)
        many = np.array([sum(v["load"] for v in loads._work(surfaces, self.t, self.clear * x).values()) for x in self.tries])
        self.many = np.maximum.accumulate(many, axis=0)
        self.full = self.many[50]                                 # the panels under a cloudless sky (tries == 1)

    def clearest(self, k):
        """How the panels at their best moments of the steps ``k`` compare to a cloudless sky, or None when the sun was too low."""
        ok = k[self.clear[k] > CLEAR_MIN]
        ok = ok[self.full[ok] > 0]
        return float(np.quantile(self.power[ok] / self.full[ok], 0.9)) if len(ok) >= 8 else None

    def ground(self, scale):
        """W/m² per step. ``scale`` lifts the panels to what they would give when their figures were right."""
        out = np.zeros(len(self.t))
        for i in np.flatnonzero(self.clear > 5.0):
            out[i] = np.interp(self.power[i] * scale, self.many[:, i] + self.tries * 1e-6, self.tries) * self.clear[i]
        return out


def scale_of(clear):
    """From the clearest moment of each day to a factor for the panels: the best days were cloudless. 1 until there are some days."""
    return float(np.clip(1.0 / max(np.quantile(clear, 0.9), 1e-3), 0.6, 2.5)) if len(clear) >= 5 else 1.0


def _new():
    # sums per plane, the first one with the shape of the panels: r·r, r·c, r·e; and c·c, c·e, e·e
    k = len(PLANES) + 1
    return {"rr": [0.0] * k, "rc": [0.0] * k, "re": [0.0] * k, "cc": 0.0, "ce": 0.0, "ee": 0.0, "days": 0, "judged": []}


def _solve(s):
    """Best (strength, constant heat, squared error) for every plane; the strength is at least 0."""
    rr, rc, re = (np.asarray(s[k], float) for k in ("rr", "rc", "re"))
    cc = s["cc"] + NOISE ** 2 / HEAT_SD ** 2 * 24 / INDEPENDENT
    det = np.maximum(rr * cc - rc ** 2, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(rr > 1e-9, (re * cc - rc * s["ce"]) / det, 0.0)
    a[1:] = np.minimum(a[1:], MAX_AREA)
    a = np.maximum(a, 0.0)
    h = (s["ce"] - a * rc) / cc
    err = s["ee"] - 2 * a * re - 2 * h * s["ce"] + a * a * rr + 2 * a * h * rc + h * h * cc
    return a, h, err


def _belief(err, days):
    """Chance of every plane, from how much worse than the best one it did."""
    err = err[1:]
    noise = max(NOISE ** 2, err.min() / max(24.0 * days, 1.0))
    w = np.exp(-0.5 * (err - err.min()) / noise * INDEPENDENT / 24.0)
    return w / w.sum()


def learn(state, mc, p, data, power, fields, where, names, skip=None):
    """Judge and learn every whole day in ``data`` that was not done yet.

    Args:
        state: What earlier calls returned (a JSON-safe dict), or None.
        mc, p: The core module and the building parameters in use.
        data: fitdata.build output, 15-minute steps.
        power: Power of the solar panels (W), measured or forecast, on the same steps.
        fields: panels(...)[0]. where: (lat, lon). names: the rooms in the order of the model.
        skip: {room index: bool per step} where the glass was covered; such a day does not count for that room.
    """
    from surface_solar_load_statistics import SolarLoads, Surface
    grid = np.asarray(data["grid"], float)
    if not state or state.get("planes") != len(PLANES) or [list(f) for f in fields] != state.get("fields"):
        state = {"planes": len(PLANES), "fields": [list(f) for f in fields], "day": "", "clear": [], "rooms": {}}
    local = [time.localtime(t) for t in grid]
    dates = np.array([f"{x.tm_year:04d}-{x.tm_mon:02d}-{x.tm_mday:02d}" for x in local])
    todo = [d for d in np.unique(dates) if d > state["day"]]
    starts = []
    for d in todo:
        k = np.flatnonzero(dates == d)
        if local[k[0]].tm_hour == 0 and k[0] >= 48 and k[0] + 96 < len(grid):       # half a day before it warms up the masses
            starts.append((d, k[0]))
    if not starts:
        return state
    sky = Sky(grid, power, fields, *where)
    glass = [Surface(str(i), float(tilt), float(az), 1.0) for i, (tilt, az) in enumerate(PLANES)]
    system = mc.build_system(p)
    Ad, Bd = system
    data = dict(data, Tz_full=mc.fill_rooms(data["Tz"]))
    _, vent_w = mc.drive_rows(system, p, data)
    sun_now = np.asarray(data["S"], float)
    known = np.isfinite(data["Tz"])
    step, vent = Ad.T, Bd[:, 2:].T
    for d, i in starts:
        k = np.arange(i, i + 96)
        best = sky.clearest(k)
        if best is not None:
            state["clear"] = [*state["clear"], round(best, 3)][-KEEP:]
        ground = sky.ground(scale_of(state["clear"]))
        light = SolarLoads(*where, glass)._work(glass, sky.t[k], ground[k])
        shapes = np.column_stack([sky.power[k], *[light[g.name]["load"] for g in glass], np.ones(96)])        # (96, 1 + planes + 1)
        share = float(ground[k].sum() / max(sky.clear[k].sum(), 1.0))
        pred = mc.segment_sim(system, p, data, np.array([i]), 96)[0]
        miss = data["Tz"][k + 1] - pred                                                        # (96, rooms)
        # what the shapes do in each room: the same linear model without anything else
        n = shapes.shape[1]
        rooms = np.arange(mc.NZ)
        x = np.zeros((n * mc.NZ, mc.NX))
        did = np.empty((96, mc.NZ, n))
        now_x, now_did = np.zeros((mc.NZ, mc.NX)), np.empty((96, mc.NZ))
        into = Bd[:, 2:].T                                                                     # (rooms, states)
        into_sun = into if getattr(system, "sun", None) is None else into + system.sun.T       # part of the sun lands on the floor
        for j in range(96):
            q = np.concatenate([shapes[j, :-1, None, None] * into_sun[None], shapes[j, -1:, None, None] * into[None]])     # (n, rooms, states)
            hv = float(np.ravel(vent_w[i + j])[0])
            x = x @ step + q.reshape(-1, mc.NX) - hv * x[:, :mc.NZ] @ vent
            did[j] = x.reshape(n, mc.NZ, mc.NX)[:, rooms, rooms].T
            now_x = now_x @ step + (sun_now[i + j] * p["g"])[:, None] * into_sun - hv * now_x[:, :mc.NZ] @ vent
            now_did[j] = now_x[rooms, rooms]
        hourly = lambda a: a.reshape(24, 4, *a.shape[1:]).mean(axis=1)
        for z in range(mc.NZ):
            if known[k + 1, z].mean() < 0.95 or (skip and z in skip and np.asarray(skip[z])[k][sky.clear[k] > 5].any()):
                continue
            r, e, e_now = hourly(did[:, z]), hourly(np.nan_to_num(miss[:, z] + now_did[:, z])), hourly(np.nan_to_num(miss[:, z]))
            c, r = r[:, -1], r[:, :-1]
            s = state["rooms"].setdefault(str(names[z]), _new())
            if s["days"] >= MIN_LEARN:
                a, h, err = _solve(s)
                b = 1 + int(np.argmin(err[1:]))
                off = lambda v: round(float(np.sqrt(np.mean(v ** 2))), 3)
                h0 = s["ce"] / (s["cc"] + NOISE ** 2 / HEAT_SD ** 2 * 24 / INDEPENDENT)
                s["judged"] = [*s["judged"], [d, round(share, 2), off(e_now), off(e - h0 * c), off(e - a[0] * r[:, 0] - h[0] * c),
                                              off(e - a[b] * r[:, b] - h[b] * c)]][-KEEP:]
            for key, v in (("rr", (r * r).sum(0)), ("rc", c @ r), ("re", e @ r)):
                s[key] = [float(f"{u:.5g}") for u in np.asarray(s[key]) * FADE + v]
            for key, v in (("cc", c @ c), ("ce", c @ e), ("ee", e @ e)):
                s[key] = float(f"{s[key] * FADE + v:.6g}")
            s["days"] += 1
        state["day"] = str(d)
    return state


def summary(state, names):
    """What was learned about the rooms ``names``: the plane, how sure it is and how it did on days it had not seen."""
    if not state:
        return None
    rooms = []
    for name, s in ((n, state["rooms"][n]) for n in names if n in state["rooms"]):
        a, _, err = _solve(s)
        w = _belief(err, s["days"])
        b = int(np.argmin(err[1:]))
        tilt, _ = PLANES[b]
        turn = np.array([np.exp(1j * math.radians(az)) if ti else 0.0 for ti, az in PLANES]) @ w      # flat has no facing
        az = math.degrees(np.angle(turn)) % 360.0
        out = {"room": name, "days": s["days"], "tilt": tilt, "azimuth": round(az) % 360, "facing": WINDS[int((az + 22.5) // 45) % 8],
               "sure": round(float(abs(turn)), 2), "area_m2": round(float(a[1 + b]), 2)}
        j = np.array([v[1:] for v in s["judged"]], float).reshape(-1, 5)
        out["judged"], out["sunny"] = len(j), int((j[:, 0] >= SUNNY).sum())
        if len(j):
            rms = np.sqrt((j[:, 1:] ** 2).mean(axis=0))
            out["error"] = dict(zip(("now", "no_sun", "panels", "plane"), (round(float(v), 3) for v in rms)))
        out["verdict"] = verdict(j, out)
        rooms.append(out)
    return {"trial": True, "day": state["day"], "scale": round(scale_of(state["clear"]), 2), "panels": state["fields"], "rooms": rooms}


def verdict(j, out):
    """learning, better, same or worse: whether the plane predicts unseen days better than the model in use, than no sun at all and
    than the shape of the panels learned in the same way."""
    if out["judged"] < MIN_DAYS or out["sunny"] < MIN_SUNNY:
        return "learning"
    sq = j[:, 1:] ** 2
    others = sq[:, :3].mean(axis=0)
    if sq[:, 3].mean() > 1.05 * others[0]:
        return "worse"
    gain = sq[:, int(np.argmin(others))] - sq[:, 3]                                    # per day, against the best of the others
    sure = gain.mean() > 2.0 * gain.std(ddof=1) / math.sqrt(len(gain))
    return "better" if sure and sq[:, 3].mean() < 0.9 * others.min() else "same"
