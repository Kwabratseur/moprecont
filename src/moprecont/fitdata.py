"""Fit dataset of the HACS integration: the AppDaemon ``MPCEngine.dataset()`` on top of the 8-day
week dataset (week.py).

The nightly fit (fitpipe.py) needs more than the room temperatures: setpoints and valve states per
zone, the heat the heat pump delivered, its electric power, the supply setpoint and the measured
outlet, tap-water detection, the master thermostat, the PV estimate and the fan. All of those are
already in the week dataset (one recorder fetch, refreshed every few hours); this module maps them
to the AppDaemon keys, fills short gaps the same way and derives the heat input where the
installation has no thermal measurement.

It also holds the plausibility guard for the internal-gains input: a sensor that reads several kW
(for example a template that sums the whole household consumption, including the heat pump) makes
the model believe the house heats itself and the plan then under-heats. Values above the cap are
clipped for fitting and planning, and the health check reports it.

Pure python + numpy.
"""
import numpy as np

INTERNAL_MAX_DEFAULT = 2000.0   # W: people, cooking and appliances of a normal household rarely sit above this
DHW_THRESHOLD = 5.0             # °C/h boiler rise that counts as loading the boiler
DHW_OUTLET_K = 8.0              # outlet this far above the space-heating setpoint = loading the boiler
HEAT_NOMINAL_W = 6000.0         # level 0: heat output while the thermostats call for heat
SUPPLY_DEFAULT = 35.0


def _as_list(v):
    if not v:
        return []
    return [v] if isinstance(v, str) else [e for e in v if e]


def caps(cfg):
    """What the installation measures (AppDaemon level caps)."""
    cfg = cfg or {}
    return {"hp_thermal": bool(cfg.get("hp_capacity_kw")), "hp_electric": bool(cfg.get("hp_power")),
            "hp_internal": bool(cfg.get("hp_outlet") and (cfg.get("hp_compressor") or cfg.get("hp_power"))),
            "supply_control": bool(cfg.get("supply_setpoint"))}


MIN_COVERAGE = 0.5              # a heat measurement must cover at least half of the week to be used


def _covered(week, key):
    """True when the week has the series for at least MIN_COVERAGE of the steps and it is not all zero."""
    a = (week or {}).get(key)
    if a is None:
        return False
    a = np.asarray(a, float)
    ok = np.isfinite(a)
    return bool(ok.mean() >= MIN_COVERAGE and np.nanmax(np.abs(np.where(ok, a, 0.0))) > 0)


def heat_source(cfg, week=None):
    """Best source for the delivered heat: thermal (measured), electric (power x COP) or nominal.

    With ``week`` the choice follows the data that is really there: a configured sensor that does
    not exist (renamed entity) or never reported must not count as a measurement, otherwise the
    fit sees zero heat delivered all week.
    """
    c = caps(cfg)
    if week is None:
        return "thermal" if c["hp_thermal"] else "electric" if c["hp_electric"] else "nominal"
    if c["hp_thermal"] and _covered(week, "Qhp"):
        return "thermal"
    if c["hp_electric"] and _covered(week, "P"):
        return "electric"
    return "nominal"


HP_RUNNING_W = 300.0       # without a compressor-frequency sensor: running above this electric power


def run_col(week, cfg=None):
    """The 'is it running' signal: the compressor frequency when there is one, else the heat pump's
    electric power above hp_running_w (300 W) mapped to 30 / 0 (a frequency is not required)."""
    week = week or {}
    comp = week.get("comp")
    if comp is not None:
        return np.asarray(comp, float)
    P = week.get("P")
    if P is None:
        return None
    thr = float((cfg or {}).get("hp_running_w") or HP_RUNNING_W)
    P = np.asarray(P, float)
    return np.where(np.isfinite(P), np.where(P > thr, 30.0, 0.0), np.nan)


def data_caps(cfg, week):
    """caps() narrowed to what the week dataset really measured."""
    c = caps(cfg)
    c["hp_thermal"] = c["hp_thermal"] and _covered(week, "Qhp")
    c["hp_electric"] = c["hp_electric"] and _covered(week, "P")
    c["hp_internal"] = c["hp_internal"] and _covered(week, "outlet") and run_col(week, cfg) is not None
    return c


def internal_max(cfg):
    """Cap (W) for the internal-gains input; the option internal_gains_max, else the default."""
    try:
        v = float((cfg or {}).get("internal_gains_max") or 0)
    except (TypeError, ValueError):
        v = 0.0
    return v if v > 0 else INTERNAL_MAX_DEFAULT


def cap_internal(value, cap):
    """Clip internal gains to [0, cap] (scalar or array); NaN stays NaN."""
    if value is None:
        return None
    if np.ndim(value) == 0:
        v = float(value)
        return v if not np.isfinite(v) else float(min(max(v, 0.0), cap))
    a = np.asarray(value, float)
    return np.where(np.isfinite(a), np.clip(a, 0.0, cap), np.nan)


def internal_check(series, cap):
    """Statistics of the measured internal gains against the cap, or None without data."""
    if series is None:
        return None
    a = np.asarray(series, float)
    a = a[np.isfinite(a)]
    if len(a) < 8:
        return None
    return {"median": round(float(np.median(a))), "p95": round(float(np.percentile(a, 95))),
            "max": round(float(a.max())), "over": round(float(np.mean(a > cap)), 3), "cap": round(float(cap))}


SHOWER_DROP_K = 3.0      # tank drop within one quarter that counts as a draw (sensors resolve ~1 K:
                         # a single quantisation step of the standing loss must never look like a shower)
SHOWER_DROP_2Q = 1.0     # ... or this much in each of two consecutive quarters
SHOWER_RH_RISE = 3.0     # %RH per quarter that confirms a shower (relative humidity)
SHOWER_AH_RISE = 0.8     # g/m³ per quarter that confirms a shower (absolute humidity, preferred)


def humidity_is_absolute(h):
    """Absolute humidity (g/m³) runs ~3-25, relative (%) ~30-100: judged on the median."""
    a = np.asarray(h, float)
    a = a[np.isfinite(a)]
    return bool(a.size) and float(np.median(a)) < 28.0


def shower_power(tank, rh=None, tank_l=200.0, cold_c=10.0, reheat=None):
    """Hot-water power drawn (W per quarter) from the tank temperature drop.

    A draw cools the tank by V_drawn·(T_tank − T_cold)/V_tank, so the drawn heat per quarter is
    V_tank · ρc · drop. A quarter counts as a draw when the tank falls at least SHOWER_DROP_K in it,
    or at least SHOWER_DROP_2Q in it and in the next or previous quarter, and never while the tank
    is reheated. With the shower room's humidity (absolute g/m³ preferred, relative % also works) a
    draw only counts when the humidity rises in the same or the next quarter: a kitchen tap is not
    a shower. Missing data = 0.
    """
    t = np.asarray(tank, float) if tank is not None else None
    if t is None or t.size < 2:
        return np.zeros(0 if t is None else t.size)
    drop = np.concatenate([[0.0], -np.diff(t)])                      # K per quarter, + = cooling
    drop = np.where(np.isfinite(drop), drop, 0.0)
    two = (drop >= SHOWER_DROP_2Q) & ((np.roll(drop, -1) >= SHOWER_DROP_2Q) | (np.roll(drop, 1) >= SHOWER_DROP_2Q))
    q = np.where((drop >= SHOWER_DROP_K) | two, drop, 0.0)
    if reheat is not None:
        q = np.where(np.asarray(reheat, float) > 0.5, 0.0, q)
    if rh is not None:
        r = np.asarray(rh, float)
        thr = SHOWER_AH_RISE if humidity_is_absolute(r) else SHOWER_RH_RISE
        rise = np.concatenate([[0.0], np.diff(r)])
        rise = np.where(np.isfinite(rise), rise, np.nan)
        conf = (rise > thr) | (np.roll(rise, -1) > thr)
        if np.isfinite(rise).mean() > 0.5:
            q = np.where(conf, q, 0.0)
    return q * float(tank_l) * 4.186 * 1000.0 / 900.0               # kJ/L/K -> W


SUSPECT_W = 0.3      # weight of a step whose inputs are known to be wrong (clipped internal gains)
SUSPECT_TAIL = 8     # steps after it that still carry the error (2 h: the rooms react slowly)


def trust_weights(I_raw, cap, n):
    """Per-step weight (0..1) of the fit residuals: down-weight the steps where the internal-gains
    sensor was above its cap (the true input is unknown, typically the heat pump or EV charger in the
    sensor) and the 2 h after. Keeps the segments (no data lost) but stops them pulling the model.
    """
    w = np.ones(n)
    if I_raw is None:
        return w
    a = np.asarray(I_raw, float)
    if len(a) != n:
        return w
    bad = np.isfinite(a) & (a > cap)
    for k in np.flatnonzero(bad):
        w[k:k + SUSPECT_TAIL + 1] = np.minimum(w[k:k + SUSPECT_TAIL + 1], SUSPECT_W)
    return w


def interp(a, maxgap=8):
    """Linear interpolation over gaps of at most ``maxgap`` steps; longer gaps stay NaN."""
    a = np.array(a, float)
    ok = ~np.isnan(a)
    if ok.sum() < 2:
        return a
    idx = np.arange(len(a))
    filled = np.interp(idx, idx[ok], a[ok])
    last = np.maximum.accumulate(np.where(ok, idx, -10 ** 9))
    nxt = np.minimum.accumulate(np.where(ok, idx, 10 ** 9)[::-1])[::-1]
    return np.where(ok | ((nxt - last) <= maxgap), filled, np.nan)


def hold(a):
    """Step signals (setpoints): hold the last value; before the first one, the first one."""
    a = np.array(a, float)
    ok = ~np.isnan(a)
    if not ok.any():
        return a
    idx = np.maximum.accumulate(np.where(ok, np.arange(len(a)), 0))
    out = a[idx]
    out[:int(np.argmax(ok))] = a[int(np.argmax(ok))]
    return out


def dhw_series(week, cfg, n):
    """Fraction of each step in which the heat pump loaded the boiler instead of heating.

    Either sign is enough (AppDaemon dhw_series, on the 15-min grid): the boiler temperature rises
    faster than DHW_THRESHOLD °C/h, or the outlet runs DHW_OUTLET_K above the supply setpoint while
    the compressor runs. Falls back on the tap-water entity (binary on/off or a 0..1 value).
    """
    nan = np.full(n, np.nan)
    flags = nan.copy()
    thr = float((cfg or {}).get("dhw_threshold") or DHW_THRESHOLD)
    k = float((cfg or {}).get("dhw_outlet_k") or DHW_OUTLET_K)
    tank = week.get("tank")
    if tank is not None:
        rise = np.concatenate([[np.nan], np.diff(np.asarray(tank, float)) * 4.0])
        if np.isfinite(rise).mean() > 0.5:
            flags = np.where(np.isnan(rise), np.nan, (rise > thr).astype(float))
    out, ssp, comp = week.get("outlet"), week.get("sup_sp"), run_col(week, cfg)
    if out is not None and ssp is not None and comp is not None:
        ok = np.isfinite(out) & np.isfinite(ssp) & np.isfinite(comp)
        hot = np.where(ok, ((out - ssp > k) & (comp > 5)).astype(float), np.nan)
        flags = np.where(np.isnan(flags), hot, np.where(np.isnan(hot), flags, np.maximum(flags, hot)))
    if np.isfinite(flags).mean() > 0.5:
        return np.nan_to_num(flags, nan=0.0)
    b = week.get("dhw")
    if b is not None and np.isfinite(b).any():
        return np.nan_to_num(np.clip(np.asarray(b, float), 0.0, 1.0), nan=0.0)
    return np.zeros(n)


def heat_estimate(src, plant, Qhp, Pel, valve, sup, t_out, mc, nominal_w=HEAT_NOMINAL_W):
    """Heat delivered by the heating system (W) from the best source the installation has."""
    if src == "thermal":
        return np.nan_to_num(Qhp)
    if src == "electric":
        tw = mc.water_temp(plant, np.where(np.isnan(sup), 40.0, sup), t_out)
        return np.maximum(np.nan_to_num(Pel) - plant["standby"], 0) * mc.cop(plant, tw, t_out)
    ua = np.asarray(plant["UA"], float)
    return (np.nan_to_num(valve) @ ua) / ua.sum() * nominal_w


def build(week, cfg, house, mc, plant):
    """Week dataset -> the AppDaemon fit dataset, or None without enough room/outdoor data.

    Keys: grid, Tz (NZ columns: controlled zones, then uncontrolled rooms), sp, valve (NC columns),
    T_o, T_att, Qhp, Pel, dhw, tank, tank_sp, Tw_meas, sup_sp, S, I, Qv, solcast, price, and when
    measured fan, Qv_raw, co2, blind, master_T, master_sp, master_on; plus avail (coverage per
    source) and internal (the internal-gains check before capping).
    """
    if not week or "grid" not in week:
        return None
    cfg = cfg or {}
    grid = np.asarray(week["grid"], float)
    n = len(grid)
    nan = np.full(n, np.nan)
    col = lambda key: np.asarray(week[key], float) if key in week else nan.copy()
    zones = house.get("zones", [])
    unc = house.get("uncontrolled", [])
    if not zones:
        return None
    Tz = np.column_stack([col(f"{z['name']}|T") for z in zones] + [col(f"{u['name']}|T") for u in unc])
    sp = np.column_stack([col(f"{z['name']}|sp") for z in zones])
    valve = np.column_stack([col(f"{z['name']}|valve") for z in zones])
    T_o = col("T_o")
    if np.isnan(T_o).mean() > 0.2 and "T_o_fb" in week:
        T_o = np.where(np.isnan(T_o), col("T_o_fb") - 1.7, T_o)
    rc = run_col(week, cfg)
    comp, outlet = (np.asarray(rc, float) if rc is not None else nan.copy()), col("outlet")
    sup_sp = col("sup_sp")
    c = caps(cfg)
    av = {"thermostaten": float(np.isfinite(Tz[:, :len(zones)]).mean()),
          "buitentemperatuur": float(np.isfinite(T_o).mean())}
    if unc:
        av["ongestuurde kamers"] = float(np.isfinite(Tz[:, len(zones):]).mean())
    if c["hp_thermal"]:
        av["warmtepompvermogen"] = float(np.isfinite(col("Qhp")).mean())
    if c["hp_electric"]:
        av["elektrisch vermogen"] = float(np.isfinite(col("P")).mean())
    if c["supply_control"]:
        av["aanvoer-setpoint"] = float(np.isfinite(sup_sp).mean())
    if c["hp_internal"]:
        av["aanvoertemperatuur"] = float(np.isfinite(outlet).mean())
    I_raw = col("I")
    cap = internal_max(cfg)
    d = {"grid": grid, "Tz": Tz, "sp": sp, "valve": valve, "T_o": T_o, "T_att": col("T_att"),
         "Qhp": col("Qhp"), "Pel": col("P"), "dhw": dhw_series(week, cfg, n),
         "tank": col("tank"), "tank_sp": col("tank_sp"),
         "Tw_meas": np.where(comp > 5, outlet, np.nan), "sup_sp": sup_sp,
         "S": col("S"), "I": cap_internal(I_raw, cap), "Qv": col("Qv"),
         "solcast": week.get("solcast"), "price": col("price")}
    if week.get("tank") is not None and any((r or {}).get("shower") for r in (cfg or {}).get("rooms") or []):
        d["Sh"] = shower_power(col("tank"), col("rh_shower") if week.get("rh_shower") is not None else None,
                               float((cfg or {}).get("water_tank_l") or 200.0),
                               float((cfg or {}).get("water_cold_c") or 10.0), reheat=d["dhw"])
    if week.get("tank") is not None and (any((r or {}).get("plant") for r in (cfg or {}).get("rooms") or [])
                                         or (cfg or {}).get("plant_room")):
        from .core import mpc_core as _mc
        d["Tp"] = _mc.plant_excess(col("tank"), col("buffer") if week.get("buffer") is not None else None)
    if "fan" in week:
        d["fan"] = col("fan")
        d["Qv_raw"] = d["Qv"].copy()
        if "co2" in week:
            d["co2"] = col("co2")
    if "blind" in week:
        d["blind"] = col("blind")
    if cfg.get("master"):
        d["master_T"], d["master_sp"], d["master_on"] = col("master_T"), col("master"), col("master_on")
    # gap filling (AppDaemon fill)
    d["T_o"] = interp(d["T_o"], 16)
    if np.isnan(d["T_o"]).mean() > 0.5:
        return None
    d["sup_sp"] = hold(d["sup_sp"])
    if np.isnan(d["sup_sp"]).all():
        d["sup_sp"] = np.where(np.isfinite(outlet), outlet, SUPPLY_DEFAULT)
    d["sup_sp"] = np.where(np.isnan(d["sup_sp"]), SUPPLY_DEFAULT, d["sup_sp"])
    d["Tz"] = np.column_stack([interp(d["Tz"][:, z]) for z in range(Tz.shape[1])])
    d["sp"] = np.column_stack([hold(d["sp"][:, z]) for z in range(sp.shape[1])])
    d["valve"] = np.nan_to_num(d["valve"], nan=0.0)
    d["Qhp"] = np.nan_to_num(d["Qhp"], nan=0.0)
    # no measured window-gain sensor (solar_gain): use the PV signal itself as the sun input, so the
    # per-room factors g learn "window gain per PV watt". With S = 0 the fit could not see the sun at
    # all (g stayed at the equal prior) and the sun-per-PV ratio fell to its floor (0.05).
    if not np.isfinite(d["S"]).any() and d["solcast"] is not None:
        sc = np.asarray(d["solcast"], float)
        if len(sc) == len(d["S"]) and np.isfinite(sc).any():
            d["S"] = sc.copy()
            d["S_proxy"] = True
    d["S"] = np.nan_to_num(interp(d["S"]), nan=0.0)
    med_I = float(np.nanmedian(d["I"])) if np.isfinite(d["I"]).any() else 400.0
    d["I"] = np.where(np.isnan(d["I"]), med_I, d["I"])
    d["w"] = trust_weights(I_raw, cap, n)
    med_v = float(np.nanmedian(d["Qv"])) if np.isfinite(d["Qv"]).any() else 60.0
    d["Qv"] = np.where(np.isnan(d["Qv"]), med_v, d["Qv"])
    if not house.get("attic_sensors"):
        d["T_att"] = d["T_o"].copy()            # no attic node: the roof sees the outdoor air
    else:
        d["T_att"] = interp(d["T_att"], 16)
        with np.errstate(all="ignore"):
            d["T_att"] = np.where(np.isnan(d["T_att"]), np.nanmean(d["Tz"], axis=1) - 2, d["T_att"])
    src = heat_source(cfg, week)
    if src != "thermal":
        d["Qhp"] = heat_estimate(src, plant, d["Qhp"], d["Pel"], d["valve"], d["sup_sp"], d["T_o"], mc,
                                 float(cfg.get("heat_nominal_w") or HEAT_NOMINAL_W))
    if "co2" in d:
        fan = (cfg.get("extras") or {}).get("fan") or {}
        try:
            d["E"] = mc.co2_emission(d["co2"], d["Qv"], float(fan.get("infiltration", 45.0)),
                                     float(fan.get("volume", 268.0)), float(fan.get("co2_out", 420.0)))
        except Exception:
            pass
    d["avail"] = av
    names = [r["name"] for r in list(zones) + list(unc)]
    if any(f"Iz|{nm}" in week for nm in names):          # linked appliances: out of the shared gains, into their room
        d["Iz"] = np.column_stack([np.nan_to_num(col(f"Iz|{nm}")) for nm in names])
        d["I"] = np.maximum(d["I"] - d["Iz"].sum(axis=1), 0.0)
    d["internal"] = internal_check(I_raw, cap)
    if d["internal"] is not None and d.get("w") is not None:
        d["internal"]["down_weighted"] = round(float(np.mean(d["w"] < 1)), 3)
    d["heat_source"] = src
    d["caps"] = data_caps(cfg, week)
    return d
