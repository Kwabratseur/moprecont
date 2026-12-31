"""The HeatMind engine core: one MPC cycle (measure, estimate, plan, decide), the outlook, fit and
bookkeeping, without Home Assistant.

A host subclasses EngineCore and provides the hooks: `_effective_cfg()` (the live configuration),
`set_states()` (a states snapshot before each cycle), `_live_states()` (fallback states), `location`
(lat, lon) and the async I/O (storage, history, services). HeatMind's ShadowEngine is that host.
"""
import logging
import datetime as _dt
import time

import numpy as np

from . import appliances as appl_mod
from . import blinds as blinds_mod
from . import control
from . import cooling as cool_mod
from . import split as split_mod
from . import criteria as crit_mod
from . import debuglog
from . import dhw as dhw_mod
from . import water as water_mod
from . import ev as ev_mod
from . import fan as fan_mod
from . import forecast as fc
from . import health as health_mod
from . import heating_water as cv_mod
from . import tap_signal as tap_mod
from . import series as hist
from . import learn as learn_mod
from . import live as live_mod
from . import outlook as outlook_mod
from . import pareto as pareto_mod
from . import plan as plan_mod
from . import presence as home_mod
from . import price as price_mod
from . import trust as trust_mod
from . import usual as usual_mod
from .const import ENT_USUAL
from .house import StatesView, build_house, effective_config, entity_list
from . import ensemble as ens_mod
from . import fitdata as fitdata_mod
from . import fitpipe as fitpipe_mod
from . import network as net_mod
from . import ring as ring_mod
from . import sources as src_mod
from . import week as week_mod

_LOGGER = logging.getLogger(__name__)


ACT_SCHEMA = 3
WEEK_REFRESH_S = 6 * 3600
DT_S = 900
PLAN_H = 36                    # plan horizon (AppDaemon: 36 h)


def migrate_act(act, house=None):
    """One-time upgrades of the persisted actuator state.

    v2: overrides and master_override before v2 were mostly false positives (own writes recorded
    after the set_temperature call) -> drop them; pred1/pred6 ring samples were stamped at the time
    the prediction was made instead of the time predicted -> drop them so the 'predicted 1 h / 6 h
    earlier' lines restart correct.
    """
    schema = int(act.get("schema") or 1)
    if schema >= ACT_SCHEMA:
        return False
    if schema == 2:
        # v3: overrides set by thermostats coming back from 'unavailable' at a restart (not people)
        act["overrides"] = {}
        act["master_override"] = 0.0
        act["schema"] = ACT_SCHEMA
        return True
    # keep an override only when it differs from what MPC itself last wrote to that zone
    # (then it was a real manual change, not one of the false positives)
    climate_of = {z["id"]: z.get("climate") for z in (house or {}).get("zones", [])}
    written = act.get("zone_last_written") or {}
    keep = {}
    for zid, ov in (act.get("overrides") or {}).items():
        last = written.get(climate_of.get(zid))
        if last is not None and abs(float(last[0]) - float(ov.get("value", 0))) >= 0.55:
            keep[zid] = ov
    act["overrides"] = keep
    act["master_override"] = 0.0
    ring = act.get("past_ring") or {}
    for k in [k for k in ring if k.endswith("|pred1") or k.endswith("|pred6")]:
        del ring[k]
    act["schema"] = ACT_SCHEMA
    return True


def _ant_entities():
    from .const import ENT_ANT_COLD, ENT_ANT_HEAT, ENT_ANT_HOURS, ENT_PRECOOL, ENT_PREHEAT
    return {"preheat": ENT_PREHEAT, "precool": ENT_PRECOOL,
            "anticipate_cold_snap": ENT_ANT_COLD, "anticipate_heatwave": ENT_ANT_HEAT, "hours": ENT_ANT_HOURS}


def _numv(v):
    if v is None:
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _f_or_none(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _glitch(state, v):
    """A temperature that cannot be: a heat pump says once in a while that its tank is 97280 °C."""
    return v is not None and (getattr(state, "attributes", None) or {}).get("unit_of_measurement") == "°C" and \
        not week_mod.TEMP_RANGE[0] <= v <= week_mod.TEMP_RANGE[1]


def _num(state):
    v = None if state is None else _numv(state.state)
    return None if _glitch(state, v) else v


def _told_by(state, attribute=None):
    """State or attribute as it is told (None when missing, unavailable or a glitch)."""
    if state is None:
        return None
    if attribute:
        return state.attributes.get(attribute)
    return None if state.state in ("unavailable", "unknown", "") or _glitch(state, _numv(state.state)) else state.state


def _told(attrs, grid):
    """Which steps a price entity's own forecast covers (the shapes forecast.price_to_series reads)."""
    grid, rows = np.asarray(grid, float), attrs.get("forecast")
    if isinstance(rows, list) and rows:
        ts = [price_mod._ts(f.get("start", f.get("datetime", f.get("time")))) for f in rows if isinstance(f, dict)]
        ts = [t for t in ts if t is not None]
        return (grid < max(ts) + 3600.0) if ts else np.zeros(len(grid), bool)
    return grid < grid[0] + 3600.0 * len(attrs.get("prices") or [])


def ev_outlook_series(evx, week, grid):
    """EV power (W) per grid step for the 7-day outlook.

    The charge plan (``extras.ev.plan`` points {t, w}) is authoritative where it covers. Without plan
    points the outlook used to fall back to zeros and was blind to the car (issue B: ev_h = 0 for all
    168 h while the charger did charge) — then last week's measured EV power at the same time of the
    week (the week dataset's "ev" series, recorded from the configured power/entity/plan sensor) is
    used instead. Beyond the plan's last point (+1 h) the existing 0 remains: extending the historical
    pattern past a controlled plan could double-count the EV load in the battery plan. Without plan
    and without the week series the result is 0, exactly as before.
    """
    grid = np.asarray(grid, float)
    evx = evx or {}
    pts = [(float(q["t"]), float(q["w"])) for q in (evx.get("plan") or []) if q.get("w") is not None]
    ev = week_mod.week_profile(week, "ev", grid, 0.0)
    if pts:
        ts = np.array([t for t, _ in pts])
        k = np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, len(pts) - 1)
        ev = np.where(grid < ts[-1] + 3600, np.array([pts[i][1] for i in k]), 0.0)
    return ev


class EngineCore:
    """One MPC cycle per call of run_cycle(); fit, outlook and bookkeeping. No I/O: see the hooks."""
    plan_passes = 3        # rounds of the plan search; 0 only evaluates the plan it starts from (bench/replay.py)
    outlook_seed = None    # the 7-day outlook draws its weather at random; a replay sets this so runs can be repeated

    PATTERN_KEEP_S = 8 * 86400

    def __init__(self, cfg, location=(52.2, 6.9)) -> None:
        self.location = location
        self.house = build_house(cfg)
        house = cfg.get("house") or {}
        self.floor_envelope = float(house.get("floor_envelope", 3.0))
        self.calibration = float(house.get("calibration", 1.0))
        self.cfg = cfg
        # configure the vendored core now: _forecast_inputs sizes Iz with mc.NZ, so the
        # topology must be set before the first run_cycle (not only inside run_shadow_plan)
        self._counter = []              # the last hours of the energy meter of the heat source, [(time, reading)]
        self._source_now = None         # what the heat source does now (_read_source)
        self._p, self._plant = plan_mod.build_model(self.house, self.floor_envelope, self.calibration)
        self._est = None
        self._last_plan = None          # plan pieces of the last cycle, for the hourly pareto
        self.last_fit = None
        self._cv_memory, self._cv_heat = [], None      # the last minutes of the heating water; what it gives (time, W)
        self._rest = []               # what the heat balance left over in the last quarter of an hour, [(time, W)]
        self._made = []               # heat made for the rooms, [(time, W)] over the last hour (_heat_told)
        self._track = {"rmse_1h": [], "rmse_1h_n": 0, "holds": {}, "probes": {}, "fitted": False}
        self._weather_daily = {}       # weather.* entity -> (ts, daily forecast list), for the 7-day outlook
        self._weather_fc = {}          # weather.* entity -> (ts, hourly forecast list); HA 2026+ heeft geen 'forecast' attribuut meer
        self._states = None            # StatesView snapshot (event loop); executor-thread mag niet lezen op hass.states
        self._cycle_ring = {}
        self._extras_cache = {}
        self._price_band = None
        self._steps_of, self._steps = None, {}      # smallest step of each room's thermometer (_sensor_steps)
        self._week = None              # 8-day measured dataset (week.py), in memory, refreshed every WEEK_REFRESH_S
        self._week_t = 0.0
        self._week_busy = False
        self._sun_tried = None         # the week the trial with the sun per room last looked at (_sun_rooms)
        self._fit_busy = False
        self._prev_model = None        # model before the last accepted fit (restore)
        self._refit_pending = None     # reason of a refit the cycle asked for (end of a learning session)
        self._learn_info = None
        self._learn_master = None
        self._dirty = False  # set from the executor thread; saved on the event loop (see coordinator)
        # persisted actuator state for the extras (fan/blinds/cooling/DHW): overrides, hysteresis,
        # season bookkeeping, comfort floor, write throttles; plus zone/master overrides, the
        # master write quota and the hourly outlook (AppDaemon parity)
        self._act = {"fan_override": 0.0, "fan_guard_until": 0.0, "fan_E": None,
                     "blind_override": 0.0, "blind_last_move": 0.0,
                     "cool_summer": False, "cool_pending": None, "cool_daily": {},
                     "cool_valves": {}, "cool_running": False, "cool_on_t": 0.0,
                     "cool_off_t": 0.0, "cool_swaps": {},
                     "split_running": {}, "split_swaps": {}, "split_on_t": 0.0, "split_off_t": 0.0,
                     "dhw_comfort_until": 0.0, "dhw_last_write": 0.0, "tank_hist": [],
                     "overrides": {}, "zone_last_written": {},
                     "master_writes": {}, "master_override": 0.0, "master_last_write": 0.0,
                     "outlook": None, "outlook_t": 0.0}

    @property
    def _plant(self):
        return self.__dict__.get("_plant_dict")

    @_plant.setter
    def _plant(self, plant):
        """Every plant that comes in (fitted, stored, restored) gets what the kind of heat source fixes."""
        self._plant_dict = src_mod.plant_for(plant, getattr(self, "cfg", None))

    # ------------------------------------------------------------------ host hooks
    def _with_units(self, cfg):
        """cfg with the units of the sensors that come in more than one (kW or W, m³ or kWh, EUR per m³)."""
        units = dict((cfg or {}).get("units") or {})
        for e in [cfg.get(k) for k in ("source_meter", "hp_power", "hp_capacity_kw", "price_gas")] + entity_list(cfg.get("internal_gains")):
            u = self._get(e, "unit_of_measurement") if e else None
            if u:
                units[e] = u
        return {**cfg, "units": units} if units else cfg

    def _effective_cfg(self):
        """The live configuration (the host merges its stored data and options). Default: self.cfg."""
        return self.cfg

    def _live_states(self):
        """States source used when no snapshot was set (set_states). Default: none."""
        return None

    def _ring_sources(self):
        """ring key -> (entity_id, attribute) voor de 48 u 'past'-ring die mpc.json voedt."""
        from .const import (CONF_BATTERY_SOC, CONF_HP_OUTLET, CONF_HP_POWER, CONF_PRICE,
                            CONF_PRICE_FALLBACK, CONF_T_OUT, CONF_T_OUT_FALLBACK)
        cfg = self.cfg or self._effective_cfg()
        src = {}
        ent = cfg.get(CONF_T_OUT) or cfg.get(CONF_T_OUT_FALLBACK)
        if ent:
            src["To"] = (ent, None)
        if cfg.get(CONF_HP_POWER):
            src["P"] = (cfg[CONF_HP_POWER], None)
        ent = cfg.get(CONF_PRICE) or cfg.get(CONF_PRICE_FALLBACK)
        if ent:
            src["price"] = (ent, None)
        if cfg.get("supply_setpoint"):
            src["sup"] = (cfg["supply_setpoint"], None)          # 'ingesteld' (readback)
        if cfg.get(CONF_HP_OUTLET):
            src["outlet"] = (cfg[CONF_HP_OUTLET], None)          # gemeten aanvoer; vult 'sup' als het setpoint ontbreekt
        if cfg.get("hp_capacity_kw"):
            src["Qhp"] = (cfg["hp_capacity_kw"], None)
        if cfg.get("dhw"):
            src["dhw"] = (cfg["dhw"], None)
        if cfg.get("ventilation"):
            src["Qv"] = (cfg["ventilation"], None)
        if cfg.get(CONF_BATTERY_SOC):
            src["bat_soc"] = (cfg[CONF_BATTERY_SOC], None)
        ex = cfg.get("extras") or {}
        fan = (ex.get("fan") or {}).get("entity")
        if fan:
            src["fan"] = (fan, "percentage")
        bl = (ex.get("blinds") or {}).get("entity")
        if bl:
            src["blind"] = (bl, "current_position")
        boiler = ex.get("boiler") or cfg.get("boiler") or {}
        if boiler.get("tank"):
            src["tank"] = (boiler["tank"], None)
        if boiler.get("entity"):
            src["tank_sp"] = (boiler["entity"], None)
        if cfg.get("buffer_temp") or ex.get("buffer_temp"):
            src["buffer"] = (cfg.get("buffer_temp") or ex.get("buffer_temp"), None)
        ev = ex.get("ev") or {}
        ev_pow = ev.get("power") or ev.get("entity") or ev.get("plan")   # measured car power (W)
        if ev_pow:
            src["ev"] = (ev_pow, None)
        if ev.get("soc"):
            src["ev_soc"] = (ev["soc"], None)
        if cfg.get("master"):
            src["master"] = (cfg["master"], "temperature")
        co2 = ((ex.get("fan") or {}).get("co2")) or ((ex.get("fan") or {}).get("co2_guard") or [None])[0]
        if co2:
            src["co2"] = (co2, None)
        # uncontrolled rooms: their sensor lives in house["uncontrolled"]; rooms[*] did not carry it,
        # so the ring only got their temperature from the periodic recorder backfill (gaps of hours)
        unc_sensor = {u.get("name"): u.get("sensor") for u in self.house.get("uncontrolled", [])}
        for room in self.house.get("rooms", []):
            nm = room.get("name")
            if not nm:
                continue
            if room.get("controlled") and room.get("climate"):
                src[f"{nm}|T"] = (room["climate"], "current_temperature")
                src[f"{nm}|sp"] = (room["climate"], "temperature")
            elif room.get("sensor") or unc_sensor.get(nm):
                src[f"{nm}|T"] = (room.get("sensor") or unc_sensor[nm], None)
        return src
    def append_ring(self, now=None, extra=None):
        """Huidige sample aan de 48 u 'past'-ring hangen (persisted; mpc.json 'past' + zone-historie).

        ``extra`` adds derived values of this cycle (plan, base, applied, ...) at the same t.
        """
        now = time.time() if now is None else float(now)
        t = int(now)
        ring = self._act.setdefault("past_ring", {})
        vals = {}
        for key, (ent, attr) in self._ring_sources().items():
            st = self._st(ent)
            v = None
            if st is not None and st.state not in ("unknown", "unavailable"):
                if key == "dhw":
                    v = 1.0 if st.state == "on" else (0.0 if st.state == "off" else _num(st))
                elif key == "fan" and st.state == "off":
                    v = 0.0
                else:
                    v = _numv(st.attributes.get(attr)) if attr else _num(st)
            vals[key] = v
        if vals.get("sup") is None and vals.get("outlet") is not None:
            vals["sup"] = vals["outlet"]
        now_ = self._read_source(self._get, self.cfg or self._effective_cfg(), now)
        vals.pop("Qhp", None)
        q, pw = now_["Qhp"], now_["P"]
        if "P" in vals or pw is not None:
            vals["P"] = pw
        if now_["F"] is not None:
            vals["F"] = round(now_["F"])
        elif src_mod.burns(self.cfg) and (self._source_now or {}).get("in_w") is not None:
            vals["F"] = self._source_now["in_w"]      # no meter: what the heat it gives must have cost
        if (self._source_now or {}).get("heat_w") is not None:
            vals["Qh"] = round(self._source_now["heat_w"])
        if q is not None and pw is not None and pw > 150 and src_mod.space(self.cfg)["type"] == "heat_pump":
            c = q / pw
            vals["cop"] = round(c, 2) if 0.8 < c < 9 else None
        for key, v in {**vals, **(extra or {})}.items():
            ring_mod.append(ring, key, t, v, now=now)
        self._dirty = True
    def _get(self, entity, attribute=None):
        """State or attribute from the snapshot (None when missing/unavailable)."""
        return _told_by(self._st(entity) if entity else None, attribute)
    def _room_temps(self, get=None):
        """{room id: (T, source, extra error K)} along each room's fallback chain (heatflows.zone_temp):
        primary thermostat/sensor, extra sensors in tiers, then the wall-box model."""
        from . import heatflows as hf_mod
        get = get or self._get
        cfg = self.cfg
        srcs = cfg.get("temp_sources") or (cfg.get("extras") or {}).get("temp_sources") or {}
        t_out = _num(self._st(cfg.get("t_out"))) if get is self._get else _f_or_none(get(cfg.get("t_out")))
        unc = {u["id"]: u.get("sensor") for u in self.house.get("uncontrolled", [])}
        fits = self._track.get("wall_fit") or {}
        out = {}
        for room in self.house["rooms"]:
            r = dict(room)
            if not r.get("controlled"):
                r["sensor"] = r.get("sensor") or unc.get(r["id"])
            out[r["id"]] = hf_mod.zone_temp(r, get, t_out, srcs.get(r["id"]) or srcs.get(r["name"]),
                                            fits.get(r["id"]))
        return out
    def _read_source(self, get, cfg, now=None):
        """What the sensors of the heat source say now, in W (None = no such sensor or no value): Qhp heat, F gas or
        heat that goes in, P electricity, level (%), burn (0/1), comp (Hz)."""
        num = lambda e: _numv(get(e)) if e else None
        unit = lambda e: get(e, "unit_of_measurement") or src_mod.unit_of(cfg, e)
        meter, metered = cfg.get("source_meter"), None
        raw = num(meter)
        if raw is not None:
            what, per = src_mod.meter_kind(cfg, unit(meter))
            if what == "power":
                metered = max(raw * per, 0.0)
            elif what == "total":
                now, seen = time.time() if now is None else now, self._counter
                if not seen or seen[-1][1] != raw:
                    seen.append((now, raw))
                    self._counter = seen = [p for p in seen if p[0] > now - 6 * 3600]
                kwh = src_mod.counter_now(seen, now)
                metered = None if kwh is None else kwh * per * 1000.0
        on = get(cfg.get("source_on")) if cfg.get("source_on") else None
        if on is not None:
            on = week_mod._burn_map((0, on, {"hvac_action": get(cfg["source_on"], "hvac_action")}))
        fuel, power, heat = src_mod.burns(cfg), cfg.get("hp_power"), cfg.get("hp_capacity_kw")
        return {"Qhp": src_mod.watts(num(heat), unit(heat), 1000.0) if heat else None, "F": metered if fuel else None,
                "P": src_mod.watts(num(power), unit(power)) if power else None if fuel else metered,
                "level": num(cfg.get("source_level")), "burn": on, "comp": num(cfg.get("hp_compressor"))}

    def _source_runs(self, get, cfg, unknown=True):
        """Is the heat source running; ``unknown`` when nothing tells."""
        runs = src_mod.running(cfg, self._read_source(get, cfg))
        return unknown if runs is None else runs

    def _asks(self, get):
        """How much the rooms ask for heat now (0..1, by the size of their radiators), None without a thermostat that tells."""
        ua = np.asarray((self._plant or {}).get("UA") or [], float)
        got = []
        for z, size in zip(self.house.get("zones", []), ua):
            e = z.get("climate")
            v = src_mod.calls_for_heat({"hvac_action": get(e, "hvac_action")}, get(e)) if e else None
            if v is None and e:
                t, sp = _numv(get(e, "current_temperature")), _numv(get(e, "temperature"))
                v = None if t is None or sp is None else float(src_mod.demand(t, sp))
            if v is not None:
                got.append((v, size))
        return sum(v * s for v, s in got) / max(ua.sum(), 1e-9) if got else None

    def _taps(self, get, cfg, runs):
        """A boiler without a tank that runs while no room asks for heat makes hot water."""
        return bool(runs and not cfg.get("dhw") and src_mod.shares_tap(cfg) and (self._asks(get) or 0.0) < 0.05)

    def _makes_hot_water(self, cfg):
        """Is the tank being warmed now: from the temperatures, and where they do not tell from the hot-water signal."""
        says = self._sstate(cfg.get("dhw")) if cfg.get("dhw") else None
        says = None if says in (None, "", "unknown", "unavailable") else says == "on"
        tank = cfg.get("dhw_tank") or ((cfg.get("extras") or {}).get("boiler") or {}).get("tank")
        runs = self._source_runs(self._get, cfg)
        return tap_mod.making_hot_water(self._track.get("tap_signal"), says, runs, time.time(),
                                        self._snum(cfg.get("hp_outlet")), self._snum(tank)) or self._taps(self._get, cfg, runs)

    def _heat_now(self, get, t_out, out_t):
        """Heat the source makes now (W), by the best method that has a value (sources.methods), the same as the nightly
        fit used. None when nothing tells; then the thermostats count, unless the water temperature says more."""
        cfg = self.cfg
        vals = self._read_source(get, cfg)
        runs, heat, how = src_mod.running(cfg, vals), None, None
        for m in src_mod.methods(cfg):
            if m == "nominal":
                asks = self._asks(get) if out_t is None else None
                heat, how = (None, None) if asks is None else (src_mod.heat_w(m, cfg, {"share": asks}), m)
                break
            if vals[src_mod.READS[m]] is None or m == "electric" and t_out is None:
                continue
            cop = 1.0
            if m == "electric":
                cop = float(plan_mod.mc.cop(self._plant, np.array([out_t if out_t is not None else 35.0]), np.array([t_out]))[0])
            heat, how = float(src_mod.heat_w(m, cfg, vals, cop, float(self._plant.get("standby", 50.0)))), m
            if m == "thermal" and runs is False:
                heat = 0.0
            break
        fuel = src_mod.burns(cfg)
        goes_in = vals["F"] if fuel else vals["P"]
        if goes_in is None and fuel and heat is not None:
            goes_in = heat / float(src_mod.space(cfg)["eta"] or 1.0)      # not metered: what this heat takes
        self._source_now = {"heat_w": None if heat is None else int(round(float(heat))), "in_w": None if goes_in is None else int(round(float(goes_in))),
                            "running": runs if runs is not None else None if heat is None else bool(heat > src_mod.BURNING_W), "known_by": how}
        return heat

    def _lasting_rest(self, now):
        """Mean of what the heat balance left over in the last 24 hours (W), without the heat the house took up or gave off
        by ending the day warmer or colder. None with less than half a day of it."""
        ring = self._act.get("past_ring") or {}
        pts = [v for t, v in ring.get("hf_rest") or [] if now - 86400 <= t <= now and v is not None]
        if len(pts) < 48:
            return None
        rise = []
        for r in self.house.get("rooms", []):
            hist = ring.get(f"{r.get('name')}|T") or []
            a, b = ring_mod.value_at(hist, now - 86400, tol=3600), ring_mod.value_at(hist, now, tol=3600)
            if a is not None and b is not None:
                rise.append(b - a)
        heavy = float(np.sum(self._p["Cz"]) + np.sum(self._p["Cm"])) / 86400.0
        return float(np.mean(pts)) - heavy * (float(np.mean(rise)) if rise else 0.0)

    def _remember_heat(self, now, watts):
        self._made = [m for m in self._made if now - 3600.0 <= m[0] <= now] + [(now, float(watts))]

    def _heat_told(self, cfg, t_out, out_t, t_room, hot_water):
        """Heat for the rooms, mean of the last hour (W): the pipes and radiators spread the bursts of the heat pump, and the
        nightly fit learned the house from the same hourly means. None when nobody measures the heat pump."""
        now = time.time()
        q = self._heat_now(self._get, t_out, out_t)
        if q is None:
            return None
        if hot_water or (None not in (out_t, t_room) and out_t < t_room - 1.0):
            q = 0.0
        self._remember_heat(now, q)
        ts = [m[0] for m in self._made] + [now + 1.0]    # every reading holds until the next one
        return sum(m[1] * (b - a) for m, a, b in zip(self._made, ts, ts[1:])) / (ts[-1] - ts[0])

    def live_heatflows(self, hass):
        """Heat balance now on the fitted model (heatflows.compute), from live HA states."""
        from . import heatflows as hf_mod
        mc = plan_mod.mc
        if self._p is None:
            return None

        def get(e, attribute=None):
            return _told_by(hass.states.get(e) if e else None, attribute)
        cfg = self.cfg
        f = lambda e: _f_or_none(get(e)) if e else None
        chain = self._room_temps(get)
        temps = {k: v[0] for k, v in chain.items() if v[0] is not None}
        self._temp_sources = {k: (v[1], v[2]) for k, v in chain.items()}
        t_out = f(cfg.get("t_out"))
        if t_out is None and cfg.get("t_out_fallback"):
            t_out = (f(cfg.get("t_out_fallback")) or 0.0) - 1.7 if f(cfg.get("t_out_fallback")) is not None else None
        att = entity_list(cfg.get("t_attic") or (cfg.get("house") or {}).get("attic"))
        t_att = f(att[0]) if att else None
        # heat pump: thermal output while running and not loading the boiler
        running = self._source_runs(get, cfg)
        out_t, sup = f(cfg.get("hp_outlet")), f(cfg.get("supply_setpoint"))
        says = get(cfg.get("dhw")) if cfg.get("dhw") else None
        says = None if says is None else says == "on"
        tank_e = cfg.get("dhw_tank") or ((cfg.get("extras") or {}).get("boiler") or {}).get("tank")
        t_tank, tap = f(tank_e), self._track.setdefault("tap_signal", {})
        if self._source_runs(get, cfg, None) is not None and tap_mod.follow(tap, time.time(), running, says, out_t, t_tank):
            self._track.pop("heating_water", None)       # what was learned with the signal the wrong way round is no good
            self._cv_memory.clear()
        dhw = tap_mod.making_hot_water(tap, says, running, time.time(), out_t, t_tank)
        if t_tank is None and None not in (out_t, sup) and running and out_t - sup > 8.0:
            dhw = True                                   # no tank to look at: much hotter than asked for is for the tap
        dhw = dhw or self._taps(get, cfg, running)
        q = self._heat_now(get, t_out, out_t)
        measured, q = q is not None, q or 0.0
        # Heat into the rooms comes from the emitters, not straight from the heat pump: with a buffer
        # (inline vessel) the pump can charge the CV water for an hour and the rooms draw on it for
        # hours after (the heat pump only circulates while the water is warm enough). So the room-side
        # heat is UA_z · (T_water − T_z) per zone whose valve is open; the difference with the heat
        # pump output is what goes into (or comes out of) the CV water.
        hp_q = 0.0 if dhw else q
        # A thermostat that says "idle" and a pump that runs in bursts hide that heat; the cooling of the water shows
        # it, so once that is learned (heating_water.py) it goes before the valves.
        now, t_room = time.time(), float(np.mean(list(temps.values()))) if temps else None
        if None not in (out_t, t_room) and out_t < t_room - 1.0:
            hp_q = 0.0                                   # water colder than the rooms warms nobody: starting up, or cooling
        if measured:
            self._remember_heat(now, hp_q)
        water = self._track.setdefault("heating_water", {})
        t_mean = None if out_t is None else out_t - (2.5 if hp_q > 500.0 else 0.0)   # it comes back about 5 K cooler
        cv_mod.sample(water, self._cv_memory, now, t_mean, hp_q, t_room, tap=bool(dhw))
        delivered = cv_mod.heat(water, now, t_mean, t_room, tap=bool(dhw))
        self._cv_heat = None if delivered is None else (now, delivered)
        if delivered is None:
            delivered = self._emitter_heat(get, temps, out_t)
        heating = hp_q if delivered is None else delivered
        el = sum((src_mod.appliance_w(f(e), get(e, "unit_of_measurement")) or 0.0) for e in entity_list(cfg.get("internal_gains")))
        el = fitdata_mod.cap_internal(el, fitdata_mod.internal_max(cfg))
        s_meas = f(cfg.get("solar_gain"))
        if s_meas is None:
            pv = getattr(self, "_pv_raw", None)
            s_meas = float(pv[0]) * float(self._plant.get("sol_ratio", 1.0)) if pv is not None and len(pv) else 0.0
        solar = float(np.sum(np.asarray(self._p["g"], float))) * s_meas
        persons = sum(1 for st in hass.states.async_all("person") if st.state == "home")
        from .const import ENT_BEZOEKERS
        people = hf_mod.people_w(persons + (f(ENT_BEZOEKERS) or 0.0), time.localtime().tm_hour)
        Tm = None
        try:
            if self._est is not None and getattr(self._est, "T", None) is not None:
                Tm = np.asarray(self._est.T, float)[mc.NZ:]
        except Exception:
            Tm = None
        res = hf_mod.compute(mc, self._p, self.house.get("rooms", []), temps, t_out, t_att, Tm,
                             qv=f(cfg.get("ventilation")) or 0.0,
                             gains={"heating": heating, "water": max(heating - hp_q, 0.0), "dhw": q if dhw else 0.0, "electric": el,
                                    "solar": solar, "people": people},
                             sources=self._temp_sources, source=src_mod.NAMES[src_mod.space(cfg)["type"]])
        if res is not None:
            res["source"] = dict(self._source_now or {}, type=src_mod.space(cfg)["type"], tap=bool(dhw))
            self._rest = [r for r in self._rest if now - 900.0 <= r[0] <= now] + [(now, float(res["storage"]))]
            lost = el * max(1.0 - float(np.atleast_1d(self._p["kI"])[0]), 0.0)
            res.update({k: round(float(v), 1) for k, v in hf_mod.split_rest(res["storage"], self._lasting_rest(now), lost).items()})
            res["hp_out"] = round(hp_q, 1)
            res["emitters"] = None if delivered is None else round(delivered, 1)
            res["cv_buffer"] = None if delivered is None else round(hp_q - delivered, 1)   # + charging, − discharging
            if tap_mod.inverted(tap):
                res["dhw_signal"] = "inverted"
            res["dhw_votes"] = [f"{what} {'right' if right else 'wrong'}" for what, right in tap.get("votes") or []]
            known = cv_mod.learned(water)
            res["cv_water"] = known and {"litres": known["litres"], "w_per_k": round(known["u"], 1), "tau_h": known["tau_h"]}
        return res
    def shower_room(self, cfg=None):
        cfg = cfg if cfg is not None else (self.cfg or {})
        return next((r for r in cfg.get("rooms") or [] if r.get("shower")), None)

    SHOWER_ALPHA = 0.1            # daily weight of a new day in the showering profile (~3 weeks memory)
    SHOWER_LOG_DAYS = 60

    def shower_payload(self):
        """Shower block for the dashboard: today's tally, recent events, the daily log, the learned
        profile and parameters. None without a shower room."""
        room = self.shower_room()
        if room is None:
            return None
        from .plan import mc
        day = dict(self._act.get("shower_day") or {})
        day.pop("q", None), day.pop("qn", None)
        return {"room": room.get("name"), "humidity": room.get("humidity"),
                "source": "tank" + (" + humidity" if room.get("humidity") else ""),
                "today": day, "events": list(self._act.get("shower_events") or [])[-40:],
                "log": list(self._act.get("shower_log") or [])[-30:],
                "profile": self._act.get("shower_profile"),
                "kS": None if self._p is None or "kS" not in self._p else round(float(np.atleast_1d(self._p["kS"])[0]), 3),
                "b": self._act.get("shower_b"),
                "zone": mc.ZONES[mc.SHOWER] if mc.SHOWER >= 0 else None}

    def _home_now(self):
        h = self._act.get("presence_hist") or []
        return None if not h else h[-1].get("present")

    def shower_forecast(self, grid):
        """Expected hot water drawn in the shower room (W) per step.

        The learned profile per quarter of the day (exponential, ~3 weeks, only days someone was
        home), seeded from last week's tank-drop series. Zero for hours the presence forecast says
        nobody is home. None without a shower room or a tank.
        """
        if self.shower_room() is None:
            return None
        prof = self._act.get("shower_profile")
        if prof is None:
            prof = self._seed_shower_profile()
            if prof is None:
                return None
            self._act["shower_profile"] = [round(float(v), 1) for v in prof]
        prof = np.asarray(prof, float)
        grid = np.asarray(grid, float)
        out = prof[((grid // 900) % 96).astype(int)]
        try:
            pf = self._presence_forecast(float(grid[0]), hours=int(len(grid) * 900 / 3600) + 2)
            base = grid[0] - grid[0] % 3600
            away = np.array([pf[int((t - base) // 3600)] is False for t in grid])
            out = np.where(away, 0.0, out)
        except Exception:
            pass
        return out

    def _seed_shower_profile(self):
        wk = self._week or {}
        if wk.get("tank") is None or wk.get("grid") is None:
            return None
        cfg = self.cfg or {}
        sh = fitdata_mod.shower_power(wk["tank"], wk.get("rh_shower"), float(cfg.get("water_tank_l") or 200.0),
                                      float(cfg.get("water_cold_c") or 10.0), reheat=None)
        g = np.asarray(wk["grid"], float)
        if sh.size != g.size or sh.size == 0:
            return None
        q = ((g // 900) % 96).astype(int)
        prof, cnt = np.zeros(96), np.zeros(96)
        np.add.at(prof, q, sh)
        np.add.at(cnt, q, 1)
        return np.where(cnt > 0, prof / np.maximum(cnt, 1), 0.0)

    def _shower_day(self, now, sh_w, dt_s):
        """Accumulate today's detections per quarter; at the day change fold the day into the profile
        (only when someone was home most of it) and append it to the shower log (estimate kWh, count)."""
        act = self._act
        day = _dt.date.fromtimestamp(now).isoformat()
        cur = act.get("shower_day")
        if cur and cur.get("date") != day:
            home = cur.get("home_n", 0) >= 0.5 * max(cur.get("n", 1), 1)
            if home and act.get("shower_profile") is not None:
                prof = np.asarray(act["shower_profile"], float)
                new = np.asarray(cur["q"], float) / np.maximum(np.asarray(cur["qn"], float), 1)
                act["shower_profile"] = [round(float(v), 1) for v in (1 - self.SHOWER_ALPHA) * prof
                                         + self.SHOWER_ALPHA * new]
            log = act.setdefault("shower_log", [])
            log.append({"date": cur["date"], "events": cur.get("events", 0), "kwh": round(cur.get("kwh", 0.0), 2),
                        "home": bool(home), "source": "tank"})
            del log[:-self.SHOWER_LOG_DAYS]
            cur = None
        if cur is None:
            cur = act["shower_day"] = {"date": day, "q": [0.0] * 96, "qn": [0] * 96, "kwh": 0.0, "events": 0,
                                       "n": 0, "home_n": 0, "on": False}
        k = int((now // 900) % 96)
        cur["q"][k] += float(sh_w)
        cur["qn"][k] += 1
        cur["n"] += 1
        cur["home_n"] += 1 if self._home_now() is not False else 0
        cur["kwh"] += float(sh_w) * dt_s / 3.6e6
        on = sh_w > 0
        if on and not cur.get("on"):
            cur["events"] += 1
            ev = act.setdefault("shower_events", [])
            ev.append([int(now), 0.0])
            cut = now - 7 * 86400
            while ev and ev[0][0] < cut:
                ev.pop(0)
        if on and act.get("shower_events"):
            act["shower_events"][-1][1] = round(act["shower_events"][-1][1] + float(sh_w) * dt_s / 3.6e6, 2)
        cur["on"] = on

    def _with_storage(self, cfg, inp, n, grid=None):
        """(plant, inp) for this cycle with the water storage of cfg['storage'] (#54): the plant gets
        its heat capacity, loss and the measured temperature now; inp the solar-collector heat and,
        for a combi tank, the tap water drawn from it. Unchanged without storage."""
        from . import storage as storage_mod
        st = storage_mod.storage_cfg(cfg)
        if st is None or self._plant is None:
            return self._plant, inp
        t_now = _num(self._st(st.get("sensor"))) if st.get("sensor") else None
        t_sup = _num(self._st(cfg.get("hp_outlet"))) if cfg.get("hp_outlet") else None
        plant = {**self._plant, **storage_mod.plant_params(cfg, t_now, t_sup)}
        inp = dict(inp or {})
        qcol = storage_mod.collector_heat(cfg, getattr(self, "_pv_raw", None), cfg.get("pv_peak_w"))
        if qcol is not None:
            import numpy as _np
            inp["Qcol"] = _np.resize(qcol, n)
        if st.get("kind") == "combi":
            # tap water comes out of the same tank: its thermal draw (the week profile of the DHW
            # heating power x a typical COP) leaves the storage, and the source no longer switches
            # between taps and heating
            week = getattr(self, "_week", None)
            if week and "dhw_P" in week and grid is not None:
                import numpy as _np
                grid = _np.asarray(grid, float)
                if len(grid) >= n:
                    dhw = week_mod.week_profile(week, "dhw_P", grid[:n], 0.0)
                    inp["Qdraw"] = _np.asarray(dhw, float) * 2.5
            inp.pop("hp_avail", None)
        return plant, inp

    def _plant_now(self):
        """Excess temperature (K) of tank + buffer over 20 °C now, for the plant room's standing loss;
        None without a plant room."""
        mc = plan_mod.mc
        if mc.PLANT < 0:
            return None
        cfg = self.cfg or {}
        ex = cfg.get("extras") or {}
        tank_e = cfg.get("dhw_tank") or (ex.get("boiler") or {}).get("tank")
        buf_e = cfg.get("buffer_temp") or ex.get("buffer_temp")
        vals = [_num(self._st(e)) for e in (tank_e, buf_e) if e]
        v = mc.plant_excess(*[x for x in vals if x is not None])
        return None if v is None else float(v)

    def _shower_now(self):
        """Hot water drawn now (W), from the tank's drop over the last quarter (a short history of
        readings is kept, so a 1 K quantisation step of the standing loss never counts), confirmed by
        the shower room's humidity rise when it has a sensor. 0 without a shower room or tank."""
        room = self.shower_room()
        cfg = self.cfg or {}
        tank_e = cfg.get("dhw_tank") or ((cfg.get("extras") or {}).get("boiler") or {}).get("tank")
        if room is None or not tank_e:
            return 0.0
        now = time.time()
        tank = _num(self._st(tank_e))
        hum_st = self._st(room.get("humidity")) if room.get("humidity") else None
        hum = _num(hum_st)
        unit = (hum_st.attributes.get("unit_of_measurement") if hum_st is not None else "") or ""
        hist = [h for h in self._act.get("shower_hist") or [] if now - h[0] <= 1800]
        prev_t = hist[-1][0] if hist else None
        hist.append([now, tank, hum])
        self._act["shower_hist"] = hist
        if tank is None:
            return 0.0
        win = [h for h in hist if now - h[0] <= 960 and h[1] is not None]
        if len(win) < 2 or now - win[0][0] < 240:
            sh = 0.0
        else:
            drop = max(h[1] for h in win) - tank                    # K over the last quarter
            sh = 0.0
            if drop >= fitdata_mod.SHOWER_DROP_K:
                sh = drop * float(cfg.get("water_tank_l") or 200.0) * 4.186 * 1000.0 / 900.0
                hums = [h[2] for h in win if h[2] is not None]
                if hum is not None and len(hums) >= 2:
                    absolute = "g/m" in unit or (unit == "" and hum < 28)
                    thr = fitdata_mod.SHOWER_AH_RISE if absolute else fitdata_mod.SHOWER_RH_RISE
                    if hum - min(hums) < thr:
                        sh = 0.0
        try:
            self._shower_day(now, sh, (now - prev_t) if prev_t else 0.0)
        except Exception as err:
            _LOGGER.debug("shower day: %r", err)
        return sh

    VENT_DECAY_S = 3600.0       # a boost (shower, cooking, fan's own logic) is assumed to fade with this

    def ventilation_forecast(self, grid, now_qv):
        """Planned ventilation (m³/h) per step: the current rate fading to the usual base rate.

        Holding the current rate for the whole horizon made one shower boost (189 m³/h) look like a
        36 h heat loss of ~0.8 kW. The base is last week's median ventilation; without a week the
        current rate is kept (old behaviour).
        """
        grid = np.asarray(grid, float)
        wk = self._week or {}
        v = np.asarray(wk.get("Qv") if wk.get("Qv") is not None else [], float)
        if not now_qv or v.size == 0 or not np.isfinite(v).any():
            return np.full(len(grid), float(now_qv or 0.0))
        base = float(np.nanmedian(v))
        dt = grid - grid[0]
        return base + (float(now_qv) - base) * np.exp(-dt / self.VENT_DECAY_S)

    def _sensor_steps(self, names):
        """Smallest step each room's thermometer showed in the last week (K): some round to half or whole degrees."""
        if self._steps_of is not self._week:
            steps = {}
            for key, v in self._week.items():
                if key.endswith("|T"):
                    d = np.diff(np.unique(np.round(np.asarray(v, float)[np.isfinite(v)], 3)))
                    steps[key[:-2]] = float(d.min()) if len(d) else 0.0
            self._steps_of, self._steps = self._week, steps
        out = np.zeros(plan_mod.mc.NZ)
        for i, nm in enumerate(names[:len(out)]):
            out[i] = self._steps.get(nm, 0.0)
        return out

    def _attic_excess(self, grid=None):
        """How much warmer the attic is than outside (K): now, or per step of ``grid``. Its sensor now, going to the mean
        of the last week in about six hours. Without a sensor 0: the nightly fit let the roof see the outdoor air."""
        cfg, wk = self.cfg or {}, self._week or {}
        zero = 0.0 if grid is None else np.zeros(len(grid))
        ent = entity_list(cfg.get("t_attic") or (cfg.get("house") or {}).get("attic"))
        if not ent or not (self.house or {}).get("attic_sensors"):
            return zero
        t_att, t_out = self._snum(ent[0]), self._snum(cfg.get("t_out"))
        usual = 0.0
        if wk.get("T_att") is not None and wk.get("T_o") is not None:
            diff = np.asarray(wk["T_att"], float) - np.asarray(wk["T_o"], float)
            usual = float(np.nanmean(diff)) if np.isfinite(diff).any() else 0.0
        now = usual if t_att is None or t_out is None else t_att - t_out
        if grid is None:
            return now
        return usual + (now - usual) * np.exp(-(np.asarray(grid, float) - float(grid[0])) / 21600.0)

    def _kalman_inputs(self, temps, t_out, inp):
        """Known heat into each room over the last step (W, NZ), for the Kalman prediction.

        Radiators: the measured heat of the last hour, shared over the rooms as in the nightly fit (split_heat). Where
        nobody measures the heat pump: UA · (T_water − T_room) per zone whose thermostat calls for heat, plus the passive
        radiators of uncontrolled rooms while the heating water flows. Sun, internal gains, linked appliances and
        ventilation from the first step of the forecast inputs.
        None when the model or the estimator is not ready (the filter then predicts without inputs).
        """
        mc = plan_mod.mc
        est, self._sun_now = self._est, None
        if est is None or est.x is None or self._p is None or self._plant is None or t_out is None:
            return None
        try:
            get = lambda e, a=None: (self._st(e).attributes.get(a) if a else self._st(e).state) \
                if e and self._st(e) is not None else None
            cfg = self.cfg or {}
            Tm = np.asarray(est.T, float)[:mc.NZ]
            tz = np.array([v if v is not None else np.nan for v in list(temps)[:mc.NZ]], float)
            tz = np.where(np.isfinite(tz), tz, Tm)
            out_t = _num(self._st(cfg.get("hp_outlet"))) if cfg.get("hp_outlet") else None
            sup = _num(self._st(cfg.get("supply_setpoint"))) if cfg.get("supply_setpoint") else None
            hot_water = self._makes_hot_water(cfg)       # then the outlet shows the water for the tank, and the rooms get none
            if out_t is not None and not hot_water:
                tw = out_t - 2.5
            else:
                tw = float(mc.water_temp(self._plant, np.array([sup if sup is not None else 35.0]),
                                         np.array([float(t_out)]))[0])
            flowing = True
            fe = cfg.get("cv_flow")
            if fe:
                fv = get(fe)
                flowing = not (fv == "off" or (_numv(fv) is not None and _numv(fv) <= 0))
            runs = self._source_runs(get, cfg, None)
            ua = np.asarray(self._plant.get("UA") or [], float)
            q = np.zeros(mc.NZ)
            valve = np.zeros(mc.NC)
            for i, z in enumerate(self.house.get("zones", [])[:mc.NC]):
                e = z.get("climate")
                says = src_mod.calls_for_heat({"hvac_action": get(e, "hvac_action")}, get(e)) if e else None
                valve[i] = says if says is not None else (tw > tz[i])
            made = self._heat_told(cfg, float(t_out), out_t, float(np.mean(tz)), hot_water) if len(ua) == mc.NC else None
            if made is not None:
                q = mc.split_heat(self._plant, [max(made - float(self._plant.get("q_loss", 0.0)), 0.0)], [tw], [tz], [valve])[0]
            elif flowing and not hot_water:
                n = min(len(ua), mc.NC)
                q[:n] = valve[:n] * ua[:n] * np.maximum(tw - tz[:n], 0.0)
                water = valve.any() or bool(runs)
                q[mc.NC:] = mc.passive_heat(self._plant, np.array(tw), tz[mc.NC:], 1.0 if water else 0.0)
            first = lambda k, d=0.0: float(np.asarray(inp[k])[0]) if inp is not None and inp.get(k) is not None \
                and len(inp[k]) else d
            sh_now = self._shower_now()
            if mc.SHOWER >= 0 and self._p is not None:
                self._act["shower_b"] = round(float(np.atleast_1d(self._p["b"])[mc.SHOWER]), 0)
            tp_now = self._plant_now()
            Iz = None if inp is None or inp.get("Iz") is None or not len(inp["Iz"]) else np.asarray(inp["Iz"][0], float)
            known, hv = mc.zone_heat_inputs(self._p, first("S"), first("I"), first("Qv", 60.0), Tm, Iz=Iz, Sh=sh_now, Tp=tp_now)
            vent = np.asarray(hv, float).ravel()[:mc.NZ] * (float(t_out) - Tm)
            known = np.asarray(known, float).ravel()[:mc.NZ]
            self._sun_now = np.asarray(self._p["g"], float) * first("S")
            self._act["kalman_in"] = {"t": int(time.time()), "ok": True,
                                      "rooms": [round(float(v)) for v in q],
                                      "radiators": round(float(q[:mc.NC].sum()), 0),
                                      "passive": round(float(q[mc.NC:].sum()), 0),
                                      "known": round(float(known.sum()), 0), "vent": round(float(vent.sum()), 0),
                                      "shower": round(float(sh_now), 0)}
            return q + known + vent
        except Exception as err:            # never let this break the cycle: fall back to no inputs
            _LOGGER.warning("Kalman inputs failed, filter runs without them this cycle: %r", err)
            self._act["kalman_in"] = {"t": int(time.time()), "ok": False, "error": repr(err)[:200]}
            return None
    def _emitter_heat(self, get, temps, t_water):
        """Heat the radiators/floor loops give to the rooms now (W), or None without a water temperature.
        Mean water temperature ≈ supply − 2.5 K (half a typical 5 K spread); a zone counts while its
        climate reports hvac_action 'heating' (no hvac_action: while the water is warmer than the room)."""
        if t_water is None:
            return None
        flow_ent = (self.cfg or {}).get("cv_flow")
        if flow_ent:                      # configured CV flow: no water moving = no radiator heat
            fv = get(flow_ent)
            if fv in ("off",):
                return 0.0
            try:
                if fv not in (None, "on") and float(fv) <= 0:
                    return 0.0
            except (TypeError, ValueError):
                pass
        ua = list((self._plant or {}).get("UA") or [])
        tw = float(t_water) - 2.5
        total = 0.0
        for i, z in enumerate(self.house.get("zones", [])):
            if i >= len(ua):
                break
            tz = temps.get(z.get("id"))
            if tz is None:
                continue
            e = z.get("climate")
            says = src_mod.calls_for_heat({"hvac_action": get(e, "hvac_action")}, get(e)) if e else None
            if says is not None and says < 0.5:
                continue
            total += float(ua[i]) * max(tw - float(tz), 0.0)
        return total
    def fit_wall_models(self):
        """Refit the wall-box models (T_room = a + b·T_box + c·T_out) on the week dataset."""
        from . import heatflows as hf_mod
        wk = self._week or {}
        srcs = self.cfg.get("temp_sources") or (self.cfg.get("extras") or {}).get("temp_sources") or {}
        fits = self._track.setdefault("wall_fit", {})
        for room in self.house.get("rooms", []):
            sc = srcs.get(room["id"]) or srcs.get(room["name"]) or {}
            if not sc.get("wall") or wk.get(f"{room['name']}|box") is None or wk.get(f"{room['name']}|T") is None:
                continue
            fit = hf_mod.fit_wall(wk[f"{room['name']}|T"], wk[f"{room['name']}|box"], wk.get("T_o", []))
            if fit:
                fits[room["id"]] = fit
        return fits
    def _zone_readings(self):
        temps, names = [], []
        self._no_reading = []          # controlled zones without a temperature: planned around, never written
        chain = self._room_temps()
        self._temp_sources = {k: (v[1], v[2]) for k, v in chain.items()}
        for room in self.house["rooms"]:
            names.append(room["name"])
            t = chain[room["id"]][0]
            if t is None and room.get("controlled"):
                self._no_reading.append(room["name"])
            # a controlled zone without a reading is planned around a placeholder; an uncontrolled room
            # without one (no sensor, or the sensor is down) is left to the Kalman filter (NaN = no
            # measurement), never fed a made-up 20 °C
            temps.append(t if t is not None else (20.0 if room.get("controlled") else float("nan")))
        sps = []
        for z in self.house["zones"]:
            st = self._st(z.get("climate")) if z.get("climate") else None
            sp = st.attributes.get("temperature") if st is not None else None
            v = _numv(sp)
            sps.append(v if v is not None else 21.0)
        return temps, sps, names
    def _is_own_write(self, entity_id, value):
        """True when the thermostat's current setpoint is what MPC itself last wrote (tado rounds to
        0.5 K). Used for the baseline: a setpoint that has not been changed since our write."""
        last = (self._act.get("zone_last_written") or {}).get(entity_id)
        return last is not None and value is not None and abs(float(last[0]) - float(value)) < 0.55
    def _preference_setpoints(self, raw_sps):
        """The wanted (comfort) setpoint per zone — never MPC's own last write.

        Order: the zone's preference number (number.mpc_heating_voorkeur_<zone> > 0); the
        thermostat's setpoint when MPC did not write it (shadow mode, a person, the schedule),
        remembered in act['zone_pref']; the remembered preference when the thermostat shows MPC's
        own write. Without any of these (an existing install right after the upgrade: every
        thermostat shows MPC's output) the preference is unknown: the zone is planned around with
        its current setpoint but NOT written (self._no_pref), and an event asks for the number.
        Stacking the plan, presence drop and offset on MPC's previous output drifted/ratcheted
        the setpoints every cycle; seeding from MPC's own history would lock that output in.
        """
        from .const import ZONE_PREF_PREFIX
        prefs = self._act.setdefault("zone_pref", {})
        self._no_pref = []
        out = []
        for i, z in enumerate(self.house.get("zones", [])):
            cur = raw_sps[i] if i < len(raw_sps) else None
            zid, ent = z["id"], z.get("climate")
            num = _num(self._st(f"{ZONE_PREF_PREFIX}{zid}"))
            if num is not None and num > 0:
                if zid in (self._act.get("no_pref_logged") or []):
                    self._act["no_pref_logged"].remove(zid)
                if prefs.get(zid) != num:
                    prefs[zid] = float(num)
                    self._dirty = True
                out.append(float(num))
                continue
            if cur is not None and not (ent and self._is_own_write(ent, cur)):
                if prefs.get(zid) != cur:
                    prefs[zid] = float(cur)
                    self._dirty = True
                out.append(float(cur))
                self._record_pattern(zid, float(cur))
                continue
            pat = self._week_pattern(zid)
            if pat is not None:            # week pattern: the preference at this time last week
                if prefs.get(zid) != pat:
                    prefs[zid] = pat
                    self._dirty = True
                out.append(pat)
                self._record_pattern(zid, pat)
                continue
            if prefs.get(zid) is not None:
                out.append(float(prefs[zid]))
                self._record_pattern(zid, float(prefs[zid]))
                continue
            self._no_pref.append(z["name"])
            logged = self._act.setdefault("no_pref_logged", [])
            if zid in logged:                # once per zone, not every cycle (keeps the event log useful)
                out.append(float(cur) if cur is not None else 20.0)
                continue
            logged.append(zid)
            self.event(f"voorkeur {z['name']} onbekend (thermostaat toont de laatste MPC-waarde): "
                       f"zone wordt niet gestuurd tot number.mpc_heating_voorkeur_{zid} is ingesteld "
                       f"of de thermostaat met de hand/het schema wordt gezet")
            out.append(float(cur) if cur is not None else 20.0)
        return out
    def _record_pattern(self, zid, value, now=None):
        """Remember the preference that was in force (not a fixed number, not a manual override) per
        15 min for 8 days: next week this time it is the zone's preference (AppDaemon sp_pattern)."""
        if zid in (self._act.get("overrides") or {}):
            return                         # a manual change counts until the next pattern step, not for next week
        now = time.time() if now is None else float(now)
        h = self._act.setdefault("pref_hist", {}).setdefault(zid, [])
        t = int(now // DT_S * DT_S)
        if h and h[-1][0] == t:
            h[-1][1] = round(float(value), 2)
        else:
            h.append([t, round(float(value), 2)])
        cut = now - self.PATTERN_KEEP_S
        while h and h[0][0] < cut:
            h.pop(0)
    def _week_pattern(self, zid, now=None):
        """The preference at this time last week (within 30 min), or None."""
        now = time.time() if now is None else float(now)
        h = (self._act.get("pref_hist") or {}).get(zid) or []
        target = now - 7 * 86400
        best = None
        for t, v in h:
            if abs(t - target) <= 1800 and (best is None or abs(t - target) < abs(best[0] - target)):
                best = (t, v)
        return None if best is None else float(best[1])
    def event(self, text, now=None):
        """Gebeurtenis voor het dashboard (mpc.json 'events', AppDaemon MPCEngine.event).
        Dezelfde tekst direct na elkaar wordt niet herhaald."""
        now = time.time() if now is None else float(now)
        ev = self._act.setdefault("events", [])
        if ev and ev[-1].get("text") == text:
            ev[-1]["t"] = int(now)
        else:
            ev.append({"t": int(now), "text": str(text)})
        del ev[:-50]
        self.debug(f"event: {text}")
        self._dirty = True
    def set_states(self, snap):
        """Snapshot van hass.states, gezet vanaf de event loop vóór run_cycle (executor-thread)."""
        self._states = StatesView(snap)
    def _st(self, entity_id):
        if not entity_id:
            return None
        if self._states is not None:
            return self._states.get(entity_id)
        live = self._live_states()
        return live.get(entity_id) if live is not None else None
    def _weather_ent(self, cfg):
        t_out_ent = cfg.get("t_out")
        return cfg.get("weather") or (t_out_ent if (t_out_ent or "").startswith("weather.") else None)
    def _weather_attrs(self, cfg):
        """Weather-entity attributen; 'forecast' valt terug op de cache uit weather.get_forecasts."""
        ent = self._weather_ent(cfg)
        wst = self._st(ent) if ent else None
        attrs = dict(wst.attributes) if wst is not None else {}
        if not attrs.get("forecast") and ent:
            cached = self._weather_fc.get(ent)
            if cached and cached[1]:
                attrs["forecast"] = cached[1]
        return attrs
    def _forecast_inputs(self, n):
        """Per-step inputs from weather/price/solcast entity attributes (constants on failure).

        The price series beyond the published day-ahead prices is filled by the fitted ridge price
        model (price_mod.price_fill) when one was fitted with the nightly fit; wind comes from the
        weather forecast attributes.
        """
        cfg = self.cfg
        now = time.time()
        grid = np.arange(now, now + n * plan_mod.mc.DT, plan_mod.mc.DT, dtype=float)
        wf_attrs = self._weather_attrs(cfg)
        t_meas = _num(self._st(cfg.get("t_out")))
        if t_meas is None and cfg.get("t_out_fallback"):
            t_meas = _num(self._st(cfg.get("t_out_fallback")))
        t_out_series = fc.weather_to_t_out(wf_attrs, grid, measured=t_meas)
        pst = self._st(cfg.get("price")) if cfg.get("price") else None
        price_series = fc.price_to_series(pst.attributes if pst else {}, grid, default=0.30)
        market_entity = (cfg.get("price_model") or {}).get("market")
        mst = self._st(market_entity) if market_entity else None
        market_values, market_known, market_pts = price_mod.market_series(
            (getattr(mst, "attributes", {}) or {}).get("prices") or [], grid
        ) if mst is not None else (None, None, [])
        market_active = False
        if mst is not None and np.any(market_known):
            market_now = _numv(self._snum(market_entity))
            buy_now = _numv(self._snum(cfg.get("price")))
            if market_now is None:
                market_now = float(market_values[np.flatnonzero(market_known)[0]])
            if buy_now is not None and market_now is not None:
                offset = float(buy_now - market_now)
                if np.isfinite(offset):
                    price_series = np.where(market_known, market_values + offset, price_series)
                    market_active = True
        model = (self._track.get("price_model") or {})
        if model.get("coef"):
            hourly = np.arange(now, now + 8 * 86400, 3600.0)
            wpts = [(t, v) for f in (wf_attrs.get("forecast") or [])
                    for t, v in [(price_mod._ts(f.get("datetime")), _numv(f.get("wind_speed")))]
                    if t is not None and v is not None]
            dpts = [(t, v) for f in (wf_attrs.get("daily") or [])
                    for t, v in [(price_mod._ts(f.get("datetime")), _numv(f.get("wind_speed")))]
                    if t is not None and v is not None]
            wind_h = price_mod.wind_series(wpts, dpts, hourly)
            base_pts = [(t, v) for t, v in zip(
                np.arange(now, now + len(price_series) * plan_mod.mc.DT, plan_mod.mc.DT), price_series)]
            market = price_mod.market_points((pst.attributes.get("prices") if pst else None) or [])
            market_until = (max(t for t, _ in market) + 3600.0) if market else None
            if market_active:
                base_pts = market_pts
                market_until = market_pts[-1][0] + 3600.0
            price_series, _p10, _p90, _known, _ku = self._price_band = price_mod.price_fill(
                grid, price_series, model, base_pts, market_until,
                flat_tail_h=price_mod.PRICE_DEFAULTS["flat_tail_h"],
                wind=np.interp(grid, hourly, wind_h, left=wind_h[0] if len(wind_h) else np.nan,
                               right=np.nan),
                sun_kw=np.interp(grid, np.arange(now, now + 8 * 86400, 3600.0),
                                 fc.solcast_to_solar(wf_attrs, np.arange(now, now + 8 * 86400, 3600.0), default=0.0) / 1000.0,
                                 left=0.0, right=0.0),
                temp=t_out_series, known_mask=market_known if market_active else None)
        sst = self._st(cfg.get("solcast_now")) if cfg.get("solcast_now") else None
        solar_series = fc.solcast_to_solar(sst.attributes if sst else {}, grid, default=0.0)
        # BJReplay Solcast: the 'now' sensor has no forecast attribute; take the day sensors
        # (detailedForecast, p50) the 7-day outlook already uses
        # (detailedForecast, p50) the 7-day outlook already uses. Only into the plan once the fit has
        # learned the window-sun per PV watt (sol_ratio_h); before that it is shown, not used.
        self._pv_raw = np.asarray(solar_series, float)
        if not np.any(np.asarray(solar_series, float) > 0):
            try:
                bands = self._pv_bands(cfg, grid)
                if bands is not None:
                    self._pv_raw = np.nan_to_num(np.asarray(bands[0], float))
                    if (self._plant or {}).get("sol_ratio_h") or not cfg.get("solar_gain"):
                        solar_series = self._pv_raw
            except Exception:
                pass
        # PV watts -> window gains with the fitted sun-per-PV ratio (per hour of the day), the basis
        # the building model was fitted on (solar_gain); 1.0 until the first fit measured it
        solar_series = plan_mod.mc.solar_gain_forecast(self._sun_plant(cfg), grid, solar_series)
        # internal gains: the sum of the configured sensors (one entity or a list)
        internal = sum((src_mod.appliance_w(_num(self._st(e)), self._get(e, "unit_of_measurement")) or 0.0) for e in entity_list(cfg.get("internal_gains")))
        internal = fitdata_mod.cap_internal(internal, fitdata_mod.internal_max(cfg))
        # sensors with a forecast attribute (HAEO load outputs, HAFO forecasts): a series per step
        try:
            from . import companions
            src = self._states if self._states is not None else self._live_states()
            ser = companions.internal_series(self._st, entity_list(cfg.get("internal_gains")), grid,
                                             internal, cap=fitdata_mod.internal_max(cfg),
                                             pairs=companions.forecast_map(src.async_all("sensor")))
            if ser is not None:
                internal = ser
        except Exception:
            pass
        vent = self._st(cfg.get("ventilation")) if cfg.get("ventilation") else None
        ventilation = _num(vent) or 0.0          # was _numv(State) -> always None -> 0 m³/h
        inp = fc.make_forecast_inputs(grid, t_out_series, price_series, solar_series,
                                      internal=internal, ventilation=ventilation)
        inp["T_att"] = inp["T_o"] + self._attic_excess(grid)
        # gas price series (issue #109): from its own entity when configured, else a fixed ratio
        # of the electricity price (the bench uses 0.5)
        gas_e = cfg.get("price_gas")
        gst = self._st(gas_e) if gas_e else None
        # its forecast, else the price it shows now; in EUR per kWh, whatever unit it comes in
        gas_series = fc.price_to_series(gst.attributes if gst else {}, grid, default=_num(gst) if _num(gst) is not None else float("nan"))
        gas_series = gas_series * src_mod.price_per_kwh((gst.attributes.get("unit_of_measurement") if gst else None)
                                                        or src_mod.unit_of(cfg, gas_e), cfg)
        self._fuel_price = "sensor"
        if not np.isfinite(gas_series).any():
            fixed = src_mod.fixed_price(cfg)
            self._fuel_price = "fixed" if cfg.get("fuel_price") else "ratio" if fixed is None else "assumed"
            gas_series = price_series * float(cfg.get("price_gas_ratio", 0.5)) if fixed is None else np.full(len(price_series), fixed)
        inp["price_gas"] = gas_series
        inp["Qv"] = self.ventilation_forecast(grid, ventilation)
        sh = self.shower_forecast(grid)
        if sh is not None:
            inp["Sh"] = sh
        tp = self._plant_now()
        if tp is not None:
            inp["Tp"] = np.full(len(grid), tp)     # tank and buffer hold their temperature roughly
        try:
            self._apply_appliance_links(inp, grid)
        except Exception:
            pass                       # learned links are a refinement; never break the plan
        return inp, grid
    def _appl(self):
        return self._act.setdefault("appl", {"decisions": {}, "meta": {}, "results": {}, "appliances": {},
                                             "fan_bands": {}, "n": 0, "n_hist": []})
    def appliance_links(self):
        """Accepted appliance links, live from the states snapshot."""
        return appl_mod.links(self._appl(), lambda e: self._state(e) if self._states is not None else None)
    def _apply_appliance_links(self, inp, grid):
        """Accepted links into the plan: a warming appliance's live power moves out of the shared
        internal gains into its room; a cooling link (window, hood, fan) is a negative input in its
        room (learned contrast x the room's conductance). Both fade over 2 h along the horizon."""
        st = self._act.get("appl") or {}
        self.house["appliance_links"] = []
        if not any(v == "accepted" for v in (st.get("decisions") or {}).values()):
            return
        mc = plan_mod.mc
        rooms = [r["id"] for r in self.house.get("rooms", [])]
        G = np.zeros(mc.NZ)
        if self._p is not None:
            for a, b, g, _k in mc.network_edges(self._p):
                for n in (a, b):
                    if isinstance(n, int) and n < mc.NZ:
                        G[n] += g
        links = self.appliance_links()
        names = {r["id"]: r.get("name") for r in self.house.get("rooms", [])}
        # the nightly fit has to know the same heat, or it ends up in the room twice: as the appliance and as a constant
        self.house["appliance_links"] = appl_mod.fit_links(links, names)
        Iz0, moved = appl_mod.zone_heat(links, rooms[:mc.NZ], G)
        n = len(grid)
        fade = np.exp(-np.arange(n) * DT_S / 7200.0)
        inp["Iz"] = np.asarray(inp["Iz"], float) + fade[:, None] * np.asarray(Iz0, float)[None, :]
        inp["I"] = np.maximum(np.asarray(inp["I"], float) - moved * fade, 0.0)
    def _supply_baseline(self, n, grid):
        """Per-step supply baseline: the weather-compensated stooklijn sensor (supply_baseline) when
        configured, else the constant default. This is what "normal" heating would do (AppDaemon
        MPCEngine.baseline)."""
        ent = self.cfg.get("supply_baseline")
        if ent:
            st = self._st(ent)
            v = _numv(st.state) if st is not None else None
            if v is not None:
                fc_attr = st.attributes.get("forecast") if st else None
                if fc_attr:
                    pts = [(price_mod._ts(f.get("datetime") or f.get("start")), _numv(f.get("temperature") or f.get("value")))
                           for f in fc_attr]
                    pts = [(t, v) for t, v in pts if t is not None and v is not None]
                    if pts:
                        pts.sort()
                        return np.interp(grid, [p[0] for p in pts], [p[1] for p in pts], right=pts[-1][1])
                return np.full(n, float(v))
        return None
    def _supply_k(self, cfg):
        """k per controlled zone (supply.learn_k) from the 8-day dataset, refreshed every 6 hours."""
        from . import supply as sup_mod
        from .plan import mc
        st = self._track.get("supply_k") or {}
        if st.get("t") and time.time() - float(st["t"]) < 6 * 3600:
            return st
        if not self._week:
            return st
        try:
            d = fitdata_mod.build(self._week, cfg, self.house, mc, self._plant or {})
        except Exception:   # noqa: BLE001
            d = None
        if not d:
            return st
        ks, ns = sup_mod.learn_k(d, len(self.house.get("zones", [])))
        st = {"t": time.time(), "k": ks, "n": ns,
              "zones": [z.get("id") for z in self.house.get("zones", [])]}
        self._track["supply_k"] = st
        return st

    def _demand_baseline(self, cfg, curve, sps, inp, n):
        """Lowest supply (moprecont 1.9): the water the most demanding room needs as the supply
        baseline, never above the weather curve. supply_mode 'curve' keeps the curve only."""
        from . import supply as sup_mod
        from .const import ENT_LOWEST_SUPPLY
        self._supply_info = None
        if str(cfg.get("supply_mode") or "demand") == "curve" or not cfg.get("supply_setpoint") \
                or self._state(ENT_LOWEST_SUPPLY) == "off":
            return curve
        st = self._supply_k(cfg)
        k = st.get("k") or []
        if not any(v is not None for v in k):
            return curve
        t_o = np.resize(np.asarray((inp or {}).get("T_o", [10.0]), float), n)
        sp = np.array([float(v) if v is not None else np.nan for v in sps[:len(k)]])
        active = [bool(np.isfinite(v) and v > 12.0) for v in sp]
        water = sup_mod.needed_water(np.nan_to_num(sp, nan=18.0), t_o, k, active,
                                     float(cfg.get("supply_margin_k") or sup_mod.MARGIN_K))
        if water is None:
            return curve
        need = sup_mod.to_setpoint(water, self._plant, t_o)
        if curve is None:              # no weather-curve sensor: the plan's default is the upper limit
            curve = np.full(n, float(plan_mod.DEFAULT_SUPPLY))
        out = sup_mod.baseline(curve, need, float(cfg.get("supply_lowest_c") or sup_mod.LOWEST_C),
                               above_k=float(cfg.get("supply_above_curve_k") or 0.0))
        out = np.minimum(out, float((cfg.get("supply_limits") or plan_mod.SUPPLY_LIMITS)[1]))
        zid = [z.get("id") for z in self.house.get("zones", [])]
        lead = None
        best = -1e9
        for z, kz in enumerate(k):
            if kz is not None and z < len(sp) and active[z]:
                w = sp[z] + kz * max(sp[z] - float(t_o[0]), 0.0)
                if w > best:
                    best, lead = w, zid[z] if z < len(zid) else z
        self._supply_info = {"k": k, "n": st.get("n"), "lead": lead, "need_now": round(float(need[0]), 1),
                             "curve_now": None if curve is None else round(float(np.asarray(curve)[0]), 1),
                             "base_now": round(float(np.asarray(out)[0]), 1)}
        return out

    def run_cycle(self) -> dict:
        """One shadow cycle. Never raises — a failed plan degrades to diagnostics only."""
        t_cycle, out = time.time(), None
        try:
            out = self._run_cycle()
            return out
        finally:
            self._act["cycle_s"] = round(time.time() - t_cycle, 1)
            for line in debuglog.cycle_lines(self, out, self._act["cycle_s"]):
                self.debug(line)

    def debug(self, text, level="info"):
        """A line for the debug log: the last 24 hours in the diagnostics, and Home Assistant's own log when that is on."""
        _LOGGER.debug("%s", text)
        debuglog.add(self._act, text, level)
    def _run_cycle(self) -> dict:
        cfg = self._effective_cfg()
        self._plant = self._plant               # the kind of heat source can have been changed in the settings
        # explicit None checks: 0.0 °C outside or a price of exactly 0 are real values
        t_out = _num(self._st(cfg.get("t_out")))
        if t_out is None and cfg.get("t_out_fallback"):
            t_out = _num(self._st(cfg.get("t_out_fallback")))
        if t_out is None:
            t_out = 10.0
        price = _num(self._st(cfg.get("price")))
        if price is None and cfg.get("price_fallback"):
            price = _num(self._st(cfg.get("price_fallback")))
        if price is None:
            price = 0.30
        temps, sps, names = self._zone_readings()
        sps = self._preference_setpoints(sps)
        sps = self._presence_adjust(sps, cfg)
        sps = self._controls_adjust(sps, cfg)
        sps = self._felt_adjust(sps, temps, t_out, cfg)
        sps = self._backup_adjust(sps, cfg)
        try:
            plan_h, term_scale = self._snap_horizon(cfg)
            n = int(plan_h * plan_mod.STEPS_PER_H)
            inp, grid = self._forecast_inputs(n)
            if inp and inp.get("price") is not None:     # the raw grid price per step, for the battery re-plan
                self._price_q = (np.asarray(grid, float).copy(), np.asarray(inp["price"], float).copy())
            inp = self._joint_price(cfg, inp, grid)
            sup_base = self._supply_baseline(n, grid)
            usual = self._usual_step(cfg, temps, sps)
            if not usual["active"]:                  # usual control follows the weather curve itself
                sup_base = self._demand_baseline(cfg, sup_base, sps, inp, n)
            ctx, cr = self._plan_ctx(cfg, grid, sps, inp, price)
            if ctx is not None:
                # in summer nobody wants the heat that is left in the building: valued as in winter, it kept the blinds open
                ctx["term_scale"] = 0.0 if self._act.get("cool_summer") else term_scale
            init = self._shift_decisions() if getattr(self, "_plan_h", PLAN_H) == plan_h else None
            self._plan_h = plan_h
            plant_run, inp = self._with_storage(cfg, inp, n, grid)
            if self._est is not None and self._week is not None:
                self._est.set_resolution(self._sensor_steps(names))
            q_known = self._kalman_inputs(temps, t_out, inp)
            out = plan_mod.run_shadow_plan(self.house, self.floor_envelope, self.calibration,
                                           temps, sps, t_out, t_out + self._attic_excess(), price=price,
                                           horizon_h=plan_h, est=self._est, p=self._p,
                                           plant=plant_run, inp=inp, grid=grid, sup_base=sup_base,
                                           d_slow=self._persistent_disturbance(names),
                                           init=init,
                                           supply_control=bool(cfg.get("supply_setpoint")),
                                           ctx=ctx, weights=(cr or {}).get("w"),
                                           q_known=q_known, q_sun=self._sun_now, passes=self.plan_passes)
            self._criteria = cr
            self._est, self._p = out["est"], out["p"]
            self._fit_new_method()
            self._plant = {k: v for k, v in (out["plant"] or {}).items() if not str(k).startswith("storage_")}
            dec = (out.get("plan") or {}).get("decisions")
            self._prev_dec = (dec, time.time()) if dec else None
            if usual["active"]:
                out["plan"] = usual_mod.plan(out.get("plan") or {})
                self._learn_info, self._learn_master = None, None
            else:
                self._apply_learning(out, inp, grid, price, cfg)
            self._opt_now = out.get("plan") or {}
            try:
                self._last_upper = np.asarray((out.get("ctx") or {}).get("upper"), float)[0]
            except Exception:
                self._last_upper = None
            summary = plan_mod.plan_summary(out, names, grid=grid)
            summary["usual"] = usual
            summary["gate_veto"] = None if usual["active"] else self._gate_veto(out, temps, cfg, inp)
            summary["supply"] = getattr(self, "_supply_info", None)
            summary["felt"] = getattr(self, "_felt_info", None)
            inp_p = (inp or {}).get("price")
            inp_t = (inp or {}).get("T_o")
            inp_s = getattr(self, "_pv_raw", None)
            if inp_s is None:
                inp_s = (inp or {}).get("S")
            inp_g = (inp or {}).get("price_gas")
            summary["inp_series"] = {
                "price": [round(float(v), 3) for v in inp_p[:len(grid)]] if inp_p is not None else None,
                "price_gas": [round(float(v), 3) for v in inp_g[:len(grid)]] if inp_g is not None else None,
                "T_o": [round(float(v), 1) for v in inp_t[:len(grid)]] if inp_t is not None else None,
                "pv": [round(float(v), 0) for v in inp_s[:len(grid)]] if inp_s is not None else None}
            summary["no_reading"] = list(getattr(self, "_no_reading", []) or [])
            summary["no_pref"] = list(getattr(self, "_no_pref", []) or [])
            summary.update({"t_out": t_out, "price": price,
                            "measured": {nm: (round(t, 2) if t is not None and t == t else None) for nm, t in zip(names, temps)},
                            "setpoints": {z["name"]: (round(s, 2) if s is not None else None) for z, s in zip(self.house["zones"], sps)},
                            "fit": self.last_fit,
                            "presence": self._act.get("presence"),
                            "goals": self._goals_block(cfg)})
            summary["learning"] = learn_mod.payload(
                self._track, getattr(self, "_learn_info", None), self._learn_auto_cfg(),
                self._mpc_active(), self._plant,
                ((getattr(self, "_prev_model", None) or {}).get("fit") or {}).get("time"))
            try:   # learned solar gain factor per room (share of the window-sun input, model order)
                g = self._p.get("g") if self._p is not None else None
                ratio = float((self._plant or {}).get("sol_ratio", 1.0))
                summary["learning"]["solar_g"] = None if g is None else {
                    "rooms": [r["name"] for r in self.house.get("rooms", [])],
                    "g": [round(float(v), 4) for v in g], "sol_ratio": round(ratio, 3),
                    "sol_ratio_h": (self._plant or {}).get("sol_ratio_h")}
            except Exception:
                pass
            summary["learning"]["sun_rooms"] = self._sun_rooms(cfg)
            try:
                summary["learning"]["shower"] = self.shower_payload()
                summary["learning"]["learned"] = learn_mod.learned_overview(
                    self._track, self._plant, self._p, self._act, self.house.get("rooms"), self.house.get("zones"),
                    self._track.get("price_model"), self.appliance_links() if hasattr(self, "appliance_links") else None,
                    ((self._track.get("outlook_state") or {}).get("outlook_cal")) or None)
            except Exception as err:
                _LOGGER.debug("learned overview: %r", err)
            summary["learning"]["master_margin"] = learn_mod.master_margin(
                self._track.get("master_gate"), float(cfg.get("master_offset", 0.8)))
            summary["master_learn"] = {
                "margin": learn_mod.master_margin(self._track.get("master_gate"), float(cfg.get("master_offset", 0.8))),
                "sweep": getattr(self, "_learn_master", None)}
            self._update_trust(out, temps, sps, names, cfg, summary)
            self._apply_overrides(summary, cfg, sps)
            # keep the last plan's pieces in memory for the hourly pareto (profile trade-off)
            self._last_plan = {"inp": inp, "sp_base": np.tile(np.asarray(sps, float)[:plan_mod.mc.NC], (n, 1)),
                               "sup_base": sup_base if sup_base is not None else np.full(n, plan_mod.DEFAULT_SUPPLY),
                               "ctx": out.get("ctx"), "terms": (out["plan"].get("terms") or {}),
                               "base_terms": (out["plan"].get("base_terms") or {}),
                               "sp_plan": np.asarray(out["plan"].get("sp") if out["plan"].get("sp") is not None
                                                     else np.tile(np.asarray(sps, float)[:plan_mod.mc.NC], (n, 1)), float),
                               "sup_plan": np.asarray(out["plan"].get("sup") if out["plan"].get("sup") is not None
                                                      else np.full(n, plan_mod.DEFAULT_SUPPLY), float),
                               "profile": self._state("select.mpc_heating_profiel") or cfg.get("profile", "Balans")}
            summary["extras"] = self._extras(cfg, inp, grid, temps, sps)
            self._extras_cache = summary["extras"]
            self._cycle_ring = self._cycle_ring_values(out, summary, names, sps, sup_base, inp)
            self._future_series(summary, inp, grid, sup_base)
            try:
                summary["network"] = self._network_block(out, inp, summary, cfg)
            except Exception as err:          # the network view is diagnostics; never break the cycle
                summary["network_error"] = repr(err)
            summary["model"] = self._model_block()
            summary["sources"] = self._sources_block(cfg)
            try:
                summary["house_load"] = self._house_load(cfg)
            except Exception as err:          # noqa: BLE001 - diagnostics only
                summary["house_load"] = {"error": repr(err)}
            self._maybe_outlook(cfg, summary)
            try:
                summary["battery"] = self._battery_block(cfg)
            except Exception as err:          # never break the cycle for the battery view
                summary["battery"] = {"error": repr(err)}
            try:
                summary["energy"] = self._energy_block(cfg, summary.get("battery"))
                if summary["energy"]:
                    summary["energy"]["bought"] = self._bought(cfg, summary["energy"], summary.get("battery"))
            except Exception as err:          # noqa: BLE001 - diagnostics only
                summary["energy"] = {"error": repr(err)}
            summary["health"] = self._health(cfg, summary)       # after the battery: electric checks
            try:
                summary["comfort_cost"], summary["savings"] = self._savings_blocks(cfg, summary, inp, sps, plan_h)
            except Exception as err:          # noqa: BLE001 - diagnostics only
                summary["savings_error"] = repr(err)
            try:
                summary["export_cap"] = self._export_cap_block(cfg)
            except Exception as err:          # noqa: BLE001
                summary["export_cap"] = {"error": repr(err)}
            try:
                summary["incidents"] = self._incidents(cfg, summary)
            except Exception as err:          # the timeline is diagnostics; never break the cycle
                summary["incidents_error"] = repr(err)
            self._dirty = True
            return summary
        except Exception as err:
            self.debug("the plan failed at " + debuglog.trace(err), "error")
            return {"optimised": False, "error": repr(err), "t_out": t_out, "price": price}
    # ------------------------------------------------------------------ incident timeline
    def _incidents(self, cfg, summary, now=None):
        """Open/close the state incidents from this cycle and add point incidents; returns
        {"open": [...], "recent": [...], "notify": [...]} (notify = open for >= 1 h, not yet sent)."""
        from . import incidents as inc_mod
        now = time.time() if now is None else float(now)
        store = self._act.setdefault("incidents", [])
        active = {}
        b = self._act.get("backup") or {}
        if b.get("active"):
            active["backup"] = ("grid_status", {"entity": cfg.get("grid_status")})
        if b.get("doubt"):
            active["grid_doubt"] = ("grid_meter_import", b["doubt"])
        held = (summary.get("trust") or {}).get("held") or []
        if held:
            active["safety_net"] = ("too_cold", {"zones": ", ".join(held)})
        if summary.get("fallback"):
            active["fallback"] = ("no_plan", {"why": str(summary["fallback"])[:120]})
        inc_mod.update(store, now, active)
        fl = self._track.get("fit_last") or {}
        if fl.get("accepted") is False and fl.get("epoch") and now - float(fl["epoch"]) < 3 * 3600:
            seen = self._act.setdefault("incident_fit_seen", 0)
            if float(fl["epoch"]) > float(seen):
                inc_mod.point(store, fl["epoch"], "fit_rejected", "worse_validation",
                              {"new": fl.get("val_new"), "old": fl.get("val_old")}, dedupe_s=0)
                self._act["incident_fit_seen"] = fl["epoch"]
        for w in self._act.pop("write_failures", None) or []:
            inc_mod.point(store, now, "write_failed", "rejected", w)
        notify = [dict(i, text=inc_mod.text(i)) for i in inc_mod.due_notifications(
            store, now, float(cfg.get("incident_notify_s") or inc_mod.NOTIFY_AFTER_S))]
        return {"open": inc_mod.open_incidents(store), "recent": list(reversed(store[-30:])), "notify": notify}

    def incident(self, kind, cause, v=None):
        """Point incident from the integration (e.g. a control entity rejected a write)."""
        from . import incidents as inc_mod
        inc_mod.point(self._act.setdefault("incidents", []), time.time(), kind, cause, v)
        self._dirty = True

    # ------------------------------------------------------------------ power failure / backup
    def _grid_down(self, cfg):
        """True while the grid is down: cfg grid_status (binary_sensor/sensor/switch) in its down state
        (grid_down_state, default 'off'; a list is allowed). None without a grid-status entity."""
        e = cfg.get("grid_status")
        if not e:
            return None
        st = self._st(e)
        if st is None:
            return None
        down = cfg.get("grid_down_state") or "off"
        down = [down] if isinstance(down, str) else list(down)
        return str(st.state).lower() in [str(d).lower() for d in down]

    def _backup_adjust(self, sps, cfg):
        """On backup power: every room down to backup_setpoint (default 18 °C) so the battery lasts;
        the event log records start and end."""
        down = self._grid_down(cfg)
        b = self._act.setdefault("backup", {"active": False})
        # plausibility (Cende 2026-12-12): the grid-status entity says down while the grid meter still
        # measures import -> not a power cut (e.g. a battery inverter in island mode, not wired to the
        # house). The house keeps its normal plan; the incident timeline shows the doubt.
        b.pop("doubt", None)
        if down:
            gw = self._grid_w(cfg)
            if gw is not None and gw > float(cfg.get("grid_doubt_w") or 150.0):
                b["doubt"] = {"w": int(round(gw)), "entity": cfg.get("grid_status")}
                down = False
        if down and not b.get("active"):
            b.update(active=True, since=int(time.time()))
            self.event("Stroomstoring: op de thuisbatterij, verwarming naar het noodniveau")
        elif b.get("active") and (down is False or not cfg.get("grid_status")):  # back, doubt, or removed
            # (an unreadable entity keeps backup on: the inverter may be offline during the cut)
            b.update(active=False, ended=int(time.time()))
            self.event("Stroom terug: normale regeling")
        if not b.get("active"):
            return sps
        t = float(cfg.get("backup_setpoint") or 18.0)
        return [min(float(v), t) if v is not None else v for v in sps]

    # ------------------------------------------------------------------ joint heat + battery, storms
    def _joint_price(self, cfg, inp, grid):
        """Joint planning (#1): with a battery, the heat plan sees the battery's marginal price per hour
        (heat_price_h of the last 7-day battery plan: the grid price, or the battery's shadow price
        when discharging a bit more is cheaper) instead of the raw grid price, so pre-heating moves to
        the hours where energy is cheap counting the battery. Off with battery_joint: false, and only
        while battery control is on: a battery HeatMind does not steer (or one not wired to the house,
        Cende 2026-12-13) does not follow this plan, so the heat plan uses the grid price."""
        if not inp or inp.get("price") is None or cfg.get("battery_joint") is False:
            return inp
        from .const import ENT_BAT_CONTROL
        if self._state(ENT_BAT_CONTROL) != "on":
            return inp
        bat = (self._act.get("outlook") or {}).get("battery") or {}
        hp = bat.get("heat_price_h")
        t0 = (self._act.get("outlook") or {}).get("t0")
        if not hp or t0 is None:
            return inp
        idx = ((np.asarray(grid, float) - float(t0)) // 3600).astype(int)
        ok = (idx >= 0) & (idx < len(hp))
        if not ok.any():
            return inp
        pr = np.asarray(inp["price"], float).copy()
        hpa = np.asarray(hp, float)
        pr[ok[:len(pr)]] = hpa[idx[:len(pr)][ok[:len(pr)]]]
        out = dict(inp)
        out["price"] = pr
        out["price_grid"] = inp["price"]
        return out

    def _storm_strength(self, cfg):
        """0..1 storm signal for the battery's safety floor: a warning entity that is on (e.g. a
        weather-alert binary sensor), or forecast wind at/above storm_wind_kmh (75) in 48 h."""
        e = cfg.get("storm_warning")
        if e:
            st = self._st(e)
            if st is not None and str(st.state).lower() in ("on", "true", "yes", "warning", "orange", "red"):
                return 1.0
        try:
            lim = float(cfg.get("storm_wind_kmh") or 75.0)
            wf = self._weather_attrs(cfg) or {}
            now = time.time()
            winds = [_numv(f.get("wind_speed")) for f in (wf.get("forecast") or [])
                     if (price_mod._ts(f.get("datetime")) or 0) < now + 48 * 3600]
            winds = [w for w in winds if w is not None]
            if winds and max(winds) >= lim:
                return min(1.0, 0.5 + (max(winds) - lim) / 40.0)
        except Exception:       # noqa: BLE001
            pass
        return 0.0

    # ------------------------------------------------------------------ home battery
    def _battery_settings(self, cfg):
        """Battery settings: config + the Electric-goals entities (mode, safety %, reserves)."""
        from . import battery as bat_mod
        from .const import ENT_BAT_MODE, ENT_BAT_RES_EV, ENT_BAT_RES_FLEX, ENT_BAT_SAFETY
        try:
            live = {"battery_mode": self._state(ENT_BAT_MODE), "battery_safety_pct": _numv(self._state(ENT_BAT_SAFETY)),
                    "battery_reserve_ev_kwh": _numv(self._state(ENT_BAT_RES_EV)),
                    "battery_reserve_flex_kwh": _numv(self._state(ENT_BAT_RES_FLEX)),
                    "battery_backup_hours": _numv(self._state("number.mpc_heating_battery_backup_hours")),
                    "battery_trading": _numv(self._state("number.mpc_heating_battery_trading")),
                    "battery_derate": bat_mod.derate_for_temp(_num(self._st(cfg.get("battery_temp")))) if cfg.get("battery_temp") else None}
        except Exception:       # noqa: BLE001 - no HA
            live = {}
        # learned efficiency (measured battery power vs charge level), unless set by hand
        lrn = bat_mod.learned(self._track.get("battery_learn") or {})
        if lrn and cfg.get("battery_eta") is None:
            live["battery_eta"] = lrn["eta"]
        return bat_mod.settings(cfg, live)

    def _compare(self, cfg, t0, bp, cap):
        """HAEO / HAFO next to HeatMind's plan (compare_battery_soc, compare_load, compare_cost)."""
        from . import compare as cmp_mod
        try:
            return cmp_mod.compare(self._st, cfg, t0, bp, cap)
        except Exception as err:   # noqa: BLE001 - a read-only view never breaks the cycle
            return {"error": repr(err)}

    def _grid_w(self, cfg):
        """Net grid power (W, + = import): the sum of grid_power (one entity or a list, e.g. a smart
        meter's import per tariff) minus the sum of grid_export (export per tariff, positive numbers).
        kW sensors are scaled to W. None when nothing is configured or nothing reads."""
        def total(es):
            vals = []
            for e in entity_list(es):
                st = self._st(e)
                v = _num(st)
                if v is None:
                    continue
                unit = str((getattr(st, "attributes", {}) or {}).get("unit_of_measurement") or "").lower()
                vals.append(v * 1000.0 if unit == "kw" else v)
            return sum(vals) if vals else None
        imp, exp = total(cfg.get("grid_power")), total(cfg.get("grid_export"))
        if imp is None and exp is None:
            return None
        return (imp or 0.0) - (exp or 0.0)

    def _sell_now(self, cfg):
        """Feed-in (sell) price now: the feed_in_entity, else the feed_in_price number, else export_price."""
        e = cfg.get("feed_in_entity")
        v = _num(self._st(e)) if e else None
        if v is None:
            v = _numv(cfg.get("feed_in_price"))
        if v is None:
            v = _numv(cfg.get("export_price", 0.05))      # the control-settings default
        return v

    @staticmethod
    def _has_price_forecast(attrs):
        attrs = attrs or {}
        return (isinstance(attrs.get("forecast"), list) and len(attrs["forecast"]) > 1) or \
            (isinstance(attrs.get("prices"), list) and len(attrs["prices"]) > 1)

    def _sell_slope(self, buy_now, sell_now):
        """How the sell price moves with the buy price (1.10.2): fitted on hourly (buy, sell) pairs of
        the last 7 days when the buy price moved enough, else 1.0 (a market-price feed-in moves with the
        market part of the buy price; taxes and markup are a fixed offset). Clamped to 0.3..1.5."""
        tr = self._track.setdefault("sell_pairs", [])
        now = time.time()
        if buy_now is not None and sell_now is not None and (not tr or now - tr[-1][0] >= 3000):
            tr.append((now, float(buy_now), float(sell_now)))
        tr[:] = [x for x in tr if now - x[0] < 7 * 86400][-200:]
        if len(tr) >= 24:
            b = np.array([x[1] for x in tr])
            sv = np.array([x[2] for x in tr])
            if float(np.std(b)) >= 0.02:
                a = float(np.polyfit(b, sv, 1)[0])
                return float(min(1.5, max(0.3, a))), len(tr)
        return 1.0, len(tr)

    def _export_series(self, cfg, grid, buy):
        """What a kWh of own solar earns when it is not used, per step of the plan: the same feed-in price the battery
        and the outlook count with."""
        info = getattr(self, "_sell_info", None)
        try:
            out = np.asarray(self._sell_series(cfg, grid, buy=buy), float)
        except Exception:   # noqa: BLE001 - a price entity that says something odd: the fixed price
            out = None
        self._sell_info = info
        fixed = _numv(cfg.get("feed_in_price"))
        fixed = float(cfg.get("export_price", 0.05)) if fixed is None else fixed
        return np.full(len(grid), fixed) if out is None or len(out) != len(grid) else np.where(np.isfinite(out), out, fixed)

    def _sell_series(self, cfg, grid, buy=None):
        """Sell price per step. A feed-in entity with a forecast of its own is used as it is. With only a
        current price it tells how far the sell price is from the market now (nothing, a fee, or all taxes
        where feed-in is set off against use), and the published market prices of a market entity move
        with that; beyond those it follows the plan's own buy forecast ``buy`` from its current value,
        without ``buy`` the price entity's forecast. Without a feed-in entity: the market, else the fixed
        price. The same entity for buying and selling: the same price, so ``buy`` itself."""
        now = self._sell_now(cfg)
        market_entity = (cfg.get("price_model") or {}).get("market")
        mst = self._st(market_entity) if market_entity else None
        market_values, market_known, _pts = price_mod.market_series(
            (getattr(mst, "attributes", {}) or {}).get("prices") or [], grid
        ) if mst is not None else (None, None, [])
        e = cfg.get("feed_in_entity")
        st = self._st(e) if e else None
        if e and e == cfg.get("price") and buy is not None and len(buy) == len(grid):
            b = np.asarray(buy, float)
            self._sell_info = {"derived": True, "slope": 1.0, "pairs": 0,
                               "flat_buy": float(np.nanmax(b) - np.nanmin(b)) < 1e-6}
            return b.copy()
        if market_known is not None and np.any(market_known) and e:
            sells, market_now = _num(st), _num(mst)
            if market_now is None:
                market_now = float(market_values[np.flatnonzero(market_known)[0]])
            if sells is not None:
                self._track["sell_offset"] = [e, market_entity, float(sells) - float(market_now)]
            kept = self._track.get("sell_offset")           # the entity is away for a moment: what it said before
            if kept and list(kept[:2]) == [e, market_entity]:
                market_values = market_values + kept[2]

        def with_market(out):
            if market_known is None:
                return out
            fallback = np.full(len(grid), float(now or 0.0)) if out is None else np.asarray(out, float)
            info = dict(getattr(self, "_sell_info", None) or {})
            step_h = float(np.median(np.diff(grid))) / 3600.0 if len(grid) > 1 else 1.0
            info.update({"market": market_entity, "market_hours": round(float(np.sum(market_known)) * step_h, 2)})
            self._sell_info = info
            return np.where(market_known, market_values, fallback)

        if st is not None and self._has_price_forecast(getattr(st, "attributes", None)):
            try:
                own = np.asarray(fc.price_to_series(st.attributes, grid, default=0.0 if now is None else now), float)
                return np.where(_told(st.attributes, grid), own, with_market(own))
            except Exception:   # noqa: BLE001
                pass
        if st is not None and now is not None:
            try:
                b = None
                if buy is not None and len(buy):
                    b = np.resize(np.asarray(buy, float), len(grid))
                elif cfg.get("price"):
                    pst = self._st(cfg["price"])
                    if pst is not None and self._has_price_forecast(pst.attributes):
                        b = np.asarray(fc.price_to_series(pst.attributes, grid, default=float("nan")), float)
                if b is not None and np.isfinite(b).any():
                    # what buying costs in the same reading: some price sensors (EnergyZero) pass on the
                    # new hour minutes late, and the first hour of ``b`` is then not what ``now`` goes with
                    ref = _num(self._st(cfg.get("price"))) if cfg.get("price") else None
                    ref = float(b[np.isfinite(b)][0]) if ref is None else float(ref)
                    a, n = self._sell_slope(ref, now)
                    if e == cfg.get("price"):       # one price for buying and selling
                        a = 1.0
                    out = float(now) + a * (b - ref)
                    flat = float(np.nanmax(b) - np.nanmin(b)) < 1e-6
                    self._sell_info = {"derived": True, "slope": round(a, 3), "pairs": n, "flat_buy": flat}
                    return with_market(np.where(np.isfinite(out), out, float(now)))
            except Exception:   # noqa: BLE001
                pass
        return with_market(None if now is None else np.full(len(grid), float(now)))

    def _battery_block(self, cfg):
        """Electric goals: settings, the current hour of the 7-day plan (what to do now and why), the
        command for the host, and the value of the stored energy (ledger kept across cycles)."""
        from . import battery as bat_mod
        from .const import ENT_BAT_CONTROL
        s = self._battery_settings(cfg)
        if s is None:
            return None
        now = time.time()
        soc_pct = _numv(self._snum(cfg.get("battery_soc")))
        soc_kwh = None if soc_pct is None else soc_pct / 100.0 * s["cap"]
        price_now = _numv(self._snum(cfg.get("price")))
        sell_now = self._sell_now(cfg)
        # ledger: the change of the stored energy since the last cycle, from solar when the PV
        # produces more than the house uses, else from the grid
        led = self._track.get("battery_ledger")
        last = self._track.get("battery_last_kwh")
        last_t = self._track.get("battery_last_t")
        grid_w = self._grid_w(cfg)
        if led and led.get("kwh") and not led.get("eur") and price_now:
            led = dict(led, eur=led["kwh"] * price_now)    # started without a price (1.4.0)
        if soc_kwh is not None:
            if last is not None and abs(soc_kwh - last) < s["cap"]:
                # the grid meter decides when there is one: exporting while the battery charges means
                # it charges from the sun; else PV above the house use
                if grid_w is not None:
                    src = "solar" if grid_w < 50 else "grid"
                else:
                    pv_w = _numv(self._snum(cfg.get("pv"))) or 0.0
                    house_w = _numv(self._snum(cfg.get("house_power"))) or 0.0
                    src = "solar" if pv_w > house_w + 100 else "grid"
                d_kwh = soc_kwh - last
                avg_before = (led["eur"] / led["kwh"]) if led and led.get("kwh") else None
                led = bat_mod.ledger_step(led, d_kwh, src, price_now, sell_now)
                # today's money: split outgoing energy between own use (buy) and export (sell)
                # from the grid meter and interval energy, minus the average stored cost
                day = time.strftime("%Y-%m-%d", time.localtime(now))
                td = self._track.get("battery_today") or {}
                if td.get("date") != day:
                    td = {"date": day, "saved_eur": 0.0, "sold_eur": 0.0, "charged_kwh": 0.0, "discharged_kwh": 0.0}
                if d_kwh > 0:
                    td["charged_kwh"] += d_kwh
                elif d_kwh < 0:
                    out_kwh = -d_kwh * s["eta"]
                    td["discharged_kwh"] += -d_kwh
                    cost = (-d_kwh) * (avg_before or 0.0)
                    own_kwh, export_kwh = out_kwh, 0.0
                    dt_h = (now - float(last_t)) / 3600.0 if last_t is not None else None
                    if grid_w is not None and dt_h is not None and 60.0 / 3600.0 <= dt_h <= 2.0:
                        out_w = out_kwh / dt_h * 1000.0
                        net_load_w = grid_w + out_w
                        own_kwh = min(out_kwh, max(0.0, net_load_w * dt_h / 1000.0))
                        export_kwh = out_kwh - own_kwh
                    elif grid_w is not None and grid_w < -50:
                        own_kwh, export_kwh = 0.0, out_kwh
                    own_cost = cost * own_kwh / out_kwh if out_kwh > 0 else 0.0
                    export_cost = cost - own_cost
                    td["saved_eur"] += own_kwh * (price_now or 0.0) - own_cost
                    td["sold_eur"] += export_kwh * (sell_now or 0.0) - export_cost
                self._track["battery_today"] = td
            elif led is None and price_now is not None:
                # first reading: the energy already in it at today's buy price, source unknown
                led = {"kwh": soc_kwh, "eur": soc_kwh * float(price_now or 0.0), "solar_kwh": 0.0, "grid_kwh": soc_kwh}
            if led is not None:
                self._track["battery_ledger"] = led
                self._track["battery_last_kwh"] = soc_kwh
                self._track["battery_last_t"] = now
        if cfg.get("battery_actual") and soc_pct is not None:
            aw = _numv(self._snum(cfg["battery_actual"]))
            if aw is not None:
                st_a = self._st(cfg["battery_actual"])
                if str((getattr(st_a, "attributes", {}) or {}).get("unit_of_measurement") or "").lower() == "kw":
                    aw *= 1000.0
                if (cfg.get("extras") or {}).get("battery", {}).get("charge_positive") is False:
                    aw = -aw
                bat_mod.learn(self._track.setdefault("battery_learn", {}), now, soc_pct, aw, s["cap"])
        bp = (self._act.get("outlook") or {}).get("battery") or {}
        t0 = float((self._act.get("outlook") or {}).get("t0") or (self._act.get("outlook") or {}).get("t") or now)
        h = max(0, int((now - t0) // 3600))
        plan_w = bp.get("plan_w") or []
        p_now = plan_w[h] if h < len(plan_w) else 0.0
        reason = (bp.get("reasons") or [None] * (h + 1))[h] if h < len(bp.get("reasons") or []) else None
        short = self._battery_replan(cfg, s, bp, h, soc_kwh, t0=t0, now=now)
        if short:
            p_now, reason = short["plan_w"][0], short["reasons"][0]
        try:
            control = self._state(ENT_BAT_CONTROL) == "on"
        except Exception:       # noqa: BLE001
            control = False
        price_next = None
        pr = (self._act.get("outlook") or {}).get("price") or {}
        if isinstance(pr, dict) and pr.get("p50"):
            price_next = np.asarray(pr["p50"], float)[h:h + 24]
        # (#4) the stored energy is worth the price of the hours it is planned to replace
        if bp.get("plan_w") and bp.get("buy_h"):
            pw = np.asarray(bp["plan_w"][h:h + 24], float)
            bh = np.asarray(bp["buy_h"][h:h + 24], float)[:len(pw)]
            if (pw < -50).any():
                price_next = bh[pw[:len(bh)] < -50]
        val = bat_mod.value_summary(led, soc_kwh, price_next, sell_now, s["eta"], s["wear"])
        if val is not None and price_next is not None and len(price_next):
            val["value_peak_eur"] = round(float(soc_kwh) * (s["eta"] * float(np.mean(price_next)) - s["wear"]), 2)
        backup = dict(self._act.get("backup") or {"active": False})
        if backup.get("active"):
            p_now, reason = 0.0, "backup: the inverter runs the house, HeatMind writes nothing"
            # hours left at the current use (from the outlook's p50 load)
            ld = ((self._act.get("outlook") or {}).get("load") or {}).get("p50") or []
            if soc_kwh is not None and ld:
                left, hrs = soc_kwh - 0.0, 0
                for w in ld[h:]:
                    left -= max(0.0, float(w)) / 1000.0 / s["eta"]
                    if left <= 0:
                        break
                    hrs += 1
                backup["hours_left"] = hrs
        nxt = []
        if short:
            last = None
            for k, (pw, rs) in enumerate(zip(short["plan_w"], short["reasons"])):
                d = "charge" if pw > 50 else "discharge" if pw < -50 else "hold"
                if d != last:
                    nxt.append({"t": int(short["t"][k]), "dir": d, "power_w": int(pw), "reason": rs})
                    last = d
        return {"mode": s["mode"], "cap_kwh": s["cap"], "soc_pct": soc_pct, "backup": backup,
                "next": nxt[:6], "replan": bool(short), "derate": s.get("derate"),
                "compare": self._compare(cfg, t0, bp, s["cap"]),
                "today": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in (self._track.get("battery_today") or {}).items()},
                "shed": list(cfg.get("backup_shed") or []) if backup.get("active") else [],
                "backup_hours_now": self._hours_left(soc_kwh, s, bp, h),
                "backup_hours": s.get("backup_h"), "grid_cap_w": s.get("grid_cap_w"), "trading": s.get("trading"),
                "tradeoff": bp.get("tradeoff"),
                "sell_model": getattr(self, "_sell_info", None),
                "plan": {k: bp.get(k) for k in ("plan_w", "soc_kwh", "grid_w", "floor_kwh", "reasons", "buy_h", "sell_h",
                                                "week_saving_eur", "cost_with_eur", "cost_without_eur") if bp.get(k) is not None},
                "plan_t0": t0, "soc_kwh": None if soc_kwh is None else round(soc_kwh, 2),
                "safety_pct": round(100.0 * s["safety_kwh"] / s["cap"], 1), "reserve_ev_kwh": s["ev_kwh"],
                "reserve_flex_kwh": s["flex_kwh"], "sell_now": sell_now, "price_now": price_now,
                "now": {"power_w": round(float(p_now)), "reason": reason, "hour": h},
                "control": control, "value": val,
                "fuse": self._fuse_info(cfg, s),
                "learned": bat_mod.learned(self._track.get("battery_learn") or {}),
                "cmd": None if backup.get("active") else
                       dict({"power_w": round(float(self._fuse_clamp(cfg, s, p_now))),
                             "min_soc_pct": round(100.0 * s["safety_kwh"] / s["cap"], 1),
                             "grid_charge": s["mode"] != "own_use",
                             "schedule": self._battery_schedule(s, bp, short, h, t0)},
                            **self._step_targets(s, bp, short, h))}

    @staticmethod
    def _battery_schedule(s, bp, short, h, t0, hours=26):
        """The next ``hours`` of the battery plan as one schedule (1.10): the quarter re-plan where it
        runs, the hourly 7-day plan after it. Lists per step: start ``t`` (epoch), length ``dt`` (s),
        power ``p`` (W, + = charge), charge at its end ``soc`` (%), ``floor`` (%) and planned ``grid``
        power (W). moprecont.drivers turns it into slots (Deye-style) or a reserve (Powerwall-style)."""
        try:
            cap = float(s["cap"])
            out = {"t": [], "dt": [], "p": [], "soc": [], "floor": [], "grid": []}

            def add(t, dt, p, soc, fl, gw):
                out["t"].append(int(t))
                out["dt"].append(int(dt))
                out["p"].append(round(float(p)))
                out["soc"].append(round(100.0 * float(soc) / cap, 1))
                out["floor"].append(round(100.0 * float(fl) / cap, 1))
                out["grid"].append(None if gw is None else round(float(gw)))
            t_end = None
            if short and short.get("plan_w"):
                sk, fk, gk = short.get("soc_kwh") or [], short.get("floor_kwh") or [], short.get("grid_w") or []
                for k, p in enumerate(short["plan_w"]):
                    if k + 1 >= len(sk):
                        break
                    add(short["t"][k], 900, p, sk[k + 1], fk[k] if k < len(fk) else 0.0, gk[k] if k < len(gk) else None)
                t_end = out["t"][-1] + 900 if out["t"] else None
            pw, sk = bp.get("plan_w") or [], bp.get("soc_kwh") or []
            fk, gk = bp.get("floor_kwh") or [], bp.get("grid_w") or []
            start_t = out["t"][0] if out["t"] else float(t0) + h * 3600.0
            for k in range(h, len(pw)):
                t = float(t0) + k * 3600.0
                if t_end is not None and t < t_end:
                    continue
                if t >= start_t + hours * 3600.0 or k + 1 >= len(sk):
                    break
                add(t, 3600, pw[k], sk[k + 1], fk[k] if k < len(fk) else 0.0, gk[k] if k < len(gk) else None)
            return out if out["t"] else None
        except Exception:       # noqa: BLE001
            return None

    @staticmethod
    def _step_targets(s, bp, short, h):
        """Where the plan wants the battery at the end of the current step, the floor now and the
        planned grid power (1.9.3): an inverter driven by a target charge per time slot (Deye
        time-of-use) is set to these instead of a power setpoint."""
        try:
            if short:
                socs, fl, gw = short.get("soc_kwh") or [], short.get("floor_kwh") or [], short.get("grid_w") or []
                k = 0
            else:
                socs, fl, gw = bp.get("soc_kwh") or [], bp.get("floor_kwh") or [], bp.get("grid_w") or []
                k = h
            cap = float(s["cap"])
            out = {}
            if k + 1 < len(socs):
                out["soc_next_pct"] = round(100.0 * float(socs[k + 1]) / cap, 1)
            if k < len(fl):
                out["floor_pct"] = round(100.0 * float(fl[k]) / cap, 1)
            if k < len(gw):
                out["grid_w"] = round(float(gw[k]))
            return out
        except Exception:       # noqa: BLE001
            return {}

    def _savings_blocks(self, cfg, summary, inp, sps, plan_h):
        """Comfort-versus-cost estimate and the savings ledger (moprecont 1.9)."""
        from . import savings as sv
        from .plan import mc
        now = time.time()
        cc = None
        try:
            qv = 60.0
            if self._week and self._week.get("Qv") is not None and np.isfinite(self._week["Qv"]).any():
                qv = float(np.nanmean(self._week["Qv"]))
            h = mc.model_h(self._p) + mc.RHO_C * qv if self._p is not None else None
            cop = ((self._plant or {}).get("cop_median")) or 3.0
            pr = (inp or {}).get("price_grid", (inp or {}).get("price"))
            spv = [float(v) for v in sps if v is not None]
            if h and pr is not None and spv:
                cc = sv.comfort_cost(h, (inp or {}).get("T_o", []), float(np.mean(spv)),
                                     float(np.nanmean(np.asarray(pr, float))), cop)
        except Exception:   # noqa: BLE001
            cc = None
        led = self._track.setdefault("savings", {})
        kpi = summary.get("kpi") or {}
        heat = None
        if kpi.get("cost_base") is not None and kpi.get("cost_plan") is not None and plan_h:
            heat = (float(kpi["cost_base"]) - float(kpi["cost_plan"])) * 24.0 / float(plan_h)
        td = self._track.get("battery_today") or {}
        bat = (td.get("saved_eur") or 0.0) + (td.get("sold_eur") or 0.0) if td else None
        ev = (summary.get("extras") or {}).get("ev") or {}
        price_now = _numv(self._snum(cfg.get("price")))
        evt = sv.ev_step(led, now, ev.get("power_w"), price_now) if ev.get("charge") else None
        sv.record(led, now, heat, bat, evt["eur"] if evt else None, evt["base_eur"] if evt else None)
        return cc, sv.summary(led)

    def _fuse_headroom(self, cfg, own_w=0.0):
        """W that may still be drawn under the main fuse (95 %), given the measured grid import minus
        this device's own measured power (``own_w``); None without a fuse or a grid meter."""
        from . import battery as bat_mod
        fw = bat_mod.fuse_w(cfg)
        gw = self._grid_w(cfg)
        if not fw or gw is None:
            return None
        return 0.95 * fw - (gw - float(own_w or 0.0))

    def fuse_guard_now(self, cfg=None, margin_w=300.0):
        """Live-tick fuse guard (1.12.3; trigger and EV cap since 1.12.5): headroom from the
        *current* grid reading (the 15-min cycle's clamp is too slow for a fast-rising load).
        Returns {"fuse_w", "headroom_w", "clamp_w"} where clamp_w is the battery charge cap to
        write now. The clamp fires when the battery's own charge power exceeds the remaining
        headroom + margin — algebraically the same as total import above 95 % of the fuse +
        margin. The old trigger (headroom < margin) only fired when the *other* loads alone
        nearly filled the fuse, so a charging battery on top of a fast load (EV) was never
        caught. Without a battery_actual sensor the own share is estimated from the last
        written setpoint (act["bat_last"]). During discharge nothing is clamped: a charge cap
        would countermand the plan. With extras.battery.ev_cap_w > 0 the battery's grid charging
        is additionally capped at that value while the EV charges above ev_coincide_w (default
        1000 W). None entirely without a fuse or grid meter."""
        from . import battery as bat_mod
        cfg = cfg if cfg is not None else self._effective_cfg()
        fw = bat_mod.fuse_w(cfg)
        if not fw:
            return None
        if cfg.get("battery_actual"):
            own_w = max(self._battery_actual_w(cfg), 0.0)
        else:                                   # no meter: estimate from the last setpoint
            last = (getattr(self, "_act", None) or {}).get("bat_last") or {}
            own_w = max(float(last.get("p") or 0.0), 0.0)
        head = self._fuse_headroom(cfg, own_w)
        if head is None:
            return None
        out = {"fuse_w": round(float(fw), 1), "headroom_w": round(float(head), 1), "clamp_w": None}
        if own_w > max(0.0, float(head)) + margin_w:
            out["clamp_w"] = round(max(0.0, float(head)), 1)
        bcfg = (cfg.get("extras") or {}).get("battery") or {}
        ev_cap = float(bcfg.get("ev_cap_w") or 0.0)
        if ev_cap > 0 and own_w > 0:            # only while (estimated) charging
            evcfg = (cfg.get("extras") or {}).get("ev") or {}
            ev_w = _numv(self._snum(evcfg.get("power"))) if evcfg.get("power") else None
            if ev_w is not None:
                st = self._st(evcfg["power"])
                unit = str((getattr(st, "attributes", {}) or {}).get("unit_of_measurement") or "").lower()
                if unit == "kw":
                    ev_w *= 1000.0
            thr = float(bcfg.get("ev_coincide_w") or 1000.0)
            if ev_w is not None and ev_w > thr and ev_cap < own_w:   # only when the cap binds
                out["ev_w"] = round(float(ev_w), 1)
                cur = float(out["clamp_w"]) if out["clamp_w"] is not None else float(own_w)
                out["clamp_w"] = round(min(cur, ev_cap), 1)
        return out

    def _base_series(self, cfg, grid):
        from . import houseload as hl
        return hl.series(self._track.get("house_load"), grid, float(cfg.get("base_load_w", 400.0)))

    def _house_now_w(self, cfg):
        """The house's own use now (W): house_power when configured, else grid meter - battery
        (+ = charging) + own solar (pv_actual). None without a grid meter."""
        from . import houseload as hl
        if cfg.get("house_power"):
            return _numv(self._snum(cfg.get("house_power")))
        pv = _numv(self._snum(cfg.get("pv_actual"))) if cfg.get("pv_actual") else 0.0
        return hl.house_w(self._grid_w(cfg), self._battery_actual_w(cfg), pv or 0.0)

    def _kw_aware(self, ent):
        """A power entity in W (kW entities are scaled); None when unavailable."""
        if not ent:
            return None
        v = _numv(self._snum(ent))
        st = self._st(ent)
        if v is not None and str((getattr(st, "attributes", {}) or {}).get("unit_of_measurement") or "").lower() == "kw":
            v *= 1000.0
        return v

    def _house_parts(self, cfg):
        """Heat pump and car power now (W, 0 when not configured)."""
        hp = self._read_source(self._get, cfg)["P"] or 0.0
        evc = (cfg.get("extras") or {}).get("ev") or {}
        # measured car power: the device form's "power" first, then the legacy "entity" / "plan"
        ev = self._kw_aware(evc.get("power") or evc.get("entity") or evc.get("plan")) or 0.0
        return hp, ev

    def _house_load(self, cfg):
        """Learn the rest of the house (house - heat pump - car) per hour of the day (1.11)."""
        from . import houseload as hl
        tr = self._track.setdefault("house_load", {})
        house = self._house_now_w(cfg)
        hp, ev = self._house_parts(cfg)
        base = hl.update(tr, house, hp, ev)
        tr["now_w"] = None if base is None else round(base)
        tr["house_w"] = None if house is None else round(house)
        return hl.block(tr, float(cfg.get("base_load_w", 400.0)))

    def _energy_flows_now(self, cfg):
        """The measured flows of this moment (energyflow.flows), None without a grid meter."""
        from . import energyflow as ef
        gw = self._grid_w(cfg)
        if gw is None:
            return None
        hp, ev = self._house_parts(cfg)
        pv = self._kw_aware(cfg.get("pv_actual")) if cfg.get("pv_actual") else 0.0
        return ef.flows(gw, self._battery_actual_w(cfg), pv or 0.0, hp, ev)

    def _energy_block(self, cfg, battery=None):
        """Where the electricity goes now, today and over the last 48 h, with the battery plan
        against what the battery did (1.12)."""
        from . import energyflow as ef
        f = self._energy_flows_now(cfg)
        if f is None:
            return None
        extra = {}
        b = battery if isinstance(battery, dict) else {}
        if b and not b.get("error"):
            cap = float(b.get("cap_kwh") or 0.0)
            extra["soc"] = b.get("soc_pct")
            extra["plan_w"] = ((b.get("cmd") or {}).get("power_w") if b.get("cmd") else (b.get("now") or {}).get("power_w"))
        tr = self._track.setdefault("energy", {})
        # planned against measured charge: where the battery plan of the previous cycle (the
        # quarter-hour re-plan that drives the battery, not the hourly outlook with its wider
        # reserves) expected the charge to be by now, and its floor
        exp = ef.expected_soc(tr.get("sched"), time.time())
        if exp is not None:
            extra["soc_plan"], extra["floor"] = exp
        sch = (b.get("cmd") or {}).get("schedule") if b else None
        tr["sched"] = ef.keep_schedule(sch, b.get("soc_pct") if b else None, time.time())
        tr["flows"] = f
        tr["extra"] = {k: v for k, v in extra.items() if k in ("plan_w", "soc_plan", "floor")}
        ef.record(tr, f, extra)
        return ef.block(tr)

    def _bought(self, cfg, energy, battery=None):
        """{"24": ..., "48": ...}: what heat pump, car and the rest of the house paid against the average price."""
        from . import energyflow as ef
        prices, now = (self._act.get("past_ring") or {}).get("price"), time.time()
        cap = float((battery or {}).get("cap_kwh") or 0.0)
        out = {str(h): ef.bought(energy.get("hist"), prices, now, h, cap, cfg.get("battery_eta")) for h in (24, 48)}
        return {h: b for h, b in out.items() if b} or None

    def energy_live(self, cfg=None):
        """The flows on the live tick (1.12.2): recorded too, so today's kWh and the history follow
        a car or heat pump at minute resolution instead of per 15-min cycle. The battery plan of
        the last cycle is carried along; the measured charge is read fresh."""
        from . import energyflow as ef
        cfg = cfg if cfg is not None else self._effective_cfg()
        f = self._energy_flows_now(cfg)
        if f is None:
            return None
        tr = self._track.setdefault("energy", {})
        tr["flows"] = f
        extra = dict(tr.get("extra") or {})
        extra["soc"] = _numv(self._snum(cfg.get("battery_soc")))
        exp = ef.expected_soc(tr.get("sched"), time.time())   # the last cycle's plan, followed in time
        if exp is not None:
            extra["soc_plan"], extra["floor"] = exp
        ef.record(tr, f, extra)
        today = tr.get("today") or {}
        return {"t": int(time.time()),
                "flows": {k: round(v) for k, v in f.items()},
                "now": {k: round(v) for k, v in ef.links(f).items()},
                "today": {"date": today.get("date"),
                          "kwh": {k: round(v, 3) for k, v in (today.get("kwh") or {}).items()}}}

    def _battery_actual_w(self, cfg):
        if not cfg.get("battery_actual"):
            return 0.0
        v = _numv(self._snum(cfg["battery_actual"])) or 0.0
        st = self._st(cfg["battery_actual"])
        if str((getattr(st, "attributes", {}) or {}).get("unit_of_measurement") or "").lower() == "kw":
            v *= 1000.0
        if (cfg.get("extras") or {}).get("battery", {}).get("charge_positive") is False:
            v = -v
        return v

    def _fuse_clamp(self, cfg, s, p_w):
        """Charge power capped so the house stays under its main fuse (discharging is never capped)."""
        if p_w <= 0:
            return p_w
        head = self._fuse_headroom(cfg, max(self._battery_actual_w(cfg), 0.0))
        return p_w if head is None else max(0.0, min(float(p_w), head))

    def _fuse_info(self, cfg, s):
        from . import battery as bat_mod
        fw = bat_mod.fuse_w(cfg)
        if not fw:
            return None
        gw = self._grid_w(cfg)
        return {"fuse_w": round(fw), "import_w": None if gw is None else round(gw),
                "headroom_w": None if gw is None else round(0.95 * fw - gw)}

    def _export_cap_block(self, cfg):
        """Negative sell price: cap the export (an inverter export-limit entity). Command only while
        the 'Export cap at negative prices' switch is on; the normal value comes back otherwise."""
        from . import battery as bat_mod
        from .const import ENT_EXPORT_CAP
        ent = cfg.get("export_limit")
        if not ent:
            return None
        on, why = bat_mod.export_cap(self._sell_now(cfg), self._grid_w(cfg), float(cfg.get("export_cap_below") or 0.0))
        control = self._state(ENT_EXPORT_CAP) == "on"
        lim, normal = cfg.get("export_limit_on", 0), cfg.get("export_limit_off")
        dom = str(ent).split(".", 1)[0]
        if dom in ("switch", "input_boolean"):
            value = "on" if on else "off"
        else:
            value = float(lim if on else (normal if normal is not None else 100))
        return {"active": on, "reason": why, "control": control, "entity": ent,
                "normal": None if dom in ("switch", "input_boolean") else float(normal if normal is not None else 100),
                "cmd": {"entity": ent, "value": value} if control else None}

    def _battery_replan(self, cfg, s, bp, h, soc_kwh, hours=12, t0=None, now=None):
        """The next ``hours`` re-planned every cycle at 15-minute resolution (moprecont 1.8): the
        price entity's quarter prices when it has them (EPEX day-ahead is per 15 min since Oct 2025),
        else the hourly plan's; load/solar/EV/hot water from the 7-day plan, the first quarter from
        the live meters; ends where the 7-day plan wants to be. Returns optimise()'s dict plus "t"
        (epoch per step) and "dt_h"."""
        from . import battery as bat_mod
        need = ("buy_h", "load_h", "pv_h")
        if soc_kwh is None or not all(bp.get(k) for k in need) or h >= len(bp["buy_h"]) - 1:
            return None
        now = time.time() if now is None else float(now)
        k1 = min(len(bp["buy_h"]), h + hours)
        q0 = float(int(now // 900 * 900))
        t_h0 = (float(t0) if t0 is not None else q0 - (q0 % 3600)) + h * 3600.0
        nq = int((t_h0 + (k1 - h) * 3600.0 - q0) // 900)
        if nq < 2:
            return None
        tq = q0 + np.arange(nq) * 900.0
        idx = np.clip(((tq - t_h0) // 3600).astype(int) + h, h, k1 - 1)

        def qs(key, default=0.0):
            arr = bp.get(key)
            if not arr:
                return np.full(nq, default)
            a = np.asarray(arr, float)
            return a[np.minimum(idx, len(a) - 1)]
        buy, sell = qs("buy_h"), qs("sell_h")
        load, pv, ev, dhw = qs("load_h"), qs("pv_h"), qs("ev_h"), qs("dhw_h")
        margin = qs("margin_h") if bp.get("margin_h") else None
        # quarter prices: this cycle's price series (every price-sensor shape the engine reads),
        # where it covers the quarter
        try:
            pq = getattr(self, "_price_q", None)
            if pq is not None and len(pq[0]):
                g, pr = pq
                k = np.searchsorted(g, tq, side="right") - 1
                ok = (k >= 0) & (tq < g[-1] + 900) & np.isfinite(pr[np.clip(k, 0, len(pr) - 1)])
                buy = np.where(ok, pr[np.clip(k, 0, len(pr) - 1)], buy)
            ss = self._sell_series(cfg, tq, buy=buy)
            if ss is not None and cfg.get("feed_in_entity"):
                sell = np.where(np.isfinite(np.asarray(ss, float)), np.asarray(ss, float), sell)
        except Exception:   # noqa: BLE001
            pass
        house = self._house_now_w(cfg)
        pv_now = _numv(self._snum(cfg.get("pv"))) if cfg.get("pv") else None
        if house is not None:
            load[0] = max(0.0, house)
        if pv_now is not None:
            pv[0] = max(0.0, pv_now)
        soc_end = (bp.get("soc_kwh") or [None] * k1)[k1 - 1] if k1 - 1 < len(bp.get("soc_kwh") or []) else None
        try:
            out = bat_mod.optimise(buy, sell, load, pv, s, soc_kwh, ev_h=ev, flex_h=dhw, end_soc_kwh=soc_end,
                                   snap_strength=self._storm_strength(cfg), dt_h=0.25, margin_w=margin)
        except Exception:       # noqa: BLE001
            return None
        out["t"] = [int(x) for x in tq]
        out["dt_h"] = 0.25
        out["buy_q"] = [round(float(x), 4) for x in buy]
        return out

    @staticmethod
    def _hours_left(soc_kwh, s, bp, h):
        """Backup time now: hours the charge carries the planned use (p50) after losses."""
        ld = bp.get("load_h") or []
        if soc_kwh is None or not ld:
            return None
        left, hrs = float(soc_kwh), 0
        for w in ld[h:h + 72]:
            left -= max(0.0, float(w)) / 1000.0 / s["eta"]
            if left <= 0:
                break
            hrs += 1
        return hrs

    def _sources_block(self, cfg):
        """Data sources for the health page: per series of the 8-day history the entity and its
        coverage, plus the heat source the fit uses (replaces AppDaemon's heat_flows data quality)."""
        wk = self._week
        if not wk or "grid" not in wk:
            return {"loaded": False}
        spec = {k: e for k, e, _m in week_mod.week_spec(cfg, self.house)}
        rows = []
        for k, e in spec.items():
            if k.endswith("|sp") or k.endswith("|valve") or k.startswith("I#"):
                continue
            a = wk.get(k)
            cov = 0.0 if a is None else float(np.isfinite(a).mean())
            rows.append({"key": k, "entity": e, "coverage": round(cov, 3)})
        if wk.get("I") is not None:
            rows.append({"key": "I", "entity": ", ".join(entity_list(cfg.get("internal_gains"))),
                         "coverage": round(float(np.isfinite(wk["I"]).mean()), 3)})
        return {"loaded": True, "days": round((wk["grid"][-1] - wk["grid"][0]) / 86400, 1),
                "age_min": round((time.time() - self._week_t) / 60), "rows": rows,
                "heat_source": fitdata_mod.heat_source(cfg, wk)}
    def _plan_ctx(self, cfg, grid, sps, inp, price):
        """The optimiser context from the Doelen entities (profile weights, comfort band with ATG limits,
        night setback, effective price) plus the fan/CO2 and blinds models (criteria.py, fan.py,
        blinds.py). (None, None) on any problem: the plan then falls back to the plain band."""
        from .const import (ENT_BAND, ENT_COMFORTKLASSE, ENT_LUCHT, ENT_NACHT, ENT_NACHT_END, ENT_NACHT_MIN,
                            ENT_NACHT_START, ENT_PROFIEL, ENT_W_AIR, ENT_W_CALM, ENT_W_COMFORT, ENT_W_PRICE, ENT_W_SUN)
        mc = plan_mod.mc
        try:
            n = len(grid)
            ents = {"profile": ENT_PROFIEL, "air": ENT_LUCHT, "comfort_class": ENT_COMFORTKLASSE, "night": ENT_NACHT,
                    "night_start": ENT_NACHT_START, "night_end": ENT_NACHT_END, "night_min": ENT_NACHT_MIN,
                    "band": ENT_BAND, "w_comfort": ENT_W_COMFORT, "w_air": ENT_W_AIR, "w_price": ENT_W_PRICE,
                    "w_calm": ENT_W_CALM, "w_sun": ENT_W_SUN}
            cr = crit_mod.criteria(mc, self._state, lambda e: _num(self._st(e)) if e else None, ents, cfg.get("weights"))
            trm = crit_mod.running_mean(mc, grid, self._week, np.asarray(inp["T_o"], float)[:n])
            sp_base = np.tile(np.asarray(sps, float)[:mc.NC], (n, 1))
            nmin = [float(z.get("night_min", cr["night_min"])) for z in self.house.get("zones", [])][:mc.NC]
            price_s = np.asarray(inp.get("price") if inp.get("price") is not None else np.full(n, price), float)
            pv = getattr(self, "_pv_raw", None)
            # keep the plan clear of the safety net: the band never reaches fallback_cold minus the
            # zone's own prediction error (the plan aimed at the trip line with band 1.0)
            r1 = list(self._track.get("rmse_1h") or [])[:mc.NC] if int(self._track.get("rmse_1h_n") or 0) >= 8 else []
            r1 = r1 + [None] * (sp_base.shape[1] - len(r1))
            band_zone = crit_mod.safe_band(cr["w"]["band"], r1, float(cfg.get("fallback_cold", 1.0)))
            cr["band_zone"] = [round(b, 2) for b in band_zone]
            ctx = crit_mod.build_ctx(mc, grid, sp_base, inp, price_s, cr, trm, nmin, band_zone=band_zone,
                                     pv=None if pv is None else np.asarray(pv, float)[:n],
                                     base_load=float(self._base_series(cfg, [time.time()])[0]),
                                     export=self._export_series(cfg, grid, price_s),
                                     cooled=bool(cool_mod.merge_cooling((cfg.get("extras") or {}).get("cooling"))
                                                 or split_mod.merge_split((cfg.get("extras") or {}).get("split"))))
            if inp.get("price_gas") is not None:
                ctx["price_gas"] = np.asarray(inp["price_gas"], float)[:n]
            # heat source per end-use (#27): gas, district heat or a resistive element price the
            # delivered heat over their efficiency; a heat pump keeps the COP path
            ctx.update(src_mod.space_ctx(cfg, price_gas=ctx.get("price_gas"),
                                         price_el=np.asarray(inp["price"], float)[:n] if inp.get("price") is not None else None,
                                         q_loss_w=float((self._plant or {}).get("q_loss", 250.0))))
            self._actuator_models(cfg, ctx, grid, inp, cr)
            return ctx, cr
        except Exception as err:
            self._ctx_error = repr(err)
            return None, None
    def _actuator_models(self, cfg, ctx, grid, inp, cr):
        """Fan/CO2 and blinds models into the optimiser context (AppDaemon build_ctx)."""
        mc = plan_mod.mc
        ex = cfg.get("extras") or {}
        now = time.time()
        act = self._act
        active = self._mpc_active()
        fcfg = fan_mod.merge_fan(ex.get("fan"))
        if fcfg:
            E_week = None
            wk = self._week or {}
            if wk.get("co2") is not None and wk.get("Qv") is not None:
                with np.errstate(all="ignore"):
                    E_week = mc.co2_emission(np.asarray(wk["co2"], float), np.asarray(wk["Qv"], float),
                                             float(fcfg.get("infiltration", 45.0)), float(fcfg.get("volume", 268.0)),
                                             float(fcfg.get("co2_out", 420.0)))
            E = fan_mod.emission_profile(grid, wk.get("grid"), E_week)
            ctx["co2"] = fan_mod.co2_model(fcfg, self._snum(fcfg.get("co2")), E)
            cur = self._snum(fcfg["entity"], "percentage")
            if self._sstate(fcfg["entity"]) == "off":
                cur = 0.0
            toggle_on = not fcfg.get("toggle") or self._sstate(fcfg["toggle"]) == "on"
            fixed_val, until = None, 0.0
            if now < float(act.get("fan_override") or 0) and cur is not None:
                fixed_val, until = cur, float(act["fan_override"])
            else:
                val, _why = fan_mod.fan_floor(fcfg, self._snum(fcfg.get("demand")), self._snum(fcfg.get("rh_guard")),
                                              [self._snum(e) for e in fcfg.get("co2_guard") or []])
                if val is not None:
                    fixed_val, until = val, max(float(act.get("fan_guard_until") or 0), now + 1800)
            ctx["fan"] = fan_mod.fan_model(fcfg, grid, ctx["co2"], cr["co2_target"], cur=cur, fixed_val=fixed_val,
                                           fixed_until=until, writes=active and toggle_on,
                                           fan_fit=self._track.get("fan_fit"), cooling=bool(act.get("cool_summer")))
            act["fan_least"] = float(ctx["fan"]["base"][0])
        bcfg = blinds_mod.merge_blinds(ex.get("blinds"))
        if bcfg:
            ids = [r["id"] for r in self.house.get("rooms", [])]
            zi = ids.index(bcfg["zone"]) if bcfg.get("zone") in ids else 0
            cur = self._snum(bcfg["entity"], "current_position")
            toggle_on = not bcfg.get("toggle") or self._sstate(bcfg["toggle"]) == "on"
            ctx["blind"] = blinds_mod.blind_model(
                bcfg, grid, np.asarray(inp["T_o"], float)[:len(grid)], zi, cur=cur,
                override_until=float(act.get("blind_override") or 0), writes=active and toggle_on,
                lat=float(ex.get("latitude") or self.location[0] or 52.2),
                lon=float(ex.get("longitude") or self.location[1] or 6.9))
    def _persistent_disturbance(self, names, now=None):
        """80 % of the mean Kalman disturbance per room over the last 24 h (W), limited to +-400 W
        (AppDaemon persistent_disturbance); zeros with fewer than 48 quarter samples."""
        mc = plan_mod.mc
        now = time.time() if now is None else float(now)
        ring = self._act.get("past_ring") or {}
        out = np.zeros(mc.NZ)
        enough = False
        for i, nm in enumerate(names[:mc.NZ]):
            pts = [v for t, v in (ring.get(f"{nm}|d") or []) if now - 86400 <= t <= now and v is not None]
            if len(pts) >= 48:
                out[i] = float(np.clip(0.8 * np.mean(pts), -400.0, 400.0))
                enough = True
        return out if enough else None
    def _sun_plant(self, cfg):
        """The plant for sun forecasts: without a window-gain sensor (solar_gain) the model was fitted
        on the PV signal itself, so PV watts go in 1:1 (a stored sun-per-PV ratio from older fits,
        pinned at its 0.05 floor by an all-zero sensor, would hide the sun from the plan)."""
        pl = self._plant or {}
        if cfg.get("solar_gain"):
            return pl
        return dict(pl, sol_ratio=1.0, sol_ratio_h=None)
    def _snap_horizon(self, cfg):
        """Plan horizon (h) and terminal-value scale from the outlook events (outlook.plan_effect):
        cold snap / expensive stretch pre-heat, mild spell coasts, heatwave pre-cools (AppDaemon
        parity for the cold snap).

        When the 7-day outlook sees a cold snap (p10 drops snap_delta_k below now within 24-120 h),
        the plan looks further ahead (snap_horizon_h, max 96 h) and values heat left in the house at
        the end of the horizon higher (1 + snap_boost x strength, max 3), so it pre-heats in cheap
        hours before the cold arrives. Otherwise: PLAN_H and 1.0. It looks no further than the
        anticipation time the user set (and never less than PLAN_H).
        """
        out = (getattr(self, "_act", None) or {}).get("outlook") or {}
        ev = dict(out.get("acts_on") or out)          # only what comes within the anticipation time
        sw = self._anticipation()
        if not sw["anticipate_cold_snap"]:
            ev.pop("cold_snap", None)
        if not sw["anticipate_heatwave"]:
            ev.pop("heatwave", None)
        ocfg = {**outlook_mod.OUTLOOK_DEFAULTS, **{k: v for k, v in (cfg or {}).items() if v is not None}}
        h, scale, precool = outlook_mod.plan_effect(ev, ocfg, PLAN_H)
        h = min(h, max(PLAN_H, int(self._ahead_h())))
        if not sw["preheat"]:
            scale = min(scale, 1.0)        # no extra value for heat stored ahead
        self._precool_k = precool if sw["precool"] else 0.0
        return h, scale
    def _anticipation(self):
        """Goals-page switches; a missing/unknown entity counts as on (the old behaviour)."""
        from .const import ENT_ANT_COLD, ENT_ANT_HEAT, ENT_PRECOOL, ENT_PREHEAT
        ents = {"preheat": ENT_PREHEAT, "precool": ENT_PRECOOL,
                "anticipate_cold_snap": ENT_ANT_COLD, "anticipate_heatwave": ENT_ANT_HEAT}
        try:
            return {k: self._state(e) != "off" for k, e in ents.items()}
        except Exception:       # noqa: BLE001 - no HA (bench/tests)
            return {k: True for k in ents}
    def _ahead_h(self):
        """How many hours before it comes the house reacts to what the 7-day outlook sees (the slider);
        without the entity as far as the outlook looks for it."""
        from .const import ENT_ANT_HOURS
        try:
            v = _num(self._st(ENT_ANT_HOURS))
        except Exception:       # noqa: BLE001 - no HA (bench/tests)
            v = None
        return outlook_mod.AHEAD_MAX_H if v is None else min(max(float(v), 0.0), outlook_mod.AHEAD_MAX_H)
    def _pv_policy(self, cfg):
        from .const import ENT_PV_POLICY
        try:
            v = self._state(ENT_PV_POLICY)
        except Exception:       # noqa: BLE001
            v = None
        return v if v in ("auto", "self_consume", "export_first") else (cfg or {}).get("pv_policy") or "auto"
    def _shift_decisions(self, now=None):
        """Warm start: the previous plan's 2 h block decisions; on a 2 h boundary they move one block
        (AppDaemon shift_decisions). Dropped when older than an hour (a restart, a long gap)."""
        prev = getattr(self, "_prev_dec", None)
        now = time.time() if now is None else float(now)
        if not prev or now - prev[1] > 3600:
            return None
        dec = prev[0]
        if int(now // DT_S * DT_S) % (2 * 3600) == 0:
            return {k: (list(v) if k == "zoff" else list(v[1:]) + list(v[-1:])) for k, v in dec.items()}
        return {k: list(v) for k, v in dec.items()}
    def _usual_step(self, cfg, temps, sps):
        """Is this a cycle of usual control (usual.py)? Notes a start, an end and a stop in the log."""
        st = self._act.setdefault("usual", {})
        gaps = [float(s) - float(t) for t, s, z in zip(temps, sps, self.house.get("zones", []))
                if z.get("climate") and t is not None and s is not None and t == t]      # only rooms it can heat
        most = float(cfg.get("usual_max_days") or usual_mod.MAX_DAYS)
        active, turn, why = usual_mod.step(st, self._state(ENT_USUAL) == "on", max(gaps) if gaps else None, max_days=most)
        if why:
            self.event(usual_mod.TEXT[why])
        if why in ("limit", "cold"):
            self._act.setdefault("notify", []).append(["mpc_heating_usual", "HeatMind", usual_mod.TEXT[why]])
        return usual_mod.summary(st, active, turn, why, most)
    def set_usual_days(self, days):
        """The drawn days of usual control (ISO dates); an empty list cancels them."""
        out = usual_mod.set_days(self._act.setdefault("usual", {}), days)
        self._dirty = True
        return out
    def _gate_veto(self, out, temps, cfg, inp):
        """Reason to keep the heat pump off although the plan asks for heat, or None (AppDaemon
        gate_veto): the house already warmer than wanted, a room clearly too warm (unless another
        is really cold), or strong sun on the windows the coming hour."""
        mc = plan_mod.mc
        ctx = out.get("ctx") or {}
        if ctx.get("warm") is None or ctx.get("lower") is None:
            return None
        nc = mc.NC
        T = np.array([np.nan if t is None else float(t) for t in list(temps)[:nc]], float)
        warm = np.asarray(ctx["warm"][0], float)[:nc]
        lower = np.asarray(ctx["lower"][0], float)[:nc]
        # the preference itself (setpoint − thermostat offset), NOT ctx['pref']: inside the night window
        # that drops to 'niet kouder dan', which made every night look 'warmer than wanted' and kept the
        # heat pump off while rooms got cold (AppDaemon: warm − warm_k)
        warm_k = float(((getattr(self, "_criteria", None) or {}).get("w") or {}).get("warm_k", 1.0))
        pref = warm - warm_k
        # a room counts as really cold against its normal lower limit, not the night limit
        if ctx.get("night") is not None and bool(np.asarray(ctx["night"])[0]):
            band = float(((getattr(self, "_criteria", None) or {}).get("w") or {}).get("band", 1.0))
            lower = np.maximum(lower, pref - band)
        ok = np.isfinite(T)
        if not ok.any():
            return None
        names = [z["name"] for z in self.house.get("zones", [])][:nc]
        dev = float(np.mean((T - pref)[ok]))
        cold = bool(np.any((lower - T)[ok] > float(cfg.get("gate_cold_k", 0.5))))
        hot = [names[z] for z in range(nc) if ok[z] and T[z] >= warm[z] + float(cfg.get("gate_hot_k", 0.5))]
        if dev >= float(cfg.get("gate_warm_k", 0.5)):
            return f"huis al {dev:+.1f} K boven de voorkeur"
        if hot and not cold:
            return f"te warm in {', '.join(hot)}"
        sun = float(np.mean(np.asarray((inp or {}).get("S", [0.0]), float)[:4]))
        if sun >= float(cfg.get("gate_sun_w", 1500.0)) and dev >= -0.8 and not cold:
            return f"zon op de ramen ({sun:.0f} W verwacht het komende uur)"
        return None
    def _mpc_active(self):
        """True while the integration writes to the heating (marker switch on, no fallback)."""
        return self._state("switch.mpc_heating_active") == "on" and int(self._track.get("bad_cycles") or 0) == 0
    def _learn_auto_cfg(self):
        """Auto-learning settings from the integration's own entities (live)."""
        from .const import ENT_LEER_AUTO, ENT_LEER_BUDGET, ENT_LEER_SCHAAL
        on = self._state(ENT_LEER_AUTO)
        scale = _num(self._st(ENT_LEER_SCHAAL))
        budget = _num(self._st(ENT_LEER_BUDGET))
        return {"on": on == "on" if on is not None else bool(self.cfg.get("learn_auto", True)),
                "scale": learn_mod.AUTO_SCALE if scale is None else scale,
                "budget": learn_mod.AUTO_BUDGET if budget is None else budget}
    def _apply_learning(self, out, inp, grid, price, cfg):
        """Learning session / auto-learning on the optimised plan (learn.apply); ends an expired session
        and asks for the refit that follows it (run on the loop by the coordinator)."""
        mc = plan_mod.mc
        self._learn_info, self._learn_master = None, None
        if learn_mod.session_expired(self._track):
            rec = learn_mod.finish_session(self._track, "periode voorbij")
            self.event(f"Leermodus klaar (periode voorbij): {rec.get('steps') or 0} kwartieren gevarieerd, "
                       f"leerkosten € {rec.get('cost_eur') or 0:.2f}. Er volgt een fit.")
            self._refit_pending = "na leermodus"
        opt = out.get("plan") or {}
        if not opt.get("optimised") or opt.get("res") is None or grid is None or self._est is None:
            return
        try:
            fixed = np.zeros(mc.NC, bool)
            skip = set(getattr(self, "_no_reading", []) or []) | set(getattr(self, "_no_pref", []) or [])
            ovr = self._act.get("overrides") or {}
            held = self._track.get("holds") or {}         # zones the safety net put back on normal
            for i, z in enumerate(self.house.get("zones", [])[:mc.NC]):
                fixed[i] = z["name"] in skip or z.get("id") in ovr or z.get("id") in held
            price_s = (inp or {}).get("price")
            price_s = np.asarray(price_s, float) if price_s is not None else np.full(len(grid), float(price))
            new, info, moff = learn_mod.apply(
                mc, opt, out["ctx"], grid, inp, fixed, price_s, sysd=self._est.system, p=self._p,
                plant=self._plant, x0=self._est.T, d0=self._est.d, track=self._track,
                auto_cfg=self._learn_auto_cfg(), active=self._mpc_active(),
                master_gate=self._track.get("master_gate"), has_master=bool(cfg.get("master")),
                supply_control=bool(cfg.get("supply_setpoint")), sup_limits=plan_mod.SUPPLY_LIMITS)
            out["plan"] = new
            self._learn_info, self._learn_master = info, moff
        except Exception as err:            # learning must never break the cycle
            self._learn_info = {"state": "fout", "text": f"Leermodus overgeslagen: {err!r}"}
    def _future_series(self, summary, inp, grid, sup_base):
        """Extra per-step plan series for mpc.json 'future' (COP, ventilation, EV plan, supply base)."""
        mc = plan_mod.mc
        ser = summary.get("series")
        if not ser or grid is None:
            return
        n = len(grid)
        try:
            if ser.get("Tw") and inp is not None and inp.get("T_o") is not None:
                c = mc.cop(self._plant, np.asarray(ser["Tw"], float), np.asarray(inp["T_o"][:n], float))
                if src_mod.space(self.cfg)["type"] == "heat_pump":
                    ser["cop"] = [round(float(v), 2) for v in c]
        except Exception:
            pass
        if inp is not None and inp.get("Qv") is not None:
            ser["Qv"] = [round(float(v), 1) for v in np.asarray(inp["Qv"])[:n]]
        if sup_base is not None:
            ser["sup_base"] = [round(float(v), 1) for v in np.asarray(sup_base)[:n]]
        ev = (summary.get("extras") or {}).get("ev") or {}
        pts = [(float(p["t"]), float(p["w"])) for p in ev.get("plan") or [] if p.get("w") is not None]
        if pts:
            ts = np.array([t for t, _ in pts])
            idx = np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, len(pts) - 1)
            ser["ev_plan"] = [round(pts[i][1] if grid[k] < ts[-1] + 3600 else 0.0, 0)
                              for k, i in enumerate(idx)]
    def _network_block(self, out, inp, summary, cfg):
        """RC-network payload (network.py, AppDaemon network_json) + per-edge flows into the ring."""
        mc = plan_mod.mc
        if self._est is None or self._p is None or inp is None:
            return None
        first = lambda k, d=0.0: float(np.asarray(inp[k])[0]) if inp.get(k) is not None and len(inp[k]) else d
        inp0 = {"T_o": first("T_o", 10.0), "T_att": first("T_att", first("T_o", 10.0)),
                "S": first("S"), "I": first("I"), "Qv": first("Qv"),
                "Iz": None if inp.get("Iz") is None or not len(inp["Iz"]) else np.asarray(inp["Iz"], float)[0],
                "Sh": (self._act.get("kalman_in") or {}).get("shower") or 0.0, "Tp": self._plant_now()}
        res = (out.get("plan") or {}).get("res") or {}
        Q0 = np.asarray(res["Q"])[0] if res.get("Q") is not None and len(res["Q"]) else None
        now = time.time()
        told = self._act.get("kalman_in") or {}
        if told.get("ok") and told.get("rooms") and now - told.get("t", 0) < 1200:
            Q0 = told["rooms"]           # what the filter was told; its "disturbance" is what comes on top of that
        ring = self._act.setdefault("past_ring", {})
        flows = net_mod.edge_flows(mc, self._p, np.asarray(self._est.T, float), inp0["T_o"], inp0["T_att"])
        for k, f in enumerate(flows):
            ring_mod.append(ring, f"flow|{k}", int(now), f, now=now)
        grid = [now - 86400 + DT_S * (i + 1) for i in range(96)]
        flow_hist = [[ring_mod.value_at(ring.get(f"flow|{k}") or [], t) for t in grid] for k in range(len(flows))]
        sc = (self.last_fit or {}).get("score") or (self._track.get("fit_val") or {})
        # heat out of the heating water the filter was not told about (valves idle, pump in bursts)
        cv, told = self._cv_heat, self._act.get("kalman_in") or {}
        water = cv[1] - (told.get("radiators") or 0.0) - (told.get("passive") or 0.0) if cv and now - cv[0] < 1200 else 0.0
        return net_mod.build_network(mc, self._p, self._plant, self._est, inp0, self.house.get("rooms", []),
                                     Q0=Q0, measured=summary.get("measured"), cfg=cfg, week=self._week,
                                     history=self._track.get("param_history"), flow_hist=flow_hist,
                                     val=sc.get("rmse_all"), water=water)
    def _model_block(self):
        """mpc.json 'model' block (AppDaemon write_json): fit time/reason/last attempt, validation
        errors per zone, plant parameters and the model's heat-loss coefficient."""
        mc = plan_mod.mc
        fit = self.last_fit or {}
        sc = fit.get("score") or (self._track.get("fit_val") or {})
        info = dict(fit.get("plant_info") or (self._track.get("fit_last") or {}).get("plant_info")
                    or {"skipped": "nog geen fit met gemeten warmte",
                        "heat_source": fitdata_mod.heat_source(self.cfg, self._week)})
        try:
            if self._p is not None:
                info["h_model"] = round(float(mc.model_h(self._p)), 1)
        except Exception:
            pass
        plant = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in (self._plant or {}).items()
                 if isinstance(v, (int, float, str, list, tuple))}
        return {"fit_time": fit.get("time"), "reason": fit.get("reason") or "fit",
                "last_attempt": {k: v for k, v in (self._track.get("fit_last") or {}).items()},
                "val_rmse_6h": sc.get("rmse_6h"), "train_rmse_6h": (fit.get("train") or {}).get("rmse_6h"),
                "val_closed_loop": sc.get("rmse_closed_loop"),
                "mismatch": int(self._track.get("mismatch") or 0),
                "refits": (self._track.get("refits") or [])[-5:],
                "tau_hist": (self._track.get("tau_hist") or [])[-30:],
                "restorable": bool(getattr(self, "_prev_model", None)),
                "plant_info": info or None, "plant": plant}
    def _cycle_ring_values(self, out, summary, names, sps, sup_base, inp):
        """Derived values of this cycle for the past ring (plan, base, model disturbance, COP)."""
        mc = plan_mod.mc
        vals = {}
        zones = summary.get("zones") or {}
        for i, z in enumerate(self.house.get("zones", [])):
            nm = z["name"]
            vals[f"{nm}|sp_plan"] = (zones.get(nm) or {}).get("sp_now")
            vals[f"{nm}|sp_base"] = None if i >= len(sps) or sps[i] is None else round(float(sps[i]), 2)
        try:
            d = self._est.d if self._est is not None else None
            for i, nm in enumerate(names):
                if d is not None and i < len(d):
                    vals[f"{nm}|d"] = round(float(d[i]), 0)
        except Exception:
            pass
        if self._rest:
            vals["hf_rest"] = round(float(np.mean([v for _t, v in self._rest])), 0)
        vals["sup_plan"] = summary.get("sup_now")
        pv = getattr(self, "_pv_raw", None)
        if pv is not None and len(pv):
            vals["pv"] = round(float(pv[0]), 0)
        if sup_base is not None and len(sup_base):
            vals["sup_base"] = round(float(sup_base[0]), 1)
        res = (out.get("plan") or {}).get("res") or {}
        if res.get("P") is not None and len(res["P"]):
            vals["P_plan"] = round(float(res["P"][0]), 0)
        if res.get("F") is not None and len(res["F"]):
            vals["F_plan"] = round(float(res["F"][0]), 0)
        if res.get("Tw") is not None and len(res["Tw"]) and inp is not None and inp.get("T_o") is not None:
            try:
                vals["cop_pred"] = round(float(mc.cop(self._plant, np.asarray(res["Tw"][:1], float),
                                                      np.asarray(inp["T_o"][:1], float))[0]), 2)
            except Exception:
                pass
        if inp is not None and inp.get("Qv") is not None and len(inp["Qv"]) and not self.cfg.get("ventilation"):
            vals["Qv"] = round(float(inp["Qv"][0]), 0)
        ex = summary.get("extras") or {}
        if (ex.get("fan") or {}).get("level") is not None:
            vals["fan_plan"] = round(float(ex["fan"]["level"]), 0)
        if (ex.get("blinds") or {}).get("position") is not None:
            vals["blind_plan"] = round(float(ex["blinds"]["position"]), 0)
        return {k: v for k, v in vals.items() if v is not None}
    def _state(self, entity_id):
        st = self._st(entity_id)
        return st.state if st is not None and st.state not in ("unavailable", "unknown", "") else None
    def _felt_adjust(self, sps, temps, t_out, cfg):
        """Comfort as felt (moprecont 1.9): each zone's air setpoint corrected for cold outer surfaces
        and humidity, weighted by number.mpc_heating_felt_weight (0 = air only, the default)."""
        from . import felt as felt_mod
        from .const import ENT_FELT_WEIGHT
        w = _numv(self._state(ENT_FELT_WEIGHT))
        if w is None:
            w = float(cfg.get("felt_weight") or 0.0)
        self._felt_info = None
        if not w or w <= 0:
            return sps
        u = felt_mod.u_ext(cfg)
        hum = {r.get("name"): r.get("humidity") for r in cfg.get("rooms") or [] if r.get("humidity")}
        out, info = [], {}
        for i, z in enumerate(self.house.get("zones", [])):
            v = sps[i] if i < len(sps) else None
            t = temps[i] if i < len(temps) else None
            t = None if t is None or t != t else t
            rh = None
            if hum.get(z.get("name")):
                hv = _numv(self._snum(hum[z["name"]]))
                if hv is not None:
                    rh = felt_mod.rh_from_absolute(hv, t if t is not None else 20.0) if hv < 28.0 else hv
            nv, d = felt_mod.adjust(v, t, t_out, min(float(w), 1.0), rh, u)
            out.append(nv)
            info[z.get("id")] = {"felt_minus_air": d, "rh": None if rh is None else round(rh, 0),
                                 "air_sp": nv, "felt_sp": v}
        self._felt_info = {"weight": round(min(float(w), 1.0), 2), "u_ext": round(u, 2), "zones": info}
        return out

    def _controls_adjust(self, sps, cfg):
        """Apply the integration's own control entities (number/select) on the zone setpoints:
        per-zone voorkeur (number > 0 wins over the climate setpoint) + house-wide offset."""
        from .const import ENT_OFFSET, ZONE_PREF_PREFIX
        off = _num(self._st(ENT_OFFSET)) or 0.0
        out = []
        for i, z in enumerate(self.house.get("zones", [])):
            v = sps[i] if i < len(sps) else None
            if v is None:
                out.append(v)
                continue
            pref = _num(self._st(f"{ZONE_PREF_PREFIX}{z['id']}"))
            if pref is not None and pref > 0:
                v = pref
            out.append(round(float(v) + off, 2))
        return out
    def _goals_block(self, cfg):
        """Doelen-pagina blok (mpc.html contract): entities + live waarden + terms/pareto/weights."""
        from .const import (ENT_AWAY_HOURS, ENT_AWAY_K, ENT_BAND, ENT_BEZOEKERS, ENT_BOILER,
                            ENT_COMFORTKLASSE, ENT_CV_MODUS, ENT_LUCHT, ENT_NACHT,
                            ENT_NACHT_END, ENT_NACHT_MIN, ENT_NACHT_START, ENT_OFFSET,
                            ENT_PROFIEL, ENT_W_AIR, ENT_W_CALM,
                            ENT_W_COMFORT, ENT_W_PRICE, ENT_W_SUN, PROFILES, ZONE_PREF_PREFIX)
        terms = dict((self._last_plan or {}).get("terms") or {})
        outlook = self._act.get("outlook") or {}
        pareto = outlook.get("pareto") or {}
        # 'normaal' = the optimiser's own baseline simulation of this cycle (AppDaemon opt['base_terms']);
        # the pareto row is only a fallback for plans without base terms
        bt = dict((self._last_plan or {}).get("base_terms") or {})
        if bt:
            terms_base = bt
        else:
            base_row = next((r for r in pareto.get("rows") or [] if r.get("profile") in ("Balans", "Zuinig")), None)
            terms_base = {"energie": (base_row or {}).get("energie") or 0.0, "comfort": 0.0, "lucht": 0.0, "rust": 0.0}
            terms_base["totaal"] = terms_base["energie"]
        TERM_KEYS = ("energie", "comfort", "lucht", "rust", "totaal", "kwh", "starts",
                     "kh_onder", "kh_boven", "kh_voorkeur", "kh_warm", "ppmh", "co2_max")
        terms_base = {k: terms_base.get(k) for k in TERM_KEYS}
        cls = self._state(ENT_COMFORTKLASSE) or "II"
        atg = {"I": [20.0, 24.0], "II": [19.0, 25.0], "III": [18.0, 26.0]}.get(cls, [19.0, 25.0])
        air = self._state(ENT_LUCHT) or "Normaal"
        co2_target = {"Ruim": 800, "Normaal": 1000, "Zuinig": 1200}.get(air, 1000)
        ring = self._act.get("past_ring") or {}
        to = [v for _t, v in (ring.get("To") or []) if v is not None]
        trm = round(sum(to[-96:]) / len(to[-96:]), 1) if to else None
        ex = cfg.get("extras") or {}
        fcfg = ex.get("fan") or {}
        bcfg = ex.get("blinds") or {}
        bcfg2 = ex.get("boiler") or cfg.get("boiler") or {}
        return {
            "entities": {"profile": ENT_PROFIEL, "cv": ENT_CV_MODUS, "air": ENT_LUCHT,
                         "comfort_class": ENT_COMFORTKLASSE, "night": ENT_NACHT,
                         "night_start": ENT_NACHT_START, "night_end": ENT_NACHT_END,
                         "night_min": ENT_NACHT_MIN, "offset": ENT_OFFSET, "visitors": ENT_BEZOEKERS,
                         "presence_override": home_mod.switch_of(cfg), "boiler": ENT_BOILER,
                         "away_k": ENT_AWAY_K, "away_hours": ENT_AWAY_HOURS,
                         "band": ENT_BAND, "w_comfort": ENT_W_COMFORT, "w_air": ENT_W_AIR,
                         "w_price": ENT_W_PRICE, "w_calm": ENT_W_CALM, "w_sun": ENT_W_SUN,
                         "zone_pref_prefix": ZONE_PREF_PREFIX},
            "profiles": list(PROFILES),
            "profile": self._state(ENT_PROFIEL) or cfg.get("profile", "Balans"),
            "air": air, "cls": cls, "cv": self._state(ENT_CV_MODUS),
            "night": self._state(ENT_NACHT) == "on",
            "night_start": str(self._state(ENT_NACHT_START) or "")[:5],
            "night_end": str(self._state(ENT_NACHT_END) or "")[:5],
            "night_min": _numv(self._state(ENT_NACHT_MIN)),
            "terms": {k: terms.get(k, 0.0 if k not in ("co2_max",) else None) for k in TERM_KEYS},
            "terms_base": terms_base,
            "pareto": pareto,
            "weights": {"band": _numv(self._state(ENT_BAND)) or 1.0,
                        "w_under": _numv(self._state(ENT_W_COMFORT)),
                        "w_track": _numv(self._state(ENT_W_COMFORT)),
                        "alpha": _numv(self._state(ENT_W_PRICE)),
                        "w_iaq": _numv(self._state(ENT_W_AIR))},
            "trm": trm, "atg": atg, "co2_target": co2_target, "co2_max": 1400,
            "anticipation": dict(self._anticipation(), hours=self._ahead_h()),
            "battery_entities": {"mode": "select.mpc_heating_battery_mode", "safety": "number.mpc_heating_battery_safety",
                                 "reserve_ev": "number.mpc_heating_battery_reserve_ev",
                                 "reserve_flex": "number.mpc_heating_battery_reserve_flex",
                                 "control": "switch.mpc_heating_battery_control",
                                 "trading": "number.mpc_heating_battery_trading",
                                 "backup_hours": "number.mpc_heating_battery_backup_hours"},
            "anticipation_entities": _ant_entities(),
            "pv_policy": self._pv_policy(cfg), "pv_policy_entity": "select.mpc_heating_pv_policy",
            "fan": {"toggle": fcfg.get("toggle"), "active": bool(fcfg.get("entity")),
                    "guard": fcfg.get("co2_guard_ppm"), "curve": None},
            "blind": {"zone": (ex.get("blinds") or {}).get("zone") or "huis", "guard": None,
                      "toggle": bcfg.get("toggle"), "active": bool(bcfg.get("entity"))},
            "boiler": {"toggle": ENT_BOILER, "active": bool(bcfg2.get("entity")), "info": None},
            "terminal": terms.get("terminal"),
        }
    def _person_entities(self):
        if self._states is not None:
            return sorted(s.entity_id for s in self._states.async_all("person"))
        states = self._live_states()
        if states is None:
            return []
        if hasattr(states, "async_all"):
            return sorted(s.entity_id for s in states.async_all("person"))
        table = getattr(states, "table", None) or {}
        return sorted(k for k in table if k.startswith("person."))
    def _presence_bucket(self, t):
        lt = time.localtime(t)
        return (lt.tm_wday, lt.tm_hour)
    def _predict_presence(self, now):
        """Learned prediction from presence_hist: mean of the samples in the same
        (weekday, hour) bucket over the past week; None when nothing is known."""
        hist = self._act.get("presence_hist") or []
        vals = [h["present"] for h in hist
                if h.get("present") is not None and self._presence_bucket(h["t"]) == self._presence_bucket(now)]
        if not vals:
            return None
        return sum(1 for v in vals if v) * 2 >= len(vals)
    def _presence_hourly(self, hist, now, hours=168):
        """Last 7 days as one value per clock hour (majority of that hour's quarter samples):
        [{"t": hour start, "present": bool|None}]. mpc.json used to carry the last 168 quarter
        samples (42 h), which the dashboard drew as 7 days."""
        base = now - (now % 3600)
        start = base - (hours - 1) * 3600
        buckets = {}
        for h in hist:
            if h.get("present") is None or h.get("t", 0) < start:
                continue
            buckets.setdefault(int((h["t"] - start) // 3600), []).append(bool(h["present"]))
        out = []
        for i in range(hours):
            vals = buckets.get(i)
            out.append({"t": int(start + i * 3600),
                        "present": (sum(vals) * 2 >= len(vals)) if vals else None})
        return out
    def _presence_forecast(self, now, hours=168):
        hist = self._act.get("presence_hist") or []
        buckets = {}
        for h in hist:
            if h.get("present") is None:
                continue
            buckets.setdefault(self._presence_bucket(h["t"]), []).append(h["present"])
        base = now - (now % 3600)
        out = []
        for i in range(hours):
            t = base + i * 3600
            vals = buckets.get(self._presence_bucket(t))
            out.append((sum(1 for v in vals if v) * 2 >= len(vals)) if vals else None)
        return out
    def _presence_adjust(self, sps, cfg):
        """Presence-aware comfort. "I am away" (the timer) and a running holiday come first. Otherwise
        somebody is home when any person or device says so OR when the switch is on (presence.py). When
        that is unknown, the learned pattern decides if presence_predict is on. When nobody is home every
        zone setpoint is lowered by presence_away_k; heavy thermal mass scales the drop down (min 25 %).
        Without any presence signal nothing changes: heating stays manually switchable."""
        ent = cfg.get("presence")
        ov = home_mod.switch_of(cfg)
        persons = self._person_entities()
        now = time.time()
        away_until = float(self._act.get("presence_away_until") or 0)
        if away_until and away_until <= now:
            self._act.pop("presence_away_until", None)
            away_until = 0.0
        # optional holiday calendar (#96): an event running now = away, through the same away path
        hol_ent = cfg.get("holiday_calendar")
        hol = None
        if hol_ent:
            hst = self._st(hol_ent)
            if hst is not None and hst.state in ("on", "off"):
                hol = {"entity": hol_ent, "active": hst.state == "on",
                       "until": hst.attributes.get("end_time"), "title": hst.attributes.get("message")}
        present, by, who = home_mod.somebody_home(cfg, self._st, persons)
        if away_until:
            present, by = False, "timer"
        elif hol and hol["active"]:
            present, by = False, "holiday"
        ents = entity_list(ent)       # one entity or several (e.g. one person tracker per resident)
        # the Goals-page controls: the number entities when they exist (a host without them uses the
        # config), the prediction switch from the engine state (set by the presence_control service)
        from .const import ENT_AWAY_HOURS, ENT_AWAY_K
        predict_on = bool(self._act.get("presence_predict", cfg.get("presence_predict", True)))
        predicted = self._predict_presence(now) if predict_on else None
        if present is None and predicted is not None:
            present, by = predicted, "pattern"
        ek, eh = _numv(self._state(ENT_AWAY_K)), _numv(self._state(ENT_AWAY_HOURS))
        away_k = float(ek if ek is not None else (cfg.get("presence_away_k") or 2.0))
        away_hours = float(eh if eh is not None and eh > 0 else (cfg.get("presence_away_hours") or 8.0))
        mass = sum(float(z.get("emitter") or 40.0) for z in self.house.get("zones", []))
        factor = 1.0 if mass <= 200.0 else max(0.25, 200.0 / mass)
        drop = away_k * factor if present is False else 0.0
        hist = self._act.setdefault("presence_hist", [])
        # holiday days are not normal weeks: keep them out of the learned presence pattern
        hist.append({"t": int(now), "present": None if (hol and hol["active"]) else present})
        del hist[:-24 * 7 * 4]   # keep a week of quarter-hour samples
        self._dirty = True       # presence_hist moet de store in, anders leeg na een restart
        ent_label = ", ".join(ents) if ents else None
        self._act["presence"] = {"entity": ent_label or (f"auto: {', '.join(persons)}" if persons else None),
                                 "auto": bool(not ent and persons),
                                 "persons": persons,
                                 "state": (", ".join(self._st(e).state for e in ents if self._st(e)) or None),
                                 # who can tell (persons, phones, sensors), and what decided: switch, detected, timer,
                                 # holiday or pattern (nobody could tell, so what is usual at this hour)
                                 "detectors": who, "by": by,
                                 "override_entity": ov,
                                 "override_state": (self._st(ov).state if ov and self._st(ov) else None),
                                 "away_until": away_until or None, "away_active": bool(away_until),
                                 "away_hours": away_hours,
                                 "predict": predict_on, "predicted": predicted,
                                 "hist": self._presence_hourly(hist, now), "pred": self._presence_forecast(now),
                                 "present": present, "away_k": away_k, "mass_factor": round(factor, 3),
                                 "drop_applied_k": round(drop, 2), "t": now, "holiday": hol}
        if present is not False:
            return sps
        return [round(float(s) - drop, 2) if s is not None else s for s in sps]
    def _apply_overrides(self, summary, cfg, sps):
        """Manual zone changes (override_hours): while an override is active the zone keeps its
        manually set value instead of the plan's setpoint (AppDaemon st['overrides'])."""
        now = time.time()
        ov = self._act.setdefault("overrides", {})
        for k in [k for k, v in ov.items() if v.get("until", 0) <= now]:
            del ov[k]
        zones = summary.get("zones", {})
        for i, z in enumerate(self.house.get("zones", [])):
            if z["id"] in ov and i < len(sps) and z.get("name") in zones:
                info = zones[z["name"]]
                if info.get("sp_now") is not None:
                    info["sp_now"] = round(float(sps[i]), 2)
                    info["override"] = True
        if ov:
            summary["overrides"] = {k: {"value": v.get("value"), "until": v.get("until")} for k, v in ov.items()}
    def note_external_change(self, entity_id, value, now=None, context_id=None):
        """Record a manual setpoint change (called from the state listener in __init__).

        A climate entity whose setpoint changed to a value MPC did not write gets a zone override
        (override_hours); the master thermostat gets master_override (master_override_hours).
        Returns the zone id / "master" / None.
        """
        now = time.time() if now is None else float(now)
        cfg = self._effective_cfg()
        last = (self._act.get("zone_last_written") or {}).get(entity_id)
        if last is not None:
            own_ctx = last[2] if len(last) > 2 else None
            if context_id is not None and own_ctx is not None and context_id == own_ctx:
                return None                  # our own service call (HA context of the write)
            age = now - float(last[1])
            # value match only shortly after our write (cloud thermostats report late; tado rounds
            # to 0.5 K) - a person/schedule setting the same value later is a real change
            if age < 900 and abs(float(last[0]) - float(value)) < 0.55:
                return None
        if entity_id == cfg.get("master"):
            hours = float(cfg.get("master_override_hours", 3))
            self._act["master_override"] = now + hours * 3600
            self.event(f"handmatige wijziging master thermostaat: {float(value):.1f} °C", now)
            self._dirty = True
            return "master"
        for z in self.house.get("zones", []):
            if z.get("climate") == entity_id:
                until = control.override_until(now, float(cfg.get("override_hours", 1)))
                self._act.setdefault("overrides", {})[z["id"]] = {"value": float(value), "until": until}
                self._act.setdefault("zone_pref", {})[z["id"]] = float(value)   # a person's choice = the new preference
                self.event(f"handmatige wijziging {z.get('name', z['id'])}: {float(value):.1f} °C "
                           f"(MPC blijft eraf tot {time.strftime('%H:%M', time.localtime(until))})", now)
                self._dirty = True
                return z["id"]
        return None
    def _health(self, cfg, summary=None):
        """Health/capability report (level detection + checks) for the status sensor attribute."""
        def get_state(e, attribute=None):
            if not e:
                return None
            st = self._st(e)
            if st is None:
                return None
            if attribute == "forecast" and not st.attributes.get("forecast"):
                cached = self._weather_fc.get(e)
                if cached and cached[1]:
                    return cached[1]
            return st.attributes.get(attribute) if attribute else st.state
        try:
            rep = health_mod.report(cfg, self.house.get("zones", []),
                                    self.house.get("uncontrolled", []),
                                    get_state=get_state, track=self._track)
        except Exception as err:
            return {"error": repr(err)}
        try:
            ids = {c.get("id") for c in rep.get("checks") or []}
            extra = health_mod.extra_checks(
                cfg, get_state, track=self._track, week=self._week, ring=self._act.get("past_ring"),
                summary=summary, outlook=self._act.get("outlook"), cycle_s=self._act.get("cycle_s"),
                zones=self.house.get("zones", []), uncontrolled=self.house.get("uncontrolled", []),
                wrote=getattr(self, "_last_wrote", None), events=self._act.get("events"), act=self._act)
            # AppDaemon names: the extra checks replace a same-id basic check ('prediction' -> 'tracking')
            rep["checks"] = [c for c in rep.get("checks") or []
                             if c.get("id") not in {e["id"] for e in extra} and c.get("id") != "prediction"] + extra
            del ids
        except Exception as err:
            rep.setdefault("checks", []).append({"id": "health_extra", "status": "warn",
                                                 "title": "Uitgebreide controles mislukt", "detail": repr(err)})
        return rep
    def _maybe_outlook(self, cfg, summary):
        """Run the 7-day outlook at most once an hour (AppDaemon OutlookMixin, hourly job)."""
        now = time.time()
        prev = self._act.get("outlook") or {}
        # an outlook that failed (e.g. asked for right after a restart, before the first plan) is
        # retried on the next cycle instead of being kept for an hour
        # an outlook made before the measured week was loaded (a restart) is redone once it is there:
        # its calibration and fitted inputs were missing
        early = bool(prev) and prev.get("week_loaded") is False and getattr(self, "_week", None) is not None
        # another anticipation time: what to react to is decided again
        early = early or prev.get("ahead_h", self._ahead_h()) != self._ahead_h()
        if now - float(self._act.get("outlook_t") or 0.0) < 3600 and prev and not prev.get("error") and not early:
            summary["outlook"] = self._act["outlook"]
            return
        try:
            summary["outlook"] = self.run_outlook(cfg)
            self._act["outlook"] = summary["outlook"]
            self._act["outlook_t"] = now
        except Exception as err:
            summary["outlook"] = {"error": repr(err)}
    def _solcast_day_entities(self, cfg):
        """Solcast day sensors (detailedForecast p10/p50/p90): the configured solcast_days, else the
        BJReplay Solcast naming derived from solcast_now (forecast_today, _tomorrow, _day_3.._day_7)."""
        days = entity_list(cfg.get("solcast_days"))
        if days:
            return days
        now_ent = str(cfg.get("solcast_now") or "")
        if now_ent.startswith("sensor.") and now_ent.endswith("_power_now"):
            base = now_ent[:-len("power_now")]
            cands = [f"{base}forecast_today", f"{base}forecast_tomorrow"] + [f"{base}forecast_day_{i}" for i in range(3, 8)]
            return [e for e in cands if self._st(e) is not None]
        return []
    def _pv_bands(self, cfg, grid):
        """PV p50/p10/p90 (W) per step from the Solcast day sensors; the mean daily profile of the known
        days beyond them (AppDaemon OutlookMixin.solar_long). None without day sensors."""
        rows = []
        for e in self._solcast_day_entities(cfg):
            st = self._st(e)
            for f in ((st.attributes.get("detailedForecast") if st is not None else None) or []):
                t = price_mod._ts(f.get("period_start"))
                v = _numv(f.get("pv_estimate"))
                if t is None or v is None:
                    continue
                v10, v90 = _numv(f.get("pv_estimate10")), _numv(f.get("pv_estimate90"))
                rows.append((t, v * 1000.0, (v10 if v10 is not None else 0.5 * v) * 1000.0,
                             (v90 if v90 is not None else 1.4 * v) * 1000.0))
        if not rows:
            return None
        rows.sort()
        grid = np.asarray(grid, float)
        ts = np.array([r[0] for r in rows])
        idx = np.searchsorted(ts, grid, side="right") - 1
        ok = (idx >= 0) & (grid - ts[np.clip(idx, 0, None)] <= 3600)
        out = []
        for k in (1, 2, 3):
            v = np.array([r[k] for r in rows])
            a = np.full(len(grid), np.nan)
            a[ok] = v[idx[ok]]
            out.append(a)
        p50, p10, p90 = out
        missing = np.isnan(p50)
        if missing.any() and (~missing).sum() >= 96:
            tod = ((grid - grid[0]) // DT_S).astype(int) % 96
            prof = np.array([np.nanmean(p50[(tod == k) & ~missing]) if ((tod == k) & ~missing).any() else 0.0
                             for k in range(96)])
            p50 = np.where(missing, prof[tod], p50)
            p10 = np.where(missing, 0.4 * prof[tod], p10)
            p90 = np.where(missing, 1.5 * prof[tod], p90)
        return np.nan_to_num(p50), np.nan_to_num(p10), np.nan_to_num(p90)
    @staticmethod
    def _fresh_tradeoff(prev_out, now, cfg):
        """The battery trade-off sweep of an earlier outlook while it is younger than tradeoff_every_h
        (6 h): 15 full 3-day plans per run made the hourly cycle run past a minute on a small host."""
        tr = ((prev_out or {}).get("battery") or {}).get("tradeoff")
        if not isinstance(tr, dict) or not tr.get("points") or tr.get("t") is None:
            return None
        if now - float(tr["t"]) >= float(cfg.get("tradeoff_every_h", 6.0)) * 3600.0:
            return None
        return tr
    def run_outlook(self, cfg):
        """7-day outlook: the RC-model ensemble with a calibrated band (ensemble.py, AppDaemon
        OutlookMixin) plus the cold-snap lookahead and the hourly profile comparison (pareto)."""
        from datetime import date as _date
        mc = plan_mod.mc
        now = time.time()
        out = {"t": int(now), "cold_snap": None, "pareto": None}
        lp = getattr(self, "_last_plan", None)
        prev_out = self._act.get("outlook") or {}
        prev_par = prev_out.get("pareto") if isinstance(prev_out.get("pareto"), dict) else None
        reuse = pareto_mod.reuse_rows(prev_par, (lp or {}).get("profile"), (lp or {}).get("terms"), now,
                                      max_age_s=float(cfg.get("pareto_every_h", 4.0)) * 3600.0,
                                      horizon_h=pareto_mod.horizon(lp["sp_base"]) if lp else None)
        if reuse is not None:
            out["pareto"] = reuse        # the other profiles move slowly: re-optimised every few hours
        elif lp and self._est is not None:
            try:
                out["pareto"] = pareto_mod.compute_pareto_rows(
                    self._est.system, self._p, self._plant, self._est.T, self._est.d,
                    lp["inp"], lp["sp_base"], lp["sup_base"], lp["ctx"],
                    active_profile=lp["profile"], active_terms=lp["terms"],
                    weights_override=cfg.get("weights"),
                    sup_limits=tuple(cfg.get("supply_limits") or plan_mod.SUPPLY_LIMITS),
                    supply_control=bool(cfg.get("supply_setpoint")))
            except Exception as err:
                out["pareto"] = {"error": repr(err)}
        if not lp or self._est is None or self._p is None or getattr(self._est, "x", None) is None:
            out["error"] = "nog geen plan/model"
            return out
        N = ens_mod.DAYS * 96
        self._price_band = None
        inp7, grid = self._forecast_inputs(N)
        # outdoor temperature: hourly forecast, then the daily max/min, then persistence (wider band there)
        went = self._weather_ent(cfg)
        hourly = self._weather_attrs(cfg).get("forecast") or []
        daily = (self._weather_daily.get(went) or (0, []))[1] if went else []
        T_long, no_fc = fc.outdoor_long(hourly, daily, grid, _numv(self._snum(cfg.get("t_out"))))
        inp7 = dict(inp7, T_o=T_long, T_att=np.asarray(inp7["T_att"], float) - np.asarray(inp7["T_o"], float) + T_long)
        pv = self._pv_bands(cfg, grid)
        week = self._week
        I = week_mod.week_profile(week, "I", grid, float(np.asarray(inp7["I"])[0]))
        I = fitdata_mod.cap_internal(I, fitdata_mod.internal_max(cfg))
        Qv = week_mod.week_profile(week, "Qv", grid, float(np.asarray(inp7["Qv"])[0]))
        dhw_P = week_mod.week_profile(week, "dhw_P", grid, 0.0) if week and "dhw_P" in week else np.zeros(N)
        evx = (self._extras_cache or {}).get("ev") or {}
        ev = ev_outlook_series(evx, week, grid)   # plan where it covers, else last week's measured EV power
        band = getattr(self, "_price_band", None)
        Pd = np.diag(self._est.P)[mc.NX:] if getattr(self._est, "P", None) is not None else np.full(mc.NZ, 100.0 ** 2)
        ring = self._act.get("past_ring") or {}
        names = [r["name"] for r in self.house.get("rooms", [])]
        sd_b = ens_mod.disturbance_spread([ring.get(f"{nm}|d") for nm in names], mc.NZ, now)
        ocfg = {**outlook_mod.OUTLOOK_DEFAULTS, **{k: v for k, v in cfg.items() if v is not None}}
        st = self._track.setdefault("outlook_state", {})
        ahead, switches, t_out_now = self._ahead_h(), self._anticipation(), _numv(self._snum(cfg.get("t_out")))
        ctx = {"grid": grid, "n_plan": len(lp["sp_plan"]), "sp_plan": lp["sp_plan"], "sup_plan": lp["sup_plan"],
               "sp_base": np.asarray(lp["sp_base"], float)[0], "sup_base": float(np.asarray(lp["sup_base"])[-1]),
               "T_o": np.asarray(inp7["T_o"], float), "no_fc": no_fc,
               "att_off": np.asarray(inp7["T_att"], float) - np.asarray(inp7["T_o"], float),
               "I": I, "Qv": Qv, "price": np.asarray(inp7["price"], float), "price_fuel": inp7.get("price_gas"),
               "price_lo": None if band is None else band[1], "price_hi": None if band is None else band[2],
               "price_known": None if band is None else band[3],
               "pv50": None if pv is None else pv[0], "pv10": None if pv is None else pv[1],
               "pv90": None if pv is None else pv[2],
               "base_w": self._base_series(cfg, grid),
               "dhw_P": dhw_P, "ev": ev, "sysd": self._est.system, "p": self._p, "plant": self._sun_plant(cfg),
               "x0": np.asarray(self._est.T, float), "d0": np.asarray(self._est.d, float), "Pdd": Pd, "sd_b": sd_b,
               "zones": [{"id": z["id"], "name": z["name"]} for z in self.house.get("zones", [])],
               "cfg": {**ocfg, "pv_policy": self._pv_policy(cfg)}, "cal": (st.get("outlook_cal") or {}).get("factor") or {},
               "battery_soc": _numv(self._snum(cfg.get("battery_soc"))),
               "battery": self._battery_settings(cfg), "sell": self._sell_series(cfg, grid, buy=np.asarray(inp7["price"], float)),
               "battery_tradeoff": self._fresh_tradeoff(prev_out, now, cfg),
               "snap_strength": self._storm_strength(cfg), "t_out_now": t_out_now,
               "t_out_past": [ring_mod.value_at(ring.get("To") or [], now - 3600.0 * (24 - k)) for k in range(24)],
               "cold_hours": ahead if switches["anticipate_cold_snap"] else 0.0}
        t_start = time.time()
        ens = ens_mod.run(mc, ctx, members=int(float(cfg.get("outlook_members") or 40)), seed=self.outlook_seed)
        ens["seconds"] = round(time.time() - t_start, 1)
        # calibration: store today's forecasts per lead, compare finished days with what was measured
        today = _date.today()
        ens_mod.log_outlook(st, ens["daily"], today.isoformat())
        ens_mod.update_cal(st, week, today)          # every run: picks up a day once its data are complete
        ens["cal"] = st.get("outlook_cal")
        out["week_loaded"] = week is not None
        prev = set(st.get("alerts") or [])
        for a in ens["alerts"]:
            key = f'{a["zone"]}|{a["date"]}'
            if key not in prev:
                self.event(f"Vooruitblik 7 dagen: {a['name']} kan op {a['date']} zakken tot {a['min_p10']} °C "
                           f"(setpoint {a['sp']} °C, p10 van de band)")
        st["alerts"] = [f'{a["zone"]}|{a["date"]}' for a in ens["alerts"]]
        out.update(ens)
        out["price"]["model"] = {k: v for k, v in (self._track.get("price_model") or {}).items() if k != "coef"}
        # profile comparison (hourly pareto, over the plan horizon) in the AppDaemon 'profiles' shape
        prow = (out.get("pareto") or {}).get("rows") if isinstance(out.get("pareto"), dict) else None
        out["profiles"] = [{"profile": r.get("profile"), "active": bool(r.get("active")),
                            "week_kwh": r.get("kwh"), "week_cost": r.get("energie"), "daily": [],
                            "horizon_h": out["pareto"].get("horizon_h") or PLAN_H} for r in prow or []] or None
        series = (t_out_now, list(ens["T_o"]["p10"]), list(ens["T_o"]["p50"]), list(ens["price"]["p50"]))
        coming = outlook_mod.events(*series, ocfg)
        acts_on = outlook_mod.events(*series, outlook_mod.within(ocfg, ahead))
        for k, switch in (("cold_snap", "anticipate_cold_snap"), ("heatwave", "anticipate_heatwave")):
            if not switches[switch]:
                acts_on[k] = {"strength": 0.0}
        out.update(coming, ahead_h=ahead, acts_on=acts_on)
        prev_ev, prev_act, on, acts = st.get("events_on") or {}, st.get("events_act") or {}, {}, {}
        for k, label in (("cold_snap", "koufront"), ("heatwave", "hittegolf"), ("price_stress", "dure periode"),
                         ("mild", "zachte periode")):
            on[k], acts[k] = bool(coming[k].get("strength")), bool(acts_on[k].get("strength"))
            if on[k]:
                coming[k]["reacts"] = acts[k]
            if on[k] and not prev_ev.get(k) or acts[k] and not prev_act.get(k, prev_ev.get(k)):
                self.event(f"Vooruitblik: {label} op komst (sterkte {coming[k]['strength']}); "
                           + ("het plan kijkt verder vooruit" if acts[k] else
                              f"HeatMind reageert vanaf {ahead:.0f} uur van tevoren"))
        st["events_on"], st["events_act"] = on, acts
        self._dirty = True
        return out
    def _zone_setpoints(self):
        out = []
        for z in self.house.get("zones", []):
            st = self._st(z.get("climate")) if z.get("climate") else None
            v = _numv(st.attributes.get("temperature")) if st is not None else None
            out.append(v if v is not None else 21.0)
        return out
    def build_live(self, marker_on, next_cycle_in_s=None):
        """Near-realtime snapshot (live.json equivalent) for the status sensor's live attribute."""
        cfg = self._effective_cfg()
        def get_state(e, attribute=None):
            if not e:
                return None
            st = self._st(e)
            if st is None:
                return None
            return st.attributes.get(attribute) if attribute else st.state
        out = live_mod.build_live(cfg, self.house.get("zones", []), get_state, marker_on,
                                  next_cycle_in_s=next_cycle_in_s, track=self._track)
        if isinstance(out, dict):
            out["hp_power_w"] = self._read_source(get_state, cfg)["P"]        # electricity of the source, from whichever sensor
            out["source"] = {**(self._source_now or {}), "type": src_mod.space(cfg)["type"]}
        try:
            if isinstance(out, dict):
                out["energy"] = self.energy_live(cfg)
        except Exception as err:          # noqa: BLE001 - diagnostics only
            if isinstance(out, dict):
                out["energy"] = {"error": repr(err)}
        return out
    def water_cfg(self, cfg=None):
        """Water-meter config: extras 'water' dict, or the flat keys water_meter / water_tank_l / water_cold_c."""
        cfg = cfg if cfg is not None else self.cfg
        w = dict((cfg.get("extras") or {}).get("water") or cfg.get("water") or {})
        if cfg.get("water_meter") and not w.get("entity"):
            w["entity"] = cfg["water_meter"]
        for k, src in (("tank_l", "water_tank_l"), ("cold_c", "water_cold_c")):
            if cfg.get(src) is not None and k not in w:
                w[k] = float(cfg[src])
        return water_mod.merge(w)
    def _water_step(self, cfg, ex, act, now):
        """Sample the water meter once per cycle and summarise (None without a meter)."""
        wcfg = self.water_cfg(cfg)
        if wcfg is None:
            return None
        st = self._st(wcfg["entity"])
        if st is None or st.state in ("unavailable", "unknown", ""):
            return {"configured": True, "available": False}
        unit = st.attributes.get("unit_of_measurement") or wcfg.get("unit")
        cur = _num(st)
        prev = act.get("water_prev")             # [t, reading]
        l = water_mod.litres(prev[1] if prev else None, cur, unit, (now - prev[0]) if prev else None)
        act["water_prev"] = [now, cur]
        boiler = ex.get("boiler") or cfg.get("boiler") or {}
        tank = self._snum(wcfg.get("tank") or boiler.get("tank") or cfg.get("dhw_tank"))
        now_ = self._read_source(self._get, cfg)
        hp_w = now_["F"] if src_mod.burns(cfg) else now_["P"]
        dflag = self._makes_hot_water(cfg)
        hist = act.setdefault("water_hist", [])
        water_mod.add_sample(hist, now, l, tank, hp_w, dflag)
        tzh = lambda t: time.localtime(t).tm_hour
        summ = water_mod.summary(hist, wcfg, now, tz_hour=tzh, cycle_s=DT_S)
        summ.update({"configured": True, "available": True, "kind": water_mod.kind(unit), "unit": unit})
        lk = summ["leak"]["kind"]
        if lk and act.get("water_leak_kind") != lk:
            self.event(f"Mogelijk waterlek ({lk}): {summ['leak']['detail']}")
            act.setdefault("notify", []).append(["mpc_water_leak", "HeatMind: mogelijk waterlek", summ["leak"]["detail"]])
        act["water_leak_kind"] = lk
        act["water_last"] = summ
        return summ
    # ------------------------------------------------------------------ showers and hot water ready-by
    def _showers_cfg(self, cfg=None):
        from . import showers as sh_mod
        cfg = cfg if cfg is not None else (self.cfg or {})
        return sh_mod.merge({"tank_l": float(cfg.get("water_tank_l") or 200.0),
                             "cold_c": float(cfg.get("water_cold_c") or 10.0)})

    def _meter_litres(self, cfg):
        """Whole-house water meter as a cumulative litre count (None for flow-rate meters)."""
        wcfg = self.water_cfg(cfg)
        if wcfg is None:
            return None
        st = self._st(wcfg["entity"])
        v = _num(st)
        if v is None:
            return None
        unit = (st.attributes.get("unit_of_measurement") or wcfg.get("unit") or "").strip()
        if water_mod.kind(unit) != "cumulative":
            return None
        return v * water_mod._CUM.get(unit, water_mod._CUM.get(unit.lower(), 1.0))

    def sample_hot_water(self, now=None):
        """One fast sample for the shower detector: the host calls this on its ~60 s live tick (the
        15-min cycle is too coarse to time a shower); the cycle itself samples too when no tick did
        for two minutes. Returns a finished shower event, or None."""
        from . import showers as sh_mod
        now = time.time() if now is None else float(now)
        cfg = self.cfg or {}
        ex = cfg.get("extras") or {}
        tank_e = cfg.get("dhw_tank") or (ex.get("boiler") or {}).get("tank")
        room = self.shower_room()
        if not tank_e:
            return None
        st = self._act.get("showers")
        if not isinstance(st, dict) or "samples" not in st:
            st = self._act["showers"] = sh_mod.new_state()
        samples = st["samples"]
        if samples and now - samples[-1][0] < 30:
            return None
        tank = _num(self._st(tank_e))
        hum = _num(self._st(room.get("humidity"))) if room and room.get("humidity") else None
        meter = self._meter_litres(cfg)
        loading = self._makes_hot_water(cfg)
        if not loading and samples and tank is not None and samples[-1][1] is not None:
            loading = tank - samples[-1][1] >= 0.4            # rising: the heat pump is loading the tank
        scfg = self._showers_cfg(cfg)
        sh_mod.add_sample(st, now, tank, hum, meter, loading, scfg)
        sh_mod.mark_day(st, now)
        ev = sh_mod.step(st, scfg)
        if ev:
            txt = f"Douche gemeten: {ev['min']:.0f} min"
            if ev.get("drop_k") is not None:
                txt += f", tank {ev['drop_k']:.1f} K lager"
            if ev.get("litres") is not None:
                txt += f", ~{ev['litres']:.0f} L"
            self.event(txt, now)
        self._dirty = True
        return ev

    def _dhw_settings(self, cfg, bcfg):
        """The deadline settings: the Goals-page entities when they exist, else the boiler block."""
        from .const import (ENT_DHW_FLOOR, ENT_DHW_MAX, ENT_DHW_MINUTES, ENT_DHW_PLAN, ENT_DHW_READY,
                            ENT_DHW_READY_WE, ENT_DHW_SHOWERS, ENT_DHW_UNTIL, ENT_DHW_UNTIL_WE)
        st = lambda e: self._state(e)
        sw = st(ENT_DHW_PLAN)
        enabled = (sw == "on") if sw is not None else bool(bcfg.get("deadline"))
        t = lambda e, k: (str(st(e))[:5] if st(e) not in (None, "unknown", "unavailable", "") else bcfg.get(k))
        n = lambda e, k: (_numv(st(e)) if _numv(st(e)) is not None else bcfg.get(k))
        dcfg = dhw_mod.merge_deadline({
            "ready_by": t(ENT_DHW_READY, "ready_by"), "until": t(ENT_DHW_UNTIL, "until"),
            "ready_by_we": t(ENT_DHW_READY_WE, "ready_by_we"), "until_we": t(ENT_DHW_UNTIL_WE, "until_we"),
            "floor_c": n(ENT_DHW_FLOOR, "floor_c"), "hp_max_c": bcfg.get("hp_max_c"), "lead_h": bcfg.get("lead_h")})
        max_c = n(ENT_DHW_MAX, "max")
        max_c = float(bcfg["max"]) if max_c is None else float(max_c)
        # never plan above what the boiler entity itself accepts (number: max, water_heater: max_temp)
        bst = self._st(bcfg.get("entity"))
        if bst is not None:
            emax = _numv(bst.attributes.get("max", bst.attributes.get("max_temp")))
            if emax is not None:
                max_c = min(max_c, float(emax))
        return enabled, dcfg, max_c, (n(ENT_DHW_SHOWERS, "showers") or None), (n(ENT_DHW_MINUTES, "minutes") or None)

    def _shower_stats(self, cfg, bcfg, now, window=None):
        from . import showers as sh_mod
        _en, dcfg, _mx, man_n, man_min = self._dhw_settings(cfg, bcfg)
        if window is None:
            import datetime as _dt
            t_r, _t_u = dhw_mod.next_window(now, dcfg)
            window = dhw_mod.window_hours(dcfg, _dt.datetime.fromtimestamp(t_r or now).weekday())
        weekend = None
        if dhw_mod.window_hours(dcfg, 0) != dhw_mod.window_hours(dcfg, 5):   # only when the weekend differs
            import datetime as _dt
            t_r, _t_u = dhw_mod.next_window(now, dcfg)
            weekend = _dt.datetime.fromtimestamp(t_r or now).weekday() >= 5
        stt = sh_mod.stats(self._act.get("showers") or {}, self._showers_cfg(cfg), now=now, window=window,
                           manual_n=man_n, manual_min=man_min, weekend=weekend)
        stt["window"] = [round(window[0], 2), round(window[1], 2)]
        return stt

    def _dhw_deadline(self, cfg, bcfg, grid, price, tank, plan, prof, now):
        """Deadline plan for this cycle (None when switched off or without a tank reading)."""
        import datetime as _dt
        enabled, dcfg, max_c, _n, _m = self._dhw_settings(cfg, bcfg)
        if not enabled or tank is None or not plan:
            return None
        # the fast samples normally come from the host's live tick; sample here when none did
        st = self._act.get("showers") or {}
        if not st.get("samples") or now - st["samples"][-1][0] > 120:
            self.sample_hot_water(now)
        t_r, t_u = dhw_mod.next_window(now, dcfg)
        if t_r is None:
            return None
        window = dhw_mod.window_hours(dcfg, _dt.datetime.fromtimestamp(t_r).weekday())
        demand = self._shower_stats(cfg, bcfg, now, window)
        demand["profile"] = self._act.get("shower_profile")
        grid = np.asarray(grid, float)
        base = np.full(len(grid), float(plan[0][1]))
        for t, s_, _r in plan:
            base[grid >= t] = s_
        dl = dhw_mod.deadline_plan(grid, price, tank, prof, demand, dcfg, base, now=now,
                                   min_c=float(bcfg["min"]), max_c=max_c,
                                   tank_l=float(cfg.get("water_tank_l") or 200.0))
        if dl is None:
            return None
        dl["max_c"] = max_c
        dl["band_now"] = float(plan[0][1])
        hhmm = lambda x: time.strftime("%H:%M", time.localtime(x)) if x else "?"
        if dl["in_window"]:
            dl["why"] = f"douchevenster tot {hhmm(dl['t_until'])}: bijwarmen tot {dl['window_c']:.0f} °C"
        else:
            dl["why"] = (f"warm water klaar om {hhmm(dl['t_ready'])}: voorladen tot {dl['target']:.0f} °C"
                         f" ({hhmm(dl['load_from'])}–{hhmm(dl['load_to'])})" if dl.get("load_from") else
                         f"warm water klaar om {hhmm(dl['t_ready'])}")
        # boost ('powerful') only inside the window and only when the normal reheat cannot keep up
        boost_e = bcfg.get("boost")
        if boost_e:
            drawn = sum(float(e.get("drop_k") or demand["drop_k"]) for e in (self._act.get("showers") or {}).get("events") or []
                        if dl["t_ready"] <= e["t"] < dl["t_until"])
            left = max(0.0, float(demand["drop_evening_hi_k"]) - drawn)
            if (self._act.get("showers") or {}).get("on"):
                left = max(left, float(demand["drop_k"]))
            on, why = dhw_mod.boost_decision(dl, tank, prof, left, now, dcfg)
            dl["boost"] = {"entity": boost_e, "on": bool(on), "reason": why,
                           "on_option": bcfg.get("boost_on"), "off_option": bcfg.get("boost_off")}
        dl["demand"] = {k: v for k, v in demand.items() if k != "profile"}
        return dl

    def _snum(self, entity, attr=None):
        st = self._st(entity) if entity else None
        if st is None:
            return None
        return _numv(st.attributes.get(attr)) if attr else _num(st)
    def _sstate(self, entity):
        st = self._st(entity) if entity else None
        return None if st is None else st.state
    def _extras(self, cfg, inp, grid, temps, sps):
        """Fan/blinds/cooling/DHW/EV decisions for this cycle (parity with the AppDaemon app).

        Pure decision cores live in fan.py / blinds.py / cooling.py / dhw.py / ev.py; this
        method only feeds live HA readings in and keeps the actuator state in self._act.
        Writes happen in actuators.py, gated by the marker switch.
        """
        import datetime as _dt
        ex = cfg.get("extras") or {}
        out = {}
        now = time.time()
        act = self._act
        zone_ids = [z["id"] for z in self.house["zones"]]

        fcfg = fan_mod.merge_fan(ex.get("fan"))
        if fcfg:
            cur = self._snum(fcfg["entity"], "percentage")
            if self._sstate(fcfg["entity"]) == "off":
                cur = 0.0
            toggle_on = not fcfg.get("toggle") or self._sstate(fcfg["toggle"]) == "on"
            lvl, why = fan_mod.fan_decision(
                fcfg, now=now, cur=cur, demand=self._snum(fcfg.get("demand")),
                rh=self._snum(fcfg.get("rh_guard")),
                co2_vals=[self._snum(e) for e in fcfg.get("co2_guard") or []],
                E=act.get("fan_E"), override_until=act.get("fan_override", 0.0),
                active=toggle_on)
            if lvl == 100.0 and why and why != "handmatig gewijzigd":
                act["fan_guard_until"] = now + 1800
            opt = getattr(self, "_opt_now", None) or {}
            if opt.get("fan") is not None and toggle_on and why not in ("handmatig gewijzigd",) and not (lvl == 100.0 and why):
                lvl, why = float(np.asarray(opt["fan"], float)[0]), "MPC-plan (CO2-behoefte)"
                if lvl > act.get("fan_least", lvl):
                    why = "MPC-plan (koele buitenlucht)"
                levels = sorted(float(v) for v in (fcfg.get("levels") or []))
                if levels:   # the plan is continuous; the unit has fixed levels (ties go up: CO2 first)
                    lvl = min(levels, key=lambda v: (abs(v - lvl), -v))
            out["fan"] = {"level": lvl, "reason": why, "current": cur, "toggle_on": toggle_on,
                          "plan": None if opt.get("fan") is None else [round(float(v), 0) for v in np.asarray(opt["fan"])]}

        bcfg = blinds_mod.merge_blinds(ex.get("blinds"))
        if bcfg:
            day = bool(blinds_mod.daylight([now], lat=float(ex.get("latitude") or 52.2),
                                           lon=float(ex.get("longitude") or 6.9))[0])
            t_o_raw = (inp or {}).get("T_o")
            t_o = np.asarray(t_o_raw if t_o_raw is not None else [10.0], float)
            today = _dt.date.fromtimestamp(now)
            dates = [_dt.date.fromtimestamp(float(t)) for t in np.asarray(grid, float)]
            tmax = max([float(v) for d, v in zip(dates, t_o) if d == today] or [None])
            cur = self._snum(bcfg["entity"], "current_position")
            toggle_on = not bcfg.get("toggle") or self._sstate(bcfg["toggle"]) == "on"
            pos, fixed, why = blinds_mod.blind_decision(
                bcfg, now=now, day=day, tmax_today=tmax, cur=cur,
                override_until=act.get("blind_override", 0.0),
                last_move=act.get("blind_last_move", 0.0), active=toggle_on)
            opt = getattr(self, "_opt_now", None) or {}
            if opt.get("blind") is not None and toggle_on and why != "handmatig bediend":
                plan_pos = float(np.asarray(opt["blind"], float)[0])
                fixed = bool((not day) or not (tmax is not None and tmax > float(bcfg.get("shade_tout", 15.0))))
                calm = fixed or now - float(act.get("blind_last_move") or 0) >= float(bcfg.get("min_move_minutes", 60)) * 60
                if cur is None or abs(cur - plan_pos) >= 5:
                    pos, why = (plan_pos, "MPC-plan") if calm else (None, "beweegt niet (min_move_minutes)")
                else:
                    pos, why = None, "staat al goed"
            if pos is not None and not fixed:
                act["blind_last_move"] = now
            out["blinds"] = {"position": pos, "fixed": fixed, "reason": why, "current": cur,
                             "day": day, "tmax_today": tmax,
                             "plan": None if opt.get("blind") is None else [round(float(v), 0) for v in np.asarray(opt["blind"])]}

        ccfg = cool_mod.merge_cooling(ex.get("cooling"))
        scfg = split_mod.merge_split(ex.get("split"))
        # upper comfort limit from the plan context (ATG), else setpoint + 1 K; heatwave pre-cool lowers it
        upper = [float(s) + 1.0 for s in sps]
        if getattr(self, "_criteria", None) is not None and getattr(self, "_last_upper", None) is not None:
            upper = list(self._last_upper[:len(zone_ids)])
        pk = float(getattr(self, "_precool_k", 0.0) or 0.0)
        if pk > 0:
            upper = [u - pk for u in upper]
        if scfg:
            # split units configured: rooms ticked hvac_split are cooled by their own airco
            # (climate entity per room), not by the hydronic circuit
            t_out = self._snum(cfg.get("t_out"))
            s_upper = upper
            precool_cheap = True
            if pk > 0:
                # heatwave pre-cooling only in the cheaper hours of the coming day
                precool_cheap = split_mod.precool_now((inp or {}).get("price"))
                if not precool_cheap:
                    s_upper = [u + pk for u in upper]
            sdec = split_mod.split_decision(
                scfg, Tz=list(temps[:len(zone_ids)]), upper=s_upper, zone_ids=zone_ids,
                running=act.get("split_running"), on_t=act.get("split_on_t", 0.0),
                off_t=act.get("split_off_t", 0.0), swaps=act.get("split_swaps"),
                sp_base=list(sps), now=now)
            act["split_running"] = sdec["running"]
            act["split_swaps"] = sdec["swaps"]
            act["split_on_t"] = sdec.get("on_t", 0.0)
            act["split_off_t"] = sdec.get("off_t", 0.0)
            out["split"] = {"units": [{"zone": u["zone"], "cap_w": float(u["cap_w"]), "eer": float(u.get("eer", 4.0))}
                                      for u in scfg["units"]],
                            "on": sdec["on"], "setpoints": sdec["setpoints"],
                            "power_w": round(split_mod.split_power(scfg, sdec["on"], t_out or 20.0), 1),
                            "t_out": t_out, "precool_k": pk if precool_cheap else 0.0,
                            "notes": [txt for _, txt in sdec.get("notes") or []]
                            + (["voorkoelen uitgesteld tot een goedkoper uur"] if pk > 0 and not precool_cheap else [])}
        if ccfg and not scfg:
            t_out = self._snum(cfg.get("t_out"))
            if t_out is not None:
                key = _dt.date.fromtimestamp(now).isoformat()
                daily = act.setdefault("cool_daily", {})
                day = daily.setdefault(key, [0.0, 0])
                day[0] += float(t_out)
                day[1] += 1
                for k in sorted(daily)[:-10]:
                    daily.pop(k, None)
            summer, pending, trm = cool_mod.season_update(
                act.get("cool_daily") or {}, now, ccfg,
                summer=bool(act.get("cool_summer")), pending=act.get("cool_pending"))
            act["cool_summer"], act["cool_pending"] = summer, pending
            dp = cool_mod.dew_point(self._snum(ccfg.get("t_indoor")), self._snum(ccfg.get("rh_indoor")))
            ccfg["_summer"] = summer
            # a heat pump that refuses water this warm would keep its old, colder setting: then its own limit counts
            entity = self._st(ccfg.get("setpoint")) if ccfg.get("setpoint") else None
            most = _numv((entity.attributes if entity is not None else {}).get("max"))
            if most is not None:
                ccfg["supply_max"] = min(float(ccfg["supply_max"]), most)
            ccfg["_zone_ids"] = zone_ids
            if bool(act.get("cool_summer_prev")) != bool(summer) and act.get("cool_summer_prev") is not None:
                # the season really flipped: event + notification (AppDaemon _season_flipped)
                act["cool_valves"] = {}
                txt = ("Zomermodus actief: verwarming gepauzeerd; er wordt alleen niet-condenserend gekoeld boven "
                       "het dauwpunt" if summer else "Zomer voorbij: HeatMind schakelt terug op verwarming")
                self.event(txt)
                act.setdefault("notify", []).append(["mpc_summer", "HeatMind: seizoen", txt])
            act["cool_summer_prev"] = bool(summer)
            from .const import ENT_CV_MODUS
            # HeatMind's own choice and a helper somebody made for it: the one that is not on Auto counts
            chosen = [self._sstate(e) for e in (ccfg.get("cv_modus"), ENT_CV_MODUS)]
            cv_mode = next((m for m in chosen if m and m.lower() not in ("auto", "unknown", "unavailable")), "Auto")
            sub_ok, fans_ok = cool_mod.sub_dew_allowed(
                self._sstate(ccfg.get("sub_dew_helper")) == "on",
                self._sstate(ccfg.get("fans")) if ccfg.get("fans") else False, ccfg.get("fans_min_w", 5.0))
            dec = cool_mod.cooling_decision(
                ccfg, now=now, Tz=list(temps[:len(zone_ids)]),
                upper=upper, dp=dp,
                sub_dew=sub_ok,
                valves=act.get("cool_valves"), running=bool(act.get("cool_running")),
                on_t=act.get("cool_on_t", 0.0), off_t=act.get("cool_off_t", 0.0),
                swaps=act.get("cool_swaps"), sp_base=list(sps),
                cv_mode=cv_mode)
            act["cool_valves"] = dec["valves"]
            act["cool_running"] = dec["running"]
            act["cool_swaps"] = dec["swaps"]
            act["cool_on_t"] = dec.get("on_t", 0.0)
            act["cool_off_t"] = dec.get("off_t", 0.0)
            out["cooling"] = {k: dec[k] for k in ("active", "hvac", "running", "supply", "blocked",
                                                  "valves", "setpoints", "reason")}
            out["cooling"].update({"summer": summer, "trm": trm, "dp": None if dp is None else round(dp, 1)})
            out["cooling"].update({"hand_heat": bool(dec.get("hand_heat")), "cv_mode": cv_mode,
                                   "fans_ok": fans_ok, "sub_dew": bool(sub_ok)})
            notes = act.setdefault("cool_notes", {})
            for key, txt in dec.get("notes") or []:
                if now - float(notes.get(key) or 0) > 6 * 3600:      # once per 6 h per kind
                    notes[key] = now
                    self.event(txt)
                    act.setdefault("notify", []).append([f"mpc_cooling_{key}", "HeatMind: koelen / CV-modus", txt])

        try:
            w = self._water_step(cfg, ex, act, now)
            if w is not None:
                out["water"] = w
        except Exception as err:            # never let the water meter break the control step
            out["water"] = {"error": repr(err)}
        bcfg2 = dhw_mod.merge_dhw(ex.get("boiler"))
        if bcfg2 and self._act.get("backup", {}).get("active"):
            # on backup power the boiler is only kept at its minimum (no price preloading)
            bcfg2 = dict(bcfg2, max=bcfg2.get("min", bcfg2.get("max")))
        if bcfg2:
            tank = self._snum(bcfg2.get("tank"))
            hist = act.setdefault("tank_hist", [])
            hist.append((now, tank))
            cutoff = now - float(bcfg2["comfort_watch_h"]) * 3600 - 900
            act["tank_hist"] = [h for h in hist if h[0] >= cutoff and h[1] is not None]
            until, drop = dhw_mod.comfort_until(
                [h[0] for h in act["tank_hist"]], [h[1] for h in act["tank_hist"]],
                bcfg2, now, act.get("dhw_comfort_until", 0.0))
            act["dhw_comfort_until"] = until
            price_series = (inp or {}).get("price")
            if price_series is None:
                _p = self._snum(cfg.get("price"))
                price_series = np.full(len(grid), 0.30 if _p is None else _p)
            price_series, bcfg2 = src_mod.dhw_settings(cfg, bcfg2, price_series, (inp or {}).get("price_gas"))
            plan = dhw_mod.boiler_plan(grid, price_series, bcfg2, until)
            prof = dhw_mod.tank_profile(self._week)
            # hot water ready for the evening showers: lift the price-band plan where the deadline
            # plan needs more (preload in the cheapest hours before ready_by, reheat in the window)
            dl, dl_err, urgent = None, None, False
            try:
                dl = self._dhw_deadline(cfg, bcfg2, grid, price_series, tank, plan, prof, now)
            except Exception as err:          # never let the deadline plan break the boiler step
                dl_err = repr(err)
            if dl and dl.get("sp_steps") is not None:
                sps_dl = np.asarray(dl["sp_steps"], float)
                cap = float(dl.get("max_c") or bcfg2["max"])
                lifted = []
                for i, (t, s_, r) in enumerate(plan):
                    seg = sps_dl[4 * i:4 * i + 4]
                    lift = float(np.max(seg)) if len(seg) else s_
                    lifted.append((t, round(min(max(s_, lift), cap), 1), r))
                urgent = bool(lifted) and lifted[0][1] > plan[0][1] + 0.4
                plan = lifted
            cur = self._snum(bcfg2["entity"])
            if cur is None and str(bcfg2["entity"]).startswith("water_heater."):
                cur = self._snum(bcfg2["entity"], "temperature")     # its state is the operation mode
            sp, why, allowed = dhw_mod.boiler_write(
                plan, bcfg2, now=now, last_write=act.get("dhw_last_write", 0.0),
                comfort_until_ts=until, cur=cur, urgent=urgent)
            if dl and sp is not None and plan and sp == plan[0][1] and sp > dl.get("band_now", sp) + 0.4:
                why = dl["why"]
            if allowed and sp is not None:
                act["dhw_last_write"] = now
            out["boiler"] = {"sp": sp, "reason": why, "allowed": allowed, "current": cur,
                             "tank": tank, "comfort_until": until, "drop": drop,
                             "plan": [{"t": int(t), "sp": s, "rank": r} for t, s, r in plan[:8]]}
            out["boiler"]["showers"] = self._shower_stats(cfg, bcfg2, now)
            if dl_err:
                out["boiler"]["deadline_error"] = dl_err
            if dl:
                out["boiler"]["deadline"] = {k: v for k, v in dl.items() if k not in ("sp_steps", "tank_pred")}
                out["boiler"]["deadline"]["tank_pred"] = [round(float(v), 1) for v in dl["tank_pred"]]
            # boost: the actuator turns it on when asked and only ever turns off a boost HeatMind
            # itself turned on (act["dhw_boost_on"], cleared by the actuator once it is really off),
            # so a family's own boost automation is left alone
            if dl and dl.get("boost") is not None:
                out["boiler"]["boost"] = dl["boost"]
            elif act.get("dhw_boost_on") and bcfg2.get("boost"):
                out["boiler"]["boost"] = {"entity": bcfg2["boost"], "on": False,
                                          "reason": "tapwaterplan uit" if not self._dhw_settings(cfg, bcfg2)[0]
                                          else "geen tapwaterplan deze cyclus",
                                          "on_option": bcfg2.get("boost_on"), "off_option": bcfg2.get("boost_off")}
            # setpoint per step (hourly plan, then held) and the expected tank temperature
            try:
                sp_steps = np.full(len(grid), float(sp if sp is not None else (cur or bcfg2["min"])))
                for t, s_, _r in plan:
                    sp_steps[grid >= t] = s_
                out["boiler"]["sp_series"] = [round(float(v), 1) for v in sp_steps]
                out["boiler"]["tank_pred"] = dhw_mod.tank_forecast(grid, tank, sp_steps, prof)
                out["boiler"]["tank_model"] = {k: prof[k] for k in ("rise", "hyst", "n")}
            except Exception:
                pass

        evcfg = ex.get("ev") or {}
        ev_ent = evcfg.get("plan") or evcfg.get("entity")
        if evcfg.get("current"):
            try:
                out["ev"] = self._ev_charge(cfg, evcfg, inp, grid)
            except Exception as err:          # never break the cycle for the car
                out["ev"] = {"error": repr(err)}
        elif ev_ent:
            st = self._st(ev_ent)
            arr = ev_mod.ev_plan(st.attributes.get("forecast") if st else None, grid)
            now_w = None if not len(arr) or not np.isfinite(arr[0]) else round(float(arr[0]), 0)
            out["ev"] = {"now_w": now_w,
                         "plan": [{"t": int(grid[i]), "w": None if not np.isfinite(arr[i]) else round(float(arr[i]), 0)}
                                  for i in range(0, min(len(arr), 96), 4)]}
        return out
    # ------------------------------------------------------------------ EV smart charging (1.8)
    EV_CONNECTED = ("on", "true", "connected", "vehicle_connected", "vehicle_locked", "charging", "plugged",
                    "plugged_in", "occupied", "suspended_ev", "suspended_evse", "preparing", "finishing")

    def _ev_settings(self, evcfg):
        """evcharge settings from the device form (extras.ev) and HeatMind's own EV entities."""
        from . import evcharge as evc
        from .const import (ENT_EV_DAYS, ENT_EV_MIN, ENT_EV_MODE, ENT_EV_OPP, ENT_EV_OPP_PRICE, ENT_EV_READY,
                            ENT_EV_TARGET)
        c = {"ev_capacity_kwh": evcfg.get("capacity_kwh"), "ev_phases": evcfg.get("phases"),
             "ev_volt": evcfg.get("volt"), "ev_min_a": evcfg.get("min_a"), "ev_max_a": evcfg.get("max_a"),
             "ev_price_cap": evcfg.get("price_cap"), "ev_eta": evcfg.get("eta")}
        for k, e in (("ev_target_pct", ENT_EV_TARGET), ("ev_min_pct", ENT_EV_MIN), ("ev_opp_pct", ENT_EV_OPP),
                     ("ev_opp_price", ENT_EV_OPP_PRICE)):
            v = _numv(self._snum(e))
            if v is not None:
                c[k] = v
        mode = self._state(ENT_EV_MODE)
        if mode:
            c["ev_mode"] = mode
        ready = self._state(ENT_EV_READY)
        if ready:
            c["ev_ready"] = str(ready)[:5]
        days = [self._state(e) for e in ENT_EV_DAYS]
        if any(d is not None for d in days):
            c["ev_days"] = [d == "on" for d in days]
        return evc.settings({k: v for k, v in c.items() if v is not None})

    def _ev_connected(self, evcfg):
        e = evcfg.get("connected")
        if not e:
            return True                       # no sensor: assume plugged in (the charger refuses otherwise)
        st = self._state(e)
        if st is None:
            return False
        ok = evcfg.get("connected_states")
        ok = [x.strip().lower() for x in (ok.split(",") if isinstance(ok, str) else ok)] if ok else self.EV_CONNECTED
        return str(st).strip().lower() in ok

    def _ev_charge(self, cfg, evcfg, inp, grid):
        """HeatMind's EV charging plan (evcharge) + the command for the charger's current entity.
        The hourly plan also feeds the 7-day outlook and the battery (as extras.ev.plan)."""
        from . import evcharge as evc
        from .const import ENT_EV_CONTROL
        now = time.time()
        s = self._ev_settings(evcfg)
        soc = _numv(self._snum(evcfg.get("soc")))
        car_target = _numv(self._snum(evcfg.get("car_target"))) if evcfg.get("car_target") else None
        amps_set = _numv(self._snum(evcfg.get("current")))
        pw = _numv(self._snum(evcfg.get("power"))) if evcfg.get("power") else None
        if pw is not None:
            st = self._st(evcfg["power"])
            unit = str((getattr(st, "attributes", {}) or {}).get("unit_of_measurement") or "").lower()
            pw = pw * 1000.0 if unit == "kw" else pw
        learned = self._act.setdefault("ev_learn", {})
        evc.learn(learned, now, soc, pw, amps_set)
        # hourly buy / sell from the price series of this cycle (the raw grid price, not the joint one)
        g = np.asarray(grid, float)
        price = np.asarray((inp or {}).get("price_grid", (inp or {}).get("price")), float) \
            if (inp or {}).get("price") is not None else None
        t0 = float(int(now // 3600 * 3600))
        H = evc.HORIZON_H + 1
        def hourly(arr):
            if arr is None or not len(arr):
                return None
            a = np.resize(np.asarray(arr, float), len(g))
            out = []
            for h in range(H):
                m = (g >= t0 + h * 3600) & (g < t0 + (h + 1) * 3600)
                out.append(float(np.nanmean(a[m])) if m.any() else (out[-1] if out else float(a[0])))
            return np.array(out)
        buy_h = hourly(price)
        sell_h = hourly(self._sell_series(cfg, g, buy=price))
        # solar surplus per hour from the last 7-day plan (pv - house), when there is one
        surplus = None
        o = self._act.get("outlook") or {}
        bp = o.get("battery") or {}
        if bp.get("pv_h") and bp.get("load_h") and o.get("t0") is not None:
            k = int((t0 - float(o["t0"])) // 3600)
            pvh = np.asarray(bp["pv_h"], float)[max(k, 0):max(k, 0) + H]
            ldh = np.asarray(bp["load_h"], float)[max(k, 0):max(k, 0) + H]
            if len(pvh) and len(ldh):
                surplus = np.maximum(pvh[:min(len(pvh), len(ldh))] - ldh[:min(len(pvh), len(ldh))], 0.0)
        tz = _dt.datetime.now().astimezone().tzinfo
        p = evc.plan(now, soc, self._ev_connected(evcfg), buy_h, t0, s, learned=learned, sell_h=sell_h,
                     surplus_w=surplus, car_target_pct=car_target, tz=tz)
        control = self._state(ENT_EV_CONTROL) == "on"
        amps = p["amps_now"]
        head = self._fuse_headroom(cfg, pw or 0.0)
        fuse_limited = False
        if head is not None and amps > 0:
            a_max = head / (s["ev_volt"] * s["ev_phases"])
            if a_max < amps:
                amps, fuse_limited = max(0.0, float(np.floor(a_max))), True
        if 0 < amps < s["ev_min_a"]:
            amps = 0.0
        cmd = {"entity": evcfg["current"], "amps": round(float(amps), 0)} if control else None
        hourly_plan = evc.hourly_w(p, t0, H)
        return {"now_w": p["w_now"], "plan": [{"t": int(t0 + h * 3600), "w": round(float(hourly_plan[h]), 0)}
                                              for h in range(H)],
                "charge": {k: p[k] for k in ("amps_now", "w_now", "reason", "ready_t", "need_kwh", "start_t",
                                              "soc_at_ready", "speed")},
                "steps": p["steps"][:96], "soc": soc, "connected": self._ev_connected(evcfg),
                "control": control, "cmd": cmd, "restore": {"entity": evcfg["current"], "amps": s["ev_max_a"]},
                "mode": s["ev_mode"], "target_pct": s["ev_target_pct"],
                "car_target_pct": car_target, "amps_set": amps_set, "power_w": pw,
                "fuse_limited": fuse_limited, "amps_cmd": round(float(amps), 0)}

    def _update_trust(self, out, temps, sps, names, cfg, summary):
        """Prediction-error tracking, authority (trust gating), fallback safety-net, learn probe."""
        now = time.time()
        track = self._track
        zone_ids = [z["id"] for z in self.house["zones"]]
        # prediction tracking over the 48 h ring (AppDaemon MPCEngine.tracking): every stored
        # 1 h / 6 h prediction is compared with what was measured at the moment it predicted
        ring = self._act.setdefault("past_ring", {})
        n_ctl = len(zone_ids)
        tr = ring_mod.tracking(ring, names, n_ctl, now)
        track["rmse_1h"] = tr["rmse_1h"][:n_ctl]
        track["rmse_6h"] = tr["rmse_6h"][:n_ctl]
        track["rmse_1h_all"] = tr["rmse_1h"]
        track["rmse_6h_all"] = tr["rmse_6h"]
        for k in ("rmse_1h_mean", "rmse_6h_mean", "rmse_1h_n", "rmse_6h_n", "rmse_1h_unc", "rmse_6h_unc"):
            track[k] = tr[k]
        # cold check (AppDaemon tracking): only shortfalls where MPC itself held heat back
        track["cold"], track["cold_all"] = ring_mod.cold_check(
            ring, [z["name"] for z in self.house["zones"]], now, offset=float(plan_mod.mc.THERMOSTAT_OFFSET))
        res = out["plan"].get("res", {})
        if res.get("T") is not None:
            # stamped at the time they predict (t0 + 1 h / + 6 h), all rooms incl. uncontrolled
            ring_mod.stamp_predictions(ring, names, res["T"], now, plan_mod.STEPS_PER_H, now=now)
            self._dirty = True
        auth = trust_mod.authority(track, zone_ids, now, cfg)
        track["alpha"] = [float(a) for a in auth["alpha"]]
        track["alpha_mean"] = float(np.mean(auth["alpha"]))
        bad = track.get("rmse_1h_mean") is not None and track.get("rmse_1h_n", 0) >= 8 and \
            track["rmse_1h_mean"] > float(cfg.get("fallback_rmse", 1.5))
        track["bad_cycles"] = (track.get("bad_cycles", 0) + 1) if bad else 0
        reason = trust_mod.safety_hard(track, cfg, track.get("bad_cycles", 0))
        summary["fallback"] = reason
        summary["trust"] = {"alpha": [round(float(a), 2) for a in auth["alpha"]], "g": round(auth["g"], 2),
                            "rmse_1h_mean": track.get("rmse_1h_mean"), "quality": auth["quality"],
                            "held": [zone_ids[i] for i in np.where(auth["held"])[0]]}
        # fallback: every zone back to its preference (AppDaemon enter_fallback restores the baseline)
        zones = summary.get("zones", {})
        if zones and reason:
            for i, (nm, info) in enumerate(zones.items()):
                if i < len(sps) and sps[i] is not None:
                    info["sp_now"] = round(float(sps[i]), 2)
        # blend the plan towards the preference setpoints by g*alpha (trust gating)
        if zones and not reason:
            for i, (nm, info) in enumerate(zones.items()):
                if i < len(sps) and info.get("sp_now") is not None:
                    a = auth["g"] * float(auth["alpha"][i])
                    info["sp_now"] = round(sps[i] + (info["sp_now"] - sps[i]) * a, 2)
        # never call hass.async_create_task from here: run_cycle runs in an executor thread
        self._dirty = True
    def _restore_apply(self):
        """Back to the model before the last accepted fit; a second time undoes the first. False without one."""
        mc = plan_mod.mc
        prev = getattr(self, "_prev_model", None)
        if not prev or not prev.get("params"):
            self.event("Herstel: geen vorig model bewaard")
            return False
        cur = {"params": mc.params_to_json(self._p), "plant": fitpipe_mod.plant_to_json(self._plant), "fit": self.last_fit}
        self._p = mc.params_from_json(prev["params"])
        self._plant = fitpipe_mod.plant_from_json(prev.get("plant"), mc.DEFAULT_PLANT, mc.NC) or self._plant
        self.last_fit, self._prev_model, self._est = prev.get("fit"), cur, None
        self.event("Vorig model hersteld")
        return True
    def _sun_rooms(self, cfg):
        """A trial that only watches (sunrooms.py): which way does the glass of every room look? Once a day, on whole days."""
        from . import sunrooms
        names = [r["name"] for r in self.house.get("rooms", [])]
        now, last = time.time(), self._track.get("sun_rooms")
        today = time.strftime("%Y-%m-%d", time.localtime(now))
        try:
            power = (self._week or {}).get("solcast")
            if self.location and power is not None and (last or {}).get("day", "") < \
                    time.strftime("%Y-%m-%d", time.localtime(now - 86400)) and self._sun_tried != (today, self._week_t):
                self._sun_tried = (today, self._week_t)
                mc = plan_mod.mc
                data = fitdata_mod.build(self._week, cfg, self.house, mc, self._plant or {})
                if data is not None and len(names) == mc.NZ and np.isfinite(np.asarray(power, float)).any():
                    data["Qrad"] = mc.measured_emitter_heat(self._plant, data)
                    states = self._states if self._states is not None else self._live_states()
                    fields, _ = sunrooms.panels(states.async_all("sensor") if states is not None else (), self.location[0])
                    blind, skip = (cfg.get("extras") or {}).get("blinds") or {}, None
                    zone = next((i for i, r in enumerate(self.house["rooms"]) if blind.get("zone") in (r.get("id"), r["name"])), None)
                    if zone is not None and data.get("blind") is not None:
                        skip = {zone: np.asarray(data["blind"], float) < 95.0}            # 100 = open
                    last = self._track["sun_rooms"] = sunrooms.learn(last, mc, self._p, data, power, fields, self.location[:2], names, skip)
            return sunrooms.summary(last, names)
        except Exception as err:   # noqa: BLE001 - a trial never disturbs the heating
            self.debug(f"sun per room (trial): {err!r}", "warning")
            return None
    def _learn_session(self, cmd, days=None):
        """The dashboard's learn_on / learn_off. False when there was no session to stop."""
        now = time.time()
        if cmd == "learn_on":
            self._track["learn"] = learn_mod.start_session(days, now)
            self.event(f"Leermodus gestart voor {self._track['learn']['days']:g} dagen" + ("" if self._mpc_active() else
                       " (werkt pas als MPC stuurt; in schaduwmodus wordt niets gevarieerd)"))
        else:
            rec = learn_mod.finish_session(self._track, "handmatig gestopt", now)
            if rec is None:
                return False
            self.event(f"Leermodus klaar (handmatig gestopt): {rec.get('steps') or 0} kwartieren gevarieerd, "
                       f"leerkosten € {rec.get('cost_eur') or 0:.2f}. Er volgt een fit.")
            self._refit_pending = "na leermodus"
        self._track["last_command"] = {"cmd": cmd, "t": int(now)}
        return True
    def _fit_new_method(self):
        """After an update that changes how the model is fitted: one fit right away instead of the next night."""
        tr = self._track
        if tr.get("fitted") and int(tr.get("fit_method") or 1) < fitpipe_mod.METHOD and self._week is not None \
                and tr.get("fit_method_tried") != fitpipe_mod.METHOD and not getattr(self, "_refit_pending", None):
            tr["fit_method_tried"] = fitpipe_mod.METHOD
            self._refit_pending = "nieuwe rekenwijze"

    def _fit_apply(self, res, stamp):
        """Second half of the fit, on the event loop: keep or reject the new model, record the attempt."""
        mc = plan_mod.mc
        tr = self._track
        msg = fitpipe_mod.message(res)
        self.event(msg)
        _LOGGER.info("fit: %s", msg)
        if not res.get("ok"):
            tr["fit_last"] = {"time": stamp, "reason": res.get("reason"), "accepted": False, "error": res.get("error")}
            return
        rec = res["rec"]
        tr.setdefault("refits", []).append(rec)
        del tr["refits"][:-30]
        if res.get("gate"):
            tr["master_gate"] = res["gate"]
        ff = res.get("fan_fit")
        if ff and "a" in ff:
            tr["fan_fit"] = ff
        pinfo, sc_new, t0 = res["pinfo"], res["sc_new"], res["t"]
        if res["accepted"]:
            if tr.get("fitted") and self._p is not None:
                self._prev_model = {"params": mc.params_to_json(self._p),
                                    "plant": fitpipe_mod.plant_to_json(self._plant), "fit": self.last_fit}
            self._p, self._plant = res["p_new"], res["plant"]
            self._est = None                      # rebuilt on the new model in the next cycle
            self.last_fit = {"time": stamp, "epoch": t0, "reason": res.get("reason"), "score": sc_new,
                             "train": res["sc_train"], "plant_info": pinfo}
            tr["mismatch"] = 0
            tr["fitted"], tr["fit_method"] = True, fitpipe_mod.METHOD
            tr["fit_val"] = sc_new
            try:
                ph = tr.setdefault("param_history", [])
                ph.append(net_mod.param_summary(mc, self._p, self._plant, sc_new, t0))
                del ph[:-60]
            except Exception:
                pass
            # rolling cooldown-tau history: the mass anchor's observable, visible in mpc.json
            te = (pinfo or {}).get("tau_est")
            if te:
                try:
                    th = tr.setdefault("tau_hist", [])
                    th.append({"t": int(t0), "tau_h": te["tau_h"], "n": te["n"],
                               "cm_target": (pinfo or {}).get("cm_target")})
                    del th[:-60]
                    self.last_fit["tau_est"] = te
                    self.last_fit["cm_target"] = (pinfo or {}).get("cm_target")
                except Exception:
                    pass
        else:
            tr["mismatch"] = int(tr.get("mismatch") or 0) + 1
            self._plant = fitpipe_mod.kept_on_reject(self._plant, res["plant"], res["th"], mc.NC,
                                                     mc.THERMOSTAT_OFFSET)
        gate = tr.get("master_gate") or {}
        tr.setdefault("learn_hist", []).append({
            "t": t0, "x50": gate.get("x50"), "x90": gate.get("x90"),
            "th": [round(float(v), 2) if v is not None else None for v in (self._plant.get("th_offset") or [])],
            "g": [round(float(v), 4) for v in (self._p.get("g") if self._p is not None else [])]})
        del tr["learn_hist"][:-60]
        r3 = lambda v: round(v, 3) if v is not None and np.isfinite(v) else None
        tr["fit_last"] = {"time": stamp, "epoch": t0, "reason": res.get("reason"), "accepted": res["accepted"],
                          "val_new": r3(res["new"]), "val_old": r3(res["old"]),
                          "cl_new": r3(res["cl_new"]), "cl_old": r3(res["cl_old"]), "plant_info": pinfo}
        if pinfo.get("usable", 31) <= 30 and "skipped" not in pinfo:
            self.event("Fit van de warmtebron overgeslagen, te weinig bruikbare kwartieren: " +
                       ", ".join(f"{k} {v}" for k, v in pinfo.items()
                                 if k in ("steps", "heat_on", "no_tapwater", "outlet_known", "supply_sp_known", "usable")))
