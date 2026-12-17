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
from . import dhw as dhw_mod
from . import water as water_mod
from . import ev as ev_mod
from . import fan as fan_mod
from . import forecast as fc
from . import health as health_mod
from . import series as hist
from . import learn as learn_mod
from . import live as live_mod
from . import outlook as outlook_mod
from . import pareto as pareto_mod
from . import plan as plan_mod
from . import price as price_mod
from . import trust as trust_mod
from .house import StatesView, build_house, effective_config, entity_list
from . import ensemble as ens_mod
from . import fitdata as fitdata_mod
from . import fitpipe as fitpipe_mod
from . import network as net_mod
from . import ring as ring_mod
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
    from .const import ENT_ANT_COLD, ENT_ANT_HEAT, ENT_PRECOOL, ENT_PREHEAT
    return {"preheat": ENT_PREHEAT, "precool": ENT_PRECOOL,
            "anticipate_cold_snap": ENT_ANT_COLD, "anticipate_heatwave": ENT_ANT_HEAT}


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


def _num(state):
    return None if state is None else _numv(state.state)


class EngineCore:
    """One MPC cycle per call of run_cycle(); fit, outlook and bookkeeping. No I/O: see the hooks."""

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
        self._p, self._plant = plan_mod.build_model(self.house, self.floor_envelope, self.calibration)
        self._est = None
        self._last_plan = None          # plan pieces of the last cycle, for the hourly pareto
        self.last_fit = None
        self._track = {"rmse_1h": [], "rmse_1h_n": 0, "holds": {}, "probes": {}, "fitted": False}
        self._weather_daily = {}       # weather.* entity -> (ts, daily forecast list), for the 7-day outlook
        self._weather_fc = {}          # weather.* entity -> (ts, hourly forecast list); HA 2026+ heeft geen 'forecast' attribuut meer
        self._states = None            # StatesView snapshot (event loop); executor-thread mag niet lezen op hass.states
        self._cycle_ring = {}
        self._extras_cache = {}
        self._price_band = None
        self._week = None              # 8-day measured dataset (week.py), in memory, refreshed every WEEK_REFRESH_S
        self._week_t = 0.0
        self._week_busy = False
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

    # ------------------------------------------------------------------ host hooks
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
        if ev.get("entity") or ev.get("plan"):
            src["ev"] = (ev.get("entity") or ev.get("plan"), None)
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
        q, pw = vals.pop("Qhp", None), vals.get("P")
        if q is not None and pw is not None and pw > 150:
            c = q * 1000.0 / pw
            vals["cop"] = round(c, 2) if 0.8 < c < 9 else None
        for key, v in {**vals, **(extra or {})}.items():
            ring_mod.append(ring, key, t, v, now=now)
        self._dirty = True
    def _get(self, entity, attribute=None):
        """State or attribute from the snapshot (None when missing/unavailable)."""
        st = self._st(entity) if entity else None
        if st is None:
            return None
        if attribute:
            return st.attributes.get(attribute)
        return None if st.state in ("unavailable", "unknown", "") else st.state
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
    def live_heatflows(self, hass):
        """Heat balance now on the fitted model (heatflows.compute), from live HA states."""
        from . import heatflows as hf_mod
        mc = plan_mod.mc
        if self._p is None:
            return None

        def get(e, attribute=None):
            st = hass.states.get(e) if e else None
            if st is None:
                return None
            if attribute:
                return st.attributes.get(attribute)
            return None if st.state in ("unavailable", "unknown", "") else st.state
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
        comp = f(cfg.get("hp_compressor"))
        p_hp = f(cfg.get("hp_power"))
        # running: the compressor frequency when there is one, else the electric power (no frequency needed)
        running = (comp > 5) if comp is not None else (p_hp > float(cfg.get("hp_running_w") or 300.0)) if p_hp is not None else True
        out_t, sup = f(cfg.get("hp_outlet")), f(cfg.get("supply_setpoint"))
        dhw = (get(cfg.get("dhw")) == "on") or (out_t is not None and sup is not None and running and out_t - sup > 8.0)
        q = None
        if cfg.get("hp_capacity_kw") and f(cfg.get("hp_capacity_kw")) is not None:
            q = f(cfg.get("hp_capacity_kw")) * 1000.0 if running else 0.0
        elif f(cfg.get("hp_power")) is not None and t_out is not None:
            tw = out_t if out_t is not None else 35.0
            q = max(f(cfg.get("hp_power")) - float(self._plant.get("standby", 50.0)), 0.0) * \
                float(mc.cop(self._plant, np.array([tw]), np.array([t_out]))[0])
        q = q or 0.0
        # Heat into the rooms comes from the emitters, not straight from the heat pump: with a buffer
        # (inline vessel) the pump can charge the CV water for an hour and the rooms draw on it for
        # hours after (the heat pump only circulates while the water is warm enough). So the room-side
        # heat is UA_z · (T_water − T_z) per zone whose valve is open; the difference with the heat
        # pump output is what goes into (or comes out of) the CV water.
        hp_q = 0.0 if dhw else q
        delivered = self._emitter_heat(get, temps, out_t)
        heating = hp_q if delivered is None else delivered
        el = sum((f(e) or 0.0) for e in entity_list(cfg.get("internal_gains")))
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
                             gains={"heating": heating, "dhw": q if dhw else 0.0, "electric": el,
                                    "solar": solar, "people": people},
                             sources=self._temp_sources)
        if res is not None:
            res["hp_out"] = round(hp_q, 1)
            res["emitters"] = None if delivered is None else round(delivered, 1)
            res["cv_buffer"] = None if delivered is None else round(hp_q - delivered, 1)   # + charging, − discharging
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

    def _kalman_inputs(self, temps, t_out, inp):
        """Known heat into each room over the last step (W, NZ), for the Kalman prediction.

        Radiators: UA · (T_water − T_room) per zone whose thermostat calls for heat, plus the passive
        radiators of uncontrolled rooms while the heating water flows; sun, internal gains and
        ventilation from the first step of the forecast inputs (AppDaemon fed the same to the filter).
        None when the model or the estimator is not ready (the filter then predicts without inputs).
        """
        mc = plan_mod.mc
        est = self._est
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
            if out_t is not None:
                tw = out_t - 2.5
            else:
                tw = float(mc.water_temp(self._plant, np.array([sup if sup is not None else 35.0]),
                                         np.array([float(t_out)]))[0])
            flowing = True
            fe = cfg.get("cv_flow")
            if fe:
                fv = get(fe)
                flowing = not (fv == "off" or (_numv(fv) is not None and _numv(fv) <= 0))
            comp = _num(self._st(cfg.get("hp_compressor"))) if cfg.get("hp_compressor") else None
            if comp is None and cfg.get("hp_power"):
                pw = _num(self._st(cfg.get("hp_power")))
                comp = None if pw is None else (30.0 if pw > float(cfg.get("hp_running_w") or 300.0) else 0.0)
            ua = np.asarray(self._plant.get("UA") or [], float)
            q = np.zeros(mc.NZ)
            calling = False
            for i, z in enumerate(self.house.get("zones", [])[:mc.NC]):
                act = get(z.get("climate"), "hvac_action") if z.get("climate") else None
                on = (act == "heating") if act is not None else (tw > tz[i])
                calling = calling or on
                if on and flowing and i < len(ua):
                    q[i] = float(ua[i]) * max(tw - tz[i], 0.0)
            water = flowing and (calling or (comp is not None and comp > 5))
            q[mc.NC:] = mc.passive_heat(self._plant, np.array(tw), tz[mc.NC:], 1.0 if water else 0.0)
            first = lambda k, d=0.0: float(np.asarray(inp[k])[0]) if inp is not None and inp.get(k) is not None \
                and len(inp[k]) else d
            sh_now = self._shower_now()
            if mc.SHOWER >= 0 and self._p is not None:
                self._act["shower_b"] = round(float(np.atleast_1d(self._p["b"])[mc.SHOWER]), 0)
            tp_now = self._plant_now()
            known, hv = mc.zone_heat_inputs(self._p, first("S"), first("I"), first("Qv", 60.0), Tm, Sh=sh_now, Tp=tp_now)
            vent = np.asarray(hv, float).ravel()[:mc.NZ] * (float(t_out) - Tm)
            known = np.asarray(known, float).ravel()[:mc.NZ]
            self._act["kalman_in"] = {"t": int(time.time()), "ok": True,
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
            act = get(z.get("climate"), "hvac_action") if z.get("climate") else None
            if act is not None and act != "heating":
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
            price_series, _p10, _p90, _known, _ku = self._price_band = price_mod.price_fill(
                grid, price_series, model, base_pts, market_until,
                flat_tail_h=price_mod.PRICE_DEFAULTS["flat_tail_h"],
                wind=np.interp(grid, hourly, wind_h, left=wind_h[0] if len(wind_h) else np.nan,
                               right=np.nan),
                sun_kw=np.interp(grid, np.arange(now, now + 8 * 86400, 3600.0),
                                 fc.solcast_to_solar(wf_attrs, np.arange(now, now + 8 * 86400, 3600.0), default=0.0) / 1000.0,
                                 left=0.0, right=0.0),
                temp=t_out_series)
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
        internal = sum((_num(self._st(e)) or 0.0) for e in entity_list(cfg.get("internal_gains")))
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
        # gas price series (issue #109): from its own entity when configured, else a fixed ratio
        # of the electricity price (the bench uses 0.5)
        gas_e = cfg.get("price_gas")
        gst = self._st(gas_e) if gas_e else None
        gas_series = fc.price_to_series(gst.attributes if gst else {}, grid, default=float("nan"))
        if not np.isfinite(gas_series).any():
            gas_series = price_series * float(cfg.get("price_gas_ratio", 0.5))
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
        Iz0, moved = appl_mod.zone_heat(self.appliance_links(), rooms[:mc.NZ], G)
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
        t_cycle = time.time()
        try:
            return self._run_cycle()
        finally:
            self._act["cycle_s"] = round(time.time() - t_cycle, 1)
    def _run_cycle(self) -> dict:
        cfg = self._effective_cfg()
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
            sup_base = self._demand_baseline(cfg, sup_base, sps, inp, n)
            ctx, cr = self._plan_ctx(cfg, grid, sps, inp, price)
            if ctx is not None:
                ctx["term_scale"] = term_scale
            init = self._shift_decisions() if getattr(self, "_plan_h", PLAN_H) == plan_h else None
            self._plan_h = plan_h
            plant_run, inp = self._with_storage(cfg, inp, n, grid)
            out = plan_mod.run_shadow_plan(self.house, self.floor_envelope, self.calibration,
                                           temps, sps, t_out, t_out + 5.0, price=price,
                                           horizon_h=plan_h, est=self._est, p=self._p,
                                           plant=plant_run, inp=inp, grid=grid, sup_base=sup_base,
                                           d_slow=self._persistent_disturbance(names),
                                           init=init,
                                           supply_control=bool(cfg.get("supply_setpoint")),
                                           ctx=ctx, weights=(cr or {}).get("w"),
                                           q_known=self._kalman_inputs(temps, t_out, inp))
            self._criteria = cr
            self._est, self._p = out["est"], out["p"]
            self._plant = {k: v for k, v in (out["plant"] or {}).items() if not str(k).startswith("storage_")}
            dec = (out.get("plan") or {}).get("decisions")
            self._prev_dec = (dec, time.time()) if dec else None
            self._apply_learning(out, inp, grid, price, cfg)
            self._opt_now = out.get("plan") or {}
            try:
                self._last_upper = np.asarray((out.get("ctx") or {}).get("upper"), float)[0]
            except Exception:
                self._last_upper = None
            summary = plan_mod.plan_summary(out, names, grid=grid)
            summary["gate_veto"] = self._gate_veto(out, temps, cfg, inp)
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
