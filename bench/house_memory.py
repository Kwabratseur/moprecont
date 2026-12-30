"""What a simulated house remembers of itself, so HeatMind can learn there as it does in a real house.

In Home Assistant the recorder keeps every measurement. HeatMind makes its week of history from it: the input of the
nightly fit, of the check on its own forecasts and of what it knows about the household. ``Memory`` is that recorder
for the simulated house. It holds what the sensors of the house measured, never the values the building was made
with, so a fit has to find those by itself.

``Fitter`` runs the fit next to the simulation, so the clock of the house does not stand still for it.
"""
import threading
import time

from moprecont import fitdata, fitpipe, week
from moprecont.plan import mc

DAYS = 8                      # as much as HeatMind reads back in Home Assistant


class Memory:
    def __init__(self, eng):
        self.eng, self.rows = eng, {}

    def note(self, t, r, valves, sensors, trace=()):
        """One step from ``t`` on: ``r`` is what the building did in it (ThermalReplay.step, with the temperatures it
        began with), ``valves`` {heated room: open}, ``sensors`` {what the engine calls it: value}. ``trace`` has what
        changed within the step, [(moment, sensors)], and goes before that."""
        cfg, house, put = self.eng.cfg, self.eng.house, self._put
        ev = (cfg.get("extras") or {}).get("ev") or {}
        for key, value in {"hp_power": r["hp_el_w"], "hp_outlet": r["Tw"], "supply_setpoint": r["sup"],
                           "hp_capacity_kw": r["q"] / 1000.0, "dhw": "off", **sensors}.items():
            if any(key in seen for _, seen in trace):
                continue
            entity = {"ev_power": ev.get("power"), "ev_soc": ev.get("soc")}.get(key, cfg.get(key))
            entity = entity[0] if isinstance(entity, list) else entity
            if entity:
                put(t, entity, value)
        for at, seen in trace:
            for key, value in seen.items():
                if cfg.get(key):
                    put(at, cfg[key], value)
        for zone in house["zones"]:
            put(t, zone["climate"], "heat", current_temperature=r["T"][zone["name"]], temperature=r["sp"][zone["name"]],
                hvac_action="heating" if valves[zone["name"]] else "idle")
        first = house["zones"][0]["name"]
        if cfg.get("master"):
            put(t, cfg["master"], "heat", current_temperature=r["T"][first], temperature=max(r["sp"].values()),
                hvac_action="heating" if any(valves.values()) else "idle")
        for room in house.get("uncontrolled", []):
            if room.get("sensor"):
                put(t, room["sensor"], r["T"][room["name"]])

    def _put(self, t, entity, state, **attributes):
        rows = self.rows.setdefault(entity, [])
        rows.append((t, state, attributes))
        if rows[0][0] < t - (DAYS + 2) * 86400:              # a day at a time
            del rows[:next(i for i, row in enumerate(rows) if row[0] >= t - (DAYS + 1) * 86400)]

    def refresh(self, now):
        """Give the engine its week, as HeatMind does from the recorder."""
        self.eng._week = week.build_week(self.rows, self.eng._with_units(self.eng.cfg), self.eng.house, now, DAYS)
        self.eng._week_t = now

    def dataset(self, now):
        self.refresh(now)
        return fitdata.build(self.eng._week, self.eng.cfg, self.eng.house, mc, dict(self.eng._plant))


class Fitter:
    """One fit at a time, in the background; ``done`` gives its result once."""

    def __init__(self, eng, memory):
        self.eng, self.memory, self.thread, self.result = eng, memory, None, None

    @property
    def busy(self):
        return self.thread is not None

    def start(self, reason, now):
        if self.busy:
            return False
        eng, data = self.eng, self.memory.dataset(now)
        args = (mc, data, eng._p, dict(eng._plant), fitdata.caps(eng.cfg), dict(eng.cfg),
                {"fitted": bool(eng._track.get("fitted")), "mismatch": eng._track.get("mismatch", 0),
                 "method": eng._track.get("fit_method") or 1}, reason)

        def run():
            try:
                self.result = fitpipe.run(*args, now=now) if data is not None else {"ok": False, "error": "not enough history yet"}
            except Exception as err:  # noqa: BLE001 - a failed fit is reported, the house lives on
                self.result = {"ok": False, "error": repr(err)}
            self.result.setdefault("reason", reason)
            self.result["at"] = now
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        return True

    def done(self, wait=False):
        """Hand a finished fit to the engine; True when the model or what is known about it changed."""
        if self.thread is None or (self.thread.is_alive() and not wait):
            return False
        self.thread.join()
        self.thread, res, self.result = None, self.result, None
        self.eng._fit_apply(res, time.strftime("%Y-%m-%dT%H:%M", time.localtime(res["at"])))
        return True


class Learner:
    """HeatMind that learns while a replay with a simulated building runs: every ``days`` days a fit in the night, on
    what the sensors measured, from the fifth night on. Without a number of days it remembers, but the engine gets
    nothing of it."""

    def __init__(self, eng, thermal, step_s):
        self.eng, self.thermal, self.step_s = eng, thermal, step_s
        self.memory, self.fitted_on, self.fits = Memory(eng), None, []
        self.fitter = Fitter(eng, self.memory)

    def before(self, now, days):
        """Before the cycle of ``now``: a fresh week of history, and in the night a fit when it is time for one."""
        if not days or self.step_s > 7200:
            self.eng._week = None
            return
        for zone in self.eng.house["zones"]:                 # the thermostats show whether they ask for heat
            self.eng.table[zone["climate"]].attributes["hvac_action"] = "heating" if self.thermal.calling.get(zone["name"]) else "idle"
        t, day = time.localtime(now), int(now // 86400)
        if self.eng._week is None or t.tm_hour % 6 == 0 and t.tm_min * 60 < self.step_s:
            self.memory.refresh(now)
        begin = min((rows[0][0] for rows in self.memory.rows.values() if rows), default=now)
        if t.tm_hour == 3 and now - begin > 4.5 * 86400 and (self.fitted_on is None or day - self.fitted_on >= days):
            self.fitted_on = day
            if self.fitter.start("nacht", now) and self.fitter.done(wait=True):
                last = self.eng._track.get("fit_last") or {}
                self.fits.append({"t": round(now), **{key: last[key] for key in ("accepted", "error", "val_new", "val_old") if key in last}})

    def after(self, now, realized, T, Y, k):
        """After it: what the building did in that step, with the temperatures ``T`` it began with."""
        cfg = self.eng.cfg
        sensors = {"t_out": float(Y["t_out"][k]), "price": float(Y["price"][k]), "internal_gains": float(Y["base"][k]),
                   "ventilation": 120.0 if self.thermal.home is None else self.thermal.home["vent_m3h"]}
        sensors.update({"solcast_now": float(Y["solar"][k])} if cfg.get("solcast_now") else {})
        sensors.update({"battery_soc": float(Y["bat_soc"][k]) * 100.0} if cfg.get("battery_soc") else {})
        sensors.update({"ev_power": float(Y["ev"][k]), "ev_soc": float(Y["ev_soc"][k]) * 100.0} if (cfg.get("extras") or {}).get("ev") else {})
        self.memory.note(now, {**realized["mpc"], "T": T}, self.thermal.valves(), sensors, self.thermal.devices.trace if self.thermal.answers else ())
