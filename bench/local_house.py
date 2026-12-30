"""A simulated house that HeatMind runs by itself, without Home Assistant.

    python -m bench.local_house --out DIR [--speed 900] [--lang nl]

The same engine as in Home Assistant plans every quarter of an hour for a synthetic house. The house
answers: rooms warm up and cool down (``ThermalReplay``), the battery and the car follow the commands,
the car leaves in the morning and comes back empty. Next to it runs a twin with the same weather, the
same people and the same prices but the normal schedule: heating on the setpoints, the battery on own
use, the car charging as soon as it is plugged in.

Everything a page needs is written to DIR: ``mpc.json`` and ``live.json`` (see
``moprecont.publish``), ``states.json`` (the entities the pages read and change) and ``status.json``
(clock, speed, twin) and ``twin.json`` (both houses over the last seven days). Commands arrive on standard input, one JSON object per line:

    {"cmd": "call", "domain": "select", "service": "select_option", "data": {...}}
    {"cmd": "speed", "x": 900}            simulated seconds per second, 0 = paused
    {"cmd": "reset", "seed": 7, "scenario": "official_winter_peak", "month": 7, "spell": "heat"}

``--house FILE`` names the house to live in (see ``bench.houses``); every new start reads that file again,
and without the file it is the example house.

The process stops when standard input closes, so it never outlives the program that started it.
"""
import argparse
import copy
import json
import math
import os
import queue
import sys
import threading
import time

import numpy as np

from bench import houses, replay as R, run_pages, weather
from bench.house_memory import Fitter, Memory
from bench.run_pages import clean
from bench.thermal_replay import ThermalReplay
import moprecont
from moprecont import controls, debuglog, simcase

STEP_S = 900
HISTORY = 192                 # two days before the start, so the pages open with a past
LEAD = 6 * 96                 # and six more before those, on the normal schedule: enough for HeatMind to learn from
WEEK_EVERY = 24               # quarters after which the engine gets a fresh week of history, as in Home Assistant
FIT_AT, FIT_TAKES = (3, 15), 3          # the nightly fit starts at 03:15 and counts from three quarters later
DAYS = 120                    # winter to spring; after that the house starts over
SOURCE = "moprecont (simulated house)"
MAX_SPEED = 3600.0
BAT_ETA, BAT_MIN = 0.95, 0.10
REAL_TIME = time.time         # sim_clock replaces time.time while the house runs


# What HeatMind creates in Home Assistant, with the values this house starts with. The export limit of an inverter is not
# in this house, and hot water only when the house has a tank.
STARTS = {"switch.mpc_heating_active": "on", "switch.mpc_heating_nachtverlaging": "on", "switch.mpc_heating_presence_override": "on",
          "switch.mpc_heating_leermodus_auto": "off", "switch.mpc_heating_preheat": "off", "switch.mpc_heating_precool": "off",
          "number.mpc_heating_nacht_min": 18.5, "number.mpc_heating_felt_weight": .5, "switch.mpc_heating_battery_control": "on",
          "switch.mpc_heating_ev_control": "on", "number.mpc_heating_ev_target": 80.0}
CONTROLS = {entity: [STARTS.get(entity, what["default"]), controls.attributes(entity)] for entity, what in controls.ALL.items()
            if what["group"] != "hot_water" and entity != "switch.mpc_heating_export_cap"}
STARTS_WATER = {"switch.mpc_heating_tapwater_plan": "on", "number.mpc_heating_tapwater_douches": 3.0, "number.mpc_heating_tapwater_minuten": 8.0}
HOT_WATER = {entity: [STARTS_WATER.get(entity, what["default"]), controls.attributes(entity)] for entity, what in controls.ALL.items()
             if what["group"] == "hot_water"}
HOT_WATER_WISHES = {name: R.DEVICE_ENTITIES["dhw"][name] for name in ("ready_by", "until", "ready_by_weekend", "until_weekend", "showers", "minutes", "hp_max_c")}
PREF, PREF_ATTRS = controls.ZONE_PREF, controls.attributes(controls.ZONE_PREF + "room")


class CallError(ValueError):
    """A control that does not exist or a value it cannot have."""


def _finite(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = math.nan
    if not math.isfinite(value):
        raise CallError(f"{name} needs a number")
    return value


def apply_call(state, domain, service, data):
    """Change ``state`` ({entity: [value, attributes]}) the way Home Assistant would; returns the entities that changed."""
    if domain == "mpc_heating":
        return []                       # "plan again": the caller does that anyway
    if not isinstance(data, dict):
        raise CallError("data must be an object")
    ids = data.get("entity_id")
    ids = [ids] if isinstance(ids, str) else ids
    if not isinstance(ids, list) or not ids:
        raise CallError("entity_id is missing")
    changed = []
    for entity in ids:
        kind = entity.split(".")[0] if isinstance(entity, str) else ""
        if entity not in state or domain not in (kind, "homeassistant") and (kind, domain) != ("switch", "input_boolean"):
            raise CallError(f"{entity} is not a {domain} of this house")
        old, attrs = state[entity]
        given = {"select": ("select_option", "option"), "number": ("set_value", "value"), "time": ("set_value", "time")}.get(kind)
        if given and service == given[0]:
            new = data.get(given[1])
        elif kind == "switch" and service in ("turn_on", "turn_off", "toggle"):
            new = {"turn_on": "on", "turn_off": "off"}.get(service, "off" if old == "on" else "on")
        else:
            raise CallError(f"{domain}.{service} is not possible here")
        try:
            state[entity] = [controls.check(entity, new), attrs]
        except controls.ControlError as err:
            raise CallError(str(err)) from None
        changed.append(entity)
    return changed


def world(days, seed, scenario=None, house=None, month=1, spell=None, after=0.0):
    """The replay's synthetic series with weather that moves like weather and, without a scenario,
    real Dutch market prices (bench/data, one week per season) plus tax and supplier costs. From the first of ``month`` on; a
    ``spell`` of heat or cold comes two days after day ``after``."""
    case = {"weather": {"month": month, "spell": None}} if month != 1 else None
    house = house or houses.example()
    profile, _ = R.scenario_settings(scenario)
    Y = R.synthetic_year(days, STEP_S, seed, price_profile=profile, house=house, case=case)
    air = weather.series(days, STEP_S, seed, weather.first_day(case), spell, after)
    hour, Y["t_out"] = air["hour"], air["t_out"]
    Y["solar"], Y["window_sun"] = weather.sun(hour, air["cloud"], house)
    if profile is None:
        with open(os.path.join(R.BENCH_DATA, "nl_dayahead_weeks.json"), encoding="utf-8") as fh:
            weeks = json.load(fh)
        at = hour.astype(int) % 168
        # the winter week in that file is one with extreme prices (the "price peak" scenario); the autumn
        # week is the more ordinary cold-season one
        day = hour / 24.0 % 365.0
        market = np.where((day < 70) | (day >= 300), np.asarray(weeks["autumn"])[at], np.asarray(weeks["spring"])[at])
        Y["price"] = (market + .11) * 1.21
    Y["sell"] = Y["price"] / 1.21 - .11                 # delivering back pays the bare market price, without the taxes
    return Y


class House(ThermalReplay):
    """The simulated building. It differs a little from the model HeatMind starts with, as a real one would."""

    def __init__(self, eng, step_s):
        super().__init__(eng, step_s)

    def _decisions(self, out):
        pref, base_sp, mpc_sp, base_sup, mpc_sup = super()._decisions(out)
        return (pref, base_sp, base_sp, base_sup, base_sup) if self.passive else (pref, base_sp, mpc_sp, base_sup, mpc_sup)


class Meter:
    """What one of the twins used and paid since the start, with its own battery and car."""

    def __init__(self, house, soc=.55, ev=.55):
        self.bat_kwh, self.bat_max = house["battery_kwh"], house["battery_kw"] * 1000.0
        self.ev_kwh, self.ev_max = house["car_kwh"], house["car_kw"] * 1000.0
        self.soc, self.ev, self.cost, self.kwh, self.bat_w, self.ev_w, self.grid_w = soc, ev, 0.0, 0.0, 0.0, 0.0, 0.0
        self.sold = 0.0
        self.begin = (soc, ev)

    def kept(self, price):
        """What is in the battery and the car now, more than at the start, in euros: energy to use later."""
        return ((self.soc - self.begin[0]) * self.bat_kwh * BAT_ETA + (self.ev - self.begin[1]) * self.ev_kwh) * price

    def battery(self, want):
        """Power (W, + is charging) that the battery can really do this quarter."""
        if not self.bat_kwh:
            return 0.0
        h = STEP_S / 3600.0
        up = max(0.0, (1.0 - self.soc) * self.bat_kwh / BAT_ETA / h * 1000.0)
        down = max(0.0, (self.soc - BAT_MIN) * self.bat_kwh * BAT_ETA / h * 1000.0)
        self.bat_w = float(np.clip(want, -min(down, self.bat_max), min(up, self.bat_max)))
        self.soc += self.bat_w / 1000.0 * h * (BAT_ETA if self.bat_w > 0 else 1 / BAT_ETA) / self.bat_kwh
        return self.bat_w

    def car(self, want):
        if not self.ev_kwh:
            return 0.0
        h = STEP_S / 3600.0
        self.ev_w = float(np.clip(want, 0.0, min(self.ev_max, max(0.0, 1.0 - self.ev) * self.ev_kwh / h * 1000.0)))
        self.ev += self.ev_w / 1000.0 * h / self.ev_kwh
        return self.ev_w

    def pay(self, grid_w, price, sell):
        """Buying and delivering back have their own price, the same two HeatMind plans with."""
        self.grid_w = grid_w
        kwh = grid_w * STEP_S / 3.6e6
        self.kwh += kwh
        self.sold += max(-kwh, 0.0)
        self.cost += kwh * (price if kwh > 0 else sell)


class LocalHouse:
    def __init__(self, seed=20261213, scenario=None, lang="en", days=DAYS, history=HISTORY, controls=None, house=None,
                 start=None, Y=None, building=House, learns=False, month=1, spell=None):
        self.house = house = house or houses.example(lang)
        # midnight on the first of a month where the user is, so that noon in the simulation is noon on the clock
        self.start = time.mktime((2026, month, 1, 0, 0, 0, 0, 0, -1)) if start is None else float(start)
        self.seed, self.scenario, self.lang, self.month, self.spell = int(seed), scenario, lang, month, spell
        self.case = simcase.normalize_case({"scenario": scenario, "devices": houses.devices(house), "goals": {"setpoints": {
            r["name"]: r["wish"] for r in house["rooms"] if r["heated"]}}})
        self.has = {name for name, device in self.case["devices"].items() if device.get("enabled")} & set(houses.devices(house))
        self.goals = simcase.legacy_goals(self.case)
        self.Y = world(days, self.seed, scenario, house, month, spell, history * STEP_S / 86400.0) if Y is None else Y
        self.trips = np.random.default_rng(self.seed + 1).uniform(9.0, 19.0, self.Y["n"] * STEP_S // 86400 + 2)      # kWh per day out
        sensors = {**R.DATA, "feed_in_entity": "sensor.feed_in_price", **({"pv_actual": "sensor.pv_power"} if house["pv_kwp"] else {}),
                   **({"battery_actual": "sensor.battery_power"} if house["battery_kwh"] else {})}
        if not house["pv_kwp"]:
            sensors.pop("solcast_now")
        self.eng = R.ReplayEngine(sensors, outlook=True, house=house)
        self.eng.t0 = self.start
        if house["battery_kwh"]:
            self.eng.cfg["extras"] = {**self.eng.cfg.get("extras", {}), "battery": {"power": "number.battery_charge_power", "actual": "sensor.battery_power"}}
        self.thermal = building(self.eng, STEP_S)
        # The model HeatMind starts with is this house a few percent off, as after a nightly fit. Without
        # this mark the engine would (rightly) refuse to steer on a model that was never fitted.
        self.eng._track["fitted"] = True
        self.eng.last_fit = {"time": time.strftime("%Y-%m-%d %H:%M", time.localtime(self.start)), "epoch": self.start,
                             "reason": "simulated house"}
        own = {**CONTROLS, **(HOT_WATER if "dhw" in self.has else {})}
        self.controls = {e: v for e, v in copy.deepcopy({**own, **(controls or {})}).items() if not (
            e not in own or "_battery_" in e and not house["battery_kwh"] or "_ev_" in e and not house["car_kwh"])}
        for zone in self.eng.house["zones"]:
            self.controls[PREF + zone["id"]] = (controls or {}).get(PREF + zone["id"]) or [0.0, dict(PREF_ATTRS)]   # 0 = no preference
        self.phases = houses.car_wiring(house)[0]
        self.mpc, self.base = Meter(house), Meter(house)
        self.k, self.out, self.history, self.cycle_s = 0, None, history, 0.0
        # HeatMind learns here as in a real house: from what the sensors measured, every night
        self.memory = Memory(self.eng) if learns else None
        self.fitter, self.fit_due, self.asleep = Fitter(self.eng, self.memory) if learns else None, None, False
        self.zero = {kind: dict(self.thermal.cumulative[kind]) for kind in ("base", "mpc")}
        self.realized, self.again, self.log = None, 0, []

    # ------------------------------------------------------------------ the world outside
    def now(self):
        return self.start + self.k * STEP_S

    def _local(self, k=None):
        return time.localtime(self.start + (self.k if k is None else k) * STEP_S)

    def car_home(self, k=None):
        """On weekdays away from 8 to 18, on Saturday from 11 to 15."""
        if not self.house["car_kwh"]:
            return False
        t = self._local(k)
        out = (8, 18) if t.tm_wday < 5 else (11, 15) if t.tm_wday == 5 else None
        return not (out and out[0] <= t.tm_hour < out[1])

    def driven(self, k, home):
        """The part of the car's battery that this quarter takes: a whole trip at the moment the car leaves."""
        return float(self.trips[k * STEP_S // 86400]) / self.house["car_kwh"] if home and not self.car_home(k + 1) else 0.0

    def _states(self):
        k, Y, m = self.k, self.Y, self.mpc
        for name, entity in HOT_WATER_WISHES.items() if "dhw" in self.has else ():
            self.case["devices"]["dhw"][name] = self.controls[entity][0]              # people shower when they say they will
        R.states_at(self.eng, self.now(), Y, k, STEP_S, self.goals, self.case)
        self.thermal.update_states(Y, k, self.case if self.has else None, self.now())
        table = self.eng.table
        for entity, (value, attrs) in self.controls.items():
            table[entity] = R.S(entity, str(value), **attrs)
        pv, home = float(Y["solar"][k]), self.car_home()
        forecast = table["sensor.price_with_forecast"].attributes["forecast"]
        begin = k - int(round(self.now() % 3600 / STEP_S))
        table["sensor.feed_in_price"] = R.S("sensor.feed_in_price", f"{Y['sell'][k]:.3f}", forecast=[
            {"time": f["time"], "value": round(float(Y["sell"][min(max(begin + 4 * h, 0), Y["n"] - 1)]), 4)} for h, f in enumerate(forecast)])
        if self.house["pv_kwp"]:
            table["sensor.pv_power"] = R.S("sensor.pv_power", f"{pv:.0f}", unit_of_measurement="W")
        if self.house["battery_kwh"]:
            table["sensor.battery_power"] = R.S("sensor.battery_power", f"{m.bat_w:.0f}", unit_of_measurement="W")
            table["number.battery_charge_power"] = R.S("number.battery_charge_power", f"{m.bat_w:.0f}", unit_of_measurement="W")
            table["sensor.battery_soc"] = R.S("sensor.battery_soc", f"{m.soc * 100:.1f}", unit_of_measurement="%")
        if self.house["car_kwh"]:
            table["sensor.ev_soc"] = R.S("sensor.ev_soc", f"{m.ev * 100:.1f}", unit_of_measurement="%")
            table["sensor.ev_charger_power"] = R.S("sensor.ev_charger_power", f"{m.ev_w if home else 0:.0f}", unit_of_measurement="W")
            table["binary_sensor.ev_connected"] = R.S("binary_sensor.ev_connected", "on" if home else "off")
        if self.realized:
            for zone in self.eng.house["zones"]:
                table[zone["climate"]].attributes["hvac_action"] = "heating" if self.thermal.calling.get(zone["name"]) else "idle"
            table["sensor.heat_pump_capacity"].state = f"{max(self.realized['mpc']['q'], 0.0) / 1000:.2f}"      # kW it gives now
            grid = self.realized["mpc"]["hp_el_w"] + float(Y["base"][k]) + (m.ev_w if home else 0.0) + m.bat_w - pv
            table["sensor.grid_import_power"].state = f"{grid:.0f}"
        self.eng.set_states(table)
        if k % 4 == 0 or not self.eng._weather_daily:
            self.eng._weather_daily = {"weather.forecast_home": (self.now(), self.days_ahead())}

    def days_ahead(self, days=8):
        """The weather of the coming days, warmest and coldest hour. Like a real forecast it knows less of a day
        further away and then leans on what is usual for the time of year."""
        t, T = self._local(), self.Y["t_out"]
        first, out = self.k - (t.tm_hour * 4 + t.tm_min // 15), []
        usual = float(np.mean(T[max(0, self.k - 5 * 96):self.k + 6 * 96]))
        for d in range(days):
            a = min(max(first + d * 96, 0), self.Y["n"] - 96)
            day, sure = T[a:a + 96], math.exp(-d / 6.0)
            lean = (1 - sure) * (usual - float(day.mean()))
            out.append({"datetime": time.strftime("%Y-%m-%dT12:00:00+00:00", time.gmtime(self.start + (a + 48) * STEP_S)),
                        "temperature": round(float(day.max()) + lean, 1), "templow": round(float(day.min()) + lean, 1)})
        return out

    # ------------------------------------------------------------------ one quarter of an hour
    def plan(self):
        """Read the sensors and plan; can be done again for the same moment after a change."""
        begin = time.perf_counter()
        self._states()
        out = self.eng.run_cycle()
        self.cycle_s = time.perf_counter() - begin
        if "error" in out:
            raise RuntimeError(out["error"])
        self.out = out
        return out

    def _on(self, entity):
        return self.controls.get(entity, ["off"])[0] == "on"

    def advance(self):
        """Carry the plan out for a quarter and let the house and its twin answer."""
        k, Y, out = self.k, self.Y, self.out
        active, home, price = self._on("switch.mpc_heating_active") and not self.asleep, self.car_home(), float(Y["price"][k])
        self.thermal.passive = not active                     # switched off: the normal schedule, as the twin has
        was = dict(zip(self.thermal.room_names, map(float, self.thermal.x["mpc"])))
        full = (self.mpc.soc, self.mpc.ev)
        self.realized = real = self.thermal.step(out, Y, k, price)
        valves = self.thermal.valves()
        load, pv = float(Y["base"][k]), float(Y["solar"][k])
        for who, kind in ((self.base, "base"), (self.mpc, "mpc")):
            hp = real[kind]["hp_el_w"] + real[kind].get("devices_w", 0.0)         # with hot water, the fan and cooling
            follow = active and kind == "mpc"
            ev = (out.get("extras") or {}).get("ev") or {}
            if not home:
                who.ev_w = 0.0
            elif follow and self._on("switch.mpc_heating_ev_control"):
                who.car(float((ev.get("cmd") or {}).get("amps") or 0.0) * self.phases * 230.0)
            else:
                target = float(self.controls["number.mpc_heating_ev_target"][0]) / 100.0
                who.car(max(0.0, target - who.ev) * who.ev_kwh * 3.6e6 / STEP_S)
            surplus = pv - load - hp - who.ev_w
            cmd = (out.get("battery") or {}).get("cmd") or {}
            if follow and self._on("switch.mpc_heating_battery_control") and cmd.get("power_w") is not None:
                who.battery(float(cmd["power_w"]))
            else:
                who.battery(surplus)                          # own use: store what is left, give what is short
            who.pay(hp + load + who.ev_w + who.bat_w - pv, price, float(Y["sell"][k]))
        if self.house["car_kwh"]:
            trip = self.driven(k, home)
            self.mpc.ev, self.base.ev = (max(min(.05, w.ev), w.ev - trip) for w in (self.mpc, self.base))
        if self.memory:
            sensors = {"t_out": float(Y["t_out"][k]), "price": price, "internal_gains": load, "ventilation": self.house["vent_m3h"]}
            sensors.update({"solcast_now": pv} if self.house["pv_kwp"] else {})
            sensors.update({"battery_soc": full[0] * 100.0} if self.house["battery_kwh"] else {})
            sensors.update({"ev_power": self.mpc.ev_w, "ev_soc": full[1] * 100.0} if self.house["car_kwh"] else {})
            self.memory.note(self.now(), {**real["mpc"], "T": was}, valves, sensors, self.thermal.devices.trace)
        self.k, self.again = self.k + 1, 0
        self._log(price, float(Y["t_out"][k]))

    # ------------------------------------------------------------------ what HeatMind learns here
    def learn(self):
        """Before every plan: a fresh week now and then, a fit every night. True when a fit was taken in."""
        if not self.memory:
            return False
        if self.k % WEEK_EVERY == 0:
            self.memory.refresh(self.now())
        t = self._local()
        if self._refit():
            self.fitter.start(self._refit(take=True), self.now())
        if (t.tm_hour, t.tm_min) == FIT_AT and self.fitter.start("nacht", self.now()):
            self.fit_due = self.k + FIT_TAKES                # always the same moment, however fast this computer is
        return self.fitted()

    def _refit(self, take=False):
        """The fit that the end of a learning period asks for."""
        reason = getattr(self.eng, "_refit_pending", None)
        if take:
            self.eng._refit_pending = None
        return None if self.fitter.busy else reason

    def fitted(self):
        """Take in a fit that is ready."""
        if not self.fitter or self.fit_due is not None and self.k < self.fit_due:
            return False
        wait, self.fit_due = self.fit_due is not None, None
        return self.fitter.done(wait)

    def call(self, domain, service, data):
        """A control, an action or a command from a page. Raises CallError when this house does not have it."""
        if not isinstance(data, dict):
            raise CallError("data must be an object")
        act, now = self.eng._act, self.now()
        what = data.get("cmd") if domain == "event" else service
        if domain not in ("mpc_heating", "event"):
            return apply_call(self.controls, domain, service, data)
        if domain == "event" and service != "mpc_command":
            raise CallError("this house has no appliances with a power meter of their own")
        if what == "refresh":
            pass
        elif what == "outlook_now":
            act["outlook_t"] = 0.0
        elif what in ("fit_now", "refit"):
            if not self.fitter:
                raise CallError("this house does not learn")
            if not self.fitter.start("handmatig" if what == "fit_now" else "dashboard", now):
                raise CallError("a fit is already running")
        elif what in ("restore", "restore_model"):
            if not self.eng._restore_apply():
                raise CallError("there is no earlier model yet")
            self.eng._track["last_command"] = {"cmd": "restore", "t": int(now)}
        elif what in ("learn_on", "learn_off"):
            if what == "learn_on" and not .5 <= _finite(data.get("days", 3), "days") <= 14:
                raise CallError("days must be between 0.5 and 14")
            self.eng._learn_session(what, float(data.get("days", 3)))
        elif what == "clear_override":
            if data.get("zone"):
                act.setdefault("overrides", {}).pop(data["zone"], None)
            else:
                act["overrides"] = {}
        elif what == "presence_control":
            if data.get("away"):
                hours = _finite(data.get("away_hours", self.controls["number.mpc_heating_away_hours"][0]), "away_hours")
                if not .5 <= hours <= 720:
                    raise CallError("away_hours must be between 0.5 and 720")
                act["presence_away_until"] = now + hours * 3600
            elif data.get("away") is not None:
                act.pop("presence_away_until", None)
            if data.get("predict") is not None:
                act["presence_predict"] = bool(data["predict"])
            if data.get("away_k") is not None:
                apply_call(self.controls, "number", "set_value", {"entity_id": "number.mpc_heating_away_k", "value": data["away_k"]})
        elif what == "debug_report":
            raise CallError("ask for the debug report on the Health page")
        elif what == "discover_house":
            raise CallError("nothing to look for: this house is simulated, change its rooms on the House page")
        else:
            raise CallError(f"{domain}.{what} is not possible here")
        return []

    def debug_report(self, anonymise=True):
        """The same report HeatMind makes in Home Assistant, of this simulated house."""
        def state_of(entity):
            state = self.eng.table.get(entity)
            return None if state is None else (state.state, state.attributes)
        entry = {"version": SOURCE, "data": dict(self.eng.cfg), "options": {}}
        return debuglog.report(debuglog.facts(self.eng, {"plan": self.out}, entry, state_of, {"moprecont": moprecont.__version__, "house": "simulated"}, anonymise))

    def _log(self, price, t_out):
        """One row per quarter for the comparison, the last seven days."""
        zones = self.thermal.zone_names
        row = [round(self.now()), round(price, 4), round(t_out, 1)]
        for m, kind in ((self.mpc, "mpc"), (self.base, "base")):
            r = self.realized[kind]
            row += [round(m.cost, 3), round(m.grid_w), round(r["hp_el_w"]), round(m.soc * 100, 1), round(m.ev * 100, 1),
                    round(sum(r["T"][z] for z in zones) / len(zones), 2)]
        self.log = self.log[-(7 * 96 - 1):] + [row]

    def replan(self):
        """Plan again for the same moment; the pages see a newer plan by its time, a second later."""
        self.again = min(self.again + 1, STEP_S - 60)
        return self.plan()

    def record(self):
        """Put this moment into the 48 hours the pages show as the past."""
        active = self._on("switch.mpc_heating_active")
        self.eng.append_ring(extra={**(self.eng._cycle_ring or {}), "applied": 1 if active else 0,
                                    "mode": "active" if active else "shadow"})

    def part(self):
        """The twins go their own way from here: the same rooms, battery and car, and nothing paid yet."""
        self.mpc.cost = self.mpc.kwh = self.mpc.sold = 0.0
        self.mpc.begin = (self.mpc.soc, self.mpc.ev)
        self.base = copy.copy(self.mpc)
        for what in (self.thermal.x, self.thermal.last):
            what["base"] = copy.deepcopy(what["mpc"])
        self.thermal.devices.part()
        self.zero = {kind: dict(self.thermal.cumulative[kind]) for kind in ("base", "mpc")}
        self.log = []

    def warm_up(self, clk):
        """The two days before the start: the same house and engine, without searching for plans."""
        self.eng.scout = True
        day = {}                                              # the first days, planned once for every hour of the day
        self.asleep = self.memory is not None
        while self.asleep and self.k < self.history - HISTORY:
            clk["t"], hour = self.now(), self._local().tm_hour
            day[hour] = self.out = day.get(hour) or self.plan()
            self.advance()
        self.asleep = False
        if self.memory:
            self.eng.new_day()
        for _ in range(self.history - self.k):
            clk["t"] = self.now()
            self.plan()
            self.record()
            self.advance()
        self.eng.scout = False
        if self.memory:
            self.memory.refresh(self.now())
        self.part()

    @property
    def over(self):
        return self.k + 4 >= self.Y["n"]

    # ------------------------------------------------------------------ what the pages read
    def files(self, next_in_s=STEP_S):
        """{file name: contents} for this moment."""
        eng, out, active, at = self.eng, self.out, self._on("switch.mpc_heating_active"), self.now() + self.again
        return {**run_pages.files(eng, out, active, at, next_in_s, SOURCE), "twin.json": clean(self.twin_file())}

    def twin(self):
        """With and without HeatMind since the start: the same weather, people and prices.

        What is still in the battery and the car is worth money too: ``stored_eur`` values the
        difference at the mean price, so a full battery does not look like a loss."""
        price = float(np.mean(self.Y["price"][self.history:self.k])) if self.k > self.history else 0.0

        def one(m, kind):
            r, cum = (self.realized or {}).get(kind) or {}, self.thermal.cumulative[kind]
            return {"cost": round(m.cost, 3), "kwh": round(m.kwh, 2), "kept": round(m.kept(price), 3), "sold_kwh": round(m.sold, 2), "soc_pct": round(m.soc * 100, 1),
                    "ev_pct": round(m.ev * 100, 1), "T": r.get("T"), "hp_w": r.get("hp_el_w"), "grid_w": round(m.grid_w),
                    "battery_w": round(m.bat_w), "ev_w": round(m.ev_w), **({"devices": r["devices"]} if r.get("devices") else {}),
                    "hp_kwh": round(cum["hp_kwh"] - self.zero[kind]["hp_kwh"], 2),
                    "cold_kh": round(cum["kh_under"] - self.zero[kind]["kh_under"], 2)}
        stored = self.mpc.kept(price) - self.base.kept(price)
        return {"since": self.start + self.history * STEP_S, "with": one(self.mpc, "mpc"), "without": one(self.base, "base"),
                "stored_eur": round(stored, 3), "saved_eur": round(self.base.cost - self.mpc.cost + stored, 3)}

    def twin_file(self):
        keys = ["t", "price", "t_out"] + [f"{k}_{w}" for w in ("with", "without")
                                          for k in ("cost", "grid", "hp", "soc", "ev", "temp")]
        return {"since": self.start + self.history * STEP_S, "keys": keys, "rows": self.log}


def write_json(path, obj):
    """Replace a file in one step: a reader sees the old or the new one, never half of it."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, allow_nan=False)
    for attempt in range(20):
        try:
            return os.replace(tmp, path)
        except PermissionError:           # Windows: the server is reading it right now
            time.sleep(.01 * (attempt + 1))
    os.replace(tmp, path)


def serve(out_dir, speed=900.0, lang="en", seed=20261213, scenario=None, stdin=sys.stdin, days=DAYS, history=LEAD + HISTORY,
          house_file=None, month=1, spell=None):
    """Run the house until ``stdin`` closes."""
    os.makedirs(out_dir, exist_ok=True)
    inbox = queue.Queue()

    def listen():
        for line in stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                inbox.put(msg)
        inbox.put(None)

    threading.Thread(target=listen, daemon=True).start()
    rev, error = int(REAL_TIME() * 1000), None

    def status(state):
        nonlocal rev
        rev += 1
        write_json(os.path.join(out_dir, "status.json"), clean({
            "state": state, "rev": rev, "t": house.now() + house.again, "at": REAL_TIME(), "speed": speed, "step_s": STEP_S,
            "cycle_s": round(house.cycle_s, 2), "seed": house.seed, "scenario": house.scenario, "month": house.month, "spell": house.spell, "lang": lang,
            "born": born, "twin": house.twin(), "error": error, "fitting": house.fitter.busy,
            "house": {"id": house.house["id"], "name": house.house["name"], "source": house.house["source"],
                      "battery": bool(house.house["battery_kwh"]), "car": bool(house.house["car_kwh"])}}))

    def publish_now():
        for name, obj in house.files().items():
            write_json(os.path.join(out_dir, name), obj)
        status("running" if speed else "paused")

    house, born = None, 0                                    # ``born`` counts the houses: a new one starts over
    with R.sim_clock() as clk:
        def build(controls=None):
            nonlocal house, born
            born += 1
            chosen = houses.load(house_file) if house_file else None
            house = LocalHouse(seed, scenario, lang, days, history, controls, chosen, learns=True, month=month, spell=spell)
            write_json(os.path.join(out_dir, "house_now.json"), house.house)     # for the library: the chosen one can change meanwhile
            status("starting")
            house.warm_up(clk)
            clk["t"] = house.now()
            house.plan()
            publish_now()

        build()
        due = time.monotonic() + (STEP_S / speed if speed else 0.0)
        while True:
            try:
                rest = due - time.monotonic() if speed else math.inf
                msg = inbox.get(timeout=max(0.0, min(rest, .3)) if house.fitter.busy else max(0.0, rest) if speed else None)
            except queue.Empty:
                if not speed or time.monotonic() < due:              # waiting for a fit that somebody asked for
                    if house.fitted():
                        house.replan()
                        publish_now()
                    continue
                house.record()
                house.advance()
                if house.over:
                    build(house.controls)
                clk["t"] = house.now()
                house.learn()
                house.plan()
                publish_now()
                due = max(due + STEP_S / speed, time.monotonic())        # never pile up when planning is slower
                continue
            replan, start = False, None
            while True:                                      # everything that is waiting, then plan once
                if msg is None:
                    return
                error = None
                if msg.get("cmd") == "call":
                    try:
                        house.call(str(msg.get("domain")), str(msg.get("service")), msg.get("data") or {})
                        replan = True
                    except CallError as err:
                        error = str(err)
                elif msg.get("cmd") == "debug":
                    write_json(os.path.join(out_dir, "debug.json"), {"id": msg.get("id"), "text": house.debug_report(msg.get("anonymise") is not False)})
                elif msg.get("cmd") == "speed":
                    speed = float(np.clip(float(msg.get("x") or 0.0), 0.0, MAX_SPEED))
                    due = time.monotonic() + (STEP_S / speed if speed else 0.0)
                elif msg.get("cmd") == "reset":
                    start = msg
                try:
                    msg = inbox.get_nowait()
                except queue.Empty:
                    break
            if start is not None:
                seed, scenario = int(start.get("seed", seed)), start.get("scenario", scenario)
                if start.get("month"):
                    month, spell = int(start["month"]), start.get("spell")
                build()
                due = time.monotonic() + (STEP_S / speed if speed else 0.0)
            elif replan:
                house.replan()
                publish_now()
            else:
                status("running" if speed else "paused")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="moprecont-house", description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="directory for the page data")
    ap.add_argument("--speed", type=float, default=900.0, help="simulated seconds per second, 0 = paused")
    ap.add_argument("--lang", choices=sorted(houses.LANGS), default="en", help="names of the rooms in the example house")
    ap.add_argument("--house", default=None, help="JSON file with the house; read again at every new start")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--month", type=int, choices=range(1, 13), default=1, help="the month in which it begins")
    ap.add_argument("--spell", choices=["heat", "cold"], default=None, help="a heatwave or a cold snap, two days later")
    args = ap.parse_args(argv)
    if not 0 <= args.speed <= MAX_SPEED:
        ap.error(f"--speed must be between 0 and {MAX_SPEED:.0f}")
    serve(args.out, args.speed, args.lang, args.seed, args.scenario, house_file=args.house, month=args.month,
          spell=args.spell)
    return 0


if __name__ == "__main__":
    sys.exit(main())
