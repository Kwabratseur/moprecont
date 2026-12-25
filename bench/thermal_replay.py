"""Opt-in independent baseline/MPC thermal trajectories for the synthetic replay."""
import copy
import math

import numpy as np

from bench.devices import Devices
from moprecont.core import mpc_core as mc

TRUE_PLANT = {
    "Cz": 1.08,
    "Cm": 0.96,
    "k_env": 1.06,
    "Hm": 1.04,
    "eta": 0.96,
    "UA": 0.25,
    "q_max_w": 4300.0,
    "solar_gain": 0.15,
    "internal_max_w": 2000.0,
}


def _edge_resize(values, n, fallback):
    arr = np.asarray(values if values is not None else [fallback], float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        arr = np.asarray([fallback], float)
    if len(arr) >= n:
        return arr[:n]
    return np.pad(arr, (0, n - len(arr)), mode="edge")


class ThermalReplay:
    passive = False                 # nobody steers: the second house does the ordinary thing too

    def __init__(self, eng, step_s, seed=0):
        if not math.isfinite(step_s) or step_s <= 0:
            raise ValueError("thermal step_s must be finite and positive")
        self.n_sub = int(round(step_s / mc.DT))
        if self.n_sub < 1 or abs(self.n_sub * mc.DT - step_s) > 1e-6:
            raise ValueError("thermal step_s must be a positive multiple of 900 seconds")
        self.eng = eng
        self.step_s = float(step_s)
        self.p = copy.deepcopy(eng._p)
        self.plant = copy.deepcopy(eng._plant)
        for key in ("Cz", "Cm", "k_env", "Hm"):
            self.p[key] = np.asarray(self.p[key], float) * TRUE_PLANT[key]
        self.plant["eta"] = float(self.plant["eta"]) * TRUE_PLANT["eta"]
        self.home = getattr(eng, "home", None)      # a chosen house can keep warm; the default one is too small on purpose
        self.plant["UA"] = np.asarray(self.plant["UA"], float) * (TRUE_PLANT["UA"] if self.home is None else .92)
        self.plant["q_max"] = TRUE_PLANT["q_max_w"] if self.home is None else self.home["heat_pump_kw"] * 1000.0
        if self.home is not None:                   # the engine counts the sun in watts of its panels, a building in its windows
            sun = np.asarray([room.get("solar") or 0.0 for room in eng.house["rooms"]], float)
            self.p["g"] = sun / sun.sum() if sun.sum() > 0 else np.full(len(sun), 1.0 / len(sun))
        self.sys = mc.build_system(self.p)
        self.room_names = [room["name"] for room in eng.house["rooms"]]
        self.zone_names = [zone["name"] for zone in eng.house["zones"]]
        self.x = None
        self.last = {"base": None, "mpc": None}
        self.owed, self.calling = {}, {}
        self.devices, self.answers, self.now = Devices(eng, self.plant, seed), False, None      # hot water, air, blinds, cooling
        self.cumulative = {
            kind: {"cost_eur": 0.0, "kwh": 0.0, "hp_kwh": 0.0, "kh_under": 0.0, "kh_over": 0.0}
            for kind in ("base", "mpc")
        }

    def _initialize(self):
        temps = []
        for room in self.eng.house["rooms"]:
            entity = room.get("climate") or room.get("sensor")
            state = self.eng.table.get(entity)
            raw = state.attributes.get("current_temperature") if state is not None and room.get("climate") else \
                state.state if state is not None else None
            try:
                value = float(raw)
            except (TypeError, ValueError):
                value = 20.5
            temps.append(value if math.isfinite(value) else 20.5)
        rooms = np.asarray(temps[:mc.NZ], float)
        mass = np.asarray([np.mean(rooms[mc.FLOOR == floor]) - 0.3 for floor in range(mc.NF)])
        initial = np.concatenate([rooms, mass])
        self.x = {"base": initial.copy(), "mpc": initial.copy()}

    def update_states(self, Y, i, case=None, now=None):
        """What the sensors show at the start of a step. ``case`` and ``now`` are for the devices that answer."""
        if self.x is None:
            self._initialize()
        self.now, self.answers = now, self.devices.settings(case) and now is not None
        for room, temp in zip(self.eng.house["rooms"], self.x["mpc"][:mc.NZ]):
            entity = room.get("climate") or room.get("sensor")
            state = self.eng.table.get(entity)
            if state is None:
                continue
            if room.get("climate"):
                state.attributes["current_temperature"] = round(float(temp), 3)
            else:
                state.state = f"{float(temp):.3f}"
        master = self.eng.table.get("climate.master")
        if master is not None:
            master.attributes["current_temperature"] = round(float(self.x["mpc"][0]), 3)
        last = self.last["mpc"]
        hp_w = float(np.mean(last["P"])) if last is not None else float(Y["hp_w"][i])
        hp_out = float(np.mean(last["Tw"]) + 3.0) if last is not None else float(Y["hp_out"][i])
        grid = float(np.mean(last["grid"])) if last is not None else float(Y["grid"][i])
        if not bool(Y["hp_off"][i]):
            self.eng.table["sensor.heat_pump_power"].state = f"{hp_w:.1f}"
            self.eng.table["sensor.heat_pump_outlet_temperature"].state = f"{hp_out:.1f}"
        self.eng.table["sensor.grid_import_power"].state = f"{grid:.1f}"
        if self.answers:
            if "dhw" in self.devices.on and self.devices.history and hasattr(self.eng, "sample_hot_water"):
                self.devices.tell(self.eng.table, self.eng.device_entities, self.eng.sample_hot_water)
            self.devices.show(self.eng.table, self.eng.device_entities, self.x["mpc"][:mc.NC])
            if last is not None and not bool(Y["hp_off"][i]):
                self.eng.table["sensor.heat_pump_power"].state = f"{float(last['P'][-1]) + self.devices.x['mpc']['hp_extra']:.1f}"

    def _decisions(self, out):
        n = self.n_sub
        series = out.get("series") or {}
        pref = np.asarray([float(out["setpoints"][name]) for name in self.zone_names], float)
        raw_sp = np.asarray(series["sp"], float) if series.get("sp") is not None else None
        if raw_sp is not None and raw_sp.ndim == 2 and raw_sp.shape[0] >= len(self.zone_names):
            mpc_sp = np.column_stack([
                _edge_resize(raw_sp[z], n, pref[z]) for z in range(len(self.zone_names))
            ])
        else:
            mpc_sp = np.tile(pref, (n, 1))
        mpc_sup = _edge_resize(series.get("sup"), n, out.get("sup_now") or 35.0)
        base_sup = _edge_resize(series.get("sup_base"), n, out.get("sup_now") or 35.0)
        return pref, np.tile(pref, (n, 1)), mpc_sp, base_sup, mpc_sup

    def valves(self):
        """What a thermostat shows of a room that gets part of what its radiator can give: open for that part of the time."""
        last = self.last["mpc"]
        for i, zone in enumerate(self.zone_names):
            most = float(self.plant["UA"][i]) * max(float(np.mean(last["Tw"])) - float(self.x["mpc"][i]), 1.0)
            owed = self.owed.get(zone, 0.0) + float(np.mean(last["Q"][:, i])) / most
            self.calling[zone] = owed >= .5
            self.owed[zone] = float(np.clip(owed - self.calling[zone], -1.0, 1.0))
        return self.calling

    def unexplained(self, i):
        """Heat (W per room) that the model has no name for: none in a simulated building."""
        return np.zeros(mc.NZ)

    def step(self, out, Y, i, price):
        if self.x is None:
            raise RuntimeError("thermal states must be initialized before stepping")
        pref, base_sp, mpc_sp, base_sup, mpc_sup = self._decisions(out)
        n = self.n_sub
        inp = {
            "T_o": np.full(n, float(Y["t_out"][i])),
            "T_att": np.full(n, float(Y["t_out"][i]) + 5.0),
            "S": np.full(n, float(Y["window_sun"][i]) if "window_sun" in Y else TRUE_PLANT["solar_gain"] * float(Y["solar"][i])),
            "I": np.full(n, min(float(Y["indoors" if "indoors" in Y else "base"][i]), TRUE_PLANT["internal_max_w"])),
            "Qv": np.full(n, 120.0 if self.home is None else self.home["vent_m3h"]),
        }
        result = {}
        self.devices.trace, self.devices.history = [], []
        for kind, sp, sup in (("base", base_sp, base_sup), ("mpc", mpc_sp, mpc_sup)):
            if self.answers:
                res = self._with_devices(kind, inp, pref, sp, sup, out.get("extras") or {}, i)
            else:
                res = mc.simulate(self.sys, self.p, self.plant, self.x[kind], self.unexplained(i), inp, sp, sup)
            if not all(np.isfinite(np.asarray(res[key], float)).all() for key in ("T", "P", "Tw")):
                raise RuntimeError(f"non-finite thermal {kind} trajectory")
            self.x[kind] = res["T"][-1].copy()
            grid = res["P"] + res.get("devices", 0.0) + float(Y["base"][i]) + float(Y["ev"][i]) - float(Y["solar"][i]) + float(Y["bat_p"][i])
            res["grid"] = grid
            self.last[kind] = res
            cum = self.cumulative[kind]
            cum["cost_eur"] += float(np.sum(grid * float(price)) * mc.DT / 3.6e6)
            cum["kwh"] += float(np.sum(grid) * mc.DT / 3.6e6)
            cum["hp_kwh"] += float(np.sum(res["P"]) * mc.DT / 3.6e6)
            cum["kh_under"] += mc.under_kh(res, np.tile(pref, (n, 1)))
            temps = res["T"][1:, :mc.NC]
            cum["kh_over"] += float(np.sum(np.maximum(temps - (pref[None, :] + 0.2), 0.0)) * mc.DT / 3600.0)
            hp_w = float(np.mean(res["P"]))
            q_w = float(np.mean(res["Q"].sum(axis=1) + res["Qp"].sum(axis=1)))
            result[kind] = {
                "T": {name: round(float(value), 3) for name, value in zip(self.room_names, self.x[kind][:mc.NZ])},
                "sp": {name: round(float(value), 3) for name, value in zip(self.zone_names, np.mean(sp, axis=0))},
                "P": round(float(np.mean(grid)), 3),
                "q": round(q_w, 3),
                "hp_el_w": round(hp_w, 3),
                "sup": round(float(np.mean(sup)), 3),
                "Tw": round(float(np.mean(res["Tw"])), 3),
                "cop": round(q_w / hp_w, 3) if hp_w > 1e-9 and q_w > 1e-9 else None,
                "cost_cum": round(cum["cost_eur"], 6),
                "energy_kwh_cum": round(cum["kwh"], 6),
                "hp_kwh_cum": round(cum["hp_kwh"], 6),
                "under_kh_cum": round(cum["kh_under"], 6),
                "over_kh_cum": round(cum["kh_over"], 6),
            }
            if self.answers:
                result[kind].update(devices=self.devices.row(kind, self.x[kind], mc.NC), devices_w=round(float(np.mean(res["devices"])), 1))
        return result

    def _with_devices(self, kind, inp, pref, sp, sup, extras, i):
        """The same step a quarter at a time: what the heat pump has left for the rooms, how much fresh air comes in and
        what the sun does depends on the devices, and those react to what happened a quarter ago."""
        x, parts, extra = self.x[kind], [], []
        for j in range(self.n_sub):
            now = self.now + j * mc.DT
            asked = self.devices.commands(extras, j) if kind == "mpc" and not self.passive else None
            own, power, off = self.devices.quarter(kind, now, x[:mc.NZ], pref, float(inp["T_o"][j]), asked)
            want = np.full_like(sp[j:j + 1], 5.0) if off else sp[j:j + 1]          # cooling, or switched off: no heat
            res = mc.simulate(self.sys, self.p, self.plant, x, self.unexplained(i),
                              {**{key: value[j:j + 1] for key, value in inp.items()}, **own}, want, sup[j:j + 1])
            x = res["T"][-1]
            self.devices.warm(kind, x[:mc.NZ], pref)
            if kind == "mpc":
                self.devices.note(now, float(res["P"][0]))
                self.devices.history += self.devices.x["mpc"]["minutes"]
            parts.append(res)
            extra.append(sum(power.values()))
        return {"T": np.concatenate([parts[0]["T"][:1], *(part["T"][1:] for part in parts)]), "devices": np.asarray(extra),
                **{key: np.concatenate([part[key] for part in parts]) for key in ("Q", "Qp", "P", "Tw")}}

    def report(self):
        found = {
            "baseline": {key: round(value, 6) for key, value in self.cumulative["base"].items()},
            "mpc": {key: round(value, 6) for key, value in self.cumulative["mpc"].items()},
        }
        if self.x is not None and self.devices.on:
            for name, kind in (("baseline", "base"), ("mpc", "mpc")):
                found[name]["devices"] = self.devices.row(kind, self.x[kind], mc.NC)
        return found

    def metadata(self):
        return {
            "mode": "independent",
            "step_s": self.step_s,
            "substep_s": mc.DT,
            "true_plant_factors": dict(TRUE_PLANT),
            "comfort": "degree-hours against preferred setpoints; under uses thermostat offset and 0.2 K tolerance, over uses 0.2 K tolerance",
            "power": "interval-mean grid import; base load, EV, solar and battery are shared exogenous series",
            "price": "signed grid import times synthetic buy price; export uses the same price without a separate feed-in tariff",
        }
