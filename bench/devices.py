"""Hot water, ventilation, blinds and cooling of a simulated building, twice: as without HeatMind, and as HeatMind asks.

What people do is the same in both houses: the same showers at the same time, the same breath, the same weather. Only
the devices differ. Without HeatMind a house does the ordinary thing (``NORMAL``): the tank is always at one temperature,
the fan stays in one position, the blinds close at night, and the heat pump cools as a thermostat at 24 C asks, with water
of one temperature, also when that is cold enough for drops on the pipes.
The other house follows the commands of the engine, for as long as it takes: a tank warms up no faster than the heat pump
can, and meanwhile the rooms get nothing.

``show`` puts what the sensors measure back into the entities the engine reads, so the next plan starts from what really
happened and not from what was asked. The numbers of these devices differ a little from the ones HeatMind reckons with.
"""
import copy
import time

import numpy as np

from moprecont import blinds, cooling
from moprecont.core import mpc_core as mc

KINDS = ("base", "mpc")
NORMAL = {"fan_pct": 35.0, "cool_c": 24.0, "cool_band_k": 1.0, "cool_supply": 20.0}
WARM_C = 25.0                                                # above this a room counts as too warm, in both houses
PEOPLE = 3
TANK_L, TANK_LOSS, COLD, SHOWER_C, SHOWER_L, COOL_SHOWER = 200.0, 1.8, 10.0, 40.0, 8.0, 38.0       # l, W/K, C, C, l/min, C
HYST, COIL_W, KITCHEN_W, QUARTER = 5.0, 6000.0, 40.0, int(mc.DT // 60)
BLIND = {"fc": .55, "dH": 3.0}
RHO_C = 4186.0
SUMS = ("water_kwh", "fan_kwh", "cool_kwh", "cool_shower_min", "shower_min", "co2_high_h", "warm_kh", "drops_h")


def absolute(t, rh):
    """Water in the air (g/m3) at a temperature and relative humidity."""
    return 216.7 * rh / 100.0 * 6.112 * np.exp(17.62 * t / (243.12 + t)) / (273.15 + t)


def outside_damp(mean, t_out):
    """Water in the outdoor air (g/m3). The dew point hardly moves within a day: a little under the mean temperature in
    winter, some six degrees under it in summer, and never above the temperature itself."""
    dew = min(mean - float(np.clip(1.5 + .25 * mean, 1.5, 7.0)), t_out)
    return absolute(dew, 100.0) * (273.15 + dew) / (273.15 + t_out)


def at_home(t, away=False):
    """(people at home, whether they sleep) at this moment."""
    if away:
        return 0.0, False
    hour, weekend = t.tm_hour + t.tm_min / 60.0, t.tm_wday >= 5
    if hour >= 23 or hour < 7:
        return float(PEOPLE), True
    return (PEOPLE if hour < 8.5 or hour >= 17 else 2.0 if weekend else .7), False


class Devices:
    def __init__(self, eng, plant, seed=0):
        self.eng, self.plant, self.seed = eng, plant, int(seed)
        self.on, self.away, self.days = {}, False, {}
        self.x = {kind: {"tank": 50.0, "full": 50.0, "loading": False, "co2": 700.0, "damp": 3.0, "air": 9.0, "blind": 100.0,
                         "cooling": False, "vent": None, "fan": None, "cool_w": 0.0,
                         "minutes": [], "busy": 0.0, "busy_w": 0.0, "hp_extra": 0.0, "mean": None} for kind in KINDS}
        self.asked = {"tank": None, "blind": None, "heat_pump": None}              # the entities HeatMind wrote to keep their value
        self.sums = {kind: dict.fromkeys(SUMS, 0.0) for kind in KINDS}
        self.trace, self.history = [], []                       # what the sensors of the followed house did in the last step

    def settings(self, case):
        """Which devices the case has switched on; without any the building works as it always did."""
        devices = (case or {}).get("devices") or {}
        self.on = {name: devices[name] for name in ("dhw", "ventilation", "cooling", "blinds") if (devices.get(name) or {}).get("enabled")}
        self.away = ((case or {}).get("goals") or {}).get("presence") == "away"
        return bool(self.on)

    def part(self):
        """From here on the two houses go their own way, from the same start and with nothing counted yet."""
        self.x["base"] = copy.deepcopy(self.x["mpc"])
        self.sums = {kind: dict.fromkeys(SUMS, 0.0) for kind in KINDS}

    # ------------------------------------------------------------------ what people do
    def showers(self, now):
        """[(start, minutes)] of the day of ``now``: in the evening within the hours people said they want hot water, and
        on most days one in the morning. The number changes a little from day to day."""
        t = time.localtime(now)
        day = (t.tm_year, t.tm_yday)
        if day not in self.days:
            cfg, rng, weekend = self.on["dhw"], np.random.default_rng([self.seed, *day]), t.tm_wday >= 5
            midnight = now - (t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec)
            clock = lambda key: next(int(v[:2]) * 3600 + int(v[3:5]) * 60 for v in ((cfg.get(key + "_weekend") if weekend else None) or cfg[key],))
            begin, end = clock("ready_by"), clock("until")
            minutes, usual = cfg["minutes"] or 8.0, cfg["showers"] or 3.0
            many = max(0, int(round(usual)) + int(rng.choice((-1, 0, 0, 0, 1))))
            starts = begin + np.sort(rng.uniform(0, max(end - begin, 3600) - minutes * 60, many))
            taken = [(midnight + s, minutes * rng.uniform(.75, 1.25)) for s in starts]
            for a, b in zip(range(many), range(1, many)):        # one bathroom: they wait for each other
                taken[b] = (max(taken[b][0], taken[a][0] + taken[a][1] * 60 + 240), taken[b][1])
            if rng.random() < .6:
                taken.append((midnight + rng.uniform(6.7, 7.8) * 3600, minutes * rng.uniform(.6, 1.0)))
            self.days = {day: taken}
        return [] if self.away else self.days[day]

    # ------------------------------------------------------------------ a quarter of an hour
    def commands(self, extras, j):
        """What HeatMind asks for in quarter ``j`` of this step: its decision of now, and after that its plan."""
        got = {}
        at = lambda plan, else_: float(plan[j]) if j and plan and len(plan) > j and plan[j] is not None else else_
        if "dhw" in self.on:
            boiler = extras.get("boiler") or {}
            if boiler.get("allowed") and boiler.get("sp") is not None:
                self.asked["tank"] = float(boiler["sp"])
            got["tank"] = at(boiler.get("sp_series"), self.asked["tank"])
        if "ventilation" in self.on:
            fan = extras.get("fan") or {}
            now, plan = fan.get("level"), fan.get("plan")
            guard = now == 100.0 and plan and plan[0] < 99
            got["fan"] = now if now is None or guard and j < 2 else at(plan, now)
        if "blinds" in self.on:
            blind = extras.get("blinds") or {}
            if blind.get("position") is not None:
                self.asked["blind"] = float(blind["position"])
            got["blind"] = at(blind.get("plan"), self.asked["blind"])
        if "cooling" in self.on:
            got["cooling"] = extras.get("cooling") or {}
            self.asked["heat_pump"] = got["cooling"].get("hvac") or self.asked["heat_pump"]
        return got

    def quarter(self, kind, now, T, wish, t_out, asked):
        """What the devices of one house do from ``now`` on for a quarter. Returns (input for the building, electricity in
        W per device, whether the heating is off). ``T`` are the room temperatures, ``wish`` those of the heated rooms.
        ``asked`` is None in a house that nobody steers."""
        x, total, hours = self.x[kind], self.sums[kind], mc.DT / 3600.0
        t, follow, asked = time.localtime(now), asked is not None, asked or {}
        people, asleep = at_home(t, self.away)
        inp, power, off = {}, {"water": 0.0, "fan": 0.0, "cooling": 0.0}, False
        taps = [(s, m) for s, m in self.showers(now) if s < now + mc.DT and s + m * 60 > now] if "dhw" in self.on else []
        minutes = sum(min(s + m * 60, now + mc.DT) - max(s, now) for s, m in taps) / 60.0
        if "dhw" in self.on:
            want = asked.get("tank") if follow and asked.get("tank") is not None else self.on["dhw"]["comfort_floor_c"]
            inp["hp_avail"], power["water"] = self._tank(x, total, want, now, taps, t_out)
        flow = None
        if "ventilation" in self.on:
            cfg = self.on["ventilation"]
            level = asked.get("fan") if follow and asked.get("fan") is not None else NORMAL["fan_pct"]
            x["fan"] = float(level)
            flow = x["vent"] = max(0.0, cfg["qv_offset"] + cfg["qv_per_pct"] * level)
            inp["Qv"] = np.full(1, flow)
            power["fan"] = 3.0 + 45.0 * (level / 100.0) ** 3
            breath = people * (13_300.0 if asleep else 20_000.0)
            x["co2"] = float(mc.co2_sim(x["co2"], np.full(1, breath), np.full(1, flow), cfg["infiltration"], cfg["volume"])[-1])
            x["damp"] = 3.0 + (x["damp"] - 3.0) * np.exp(-hours / (1.5 * 66.0 / max(flow, 20.0)))
            x["damp"] = min(40.0, x["damp"] + 2.2 * minutes)
            total["co2_high_h"] += hours if people and x["co2"] > cfg["co2_guard_ppm"] else 0.0
        nz = len(T)
        if "blinds" in self.on:
            cfg = self.on["blinds"]
            normal = 100.0 if blinds.daylight([now])[0] or not cfg["night_closed"] else 0.0
            x["blind"] = float(asked["blind"]) if follow and asked.get("blind") is not None else normal
            zone = next(i for i, room in enumerate(self.eng.house["rooms"]) if room["id"] == cfg["zone"])
            inp["Fsol"], inp["dH"] = mc.blind_effect({"zone": zone, **BLIND}, np.full(1, x["blind"]), 1)
        if "cooling" in self.on:
            volume, leak = 268.0, 45.0
            x["mean"] = t_out - 2.0 if x["mean"] is None else x["mean"]
            change = ((flow if flow is not None else 120.0) + leak) / volume
            x["mean"] += (t_out - x["mean"]) * mc.DT / 86400.0
            settle = outside_damp(x["mean"], t_out) + (60.0 * people + 110.0 + 30.0 * minutes / hours) / (change * volume)
            x["air"] = settle + (x["air"] - settle) * float(np.exp(-change * hours))
            heat, power["cooling"], off, supply = self._cooling(x, asked.get("cooling") or {}, follow, T, wish, t_out)
            inside = float(np.mean(T[:len(wish)]))
            dew = cooling.dew_point(inside, self.humidity(kind, inside))
            total["drops_h"] += hours if x["cool_w"] > 0 and supply < dew + 1.0 else 0.0          # a margin of one degree
            inp["Iz"] = heat[None, :nz]
        x["hp_extra"] = power["water"] + power["cooling"]          # what the meter of the heat pump sees next to the rooms
        for name, watt in power.items():
            key = {"water": "water_kwh", "fan": "fan_kwh", "cooling": "cool_kwh"}[name]
            total[key] += watt * hours / 1000.0
        return inp, power, off

    def _tank(self, x, total, want, now, taps, t_out):
        """Showers take heat out, the heat pump puts it back, minute by minute. Hot water floats: the tap gets warmer water
        than the sensor in the middle shows, for as long as part of the last full tank is left. Returns (the share of the
        quarter in which the heat pump is free for the rooms, its electricity in W over the whole quarter)."""
        store, strength = TANK_L * RHO_C, min(float(self.plant["q_max"]), COIL_W)          # J per degree, W
        most, used, busy = self.on["dhw"]["hp_max_c"], 0.0, 0
        x["minutes"] = []
        for m in range(QUARTER):
            t = now + 60 * m
            on = sum(max(0.0, min(start + long * 60, t + 60) - max(start, t)) for start, long in taps) / 60.0      # part of this minute
            shower = min(SHOWER_C, self.tap(x))
            total["shower_min"] += on
            total["cool_shower_min"] += on if shower < COOL_SHOWER else 0.0
            taken = on * SHOWER_L * RHO_C * max(shower - COLD, 0.0) + (KITCHEN_W + TANK_LOSS * (x["tank"] - 20.0)) * 60
            x["tank"] = max(COLD, x["tank"] - taken / store)
            x["loading"] = x["tank"] < want - (0.0 if x["loading"] else HYST)
            if x["loading"]:
                busy += 1                                         # above what the heat pump can do, an element helps
                used += strength / (float(mc.cop(self.plant, x["tank"] + 5.0, t_out)) if x["tank"] < most else 1.0)
                x["tank"] += strength * 60 / store
                x["full"] = max(x["full"], x["tank"]) if x["tank"] < want else x["tank"]
            x["minutes"].append((t, x["tank"], x["loading"], on > 0))
        x["busy_w"] = used / busy if busy else 0.0
        x["busy"] = busy / QUARTER
        return np.full(1, 1.0 - x["busy"]), used / QUARTER

    @staticmethod
    def tap(x):
        """The warmest water in the tank, which is what comes out of the tap."""
        return x["tank"] + .5 * min(max(x["full"] - x["tank"], 0.0), 20.0)

    def _cooling(self, x, asked, follow, T, wish, t_out):
        """Heat taken out of each room (W, negative), the electricity for it, whether the heating is off meanwhile, and the
        temperature of the cooling water."""
        n, heat = len(wish), np.zeros(len(T))
        if follow:
            running, supply = bool(asked.get("running")), asked.get("supply")
            zones = [zone["id"] for zone in self.eng.house["zones"]]
            open_ = np.asarray([bool((asked.get("valves") or {}).get(z)) for z in zones], bool)
            off = bool(asked.get("active"))
        else:
            over = float(np.mean(T[:n] - np.maximum(NORMAL["cool_c"], wish + 1.0)))
            x["cooling"] = over > (-.5 if x["cooling"] else .5) * NORMAL["cool_band_k"]
            running, supply, open_, off = x["cooling"], NORMAL["cool_supply"], np.ones(n, bool), x["cooling"]
        x["cool_w"], watt = 0.0, 0.0
        if running and supply is not None:
            heat[:n] = -np.where(open_, .8 * np.asarray(self.plant["UA"], float)[:n] * np.maximum(T[:n] - float(supply), 0.0), 0.0)
            total = -heat.sum()
            if total > self.plant["q_max"]:
                heat *= self.plant["q_max"] / total
            x["cool_w"] = float(-heat.sum())
            eer = float(np.clip(.30 * (float(supply) + 273.15) / max(t_out + 12.0 - float(supply), 8.0), 2.5, 7.0))
            watt = x["cool_w"] / eer + 25.0
        return heat, watt, off, supply

    def warm(self, kind, T, wish):
        """Count how much too warm the heated rooms were, in degree-hours."""
        self.sums[kind]["warm_kh"] += float(np.maximum(T[:len(wish)] - np.maximum(WARM_C, wish + 1.0), 0.0).sum()) * mc.DT / 3600.0

    # ------------------------------------------------------------------ what can be seen of it
    def note(self, now, heating_w):
        """Remember the quarter from ``now`` on as a recorder would, with the moments at which the heat pump turned from
        the rooms to the tank and back."""
        x = self.x["mpc"]
        cooling_w = x["hp_extra"] - x["busy"] * x["busy_w"]
        rooms_w = (heating_w + cooling_w) / (1.0 - x["busy"]) if x["busy"] < 1.0 else 0.0
        if "ventilation" in self.on:
            self.trace.append((now, {"ventilation": x["vent"]}))
        was = None
        for t, tank, loading, _ in x["minutes"] if "dhw" in self.on else ():
            if loading != was:
                self.trace.append((t, {"dhw": "on" if loading else "off", "hp_power": x["busy_w"] if loading else rooms_w}))
                was = loading
            self.trace.append((t, {"dhw_tank": round(tank, 1)}))
        if was is None:
            self.trace.append((now, {"hp_power": rooms_w}))

    def tell(self, table, entities, sample):
        """The minutes of the last step, one by one, to who looks at the tank more often than once per plan: that is how
        HeatMind sees a shower. ``sample`` takes the moment."""
        tank, makes = table[entities["dhw"]["tank"]], table["binary_sensor.heat_pump_producing_hot_water"]
        for t, warm, loading, _ in self.history:
            tank.state, makes.state = f"{warm:.1f}", "on" if loading else "off"
            sample(t + 60)

    def show(self, table, entities, rooms):
        """Put into ``table`` what the devices of the followed house measure now, in the ``entities`` the engine reads."""
        x = self.x["mpc"]

        def change(entity, value, **attributes):
            table[entity].state = value
            table[entity].attributes.update(attributes)
        if "dhw" in self.on:
            m = entities["dhw"]
            change(m["tank"], f"{x['tank']:.1f}")
            if self.asked["tank"] is None:
                self.asked["tank"] = float(self.on["dhw"]["comfort_floor_c"])
            change(m["entity"], f"{self.asked['tank']:.1f}")
            table["binary_sensor.heat_pump_producing_hot_water"].state = "on" if x["minutes"] and x["minutes"][-1][2] else "off"
        if "ventilation" in self.on:
            m = entities["ventilation"]
            change(m["entity"], "on", percentage=int(round(x["fan"] if x["fan"] is not None else NORMAL["fan_pct"])))
            change(m["co2"], f"{x['co2']:.0f}")
            change(m["rh_guard"], f"{x['damp']:.1f}")
            if x["vent"] is not None:
                table["sensor.ventilation_rate"].state = f"{x['vent']:.0f}"
        if "cooling" in self.on:
            m, inside = entities["cooling"], float(np.mean(rooms))
            change(m["t_indoor"], f"{inside:.1f}")
            change(m["rh_indoor"], f"{self.humidity('mpc', inside):.1f}")
            change(m["climate"], self.asked["heat_pump"] or "heat")
        if "blinds" in self.on:
            change(entities["blinds"]["entity"], "open" if x["blind"] > 0 else "closed", current_position=int(round(x["blind"])))

    def humidity(self, kind, inside):
        return float(np.clip(100.0 * self.x[kind]["air"] / absolute(inside, 100.0), 20.0, 95.0))

    def row(self, kind, T, n):
        """The devices of one house for the feed: how they stand, and the totals so far."""
        x = {key: float(value) if isinstance(value, np.floating) else value for key, value in self.x[kind].items()}
        total, out = {key: float(value) for key, value in self.sums[kind].items()}, {}
        if "dhw" in self.on:
            out["dhw"] = {"tank_c": round(x["tank"], 1), "tap_c": round(self.tap(x), 1), "loading": round(x["busy"], 2), "kwh_cum": round(total["water_kwh"], 3),
                          "shower_min_cum": round(total["shower_min"], 1), "cool_shower_min_cum": round(total["cool_shower_min"], 1)}
        if "ventilation" in self.on:
            out["ventilation"] = {"fan_pct": round(x["fan"] or 0.0), "flow_m3h": round(x["vent"] or 0.0), "co2_ppm": round(x["co2"]),
                                  "damp_pct": round(x["damp"], 1), "kwh_cum": round(total["fan_kwh"], 3), "co2_high_h_cum": round(total["co2_high_h"], 2)}
        if "cooling" in self.on:
            out["cooling"] = {"heat_w": round(x["cool_w"]), "humidity_pct": round(float(self.humidity(kind, float(np.mean(T[:n])))), 1),
                              "kwh_cum": round(total["cool_kwh"], 3), "drops_h_cum": round(total["drops_h"], 2), "over_25c_kh_cum": round(total["warm_kh"], 3)}
        if "blinds" in self.on:
            out["blinds"] = {"position": round(x["blind"]), "over_25c_kh_cum": round(total["warm_kh"], 3)}
        return out
