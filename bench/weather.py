"""Weather that moves like weather: a cloud cover that comes and goes, warm afternoons, a mild week after a cold one.

The simulated house of the app always has it. A replay has it when its case says in which month it starts
(``weather``); without that it keeps the smooth temperatures it always had, so older runs can be repeated."""
import calendar
import math

import numpy as np

from bench import houses

YEAR = 2026
FIRST = calendar.timegm((YEAR, 1, 1, 0, 0, 0))          # 1 January 00:00 UTC, when a replay starts unless its case says otherwise
SPELL_K = {"heat": 9.0, "cold": -11.0}
SPELL_DAYS = (2.0, 6.0)                                   # after two ordinary days, so the forecast can see it coming


def first_day(case):
    """The day of the year (0 = 1 January) on which this case starts."""
    chosen = (case or {}).get("weather")
    return (calendar.timegm((YEAR, chosen["month"], 1, 0, 0, 0)) - FIRST) // 86400 if chosen else 0


def start(case):
    """The moment (epoch) at which the replay of this case begins."""
    return float(FIRST + first_day(case) * 86400)


def series(days, step_s, seed, first=0, spell=None, after=0.0):
    """{t_out, cloud, hour} from day ``first`` of the year on. ``cloud`` is the part of the sun that gets through. A spell
    starts two days after day ``after``."""
    rng, n = np.random.default_rng(seed + 7), int(days * 86400 / step_s)
    whole = int(math.ceil(days))
    hour = first * 24.0 + np.arange(n) * step_s / 3600.0
    hod, doy = hour % 24, hour / 24.0
    since = doy - first

    def drift(points, keep, spread):                       # a slow random walk around zero
        v = np.zeros(points)
        for i in range(1, points):
            v[i] = keep * v[i - 1] + rng.normal(0, spread * math.sqrt(1 - keep * keep))
        return v
    mean = 10.0 - 7.5 * np.cos((doy - 18) / 365.0 * 2 * np.pi) + np.interp(since, np.arange(whole + 2), drift(whole + 2, .8, 3.0))
    cloud = np.interp(since * 24, np.arange(whole * 24 + 25), np.clip(.5 + drift(whole * 24 + 25, .97, .32), .08, 1.0))
    if spell:                                              # some days of real heat or frost, with the clear sky that goes with it
        begin, end = (day + after for day in SPELL_DAYS)
        strong = np.clip(np.minimum(since - begin, end - since), 0.0, 1.0)
        mean, cloud = mean + SPELL_K[spell] * strong, cloud + (np.maximum(cloud, .85) - cloud) * strong
    return {"t_out": mean + (1.2 + 2.6 * cloud) * np.cos((hod - 14.5) / 24.0 * 2 * np.pi), "cloud": cloud, "hour": hour}


def sun(hour, cloud, house):
    """(solar panels, sun through the windows) in W for a house."""
    panels, windows = houses.sun_curves(hour)
    return house["pv_kwp"] * 850.0 * panels * cloud, house["window_sun_w"] / .6 * windows * cloud
    # 15 % is lost in heat, dirt and the inverter; an upright window gets at most 0.6 kW per m2
