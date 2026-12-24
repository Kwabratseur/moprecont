"""Official BOPTEST resources of a test case, read straight from the FMU archive.

Every BOPTEST FMU ships the files its own framework uses: ``kpis.json`` (which outputs form the
electric power, the gas power and the comfort temperatures) and CSV tables for a whole year
(weather, internal gains, occupancy setpoints). Reading them has two advantages over scanning the
FMU: the KPI definition is the official one instead of a hand-kept copy, and forecasts cost nothing.

    res = Resources(unzipdir)
    res.days["peak_heat_day"]      # day of the year in the middle of an official two-week test period
    res.lower("Liv", t)            # comfort band in degC at time t (s since 1 January)
    res.forecast(t0, 144)          # T_o, S, I on the 15-min grid
"""
import csv
import json
import os

import numpy as np

YEAR_S = 365 * 86400.0
K0 = 273.15
# KPI keys whose signals count as purchased thermal energy (W)
_HEAT_KEYS = ("GasPower", "DistrictHeatingPower", "BiomassPower", "SolarThermalPower")
# electricity price scenarios of BOPTEST -> the ending of the price column
PRICES = {"constant": "Constant", "dynamic": "Dynamic", "highly_dynamic": "HighlyDynamic"}
# BOPTEST's own tests with heating: two weeks around the day of the highest and of the ordinary heat demand
OFFICIAL_IDENT_DAYS, OFFICIAL_EVAL_DAYS = 7.0, 14.0
OFFICIAL_RUNS = {f"boptest_{period}_{prices}": (period, prices)
                 for period in ("peak_heat_day", "typical_heat_day") for prices in PRICES}


class Resources:
    def __init__(self, unzipdir):
        root = os.path.join(unzipdir, "resources")
        with open(os.path.join(root, "kpis.json")) as f:
            kpis = json.load(f)
        self.electric = list(kpis.get("ElectricPower", []))
        self.heat = [s for k in _HEAT_KEYS for s in kpis.get(k, [])]
        self.heat_carrier = next((k for k in _HEAT_KEYS if kpis.get(k)), None)
        self.co2 = {k[k.index("[") + 1:-1]: list(v) for k, v in kpis.items() if k.startswith("CO2Concentration[")}
        with open(os.path.join(root, "config.json")) as f:
            self.area = float(json.load(f)["area"])
        with open(os.path.join(root, "days.json")) as f:
            self.days = json.load(f)
        # comfort source -> signals, e.g. {"Liv": ["conHeaLiv_reaTZon_y"]}; passive rooms included
        self.comfort = {k[k.index("[") + 1:-1]: list(v) for k, v in kpis.items()
                        if k.startswith(("AirZoneTemperature[", "OperativeZoneTemperature["))}
        self.tables = {}
        for name in sorted(os.listdir(root)):
            if not name.endswith(".csv"):
                continue
            path = os.path.join(root, name)
            with open(path) as f:
                head = [h.strip() for h in next(csv.reader(f))]
            if head[0] != "time":
                continue
            data = np.genfromtxt(path, delimiter=",", skip_header=1)
            for i, col in enumerate(head[1:], 1):
                self.tables.setdefault(col, (data[:, 0], data[:, i]))
        missing = [f"{b}[{z}]" for z in self.comfort for b in ("LowerSetp", "UpperSetp")
                   if f"{b}[{z}]" not in self.tables]
        if not self.comfort or missing:
            raise ValueError(f"BOPTEST resources in {root} lack comfort data: {missing or 'no zones'}")

    def held(self, name, t):
        """Step-wise (forward filled) table value: setpoints change at an instant."""
        x, y = self.tables[name]
        t = np.mod(np.asarray(t, float), YEAR_S)
        return y[np.clip(np.searchsorted(x, t + 1e-6, side="right") - 1, 0, len(y) - 1)]

    def held_mean(self, name, t, dt):
        """Exact mean over [t, t+dt] of a table value that changes in steps."""
        x = self.tables[name][0]
        t = float(t)
        first = np.mod(t, YEAR_S)
        inside = np.concatenate([x, x + YEAR_S])
        cuts = np.concatenate([[first], inside[(inside > first + 1e-6) & (inside < first + dt - 1e-6)], [first + dt]])
        return float(np.sum(self.held(name, cuts[:-1]) * np.diff(cuts)) / dt)

    def mean(self, name, t, dt):
        """Mean over [t, t+dt] of a linearly interpolated table column."""
        x, y = self.tables[name]
        t = np.asarray(t, float)
        n = 4
        pts = [np.interp(np.mod(t + dt * (i + 0.5) / n, YEAR_S), x, y) for i in range(n)]
        return np.mean(pts, axis=0)

    def lower(self, zone, t):
        return self.held(f"LowerSetp[{zone}]", t) - K0

    def upper(self, zone, t):
        return self.held(f"UpperSetp[{zone}]", t) - K0

    def facade_sun(self, t, dt):
        """Irradiance on an average window (W/m2): half the glass faces south, half is spread over all
        four facades. Winter sun stands low, so the horizontal figure would miss most of it."""
        dn, dh, gh, alt, dec, ha = (self.mean(k, t, dt) for k in
                                    ("HDirNor", "HDifHor", "HGloHor", "solAlt", "solDec", "solHouAng"))
        lat = float(self.tables["lat"][1][0])
        cos_alt = np.maximum(np.cos(alt), 0.05)
        sin_az = np.cos(dec) * np.sin(ha) / cos_alt                                        # west +
        cos_az = (np.sin(alt) * np.sin(lat) - np.sin(dec)) / (cos_alt * np.cos(lat))       # south +
        faces = [np.where(alt > 0.02, dn * np.maximum(cos_alt * c, 0.0), 0.0) + 0.5 * dh + 0.1 * gh
                 for c in (cos_az, -cos_az, sin_az, -sin_az)]
        return np.maximum(0.5 * faces[0] + 0.5 * np.mean(faces, axis=0), 0.0)

    def forecast(self, t0, n, dt=900.0):
        """Perfect forecast on the planner grid: outdoor temperature (degC), irradiance on an average
        window (W/m2) and the sensible internal gains of the whole building (W)."""
        t = float(t0) + dt * np.arange(n)
        gains = [k for k in self.tables if k.startswith(("InternalGainsCon[", "InternalGainsRad["))]
        return {"T_o": self.mean("TDryBul", t, dt) - K0, "S": self.facade_sun(t, dt),
                "I": np.sum([self.mean(k, t, dt) for k in gains], axis=0) if gains else np.zeros(n)}

    def band(self, zones, t0, n, dt=900.0):
        """Comfort band (lower, upper), each (n, len(zones)), that must hold during interval k and at its
        end. The limit at the very start belongs to the previous interval, so a band that relaxes at t
        is relaxed for the interval that starts at t."""
        t = float(t0) + dt * np.arange(n)
        lo = np.array([np.maximum(self.lower(z, t + dt / 2), self.lower(z, t + dt)) for z in zones]).T
        up = np.array([np.minimum(self.upper(z, t + dt / 2), self.upper(z, t + dt)) for z in zones]).T
        return lo, up
