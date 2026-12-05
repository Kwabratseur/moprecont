# moprecont

**Mo**del **pre**dictive **cont**rol for building heating, as a plain Python library (numpy only).
It is the engine behind [HeatMind](https://github.com/Kwabratseur/HeatMind), the Home Assistant
integration, split out so it can be tested, reused and simulated outside Home Assistant.

```
pip install moprecont
```

## What is in it

| Module | What it does |
|---|---|
| `moprecont.core.mpc_core` | Thermal RC network per room (rooms, floor masses, attic, outside), heat pump with COP and supply temperature, simulation, Kalman state estimation, the nightly fit (regularised Levenberg-Marquardt on 24 h free-run error) and the optimiser |
| `moprecont.core.mpc_trust` | Graded authority: how far the plan may deviate, from tracked prediction error |
| `moprecont.core.mpc_learn` | Learning mode: deliberate setpoint/supply variations that make the fit identifiable |
| `moprecont.plan` | One planning cycle (36 h, 15-min steps): context, optimiser, plan summary |
| `moprecont.outlook`, `moprecont.ensemble` | 7-day ensemble outlook (40 members), cold snap / heatwave / expensive stretch / mild spell, EV windows, battery plan, power-cut hours |
| `moprecont.fitdata`, `moprecont.fitpipe` | Dataset from a week of history, fit pipeline with acceptance rules |
| `moprecont.price` | Ridge price model (wind, sun, hour, weekday) beyond the day-ahead prices |
| `moprecont.heatflows`, `moprecont.network` | Heat balance per room, RC network for display |
| `moprecont.cooling`, `moprecont.fan`, `moprecont.blinds`, `moprecont.dhw`, `moprecont.ev` | Cooling above the dew point, ventilation, blinds, hot water, EV |
| `moprecont.trust`, `moprecont.learn`, `moprecont.appliances` | Trust bookkeeping, learning cycles, appliance-to-room learning |
| `moprecont.health`, `moprecont.cycles`, `moprecont.ring`, `moprecont.forecast`, `moprecont.house` | Health checks, compressor cycles, past ring buffer, forecast parsing, house description |

## Minimal example

```python
from moprecont import plan

house = {"rooms": [
    {"id": "living", "name": "Living", "floor": 0, "controlled": True, "envelope": 14.0,
     "emitter": 60.0, "solar": 0.6, "internal": 0.6, "neighbours": ["bed"]},
    {"id": "bed", "name": "Bedroom", "floor": 1, "controlled": True, "envelope": 10.0,
     "emitter": 40.0, "solar": 0.4, "internal": 0.4, "neighbours": ["living"]},
]}
# floor envelope 2.9 W/K, calibration 1.0; 36 h ahead at a flat 0.25 EUR/kWh
out = plan.run_shadow_plan(house, 2.9, 1.0, zone_temps=[20.5, 19.8], zone_setpoints=[21.0, 20.5],
                           t_out=5.0, t_att=10.0, price=0.25, horizon_h=36)
terms = out["plan"]["terms"]
print(f"{terms['kwh']:.1f} kWh, EUR {terms['energie']:.2f} planned")
```

## Releasing

A release is a change of `__version__` in `src/moprecont/__init__.py` on `main`: the publish
workflow then tests, builds, tags `vX.Y.Z`, creates a GitHub release and publishes to PyPI.
Pull requests labelled `automerge` merge themselves once they are out of draft and the tests pass.

## Status

0.x: the API follows what HeatMind needs and may change between minor versions. The modules were
moved from the HeatMind integration unchanged apart from package-relative imports; HeatMind will
depend on a pinned version.

MIT licensed. AI assistance in development is disclosed in the HeatMind repository.
