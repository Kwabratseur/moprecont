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
| `moprecont.core.mpc_core` | Thermal RC network per room (rooms, floor masses, attic, outside; rooms without a sensor are estimated from their neighbours), heat pump with COP and supply temperature, passive radiators in uncontrolled rooms, simulation, Kalman state estimation, the nightly fit (regularised Levenberg-Marquardt on 24 h free-run error, per-step trust weights, posterior/prior spread per parameter group) and the optimiser |
| `moprecont.core.mpc_trust` | Graded authority: how far the plan may deviate, from tracked prediction error |
| `moprecont.core.mpc_learn` | Learning mode: deliberate setpoint/supply variations that make the fit identifiable |
| `moprecont.plan` | One planning cycle (36 h, 15-min steps): context, optimiser, plan summary |
| `moprecont.outlook`, `moprecont.ensemble` | 7-day ensemble outlook (40 members), cold snap / heatwave / expensive stretch / mild spell, EV windows, battery plan, power-cut hours |
| `moprecont.fitdata`, `moprecont.fitpipe` | Dataset from a week of history, fit pipeline with acceptance rules |
| `moprecont.price` | Ridge price model (wind, sun, hour, weekday) beyond the day-ahead prices |
| `moprecont.heatflows`, `moprecont.network` | Heat balance per room, RC network for display |
| `moprecont.cooling`, `moprecont.fan`, `moprecont.blinds`, `moprecont.dhw`, `moprecont.ev` | Cooling above the dew point, ventilation, blinds, hot water, EV |
| `moprecont.water` | Whole-house water meter: draws, hot-water share from the tank drop, continuous and night-leak detection, measured DHW COP |
| `moprecont.learn` | Learning sessions and auto-learning: comfort-checked excitation, price-aware amplitude, channel weights from the fit's uncertainty, slow daily channel, night probes and master sweep, 7-day log, boost and learned status |
| `moprecont.trust`, `moprecont.appliances` | Trust bookkeeping and the safety net, appliance-to-room learning |
| `moprecont.health`, `moprecont.cycles`, `moprecont.ring`, `moprecont.forecast`, `moprecont.house` | Health checks, compressor cycles, past ring buffer, forecast parsing, house description |
| `moprecont.engine` | **`EngineCore`**: the whole cycle (read states → estimate → plan → decide fan/blinds/cooling/DHW/EV), outlook, fit bookkeeping, trust, presence, learning. A host subclasses it and supplies the I/O (see below) |
| `moprecont.series`, `moprecont.week` | History rows → grid series; the 8-day measured dataset |
| `moprecont.companions`, `moprecont.const` | HAEO/HAFO links and suggestions; shared constants (control entity ids, data-format version) |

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

## Running the engine yourself

`EngineCore` does no I/O. A host gives it the configuration and a states snapshot and calls
`run_cycle()`; HeatMind's Home Assistant integration is that host, and `tests/test_house_cende.py`
runs a full cycle on a real seven-room house without Home Assistant:

```python
from moprecont.engine import EngineCore
from moprecont.house import StatesView

class MyHost(EngineCore):
    def __init__(self, cfg, states):
        super().__init__(cfg, location=(52.2, 6.9))
        self.set_states(states)              # {entity_id: object with .state and .attributes}
    def _live_states(self):
        return None

summary = MyHost(cfg, states).run_cycle()   # plan, setpoints per room, health, extras
```

Hooks a host may override: `_effective_cfg()` (live configuration), `_live_states()` (states when no
snapshot was set), `event()` (event log). Storage, history fetching and service calls stay in the host.

## Releasing

A release is a change of `__version__` in `src/moprecont/__init__.py` on `main`: the publish
workflow then tests, builds, tags `vX.Y.Z`, creates a GitHub release and publishes to PyPI.
Pull requests labelled `automerge` merge themselves once they are out of draft and the tests pass.

## Benchmarking against BOPTEST

`bench/` contains a Docker-free BOPTEST harness: the test-case FMUs (committed in the
[BOPTEST](https://github.com/ibpsa/project1-boptest) git tags) are driven through fmpy behind
a gymnasium-style interface (`bench/boptest_env.py`: `reset()` / `step(action)` with the BOPTEST
`ove*` setpoint/supply overrides as actions, KPI accumulation as reward). `bench/run_boptest.py`
runs the standard comparison: identify the grey-box model on excited FMU data (`fit_building`),
then evaluate the BOPTEST baseline controller vs moprecont in a receding-horizon loop over a cold
week, with identical weather for both.

```
pip install -e ".[bench]"
python -m bench.run_boptest --testcase twozone_apartment_hydronic --start-day 350 \
    --ident-days 3 --eval-days 7 --step 3600 --out results.json
```

The JModelica-built FMUs link `libgfortran.so.4`; point `MOPRECONT_BOPTEST_LIBDIR` at a directory
containing it. `tests/test_boptest.py` runs a short smoke episode when `MOPRECONT_BOPTEST=1` is set
(skipped otherwise, so CI does not need the FMUs).

First results (cold week around day 355, 1 h control step, synthetic day/night/peak prices,
schedule-based comfort KPIs; baseline = the test case's own rule-based controller):

| Test case | Model | Baseline | moprecont MPC | Δ cost |
|---|---|---|---|---|
| `bestest_hydronic_heat_pump` (1 zone, heat pump) | prior | 265.2 kWh / 72.95 EUR | 209.5 kWh / 48.11 EUR | **-34.1 %** |
| `twozone_apartment_hydronic` (2 zones, heat pump) | fitted | 68.3 kWh / 14.23 EUR | 69.7 kWh / 13.97 EUR | -1.8 % |
| `bestest_hydronic` (1 zone, gas boiler) | fitted | 250.4 kWh / 20.46 EUR | 267.7 kWh / 21.85 EUR | +6.8 % |
| `multizone_residential_hydronic` (5 zones, gas boiler) | prior (no per-zone heat output) | 192.0 kWh / 16.81 EUR | 201.8 kWh / 18.37 EUR | +9.3 % |

![BOPTEST benchmark results card](docs/boptest_benchmark.png)

For reference, published BOPTEST studies report MPC cost savings of up to ~27 % (Blum et al. 2021)
to ~33 % (Zanetti et al. 2023) against the same baselines, so the single-zone heat-pump result is
in the published range while the fitted-model cases underperform: the fit on real emulator data
reaches only ~0.8-1.2 K RMSE and leaves `k_env` prior-dominated with `Hm` at its bound, because the
RC model injects emitter heat directly into the air node and misses the floor-slab delay. Closing
that structural gap is tracked in [#24](https://github.com/Kwabratseur/moprecont/issues/24) — the
main takeaway from the benchmark so far.

## Citing

`CITATION.cff` is included, so GitHub's "Cite this repository" button works. For a DOI:
enable the [Zenodo](https://zenodo.org) GitHub integration for this repository (Zenodo
mints a concept DOI that always points to the latest release, plus a version DOI per
GitHub release/tag `vX.Y.Z`); after that, add the concept DOI to the `doi` field of
`CITATION.cff` and to this section.

## Status

0.x: the API follows what HeatMind needs and may change between minor versions. The modules were
moved from the HeatMind integration unchanged apart from package-relative imports; HeatMind will
depend on a pinned version.

MIT licensed. AI assistance in development is disclosed in the HeatMind repository.
