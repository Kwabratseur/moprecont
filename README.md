# moprecont

**Mo**del **pre**dictive **cont**rol for building heating, as a plain Python library (numpy only).
It is the engine behind [HeatMind](https://github.com/Kwabratseur/HeatMind), the Home Assistant
integration, split out so it can be tested, reused and simulated outside Home Assistant.

> 📖 **Setting up HeatMind? Follow the [step-by-step Setup guide](https://github.com/Kwabratseur/HeatMind/wiki/Setup-guide)** — every wizard screen and field explained.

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
| `moprecont.battery` | Home battery: 7-day optimised schedule (own use / lower bill / arbitrage) on buy and sell price, safety floor (raised on a cold snap), EV and flexible-load reserves, a reason per hour, and the value of the stored energy (cost basis by source, worth sold now, worth at the next peak) |
| `moprecont.sources`, `moprecont.storage` | Heat source per end-use (heat pump, gas boiler, electric, district) with its price and efficiency; water storage for space heating (buffer, system water, combi tank with tap water, solar collector) as a model state the optimiser can charge |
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

## Home battery (1.3, 1.4)

`moprecont.battery.optimise()` plans the battery hour by hour over 7 days (dynamic programme over the
state of charge) on the buy and sell price, the p50 house load and solar:

```yaml
battery_capacity_kwh: 32
battery_max_w: 5000             # battery_max_discharge_w defaults to the same
battery_eta: 0.95               # one way
battery_wear_eur_kwh: 0.02
battery_trading: 0.5            # 0 own use .. 0.5 lower bill .. 1 arbitrage (continuous)
battery_safety_pct: 20          # kept for power cuts, raised before a cold snap
battery_backup_hours: 24        # >0: keep this many hours of the house's p90 use instead
battery_reserve_ev_kwh: 5       # kept until the EV charges
battery_reserve_flex_kwh: 2     # kept until hot water / flexible loads run
battery_grid_cap_w: 0           # peak shaving (0 = off)
feed_in_entity: sensor.sell     # dynamic sell price (forecast attributes like the buy price)
grid_status: binary_sensor.grid # power failure -> backup mode
```

Since 1.5: the heat plan sees the battery's marginal price per hour (`heat_price_h`, from the plan's
shadow price: joint planning, `battery_joint: false` to switch off); the next 12 h are re-planned
every cycle from the measured charge, house use and solar; charge/discharge power tapers near full and
empty (`battery_taper_pct`) and with a cold battery (`battery_temp`); `battery_ev_from_battery: false`
keeps the car off the battery; `grid_power` decides solar vs grid charging; a storm warning
(`storm_warning` or forecast wind ≥ `storm_wind_kmh`) raises the safety floor like a cold snap;
`backup_shed` lists switches to turn off during a power cut; the block carries today's savings and
the next changes.

Since 1.6: `grid_power` may be a list (a smart meter's import per tariff, summed; kW scaled to W)
with `grid_export` (export per tariff) subtracted; the heat pump's compressor frequency is optional
(without it the electric power above `hp_running_w`, 300 W, says when it runs); `moprecont.compare`
puts HAEO's planned charge (`compare_battery_soc`), HAFO's load forecasts (`compare_load`, summed) and
HAEO's cost (`compare_cost`) next to HeatMind's plan; health has electric sanity checks (charge entity
and unit, capacity in Wh, grid-meter sign, sell above buy, control without a power entity, grid
status, comparison entities without a forecast).

Every hour gets a reason ("charge: 0.10 €/kWh now, up to 0.38 later"); `ledger_step` / `value_summary`
track what the stored energy cost (by source) and is worth; `tradeoff()` sweeps trading x safety for
the dashboard's cross chart; `flex_windows` gives the cheapest start for appliances. In backup mode
(grid down) the engine lowers the rooms to `backup_setpoint`, keeps the boiler at its minimum and
reports the hours left. Health level 5 = heat pump + PV + controllable battery + EV.

## Water storage (1.2)

Hot water that heats up with the supply — a buffer tank, the water in pipes and radiators, or a
tank that serves both the taps and the heating — is a state in the model when the config has a
`storage` block:

```yaml
storage:
  volume_l: 200          # litres that heat up with the supply (buffer + pipes + emitters)
  kind: system           # system | buffer | combi (combi: tap water comes out of the same tank)
  sensor: sensor.buffer  # optional: its temperature now (else the supply temperature)
  ua_w_k: 2.0            # optional standing loss, W/K (default 0.01 W/K per litre)
  t_max: 75              # optional highest water temperature (°C)
  collector_m2: 4        # optional solar collector on this water (PV forecast as irradiance proxy)
  collector_eta: 0.5
```

Whatever heats it (heat pump, gas boiler as after-heater, electric element, district heat: the
source per end-use sets price and efficiency) charges it towards the supply decision; the emitters
draw from it, so a higher supply in cheap hours stores heat for later, and the water left at the
end of the horizon counts in the terminal value. Without the block the model is unchanged. The
standing loss is not fitted yet (default or `ua_w_k`).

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

First results (1 h control step, synthetic day/night/peak prices, schedule-based comfort KPIs;
baseline = the test case's own rule-based controller; every case on two weather windows — cold week
around day 350 and cold snap around day 340, 7-day eval after 3-day identification):

![BOPTEST benchmark results card](docs/boptest_benchmark.png)

On v1.0.0, cost vs baseline (cold week / cold snap): heat pump −41.2 % / −51.7 %, `bestest_air`
−52.1 % / −34.9 %, two-zone apartment −0.3 % / −5.8 %, multizone gas boiler −8.6 % / +4.8 %,
and the single-zone gas boiler `bestest_hydronic` still trails on cost (+14.5 % / +48.8 %;
−5.0 % energy on the cold week, +21.9 % on the snap) — the gap is peak timing with a light fitted
mass, and the multizone gas case regressed versus v0.15.0 after thermal-price planning was
limited to where it measured better. For reference, published BOPTEST studies report MPC cost
savings of ~27 % (Blum et al. 2021) to ~33 % (Zanetti et al. 2023) against the same baselines,
so the heat-pump cases are beyond the published range. `singlezone_commercial_hydronic`,
the office cases and classic `testcase1/2/3` are excluded (FMU defects / no setpoint or weather I/O,
see `bench/boptest_env.py`).

## Citing

`CITATION.cff` is included, so GitHub's "Cite this repository" button works. 
DOI: https://doi.org/10.5281/zenodo.25056047

CI gate (3-day evaluation, `.github/workflows/boptest-gate.yml`) on 1.2.0, cost vs baseline:
heat pump −39.5 %, `bestest_air` −26.6 %, multizone gas boiler −33.0 %, two-zone apartment
−28.3 %, `bestest_hydronic` −14.1 % (still planned on the COP valuation, see issue #55).

## Status

1.x (Production/Stable since 1.0.0): HeatMind pins an exact version. Minor versions add features;
the config keys stay backwards compatible.

MIT licensed. AI assistance in development is disclosed in the HeatMind repository.
