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
| `moprecont.presence` | Who is home: any person or device, or the switch "somebody is home" |
| `moprecont.series`, `moprecont.week` | History rows → grid series; the 8-day measured dataset |
| `moprecont.battery` | Home battery: 7-day optimised schedule (own use / lower bill / arbitrage) on buy and sell price, safety floor (raised for cold that comes within the anticipation time, and for a storm), EV and flexible-load reserves, a reason per hour, and the value of the stored energy (cost basis by source, worth sold now, worth at the next peak) |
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

## Local replay UI

Install the replay extra and start the local UI:

```bash
pip install 'moprecont[replay]'
moprecont-replay --days 7 --step-s 3600 --workers 2 --data ./replay-runtime
```

Open the loopback URL printed by the command. The server only binds to `127.0.0.1`/`localhost`,
serves an allowlist of UI/API routes and requires same-origin POST requests for control actions.
The restart controls set simulated days, step seconds, random seed, workers, the 7-day outlook and
opt-in independent thermal trajectories; `GET /api/status` reports the active values (`seed_text`
preserves the full integer range in browsers). Restart parameters are validated before the current
run is stopped, and omitted parameters retain their current values. Thermal mode requires one worker
and a step size that is a multiple of 900 seconds because both plant trajectories are path-dependent.
The timeline selects the historical chart/KPI window: drag empty space to select, drag the selection
to pan, drag either edge to resize, or use the keyboard/reset control. Historical charts/KPIs follow
the window; live status/progress and the plan horizon stay live. Separate playback controls provide
play/pause, simulated-hours-per-second speed, a cycle scrobber and go-live. Playback moves one
synchronized historical base/MPC cursor and its KPIs without steering or pausing the simulation.
Pause/resume of the simulation itself uses POSIX process signals and is therefore not available on
Windows.

Runtime files are written outside the installed package, by default to `~/.moprecont/replay`.
Use `--data /writable/path` or `MOPRECONT_REPLAY_DIR` to change that location. The directory holds
`goals.json`, `live.jsonl`, `live.jsonl.plan`, `replay_year.json` and the control/replay logs.
The existing module entry points remain available:

```bash
python -m bench.replay --days 1 --step-s 3600 --out replay_report.json
python -m bench.replay_to_contract replay-runtime/live.jsonl replay-runtime/replay.jsonl

# opt-in counterfactual thermal replay: realized electric cost/comfort, one worker
python -m bench.replay --days 3 --step-s 3600 --workers 1 --thermal \
    --live replay-runtime/live.jsonl --out replay-runtime/report.json
python -m bench.replay_to_contract replay-runtime/live.jsonl replay-runtime/thermal.jsonl
```

Default replay keeps fixed temperature readings and plan-horizon KPIs. `--thermal` instead applies the
first MPC decisions to an emitter-limited synthetic RC plant and advances a separate baseline plant
from the same initial state. Its live records are end-of-step samples with interval-mean power and
cumulative realized grid cost/energy and comfort degree-hours. The true-plant mismatch factors are
reported in `report.thermal`; base load, EV, solar and battery remain shared exogenous series. This is
a synthetic counterfactual harness, not a calibrated digital twin or a guarantee that MPC saves money.

### Versioned simulation case

`GET /api/case` returns the canonical schema-v1 case, available device profiles and price scenarios;
`POST /api/case` validates and atomically persists a full or partial update. `/api/goals` remains as a
flat legacy adapter. Existing flat `goals.json` files are accepted and migrated to the canonical
nested format on the next write. Schema v1 supports one battery with `generic_power`, `generic_slots`,
`generic_reserve` and `deye_sun` profiles, EV charging, and opt-in DHW/boiler, ventilation/CO₂/RV,
cooling/dew-point and blinds capabilities. The Deye profile compiles every slot with its `Grid` /
`Disabled` option and `Sell First` / `Zero Export To CT` work mode through the shared battery driver.
The four newer capabilities default to off, preserving the original replay when they are not explicitly
enabled. Their canonical case settings map to the existing engine decision cores and synthetic entities;
no Home Assistant I/O is involved.

With `--thermal` those four **answer** (`bench/devices.py`), quarter by quarter and in both houses: a tank that cools down,
fills with heat and is emptied by showers, with the heat pump busy meanwhile; air that gets CO₂ and damp from people and
fresh air from the fan, which also takes heat along; floors and fan coils that cool, and drip when the water is colder than the
dew point; blinds that keep the sun out. The house without HeatMind has the same people, showers and weather, one tank
temperature, one fan speed, blinds that close at night and a cooling thermostat at 24 °C. The result
is in `realized.<house>.devices` of every record and in the report: electricity, minutes under a cool shower, hours above
the CO₂ limit, kelvin-hours above 25 °C, hours in which pipes can drip. Without `--thermal` they are only asked for.

`"weather": {"month": 7, "spell": "heat"}` in a case lets a replay begin on the first of another month, with four days of a cold snap
(`cold`) or a heatwave (`heat`) from the third day on. Left out it is January, and a case and its digest stay as they were.

Four optional goals follow what Home Assistant offers; left out, a case and its digest stay as they were:

| `goals.` | What |
|---|---|
| `controls` | `{"select.mpc_heating_profiel": "Comfort", "number.mpc_heating_offset": 0.5}`: HeatMind's controls by entity, with the names, limits and defaults of `moprecont.controls.ALL`. What a replay cannot use, or what has a field of its own, is refused with the place where it belongs |
| `schedules` | `{"bedroom": [{"days": [true, …7], "from": "22:30", "until": "06:30", "setpoint": 17}]}`: what the thermostat of a room is set to in those hours, also past midnight; at most 14 blocks per room |
| `heating_curve` | `{"at_minus_10": 45, "at_15": 28}`: the water temperature the heat pump would choose by itself |
| `learn_days` | with `--thermal`: a fit of the model every so many nights, on what the sensors measured. The first nights have too little history; the report lists every fit with its error before and after |

Each run also keeps up to 40 moments in `live.jsonl.pages/` (about 30 kB each): the same `mpc.json`, `live.json` and states
that HeatMind writes in Home Assistant. `/api/moments` lists them. The past they show is recorded next to the engine and
does not change a plan, unless the run learns.

The synthetic plant has a fixed 10 kWh battery, so `capacity_kwh` is read-only in schema v1. Battery
`max_charge_w` and `max_discharge_w` are AC inverter limits; the optimizer includes AC/DC efficiency
when converting them to stored-energy steps. Each live record contains `case` metadata, a `case_sha256`
over the full canonical case, and `battery_telemetry`/`ev_telemetry`: actual engine read-back beside the
simulated device command. Enabled capabilities add bounded `device_telemetry` with settings, requested
commands, reasons and the measured state; long plan and tank-prediction arrays are excluded.
Requested commands are not presented as measured device follow-up. Slot/reserve commands require the
compute-intensive 7-day outlook; start with `moprecont-replay --outlook` or the feed shows `no_schedule`
instead of inventing a command. Independent battery/EV dispatch feedback remains roadmap work; opt-in
`--thermal` adds independent thermal plant feedback. The run registry includes the full-case digest in
`case_key`, so changed capability settings cannot be aggregated as identical runs.

### BOPTEST panel over authenticated MCP

The same UI also contains a BOPTEST MVP. Install the FMU dependencies and run these commands in
separate terminals (the first BOPTEST use may download the pinned FMU):

```bash
pip install 'moprecont[replay,bench]'
moprecont-mcp --data ./mcp-runtime
moprecont-replay --mcp-data ./mcp-runtime --data ./replay-runtime --days 7 --workers 2
```

The panel reads its case/scenario form from MCP `tools/list` and `scenarios_list`, starts the
allowlisted `boptest_run` tool or a one-to-four-scenario `boptest_sweep` with shared form settings,
lists recent runs with `runs_list`, and fetches KPIs, fit/gate/tau diagnostics and baseline/MPC logs
with `run_get`. Sweep completion opens the same registry comparison as manually selected runs. The
replay backend reads `mcp_token` and authenticates to the loopback MCP server; the token is never
returned to the browser. `--mcp-url` accepts only an HTTP loopback `/mcp` URL, and browser starts
still require same-origin POST requests.
One UI job can run at a time. Job metadata is in memory, while the MCP registry retains recent runs;
there is no cancel button. Log responses contain at most the last 200 entries per trajectory by
default (`tail=1..500`) and identify truncation explicitly. A missing MCP connection returns a clear
503 without disabling the standalone replay controls. The run panel also compares 1–10 selected
completed runs through `GET /api/boptest/compare?ids=<comma-separated-run-ids>`, reusing the MCP
`runs_compare` semantics. It shows side-by-side or identical-case aggregated results and exports the
full comparison as JSON plus a browser-generated PNG card; the bearer token never reaches either export.

The JSONL exchange format is **contract v1.1** (`bench/contract.md`). Its metadata distinguishes
realized electricity cost from plan-horizon KPIs and independent thermal trajectories from shared
fixed readings. BOPTEST and opt-in thermal replay use the former semantics; default replay keeps the
latter. Aggregators must preserve these distinctions instead of presenting different backends or
semantics as directly comparable savings or comfort runs.

**Current scope:** replay is a synthetic invariant/robustness harness and the BOPTEST panel is an
MVP, not a full Home Assistant UI emulator. Replay exposes room setpoints, presence/preheat/precool,
EV targets, battery mode, safety/reserves/backup/grid/power limits, generic battery driver profiles
and a Deye slot-command preview, heat-pump supply, opt-in DHW/ventilation/cooling/blinds controls with
read-back, price-scenario selection and run controls (days, step, seed, workers, outlook and independent
thermal mode). BOPTEST exposes case/scenario/windows/step/fit/gate controls, shared-setting scenario
sweeps, recent runs, KPIs, log tails, multi-run comparison and PNG/JSON export. A changed replay
scenario is applied on the next restart; goal changes still apply on the next cycle. Full HA control
parity—including zone schedules, controller weights/profiles, thermal-plan and cold-snap controls,
learning/fit actions and real device
follow-up—plus broader case management remain roadmap items in
[issue #97](https://github.com/Kwabratseur/moprecont/issues/97) and
[#122](https://github.com/Kwabratseur/moprecont/issues/122). Calibration/predicted-versus-measured
history, PV decomposition and model/RC/health/Sankey panels are tracked in
[#121](https://github.com/Kwabratseur/moprecont/issues/121); requested commands are not real device
follow-up. Native loopback executables are documented below. BOPTEST/FMU dependencies are separate:
install `moprecont[bench]` for those benchmarks.

### HeatMind Lab: the app

HeatMind Lab is this research environment and the HeatMind pages in one window, for Linux, Windows and macOS. It
needs no Home Assistant and no Python: a house is simulated on your own computer, and the same engine that runs in
Home Assistant steers it.

- **Guide**, at the top right, is the place to start. It has a tour along every tab (about three minutes) and examples
  that start with one click: *Is a bigger battery worth it?*, *Which energy contract fits my house?*, *Solar panels or
  insulation first?*, *What does one degree cooler save?*, this version against the previous one, and an official BOPTEST
  building. An example fills in the page What if and starts it, so you see how to ask your own question. The question mark
  on the pages Diorama and Control opens a tour of that page.
- **Explain every field**, behind the same button Guide: point at any field, button or chart, on any tab, and read what it
  is, what it changes and what a good value is. Buttons do nothing meanwhile. Type a word there to find a setting: a result
  opens its tab and points at it.
- **Diorama** and **Control** are the pages of [heatmind-dashboard](https://github.com/Kwabratseur/heatmind-dashboard),
  on the simulated house. Every control works: the engine plans again and the house follows.
- **Twin** shows the same house twice, with the same weather, people and prices: with HeatMind and with the normal
  schedule. In the bar at the bottom you choose the prices and the month in which it begins, also a July with a heatwave. What is still in the battery and the car counts at the mean price, so a full battery is not a loss.
- **House** is where you choose what is simulated: one of six standard houses, your own (rooms, insulation, heat pump,
  panels, battery, car), or a copy of the house your HeatMind runs, with all its rooms, also those without a thermostat
  or a sensor. Diorama, Control, Twin and new replays follow it. Four ticks add a hot water tank, a fan, cooling and
  blinds: HeatMind then steers those as well, and Twin shows what they did. HeatMind does not publish everything; what is
  estimated is named, so you can check it. A copy holds your room names and stays on your computer.
- **What if** copies your real house as it is now, or the house in the app, and lives with it for some days at full speed:
  once as it is, and once for every variant you ask for. A variant is another battery, heat pump, number of panels,
  insulation, profile, contract or wish; several values of two things give a table with every combination. The coming
  days follow the forecast HeatMind works with; the past days are lived again with what was measured, up to a day and
  a half back, or a week with an access token. First the copy is checked on your own past: the page says how many
  degrees it is off and how much the heat pump uses compared with the meter. HeatMind 1.49
  shares its complete model for this; with an older one the copy is a little rougher. All processor cores but one
  work at the same time, and a simulated day takes about 40 seconds on a core. Every result is a test in the library.
  A variant can also be another **version of the controller**: any release from 1.20.0 on, fetched from pypi.org when you
  choose it, or one of your own in `~/.heatmind-lab/engines/<name>/moprecont`. The simulated house stays the same.
- **Research** is the replay page above, with the BOPTEST panel. The tab **HeatMind** there opens HeatMind's own pages for
  up to 40 moments of a replay: predicted against measured, the learned model, health, the energy flows and the Diorama.
  The tab **Goals** has all controls HeatMind has in Home Assistant, a time programme per room, a heating curve, and
  learning at night. A run can begin in any month, with a cold snap or a heatwave, and with "Real comparison" hot water,
  ventilation, cooling and blinds answer in both houses. A replay in the library keeps its moments. The BOPTEST server
  starts with the app. All nine
  buildings can run a short experiment, or an official test: the two weeks with the highest or with an ordinary heat
  demand, at one of BOPTEST's three price scenarios. The page shows which day is being simulated and has a stop button.
- **Library** keeps every BOPTEST test, replay and period of the twin, with its settings and the version that made it.
  Give a test a name and a note, search, throw away through a trash, run it again, or make a copy with one change. Up to
  six tests go into a comparison: curves over each other, what differs in the settings, and a verdict that says so when
  the amounts cannot be compared fairly (another building, period or weather, or plan figures instead of real costs).
  **Share** makes one file of up to 24 tests for somebody else, who opens it in their own library. Rooms become "Room 1",
  "Room 2" and the house has no name; your note, the log and what your sensors measured are not in it. What is in it: the
  settings and size of the house, the costs, the energy use and the curves.
- One BOPTEST test and one replay run at a time; what you start meanwhile waits in a **queue** and starts by itself.
- A bar on every page shows which test is running, how far it is and how long it still takes; a message tells when it is
  done, or why it failed. The label at the top says what you are looking at: live (with the age of the data), a
  simulation (with its own clock) or saved tests.
- **Connect Home Assistant** shows the plan of your own house instead. The address and the (optional) token stay in one
  file on your computer. The app only watches, until you switch on **Controls** at the top right. That takes a token,
  is off by default, and the label at the top turns pink while it is on. The app can then change what HeatMind's own
  pages change in Home Assistant: HeatMind's switches, numbers, choices and times, and its actions for learning and being
  away. Any other entity or action is refused, every change is read back, and Settings lists the last ones. AI assistants
  cannot use this.

The packages are made by the `desktop` workflow and added to each release: RPM (Fedora), DEB, AppImage, a Windows
installer and a DMG for Macs with Apple silicon. They are not signed with a paid certificate, so Windows (SmartScreen)
and macOS (System Settings, Privacy & Security, "Open anyway") ask for confirmation the first time.

```bash
sudo dnf install ./HeatMind-Lab-*-linux-x86_64.rpm
```

With Python it runs in the browser:

```bash
pip install "moprecont[bench]"
moprecont-app --get-pages      # once: the HeatMind pages, a pinned version with a checksum
moprecont-app
```

The HeatMind wiki has a page that walks through [the examples and how to read the results](https://github.com/Kwabratseur/HeatMind/wiki/HeatMind-Lab).
What was built, step by step, is in the [roadmap of the research UI](docs/research-ui-roadmap.md).

What to know about the simulated house (`bench/local_house.py`, `bench/houses.py`):

- The example house has five rooms, a heat pump, solar panels, a 10 kWh battery and a car. Every house lives from
  1 January on synthetic weather and rounded Dutch market prices. It is a demonstration and a test bench, not a prediction for your house.
- The building differs a few percent from the model HeatMind starts with. The house remembers eight days of what its
  sensors measured, and HeatMind learns from that every night at 03:15, as in Home Assistant: only from the sensors, never
  from the numbers the building was made with. *Fit now*, *Back to the previous model*, the learning mode and being away work too.
- Sizes you do not fill in are estimated from floor area, building type and insulation. A replay takes a house too:
  `python -m bench.replay --house my-house.json`; without one it keeps its own four rooms, so older results stay comparable.
- BOPTEST buildings are compiled for Linux on x86-64. On Windows and macOS everything else works, and a BOPTEST run
  says why it cannot start.

### Tabs from another package

A Python package next to moprecont can add a tab to HeatMind Lab: a page, its explanations, and what runs behind it. The
app finds it by its entry point `heatmind.lab`; [bench/extensions.py](bench/extensions.py) has the agreement. The first is
[heatmind-game](https://github.com/Kwabratseur/heatmind-game), missions around the simulated house. Without such a package
nothing is there.

### Let an AI assistant work with HeatMind Lab

The tab **Settings** of the app has a switch *Access for AI assistants*. With it on, Claude Code, the Claude app, an
editor or Home Assistant can use the app over MCP: look at the simulated house (`house_get`), ask what a larger battery
or another contract would do (`what_if_run`, `what_if_get`), start replays and BOPTEST tests, and read the library. The
page gives every program its own ready-made line to paste.

- It is off until you switch it on. Everything stays a simulation: there is no tool that reads or changes a real house.
- An assistant has a key of its own, separate from the one the app uses, and it can be replaced at any time. You choose
  whether it may start tests and whether it sees the names of rooms; without that it gets Room 1, Room 2 and so on.
- Only programs on this computer get in, unless you allow the home network, which Home Assistant on another device
  needs. Addresses on the internet are refused, also with the key. That connection is not encrypted.
- Over HTTP the address is `http://127.0.0.1:8766/mcp` with `Authorization: Bearer <key>`, or `…/mcp/<key>` for a
  program that only takes an address. A program that starts its own servers runs `moprecont-app --data <folder> --mcp`.

The wiki explains it step by step: [HeatMind Lab](https://github.com/Kwabratseur/HeatMind/wiki/HeatMind-Lab#let-an-ai-assistant-work-with-it).

### Local MCP research server

The replay extra also installs an authenticated MCP Streamable HTTP server (2025-11-25 and 2025-06-18). It exposes
`scenarios_list`, `replay_run`, `boptest_run`, `boptest_sweep`, `boptest_progress`, `boptest_stop`, `runs_list`, `run_get` and
`runs_compare` (with the app open also `house_get`, `what_if_run` and `what_if_get`), and returns contract-v1.1 artifacts. Both BOPTEST tools additionally require the
bench extra and FMU runtime dependencies. The server does not connect to Home Assistant or expose live household data.

```bash
moprecont-mcp --data ./mcp-runtime
moprecont-mcp-client --data ./mcp-runtime initialize --initialized
moprecont-mcp-client --data ./mcp-runtime tools/list
moprecont-mcp-client --data ./mcp-runtime tools/call \
  '{"name":"replay_run","arguments":{"days":0.25,"workers":2}}'
moprecont-mcp-client --data ./mcp-runtime tools/call \
  '{"name":"boptest_run","arguments":{"testcase":"twozone_apartment_hydronic","ident_days":0.5,"eval_days":0.25,"no_fit":true,"gate":false}}'
moprecont-mcp-client --data ./mcp-runtime tools/call \
  '{"name":"boptest_sweep","arguments":{"testcase":"twozone_apartment_hydronic","variants":[{"scenario":"custom_cold_week"},{"scenario":"official_constant"}]}}'
moprecont-mcp-client --data ./mcp-runtime tools/call '{"name":"runs_list","arguments":{}}'
moprecont-mcp-client --data ./mcp-runtime tools/call \
  '{"name":"run_get","arguments":{"run_id":"0123456789abcdef","series_limit":100}}'
moprecont-mcp-client --data ./mcp-runtime tools/call \
  '{"name":"runs_compare","arguments":{"run_ids":["0123456789abcdef"]}}'
```

Each completed run has a `run.json` manifest and a reproducible `case_key` covering the engine
version and normalized configuration. Replay keys also cover schema-v1 case metadata and per-step
goals; BOPTEST keys include the full scenario definition and FMU tag. `run_get` bounds series pages
to 500 steps.
`runs_compare` compares baseline vs MPC within each run. Multiple runs are summed only when their
`case_key` and contract semantics match. Different valid keys with compatible semantics are returned
`side_by_side` with `aggregate: null`, never summed across variants; incompatible semantics and
legacy multi-runs are refused. Cost aggregation uses each run's final cumulative value, never the
sum of cumulative samples. Replay deltas remain explicitly labelled as plan-horizon KPIs,
not realized savings, and shared-temperature replay runs never produce a counterfactual comfort
delta. Legacy runs without a manifest can be inspected and compared individually, but are not
aggregated because their exact case definition cannot be established.

The server binds only to `127.0.0.1`/`localhost` (default port 8766) unless the home network is allowed in the
settings of the app, validates Origin/Host and
requires a bearer token. The token is generated in `<data>/mcp_token` with owner-only permissions;
keep that file private. Runs and a token-free audit log are stored under `<data>`. The default limits
are one offline run at a time, 30 tool calls per minute, five minutes and two simulated days per
replay, and twenty minutes and ten simulated days per BOPTEST run. `boptest_sweep` compares one
to four variants sequentially within that same twenty-minute total deadline and run slot. Both
BOPTEST tools allowlist the existing cases, scenarios and step sizes; their first use may download
the pinned FMU. A failed gate
returns a completed report with `ok: false` and `gate.passed: false`, so its artifacts remain
inspectable. The bundled client waits up to 1250 seconds for these synchronous calls; other MCP
clients may need a longer timeout: the test goes on without them and ends up in `runs_list`. This is a server for
local clients and tests, not a public tunnel or a hosted Studio connector.

## Releasing

A release is a change of `__version__` in `src/moprecont/__init__.py` on `main`. After merge, run the
publish workflow manually (or push the matching `vX.Y.Z` tag); it tests, builds, tags, creates a
GitHub release and publishes to PyPI. A version-bump PR does not tag or publish anything. Pull requests
labelled `automerge` merge themselves once they are out of draft and the tests pass.

For the 1.18 research-workbench MVP, release only when the stacked research PRs are on `main`, the
Python tests, five BOPTEST gates and battery gate are green, and all six executable jobs pass. The MCP
executable jobs must also pass the frozen replay-UI → frozen-MCP options/comparison smoke. After
publication, repeat the clean wheel/entry-point/replay/MCP smoke from PyPI before announcing the release.

## Home battery (1.3, 1.4)

`moprecont.battery.optimise()` plans the battery hour by hour over 7 days (dynamic programme over the
state of charge) on the buy and sell price, the p50 house load and solar:

```yaml
battery_capacity_kwh: 32
battery_max_w: 5000             # AC inverter charge limit; battery_max_discharge_w defaults to the same
battery_eta: 0.95               # one-way AC/DC efficiency
battery_wear_eur_kwh: 0.02
battery_trading: 0.5            # 0 own use .. 0.5 lower bill .. 1 arbitrage (continuous)
battery_safety_pct: 20          # kept for power cuts, raised before a cold snap (from number.mpc_heating_anticipation_hours before it)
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

Since 1.11 the house's own electric use is measured (grid meter - battery + own solar, or
`house_power` when set): the rest after the heat pump and the car is learned per hour of the day
(`moprecont.houseload`) and replaces the fixed `base_load_w` in the load forecast once every hour
has a few samples (about a day). The measured house use also starts each quarter re-plan.

Since 1.10.2 a feed-in entity that only has a current price (EnergyZero's current-hour price, a
market-price sensor) follows the plan's own buy price forecast (since 1.10.3 also HeatMind's price
model when the price entity itself has no forecast) from its own value, with a slope fitted on the
last week's hourly (buy, sell) pairs (1.0 until there are enough), instead of staying flat.

Since 1.10 `moprecont.drivers` turns the battery plan into the three shapes home batteries take
commands in: a **power setpoint** (Victron, Huawei, SMA, Sungrow, GoodWe, SolarEdge, Solax, ...),
**time slots** (Deye, Sunsynk, Growatt, Fox ESS: `slot_plan` compiles the next 24 h into the
device's N slots, so it keeps following the plan if the host goes down) and a **reserve %**
(Powerwall, Enphase: `reserve_target`). Since 1.10.4 a discharge slot is not capped at the predicted
house load: its target charge bounds the energy and the battery covers what the house really uses. The battery command carries the schedule they read
(`cmd["schedule"]`: per step start, length, power, charge at the end, floor and grid power).

### `moprecont.drivers` API (1.10)

All three drivers read the same schedule, so one plan serves every battery type:

```python
from moprecont import drivers

st = drivers.steps(cmd["schedule"], now=None, hours=24.0)
# [{"t": epoch, "dt": s, "p": W (+ = charge), "soc": %, "floor": %, "grid": W}, ...]

plan = drivers.slot_plan(cmd["schedule"], n_slots=6, soc_now=91.0,
                         now=None, max_charge_w=5000.0, max_discharge_w=5000.0,
                         step_min=5, keep=prev["current"],
                         keep_action=prev["slots"][prev["now"]]["action"])
# {"slots": [{"start": "HH:MM", "grid": bool, "soc": %, "power": W, "charge_w": W, "action": ...}],
#  "now": index of the slot running now, "current": its start epoch, "start_min": ...}
# keep= the previous call's "current" and keep_action= its action: while the running action
# continues, its slot keeps that start, so an unchanged plan writes nothing new. A changed action
# or an invalid active-slot selection discards keep and recompiles the plan.

vals = drivers.slot_values(segment, soc_now, max_charge_w, max_discharge_w)  # one slot's values
res  = drivers.reserve_target(cmd["schedule"], soc_now, now=None)
# {"reserve": %, "grid": bool, "action": "charge"|"charge_grid"|"hold"|"discharge"} for the step now
```

`slot_plan` merges consecutive same-action steps into segments, fits them into `n_slots` (merging the
shortest when there are too many, splitting the longest when there are too few), sorts by start time
of day and fills every slot with `slot_values`: charge → target SoC + grid flag + discharge limit,
discharge → floor + power limit, hold → current charge. The result covers the next 24 h from the
current segment's start, so the device can repeat the day on its own. The horizon is computed before
applying `keep`; future segment starts round up to the next slot boundary, and a duplicate daily start
never displaces the segment running now.

Since 1.9.3 the battery command also carries `soc_next_pct` (where the plan wants the charge at
the end of the current step), `floor_pct` and `grid_w`, for inverters driven by a target charge
per time slot (Deye time-of-use) instead of a power setpoint.

Since 1.9.1 the plan keeps clear of the safety net: per zone the comfort band never reaches
`fallback_cold` minus the zone's 1 h prediction error (at least 0.25 K), the own-weights comfort
slider also sets how much being under the preferred temperature costs (following the profiles by
band), and auto-learning may not add more than 15 % cold under the preference or more than two heat
pump starts a day. The profile comparison is re-optimised every `pareto_every_h` (4) hours and the
battery trade-off sweep every `tradeoff_every_h` (6) hours instead of every outlook run.

Since 1.9: `moprecont.supply` learns per room the water it needs (k = (Tw - Tz) / (Tz - T_o) while the
valve is open and the room holds its setpoint) and makes the water the most demanding heated room needs
the supply baseline, never above the weather curve unless `supply_above_curve_k` (1.9.2, default 0)
allows that many K above it, capped by the supply limit (switch `mpc_heating_lowest_supply`);
`moprecont.felt` corrects the air setpoint for cold outer surfaces and humidity with a weight
(`mpc_heating_felt_weight`, 0 = air only); solar surplus the battery stores now costs the heat plan
the battery's value of it (heat and battery compete for every kWh); `moprecont.savings` gives a
comfort-versus-cost estimate and a 400-day savings ledger (heating, battery, car); a kWh counter
configured as grid power is flagged by health.

Since 1.8 the battery re-plan runs on 15-minute steps (`optimise(..., dt_h=0.25)`) with the
quarter prices of the cycle; a forecast margin (`battery_margin`, load p90 - p50 and solar p50 - p10
over the next 3 h) raises the floor; `main_fuse_a` x phases x volts caps grid import in the plan and
the live battery/EV commands; `battery.learn()` estimates efficiency and usable capacity from the
measured power; `export_cap()` caps the export at a negative sell price.

Since 1.7 also EV smart charging (`moprecont.evcharge`): HeatMind plans the charger current (A) per
quarter hour - done by the ready-by time on the chosen days, cheapest quarters and solar surplus first,
at once below a minimum, opportunistic top-ups below a cheap price, never above the car's own limit -
and learns the charging speed (kWh per %, W per A) from the charger's power and the car's charge level.
The hourly plan is the EV load for the battery and the outlook.

Since 1.7: an incident timeline (`moprecont.incidents`): backup mode, a doubtful power cut, the
comfort safety net, no optimised plan, rejected fits, failed writes and a battery that stopped
following, each with start, end and cause (`summary["incidents"]`, 14 days); open ones that last an
hour are handed to the integration to notify. A grid-status entity that says "down" while the grid
meter still imports (`grid_doubt_w`, 150 W) is not treated as a power cut. The battery floor follows
what the battery can really charge (cold derate, taper), and joint heat + battery pricing only applies
while battery control is on.

Since 1.6.2: `battery_trading` from the config counts (before, only the live slider value did), and the
home battery has its own benchmark and CI gate (see below).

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

### Where the electricity goes (1.12)

`moprecont.energyflow` splits every cycle's measured power into flows from a source (grid, own
solar, battery) to a use (rest of the house, heat pump, car, battery, export). The rest of the house
is the balance: grid (+ = import) - battery (+ = charging) + solar - heat pump - car. A net meter only
shows net power, so each source feeds every use in proportion to its share. The summary key `energy`
holds `flows` and `now` (W per link), `today.kwh` (kWh per link since midnight, for a Sankey) and
`hist`: 15-minute averages over 48 h of every flow, with `plan_w` (the battery command) and
`soc_plan` (the charge the hourly plan expected) next to the measured `battery` and `soc`.

### What the electricity cost (1.37)

`energy.bought` tells for `"24"` and `"48"` hours what heat pump, car, rest of the house and `total` paid per bought
kWh, and that divided by the average price (`ratio`). Electricity from the battery costs what was paid when it was charged,
losses included; own solar power is not bought and is told apart (`solar_kwh`). `moment` is the ratio without battery and
solar power: only when it ran. The health check *price_timing* judges the total; without a grid meter it still looks at the
heat pump alone. `energyflow.bought` can be used on its own.

Since 1.12.2 the live snapshot (`build_live`, every minute in the integration) carries `energy`
too: the flows of that moment, and the same samples feed today's kWh and the history, so a car that
starts between two cycles shows at once. The planned charge in the history is where the quarter-hour
battery plan of the previous cycle expected the charge to be (the plan that drives the battery), not
the hourly outlook with its wider reserves.

Since 1.26 `number.mpc_heating_anticipation_hours` (0-120, default 120) sets how long before it comes the
house reacts to what the 7-day outlook sees. The outlook still reports everything (`cold_snap`, `heatwave`,
`price_stress`, `mild`, each with `reacts`); `acts_on` holds what comes within those hours, and only that
lengthens the plan or changes what stored heat is worth. The battery keeps extra charge from those hours
before the first cold hour until the last (`battery.cold`: `from_t`, `to_t`, `kwh`), instead of the whole
week. An hour is cold when it is `snap_delta_k` below now and below the same hour of the past day.

Since 1.12.1 an outlook made before the measured week is loaded (right after a restart) keeps the
last band calibration and is redone as soon as the week is there.

The integration can publish the rest of the house as a power sensor; pointing `internal_gains` at it
replaces a hand-made "rest of the house" template, which picks up battery and car flows by mistake.

### Which way a room looks (1.37, a trial)

Every room now gets the sun in the shape of the solar panels, times one learned factor. `moprecont.sunrooms` tries whether it can be
better: from the panels it works back how much sun there was, with
[surface-solar-load-statistics](https://github.com/Kwabratseur/Surface_Solar_Load_Statistics) it calculates that sun on 49 planes, and for every
room it learns which plane explains the temperatures best. **It steers nothing.** Once a day it judges the whole days of the week that it did
not see yet, first predicting and only then learning, against the model in use, against no sun, and against the shape of the panels learned in the
same way. `learning.sun_rooms` in the summary and the debug report tell per room the facing and tilt, how sure it is, the errors, and a
verdict: `learning` (fewer than 30 judged days or 12 sunny ones), `better`, `same` or `worse`. The found facing is the one that fits best,
with curtains, shade and open doors in it; it need not be the one on the drawing.

It needs the power of the solar panels (`solcast_now`). Facing and size of the panels come from the sensors of Solcast; without them it takes one
roof towards the equator.

## Heat sources (1.34)

A house on gas, district heat or an electric boiler gets the same as one with a heat pump: a fitted model, a plan, a live heat
balance and every page. `moprecont.sources` is the only module that knows the difference; the week, the fit, the plan, the
filter, the health check and the pages ask there.

```python
cfg = {"house": {"heat_source": "gas_boiler", "dhw_source": "same", "boiler_eta": 0.92, "rooms": [...]},
       "source_meter": "sensor.gas_meter",      # counter or rate; m³, L, kWh, MJ, GJ, W, m³/h ...: its unit decides
       "source_level": None,                    # burner level in %, with source_max_kw
       "source_on": None,                       # burner on/off, with source_max_kw
       "source_max_kw": 24, "gas_kwh_m3": 9.77,
       "price_gas": "sensor.gas_price"}         # or fuel_price: EUR per m³ / GJ, or price_gas_ratio

from moprecont import sources
sources.methods(cfg)     # ['meter', 'nominal']: how the heat is known, best first
sources.system(cfg)      # what stands in the house; every page draws this and guesses nothing
```

| `heat_source` | Heat | Best first |
|---|---|---|
| `monoblock`, `split`, `ventilation_hp` | electricity × fitted COP | `hp_capacity_kw`, `hp_power`, compressor, thermostats |
| `gas_boiler` | gas × `boiler_eta` (0.92) | `hp_capacity_kw`, `source_meter`, `source_level`, `source_on`, thermostats |
| `district` | the heat meter | the same |
| `electric_boiler` | electricity, COP 1 | `hp_capacity_kw`, `hp_power` or `source_meter`, `source_level`, thermostats |

- Pages get `system` (what is there), `past`/`future` with `F` (W of fuel) next to `P` (W of electricity), `Qh` (heat into the
  water), and `now_values.source` (`type`, `in_w`, `heat_w`, how it is known).
- A counter that reports now and then becomes power in the time it normally takes between two reports.
- Own solar that is not used has one value everywhere: `feed_in_entity`, else `feed_in_price` (else the older `export_price`).
- `internal_gains` in kW are converted; sensors that are no power (a gas meter, a kWh counter) do not count.
- Not modelled: a hybrid of two sources for the rooms, and the better efficiency of a boiler on cooler water.

## Debug log (1.35)

`moprecont.debuglog` keeps what the engine did, in lines a person can read. `run_cycle` writes them itself: what it read,
how it knows the heat, the plan, the devices, health and how long it took, and where a plan failed.

```python
from moprecont import debuglog

eng.debug("something worth telling")                 # a line of your own
print(eng._act["debug"][-1])                         # [epoch seconds, level, text], the last 24 hours
found = debuglog.facts(eng, {"plan": plan}, {"data": config, "options": {}}, lambda entity: None, anonymise=True)
print(debuglog.report(found))                        # one text of at most 60,000 characters, to paste in an issue
```

With `anonymise` rooms and entities get a number (`Room 2`, `sensor.e3`), without it they keep their names. People, places,
addresses and keys are left out of both. What a round says again without a change is told once, and lines are kept whole (1.35.1).
`debuglog.Catch` is a logging handler that adds the warnings of a logger. In
HeatMind this is **Copy debug report** on the Health tab; HeatMind Lab has the same button, for the simulated house and,
with an access token, for your own (it only reads).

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

## Building model and planner (1.19)

Optional parts, all off by default; an option that is not set changes nothing:

| option | where | what it adds |
|---|---|---|
| `sun_to_mass` | building / `house:` block, 0..1 | share of the sunlight that first warms floors and walls instead of the air (ISO 13790: about 0.6) |
| `T_cool`, `eer` | forecast inputs / plant | a cooling system that runs by itself keeps rooms at `T_cool`; its electricity is part of the plan |
| `pump_w` | plant | power of a variable-speed pump at full flow, when the measured power does not contain it: hotter water then costs less pumping |
| `lead_set`, `align` | planning context | optimal start: how long before a rise of the schedule heating begins, with blocks that follow price and schedule changes |
| `comfort_ref` | planning context | the temperatures the house would have had anyway, as the yardstick for the hard comfort limit |

What changes for every house:

- **Fit.** Nobody measures the temperature of floors and walls. The fit now derives it from the measured
  history (`mass_history`) instead of guessing it at the start of every segment, and the nightly check
  compares the old and the new model with the days before the validation stretch as a run-up. The mass
  itself stays between a third and three times what a house of that size and age has (was a factor eleven),
  because a fit whose heat balance does not add up otherwise escapes to a house of endless mass. A parameter
  that reaches its limit stays there while the others go on (it used to stop the whole fit).
- **Thermostat offset.** The lowest and highest setpoint a plan may use follow the offset measured for that
  room, where the fit has one, instead of the common default of 0.15 K.
- **Gas.** The heat of passive radiators is part of the gas bill in the plan.
- **Water storage.** A trial change halfway the horizon continues from the water temperature at that moment,
  not from the one at the start.

## Benchmarking against BOPTEST

`bench/` runs moprecont on the simulated buildings of [BOPTEST](https://github.com/ibpsa/project1-boptest)
v0.9.0, without Docker: the simulators (FMUs) are downloaded from the release and driven through fmpy
(`bench/boptest_env.py`, a gymnasium-style `reset()` / `step(action)`).

```
pip install -e ".[bench]"
python -m bench.run_boptest --testcase twozone_apartment_hydronic --period peak_heat_day --prices dynamic
```

**The official test.** `--period` follows BOPTEST: the two heating periods it names for each building
(`peak_heat_day`, `typical_heat_day`), two weeks each after a week under the building's own control, with its
own price scenarios (`constant`, `dynamic`, `highly_dynamic`) and its own scores: cost and energy per m²,
thermal discomfort (degrees outside the comfort band × hours, per room), air quality and peak power.
moprecont learns from the week before that, in a simulation of its own. Replayed for the buildings' own
controllers, the harness gives the same scores as BOPTEST's own code in eight of the nine buildings. In
`multizone_office_complex_air` discomfort comes out 1 to 3 % higher, energy and cost within 1 %.

![BOPTEST benchmark results card](docs/boptest_benchmark.png)

BOPTEST compares controllers; it has no pass mark. The limits on the card are those of our own CI gate: cost not
higher than the building's own controller (`bestest_hydronic`, whose own controller saves by staying cold: at
most +5 %), energy at most +10 %, and discomfort at most 25 % + 2 K·h worse on either side of the band.
`.github/workflows/benchmark-cards.yml` measures all eighteen tests again after every release. Started by hand it
measures any branch, and with `prices: all` the other price scenarios too.

How it is measured:

- **One controller for every building.** `bench/boptest_mpc.py` knows no case by name. What differs between
  the buildings (floor area, emitters, heat source, supply curve, thermostat offset, pump) is read from the case or
  measured during identification. A building larger than a house is planned as equal slices the size of one.
- **The fit HeatMind makes.** Once a cooldown was measured, the mass is anchored to it. A free fit is only
  scored beside it, also when it scores better. Every night the thermostats are measured again.
- **A quarter-hour step**, as HeatMind replans.
- **The own control is watched first.** After a rise of the comfort limit a plan may let the rooms lag behind
  it as long and as deep as they did under the existing control on the two days before the take-over, and no
  further. That binds the plan; what the rooms really do is what the scores show.
- **Commands are translated to the case's own hardware**, and cut off at the range it allows. The on/off
  thermostats of `twozone_apartment_hydronic` start 1 K below their setpoint and stop 1 K above it. For moprecont
  the setpoint is shifted by that band, so a room heats until it reaches the temperature that was asked; the
  baseline keeps the band as it is. In the room with the master thermostat of
  `multizone_residential_hydronic` the radiator valve is opened 1 K further, so one of the two regulates.
- **Nothing is written when there is nothing to improve.** A thermostat whose own programme already asks what
  the plan asks is left alone.
- **Only heating is controlled.** The cooling and mixed periods of `bestest_air` and the offices are not run.
  The typical heating period BOPTEST names for `multizone_office_complex_air` falls in August; it is run all the same.

These are all nine BOPTEST buildings with rooms to heat. `multizone_office_complex_air` runs EnergyPlus inside
the simulation. The `spawn` program that BOPTEST uses for it is downloaded once (48 MB, with a checksum), unless
there is one on the `PATH`.
The classic `testcase1/2/3` have no weather outputs and no setpoints to overwrite, only actuators.
The simulator of `multizone_residential_hydronic` sometimes finds no solution when its pump starts; the harness
then repeats the run from its start with a stricter solver, and says so.

Every pull request runs a short gate for the five houses (`.github/workflows/boptest-gate.yml`): 2.5 days of
learning and 3 days of test in a cold week, with day/night/peak prices, against the same limits. That window is
ours, not BOPTEST's. So are the other named scenarios (`--list-scenarios`): the ones called `official_*` use real
Dutch day-ahead prices, not the official BOPTEST test.

The JModelica-built FMUs link `libgfortran.so.4`; point `MOPRECONT_BOPTEST_LIBDIR` at a directory
containing it. `tests/test_boptest.py` checks on the real simulators that every command arrives, when
`MOPRECONT_BOPTEST=1` is set (skipped otherwise, so CI does not need the FMUs). Results of versions before 1.19.1
cannot be compared: they used other windows and prices, and in three buildings part of the commands arrived late or
not at all.

## Benchmarking the home battery

There is no BOPTEST for home batteries, so `bench/battery_bench.py` builds the same kind of ladder.
One simulated house runs a week per season under five controllers:

| controller | what it does |
|---|---|
| no battery | buys what the house needs, exports what it doesn't — the cost to beat (0 %) |
| self-consumption | charges from solar surplus, discharges to cover the house — what most batteries do out of the box |
| LP on forecasts | a linear programme on the forecasts, 36 h ahead, re-planned every hour (the textbook receding-horizon controller, as HAEO does) |
| perfect foresight | the same LP over the whole week with the real prices, use and solar — the most anyone could save (100 %) |
| **moprecont** | `battery.optimise()` exactly as HeatMind runs it, on the same forecasts, re-planned every hour |

Score = share of the maximum saving: (no battery − x) / (no battery − perfect foresight). Prices are
four representative weeks of hourly Dutch day-ahead market prices (public data, dates removed,
`bench/data`); houses, use, solar and forecast errors are synthetic and seeded — no data from any
real home. Buy = market + tax/markup + VAT, sell = market.

![Home battery benchmark results card](docs/battery_benchmark.png)

```bash
pip install -e ".[bench]"
python -m bench.battery_bench --out /tmp/battery_bench.json --gate
python -m bench.cards battery --out /tmp/battery_benchmark.png /tmp/battery_bench.json
```

The battery gate (`.github/workflows/battery-gate.yml`) runs on every pull request that touches the
planner: moprecont must keep ≥ 85 % of the maximum saving on every house and never do worse than
self-consumption. The card is regenerated after every release, like the BOPTEST card.

## Offline replay & live bench (run it yourself)

`bench/` can replay a **fully synthetic, seeded house** through the real engine, cycle by cycle, with
production invariants asserted and a KPI report written — no network, no FMU, no real household data
(all series are generated from the seed; the synthetic year includes a heat pump, an EV with
weekday-evening sessions and a home battery, plus stretches of missing sensor data to exercise the
fallback paths). The engine runs on a simulated clock starting 1 January, so a replay is
deterministic. It is an invariant/robustness harness, not a performance benchmark
(`bench/run_boptest.py` is that — see above).

Run from the repo root with the package importable:

```bash
pip install -e ".[replay]"       # or: PYTHONPATH=src

# quick check: 14 days at 15-minute steps (a few minutes)
PYTHONPATH=src python -m bench.replay --days 14 --step-s 900 --out replay_14d.json

# a full year at hourly steps (8760 cycles) on one core
PYTHONPATH=src python -m bench.replay --days 365 --step-s 3600 --out replay_year.json

# on several cores, with a live feed: same results, sooner
PYTHONPATH=src python -m bench.replay --days 365 --step-s 3600 --workers 24 \
    --live replay_live.jsonl --out replay_year.json
```

Options: `--days`, `--step-s`, `--out` (report: per-cycle invariants + window KPIs — cost plan
vs baseline, comfort Kh, fuse headroom, backup incidents), `--workers N` (at most 75 % of the CPUs),
`--live FILE.jsonl` (one line per cycle for the dashboard), `--outlook` (also run the hourly 7-day outlook), `--seed`,
`--scenario` (named price profile from `bench/data/days.json`) and `--thermal` (independent RC plant
trajectories with realized electric KPIs). Without the scenario flag, the canonical case's `scenario`
is used; an explicit flag takes precedence. Default room temperatures are fixed readings. Thermal mode
requires `--workers 1` and a positive 900-second multiple for `--step-s`; its report
contains `baseline`/`mpc` realized KPIs and keeps optimizer-horizon KPIs separately under
`plan_horizon_kpi`.

With several workers each process replays whole days and the days appear in chronological order. The
readings in the default mode do not depend on the plans, so one pass without the plan search finds the
engine state every day starts from; the feed, the plan and the report are therefore the same for any
number of workers. The price is that no day uses the previous day's plan as a first guess (nor the
previous outlook with `--outlook`), also with one worker.

### Live replay dashboard

Start the installed server and open the loopback URL it prints:

```bash
moprecont-replay --days 365 --step-s 3600 --seed 20261213 --workers 24 --data ./replay-runtime
```

The page follows the look and the words of the HeatMind dashboard (dark or light with the device) and
has seven tabs:

| tab | what it answers |
|---|---|
| Overview | what does it cost, how warm is it, is everything within its limits; home/away, eco/comfort/boost and a wanted temperature per room |
| Per room | temperature with and without MPC, the plan ahead, predicted against measured |
| Energy | cost, power by device, price, battery, weather, heat pump |
| 7 days | the ensemble outlook, profiles, battery trade-off and risks (needs `--outlook`) |
| Goals | every device setting; changes wait for Apply |
| Model | where the heat goes per room, prediction error, safety checks, control log |
| Experiments | BOPTEST runs and sweeps through a local `moprecont-mcp`, comparison and export |

Drag over the time strip to zoom all charts, or replay the history with the playback bar. Everything on the
page is a synthetic house: it reads no Home Assistant entities and sends no commands to one. The savings on
Overview and Energy are realized figures only with `--thermal` (two houses, with and without MPC); without it
they are plan figures and the page says so.

The server exposes the UI, the replay feed/report and a small control API:
`GET /api/status` (running/paused, active run settings, k of n cycles, report), `POST /api/pause` +
`/api/resume` (SIGSTOP/SIGCONT the replay — the simulated clock freezes), and
`POST /api/restart?days=D&step_s=S&seed=N&workers=W&outlook=B&thermal=B` (all parameters optional).
It also exposes `POST /api/stop` and `GET`/`POST /api/goals` (read/write the runtime `goals.json`,
picked up next cycle). Control actions require same-origin POST requests. Process-control events are appended to
`control.log` in the runtime directory; the server does not expose the source tree or package files.

### Standalone replay and MCP executables

One frozen replay app and one frozen MCP server per operating system contain the engine and synthetic
scenarios. Internal flags dispatch replay and BOPTEST workers inside the same binary, so nested processes
also work without a separate Python installation. The MCP build includes `fmpy`; BOPTEST still downloads
the pinned FMU on first use and retains its documented external runtime requirements such as `libgfortran`.

```bash
pip install -e ".[executables,bench]"
python tools/build_executable.py
python tools/build_executable.py --kind mcp
python tools/smoke_executable.py dist/executable/moprecont-replay
python -m tools.smoke_mcp_executable dist/executable/moprecont-mcp --replay dist/executable/moprecont-replay
# Windows: append .exe to both executable paths
```

The replay smoke runs three cycles with two workers and checks the UI, status and case APIs on loopback.
The MCP smoke starts without `PYTHONPATH`, checks authenticated initialization and the tool list, then runs
a replay through the frozen internal worker. With `--replay` it also starts the frozen UI against that MCP
server and verifies options plus a real run comparison without exposing the token. With
`MOPRECONT_BOPTEST=1` it also runs a short BOPTEST through the frozen MCP server; set
`MOPRECONT_BOPTEST_LIBDIR` when the FMU needs an external `libgfortran`.
`.github/workflows/executables.yml` builds and smoke-tests both apps on Ubuntu, Windows and macOS; every
MCP job includes the integrated frozen UI → frozen MCP check. Runtime cases, tokens, logs and reports
remain in the external data directory; both servers bind only to loopback. These artifacts are not a PyPI release.

### Regenerating the benchmark cards

```bash
PYTHONPATH=src python -m bench.cards boptest  --out docs/boptest_benchmark.png  results/*.json
PYTHONPATH=src python -m bench.cards battery --out docs/battery_benchmark.png   /tmp/battery_bench.json
```

Matplotlib only (no browser), so CI regenerates them on every release
(`.github/workflows/benchmark-cards.yml`).

## Citing

`CITATION.cff` is included, so GitHub's "Cite this repository" button works. 
DOI: https://doi.org/10.5281/zenodo.25056047

## Status

1.x (Production/Stable since 1.0.0): HeatMind pins an exact version. Minor versions add features;
the config keys stay backwards compatible.

MIT licensed. AI assistance in development is disclosed in the HeatMind repository.
