# Roadmap of the research UI

What HeatMind Lab (the app) and its research page get, in the order they are built. Every step is released on its own.

| Step | What | Status |
|---|---|---|
| 0 | Your own house, or another one | in 1.21.0 |
| 1 | One library for all tests | in 1.22.0 |
| 2 | Your real house as the starting point | in 1.23.0 |
| 3 | More at the same time | queue and variants in 1.23.0, the rest is next |

## Step 0: your own house, or another one

- Connected to Home Assistant, the pages show that house: all its rooms, also those without a thermostat or a sensor.
- A **House** page: choose a standard house, change rooms, building and equipment, or copy your own house from HeatMind.
- Everything that is simulated follows the chosen house: Diorama, Control, Twin and new replays. BOPTEST buildings
  are fixed models and stay as they are.

## Step 1: one library for all tests

- **One list** for BOPTEST tests, replays and periods of the twin, each with a name, a note, its settings and the
  version that made it. Nothing disappears because a new run starts.
- **Manage**: search, filter, select several, rename, duplicate with one change, run again, delete through a trash.
- **Compare**: "Add to comparison" on every run fills a basket that stays. The comparison lays the curves over each
  other, lists what differs in the settings, gives a verdict on cost, energy and comfort, and warns when two runs
  cannot be compared fairly.
- **Feedback**: a bar on every page with what is running, how far it is and how long it still takes, and a
  notification when it is done or failed, with the reason.
- **Origin**: every page says what you are looking at, each with its own colour: **live** (the real house, with the
  age of the data), **simulation** (with the simulated time) or **saved test**.

## Step 2: your real house as the starting point

- **What if, from now on**: copy the state of the real house and continue it with another profile, a larger battery or
  another contract.
- **What if, looking back**: replay the last 48 hours with other settings; further back with an access token, from the
  history of Home Assistant.
- **How far to trust it**: first replay the real past and say how many degrees the copy is off.
- **A test with battery and car**: a replay does not steer the battery, only the twin does. A what-if therefore becomes
  a twin with a fixed number of days, at full speed, that ends up in the library by itself.
- An exact copy needs HeatMind to publish its complete learned model: a small addition there.
- The app only ever reads from Home Assistant. BOPTEST buildings cannot start from a real house.

## Step 3: more at the same time

- A queue of runs: there for What if; BOPTEST tests and replays still run one at a time.
- Variants: three battery sizes times three profiles, in one table. Done, on the page What if.
- Two versions of the controller next to each other.
- Share or export a run without room names.

## Agreements

- Every release of moprecont is followed by HeatMind (the version it installs) and, where needed, by
  heatmind-dashboard (the pages) and the pinned pages in the app, so that the three stay in step.
- What is copied from a real house stays on that computer. An export leaves out names.
- Official BOPTEST results are never tuned for: they are reported as they come out.

Related: [calibration, PV and health panels](https://github.com/Kwabratseur/moprecont/issues/121) and
[control parity with Home Assistant](https://github.com/Kwabratseur/moprecont/issues/122).
