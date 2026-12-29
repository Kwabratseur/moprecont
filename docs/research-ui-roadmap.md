# Roadmap of the research UI

What HeatMind Lab (the app) and its research page get, in the order they are built. Every step is released on its own.

| Step | What | Status |
|---|---|---|
| 0 | Your own house, or another one | in 1.21.0 |
| 1 | One library for all tests | in 1.22.0 |
| 2 | Your real house as the starting point | in 1.23.0 |
| 3 | More at the same time | in 1.24.0 |
| 4 | A guide, with examples that start with one click | in 1.25.0 |
| 5 | Settings, and an AI assistant that works along | in 1.25.0 |
| 6 | HeatMind's own pages and controls everywhere, also for the real house | in 1.27.0 |
| 7 | Devices that answer, in every season | in 1.28.0 |
| 8 | The same devices in the simulated house of the app | in 1.29.0 |
| 9 | Every field explains itself | in 1.31.0 |
| 10 | Tabs from another package; the first is [a game](https://github.com/Kwabratseur/heatmind-game) around the simulated house | in 1.33.0 |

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
- Copying and watching never change anything in Home Assistant. BOPTEST buildings cannot start from a real house.

## Step 3: more at the same time

- A queue of runs: What if runs as many at once as there are cores; BOPTEST tests and replays wait for their turn and
  start by themselves. One button puts a scenario in the queue for every BOPTEST building.
- Variants: three battery sizes times three profiles, in one table, on the page What if.
- Two versions of the controller next to each other: any release from 1.20.0 on, or one of your own
  (`<data>/engines/<name>/moprecont`), plans for the same simulated house.
- Share a test, a comparison or a what-if group as one file. Rooms are numbered, the house has no name, and your note,
  the log and what the sensors measured stay at home. A file with a name still in it is refused. Somebody else opens it
  in their library, compares it and runs it again.

## Step 4: a guide, with examples

- A tour along every tab that points at the real controls, offered once and always behind the button **Guide**.
- Questions people really have (battery, contract, panels or insulation, a degree lower, profile, version of the
  controller) as examples. One click fills in the page What if and starts it on your own house, or on the house in the app.
- Three short cards tell how the question was asked and how to read the answer.
- The tours of Diorama and Control are the same ones as in Home Assistant: they come with heatmind-dashboard.

## Step 5: settings, and an AI assistant that works along

- A tab **Settings**: Home Assistant with its address and access token, AI assistants, and the program itself (language,
  how many houses at the same time, where the data is).
- The MCP server of the app can be opened for an AI assistant, with its own key, only reading or also starting tests,
  and only from this computer or also from the home network. Off until it is switched on.
- Tools to look at the house and to ask What if, so that an assistant answers a question the way the page does.
- `moprecont-app --mcp` for programs that start their own servers, such as the Claude app.

## Step 6: HeatMind's own pages and controls everywhere

- **A replay opens in HeatMind's own pages**, for up to 40 moments: predicted against measured, the fits, the model with its
  resistances, health, the energy flows and the Diorama. They are the pages of Home Assistant, not a copy of them.
- **All controls** of HeatMind in a replay, from one table with names, limits and defaults, with what you changed marked
  and what the engine really used read back. Plus a time programme per room and a heating curve.
- **HeatMind learns**: in the simulated house every night, in a replay when you ask for it, only from what the sensors
  measured. Fit now, back to the previous model, the learning mode and being away work in the simulated house.
- **Control the real house** from the app: off by default, only with an access token, only HeatMind's own controls and
  actions, with every change read back and listed. Not for AI assistants.

## Step 7: devices that answer

- In a real comparison, hot water, ventilation, cooling and blinds do what HeatMind asks of them: a tank that is emptied by
  showers, air that gets fresher, floors that cool and can drip, a room that stays cool behind a blind. The house without
  HeatMind has the same devices with a simple control, and one table shows what they did in both.
- **Every season**: a run begins in the month you choose, with a cold snap or a heatwave if you like. The library copies a
  test to another month, and says so when the weather or the devices of two tests differ.

## Step 8: the same devices in the simulated house of the app

- The house that Diorama, Control and Twin show can have a hot water tank, a fan, cooling and blinds as well: ticks on
  the page House. Its own controls for them appear in Diorama and Control, and Twin has one table with what they did
  with and without HeatMind. A replay in that house has the same devices switched on.
- **Another month**: the house begins in the month you choose, or in a July with a heatwave or a February with a cold
  snap, two days after its start. The same choice is there in What if and when a kept period is run again.

## Step 9: every field explains itself

- Behind Guide: *Explain every field*. Point at anything on any tab, in Dutch or English, and read what it is, what it
  changes and what a good value is. The controls that Research shares with Home Assistant have the same explanation as there.
- A word typed there finds a setting on any tab and opens it.
- The explanations are in `bench/help.js`. `tests/test_explain_lab.py` walks through the whole app and fails when a field,
  button or label has none, so a new field needs an explanation too.

## Agreements

- Every release of moprecont is followed by HeatMind (the version it installs) and, where needed, by
  heatmind-dashboard (the pages) and the pinned pages in the app, so that the three stay in step.
- What is copied from a real house stays on that computer. An export leaves out names.
- Official BOPTEST results are never tuned for: they are reported as they come out.

Related: [calibration, PV and health panels](https://github.com/Kwabratseur/moprecont/issues/121) and
[control parity with Home Assistant](https://github.com/Kwabratseur/moprecont/issues/122).
