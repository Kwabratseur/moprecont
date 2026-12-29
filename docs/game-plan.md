# Plan: a game around the simulated house

HeatMind Lab gets a game that teaches how a house uses energy: eight chapters, from turning a thermostat yourself to
planning investments. It is built on the branch `game` and joins `main` when it plays well, not before.

**Principle:** the simulator stays as it is. The game stands around it, and the Diorama is the board you play on.

How each chapter is built, part by part, stands in [game-build.md](game-build.md).

## Rules for the design

1. **First by hand, then automatic.** You run the house yourself for four chapters. HeatMind is a reward, not the start.
2. **One new idea per mission**, said in one sentence, and one thing to do.
3. **Comfort is a condition, not a score.** Switching the heating off never wins.
4. **Locks only inside the game.** The other tabs of HeatMind Lab stay open for research.
5. **Never the real house.** The game cannot control Home Assistant. A copy of your own house is only read.
6. **No hurry.** Plan a day, let it run, look back, try again. Time stops when you want.
7. **Funny, always.** Grumbles the cat (Mopper in Dutch) lives in every house and finds it too warm, too cold, too dear, too dirty or
   too complicated. His jokes react to what really happens, and between them he gives the real tips. He never laughs at the player's ability, only at
   the situation, and he is proven wrong now and then.

## How a mission goes

1. **Assignment**: the residents say what they need; the goal and the three stars are shown.
2. **Plan**: set the day on the Diorama (rooms, battery, car: only what this chapter has).
3. **Run**: the days pass in the Diorama, at 100 to 6 seconds a day as you like; pause and change whenever you like.
   Below the house is one timeline: the clock, the weather measured and expected, and your plan on the same days. What the rooms will do is
   not shown: that is what the player finds out.
4. **Look back**: the coldest room with the moment that decided it, next to an ordinary thermostat and your attempt before, and the weather below.
5. **Again or on**: every attempt is kept; the best one counts.

**Stars.** One: comfortable to the end. Two: better than the ordinary thermostat by a clear margin. Three: close to
the best known result (in chapters 1 to 4 a good human plan, from chapter 5 on HeatMind).

**Fair counting.** What is left in the battery and the car counts, and the house must end as warm as it began. Otherwise
an empty battery or a cooled-down house would look like a saving.

## The Diorama as the board

The Diorama already has rooms you can click, a panel with controls, a timeline and eleven views. In the game:

- the panel shows the controls of this chapter and the goal; the header shows the assignment;
- **the views are the rewards**: they unlock one by one, when there is something to see in them;
- the moment that decided the day is marked on the timeline.

This needs one small addition to heatmind-dashboard: an entry through which a page around the Diorama chooses the views
and fills the panel. Without a game nothing changes there. It gets its own branch `game`, and this branch pins the app to it.

## The eight chapters

Numbers come from trial runs around the existing simulator: simple plans, two to four simulated days. They show that there is
something to win; the final limits follow from playing.

### 1. You are the thermostat
*House:* apartment from 1974, only heat, one fixed price. *Views:* House, Flat, Heat.

| Mission | Idea | Assignment |
|---|---|---|
| 1.1 Warm on time | A house reacts slowly | Warm at seven, without heating all night |
| 1.2 Nobody home | The longer it is cool the more you save, and the sooner you have to start again | Cool it at night and by day, unnoticed |
| 1.3 Cold snap | A heat pump has a limit | Keep everyone warm for four days |

*Measured, of the heating costs:* heating back on at 3:00 instead of 7:00 saves 4.9 % with one hour too cold, against 10.9 % with nineteen.
With the days off as well (1.2) the best night starts earlier, at 2:30, because the walls keep less heat; 7.2 %. In the cold snap even
"always at the wish" is too cold for 22 hours, and a lower night makes it 33: the lesson turns around. One degree warmer beforehand brings it to 17.

### 2. Electricity has a price
*House:* new house with floor heating, without battery and car. *Views:* + Time.

| Mission | Idea | Assignment |
|---|---|---|
| 2.1 Read the day | Prices change by the hour | Point out when to heat, then try it |
| 2.2 The house as a battery | A heavy floor keeps heat | Heat early, stay comfortable |
| 2.3 The expensive evening | A price peak | Get through a day from 0.26 to 1.09 euro per kWh |

*First tries, before the player could paint hours:* heating early saves 5 % on ordinary days and 9 % on the peak day with a few slightly cooler hours, and 3 % and 5 %
without any. In the apartment of chapter 1 the same plan gives 0 to 2 %. That is why this chapter needs the heavy house, and 2.2 shows both.

### 3. Sun and battery
*House:* terraced house from the eighties with panels and 5 kWh. *Views:* + Power, Battery.

| Mission | Idea | Assignment |
|---|---|---|
| 3.1 July | Use your own sun | Sell as little as possible |
| 3.2 January | Without sun a battery trades on price | Charge cheap, use when dear |
| 3.3 April | The season chooses the plan | Sun and price in one week |

*Tried:* own use wins in July (5.59 euro against 5.82 on price and 7.73 unused), price wins in January (35.72 against 38.26).

### 4. The car and the grid
*House:* semi-detached house with 10 kWh and a car. *Views:* + Energy.

| Mission | Idea | Assignment |
|---|---|---|
| 4.1 Full at eight | The car is the largest appliance | Ready on time, for little money |
| 4.2 The fuse | Everything at once does not fit | Stay below 3 x 25 A (17.25 kW) |
| 4.3 Quiet street | A low peak helps everybody | The lowest peak that still works |

*Tried:* the obvious plan (car and battery both at night) peaks at 17.6 kW and blows the fuse. Slow charging lowers the
peak from 12.8 to 7.1 kW for about the same money.

### 5. HeatMind joins
*House:* the same one; HeatMind steers, you choose the goals. *Views:* + Choices, Twin, Week.

| Mission | Idea | Assignment |
|---|---|---|
| 5.1 Your best day against HeatMind | A planner looks ahead | Play 4.1 again, then watch HeatMind do it |
| 5.2 What do you want? | A goal is a choice | Three families, three sets of goals |
| 5.3 Cold on the way, nobody home | A planner needs to know what you know | Weekend away with a cold snap |

*Speed:* HeatMind plans a simulated day in 42 to 74 seconds on one core here. A mission is at most two or three days, and
the planning is what you watch. Results to compare with are calculated beforehand.

### 6. On call
*House:* the semi-detached one, yours from now on; things break. *Views:* + Learning.

| Mission | Idea | Assignment |
|---|---|---|
| 6.1 Radio silence | A missing sensor is easy to find, but is it urgent? | Three things go wrong: what can you do yourself, what can wait? |
| 6.2 The thermostat that lies | A drifting sensor looks healthy | A liar, a shut radiator and a lamp: find them, then make one call |
| 6.3 Saturday night | Costs of a repair against costs of waiting | Five cases in one evening, money for one visit |

*Tried:* HeatMind keeps running through each fault. It reports a missing sensor at once and sees a drift of
2 degrees after about 3 hours. A stuck one lowers its trust in the model right away and shows as a prediction error after
about 8 hours: enough signs for a real search. In the simulator a drifting thermostat does not make the room
colder, so the game shifts its setpoint; with that the room is 2 degrees colder, as in a real house.

### 7. What to buy first?
*House:* the terraced house, four seasons, a budget. *New:* a shop, and CO2.

| Mission | Idea | Assignment |
|---|---|---|
| 7.1 The first purchase | The best buy depends on the house | One purchase, one year |
| 7.2 Not only money | Cheap is not always clean | The least CO2 within the budget |
| 7.3 Ten years | Order matters | Buy, save, buy again |

*Tried before building (what was built is in game-build.md), per year, from eight days:* better insulation saves about 430 euro, 4 kWp more panels 480, a battery twice as large
20. Using the *same* small battery smartly saves 140, more than doubling it.

*CO2, seen in hourly values of Electricity Maps for the Netherlands:* in July power is three to six times cleaner in the
afternoon than at night. In December the day matters more than the hour, because of the wind. Cheap is not always clean: on
21 December 2026 power was cheapest around four at night, just when it was dirtiest (about 500 g per kWh).

A season is two typical days. With HeatMind steering, four seasons side by side take about two minutes on four cores.

### 8. Your own house
*House:* the one from the tab House, or a copy of your real one. *Views:* all of them.

| Mission | Idea | Assignment |
|---|---|---|
| 8.1 Know your house | Every house has its own best first step | Which chapter helps yours the most? |
| 8.2 This week | Compare with others | A new week every week, the same for everybody, also without internet |
| 8.3 Free play | Ask your own question | Choose house, weather and faults |

At the end the game points to What if and Research, where the real questions are answered. Sharing goes with the file that
exists already: without room names. No online ranking.

## How it is built

| Part | What |
|---|---|
| `bench/game.py` | The simulated house with a player: subclasses of `LocalHouse` and `House`, as What if already does. Player, faults, meters |
| `bench/data/missions.json` | Every mission as data: house, weather, prices, controls, goals, faults, texts in Dutch and English |
| `bench/data/game_best.json` | Results of the thermostat, the best human plan and HeatMind, made by one command |
| `bench/game.html` | The tab: map of chapters, assignment, look back; the Diorama inside |
| `bench/game_ui.py` | Runs the game house next to the ordinary one, keeps progress in the data folder |

While you play by hand, HeatMind only measures along. A simulated day then costs about two seconds, and the Diorama
shows the right temperatures; tried.

**Missing and to be added in the game layer:** choosing per part of the day, faults and repairs, peak and export as a score, purchase
prices with a source and a date, CO2 per hour.

## Guards

- **A fence.** The branch fails its checks when `src/`, the simulated house, the replay or the BOPTEST files differ from `main`. If the
  simulator really needs something, it goes to `main` first, on its own, with its own tests.
- **Every mission is proven winnable.** Scripted players run in the tests: the good plan gets three stars, the obvious mistake at most
  one, switching off none. Limits keep a margin, so that they hold on every computer.
- **Everything explained.** The test that walks through all fields covers the game as well, in both languages.
- **Results are remade** when the controller changes; the test says when they are old.

## Deployment

Everything before step 7 stays on the branch: no release on PyPI, nothing in Home Assistant, no pull request.

| Step | What | Ready when |
|---|---|---|
| 0 | Branch, fence, player and test app | An empty game tab starts from an installed test app |
| 1 | Chapter 1, the cat, stars, progress, look back | **Go or stop: is it fun?** |
| 2 | Chapters 2 and 3 | Played through |
| 3 | Chapter 4 | Played through |
| 4 | Chapters 5 and 6 | Played through, results of HeatMind included |
| 5 | Chapter 7 | Purchase prices and CO2 have a source |
| 6 | Chapter 8, map, end | A new player gets from 1 to 8 |
| 7 | Joining `main` | See below |

Playing decides the pace, not building.

**Test app.** From step 0 on, every push that touches the app builds packages for Linux, Windows and macOS. They are called
"HeatMind Lab Game (test)" and have their own data folder, so they can stand next to the ordinary app.

**Playing after each step.** The owner and preferably two others, without explanation beforehand. Three questions: where did you get stuck, what
did you learn, do you want to go on? Stuck in the same place twice means the mission changes, not the text around it.

**Staying in step.** After each release of `main` it is merged into `game`. History is not rewritten.

**Joining `main`:** one pull request, when
- all missions can be played in both languages, and new players finish chapter 1 without help;
- the fence, all tests and both gates (BOPTEST, battery) are green;
- the app starts as fast as before and the ordinary tabs are unchanged;
- the owner says yes.

Then the usual order: heatmind-dashboard, moprecont, HeatMind.

## Not settled yet

| Question | Proposal |
|---|---|
| Is it fun? | Unknown until chapter 1 is played; that is why there is a stop after step 1 |
| CO2 per hour | [Electricity Maps](https://app.electricitymaps.com) has the right values, hour by hour. Its terms for passing data on must be read first; without a clear yes the app does not contain them. Second choice: hourly production by source under CC BY 4.0 (Energy-Charts), with a factor per source; whether that covers the Netherlands is still to be checked. Otherwise a small typical profile, marked as an example |
| CO2 of your own house (chapter 8) | Read the Electricity Maps sensor of your own Home Assistant, if there is one. Those values stay on your computer |
| Slow computers | Measure HeatMind in the test app in step 0; if needed, missions of chapter 5 and 6 get one day less |
| For whom | Everybody from about 14 with a house, no prior knowledge |

## Left out on purpose

Online rankings, playing against the clock, control of a real house, new physics, and BOPTEST inside the game.
