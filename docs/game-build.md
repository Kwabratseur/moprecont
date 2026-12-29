# Building the game, chapter by chapter

The order of work for [the game](game-plan.md). Everything happens on the branch `game`; the simulator is behind a fence
(`tools/game_fence.py`). A chapter is done when its missions have scripted players that prove it (three stars for the good plan, no more than
one for the obvious mistake), when every field explains itself in both languages, and when somebody has played it.

## What stands (step 0 and chapter 1)

| Part | What it does |
|---|---|
| `bench/game.py` | `GameHouse`: a `LocalHouse` in which the values of the player become the setpoints. Score, stars, hints, the worker of the tab |
| `bench/data/missions.json` | Chapters, missions, limits, hints and every joke of the cat, in two languages |
| `bench/game_ui.py` | Starts the worker, keeps the progress (`game.json` in the data folder), opens missions and views |
| `bench/game.html` | Map, panel in the Diorama, look back, the cat |
| heatmind-dashboard, branch `game` | `window.HM_BOARD`: a page around the Diorama chooses the views and fills the panel |
| `tests/test_game.py` | Every mission can be won, not by accident; a watched and an unwatched attempt give the same result |

**The recipe for a mission:** measure first (`python -m bench.game --try 1.1 night_to=3`), pick limits with room on both sides, write the texts,
add the players, then play it. When two missions have the same answer, one of them changes: that happened to 1.2.

## Looking back and the verdict of Grumbles (built, holds for every chapter)

1. After an attempt the player moves through the days in the house itself: drag the time line, play the days again, or go to a moment that
   matters (coldest, dearest hour, heating back on). Everything left and right of the line is measured: `GameHouse.review()` puts the lived
   quarters in the file the Diorama reads (`review.json`), one per two days.
2. Grumbles goes over the quarters: a rule per kind of mistake in `cat.ai` of `missions.json`, first match wins. No language model.
   The sums are right, the tone is his. A new chapter adds its own rules and moments (`cat.spots`).
3. He compares with the attempt before, and has something to say about pausing, the pace and doing nothing.

## Chapter 2: electricity has a price (built)

1. The player paints the 24 hours of the day on bars of its price: warmer, cooler or as usual (`hours`). From 2.2 on also by how many degrees
   (`early_k`, `late_k`). The new house, without its panels, battery and car: those come in chapter 3.
2. Three real kinds of day: cheap at noon (2.1), dear in the afternoon (2.2) and a price peak (2.3). The best plan differs each time.
3. The look back adds what every hour cost, and in 2.2 what the same plan does in the apartment of chapter 1.
4. *Measured:* good plans save 9.5 %, 7 % and 35 % with 0.5, 0 and 3 hours too cold in two days; extra heat in the evening of the peak day costs
   21 % more. In the apartment the good plan of 2.2 saves 1.5 % and gives 9 hours of cold.
5. *Fair counting:* heat left over at the end is worth the price of the cheapest hours. At the average price, filling the floor in the last cheap
   hours won the peak day.
6. View: Time. *Cat:* finds a price per hour an insult, and sleeps on the warm floor when it works.

## Chapter 3: sun and battery (built)

1. The player gives the battery one order in each of four parts of the day (own use, charge, sell, wait): `Store`, a `Meter` with a rule.
2. The score is in euros of the whole bill (`saved_eur`) against the same house *without* a battery: next to a battery on own use, the best plan
   of July would win nothing. More or less in the battery at the end counts as heat does: a shortage at the average price, a surplus at the cheapest.
3. *Measured*, all 256 plans: July 3.1 own use €1.97 (night charging €0.59). January 3.2 charge, use, charge, use €2.28, the next best €1.26, own
   use −€0.07. April 3.3 battery alone €5.21, with warm floors in the afternoon €7.60, own use €1.79.
4. The board shows ahead what the battery will hold with these orders and this sun, and afterwards what it did. What it earns is not told.
5. Views: Power, Battery. *Cat:* lies on the inverter and claims the sun.

## Chapter 4: the car and the grid (built)

The other house is that of the neighbours: the same house, whose car charges at full power the moment it comes home. The car
leaves every day at 8:00 and is back at 18:00, 30 kWh emptier. The player says from when and how fast it charges.

| Mission | House | Three stars | Good plan | Measured |
|---|---|---|---|---|
| 4.1 Full at eight | new-build without battery, January | full, 8 euros cheaper | from 0:00 at 7 kW | 8.74 euros, peak 8.1 kW |
| 4.2 The fuse | semi-detached with battery, January | full, 12 euros cheaper | the same, battery charges at night and at midday | 12.45 euros, peak 13.7 kW |
| 4.3 Quiet street | new-build with battery, November | full, 9.50 euros cheaper, at most 6 kW | from 0:00 at 4 kW, battery on own use | 10.06 euros, peak 5.1 kW (neighbours 12.3) |

1. *Full* is 90 %, measured when the car leaves. What it misses on the road is bought at the average price; otherwise an empty
   car would make a cheap bill.
2. *The fuse* is that of the house: 3 x 25 A = 17.25 kW, per quarter. In 4.2 the plan that is best on paper (car at 11 kW and
   battery, both at midnight) asks 17.6 kW. The attempt ends at that hour with no stars, and the board shows a black house with
   two eyes for four seconds before the result comes.
3. *New in the panel:* the hours in which the car charges, under the prices and in the time line, and the highest peak so far. *New
   in the result:* power from the grid per quarter, next to the neighbours and below the line of the fuse.
4. *View:* Energy. It needs to know where the heat of every room comes from; `GameHouse` lets the engine work that out again, which
   it skips when it does not search for a plan. It is kept per quarter, so looking back shows what it was then.

## Chapter 5: HeatMind joins (built)

| Mission | House | Three stars | Plan that wins | Result |
|---|---|---|---|---|
| 5.1 Hand over the keys | that of 4.2, the same days, with dishwasher, washing, dryer and hot water by hand | car full, household in order, 25.20 euros cheaper | HeatMind for battery and car (90 %), dishes 2:00, washing 11:00, dryer 13:00, hot water 4:00 | 25.62 euros (hot water in the middle of the day 24.61; machines in the evening 18.28) |
| 5.2 What do you want, anyway? | semi-detached without car and battery, January; dishes and washing on a timer | all three guests satisfied | Comfort, Cheap, Balance; hot water 5:00, 1:30, 16:00 | 3 of 3 |
| 5.3 Cold on the way, nobody home | the same, cold spell, away from hour 8 to 64; at hour 44 they call: home at 56 | at most 0.9° too cold, 2.80 euros cheaper | warm again after 46 hours, after the call after 40 | 2.95 euros, 0.68° (ignoring the call: 1.37° too cold; back after 30 hours: 2.52 euros) |

1. *HeatMind plans for real* (`"smart": true`), every half hour; in the quarters in between it carries out its plan. The player
   only sets what a person sets in HeatMind (`AIMS`): profile, battery, car, and how long everybody is away. The look at the week
   ahead comes every six hours instead of every hour. A simulated day costs about 35 seconds on the build machine, so the pace in
   the panel reads "at least".
2. *Next door* the thermostat stays at the wish, also when nobody is home, and the car charges when it comes home. HeatMind's own
   night and away settings would otherwise lower the neighbours too.
3. *5.1* sets the result next to the player's own best of 4.2. HeatMind charges the car exactly as far as it is told: at 70 %
   the car is short on the road.
4. *5.2* has `guests`: every day other people with their own limits (`coldest_min`, `saved_eur_min`), judged when the day is over;
   the score has `happy`. A day that is over is fixed.
5. *5.3*: with "I am away" HeatMind starts to warm up at the moment that was named, not before it. In a heavy house the player has
   to name it about ten hours early. Heating before the return is an improvement for HeatMind itself, not for the game.
6. *Machines* (`chores`): what HeatMind does not start. `spread()` gives the kWh of a run (hot water loses `loss` per hour that it
   waits), `start_of()` the hour: a slider `run_<id>` (`run_<id>_<day>`), or `"auto"` in `fixed` for a timer that takes the cheapest
   hours and does not look at the group. More than `group_kw` together trips the group: the attempt is over. `between`, `after` and
   the `water_by` of a guest are the rules of the household, counted in `late` and `wait_h`. The simulator does not know the
   machines: the `Meter` of the game adds them to the bill, HeatMind sees them on the grid sensor, and car and battery make way for
   them within the main fuse. 5.1 all by hand, 5.2 a timer for dishes and washing, 5.3 nothing left but the plan itself.
7. *The telephone* (`surprise`): the game stops at hour `at`, and they are home at `back`. HeatMind hears that only from the player.
8. *Results vary by some dimes*: every change makes HeatMind plan again. Keep the limits at least 0.15 euros from the players.
9. *Kept results*: `python -m bench.game --record [mission ...]` plays these missions with all players and writes
   `bench/data/game_best.json`; that takes about ten minutes on three processors. The tests read it, and play one day for real to see whether
   HeatMind still steers the same way.
10. *Time line:* whether the house heats more or less than the neighbours, with below it what battery and car did.
   Views: Choices, Twin, Week. *Cat:* jealous of somebody who looks ahead and does not need petting.

**Which clock.** A mission starts at midnight of the computer it runs on, while the sun of the simulator follows UTC. The results and
the tests use Dutch time (`game.ZONE`). On UTC they differ by some dimes and all three stars stay within reach; far from Europe the sun
rises at an odd hour, which is to be solved in the simulator before the game goes to players there.

**The window of the board** (all chapters, asked by the player of chapter 4): Flat, Time, Power and the other views show the mission
from its first hour to its last, instead of 12 hours back and 36 ahead. What was lived grows from left to right; price, weather, sun,
household, car and battery are there to the end, and the heat pump as on the day before until it is known. `GameHouse.whole()` makes it,
as `window` in mpc.json; the Diorama reads its length once and lets *now* move through it. Looking back is one picture of all days.

## Chapter 6: on call (built)

| Mission | What breaks | Three stars | What wins | Result |
|---|---|---|---|---|
| 6.1 Radio silence | the sensor outside at 7:00, an empty battery from 9:00 (blinks, then silent), a window open from 15:00 | all solved, 5 h too cold, 48 euros | battery and window yourself, outside tomorrow | 2 to 4.25 h; mechanic for everything: 24 h, 240 euros |
| 6.2 The thermostat that lies | a thermostat reads up to 2.5 degrees too high from 8:00, a radiator stays shut from 10:00, a lamp heats a thermostat from 17:00 | all solved, 12 h, 130 euros | cat to the liar, both rooms in one visit, move the lamp | 9.25 to 10.5 h; guessing: 31 h |
| 6.3 Saturday night | the cat on a thermostat 15:00, outside silent 16:00, window 17:00, battery 18:00, radiator 20:00 | all solved, 14.5 h, 128 euros | cat away, window and battery yourself, one visit on Sunday morning | 10.75 to 13.25 h; mechanic for the cat: 24 h |

1. *Faults* are data (`faults`: what, kind, from, k, grow_h, cat). `GameHouse.tell()` makes what every sensor says; the engine and the board get
   that, the simulator keeps the truth. A thermostat that reads too high shuts its valve that much too early; a silent one shuts it.
   Next door nothing breaks. With a list in `what` another room breaks in every attempt; the tests win each of them.
2. *Calls* (`GameHouse.call_for`): the cat walks to a room for nothing in an hour and tells what he feels; a mechanic costs money,
   also when nothing was broken. `calls` in a mission is how the players of the tests do it.
3. *The game stops* when a sensor goes silent, when somebody gets cold and when somebody arrives. People complain about a floor, not a room.
4. HeatMind only measures here. The house runs on its ordinary thermostats, so a fault does the same in every attempt and the tests play it all.
5. View: Learning. It gave the liar away in one of the three rooms tried, so the text promises no more than "very rarely".
6. While you play, the board shows what the sensors say; looking back shows the truth. For a silent room it shows what HeatMind expects.

## Chapter 7: what to buy first?

*Built.* All of it is in `bench/game_shop.py`, a small layer on top of `GameHouse`; the page has its own panel and result for it.

1. A year is eight typical days, two in each of four seasons, played by the ordinary house with an ordinary thermostat. A purchase changes
   the house (`equip`), so what it saves depends on the house and on what is already there. No saving is written down anywhere.
2. The neighbours are the same house without purchases: the year before the first one. A season that was played before is kept (`KEPT`),
   because the same house in the same weather gives the same year. A new season takes about two seconds.
3. The prices are data of the mission, with source and date, and the page shows both. They are examples for the Netherlands without subsidies.
4. CO2 per hour is an example drawn by hand (`CO2`), close to what Electricity Maps tells of 2025. Their hourly numbers may not be copied.
   What is sold spares somebody else the same power at that hour. Money and kg stand side by side and are never added up.
5. 7.1: €6000, one year. A battery without panels does nothing. 7.2: €10,000, least CO2; the battery and the glass save the same money, the
   glass saves more CO2. 7.3: ten years with €1000 a year. What pays back fastest goes first, because it pays for the rest.
6. In 7.3 things break (idea of the user): the heat pump in year 4, the inverter in year 7 for who has panels. Pay, borrow at 8%, or live with
   it. A house with walls and glass hardly gets cold on 2 kW, which is a second way to two stars. The cat hears it two years ahead and tells it for tuna.
7. The end counts money and what purchases are still worth, less what the neighbours have in their sock. Every plan of 7.3 was tried with a table
   of all combinations: about one in sixteen plans that stay warm gets three stars.

**Second version, a detective story** (the first was found a bit dull). Seven culprits, each with its own trail in the line of its sensor: gone at
once (broken), gaps (empty battery), a fast fall (window), a steady fall (radiator), a jump in the evening (lamp), and none at all (the liar and the
cat). Tapping a room shows that line. Residents make a statement about their floor, not the room (free, every four hours, not at night). Battery,
window and lamp are done by hand: half an hour, one at a time, awake. A second room in the same visit of the mechanic costs less, so it pays to
collect evidence first. A floor complains again when it had been warm in between.

## Chapter 8: your own house (built)

`bench/game_home.py`. The house is the one of the tab House, or the example house when nobody chose one. A house made there from Home Assistant is
an ordinary description too. The game only reads it.

| Mission | What it does | Three stars | Measured |
|---|---|---|---|
| 8.1 Know your house | six or seven ideas on the same two days; two may be tried, three are bet on, in order. Every attempt another season | the best on top, and the right three | with a car: charging after midnight, about 2 to 2.5 euros a day; the apartment: panels, 0.8 to 1.3; charging the battery from the grid earns 1.4 in January and costs 0.7 in April |
| 8.2 This week | house, month, weather and twist from the number of the week, without internet; the same everywhere | 98% of what the cat saved, no colder | the cat needs 5 to 9 attempts |
| 8.3 Free play | house, month, weather and twists of the player | the same | the same |

- **Limits without weighing beforehand.** Nobody can test a mission in a house that we do not know. So Grumbles plays it first with a handful of simple
  plans (hours, car, battery), and what he reaches are the stars: every mission can be won. When nothing can be saved, the limit is not spoiling it.
- **Twists:** everybody at the office, a dear evening, a stormy night with nearly free power, half a heat pump, and something that breaks (chapter 6,
  in a random room, together with the plan of the day).
- **Veto:** an idea that makes the house more than 5 hours too cold counts for nothing.
- **Sharing:** one line to copy, with the week, the stars and the result. Nothing about the house, nothing is sent.
- A new week is a new result; the stars on the map stay.
- *Left out:* the CO2 sensor of the player's own Home Assistant. It waits for somebody who misses it.

## Along the way

- After chapter 2: sound? Only when somebody misses it.
- After every chapter: a push builds the test app "HeatMind Lab Game" for Linux, Windows and macOS.
- After every release of `main`: merge it into `game`, run the players again.
