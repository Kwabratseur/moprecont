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

## Looking back and KatAI (built, holds for every chapter)

1. After an attempt the player moves through the days in the house itself: drag the time line, play the days again, or go to a moment that
   matters (coldest, dearest hour, heating back on). Everything left and right of the line is measured: `GameHouse.review()` puts the lived
   quarters in the file the Diorama reads (`review.json`), one per two days.
2. "KatAI" is Grumbles going over the quarters: a rule per kind of mistake in `cat.ai` of `missions.json`, first match wins. No language model.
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

## Chapter 3: sun and battery

1. `Meter` already takes a battery command: the player chooses a rule per part of the day (own use, charge, sell, wait), four parts.
2. Score in total costs, with the battery content counted (`kept`), and `sold_kwh` for 3.1.
3. The ordinary house next to it keeps its battery on own use, as in the Twin. Seasons through `month`.
4. Views: Power, Battery. *Cat:* lies on the inverter and claims the sun.

## Chapter 4: the car and the grid

1. Car: from, until and how fast. Ready at seven is a condition, measured at the moment it leaves.
2. New in the score: highest quarter from the grid in kW, and the fuse (3 x 25 A = 17.25 kW). Above it the lights go out: the attempt stops there, with the cat in the dark.
3. View: Energy. *Cat:* two eyes in a black house.

## Chapter 5: HeatMind joins

1. The worker lets HeatMind plan for real (no measuring along only); the player sets goals with the existing controls.
2. Results of HeatMind for the missions before it in `bench/data/game_best.json`, made by one command, remade when the controller changes.
3. 5.2: three families with their own limits on the same house. 5.3: absence and a cold snap.
4. Measure on slow computers first: one simulated day costs 42 to 74 seconds here. Views: Choices, Twin, Week.
   *Cat:* jealous of somebody who looks ahead and does not need petting.

## Chapter 6: on call

1. Faults in `GameHouse`: missing, stuck and drifting sensors by changing what the engine reads (tried: works); a drifting thermostat also shifts its room.
2. Pointing at a sensor in the Diorama, repairing it for money, and a clock: waiting costs comfort.
3. View: Learning. *Cat:* it was not him. In 6.3 it was partly him.

## Chapter 7: what to buy first?

1. A year out of eight typical days, four seasons side by side, with `changed_house` of What if. The shop has prices with source and date.
2. CO2 per hour, when a source allows it (see the plan); the score gets kg CO2 and money together, never added up.
3. 7.3: ten years with a budget per year. *Cat:* the budget has a line for tuna.

## Chapter 8: your own house

1. The house of the tab House, or the copy of the real one that What if already makes. Reading only.
2. The five earlier ideas are tried on it; the largest gain is the advice of 8.1. Week challenge from a number in the date, without internet.
3. Free play: house, month, weather, faults. At the end the way to What if and Research.
   *Cat:* moves in with you.

## Along the way

- After chapter 2: sound? Only when somebody misses it.
- After every chapter: a push builds the test app "HeatMind Lab Game" for Linux, Windows and macOS.
- After every release of `main`: merge it into `game`, run the players again.
