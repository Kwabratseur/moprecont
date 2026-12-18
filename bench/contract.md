# Unified visualisatie-datacontract — v1 (vastgepind)

Status: **v1 is vastgepind** voor increment 1 van het unified visualisatie-kader. Beide agents
(de data-adapters en de UI) gebruiken exact dit formaat. Wijzigingen aan het formaat alleen als
een nieuwe versie (v1.1, v2, …) in dit bestand, zodat beide kanten synchroon blijven.
Vastgelegd samen met de BOPTEST-adapter `bench/boptest_to_contract.py` en voorbeelden in
`bench/out/`. Increment 2a voegt de replay-adapter `bench/replay_to_contract.py` toe plus een
sectie "Optionele velden" (een uitbreidingsrecht binnen v1: kernvelden en `base`/`mpc` blijven
verplicht zoals vastgepind, extra series-velden zijn toegestaan en door de UI te negeren).

## Formaat

JSONL (UTF-8, één JSON-object per regel):

- **Regel 1 is meta:**

  ```json
  {"meta": {"case": "<naam>", "source": "<boptest|replay>", "step_s": 3600, "zones": ["<zone>", ...]}}
  ```

- **Elke volgende regel is één tijdstap:**

  ```json
  {"t": <seconden sinds start>, "base": <series>, "mpc": <series>}
  ```

  waarbij

  ```json
  <series> = {"T": {"<zone>": <°C>}, "P": <elektrisch W>, "q": <thermisch W>,
              "sp": {"<zone>": <°C setpoint>}, "sup": <°C aanvoer>, "price": <EUR/kWh>,
              "stored_j": <J opgeslagen warmte aan horizon-einde>,
              "cost_cum": <EUR cumulatief sinds start>}
  ```

## Regels

1. **Eén tijdas.** `t` is seconden sinds de start van de run; `base` en `mpc` op dezelfde regel
   delen exact hetzelfde tijdstip.
2. **Ontbrekende velden mogen weggelaten worden** — ook een hele `base`- of `mpc`-series als die
   bron dat tijdstip niet heeft.
3. **Temperaturen altijd in °C** — ook `sp` en `sup`. Wie uit Kelvin komt, rekent om in de
   adapter (en documenteert dat).
4. Eenheden: `P` elektrisch W, `q` thermisch W, `price` EUR/kWh, `stored_j` J, `cost_cum` EUR.
5. `stored_j` is per definitie alleen aanwezig in de `mpc`-series (opgeslagen warmte aan
   horizon-einde van de MPC).
6. **Optionele velden** (zie de gelijknamige sectie hieronder): een series mag naast de
   kernvelden extra velden bevatten. De UI moet onbekende velden negeren; `base`/`mpc` en de
   kernvelden blijven verplicht zoals boven beschreven (weglaten mag nog steeds volgens regel 2).

## Optionele velden (v1-uitbreiding, increment 2a)

Naast de kernvelden uit "Formaat" mag een series extra velden bevatten; de UI negeert
onbekende velden. Vastgelegd voor de replay-bron (`source: "replay"`, adapter
`bench/replay_to_contract.py`):

| veld | series | eenheid | betekenis / bron in de live-feed |
|---|---|---|---|
| `t_out` | base + mpc | °C | buitentemperatuur (`rec.t_out`) |
| `solar_w` | base + mpc | W | PV-vermogen (`rec.solar`) |
| `ev_w` | base + mpc | W | EV-laadvermogen (`rec.ev_w`) |
| `hp_el_w` | base + mpc | W | elektrisch warmtepompvermogen: mpc ← `rec.hp_el_w` (plan), base ← `rec.hp_base_w` (baseline-plan) |
| `hp_meas_w` | mpc | W | gemeten HP-vermogen van de synthetische plant (`rec.hp_meas_w`) |
| `cop` | mpc | – | COP van de warmtepomp nu (`rec.cop_now`) |
| `soc_pct` | mpc | % | batterij-SoC (`rec.soc_pct`) |
| `bat_w` | mpc | W | batterijvermogen (`rec.bat_p`, fallback `rec.battery_w`); **positief = laden**, negatief = ontladen |
| `sp_plan` | mpc | {zone: °C} | door de MPC geplande setpoint nu (`rec.sp_plan`, positionele lijst → dict) |
| `goals` | mpc | dict | de actieve house-goals van die cyclus (zie "Live goals" hieronder) |

Deze velden beschrijven de MPC-gestuurde run en de gedeelde synthetische wereld; ze staan
bewust niet in `base` (behalve de gedeelde context `t_out`/`solar_w`/`ev_w` en de
baseline-HP `hp_el_w`), omdat de baseline-tegenfactual geen eigen batterij- of EV-dispatch
heeft. Adapters mogen verder eigen extra velden toevoegen; documenteer ze hier.

## Waarom dit formaat (rationale)

- **Eén tijdas + beide reeksen-sets per stap** maakt een gesynchroniseerde cursor triviaal:
  regel-index `i` is tijdstip `t_i` voor én `base` én `mpc`. De UI hoeft niet te resampelen,
  interpoleren of twee clocks bij te houden; een base-vs-mpc-vergelijking op identiek tijdstip
  is een blik op dezelfde regel.
- Zone-gegevens als **dict** (`{"<zone>": waarde}`) in plaats van positionele lijsten: de UI
  toont zones op naam en hoeft de zone-volgorde van de bron niet te kennen.
- `cost_cum` zit direct in elke stap: de cumulatieve kostcurve zonder dat de UI zelf moet
  integreren.

## Bronnen

### BOPTEST (nu, via de adapter)

`python3 -m bench.run_boptest --out <run>.json` schrijft o.a.
`"logs": {"baseline": log_base, "mpc": log_mpc}` (bench/run_boptest.py:416), met per stap:

- baseline (bench/run_boptest.py:213-214): `{t, T[], P, q, t_set[], price}`
- mpc (bench/run_boptest.py:280-282): `{t, T[], P, sp[], sup, q, t_set[], price}`, plus in
  nieuwere runs `stored_j` en `term_eur`.

`bench/boptest_to_contract.py` leest zo'n JSON en schrijft contract-v1 JSONL:

```
python3 -m bench.boptest_to_contract <input.json> <output.jsonl> [--case naam]
```

### replay.py live-feed (via de adapter, increment 2a)

`python3 -m bench.replay --days N --step-s S --live <feed.jsonl> --out <rapport.json>` schrijft
per cyclus één `rec`-regel naar de live-feed (bench/replay.py:526-605). Let op: `--out` is
alleen een samenvattend rapport zónder per-stap series — de `--live` feed is de series-bron.
`bench/replay_to_contract.py` converteert die feed naar contract-v1 JSONL:

```
python3 -m bench.replay --days 7 --step-s 3600 --live /tmp/live.jsonl --out /tmp/rep.json
python3 -m bench.replay_to_contract /tmp/live.jsonl bench/out/replay_week.jsonl [--case naam] [--t0 epoch]
```

Error-regels (`{"error": ...}`) en de afsluitende `{"done": true, "report": ...}`-regel worden
overgeslagen. Veld-mapping (geverifieerd tegen de echte rec-velden):

| contract | base | mpc |
|---|---|---|
| `T` | `measured` | `measured` (dezelfde — zie afwijking 1) |
| `P` | `grid_base_w` | `grid_w` |
| `q` | — (weggelaten) | `hp_th_w` |
| `sp` | `setpoints` | `setpoints` |
| `sup` | — (weggelaten) | `sup_plan` |
| `price` | `price` | `price` |
| `cost_cum` | `cost_base` | `cost_plan` |
| `stored_j` | — | — (weggelaten, zie afwijking 5) |

Plus de optionele velden uit de tabel hierboven. Adapter-keuzes en afwijkingen t.o.v. het
mapping-voorstel:

1. **zones** = de sleutels van `setpoints`: de vier geregelde zones `Living room`, `kitchen`,
   `bedroom`, `study` (in die volgorde). `measured` bevat daarnaast ook niet-geregelde
   ruimten (`bathroom`, een sensor-ruimte zonder setpoint); die vallen buiten de zone-lijst
   en worden uit `T` gefilterd. `sp_plan` is een positionele lijst in dezelfde zone-volgorde
   en wordt in de mpc-series als dict `sp_plan` meegeleverd. Afwijking t.o.v. het voorstel:
   "zones = measured-sleutels" klopte niet — measured heeft een extra sleutel.
2. **Eén gemeten werkelijkheid**: de replay voert vaste metingen terug (fixed readings, geen
   thermische simulatie), dus `base` en `mpc` delen `T` en `sp`; het base-vs-mpc-verschil zit
   in `P`, `q`, `sup`, `cost_cum` en de device-velden. `setpoints` is wat de engine
   daadwerkelijk toepast (na presence/offsets) en wijkt dus af van `goals.setpoints`.
3. **P/q-rolverdeling**: `mpc.P` = `grid_w` (netto net-import van de synthetische plant,
   inclusief batterij en EV) en `base.P` = `grid_base_w` (de baseline-tegenfactual:
   basislast + baseline-HP + EV − solar) — zo zijn base en mpc op dezelfde grootheid
   (net-import W) vergelijkbaar. `mpc.q` = `hp_th_w` (thermisch W volgens het plan: P×cop).
   `base.q` en `base.sup` hebben geen eerlijke bron en worden weggelaten (liever weglaten dan
   verzinnen). Het alternatief `mpc.P = hp_el_w` is als optioneel veld `hp_el_w` opgenomen.
4. **cost_cum**: de rec bevat `cost_plan`/`cost_base` al **cumulatief** (de som van de
   per-cyclus KPI-energietermen `kpi.cost_plan`/`kpi.cost_base` = de energieterm in EUR van
   het optimizer-plan resp. de baseline-simulatie over de planhorizon
   (Σ price·P_hp·dt, src/moprecont/core/mpc_core.py:1419), zoals replay.py die zelf
   accumuleert en rapporteert). De adapter cumuleert dus niets zelf maar geeft door. Dit is
   een plan-vs-baseline KPI, géén gerealiseerde energierekening — niet 1-op-1 `price×P×dt`
   zoals bij de BOPTEST-adapter. Omdat de synthetische tarieven positief zijn en P_hp ≥ 0,
   is de curve niet-dalend.
5. **stored_j** ontbreekt overal: de feed heeft geen eerlijke bron voor opgeslagen thermische
   energie (`soc_pct` is de elektrische batterij-SoC, geen warmte) — weggelaten in plaats van
   afgeleid.
6. **t-normalisatie**: `t = rec.t − t0`; standaard `t0` = t van de eerste data-regel (bij een
   volledige replay START = 2026-01-01T00:00:00Z, dus t = 0, 3600, ...; `--t0` oversschrijft).
   De rec beschrijft het tijdstip waarop de cyclus start, dus de eerste stap staat op t=0 —
   anders dan bij BOPTEST (daar staat de eerste sample op t=step_s, omdat die ná de stap
   gelogd wordt).
7. **°C**: alle temperaturen in de feed zijn al °C; geen Kelvin-detectie nodig.
8. **bat_w**: bron is `rec.bat_p` (de synthetische plant-batterij; fallback `rec.battery_w`,
   de controller-waarde, als `bat_p` ontbreekt). Beide hanteren dezelfde tekenconventie:
   positief = laden, negatief = ontladen.
9. **afronding** bij het schrijven: zoals de BOPTEST-adapter voor de kernvelden (`t` 3, `T`/
   `sp`/`sup` 3, `P`/`q` 3, `price` 6, `cost_cum` 6); optionele velden: `t_out` 2, `solar_w`/
   `ev_w`/`hp_el_w`/`hp_meas_w`/`bat_w` 1, `cop` 3, `soc_pct` 2, `sp_plan` 3.

#### Live goals

De replay leest **elke cyclus** `bench/goals.json` opnieuw in via `load_goals()`
(bench/replay.py:125-135, aangeroepen op :501); ontbrekende sleutels vallen terug op
`DEFAULT_GOALS` (bench/replay.py:117-127). Het schema:

```json
{"setpoints": {"Living room": 21.0, "kitchen": 21.0, "bedroom": 21.0, "study": 20.8},
 "presence": "home" | "away", "away_k": 2.0, "away_hours": 8, "preheat": false, "precool": false,
 "ev_target": 90, "ev_min": 35, "ev_ready": "07:30:00",
 "battery_mode": "own_use" | "bill" | "arbitrage", "battery_safety": 10, "hp_supply": 35}
```

Tijdens een live replay schrijft de control-server `bench/serve.py` dit bestand via
`POST /api/goals` (GET leest het); de replay pikt wijzigingen de volgende cyclus op. De
actieve goals van elke cyclus staan ook in de live-feed (`rec.goals`) en daardoor als
optioneel veld `goals` in de mpc-series van het contract-bestand — zo kan de UI zijn
goal-panelen óf op de live `goals.json`-feed aansluiten (tijdens afspelen), óf op het
`goals`-veld per stap in een opgenomen contract-bestand.

## Adapter-keuzes (bench/boptest_to_contract.py)

Vastgelegd zodat de UI-agent exact weet wat er in het bestand staat:

- **t-normalisatie**: `t = t_bron − (start_day + ident_days) * 86400` (meta uit de run-JSON);
  fallback als die meta ontbreekt: eerste timestamp minus `step_s`. run_boptest logt de
  observatie *ná* elke stap (bench/boptest_env.py:230), dus de **eerste sample staat op
  `t = step_s`** (bij de matrix-runs: 3600), niet op 0.
- **°C**: de run-JSON-logs zijn al °C — `BoptestEnv._obs()` trekt 273.15 af
  (bench/boptest_env.py:253,260,266-267). De adapter detecteert defensief Kelvin (alle zone-`T`
  > 200) en rekent dan `T`, `sp`/`t_set` en `sup` om met −273.15.
- **sp**: de toegepaste setpoint van die stap — bij `mpc` het veld `sp` (fallback `t_set`), bij
  `base` het veld `t_set` (de baseline-log heeft geen apart `sp`-veld).
- **cost_cum**: zit niet in de bron-logs; de adapter cumuleert zelf `Σ price·P·dt / 3.6e6` per
  series (dt = echte stapduur tussen opeenvolgende samples; EUR/kWh · W · s ÷ J/kWh). Dit is de
  **elektrische** kost over de gelogde `P` (= p_hp + p_pump, bench/run_boptest.py:213,280). Let
  op: de env-KPI `cost_eur` telt bij gas/boiler-cases ook een thermische `q`-term mee
  (bench/boptest_env.py:278-285) — `cost_cum` is dus niet 1-op-1 gelijk aan die KPI.
- **stored_j**: alleen uit de mpc-log; `base` heeft het veld niet. Waarden kunnen negatief zijn
  (netto onttrokken t.o.v. de referentie van de optimizer) — ongewijzigd doorgegeven.
- **term_eur** (terminale waarde aan horizon-einde; zit in nieuwere mpc-logs) wordt in v1
  **niet** overgenomen: het contract heeft daar geen veld voor.
- **zone-namen**: (1) expliciete `zones`/`meta.zones` in de JSON, (2) `TESTCASES[testcase]` uit
  bench/boptest_env.py (daar haalt run_boptest ze ook vandaan, bench/run_boptest.py:340),
  (3) fallback `z0..zN`. De huidige run-JSONs bevatten zelf geen zone-namen, dus in de praktijk
  route (2).
- **tijdas**: unie van de timestamps van beide logs; ontbreekt een kant op een tijdstip, dan
  wordt die series op die regel weggelaten.
- **afronding** bij het schrijven (het contract legt geen precisie vast): `t` 3 decimalen (int
  als het integral is), `T`/`sp`/`sup` 3, `P`/`q` 3, `price` 6, `stored_j` 1, `cost_cum` 6.

## Voorbeelden

Gegenereerd met de adapters uit de echte runs:

- `bench/out/bestest_hydronic.jsonl` (1 zone, 72 stappen) — BOPTEST
- `bench/out/twozone_apartment_hydronic.jsonl` (2 zones, 72 stappen) — BOPTEST
- `bench/out/multizone.jsonl` (5 zones, 72 stappen) — BOPTEST
- `bench/out/replay_week.jsonl` (4 zones, 168 stappen) — replay live-feed, 7 dagen vanaf
  2026-01-01, uurstappen: `python3 -m bench.replay --days 7 --step-s 3600 --live /tmp/live.jsonl
  --out /tmp/rep.json` + `python3 -m bench.replay_to_contract /tmp/live.jsonl
  bench/out/replay_week.jsonl --case replay_week`

Eerste twee regels van `bench/out/bestest_hydronic.jsonl`:

```json
{"meta": {"case": "bestest_hydronic", "source": "boptest", "step_s": 3600, "zones": ["zon"]}}
{"t": 3600, "base": {"T": {"zon": 18.876}, "P": 0.0, "q": 0.0, "sp": {"zon": 15.1}, "price": 0.3, "cost_cum": 0.0}, "mpc": {"T": {"zon": 18.876}, "P": 0.0, "q": 0.0, "sp": {"zon": 15.1}, "sup": 40.0, "price": 0.3, "stored_j": -1423054.0, "cost_cum": 0.0}}
```

## Versiebeheer

v1 is vastgepind. Een wijziging aan het formaat = nieuwe versie in dit bestand + aanpassing van
beide agents in dezelfde increment.
