# Unified visualisatie-datacontract — v1 (vastgepind)

Status: **v1.1 is vastgepind** voor het unified visualisatie-kader. De data-adapters en UI
gebruiken exact dit formaat. Wijzigingen aan het formaat krijgen een nieuwe versie in dit
bestand, zodat producers en consumers synchroon blijven.

v1.1 voegt verplichte meta-velden toe voor `cost_basis` en `thermal_trajectories`. Die maken
expliciet dat BOPTEST gerealiseerde elektrische energie en onafhankelijke thermische trajecten
levert. De default synthetische replay levert plan-horizon-KPI's en één gedeelde gemeten
temperatuurwerkelijkheid; de opt-in `--thermal`-replay levert net als BOPTEST realized elektrische
kosten en onafhankelijke thermische trajecten. De adapters zijn `bench/boptest_to_contract.py` en
`bench/replay_to_contract.py`; de optionele series-velden uit v1 blijven toegestaan.

## Formaat

JSONL (UTF-8, één JSON-object per regel):

- **Regel 1 is meta:**

  ```json
  {"meta": {"contract_version": "1.1", "case": "<naam>", "source": "<boptest|replay>",
            "step_s": 3600, "zones": ["<zone>", ...],
            "cost_basis": "<realized_electric|plan_horizon_kpi>",
            "thermal_trajectories": "<independent|shared_measured>"}}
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
7. **Versie en semantiek zijn verplicht.** `contract_version` is `1.1`; een consumer moet een
   onbekende of ontbrekende versie weigeren in plaats van stilletjes v1-aannames toe te passen.
8. **`cost_basis` definieert `cost_cum`.** `realized_electric` (BOPTEST en `--thermal`-replay) is de
   cumulatieve elektrische energiekost uit de gelogde `P`, `price` en stapduur. `plan_horizon_kpi`
   (default replay) is de door de replay geaccumuleerde optimizer-horizon-KPI, **geen gerealiseerde
   energierekening en geen besparing**. Deze twee bases mogen nooit worden afgetrokken, gemengd of
   zonder expliciet label geaggregeerd.
9. **`thermal_trajectories` definieert de vergelijkbaarheid van `T`.** `independent` (BOPTEST en
   `--thermal`-replay) betekent dat base en MPC eigen thermische trajecten hebben. `shared_measured`
   (default replay) betekent dat beide series dezelfde fixed readings delen; comfort- of
   temperatuurverschillen tussen base en MPC zijn dan geen tegenfactual-effect en mogen niet als
   zodanig worden geaggregeerd.
10. **Aggregatie behoudt semantiek.** Aggregeer alleen runs met dezelfde source, case-definitie,
    stapgrootte, `cost_basis` en `thermal_trajectories`. `cost_cum` is al cumulatief: gebruik per
    run de eindstand of de incrementen, niet de som van alle cumulatieve samples. Cross-backend
    kost- en comfortaggregatie blijft verboten; onafhankelijke replay-trajecten maken alleen
    comfortvergelijking binnen dezelfde thermische replay-case mogelijk.

## Runregistry en aggregatie

De MCP-runregistry (`bench/run_registry.py`) leest alleen vaste artefactnamen onder
`<data>/runs/<16-hex-id>/` en volgt geen symlinks. Nieuwe runs hebben een `run.json`-manifest met
status, configuratie en een `case_key`: een SHA-256 over source, case-naam, engine-versie en de
volledige genormaliseerde configuratie. Replay neemt daarin ook de hash van de schema-v1-casemetadata
en de volledige-case-digest uit de live-feed plus de hash van de goals-reeks uit het contract op.
BOPTEST-configuratie bevat de
volledige scenario-definitie en FMU-tag. `runs_compare` aggregeert meerdere runs alleen bij een
gelijke `case_key` én gelijke contractsemantiek. Verschillende geldige keys binnen dezelfde
contractsemantiek worden `side_by_side` teruggegeven met `aggregate: null` en nooit over varianten
opgeteld; incompatibele semantiek wordt geweigerd. Oudere runs zonder manifest blijven afzonderlijk
raadpleegbaar, maar worden niet geaggregeerd. `boptest_run` accepteert alleen bestaande cases en
scenario's binnen vaste tijd- en stapgrenzen; een mislukte gate is een compleet rapport met
`ok: false` en `gate.passed: false`, geen verloren runner-resultaat. `boptest_sweep` draait 1..4
varianten sequentieel onder één gedeelde run-slot en een totaaldeadline van 1200 seconden, en geeft
de geordende `run_ids` met dezelfde registry-vergelijking terug.

De kostenvergelijking gebruikt de laatste `cost_cum` per series alleen als base en MPC die op
hetzelfde tijdstip hebben; ontbrekende of verschoven eindpunten worden geweigerd. Bij default replay
blijft het delta expliciet een `plan_horizon_kpi` en geen gerealiseerde besparing; bij `--thermal` is
het een realized elektrische kost uit het rapport en contract. Comfort wordt alleen vergeleken bij
`thermal_trajectories: "independent"` én aanwezigheid van baseline/MPC comfort-KPI's in het rapport;
uit gedeelde temperatuurreeksen wordt geen tegenfactueel comfort afgeleid.

## Optionele velden (v1-uitbreiding, increment 2a)

Naast de kernvelden uit "Formaat" mag een series extra velden bevatten; de UI negeert
onbekende velden. Vastgelegd voor de replay-bron (`source: "replay"`, adapter
`bench/replay_to_contract.py`):

| veld | series | eenheid | betekenis / bron in de live-feed |
|---|---|---|---|
| `t_out` | base + mpc | °C | buitentemperatuur (`rec.t_out`) |
| `solar_w` | base + mpc | W | PV-vermogen (`rec.solar`) |
| `ev_w` | base + mpc | W | EV-laadvermogen (`rec.ev_w`) |
| `hp_el_w` | base + mpc | W | elektrisch warmtepompvermogen: default mpc ← `rec.hp_el_w` (plan), base ← `rec.hp_base_w`; thermisch ← interval-gemiddelde uit `rec.realized.<base|mpc>.hp_el_w` |
| `hp_meas_w` | mpc | W | gemeten HP-vermogen van de synthetische plant (`rec.hp_meas_w`) |
| `cop` | mpc | – | COP van de warmtepomp nu (`rec.cop_now`) |
| `soc_pct` | mpc | % | batterij-SoC (`rec.soc_pct`) |
| `bat_w` | mpc | W | batterijvermogen (`rec.bat_p`, fallback `rec.battery_w`); **positief = laden**, negatief = ontladen |
| `sp_plan` | mpc | {zone: °C} | door de MPC geplande setpoint nu (`rec.sp_plan`, positionele lijst → dict) |
| `goals` | mpc | dict | de actieve house-goals van die cyclus (zie "Live goals" hieronder) |
| `energy_kwh_cum` | base + mpc, alleen `--thermal` | kWh | cumulatieve realized netto net-import energie |
| `hp_kwh_cum` | base + mpc, alleen `--thermal` | kWh | cumulatieve realized elektrische warmtepompenergie |
| `under_kh_cum` / `over_kh_cum` | base + mpc, alleen `--thermal` | Kh | cumulatieve comfort-graaduren tegen de preferência setpoints |

De oorspronkelijke velden beschrijven de MPC-gestuurde run en de gedeelde synthetische wereld; ze
staan bewust niet in `base` (behalve de gedeelde context `t_out`/`solar_w`/`ev_w` en de baseline-HP
`hp_el_w`), omdat de default baseline-tegenfactual geen eigen batterij- of EV-dispatch heeft. De
realized-cumulatieven staan bij `--thermal` juist in beide series. Adapters mogen verder
eigen extra velden toevoegen; documenteer ze hier.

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
`"logs": {"baseline": log_base, "mpc": log_mpc}` (`main()` in bench/run_boptest.py), met per stap:

- baseline (`log_row()` in bench/boptest_mpc.py): `{t, T[], P, q, t_set[], price}`
- mpc (`run_mpc()` in bench/boptest_mpc.py): `{t, T[], P, sp[], sup, q, t_set[], price}`, plus in
  nieuwere runs `stored_j` en `term_eur`.

`bench/boptest_to_contract.py` leest zo'n JSON en schrijft contract-v1.1 JSONL:

```
python3 -m bench.boptest_to_contract <input.json> <output.jsonl> [--case naam]
```

### replay.py live-feed (via de adapter, increment 2a)

`python3 -m bench.replay --days N --step-s S --live <feed.jsonl> --out <rapport.json>` schrijft
per cyclus één `rec`-regel naar de live-feed (bench/replay.py:526-605). Let op: `--out` is
alleen een samenvattend rapport zónder per-stap series — de `--live` feed is de series-bron.
`bench/replay_to_contract.py` converteert die feed naar contract-v1.1 JSONL:

```
python3 -m bench.replay --days 7 --step-s 3600 --live /tmp/live.jsonl --out /tmp/rep.json
python3 -m bench.replay_to_contract /tmp/live.jsonl bench/out/replay_week.jsonl [--case naam] [--t0 epoch]
```

Error-regels (`{"error": ...}`) en de afsluitende `{"done": true, "report": ...}`-regel worden
overgeslagen. Onderstaande veld-mapping geldt voor **default replay**; de afwijkingen voor
`--thermal` staan in de volgende subsectie.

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
2. **Eén gemeten werkelijkheid in default replay**: de replay voert vaste metingen terug (fixed
   readings, geen thermische simulatie), dus `base` en `mpc` delen `T` en `sp`; het base-vs-mpc-verschil zit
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
   De default rec beschrijft het tijdstip waarop de cyclus start, dus de eerste stap staat op t=0 —
   anders dan bij BOPTEST en `--thermal` (daar staat de eerste sample op t=step_s, omdat die ná de
   stap gelogd wordt).
7. **°C**: alle temperaturen in de feed zijn al °C; geen Kelvin-detectie nodig.
8. **bat_w**: bron is `rec.bat_p` (de synthetische plant-batterij; fallback `rec.battery_w`,
   de controller-waarde, als `bat_p` ontbreekt). Beide hanteren dezelfde tekenconventie:
   positief = laden, negatief = ontladen.
9. **afronding** bij het schrijven: zoals de BOPTEST-adapter voor de kernvelden (`t` 3, `T`/
   `sp`/`sup` 3, `P`/`q` 3, `price` 6, `cost_cum` 6); optionele velden: `t_out` 2, `solar_w`/
   `ev_w`/`hp_el_w`/`hp_meas_w`/`bat_w` 1, `cop` 3, `soc_pct` 2, `sp_plan` 3.

#### Opt-in onafhankelijke thermische replay

`python3 -m bench.replay --days N --step-s S --workers 1 --thermal --live <feed> --out <report>`
gebruikt dezelfde contractversie en meta-sleutels, maar zet `cost_basis: "realized_electric"` en
`thermal_trajectories: "independent"`. Gemengde of onbekende `thermal_mode`-waarden en ontbrekende
`realized.base`/`realized.mpc`-velden weigert de adapter. Deze modus is alleen serieel toegestaan en
vereist een stapgrootte die een positief veelvoud van 900 seconden is; meer dan één worker kan niet
omdat de planttoestand pad-afhankelijk is.

De synthetische true plant start voor base en MPC vanuit dezelfde gemeten begintoestand, maar heeft
vastgelegde mismatchfactoren voor thermische massa, verlies, emittercapaciteit en COP. Die factoren
staan in `report.thermal.true_plant_factors`. De emitter-beperking is essentieel: anders zou de ideale
controller-thermostaat verschillende aanvoertemperaturen uitsluitend als COP-verschil en niet als
temperatuurtraject laten zien. Basislast, EV, PV en batterij blijven gedeelde exogene reeksen; alleen
de thermische plant en warmtepompdispatch zijn onafhankelijk. Dit is geen gekalibreerde digital twin.
Netexport wordt tegen dezelfde synthetische inkoopprijs gewaardeerd; er is geen apart feed-in-tarief.

De thermische live-regel is een **eind-van-stap-sample**. `T` is de eindtoestand; `P`, `q`, `sp`,
`sup` en `hp_el_w` zijn interval-gemiddelden. `cost_cum`, `energy_kwh_cum`, `hp_kwh_cum`,
`under_kh_cum` en `over_kh_cum` lopen tot en met dat interval. Zonder expliciete `--t0` normaliseert
de adapter de eerste thermische sample daarom naar `t = step_s`, net als BOPTEST. Default replay
behoudt zijn start-van-cyclus-tijdstempels en eerste sample op `t = 0`.

| contract | base | mpc |
|---|---|---|
| `T` | `realized.base.T` | `realized.mpc.T` |
| `P` | `realized.base.P` (netto net-import) | `realized.mpc.P` (netto net-import) |
| `q` | `realized.base.q` | `realized.mpc.q` |
| `sp` | `realized.base.sp` | `realized.mpc.sp` |
| `sup` | `realized.base.sup` | `realized.mpc.sup` |
| `cost_cum` | `realized.base.cost_cum` | `realized.mpc.cost_cum` |

Comfort-graaduren gebruiken voor beide trajecten dezelfde préfère setpoints, niet het door de MPC
gekozen setpoint als comfortreferentie. Ondercomfort gebruikt de thermostaat-offset plus 0,2 K
tolerantie; overcomfort gebruikt 0,2 K boven de préfère setpoint. Het rapport zet realized totalen in
`baseline`/`mpc`; de oude optimizer-KPI's staan afzonderlijk in `plan_horizon_kpi` en worden niet als
besparing of realized comfort gepresenteerd.

#### Live case en goals

De replay leest **elke cyclus** het case-bestand opnieuw in via `load_case()` en valideert het als
**simulation case schema v1** (`moprecont.simcase`). De server zet `MOPRECONT_REPLAY_GOALS` naar
`goals.json` in de runtime-map (`--data`); zonder die variabele blijft `bench/goals.json` de default.
Een ontbrekend bestand geeft de defaults. Het case-veld `scenario` wordt bij de start van de run
omgezet naar het prijsprofiel en gaat door naar parallelle workers; een expliciete `--scenario` heeft
voorrang. Een scenario-wijziging vereist een restart, terwijl goals elke cyclus opnieuw worden
gelezen. Oude platte goals worden bij het lezen geaccepteerd;
`POST /api/case` en `POST /api/goals` schrijven dezelfde canonieke, geneste case atomair terug.
Parte updates mergen met de actuele case. Het canonieke formaat is:

```json
{"schema_version": 1, "case_id": "synthetic-replay", "scenario": null,
 "goals": {"setpoints": {"Living room": 21.0, "kitchen": 21.0, "bedroom": 21.0, "study": 20.8},
           "presence": "home", "away_k": 2.0, "away_hours": 8,
           "preheat": false, "precool": false, "anticipation_h": 120, "hp_supply": 35},
 "devices": {"battery": {"profile": "generic_power", "enabled": true,
              "capacity_kwh": 10.0, "mode": "bill", "safety_pct": 10.0,
              "reserve_ev_kwh": 0.0, "reserve_flex_kwh": 0.0, "backup_hours": 0.0,
              "grid_cap_w": 0.0, "ev_from_battery": true,
              "max_charge_w": 5000.0, "max_discharge_w": 5000.0,
              "slot_count": 6, "charge_positive": true},
             "ev": {"enabled": true, "mode": "cheapest", "target_pct": 90.0,
                    "min_pct": 35.0, "ready": "07:30:00",
                    "days": [true, true, true, true, true, true, true],
                    "opportunistic_pct": 70.0, "cheap_price": 0.16,
                    "price_cap": null, "connected": true},
             "dhw": {"enabled": false, "ready_by": "18:30:00", "until": "21:30:00"},
             "ventilation": {"enabled": false, "air_mode": "Normaal", "co2_guard_ppm": 1200.0},
             "cooling": {"enabled": false, "cv_mode": "Auto", "dew_margin_k": 3.0},
             "blinds": {"enabled": false, "zone": "living_room", "night_closed": true}}}
```

Profielen zijn `generic_power`, `generic_slots`, `generic_reserve` en `deye_sun`; de driver volgt uit
het profiel. Deye gebruikt maximaal zes slots met `Grid`/`Disabled` en
`Sell First`/`Zero Export To CT`. De synthetische plant is vast 10 kWh; `capacity_kwh` is daarom
read-only in schema v1. `max_charge_w` en `max_discharge_w` zijn AC-omvormerlimieten; de optimizer
rekent de AC/DC-efficiëntie mee naar stappen in opgeslagen energie. `GET /api/case` levert ook de
profiel- en scenariometadata; `/api/goals` blijft de platte legacy-adapter. Bestaande cases zonder
`devices.ev` krijgen bij het lezen de EV-defaults. EV-modi zijn `cheapest`, `solar`, `now` en `off`;
`days` bevat zeven booleans van maandag tot en met zondag. `connected` is een synthetische sensorwaarde,
geen echte voertuigkoppeling. De vaste synthetische lader is 75 kWh, 3×230 V en 6–16 A.
Bestaande cases zonder de nieuwere devices krijgen eveneens defaults. `dhw`, `ventilation`, `cooling`
en `blinds` staan standaard uit; alleen expliciet enabled capabilities worden aan de bestaande engine-
kerns (`boiler`/`fan`/`cooling`/`blinds`) en synthetische entiteiten gekoppeld. DHW dekt onder meer
comfortvloer, douchedeadline/weekend, douches/minuten en HP-grens; ventilatie dekt luchtmodus, niveaus,
CO₂-/RV-/demand-guards en flowmodel; koeling dekt CV-modus, dauwpuntmarge, aanvoergrenzen en seizoens-
drempels; blinds dekt zone, niveaus, dag/nacht en warme-dag-schaduw. Een onbekende blinds-zone wordt
bij replay geweigerd in plaats van stilzwijgend naar zone 0 te vallen.

De actieve platte goals staan in `rec.goals` en daarmee als optioneel veld `goals` in de mpc-series
van contract v1.1. `rec.case`, `rec.case_sha256`, `rec.battery_telemetry`, `rec.ev_telemetry` en het
optionele `rec.device_telemetry` zijn additionele live-diagnostiek en worden niet stilletjes aan het
contract toegevoegd. `case_sha256` hasht de volledige genormaliseerde case; de runregistry neemt die
digest per cyclus op in `case_sha256`/`case_key`, zodat ook niet-in-`goals` vastgelegde device-instellingen
niet ten onrechte als identieke runs aggregeren. Capability-telemetry is begrensd: plan-heads maximaal
24 stappen en geen lange `sp_series`/`tank_pred`-arrays. Telemetry toont de **engine-read-back** naast
het **gesimuleerde apparaatcommando**; dat commando is geen gemeten device-follow-up. Bij EV staan de
gevraagde stroom en de synthetisch gemeten stroom/het synthetisch gemeten vermogen expliciet naast
elkaar; voor de nieuwe capabilities geldt hetzelfde voor gevraagde stand en synthetisch gemeten stand.
Er is geen echte apparaat-I/O en geen gegarandeerde follow-up. Slot- en reserve-commando's vereisen
`--outlook`; zonder de 7-day outlook rapporteert de feed `no_schedule`.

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
- **term_eur** (terminale waarde aan horizon-einde; zit in nieuwere mpc-logs) wordt in v1.1
  **niet** overgenomen: het contract heeft daar geen veld voor.
- **zone-namen**: (1) expliciete `zones`/`meta.zones` in de JSON, (2) `TESTCASES[testcase]` uit
  bench/boptest_env.py, met geregelde zones gevolgd door passieve ruimten,
  (3) fallback `z0..zN`. De huidige run-JSONs bevatten zelf geen zone-namen, dus in de praktijk
  route (2). `T` bevat alle gemeten zones; `sp`/`t_set` alleen de geregelde zones als prefix,
  omdat passieve ruimten geen eigen thermostat hebben.
- **tijdas**: unie van de timestamps van beide logs; ontbreekt een kant op een tijdstip, dan
  wordt die series op die regel weggelaten.
- **afronding** bij het schrijven (het contract legt geen precisie vast): `t` 3 decimalen (int
  als het integral is), `T`/`sp`/`sup` 3, `P`/`q` 3, `price` 6, `stored_j` 1, `cost_cum` 6.

## Voorbeelden genereren

Vanuit een geïnstalleerde replay-omgeving:

```bash
moprecont-replay --days 7 --step-s 3600 --workers 2 --data ./replay-runtime
python -m bench.replay_to_contract ./replay-runtime/live.jsonl ./replay-runtime/replay_week.jsonl --case replay_week
```

Een bestaande BOPTEST run-JSON converteer je met:

```bash
python -m bench.boptest_to_contract ./run.json ./run.jsonl --case mijn_case
```

De voorbeeldbestanden uit de oude prototype-branch zijn niet zonder conversie naar v1.1
herbruikbaar: hun meta-regel mist de nieuwe verplichte semantiekvelden.

## Versiebeheer

v1.1 is vastgepind. Een wijziging aan het formaat vereist een nieuwe versie in dit bestand en
gelijktijdige aanpassing van producers en consumers. v1-bestanden moeten opnieuw worden
geconverteerd; een aggregator mag ze niet automatisch als v1.1 behandelen.
