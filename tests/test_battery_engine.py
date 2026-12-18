"""Home battery through the engine and the 7-day ensemble: the battery block per cycle (command,
reason, value ledger, backup), the dynamic sell price, settings from the Electric-goals entities, the
outlook's battery plan with its trade-off sweep, and health level 5.

Pure python with a stub host (no Home Assistant)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from moprecont import battery as b  # noqa: E402
from moprecont import engine as eng  # noqa: E402
from moprecont import ensemble as ens  # noqa: E402
from moprecont import health  # noqa: E402
from moprecont import plan  # noqa: E402
from moprecont.core import mpc_core as mc  # noqa: E402


class _St:
    def __init__(self, s, attrs=None):
        self.state, self.attributes = str(s), dict(attrs or {})


class Host(eng.EngineCore):
    """EngineCore with a dict of states and a list of events instead of Home Assistant."""

    def __init__(self, states, act=None):
        self.states_ = dict(states)
        self._act = dict(act or {})
        self._track = {}
        self.events = []

    def _st(self, e):
        v = self.states_.get(e)
        if v is None:
            return None
        return v if isinstance(v, _St) else _St(v)

    def event(self, msg, *a, **k):
        self.events.append(msg)


CFG = {"battery_capacity_kwh": 10, "battery_soc": "sensor.soc", "price": "sensor.price", "pv": "sensor.pv",
       "house_power": "sensor.house"}


def _outlook(t0, n=48, w=2000.0):
    plan_w = [w if h % 24 < 4 else -w if 17 <= h % 24 < 21 else 0.0 for h in range(n)]
    reasons = ["charge: 0.10 €/kWh now, up to 0.40 later" if p > 0 else "discharge: covers the house at 0.40 €/kWh" if p < 0
               else "hold: no price gain after losses" for p in plan_w]
    return {"t0": t0, "battery": {"plan_w": plan_w, "reasons": reasons, "soc_kwh": [5.0] * n, "floor_kwh": [1.0] * n,
                                  "week_saving_eur": 3.2, "cost_with_eur": 10.0, "cost_without_eur": 13.2},
            "price": {"p50": [0.1] * 4 + [0.25] * 13 + [0.4] * 4 + [0.25] * 27},
            "load": {"p50": [800.0] * n}}


# ------------------------------------------------------------------ settings from the entities
def test_settings_follow_the_electric_goals_entities():
    h = Host({"select.mpc_heating_battery_mode": "arbitrage", "number.mpc_heating_battery_safety": "40",
              "number.mpc_heating_battery_reserve_ev": "3", "number.mpc_heating_battery_backup_hours": "12",
              "number.mpc_heating_battery_trading": "0.3"})
    s = h._battery_settings(CFG)
    assert abs(s["safety_kwh"] - 4.0) < 1e-9 and s["ev_kwh"] == 3.0 and s["backup_h"] == 12.0
    assert s["trading"] == 0.3 and s["mode"] == "bill"          # the slider wins over the mode preset
    assert Host({})._battery_settings({}) is None                 # no capacity: no battery
    # unknown/unavailable entities fall back to the config
    h2 = Host({"number.mpc_heating_battery_safety": "unknown"})
    assert abs(h2._battery_settings(dict(CFG, battery_safety_pct=25))["safety_kwh"] - 2.5) < 1e-9


# ------------------------------------------------------------------ sell price
def test_sell_price_entity_forecast_and_fallbacks():
    t0 = 1_800_000_000
    grid = np.arange(t0, t0 + 8 * 3600, 900, dtype=float)
    fc = [{"start": t0 + 3600 * k, "value": 0.05 + 0.01 * k} for k in range(8)]
    h = Host({"sensor.sell": _St("0.05", {"forecast": fc})})
    ser = h._sell_series(dict(CFG, feed_in_entity="sensor.sell"), grid)
    assert ser is not None and len(ser) == len(grid)
    assert abs(ser[-1] - 0.12) < 0.011 and ser[0] < ser[-1]
    assert h._sell_now(dict(CFG, feed_in_entity="sensor.sell")) == 0.05
    assert Host({})._sell_now(dict(CFG, feed_in_price=0.07)) == 0.07
    assert Host({})._sell_now(CFG) == 0.05                         # export_price default
    flat = Host({})._sell_series(dict(CFG, feed_in_price=0.09), grid)
    assert np.allclose(flat, 0.09)


# ------------------------------------------------------------------ battery block per cycle
def test_block_gives_the_current_hour_command_and_reason():
    now = time.time()
    t0 = int(now // 3600 * 3600) - 2 * 3600                      # plan started 2 h ago -> hour 2
    h = Host({"sensor.soc": "50", "sensor.price": "0.25", "switch.mpc_heating_battery_control": "on"},
             {"outlook": _outlook(t0)})
    blk = h._battery_block(CFG)
    assert blk["now"]["hour"] == 2 and blk["now"]["power_w"] == 2000
    assert blk["now"]["reason"].startswith("charge:")
    sched = blk["cmd"].pop("schedule")
    assert blk["cmd"] == {"power_w": 2000, "min_soc_pct": 10.0, "grid_charge": True,
                          "soc_next_pct": 50.0, "floor_pct": 10.0}             # 1.9.3: slot targets
    # 1.10: the schedule behind the slot / reserve drivers, hourly here (no quarter re-plan)
    assert sched["dt"][0] == 3600 and sched["p"][0] == 2000 and sched["soc"][0] == 50.0
    assert blk["control"] is True and blk["soc_kwh"] == 5.0
    assert blk["plan"]["week_saving_eur"] == 3.2 and blk["plan_t0"] == t0
    # own use never asks for grid charging
    h.states_["number.mpc_heating_battery_trading"] = "0"
    assert h._battery_block(CFG)["cmd"]["grid_charge"] is False


def test_block_beyond_the_plan_holds():
    h = Host({"sensor.soc": "50", "sensor.price": "0.25"}, {"outlook": _outlook(time.time() - 100 * 3600)})
    blk = h._battery_block(CFG)
    assert blk["now"]["power_w"] == 0 and blk["now"]["reason"] is None


def test_ledger_tracks_source_and_cost_over_cycles():
    h = Host({"sensor.soc": "20", "sensor.price": "0.30", "sensor.pv": "0", "sensor.house": "500"}, {"outlook": _outlook(time.time())})
    h._battery_block(CFG)                                          # first reading: 2 kWh at 0.30
    led = h._track["battery_ledger"]
    assert abs(led["kwh"] - 2.0) < 1e-9 and abs(led["eur"] - 0.6) < 1e-9
    # +3 kWh from the sun (PV above the house use): valued at the sell price given up (0.05)
    h.states_.update({"sensor.soc": "50", "sensor.pv": "4000"})
    h._battery_block(CFG)
    led = h._track["battery_ledger"]
    assert abs(led["kwh"] - 5.0) < 1e-9 and abs(led["eur"] - (0.6 + 0.15)) < 1e-9 and abs(led["solar_kwh"] - 3.0) < 1e-9
    # +2 kWh from the grid at night at 0.10
    h.states_.update({"sensor.soc": "70", "sensor.pv": "0", "sensor.price": "0.10"})
    blk = h._battery_block(CFG)
    assert abs(h._track["battery_ledger"]["eur"] - 0.95) < 1e-9
    v = blk["value"]
    assert v["kwh"] == 7.0 and abs(v["avg_cost_eur_kwh"] - round(0.95 / 7.0, 3)) < 1e-9
    assert v["solar_share"] == round(3.0 / 7.0, 2) and v["value_sell_eur"] == round(7.0 * 0.95 * 0.05, 2)
    # discharge keeps the average cost
    h.states_["sensor.soc"] = "35"
    h._battery_block(CFG)
    led = h._track["battery_ledger"]
    assert abs(led["kwh"] - 3.5) < 1e-9 and abs(led["eur"] / led["kwh"] - 0.95 / 7.0) < 1e-9


def test_ledger_waits_for_a_price_and_repairs_a_zero_basis():
    h = Host({"sensor.soc": "40"}, {"outlook": _outlook(time.time())})
    h._battery_block(CFG)                                          # price not loaded yet (restart)
    assert "battery_ledger" not in h._track
    h._track["battery_ledger"] = {"kwh": 4.0, "eur": 0.0, "solar_kwh": 0.0, "grid_kwh": 4.0}
    h._track["battery_last_kwh"] = 4.0
    h.states_["sensor.price"] = "0.20"
    blk = h._battery_block(CFG)
    assert abs(blk["value"]["avg_cost_eur_kwh"] - 0.2) < 1e-9


def test_backup_mode_end_to_end():
    now = time.time()
    h = Host({"sensor.soc": "60", "sensor.price": "0.25", "binary_sensor.grid": "off",
              "switch.mpc_heating_battery_control": "on"}, {"outlook": _outlook(now)})
    cfg = dict(CFG, grid_status="binary_sensor.grid", backup_setpoint=18.0)
    assert h._backup_adjust([21.0, 20.5, None], cfg) == [18.0, 18.0, None]
    blk = h._battery_block(cfg)
    assert blk["backup"]["active"] and blk["cmd"] is None          # the inverter runs the house
    assert blk["now"]["reason"].startswith("backup:")
    assert blk["backup"]["hours_left"] == int(6.0 * 0.95 / 0.8)   # 6 kWh at 800 W after losses
    # a sensor with its own down state
    h2 = Host({"sensor.grid": "Off-Grid"})
    assert h2._grid_down({"grid_status": "sensor.grid", "grid_down_state": ["off-grid", "island"]}) is True
    assert Host({})._grid_down({}) is None and Host({})._grid_down({"grid_status": "sensor.x"}) is None


# ------------------------------------------------------------------ the 7-day ensemble
HOUSE = {"rooms": [{"id": "living", "name": "Woonkamer", "floor": 0, "controlled": True, "climate": "climate.living",
                    "envelope": 14.8, "solar": 0.3, "internal": 0.3, "emitter": 80.0, "neighbours": []}],
         "zones": [{"id": "living", "name": "Woonkamer", "climate": "climate.living", "floor": 0,
                    "envelope": 14.8, "solar": 0.3, "internal": 0.3, "emitter": 80.0}],
         "uncontrolled": [], "attic_sensors": [], "notes": []}


def _ens_ctx(battery=None, sell=None):
    p, plant = plan.build_model(HOUSE, 2.9, 1.0)
    est = mc.Estimator(p)
    est.init(np.array([20.0]))
    N = ens.DAYS * 96
    t0 = (time.time() // 3600) * 3600
    grid = t0 + np.arange(N) * 900.0
    hh = (np.arange(N) // 4) % 24
    price = np.where((hh >= 1) & (hh <= 5), 0.10, np.where((hh >= 17) & (hh <= 20), 0.40, 0.25)).astype(float)
    n_plan = 36 * 4
    return {"grid": grid, "n_plan": n_plan, "sp_plan": np.full((n_plan, mc.NC), 20.0), "sup_plan": np.full(n_plan, 35.0),
            "sp_base": np.full(mc.NC, 20.0), "sup_base": 35.0, "T_o": np.full(N, 3.0), "no_fc": np.zeros(N, bool),
            "att_off": np.full(N, 5.0), "I": np.full(N, 200.0), "Qv": np.zeros(N), "price": price,
            "price_lo": None, "price_hi": None, "price_known": None, "pv50": None, "pv10": None, "pv90": None,
            "dhw_P": np.zeros(N), "ev": np.zeros(N), "sysd": (est.Ad, est.Bd), "p": p, "plant": plant,
            "x0": np.asarray(est.T, float), "d0": np.asarray(est.d, float), "Pdd": np.full(mc.NZ, 100.0),
            "sd_b": np.zeros(mc.NZ), "zones": [{"id": "living", "name": "Woonkamer"}],
            "cfg": {"battery_capacity_kwh": 10, "survival_temp": 17.0, "essential_load_w": 300},
            "cal": {}, "battery_soc": 50.0, "battery": battery, "sell": sell, "snap_strength": 0.0}


def test_ensemble_battery_plan_with_reasons_and_tradeoff():
    s = b.settings({"battery_capacity_kwh": 10, "battery_safety_pct": 20, "battery_trading": 0.5})
    ctx = _ens_ctx(battery=s, sell=None)
    ctx["sell"] = np.asarray(ctx["price"]) - 0.08
    out = ens.run(mc, ctx, members=6, seed=1)
    bat = out["battery"]
    H = len(bat["plan_w"])
    assert H >= 24 * 6 and len(bat["reasons"]) == H and len(bat["buy_h"]) == H and len(bat["sell_h"]) == H
    assert min(bat["soc_kwh"]) >= 2.0 - 1e-6                       # never below the safety target
    assert bat["week_saving_eur"] >= 0 and bat["trading"] == 0.5
    pts = bat["tradeoff"]["points"]
    assert len(pts) == 20 and {p["safety_pct"] for p in pts} == {10.0, 30.0, 60.0, 80.0}
    assert bat["tradeoff"]["current"] == {"trading": 0.5, "safety_pct": 20.0}
    # more safety keeps more energy at the same trading
    by = {(p["trading"], p["safety_pct"]): p for p in pts}
    assert by[(0.5, 60.0)]["kept_kwh"] >= by[(0.5, 10.0)]["kept_kwh"]
    assert isinstance(out.get("flex_windows"), list) and out["flex_windows"]
    # 1.9.1: an earlier sweep is reused (with the current setting), not re-run
    ctx2 = dict(ctx, battery=b.settings({"battery_capacity_kwh": 10, "battery_safety_pct": 30, "battery_trading": 1.0}),
                battery_tradeoff=bat["tradeoff"])
    tr2 = ens.run(mc, ctx2, members=6, seed=1)["battery"]["tradeoff"]
    assert tr2["reused"] and tr2["points"] == pts and tr2["current"] == {"trading": 1.0, "safety_pct": 30.0}
    from moprecont.engine import EngineCore as MPCEngine
    now = float(bat["tradeoff"]["t"])
    assert MPCEngine._fresh_tradeoff({"battery": bat}, now + 3600, {}) is bat["tradeoff"]
    assert MPCEngine._fresh_tradeoff({"battery": bat}, now + 7 * 3600, {}) is None


def test_ensemble_without_settings_keeps_the_simple_plan():
    out = ens.run(mc, _ens_ctx(battery=None), members=6, seed=1)
    bat = out["battery"]
    assert bat and "reasons" not in bat and "plan_w" in bat


# ------------------------------------------------------------------ health level 5
def _get(states):
    def g(e, attribute=None):
        v = states.get(e)
        if v is None:
            return None
        if attribute:
            return (v[1] if isinstance(v, tuple) else {}).get(attribute)
        return v[0] if isinstance(v, tuple) else v
    return g


def test_level_five_needs_battery_control_pv_and_ev():
    st = {"climate.a": ("heat", {"hvac_action": "idle"}), "climate.b": ("heat", {"hvac_action": "heating"}),
          "sensor.t": "5", "sensor.hp": "800", "sensor.cap": "6", "sensor.out": "35", "sensor.hz": "40",
          "number.sup": "35", "sensor.vent": "100", "sensor.sun": "200", "sensor.int": "100",
          "sensor.price": ("0.2", {"forecast": [1]}), "sensor.soc": "50", "sensor.pv": "1000", "sensor.ev": "0",
          "number.bat_w": "0"}
    cfg = {"t_out": "sensor.t", "hp_power": "sensor.hp", "hp_capacity_kw": "sensor.cap", "hp_outlet": "sensor.out",
           "hp_compressor": "sensor.hz", "supply_setpoint": "number.sup", "ventilation": "sensor.vent",
           "solar_gain": "sensor.sun", "internal_gains": "sensor.int", "price": "sensor.price",
           "battery_soc": "sensor.soc", "battery_capacity_kwh": 32, "pv": "sensor.pv",
           "extras": {"ev": {"plan": "sensor.ev"}, "battery": {"power": "number.bat_w"}}}
    zones = [{"id": "a", "name": "A", "climate": "climate.a"}, {"id": "b", "name": "B", "climate": "climate.b"}]
    r = health.detect(cfg, zones, get_state=_get(st))
    assert r["level"] == 5 and r["next"] == [] and 5 in r["level_text"]
    cfg2 = dict(cfg, extras={"ev": {"plan": "sensor.ev"}})          # battery not controllable
    r2 = health.detect(cfg2, zones, get_state=_get(st))
    assert r2["level"] == 4 and "Batterij-vermogen (schrijven)" in r2["next"]


def test_a_failed_outlook_is_retried_next_cycle():
    h = Host({})
    h._act = {"outlook": {"t": 1, "error": "nog geen plan/model"}, "outlook_t": time.time()}
    ran = []
    h.run_outlook = lambda cfg: ran.append(1) or {"t": 2}
    summary = {}
    h._maybe_outlook({}, summary)
    assert ran == [1] and summary["outlook"] == {"t": 2}
    h._maybe_outlook({}, summary)                                  # a good one is kept for the hour
    assert ran == [1]


def _bp(t0, n=48):
    o = _outlook(t0, n)
    bp = o["battery"]
    bp.update(buy_h=o["price"]["p50"], sell_h=[0.05] * n, load_h=[800.0] * n, pv_h=[0.0] * n, ev_h=[0.0] * n,
              dhw_h=[0.0] * n, heat_price_h=[0.07] * n, soc_kwh=[5.0] * n)
    return o


def test_joint_price_replaces_the_grid_price_in_the_heat_plan():
    t0 = int(time.time() // 3600 * 3600)
    h = Host({"switch.mpc_heating_battery_control": "on"}, {"outlook": _bp(t0)})
    grid = t0 + np.arange(8) * 900.0
    out = h._joint_price({}, {"price": np.full(8, 0.3)}, grid)
    assert np.allclose(out["price"], 0.07) and np.allclose(out["price_grid"], 0.3)
    assert h._joint_price({"battery_joint": False}, {"price": np.full(8, 0.3)}, grid)["price"][0] == 0.3
    assert Host({})._joint_price({}, {"price": np.full(8, 0.3)}, grid)["price"][0] == 0.3
    # battery control off (Cende: battery not wired to the house yet): the heat plan sees the grid price
    off = Host({"switch.mpc_heating_battery_control": "off"}, {"outlook": _bp(t0)})
    assert off._joint_price({}, {"price": np.full(8, 0.3)}, grid)["price"][0] == 0.3


def test_storm_raises_the_floor_signal():
    h = Host({"binary_sensor.knmi": "on"})
    assert h._storm_strength({"storm_warning": "binary_sensor.knmi"}) == 1.0
    assert Host({})._storm_strength({}) == 0.0
    h2 = Host({})
    h2._weather_attrs = lambda cfg: {"forecast": [{"datetime": time.strftime("%Y-%m-%dT%H:00:00+00:00", time.gmtime(time.time() + 7200)),
                                                   "wind_speed": 95}]}
    assert h2._storm_strength({}) >= 0.9


def test_block_replans_every_cycle_with_next_changes_and_backup_time():
    now = time.time()
    t0 = int(now // 3600 * 3600)
    h = Host({"sensor.soc": "20", "sensor.price": "0.25", "sensor.house": "1500", "sensor.pv": "0"}, {"outlook": _bp(t0)})
    blk = h._battery_block(CFG)
    assert blk["replan"] is True and blk["next"] and blk["next"][0]["dir"] in ("charge", "discharge", "hold")
    assert blk["backup_hours_now"] == int(2.0 * 0.95 / 0.8)
    assert blk["now"]["reason"]


def test_today_money_and_grid_meter_source():
    t0 = int(time.time() // 3600 * 3600)
    cfg = dict(CFG, grid_power="sensor.grid")
    h = Host({"sensor.soc": "50", "sensor.price": "0.30", "sensor.grid": "-800"}, {"outlook": _bp(t0)})
    h._battery_block(cfg)                                      # 5 kWh at 0.30
    h.states_["sensor.soc"] = "70"                              # +2 kWh while exporting: from the sun
    h._battery_block(cfg)
    assert abs(h._track["battery_ledger"]["solar_kwh"] - 2.0) < 1e-9
    h.states_.update({"sensor.soc": "60", "sensor.grid": "300", "sensor.price": "0.40"})   # -1 kWh covering the house
    blk = h._battery_block(cfg)
    td = blk["today"]
    avg = (5 * 0.30 + 2 * 0.05) / 7
    assert abs(td["saved_eur"] - round(0.95 * 0.40 - avg, 2)) < 0.011 and td["discharged_kwh"] == 1.0


def test_discharge_is_split_between_own_use_and_export():
    t0 = int(time.time() // 3600 * 3600)
    cfg = dict(CFG, grid_power="sensor.grid", feed_in_price=0.10)
    h = Host({"sensor.soc": "50", "sensor.price": "0.30", "sensor.grid": "300"}, {"outlook": _outlook(t0)})
    h._battery_block(cfg)
    h.states_.update({"sensor.soc": "40", "sensor.price": "0.40", "sensor.grid": "-800"})
    h._track["battery_last_t"] = time.time() - 900.0
    td = h._battery_block(cfg)["today"]
    own_kwh, export_kwh, out_kwh, cost = 0.75, 0.20, 0.95, 0.30
    expected_saved = own_kwh * 0.40 - cost * own_kwh / out_kwh
    expected_sold = export_kwh * 0.10 - cost * export_kwh / out_kwh
    assert abs(td["saved_eur"] - expected_saved) < 0.011
    assert abs(td["sold_eur"] - expected_sold) < 0.011
    assert abs(td["saved_eur"] + td["sold_eur"] - 0.02) < 0.011
    assert td["discharged_kwh"] == 1.0


def test_grid_power_sums_tariff_meters_and_subtracts_export():
    h = Host({"sensor.p_t1": _St("0.4", {"unit_of_measurement": "kW"}), "sensor.p_t2": _St("300", {"unit_of_measurement": "W"}),
              "sensor.e_t1": _St("0", {"unit_of_measurement": "W"}), "sensor.e_t2": _St("1.2", {"unit_of_measurement": "kW"})})
    cfg = {"grid_power": ["sensor.p_t1", "sensor.p_t2"], "grid_export": ["sensor.e_t1", "sensor.e_t2"]}
    assert h._grid_w(cfg) == 400.0 + 300.0 - 1200.0
    assert h._grid_w({"grid_power": "sensor.p_t2"}) == 300.0
    assert h._grid_w({}) is None
    h.states_["sensor.p_t1"] = _St("unavailable")
    assert h._grid_w(cfg) == 300.0 - 1200.0                 # an unavailable tariff meter is skipped


def test_heat_pump_frequency_is_optional():
    from moprecont import fitdata
    P = np.array([100.0, 800.0, np.nan, 250.0])
    rc = fitdata.run_col({"P": P}, {})
    assert list(rc[:2]) == [0.0, 30.0] and np.isnan(rc[2]) and rc[3] == 0.0
    assert list(fitdata.run_col({"P": P}, {"hp_running_w": 50})[:2]) == [30.0, 30.0]
    assert list(fitdata.run_col({"comp": [0, 45], "P": [900, 900]})) == [0.0, 45.0]   # frequency wins
    assert fitdata.run_col({}) is None
    c = fitdata.caps({"hp_outlet": "sensor.o", "hp_power": "sensor.p"})
    assert c["hp_internal"] is True
    # health: level 3 without a compressor sensor
    st = {"climate.a": ("heat", {"hvac_action": "idle"}), "climate.b": ("heat", {"hvac_action": "heating"}),
          "sensor.t": "5", "sensor.hp": "800", "sensor.cap": "6", "sensor.out": "35", "number.sup": "35"}
    cfg = {"t_out": "sensor.t", "hp_power": "sensor.hp", "hp_capacity_kw": "sensor.cap", "hp_outlet": "sensor.out",
           "supply_setpoint": "number.sup"}
    r = health.detect(cfg, [{"id": "a", "name": "A", "climate": "climate.a"}, {"id": "b", "name": "B", "climate": "climate.b"}],
                      get_state=_get(st))
    assert r["level"] >= 3 and not any("Compressor" in n for n in r["next"])


def _checks(cfg, states, bat=None):
    out = []
    health.electric_checks(out, cfg, lambda e: states.get(e), bat or {}, {})
    return {c["id"]: c for c in out}


def test_electric_sanity_checks():
    c = _checks({"battery_capacity_kwh": 32}, {})
    assert c["battery_soc"]["status"] == "warn"                                   # no charge entity
    c = _checks({"battery_capacity_kwh": 32, "battery_soc": "sensor.soc"}, {"sensor.soc": "19200"})
    assert c["battery_soc"]["status"] == "fail"                                   # Wh, not %
    c = _checks({"battery_capacity_kwh": 32000, "battery_soc": "sensor.soc"}, {"sensor.soc": "50"})
    assert c["battery_cap"]["status"] == "warn"
    c = _checks({"battery_capacity_kwh": 32, "battery_soc": "sensor.soc"}, {"sensor.soc": "50"})
    assert c["battery_soc"]["status"] == "ok"
    c = _checks({}, {}, {"control": True})
    assert c["battery_control"]["status"] == "warn"
    c = _checks({"extras": {"battery": {"power": "number.p"}}}, {}, {"control": True})
    assert c["battery_follow"]["status"] == "info"
    c = _checks({}, {}, {"price_now": 0.20, "sell_now": 0.30})
    assert c["sell_price"]["status"] == "warn"
    st = {"sensor.g": "2000", "sensor.pv": "4000", "sensor.h": "500"}
    c = _checks({"grid_power": "sensor.g", "pv": "sensor.pv", "house_power": "sensor.h"}, st)
    assert c["grid_power"]["status"] == "warn" and "teken" in c["grid_power"]["title"]
    st["sensor.g"] = "-3500"
    assert "grid_power" not in _checks({"grid_power": "sensor.g", "pv": "sensor.pv", "house_power": "sensor.h"}, st)
    c = _checks({"grid_status": "binary_sensor.grid"}, {"binary_sensor.grid": "unavailable"})
    assert c["grid_status"]["status"] == "warn"
    c = _checks({"compare_load": "sensor.hafo"}, {}, {"compare": {}})
    assert c["compare_load"]["status"] == "info"


def test_backup_ends_when_grid_status_is_removed_but_not_when_unreadable():
    """Cende 2026-12-12: the inverter showed 'no grid' before it was wired to the grid; removing
    grid_status in the options must end backup mode. An unreadable entity keeps it on."""
    h = Host({"binary_sensor.grid": "off"})
    cfg = dict(CFG, grid_status="binary_sensor.grid", backup_setpoint=18.0)
    assert h._backup_adjust([21.0], cfg) == [18.0]
    assert h._backup_adjust([21.0], dict(cfg, grid_status="sensor.gone")) == [18.0]
    assert h._backup_adjust([21.0], dict(CFG, backup_setpoint=18.0)) == [21.0]
    assert h._act["backup"]["active"] is False and "ended" in h._act["backup"]


def test_health_flags_an_energy_counter_as_grid_power():
    """Cende 2026-12-13: grid_power was the meter's kWh counter (12229 kWh read as 12 MW import)."""
    from moprecont import health
    st = {"sensor.kwh": ("12229.9", "kWh"), "sensor.w": ("800", "W")}

    def gs(e, attr=None):
        v = st.get(e)
        if v is None:
            return None
        return v[1] if attr == "unit_of_measurement" else v[0]
    out = []
    health.electric_checks(out, {"grid_power": ["sensor.kwh"]}, gs, None, None)
    c = [x for x in out if x["id"] == "grid_power"]
    assert c and c[0]["status"] == "error" and "sensor.kwh" in c[0]["detail"]
    out = []
    health.electric_checks(out, {"grid_power": ["sensor.w"]}, gs, None, None)
    assert not [x for x in out if x["id"] == "grid_power"]


def test_battery_schedule_joins_quarters_and_hours():
    from moprecont.engine import EngineCore
    s = {"cap": 10.0}
    t0 = 1_800_000_000 - 1_800_000_000 % 3600
    short = {"plan_w": [1000, 1000, 0, 0], "t": [t0 + 900 * k for k in range(4)],
             "soc_kwh": [5, 5.25, 5.5, 5.5, 5.5], "floor_kwh": [1] * 4, "grid_w": [1200, 1200, 0, 0]}
    bp = {"plan_w": [0, -500, -500] + [0] * 30, "soc_kwh": [5, 5, 4.5, 4] + [4] * 30, "floor_kwh": [1] * 33,
          "grid_w": [0] * 33}
    sc = EngineCore._battery_schedule(s, bp, short, 0, t0)
    assert sc["dt"][:4] == [900] * 4 and sc["t"][4] == t0 + 3600 and sc["dt"][4] == 3600
    assert sc["p"][4] == -500 and sc["soc"][4] == 45.0 and sc["soc"][1] == 55.0
    assert sc["t"][-1] < t0 + 26 * 3600
    assert EngineCore._battery_schedule(s, {}, None, 0, t0) is None


def test_step_targets_for_time_of_use_inverters():
    from moprecont.engine import EngineCore
    s = {"cap": 20.0}
    short = {"soc_kwh": [10.0, 10.5, 11.0], "floor_kwh": [4.0, 4.0], "grid_w": [2100, 0]}
    assert EngineCore._step_targets(s, {}, short, 5) == {"soc_next_pct": 52.5, "floor_pct": 20.0, "grid_w": 2100}
    bp = {"soc_kwh": [1.0, 2.0, 3.0], "floor_kwh": [2.0, 2.0, 2.0]}
    assert EngineCore._step_targets(s, bp, None, 1) == {"soc_next_pct": 15.0, "floor_pct": 10.0}
    assert EngineCore._step_targets(s, {}, None, 0) == {}


def test_sell_follows_buy_forecast_when_feed_in_has_none():
    """1.10.2: a feed-in entity with only a current price (EnergyZero current hour) follows the buy
    price forecast from its own value instead of staying flat."""
    import types
    from moprecont.engine import EngineCore
    t0 = 1_800_000_000.0
    grid = np.arange(t0, t0 + 6 * 3600, 3600.0)
    buy_fc = [{"start": t0 + 3600 * k, "value": v} for k, v in enumerate([0.27, 0.28, 0.40, 0.48, 0.30, 0.25])]
    states = {"sensor.buy": types.SimpleNamespace(state="0.27", attributes={"forecast": buy_fc}),
              "sensor.sell": types.SimpleNamespace(state="0.16", attributes={"unit_of_measurement": "EUR/kWh"})}
    eng = types.SimpleNamespace(_track={}, _st=lambda e: states.get(e))
    for name in ("_sell_now", "_sell_series", "_sell_slope"):
        setattr(eng, name, types.MethodType(getattr(EngineCore, name), eng))
    eng._has_price_forecast = EngineCore._has_price_forecast
    cfg = {"feed_in_entity": "sensor.sell", "price": "sensor.buy"}
    ss = eng._sell_series(cfg, grid)
    assert np.allclose(ss, [0.16, 0.17, 0.29, 0.37, 0.19, 0.14]), ss
    assert eng._sell_info["derived"] and eng._sell_info["slope"] == 1.0
    # a feed-in entity with its own forecast is used as is
    states["sensor.sell"].attributes = {"forecast": [{"start": t0 + 3600 * k, "value": 0.1 * k} for k in range(6)]}
    assert np.allclose(eng._sell_series(cfg, grid), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    # 1.10.3: the plan's own buy series (HeatMind's price model) leads, also when the price entity is flat
    states["sensor.sell"].attributes = {}
    states["sensor.buy"].attributes = {"forecast": [{"start": t0 + 3600 * k, "value": 0.27} for k in range(6)]}
    plan_buy = np.array([0.27, 0.30, 0.45, 0.47, 0.33, 0.26])
    ss = eng._sell_series(cfg, grid, buy=plan_buy)
    assert np.allclose(ss, [0.16, 0.19, 0.34, 0.36, 0.22, 0.15]), ss
    # no feed-in entity: the fixed price, flat
    assert np.allclose(eng._sell_series({"feed_in_price": 0.07}, grid), 0.07)
