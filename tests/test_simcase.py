import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from moprecont import simcase


def test_default_case_and_legacy_roundtrip():
    case = simcase.default_case()
    assert case["schema_version"] == 1
    assert case["devices"]["battery"]["profile"] == "generic_power"
    assert case["devices"]["ev"]["mode"] == "cheapest"
    assert all(not case["devices"][name]["enabled"]
               for name in ("dhw", "ventilation", "cooling", "blinds"))
    assert "battery_mode" not in case["goals"]
    assert "ev_mode" not in case["goals"]
    legacy = simcase.legacy_goals(case)
    assert legacy["battery_mode"] == "bill"
    assert legacy["ev_mode"] == "cheapest"
    assert legacy["setpoints"]["Living room"] == 21.0
    assert simcase.normalize_case(legacy) == case


def test_canonical_case_preserves_goal_defaults_and_maps_legacy_battery_fields():
    case = simcase.normalize_case({
        "schema_version": 1,
        "case_id": "research.a",
        "scenario": "custom_cold_week",
        "goals": {"setpoints": {"Living room": 22.5}, "battery_mode": "arbitrage"},
        "devices": {"battery": {"profile": "deye_sun", "safety_pct": 25}},
    })
    assert case["case_id"] == "research.a"
    assert case["goals"]["setpoints"]["Living room"] == 22.5
    assert case["goals"]["setpoints"]["kitchen"] == 21.0
    assert case["devices"]["battery"]["mode"] == "arbitrage"
    assert case["devices"]["battery"]["safety_pct"] == 25.0
    assert simcase.profiles()["deye_sun"]["driver"] == "slots"


@pytest.mark.parametrize("patch,message", [
    ({"schema_version": 2}, "schema_version"),
    ({"case_id": "bad id"}, "case_id"),
    ({"devices": {"battery": {"profile": "unknown"}}}, "profile"),
    ({"devices": {"battery": {"mode": "invalid"}}}, "mode"),
    ({"devices": {"battery": {"safety_pct": 101}}}, "safety_pct"),
    ({"devices": {"battery": {"capacity_kwh": 20}}}, "read-only"),
    ({"devices": {"battery": {"reserve_ev_kwh": 8, "reserve_flex_kwh": 3}}}, "reserves"),
    ({"devices": {"battery": {"profile": "deye_sun", "slot_count": 7}}}, "slot_count"),
    ({"devices": {"battery": {"max_charge_w": True}}}, "finite number"),
    ({"devices": {"battery": {"enabled": "on"}}}, "boolean"),
    ({"devices": {"battery": {"typo": 1}}}, "unknown battery fields"),
    ({"devices": {"ev": {"mode": "invalid"}}}, "ev.mode"),
    ({"devices": {"ev": {"target_pct": 101}}}, "target_pct"),
    ({"devices": {"ev": {"min_pct": 91}}}, "min_pct exceeds"),
    ({"devices": {"ev": {"ready": "25:00"}}}, "ev.ready"),
    ({"devices": {"ev": {"days": [True]}}}, "ev.days"),
    ({"devices": {"ev": {"enabled": "on"}}}, "ev.enabled"),
    ({"devices": {"ev": {"connected": "yes"}}}, "ev.connected"),
    ({"devices": {"ev": {"price_cap": "high"}}}, "finite number"),
    ({"devices": {"ev": {"typo": 1}}}, "unknown ev fields"),
    ({"devices": {"dhw": {"min_c": 61}}}, "min_c exceeds"),
    ({"devices": {"dhw": {"ready_by": "25:00"}}}, "dhw.ready_by"),
    ({"devices": {"dhw": {"typo": 1}}}, "unknown dhw fields"),
    ({"devices": {"ventilation": {"levels": [20, 20]}}}, "strictly increasing"),
    ({"devices": {"cooling": {"supply_min": 21}}}, "supply_min exceeds"),
    ({"devices": {"blinds": {"zone": "Living Room"}}}, "blinds.zone"),
    ({"devices": {"typo": {}}}, "only battery, ev, dhw"),
    ({"unexpected": 1, "goals": {}}, "unknown case fields"),
])
def test_invalid_cases_are_rejected(patch, message):
    raw = simcase.default_case()
    for key, value in patch.items():
        if key == "devices" and isinstance(value, dict):
            for device, settings in value.items():
                if device in raw["devices"] and isinstance(settings, dict):
                    raw["devices"][device].update(settings)
                else:
                    raw["devices"][device] = settings
        else:
            raw[key] = value
    with pytest.raises(ValueError, match=message):
        simcase.normalize_case(raw)


def test_non_object_case_is_rejected():
    with pytest.raises(ValueError, match="JSON object"):
        simcase.normalize_case([])


def test_engine_config_uses_case_values():
    case = simcase.normalize_case({"devices": {"battery": {
        "max_charge_w": 3000, "max_discharge_w": 4000,
        "mode": "own_use", "safety_pct": 30, "reserve_ev_kwh": 2,
        "reserve_flex_kwh": 1, "backup_hours": 4, "grid_cap_w": 8000,
        "ev_from_battery": False,
    }}})
    cfg = simcase.engine_config(case)
    assert cfg["battery_capacity_kwh"] == 10.0
    assert cfg["battery_max_w"] == 3000.0
    assert cfg["battery_max_discharge_w"] == 4000.0
    assert cfg["battery_mode"] == "own_use"
    assert cfg["battery_safety_pct"] == 30.0
    assert cfg["battery_reserve_ev_kwh"] == 2.0
    assert cfg["battery_reserve_flex_kwh"] == 1.0
    assert cfg["battery_backup_hours"] == 4.0
    assert cfg["battery_grid_cap_w"] == 8000.0
    assert cfg["battery_ev_from_battery"] is False


def test_ev_case_legacy_roundtrip_engine_config_and_bounded_telemetry():
    case = simcase.normalize_case({
        "ev_mode": "now", "ev_target": 80, "ev_min": 30, "ev_ready": "06:45",
        "ev_days": [True, False, True, False, True, False, False],
        "ev_opportunistic": 65, "ev_cheap_price": 0.12, "ev_price_cap": 0.25,
        "ev_connected": False,
    })
    ev = case["devices"]["ev"]
    assert ev["mode"] == "now"
    assert ev["target_pct"] == 80.0
    assert ev["days"] == [True, False, True, False, True, False, False]
    assert ev["connected"] is False
    assert simcase.engine_config(case)["extras"]["ev"]["price_cap"] == 0.25
    legacy = simcase.legacy_goals(case)
    assert legacy["ev_ready"] == "06:45"
    assert legacy["ev_connected"] is False
    assert simcase.normalize_case(legacy) == case
    old_base = simcase.default_case()
    del old_base["devices"]["ev"]
    merged = simcase.normalize_case({"goals": {"ev_target": 75}}, old_base)
    assert merged["devices"]["ev"]["target_pct"] == 75.0
    assert merged["devices"]["ev"]["mode"] == "cheapest"
    result = simcase.ev_telemetry(case, {
        "mode": "now", "control": True, "connected": False, "soc": 34.8,
        "amps_cmd": 0, "amps_set": 10.4, "power_w": 7200,
        "charge": {"reason": "not connected", "need_kwh": 0},
        "plan": [{"t": 1, "w": 7200}], "steps": [{"t": 1, "a": 16}],
    })
    assert result["settings"]["target_pct"] == 80.0
    assert result["engine"]["amps_set"] == 10.4
    assert result["charge"]["reason"] == "not connected"
    assert "plan" not in result["engine"]
    assert "steps" not in result["engine"]


def test_capability_mapping_digest_and_bounded_telemetry():
    case = simcase.normalize_case({"devices": {
        "dhw": {"enabled": True, "min_c": 46, "ready_by": "19:00", "showers": 3},
        "ventilation": {"enabled": True, "air_mode": "Ruim", "co2_guard_ppm": 900},
        "cooling": {"enabled": True, "cv_mode": "Koelen", "dew_margin_k": 2.5},
        "blinds": {"enabled": True, "zone": "bedroom", "shade_tout": 17},
    }})
    entities = {
        "dhw": {"entity": "number.dhw", "toggle": "switch.dhw", "tank": "sensor.tank"},
        "ventilation": {"entity": "fan.vent", "co2": "sensor.co2",
                        "co2_guard": ["sensor.co2"], "rh_guard": "sensor.rh"},
        "cooling": {"climate": "climate.hp", "t_indoor": "sensor.indoor",
                    "rh_indoor": "sensor.rh", "cv_modus": "select.cv"},
        "blinds": {"entity": "cover.blinds", "toggle": "switch.blinds"},
    }
    cfg = simcase.engine_config(case, entities)
    assert cfg["extras"]["boiler"]["min"] == 46.0
    assert cfg["extras"]["boiler"]["ready_by"] == "19:00"
    assert cfg["extras"]["boiler"]["tank"] == "sensor.tank"
    assert cfg["extras"]["fan"]["co2_guard_ppm"] == 900.0
    assert cfg["extras"]["fan"]["co2_guard"] == ["sensor.co2"]
    assert cfg["extras"]["cooling"]["enabled"] is True
    assert cfg["extras"]["cooling"]["cv_modus"] == "select.cv"
    assert cfg["extras"]["blinds"]["zone"] == "bedroom"
    changed = simcase.normalize_case(case)
    changed["devices"]["blinds"]["shade_tout"] = 18
    assert simcase.case_digest(case) != simcase.case_digest(changed)
    telemetry = simcase.capability_telemetry(case, {
        "fan": {"level": 100, "current": 35, "reason": "CO2", "plan": list(range(96))},
        "boiler": {
            "sp": 55, "current": 50, "reason": "price", "sp_series": [55] * 96,
            "tank_pred": [50] * 96, "plan": [{"sp": 55}] * 8,
            "showers": {"kwh": 2.2, "events": [1, 2, 3]},
            "deadline": {"why": "ready", "tank_pred": [50] * 96, "target": 45},
        },
    })
    assert set(telemetry) == {"dhw", "ventilation", "cooling", "blinds"}
    assert telemetry["ventilation"]["engine"]["plan_len"] == 96
    assert len(telemetry["ventilation"]["engine"]["plan_head"]) == 24
    boiler = telemetry["dhw"]["engine"]
    assert "sp_series" not in boiler and "tank_pred" not in boiler
    assert "tank_pred" not in boiler["deadline"]
    assert boiler["deadline"]["target"] == 45
    assert telemetry["cooling"]["engine"] is None
    with pytest.raises(ValueError, match="entities.dhw.entity"):
        simcase.engine_config(case)


def _schedule(now, rows):
    return {
        "t": [now + 3600 * k for k in range(len(rows))],
        "dt": [3600] * len(rows),
        "p": [row[0] for row in rows],
        "soc": [row[1] for row in rows],
        "floor": [20.0] * len(rows),
        "grid": [row[2] for row in rows],
    }


def _now():
    return time.mktime((2026, 1, 1, 2, 0, 0, 0, 0, -1))


def test_power_command_and_control_off():
    case = simcase.default_case()
    output = {"cmd": {"power_w": 1234, "min_soc_pct": 20, "grid_charge": True}}
    command = simcase.device_command(case, output)
    assert command["command"] == {"power_w": 1234, "min_soc_pct": 20, "grid_charge": True}
    case["devices"]["battery"]["charge_positive"] = False
    assert simcase.device_command(case, output)["command"]["power_w"] == -1234
    case["devices"]["battery"]["enabled"] = False
    assert simcase.device_command(case, output)["reason"] == "control_off"


def test_engine_control_off_blocks_command_even_when_case_is_enabled():
    case = simcase.default_case()
    output = {"control": False, "cmd": {"power_w": 1234}}
    assert simcase.device_command(case, output)["reason"] == "control_off"


def test_deye_slots_cover_every_program_and_use_device_labels():
    now = _now()
    rows = [(3000, 60 + 5 * k, 3500) for k in range(3)] + [(0, 75, 300)] * 21
    case = simcase.normalize_case({"devices": {"battery": {"profile": "deye_sun"}}})
    output = {"soc_pct": 55, "cmd": {"schedule": _schedule(now, rows)}}
    result = simcase.device_command(case, output, now=now + 60)
    command = result["command"]
    assert result["driver"] == "slots"
    assert 1 <= command["active_slot"] <= len(command["slots"])
    assert len(command["slots"]) <= 6
    assert [row["slot"] for row in command["slots"]] == list(range(1, len(command["slots"]) + 1))
    assert {row["charging"] for row in command["slots"]} <= {"Grid", "Disabled"}
    assert any(row["charging"] == "Grid" for row in command["slots"])
    assert any(row["charging"] == "Disabled" for row in command["slots"])
    assert command["work_mode"] == "Zero Export To CT"


def test_deye_sell_uses_export_work_mode():
    now = _now()
    rows = [(-2000, 55, -1500)] + [(0, 55, 300)] * 23
    case = simcase.normalize_case({"devices": {"battery": {"profile": "deye_sun"}}})
    output = {"soc_pct": 60, "cmd": {"power_w": -2000, "schedule": _schedule(now, rows)}}
    command = simcase.device_command(case, output, now=now + 60)["command"]
    assert command["work_mode"] == "Sell First"
    assert command["slots"][command["active_slot"] - 1]["action"] == "sell"
    output["cmd"]["power_w"] = 0
    command = simcase.device_command(case, output, now=now + 60)["command"]
    assert command["work_mode"] == "Zero Export To CT"
    assert command["slots"][command["active_slot"] - 1]["action"] == "sell"


def test_reserve_command_and_telemetry_readback():
    now = _now()
    rows = [(0, 60, 500)] * 3 + [(-2000, 50, 0)] * 3 + [(0, 50, 300)] * 18
    case = simcase.normalize_case({"devices": {"battery": {"profile": "generic_reserve"}}})
    output = {
        "soc_pct": 55, "mode": "arbitrage", "control": True, "safety_pct": 23,
        "reserve_ev_kwh": 2, "reserve_flex_kwh": 1, "backup_hours": 4, "grid_cap_w": 9000,
        "cmd": {"schedule": _schedule(now, rows)},
    }
    result = simcase.telemetry(case, output, now=now + 3 * 3600 + 60)
    assert result["device"]["command"]["action"] == "discharge"
    assert result["device"]["command"]["reserve"] == 20
    assert result["engine"]["mode"] == "arbitrage"
    assert result["engine"]["control"] is True
    assert result["engine"]["safety_pct"] == 23
    assert result["engine"]["reserve_ev_kwh"] == 2
