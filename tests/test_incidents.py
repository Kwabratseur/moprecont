"""Incident timeline and the false-power-cut check (Cende 2026-12-12)."""
import time

from moprecont import incidents as inc
from test_battery_engine import CFG, Host


def test_state_incident_opens_refreshes_and_closes():
    st = []
    opened = inc.update(st, 1000, {"backup": ("grid_status", {"entity": "binary_sensor.grid"})})
    assert len(opened) == 1 and st[0]["end"] is None and st[0]["start"] == 1000
    assert inc.update(st, 1900, {"backup": ("grid_status", {"entity": "binary_sensor.grid"})}) == []
    inc.update(st, 2000, {})
    assert st[0]["end"] == 2000 and inc.open_incidents(st) == []


def test_other_cause_starts_a_new_incident():
    st = []
    inc.update(st, 0, {"fallback": ("no_plan", {"why": "a"})})
    inc.update(st, 900, {"fallback": ("other", {})})
    assert [i["end"] for i in st] == [900, None]


def test_notification_after_an_hour_once():
    st = []
    inc.update(st, 0, {"safety_net": ("too_cold", {"zones": "living_room"})})
    assert inc.due_notifications(st, 1800) == []
    due = inc.due_notifications(st, 3700)
    assert len(due) == 1 and "living_room" in inc.text(due[0])
    assert inc.due_notifications(st, 7200) == []


def test_point_incident_dedupes_and_prunes():
    st = []
    assert inc.point(st, 100, "write_failed", "rejected", {"entity": "climate.x", "value": 21})
    assert inc.point(st, 200, "write_failed", "rejected", {"entity": "climate.x", "value": 21}) is None
    inc.update(st, 100 + 15 * 86400, {})
    assert st == []


def test_text_survives_missing_values():
    assert "Power cut" in inc.text({"kind": "backup", "cause": "grid_status", "v": {}})


def _backup_host(grid_w):
    states = {"binary_sensor.grid": "off"}
    cfg = dict(CFG, grid_status="binary_sensor.grid", backup_setpoint=18.0)
    if grid_w is not None:
        states["sensor.p1"] = str(grid_w)
        cfg["grid_power"] = "sensor.p1"
    return Host(states), cfg


def test_grid_meter_import_means_no_power_cut():
    h, cfg = _backup_host(900)
    assert h._backup_adjust([21.0], cfg) == [21.0]
    assert h._act["backup"]["active"] is False and h._act["backup"]["doubt"]["w"] == 900
    out = h._incidents(cfg, {})
    assert [i["kind"] for i in out["open"]] == ["grid_doubt"]


def test_real_power_cut_still_backs_up():
    for w in (None, 20):                       # no grid meter, or the meter reads ~0
        h, cfg = _backup_host(w)
        assert h._backup_adjust([21.0], cfg) == [18.0]
        assert [i["kind"] for i in h._incidents(cfg, {})["open"]] == ["backup"]


def test_doubt_ends_an_active_backup():
    h, cfg = _backup_host(20)
    h._backup_adjust([21.0], cfg)
    h.states_["sensor.p1"] = "1200"
    assert h._backup_adjust([21.0], cfg) == [21.0] and h._act["backup"]["active"] is False


def test_cycle_incidents_from_summary_and_fit():
    h = Host({})
    now = time.time()
    h._track = {"fit_last": {"accepted": False, "epoch": now - 60, "val_new": 0.75, "val_old": 0.66}}
    out = h._incidents({}, {"trust": {"held": ["living_room"]}, "fallback": "solver"}, now=now)
    kinds = sorted(i["kind"] for i in out["open"])
    assert kinds == ["fallback", "safety_net"]
    assert any(i["kind"] == "fit_rejected" for i in out["recent"])
    # the same fit is not reported twice
    out2 = h._incidents({}, {}, now=now + 900)
    assert sum(i["kind"] == "fit_rejected" for i in out2["recent"]) == 1
    assert out2["open"] == []
    h.incident("write_failed", "write_error", {"step": "supply", "error": "x"})
    assert h._act["incidents"][-1]["kind"] == "write_failed"
