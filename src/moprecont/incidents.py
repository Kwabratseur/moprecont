"""Incident timeline: special states with a start, an end and a cause, so they are visible at a glance
instead of buried in attributes (Cende 2026-12-12: a false power cut held the house at 18 °C for 5 h
and only showed as plan.battery.backup.active).

An incident is {"id", "kind", "start", "end" (None while open), "cause", "v" (values for the text),
"notified"}. ``cause`` is a key; the dashboard and notifications format it per language from ``v``.

Kinds (open while the condition holds):
    backup           the grid-status entity says the grid is down: rooms at the backup temperature
    grid_doubt       the grid-status entity says down, but the grid meter still measures import
    safety_net       rooms put back on their normal setpoint after MPC left them too cold
    fallback         no optimised plan (the solver failed or inputs were missing)
Point incidents (start == end), reported by the integration through EngineCore.incident():
    battery_disabled battery control switched itself off (the battery did not follow)
    fit_rejected     a nightly/dashboard refit was not taken over (from the engine)
    write_failed     a control entity did not take the value
"""
from __future__ import annotations

KEEP_S = 14 * 86400
KEEP_N = 80
NOTIFY_AFTER_S = 3600
STATE_KINDS = ("backup", "grid_doubt", "safety_net", "fallback")

TEXT = {   # English text per cause; the dashboard has its own translations
    "grid_status": "grid-status entity {entity} reports the grid down",
    "grid_meter_import": "grid-status says down, but the grid meter measures {w} W import",
    "too_cold": "{zones}: too cold while MPC gave less heat",
    "no_plan": "no optimised plan: {why}",
    "not_following": "the battery did not follow the setpoint",
    "worse_validation": "new model {new} K vs current {old} K (6 h validation)",
    "rejected": "{entity} did not take {value}",
    "write_error": "{step}: {error}",
}
TITLE = {"backup": "Power cut (backup mode)", "grid_doubt": "Grid status doubtful",
         "safety_net": "Comfort safety net", "fallback": "No optimised plan",
         "battery_disabled": "Battery control switched off", "fit_rejected": "Model fit not taken over",
         "write_failed": "Control write failed"}


def text(inc):
    """English one-liner for an incident (notifications, logs)."""
    try:
        detail = TEXT.get(inc.get("cause"), inc.get("cause") or "").format(**(inc.get("v") or {}))
    except (KeyError, IndexError, ValueError):
        detail = str(inc.get("cause") or "")
    return f"{TITLE.get(inc.get('kind'), inc.get('kind'))}: {detail}"


def _prune(store, now):
    keep = [i for i in store if i.get("end") is None or now - float(i["end"]) <= KEEP_S]
    del store[:]
    store.extend(keep[-KEEP_N:])


def update(store, now, active):
    """Open, refresh and close state incidents. ``active`` maps kind -> (cause, values) for every
    state kind that holds now; open incidents of state kinds missing from it are closed.
    Returns the list of incidents opened this call."""
    now = int(now)
    opened = []
    open_by_kind = {i["kind"]: i for i in store if i.get("end") is None and i.get("kind") in STATE_KINDS}
    for kind, (cause, v) in (active or {}).items():
        cur = open_by_kind.get(kind)
        if cur is not None and cur.get("cause") == cause:
            cur["v"] = dict(v or {})
            continue
        if cur is not None:                      # same kind, other cause: close and open anew
            cur["end"] = now
        inc = {"id": f"{kind}-{now}", "kind": kind, "start": now, "end": None, "cause": cause,
               "v": dict(v or {}), "notified": False}
        store.append(inc)
        opened.append(inc)
    for kind, inc in open_by_kind.items():
        if kind not in (active or {}):
            inc["end"] = now
    _prune(store, now)
    return opened


def point(store, now, kind, cause, v=None, dedupe_s=3600):
    """A one-off incident (start == end). The same kind+cause within ``dedupe_s`` is not repeated."""
    now = int(now)
    for i in reversed(store):
        if i.get("kind") == kind and i.get("cause") == cause and now - int(i["start"]) < dedupe_s:
            return None
    inc = {"id": f"{kind}-{now}", "kind": kind, "start": now, "end": now, "cause": cause,
           "v": dict(v or {}), "notified": True}
    store.append(inc)
    _prune(store, now)
    return inc


def due_notifications(store, now, after_s=NOTIFY_AFTER_S):
    """Open incidents that have lasted at least ``after_s`` and were not notified yet; marks them."""
    out = []
    for i in store:
        if i.get("end") is None and not i.get("notified") and int(now) - int(i["start"]) >= after_s:
            i["notified"] = True
            out.append(i)
    return out


def open_incidents(store):
    return [i for i in store if i.get("end") is None]
