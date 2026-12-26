"""Who is home: people, devices and the switch, joined with OR.

Somebody is home when any person or device says so, OR when the switch "somebody is home" is on. The switch
adds one more resident: it never sends home somebody who was seen, and a home without phones or sensors has
the switch alone, where off means that nobody is home.
"""
from .const import ENT_PRESENCE_OVERRIDE
from .house import entity_list

SILENT = (None, "", "unknown", "unavailable")
AWAY = ("not_home", "off", "away")


def says(entity_id, state):
    """What one entity says: True (home), False (not home) or None (it does not know)."""
    if state in SILENT:
        return None
    if entity_id.startswith(("person.", "device_tracker.")):
        return state == "home"            # any other state is a place somewhere else, such as work
    return state not in AWAY


def detectors(configured, get, persons=()):
    """The entities that can tell who is home: the chosen ones, or else every person of Home Assistant.

    A person without a phone or another tracker never says anything, so that is no detection."""
    out = []
    for e in entity_list(configured) or list(persons):
        st = get(e)
        trackers = (getattr(st, "attributes", None) or {}).get("device_trackers") if st is not None else None
        if says(e, getattr(st, "state", None)) is None and trackers is not None and not len(trackers):
            continue
        out.append(e)
    return out


def switch_of(cfg):
    """The switch that counts: the one chosen in the settings, else HeatMind's own."""
    return cfg.get("presence_override") or ENT_PRESENCE_OVERRIDE


def somebody_home(cfg, get, persons=()):
    """(home, by, detectors): home is True, False or None (unknown), by is "switch" or "detected".

    get(entity_id) gives a Home Assistant state or None."""
    who = detectors(cfg.get("presence"), get, persons)
    seen = [v for v in (says(e, getattr(get(e), "state", None)) for e in who) if v is not None]
    switch = getattr(get(switch_of(cfg)), "state", None)
    if switch == "on":
        return True, "switch", who
    if seen:
        return any(seen), "detected", who
    if not who and switch == "off":
        return False, "switch", who
    return None, None, who
