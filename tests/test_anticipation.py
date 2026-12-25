import sys, os
import types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from moprecont import engine as eng


class _E(eng.EngineCore):
    def __init__(self, states):
        self._states = states
        self._act = {"outlook": {"cold_snap": {"strength": 1.0}, "heatwave": {"strength": 1.0}}}

    def _state(self, e):
        return self._states.get(e)


def _run(states):
    e = _E.__new__(_E); _E.__init__(e, states)
    h, scale = e._snap_horizon({})
    return h, scale, e._precool_k


def test_default_on():
    h, scale, pk = _run({})
    assert pk > 0
    e = _E.__new__(_E); _E.__init__(e, {}); e._act["outlook"].pop("heatwave")
    assert e._snap_horizon({})[1] > 1.0


def test_switches_off():
    from moprecont.const import ENT_PREHEAT, ENT_PRECOOL
    h, scale, pk = _run({ENT_PREHEAT: "off", ENT_PRECOOL: "off"})
    assert pk == 0.0
    e = _E.__new__(_E); _E.__init__(e, {ENT_PREHEAT: "off"}); e._act["outlook"].pop("heatwave")
    assert e._snap_horizon({})[1] <= 1.0


def test_anticipation_off():
    from moprecont.const import ENT_ANT_COLD, ENT_ANT_HEAT
    h, scale, pk = _run({ENT_ANT_COLD: "off", ENT_ANT_HEAT: "off"})
    assert pk == 0.0 and h == eng.PLAN_H


def _hours(e, v):
    e._st = lambda ent: types.SimpleNamespace(state=str(v), attributes={}) if ent.endswith("anticipation_hours") and v is not None else None
    return e


def test_the_anticipation_time_limits_how_far_the_plan_looks():
    acts = {"cold_snap": {"strength": 0.0}, "heatwave": {"strength": 0.0}}
    e = _E.__new__(_E); _E.__init__(e, {})
    e._act["outlook"].pop("heatwave")
    assert _hours(e, None)._ahead_h() == 120 and e._snap_horizon({}) == (72, 2.5)
    # it is coming, but not within the hours the user wants to react ahead
    e._act["outlook"]["acts_on"] = acts
    assert _hours(e, 24)._snap_horizon({}) == (eng.PLAN_H, 1.0)
    # within them: the plan looks no further than that either, and never less than usual
    e._act["outlook"]["acts_on"] = {"cold_snap": {"strength": 1.0}}
    assert _hours(e, 48)._snap_horizon({}) == (48, 2.5)
    assert _hours(e, 30)._snap_horizon({}) == (eng.PLAN_H, 2.5)
    # nonsense from the entity
    assert [_hours(e, v)._ahead_h() for v in (-5, 500, "unavailable", 12)] == [0, 120, 120, 12]


def test_another_anticipation_time_decides_again():
    e = _E.__new__(_E); _E.__init__(e, {})
    made = []
    e.run_outlook = lambda cfg: made.append(1) or {"ahead_h": e._ahead_h()}
    e._week = None
    for v, n in ((None, 1), (None, 1), (24, 2), (24, 2), (12, 3)):
        _hours(e, v)._maybe_outlook({}, summary := {})
        assert len(made) == n and summary["outlook"]["ahead_h"] == (v or 120), (v, made)
    # an outlook from before this setting existed is not made again for it
    e._act["outlook"] = {"cold_snap": {}}
    e._maybe_outlook({}, {})
    assert len(made) == 3


def test_pv_policy_override():
    from moprecont.const import ENT_PV_POLICY
    e = _E.__new__(_E); _E.__init__(e, {ENT_PV_POLICY: "export_first"})
    assert type(e)._pv_policy(e, {"pv_policy": "auto"}) == "export_first"
    e2 = _E.__new__(_E); _E.__init__(e2, {})
    assert type(e2)._pv_policy(e2, {"pv_policy": "self_consume"}) == "self_consume"
