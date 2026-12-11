import sys, os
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


def test_pv_policy_override():
    from moprecont.const import ENT_PV_POLICY
    e = _E.__new__(_E); _E.__init__(e, {ENT_PV_POLICY: "export_first"})
    assert type(e)._pv_policy(e, {"pv_policy": "auto"}) == "export_first"
    e2 = _E.__new__(_E); _E.__init__(e2, {})
    assert type(e2)._pv_policy(e2, {"pv_policy": "self_consume"}) == "self_consume"
