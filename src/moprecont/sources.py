"""Heat sources per end-use (issue #27, HeatMind #93): which plant heats the rooms and which heats the
tap water, and what a kWh of heat costs from each.

The engine keeps one fitted heat-pump plant (stooklijn, COP, emitters). On top of that, a source
list says per end-use what actually makes the heat:

    "sources": [
        {"use": "space", "type": "gas_boiler", "eta": 0.92},
        {"use": "dhw",   "type": "electric"},
    ]

Types:
    heat_pump   COP from the fitted plant (the default for both end-uses).
    gas_boiler  heat priced at the gas price over ``eta`` (default 0.92).
    district    heat priced at the district-heat price (the gas price entity) over ``eta`` (1.0).
    electric    resistive element: heat priced at the electricity price, COP 1.

Without a list, the legacy keys decide: ``heat_carrier: gas`` (or a configured boiler entity) means a
gas boiler for space heating; tap water then follows space heating, as before.
"""

SOURCE_TYPES = ("heat_pump", "gas_boiler", "district", "electric")
END_USES = ("space", "dhw")
DEFAULT_ETA = {"heat_pump": None, "gas_boiler": 0.92, "district": 1.0, "electric": 1.0}
FUEL = {"heat_pump": "electricity", "gas_boiler": "gas", "district": "gas", "electric": "electricity"}


def _legacy_space(cfg):
    boiler = (cfg.get("extras") or {}).get("boiler") or cfg.get("boiler") or {}
    hc = str(cfg.get("heat_carrier") or ("gas" if boiler.get("entity") else "electric")).lower()
    if hc == "gas":
        return {"use": "space", "type": "gas_boiler", "eta": float(cfg.get("gas_eta", 0.95))}
    return {"use": "space", "type": "heat_pump"}


def resolve(cfg):
    """{"space": source, "dhw": source} with type, eta and fuel filled in."""
    cfg = cfg or {}
    out = {}
    for s in cfg.get("sources") or []:
        use, typ = s.get("use"), s.get("type")
        if use in END_USES and typ in SOURCE_TYPES and use not in out:
            out[use] = dict(s)
    out.setdefault("space", _legacy_space(cfg))
    out.setdefault("dhw", dict(out["space"], use="dhw"))
    for src in out.values():
        typ = src["type"]
        if src.get("eta") is None:
            src["eta"] = DEFAULT_ETA[typ]
        src["fuel"] = FUEL[typ]
    return out


def space_ctx(cfg, price_gas=None, price_el=None, q_loss_w=250.0):
    """Optimiser context entries for space heating: the 'gas' heat-carrier path prices delivered heat
    per kWh_thermal over eta, so gas, district heat and resistive electric heating all use it, each
    with its own price series. A heat pump returns {} (the COP path)."""
    src = resolve(cfg)["space"]
    if src["type"] == "heat_pump":
        return {"heat_carrier": "electric"}
    series = price_gas if src["fuel"] == "gas" else price_el
    if series is None:
        return {"heat_carrier": "electric"}
    return {"heat_carrier": "gas", "price_gas": series, "gas_eta": float(src["eta"]),
            "q_loss_w": float(q_loss_w)}


def dhw_settings(cfg, bcfg, price_el, price_gas=None):
    """(price series, boiler-plan cfg) for the tap-water plan of the configured DHW source: an electric
    element is COP 1 over the whole range, a gas or district boiler is eta at the gas price, a heat
    pump keeps the boiler block as configured."""
    src = resolve(cfg)["dhw"]
    b = dict(bcfg or {})
    if src["type"] == "heat_pump":
        return price_el, b
    b["cop"], b["cop_per_k"] = float(src["eta"]), 0.0
    b["hp_max_c"] = 0.0                       # no heat pump part: the whole lift at this efficiency
    if src["fuel"] == "gas" and price_gas is not None:
        return price_gas, b
    return price_el, b


def describe(cfg):
    """Dutch one-liners for the health check: which source heats what."""
    names = {"heat_pump": "warmtepomp", "gas_boiler": "cv-ketel (gas)", "district": "stadsverwarming",
             "electric": "elektrisch element"}
    r = resolve(cfg)
    return {use: names[s["type"]] + (f" (rendement {s['eta']:.2f})" if s["type"] != "heat_pump" else "")
            for use, s in r.items()}
