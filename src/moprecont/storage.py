"""Water storage for space heating (#54): buffer tank, the water in the heating system, or a combi
tank that serves both the taps and the heating.

The config block ``storage``::

    storage:
      volume_l: 200          # water that heats up with the supply (buffer + pipes + emitters), litres
      kind: system           # system | buffer | combi (combi: tap water is drawn from the same tank)
      sensor: sensor.buffer  # optional: its temperature now (else the supply temperature)
      ua_w_k: 2.0            # optional: standing loss (W/K); default 0.01 W/K per litre
      t_max: 75              # optional: highest water temperature (°C)
      collector_m2: 4        # optional: solar collector area that charges this water
      collector_eta: 0.5     # optional: collector efficiency

Any heat source charges it (heat pump, gas boiler, electric element, district heat: the source per
end-use, ``sources.py``, sets the price and efficiency); the model in ``core.mpc_core.simulate``
treats the water as a state that the source charges towards the supply decision and the emitters
draw from, so the optimiser can store heat in cheap hours.
"""

J_PER_L_K = 4186.0


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def storage_cfg(cfg):
    """The storage block, or None when no volume is configured."""
    st = (cfg or {}).get("storage") or {}
    vol = _num(st.get("volume_l"))
    if not vol or vol <= 0:
        return None
    return st


def plant_params(cfg, t_now=None, t_supply=None):
    """Extra plant keys for the simulation (storage_c, storage_ua, storage_T0, storage_t_max); {}
    without storage. ``t_now`` is the measured water temperature, else the supply temperature."""
    st = storage_cfg(cfg)
    if st is None:
        return {}
    vol = float(st["volume_l"])
    out = {"storage_c": vol * J_PER_L_K,
           "storage_ua": _num(st.get("ua_w_k")) if _num(st.get("ua_w_k")) is not None else 0.01 * vol,
           "storage_t_max": _num(st.get("t_max")) or 75.0,
           "storage_kind": st.get("kind") or "system"}
    t0 = t_now if t_now is not None else t_supply
    if t0 is not None:
        out["storage_T0"] = float(t0)
    return out


def collector_heat(cfg, pv_w, pv_peak_w=None):
    """Solar-collector heat into the storage (W per step) from the PV forecast as an irradiance proxy:
    G ~ pv / peak x 1000 W/m², times area and efficiency. None without a collector or PV forecast."""
    st = storage_cfg(cfg)
    if st is None or not _num(st.get("collector_m2")) or pv_w is None:
        return None
    import numpy as np
    pv = np.maximum(np.asarray(pv_w, float), 0.0)
    if not pv.size or pv.max() <= 0:
        return None
    peak = _num(pv_peak_w) or float(pv.max()) / 0.8
    g = pv / max(peak, 1.0) * 1000.0
    return float(st["collector_m2"]) * (_num(st.get("collector_eta")) or 0.5) * g


def describe(cfg):
    """One line for the health/sources info: what the storage is."""
    st = storage_cfg(cfg)
    if st is None:
        return None
    parts = [f"{float(st['volume_l']):.0f} l {st.get('kind') or 'system'} water"]
    if st.get("collector_m2"):
        parts.append(f"{float(st['collector_m2']):.1f} m² collector")
    return ", ".join(parts)
