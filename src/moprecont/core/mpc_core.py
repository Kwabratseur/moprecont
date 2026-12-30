"""MPC core for the house: RC network, identification, Kalman filter and optimiser.

Pure numpy, no Home Assistant code, so it can be tested offline.

Structure
---------
Thermal network (NZ + NF states, 15-minute steps), topology from configure():
    T_z  air + furniture + inner surface layer of each room: first the NC controlled zones (thermostat + emitter),
         then the uncontrolled rooms (no emitter: predicted from their neighbours, sun and outdoor air)
    T_m  building mass per floor
    boundary: outdoor T_o (via envelope), attic/roof T_att (via ceiling of top-floor zones)

    C_z dT_z/dt = k_env*H_z (T_o-T_z) + Hm_f (T_m-T_z) + sum_j K (T_j-T_z) + Hc_z (T_att-T_z) + q_z
          K = K_f between rooms on the same floor, Kv between rooms on different floors (floor/ceiling)
          T_att = attic temperature, or the outdoor temperature when the house has no attic node
    C_m dT_m/dt = sum_z Hm_f (T_z-T_m) + H_floor (T_o-T_m) [ground] + H_slab (T_other_m - T_m)

    q_z = Q_rad_z + Q_vent_z + g_z*S + kI*f_z*I + b_z + d_z      (Q_rad_z = 0 for uncontrolled rooms)
          d_z is the disturbance state estimated by the Kalman filter (offset-free MPC).

Heat delivery layer (what links setpoints to heat):
    T_w     = c0 + c1*supply_setpoint + c2*T_o                  (stooklijn as realised, fitted)
    Q_max_z = UA_z * max(0, T_w - T_z)                          (emitter capacity, UA fitted)
    thermostat: ideal-with-capacity -> heat needed to hold T_z at sp_z - 0.15, clipped to [0, Q_max_z]
    P_el    = (sum Q + Q_loss) / COP + P_standby,  COP = eta * (T_w+273.15) / (T_w - T_o + lift)
"""
import math
import warnings

import numpy as np

DT = 900.0                      # s, model step
STEPS_PER_H = int(3600 / DT)
RHO_C = 1204.0 / 3600.0         # W per (m3/h) per K
THERMOSTAT_OFFSET = 0.15        # on/off thermostat (cold tolerance 0.3, hot 0) hovers ~0.15 K under setpoint

# ----------------------------------------------------------------------------- building description
# Everything that differs per house lives here and is set with configure(); the defaults below are
# Demo 16 (5 zones on 2 floors). Other modules read these globals at call time.
DEFAULT_BUILDING = {
    "zones": [
        {"id": "living", "floor": 0, "envelope": 14.8, "solar": 0.30, "internal": 0.32, "emitter": 80, "neighbours": ["kitchen"]},
        {"id": "kitchen", "floor": 0, "envelope": 11.6, "solar": 0.25, "internal": 0.30, "emitter": 60},
        {"id": "bedroom", "floor": 1, "envelope": 8.0, "solar": 0.17, "internal": 0.14, "emitter": 45, "neighbours": ["study", "guest"]},
        {"id": "study", "floor": 1, "envelope": 5.5, "solar": 0.11, "internal": 0.12, "emitter": 35, "neighbours": ["guest"]},
        {"id": "guest", "floor": 1, "envelope": 8.0, "solar": 0.17, "internal": 0.12, "emitter": 45},
    ],
    "floor_envelope": 2.9,      # W/K ground floor to crawl space / soil (±52 m² at Rc 8.6, incl. b-factor 0.5)
    "calibration": 1.47,        # prior for k_env: label-sheet U·A values -> measured reality
    "attic": True,              # False: the top floor's roof sees the outdoor air (no attic node)
}

# Effective thermal mass per m2 floor area by construction era (kJ/m2K, incl. a share of the walls;
# NL bouwbesluit eras as heuristic). Older = heavier. Default = unknown era.
MASS_PER_M2 = [(2021, 300.0), (2015, 350.0), (2003, 400.0), (1993, 450.0), (1983, 500.0), (0, 550.0)]
MASS_PER_M2_DEFAULT = 500.0
# Typology multiplier on the era mass: apartments share walls and floors (less mass per m2),
# detached houses stand free on all sides. Unknown -> 1.0.
TYPOLOGY_FACTOR = {"appartement": 0.8, "tussenwoning": 1.0, "hoekwoning": 1.1,
                   "twee_onder_een": 1.1, "vrijstaand": 1.2}
MASS_PRIOR_FALLBACK = 5.0e7      # J/K total when no room areas are known (classic slab prior)


def mass_prior_cm(building, areas, floor_of_zone, n_floors):
    """Per-floor thermal-mass prior (J/K) from floor areas, construction era and typology, split over
    floors by area share. Without any areas: the classic flat slab prior. The measured cooldown tau
    (estimate_tau) corrects this prior in the fit via cm_target."""
    areas = np.asarray(areas, float)
    n_floors = max(int(n_floors), 1)
    if areas.sum() <= 0:
        return np.full(n_floors, MASS_PRIOR_FALLBACK / n_floors)
    year = int(building.get("construction_year") or 0)
    kj = MASS_PER_M2_DEFAULT if year <= 0 else next(v for lo, v in MASS_PER_M2 if year >= lo)
    kj *= float(TYPOLOGY_FACTOR.get(str(building.get("typology") or "").lower(), 1.0))
    cm_total = float(areas.sum()) * kj * 1e3
    foz = np.asarray(floor_of_zone, int)
    floor_area = np.array([float(areas[foz == f].sum()) for f in range(n_floors)])
    return cm_total * (floor_area / areas.sum())


def configure(building=None):
    """Set the network topology and priors. Room fields (all optional except id):
    controlled (default True; False = no thermostat, the room is only predicted),
    emitter on an uncontrolled room = a passive radiator (W/K) that gives heat whenever the heating water
    flows (no valve, no thermostat: plain CV circulation),
    measured (default True; False = no temperature sensor: the Kalman filter estimates the room from its
    neighbours, it is simulated and fitted like the others but never compared with a measurement),
    floor (0 = ground), envelope (W/K to outdoors, from U·A), solar / internal (shares of the gains),
    emitter (W/K radiator capacity), neighbours (ids of rooms that exchange heat with this one; one side is
    enough), emitter_types (list per room, e.g. ["radiator"], ["floor"], ["radiator", "floor"] — a room can
    have several emitters; "floor" routes a fitted share `fs` of the emitter heat into the floor slab mass
    first instead of the room air). The house-level floor_heating=True sets ["floor"] for every room.
    Rooms on the top floor exchange heat with the attic/roof boundary (T_att).
    sun_to_mass (house level, 0..1, default 0): share of the sunlight that first warms floors and walls instead of
    the room air (ISO 13790 puts it at about 0.6). At 0 sunlight follows the emitters' share, as it always did.

    Controlled zones must come first: index 0..NC-1 are the zones with a setpoint, NC..NZ-1 the uncontrolled
    rooms. Setpoints, emitter heat and capacities (UA) have NC columns; temperatures and states have NZ."""
    global SUN_TO_MASS, SHOWER, PLANT, PASSIVE, MEASURED, ZONES, NZ, NC, CTRL, ATTIC, FLOOR, FLOOR_LEVELS, NF, TOP, NEIGH, NEIGH_V, H_AIR_PRIOR, H_FLOOR_PRIOR, INT_SHARE, SOL_PRIOR, NX, \
        PARAM_SPEC, EMITTER_TYPES
    b = dict(DEFAULT_BUILDING, **(building or {}))
    zs = list(b["zones"])
    ctrl = [z.get("controlled", True) is not False for z in zs]
    if any(c and not ctrl[i - 1] for i, c in enumerate(ctrl) if i):
        raise ValueError("controlled zones must come before uncontrolled rooms")
    ZONES = [z["id"] for z in zs]
    SUN_TO_MASS = min(max(float(b.get("sun_to_mass") or 0.0), 0.0), 1.0)
    ATTIC = bool(b.get("attic", True))       # False: no attic node, T_att is the outdoor air (roof of the top floor)
    NZ = len(zs)
    NC = int(sum(ctrl))
    CTRL = np.array(ctrl)
    floors = sorted({int(z.get("floor", 0)) for z in zs})
    FLOOR_LEVELS = floors
    FLOOR = np.array([floors.index(int(z.get("floor", 0))) for z in zs])
    NF = len(floors)
    TOP = FLOOR == NF - 1
    idx = {z["id"]: i for i, z in enumerate(zs)}
    pairs = set()
    for i, z in enumerate(zs):
        for n in z.get("neighbours", []) or []:
            if n in idx and idx[n] != i:
                pairs.add(tuple(sorted((i, idx[n]))))
    NEIGH = sorted(pr for pr in pairs if FLOOR[pr[0]] == FLOOR[pr[1]])       # same floor: wall
    NEIGH_V = sorted(pr for pr in pairs if FLOOR[pr[0]] != FLOOR[pr[1]])     # other floor: floor/ceiling
    H_AIR_PRIOR = np.array([float(z.get("envelope", 10.0)) for z in zs])
    H_FLOOR_PRIOR = float(b["floor_envelope"])

    def shares(key):
        """Normalised shares of a zone field (solar / internal); equal shares when they sum to zero."""
        v = np.array([float(z.get(key, 1.0 / NZ)) for z in zs])
        return v / v.sum() if v.sum() > 0 else np.full(NZ, 1.0 / NZ)
    INT_SHARE, SOL_PRIOR = shares("internal"), shares("solar")
    NX = NZ + NF
    DEFAULT_PLANT["UA"] = [float(z.get("emitter", 50.0)) for z in zs[:NC]]
    PASSIVE = np.array([0.0] * NC + [float(z.get("emitter") or 0.0) for z in zs[NC:]])
    DEFAULT_PLANT["UA_p"] = [float(v) for v in PASSIVE[NC:]]
    MEASURED = np.array([z.get("measured", True) is not False for z in zs])
    SHOWER = next((i for i, z in enumerate(zs) if z.get("shower")), -1)   # room with the shower (or -1)
    PLANT = next((i for i, z in enumerate(zs) if z.get("plant")), -1)     # room with the tank / buffer (or -1)
    if (~MEASURED[:NC]).any():
        raise ValueError("a controlled zone needs a temperature (its thermostat)")
    EMITTER_TYPES = []
    for z in zs:
        t = z.get("emitter_types") or ([z["emitter_type"]] if z.get("emitter_type") else None)
        if t is None:
            t = ["floor"] if b.get("floor_heating") else ["radiator"]
        EMITTER_TYPES.append([str(x) for x in t])
    fs_prior = np.array([0.85 if "floor" in t else 0.0 for t in EMITTER_TYPES])
    cm_prior = mass_prior_cm(b, [float(z.get("oppervlak_m2") or 0.0) for z in zs], FLOOR, NF)
    PARAM_SPEC = [
        ("Cz", NZ, 1.2e6, "log", 0.8),
        # a third to three times the prior of a house of this size and age; an endless mass swallows heat
        # without getting warmer, and a fit escapes there when the measured heat does not add up
        ("Cm", NF, cm_prior, "log", 0.4),
        ("Hm", NF, 120.0, "log", 0.7),
        ("k_env", 1, float(b["calibration"]), "log", 0.3),
        ("H_floor", 1, H_FLOOR_PRIOR * float(b["calibration"]), "log", 0.5),
        ("Hc", 1, 15.0, "log", 0.7),
        ("H_slab", 1, 60.0, "log", 0.7),
        ("K", NF, 25.0, "log", 0.8),
        ("Kv", 1, 15.0, "log", 0.8),
        ("g", NZ, None, "log", 0.4),
        ("kI", 1, 0.8, "log", 0.3),
        ("b", NZ, 0.0, "lin", 200.0),
        ("kS", 1, 0.15, "log", 0.6),       # share of the hot water drawn that warms the shower room
        ("kP", 1, 2.0, "log", 0.6),        # standing loss of tank + buffer into the plant room (W/K over 20 °C)
        ("fs", NZ, fs_prior, "lin", 0.15),   # per-zone share of emitter heat into the floor slab
    ]
    return {"zones": NC, "uncontrolled": NZ - NC, "floors": NF, "neighbours": len(NEIGH), "vertical": len(NEIGH_V),
            "emitter_types": EMITTER_TYPES}


# ----------------------------------------------------------------------------- linear algebra
def expm(M):
    """Matrix exponential by scaling and squaring with a Taylor series (small matrices)."""
    norm = np.max(np.sum(np.abs(M), axis=1))
    s = max(0, int(math.ceil(math.log2(norm))) + 1) if norm > 0.5 else 0
    A = M / (2 ** s)
    E = np.eye(M.shape[0])
    term = np.eye(M.shape[0])
    for k in range(1, 16):
        term = term @ A / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def nnls(A, b, iters=200):
    """Small non-negative least squares (projected coordinate descent)."""
    x = np.maximum(np.linalg.lstsq(A, b, rcond=None)[0], 0)
    AtA, Atb = A.T @ A, A.T @ b
    for _ in range(iters):
        for i in range(len(x)):
            if AtA[i, i] <= 0:
                continue
            x[i] = max(0.0, x[i] + (Atb[i] - AtA[i] @ x) / AtA[i, i])
    return x


# ----------------------------------------------------------------------------- parameters
# PARAM_SPEC (name, size, prior, transform, prior sigma) is built by configure()


def default_params():
    """Prior building parameters for the configured network.

    Returns:
        dict name -> array, one entry per PARAM_SPEC row (solar shares from the zone configuration).
    """
    p = {}
    for name, n, prior, _, _ in PARAM_SPEC:
        if name == "g":
            p[name] = SOL_PRIOR.copy()
        elif np.ndim(prior) > 0:
            p[name] = np.broadcast_to(np.asarray(prior, float), (n,)).astype(float).copy()
        else:
            p[name] = np.full(n, float(prior))
    return p


def pack(p):
    """Flatten a parameter dict into the fit vector (log for positive parameters).

    Args:
        p: Parameter dict.

    Returns:
        1-D array theta in PARAM_SPEC order.
    """
    out = []
    for name, n, _, tr, _ in PARAM_SPEC:
        v = np.asarray(p[name], float).reshape(n)
        # a share may be exactly 0 (a room without sun): keep the fit vector finite
        out.append(np.log(np.maximum(v, 1e-9)) if tr == "log" else v)
    return np.concatenate(out)


def bounds():
    """Hard limits: prior +/- 3 sigma (log params: a factor e^(3*sigma)), biases +/- 600 W."""
    c, s = pack(default_params()), prior_sigma()
    return c - 3 * s, c + 3 * s


def unpack(theta):
    """Inverse of :func:`pack`, after clipping theta to :func:`bounds`.

    Args:
        theta: Fit vector.

    Returns:
        Parameter dict.
    """
    p, i = {}, 0
    lo, hi = bounds()
    theta = np.clip(theta, lo, hi)
    for name, n, _, tr, _ in PARAM_SPEC:
        v = theta[i:i + n]
        p[name] = np.exp(v) if tr == "log" else v.copy()
        i += n
    return p


HOUSE_B_SIGMA = 200.0    # W: the constant gains of all rooms together (see house_b_sigma)
SHOWER_B_SIGMA = 500.0   # W: the shower room's constant gain (pipes, hot-water cupboard) may be large


def prior_sigma():
    """Prior standard deviation per element of the fit vector (log units for log parameters).

    The shower room's constant gain ``b`` gets a wider prior: hot-water pipes or a cupboard can
    give it a steady few hundred watts that should not end up as a 'disturbance'.
    """
    parts = []
    for name, n, _, _, s in PARAM_SPEC:
        a = np.full(n, float(s))
        if name == "b" and 0 <= SHOWER < n:
            a[SHOWER] = SHOWER_B_SIGMA
        parts.append(a)
    return np.concatenate(parts)


def params_to_json(p):
    """Parameter dict as plain lists, for state.json."""
    return {k: [float(x) for x in np.atleast_1d(v)] for k, v in p.items()}


PER_ROOM = ("Cz", "g", "b")
PER_FLOOR = ("Cm", "Hm", "K")


def params_from_json(d, old_rooms=None, old_floors=None):
    """Parameter dict from state.json; entries with a wrong size keep their prior value.

    When the house description changed (rooms added or removed, a floor more), pass the room ids and floor
    levels the stored parameters belong to: per-room values (Cz, g, b) are then carried over by room id and
    per-floor values (Cm, Hm, K) by floor level, so a new room starts from its prior while the rest keeps what
    was learned. The solar shares g are rescaled so the house total stays the same.

    Args:
        d: Stored parameters (may be None).
        old_rooms: Room ids of the stored parameters, in their order.
        old_floors: Floor levels of the stored parameters, in their order.

    Returns:
        Parameter dict.
    """
    p = default_params()
    for k, v in (d or {}).items():
        if k not in p:
            continue
        if len(v) == len(p[k]) and not (old_rooms and k in PER_ROOM and list(old_rooms) != ZONES):
            p[k] = np.array(v, float)
        elif old_rooms and k in PER_ROOM and len(v) == len(old_rooms):
            for i, rid in enumerate(old_rooms):
                if rid in ZONES:
                    p[k][ZONES.index(rid)] = float(v[i])
        elif old_floors and k in PER_FLOOR and len(v) == len(old_floors):
            for i, lvl in enumerate(old_floors):
                if lvl in FLOOR_LEVELS:
                    p[k][FLOOR_LEVELS.index(lvl)] = float(v[i])
    if old_rooms and d and "g" in d and len(d["g"]) == len(old_rooms):
        p["g"] = p["g"] * (float(np.sum(d["g"])) / max(float(np.sum(p["g"])), 1e-9))
    return p


# ----------------------------------------------------------------------------- network
class System(tuple):
    """(Ad, Bd) of the discrete model. ``sun`` (NX, NZ) is what sunlight does differently from emitter heat:
    add ``sun @ W`` for the share that lands on floors and walls (building option sun_to_mass), None = nothing."""
    sun = None


def build_system(p):
    """Discrete system x+ = Ad x + Bd u,  u = [T_o, T_att, q_1..q_NZ]."""
    G = np.zeros((NX, NX))        # conductances between states
    gb = np.zeros((NX, 2))        # conductances to the boundaries (T_o, T_att)
    Hz = p["k_env"][0] * H_AIR_PRIOR
    for z in range(NZ):
        gb[z, 0] += Hz[z]
        m = NZ + FLOOR[z]
        h = p["Hm"][FLOOR[z]]
        G[z, m] += h
        G[m, z] += h
        if TOP[z]:
            gb[z, 1] += p["Hc"][0]
    for i, j in NEIGH:
        k = p["K"][FLOOR[i]]
        G[i, j] += k
        G[j, i] += k
    for i, j in NEIGH_V:
        k = p["Kv"][0] if "Kv" in p else 15.0
        G[i, j] += k
        G[j, i] += k
    for f in range(NF - 1):                      # floor slabs between consecutive mass nodes
        G[NZ + f, NZ + f + 1] += p["H_slab"][0]
        G[NZ + f + 1, NZ + f] += p["H_slab"][0]
    gb[NZ, 0] += p["H_floor"][0]                 # ground-floor mass to crawl space / soil
    C = np.concatenate([p["Cz"], p["Cm"]])
    A = (G - np.diag(G.sum(axis=1) + gb.sum(axis=1))) / C[:, None]
    B = np.zeros((NX, 2 + NZ * (2 if SUN_TO_MASS else 1)))
    B[:, :2] = gb / C[:, None]
    fs = np.clip(np.asarray(p["fs"], float), 0.0, 1.0)   # per-zone share of emitter heat into the floor slab
    for z in range(NZ):
        m = NZ + FLOOR[z]
        B[z, 2 + z] = (1.0 - fs[z]) / C[z]
        B[m, 2 + z] += fs[z] / C[m]
        if SUN_TO_MASS:
            B[z, 2 + NZ + z] = (1.0 - SUN_TO_MASS) / C[z]
            B[m, 2 + NZ + z] += SUN_TO_MASS / C[m]
    n, m = NX, B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A * DT
    M[:n, n:] = B * DT
    E = expm(M)
    out = System((E[:n, :n], E[:n, n:n + 2 + NZ]))
    if SUN_TO_MASS:
        out.sun = E[:n, n + 2 + NZ:] - E[:n, n + 2:n + 2 + NZ]
    return out


def network_edges(p):
    """Conductances of the network as (a, b, G W/K, kind); nodes 0..NZ-1 zones, NZ.. mass, 'out', 'attic'.
    Mirrors build_system()."""
    e = []
    Hz = p["k_env"][0] * H_AIR_PRIOR
    for z in range(NZ):
        e.append((z, "out", float(Hz[z]), "gevel/ramen"))
        e.append((z, NZ + int(FLOOR[z]), float(p["Hm"][FLOOR[z]]), "lucht-massa"))
        if TOP[z]:
            e.append((z, "attic", float(p["Hc"][0]), "plafond" if ATTIC else "dak"))
    for i, j in NEIGH:
        e.append((i, j, float(p["K"][FLOOR[i]]), "binnen"))
    for i, j in NEIGH_V:
        e.append((i, j, float(p["Kv"][0] if "Kv" in p else 15.0), "vloer/plafond"))
    for f in range(NF - 1):
        e.append((NZ + f, NZ + f + 1, float(p["H_slab"][0]), "vloer tussen"))
    e.append((NZ, "out", float(p["H_floor"][0]), "kruipruimte"))
    return e


# ----------------------------------------------------------------------------- heat delivery layer
DEFAULT_PLANT = {
    "UA": [80.0, 60.0, 45.0, 35.0, 45.0],   # W/K per zone emitter
    "q_loss": 250.0,                         # W buffer/pipe losses while heating (ends up in the attic)
    "stooklijn": [0.0, 1.0, 0.0],            # T_w = c0 + c1*setpoint + c2*T_o
    "eta": 0.45, "lift": 8.0, "standby": 50.0, "q_max": 9000.0,
    "sol_ratio": 1.0,                        # solar gains [W] per Solcast PV [W]
}


configure()          # default building; the engine calls configure() again with the user's description


def water_temp(plant, sup_sp, t_out):
    """Supply water temperature from the fitted stooklijn: c0 + c1·setpoint + c2·T_o.

    Args:
        plant: Plant parameters with ``stooklijn`` [c0, c1, c2].
        sup_sp: Supply setpoint(s) (°C).
        t_out: Outdoor temperature(s) (°C).

    Returns:
        Water temperature(s) (°C).
    """
    c0, c1, c2 = plant["stooklijn"]
    return c0 + c1 * np.asarray(sup_sp) + c2 * np.asarray(t_out)


def passive_ua(plant):
    """Passive radiator capacity per uncontrolled room (W/K), NZ-NC long (zeros = no radiator)."""
    ua = plant.get("UA_p")
    if ua is None or len(ua) != NZ - NC:
        ua = PASSIVE[NC:]
    return np.asarray(ua, float)


def passive_heat(plant, tw, tz_unc, flowing):
    """Heat of the passive radiators (W, shape (..., NZ-NC)): UA_p · max(T_w − T_room, 0) while water flows."""
    ua = passive_ua(plant)
    if not ua.any():
        return np.zeros(np.shape(tz_unc))
    tw = np.asarray(tw, float)
    q = ua * np.maximum(tw[..., None] - np.asarray(tz_unc, float), 0.0)
    return q * np.asarray(flowing, float)[..., None]


def cop(plant, tw, t_out):
    """Heat pump COP as a fraction ``eta`` of the Carnot COP, with a fixed temperature lift.

    Args:
        plant: Plant parameters with ``eta`` and ``lift``.
        tw: Water temperature(s) (°C).
        t_out: Outdoor temperature(s) (°C).

    Returns:
        COP, limited to 1.3–8.
    """
    if plant.get("cop_fixed"):               # a boiler or an element: no outdoor air involved
        return np.full(np.broadcast_shapes(np.shape(tw), np.shape(t_out)), float(plant["cop_fixed"]))
    lift = np.maximum(np.asarray(tw) - np.asarray(t_out) + plant["lift"], 5.0)
    return np.clip(plant["eta"] * (np.asarray(tw) + 273.15) / lift, 1.3, 8.0)


def shower_gain(p, Sh):
    """Heat into the shower room (W, NZ wide) from the hot-water power drawn ``Sh`` (W)."""
    Sh = np.asarray(Sh, float)
    out = np.zeros(np.shape(Sh) + (NZ,)) if np.ndim(Sh) else np.zeros(NZ)
    if SHOWER < 0 or "kS" not in p:
        return out
    out[..., SHOWER] = float(np.atleast_1d(p["kS"])[0]) * np.nan_to_num(Sh)
    return out


PLANT_REF_C = 20.0     # the standing loss is counted from this temperature up (≈ the plant room)


def plant_excess(*temps):
    """Summed excess temperature (K) of the tank / buffer over PLANT_REF_C; unknown counts as 0."""
    out = None
    for t in temps:
        if t is None:
            continue
        v = np.clip(np.nan_to_num(np.asarray(t, float) - PLANT_REF_C, nan=0.0), 0.0, None)
        out = v if out is None else out + v
    return out


def plant_gain(p, Tp):
    """Heat into the plant room (W, NZ wide) from the excess temperature ``Tp`` (K) of tank + buffer."""
    Tp = np.asarray(Tp, float)
    out = np.zeros(np.shape(Tp) + (NZ,)) if np.ndim(Tp) else np.zeros(NZ)
    if PLANT < 0 or "kP" not in p:
        return out
    out[..., PLANT] = float(np.atleast_1d(p["kP"])[0]) * np.nan_to_num(Tp)
    return out


def zone_heat_inputs(p, S, I, Qv, Tz, Iz=None, Sh=None, Tp=None):
    """Known heat inputs (W) per zone except emitters: ventilation, sun, internal gains, bias.

    ``Iz`` (NZ,) zijn per-zone warmtegiften van geaccepteerde apparaat-koppelingen (fase 3):
    warme apparaten positief, koelende (fan, afzuigkap, raam) negatief. Ze worden OPgeteld
    bij de vaste verdeling, zodat een koelend apparaat de effectieve warmtevraag van die
    zone verlaagt."""
    vent = RHO_C * Qv / NZ
    known = p["g"] * S + p["kI"][0] * INT_SHARE * I + p["b"]
    if Iz is not None:
        known = known + np.asarray(Iz, float)
    if Sh is not None and SHOWER >= 0:
        sh = np.ravel(np.asarray(Sh, float))
        known = known + shower_gain(p, sh[0] if sh.size == 1 else sh)
    if Tp is not None and PLANT >= 0:
        tp = np.ravel(np.asarray(Tp, float))
        known = known + plant_gain(p, tp[0] if tp.size == 1 else tp)
    return known, vent


def zone_dc_gain(sys):
    """Steady-state temperatuurstijging per zone per watt warmte in die zone zelf (K/W).

    x_ss = (I - Ad)^-1 Bd u; per zone de eigen warmte-inbreng-kolom. De inverse
    1/dc_gain is de effectieve watt-per-kelvin (H_eff) waarmee de engine een geleerd
    apparaat-contrast (delta_k in K) terugrekenen naar warmtestroom in W."""
    Ad, Bd = sys
    M = np.linalg.inv(np.eye(Ad.shape[0]) - Ad) @ Bd
    return np.array([float(M[z, 2 + z]) for z in range(NZ)])


# ----------------------------------------------------------------------------- simulation (prediction mode)
def simulate(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0):
    """Closed-loop prediction with emulated thermostats, for one plan or for several plans at once.

    Each zone thermostat delivers the heat needed to hold setpoint − offset, limited by the emitter capacity
    UA·(T_water − T_zone) and the heat pump maximum. The disturbance d0 fades out with time constant tau_d.

    Args:
        sys: Discrete system (Ad, Bd) from :func:`build_system`.
        p: Building parameters.
        plant: Plant parameters (UA, stooklijn, eta, lift, q_loss, q_max, standby, th_offset; optional pump_w, the
            power of a variable-speed pump at full flow when P does not contain it, and eer of the cooling).
        x0: Start state, temperatures of zones then mass nodes (°C).
        d0: Start disturbance per zone (W).
        inp: dict of arrays of length N: T_o, T_att (°C), S (W solar into the house), I (W internal),
            Qv (m³/h mechanical ventilation); optional Fsol (N, NZ) solar factor per zone and
            dH (N, NZ) reduction of the heat-loss coefficient (W/K), both for blinds, and Iz (N, NZ)
            per-zone heat in W from accepted appliance links (fase 3; cooling appliances negative);
            T_cool (N, NC) setpoint of a cooling system that runs by itself (its electricity: plant["eer"]).
        sp: Zone setpoints (N, NC), controlled zones only.
        sup: Supply setpoints (N,).
        tau_d: Fade-out time constant of the disturbance (s).

    Several plans from the same start: sup (M, N) and sp (M, N, NC). Qv, Fsol and dH may then differ per plan as
    well (M in front), and so do all results. It takes hardly longer than one plan.

    Returns:
        dict with T (N+1, NX) node temperatures (all rooms, then mass), Q (N, NC) emitter heat (W),
        Qp (N, NZ-NC) heat of the passive radiators in uncontrolled rooms (W), P (N,) electric power (W)
        and Tw (N,) water temperature (°C).
    """
    Ad, Bd = sys
    sup = np.asarray(sup, float)
    one = sup.ndim == 1
    M, N = (1, len(sup)) if one else sup.shape
    Bq = Bd[:, 2:]
    Bc, Bp = Bq[:, :NC], Bq[:, NC:]                       # effect of the emitters: controlled zones, the others
    Minv = np.linalg.inv(Bq[:NC, :NC])
    T_o = np.asarray(inp["T_o"][:N], float)
    Tw = np.broadcast_to(water_temp(plant, sup, T_o), (M, N)).T            # inside, time goes first
    UA = np.asarray(plant["UA"], float)
    dec = math.exp(-DT / tau_d)
    # everything that does not depend on the state is computed for all steps at once
    S = np.asarray(inp["S"][:N], float)[:, None]
    if inp.get("Fsol") is not None:                      # shading per zone (blinds), 1 = no shading
        S = S * np.asarray(inp["Fsol"], float)[..., :N, :]
    sun = p["g"] * S
    known = sun + p["kI"][0] * INT_SHARE * np.asarray(inp["I"][:N], float)[:, None] + p["b"]
    if inp.get("Iz") is not None:            # per-zone apparaat-giften (fase 3), (N, NZ) W
        known = known + np.asarray(inp["Iz"][:N], float)
    if inp.get("Sh") is not None:            # hot water drawn in the shower room (W)
        known = known + shower_gain(p, np.asarray(inp["Sh"][:N], float))
    if inp.get("Tp") is not None:            # tank / buffer standing loss into the plant room
        known = known + plant_gain(p, np.asarray(inp["Tp"][:N], float))
    known = known + np.outer(dec ** np.arange(N), np.asarray(d0, float))        # disturbance fades out
    # heat-loss coefficient per zone that is not in the matrix: ventilation (+), closed blinds (-)
    hv = np.repeat((RHO_C * np.asarray(inp["Qv"], float)[..., :N] / NZ)[..., None], NZ, axis=-1)
    if inp.get("dH") is not None:
        hv = hv - np.asarray(inp["dH"], float)[..., :N, :]
    ext = (np.outer(T_o, Bd[:, 0]) + np.outer(np.asarray(inp["T_att"][:N], float), Bd[:, 1])
           + (known + hv * T_o[:, None]) @ Bq.T)
    if getattr(sys, "sun", None) is not None:
        ext = ext + sun @ sys.sun.T
    target = np.asarray(sp, float)[..., :N, :] - np.asarray(plant.get("th_offset") or THERMOSTAT_OFFSET, float)

    def by_time(a):
        """(N, n) or (M, N, n) as (N, M or 1, n)."""
        return a[:, None, :] if a.ndim == 2 else a.swapaxes(0, 1)

    # y = x @ step + const holds, per step, the state without emitters (first NX) and the heat every controlled zone
    # needs to be at its setpoint (last NC)
    hv = by_time(hv)
    free = np.tile(Ad.T, hv.shape[:2] + (1, 1))
    free[:, :, :NZ] -= hv[..., None] * Bq.T
    step = np.concatenate([free, -free[..., :NC] @ Minv.T], axis=-1)
    const = np.broadcast_to(by_time(ext), (N, M, NX))
    const = np.concatenate([const, (by_time(target) - const[..., :NC]) @ Minv.T], axis=-1)
    same = len(step[0]) == 1                              # the losses are the same in every plan
    if same:
        step = step[:, 0]
    qcap = plant["q_max"]
    # share of each step the heat pump is free for space heating: the boiler (tap water) has priority
    avail = np.ones(N) if inp.get("hp_avail") is None else np.clip(np.asarray(inp["hp_avail"], float)[:N], 0.0, 1.0)
    leak = float(plant.get("leak", 0.0))
    upa = passive_ua(plant)                                # passive radiators of uncontrolled rooms
    has_p = bool(upa.any())
    # rooms with their own cooling never get warmer than its setpoint; it costs electricity (plant["eer"])
    cool = None if inp.get("T_cool") is None else np.asarray(inp["T_cool"], float)[:N]
    # water storage (#54): buffer / system water / combi tank as a state. The heat source charges it
    # towards the curve's water temperature (the supply decision), the emitters draw from it, so a
    # higher supply in cheap hours stores heat that the emitters use later. Without storage_c the
    # water follows the curve at once (the algebraic model).
    Cs = float(plant.get("storage_c") or 0.0)
    if Cs > 0:
        Tw_tgt = Tw
        tw = np.full(M, plant.get("storage_T0", Tw_tgt[0]), float)
        Tw = np.empty((N, M))
        q_src = np.zeros((N, M))
        ua_s = float(plant.get("storage_ua", 0.0))
        t_amb = float(plant.get("storage_amb", 20.0))
        qcol = np.zeros(N) if inp.get("Qcol") is None else np.asarray(inp["Qcol"], float)[:N]
        qdraw = np.zeros(N) if inp.get("Qdraw") is None else np.asarray(inp["Qdraw"], float)[:N]
        t_max = float(plant.get("storage_t_max", 90.0))
    T = np.empty((N + 1, M, NX))
    T[0] = x = np.broadcast_to(np.asarray(x0, float), (M, NX))
    Q, Qp, Qcool = np.zeros((N, M, NC)), np.zeros((N, M, NZ - NC)), np.zeros((N, M, NC))
    BcT, BpT, MinvT, add, most, least = Bc.T, Bp.T, Minv.T, np.add.reduce, np.maximum, np.minimum
    for k in range(N):
        y = (x @ step[k] if same else (x[:, None, :] @ step[k])[:, 0]) + const[k]
        if Cs > 0:
            Tw[k] = tw
        water = Tw[k][:, None]
        qmax = UA * most(water - x[:, :NC], 0.0)
        qz = least(most(y[:, NX:], 0.0), qmax)
        tot = add(qz, 1)
        if leak > 0:
            # while the heat pump delivers, hot water also flows through emitters of zones that do not ask for
            # heat (convector fan off, valve not tight): they still give off a part of their capacity
            qz = np.where((tot > 1.0)[:, None], most(qz, leak * qmax), qz)
            tot = add(qz, 1)
        if has_p:
            qp = upa * most(water - x[:, NC:NZ], 0.0) * (tot > 1.0)[:, None]
            tot = tot + add(qp, 1)
        cap_k = qcap * avail[k]
        if Cs > 0:
            # the emitters draw from the stored water; the source refills it up to the target
            out_k = tot + qdraw[k] + ua_s * (tw - t_amb)
            need = Cs * (Tw_tgt[k] - tw) / DT + out_k - qcol[k]
            q_src[k] = least(most(need, 0.0), cap_k)
            tw = least(tw + (q_src[k] + qcol[k] - out_k) * DT / Cs, t_max)
        elif tot.max() > cap_k:
            f = (cap_k / most(tot, max(cap_k, 1e-9)))[:, None]
            qz = qz * f
            if has_p:
                qp = qp * f
        x = y[:, :NX] + qz @ BcT
        if has_p:
            x = x + qp @ BpT
            Qp[k] = qp
        if cool is not None:
            Qcool[k] = qc = most((x[:, :NC] - cool[k]) @ MinvT, 0.0)
            x = x - qc @ BcT
        T[k + 1] = x
        Q[k] = qz

    tot = Q.sum(axis=2) + Qp.sum(axis=2)
    out = {"T": T, "Q": Q, "Qp": Qp}
    if Cs > 0:
        # the source works at the charge temperature (the higher of the target and the water)
        q_hp = q_src + np.where(q_src > 1, plant["q_loss"], 0.0)
        P = q_hp / cop(plant, np.maximum(Tw_tgt, Tw), T_o[:, None]) + plant["standby"]
        out |= {"P": P, "Tw": Tw, "Qsrc": q_src}
    else:
        q_hp = tot + np.where(tot > 1, plant["q_loss"], 0.0)
        out |= {"P": q_hp / cop(plant, Tw, T_o[:, None]) + plant["standby"], "Tw": Tw}
    out["Qh"] = q_hp                                       # heat the source gives, losses on the way included
    if plant.get("carrier"):                               # gas or district heat: only its pump uses electricity
        out["F"] = q_hp / float(plant.get("fuel_eta") or 1.0)
        out["P"] = np.full_like(q_hp, plant["standby"])
    # electricity beside the heat source, only for what the house has: its own cooling and the pump
    if cool is not None:
        out["Pcool"] = Qcool.sum(axis=2) / float(plant.get("eer", 3.0))
    if plant.get("pump_w"):
        # the room that needs the largest part of what its emitter can give sets the flow
        can = UA * np.maximum(Tw[..., None] - T[:N, :, :NC], 0.0)
        out["Ppump"] = float(plant["pump_w"]) * np.max(np.where(can > 1.0, Q / np.maximum(can, 1.0), 0.0), axis=2)
    out = {k: v[:, 0] if one else v.swapaxes(0, 1) for k, v in out.items()}
    if Cs > 0:
        out["Tw_end"] = float(tw[0]) if one else tw
    return out


def co2_sim(C0, E, Qv, qinf=45.0, V=268.0, cout=420.0):
    """Well-mixed CO2 balance of the house, solved exactly per step: V·dC/dt = E − (Qv + qinf)·(C − cout).

    Args:
        C0: Start concentration (ppm).
        E: CO2 source per step (ppm·m³/h; about 13 300 per sleeping adult).
        Qv: Mechanical ventilation per step (m³/h), or (M, N) for several plans.
        qinf: Infiltration (m³/h).
        V: House volume (m³).
        cout: Outdoor concentration (ppm).

    Returns:
        Concentration at the step boundaries, length N+1 (ppm).
    """
    E = np.asarray(E, float)
    Q = np.maximum(np.asarray(Qv, float) + qinf, 5.0)
    a = np.exp(-Q * (DT / 3600.0) / V)
    eq = cout + E / Q
    C = np.empty(eq.shape[:-1] + (eq.shape[-1] + 1,))
    C[..., 0] = c = C0
    for k in range(eq.shape[-1]):
        C[..., k + 1] = c = eq[..., k] + (c - eq[..., k]) * a[..., k]
    return C


def co2_emission(C, Qv, qinf=45.0, V=268.0, cout=420.0):
    """Back-calculate the CO2 source from a measured series: E = V·dC/dt + (Qv + qinf)·(C − cout).

    The measurement and the result are smoothed over an hour and negative values are set to zero.

    Args:
        C: Measured concentration per step (ppm).
        Qv: Mechanical ventilation per step (m³/h).
        qinf: Infiltration (m³/h).
        V: House volume (m³).
        cout: Outdoor concentration (ppm).

    Returns:
        Source per step (ppm·m³/h), NaN where the measurement is missing.
    """
    C = np.asarray(C, float)
    Cs = np.convolve(np.nan_to_num(C, nan=np.nanmedian(C) if np.isfinite(C).any() else cout),
                     np.ones(4) / 4, mode="same")
    dC = np.gradient(Cs) * (3600.0 / DT)
    E = V * dC + (np.asarray(Qv, float) + qinf) * (Cs - cout)
    E = np.convolve(E, np.ones(4) / 4, mode="same")
    E = np.where(np.isnan(C), np.nan, np.maximum(E, 0.0))
    return E


# ----------------------------------------------------------------------------- identification
def start_state(Tz, s0, hist=24):
    """State vector at step s0 from measured room temperatures: rooms as measured (a missing room gets the mean of
    its floor, else of the house), mass per floor slightly below the mean of its rooms over the last ``hist``
    steps."""
    x = np.zeros(NX)
    row = np.array(Tz[s0], float)
    past = np.asarray(Tz[max(0, s0 - hist):s0 + 1], float)
    with np.errstate(all="ignore"):
        house = np.nanmean(row) if np.isfinite(row).any() else np.nanmean(past)
        for z in np.nonzero(~np.isfinite(row))[0]:
            same = row[FLOOR == FLOOR[z]]
            row[z] = np.nanmean(same) if np.isfinite(same).any() else house
        x[:NZ] = row
        for f in range(NF):
            m = np.nanmean(past[:, FLOOR == f])
            x[NZ + f] = (m if np.isfinite(m) else np.nanmean(row[FLOOR == f])) - 0.3
    return x


def pad_rows(rows, n=None):
    """Logged per-room rows as an (len(rows), n) float array, NaN for None and for rooms a row does not have yet
    (rows written before rooms were added to the house description)."""
    n = NZ if n is None else n
    out = np.full((len(rows), n), np.nan)
    for i, r in enumerate(rows):
        for j, v in enumerate((r or [])[:n]):
            if v is not None:
                out[i, j] = v
    return out


def nanmean0(a, axis=0):
    """np.nanmean without the 'Mean of empty slice' warning for all-NaN columns (they stay NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=axis)


def pad_q(Q):
    """Emitter heat with NC columns -> NZ columns (zero for uncontrolled rooms)."""
    Q = np.asarray(Q, float)
    if Q.shape[-1] == NZ:
        return Q
    out = np.zeros(Q.shape[:-1] + (NZ,))
    out[..., :NC] = Q
    return out


MASS_GAIN = 0.05     # share of a room's one-step surprise that is put down to its mass, at most the prior mass


def drive_rows(sys, p, data):
    """What every step adds to the state apart from the temperatures themselves, for a whole dataset: (n, NX), and
    the ventilation loss (n, 1) in W/K that still has to be charged against the room temperature."""
    Bd = sys[1]
    known, hv = zone_heat_inputs(p, data["S"][:, None], data["I"][:, None], data["Qv"][:, None], None)
    if data.get("Sh") is not None:
        known = known + shower_gain(p, np.asarray(data["Sh"], float))
    if data.get("Tp") is not None:
        known = known + plant_gain(p, np.asarray(data["Tp"], float))
    if data.get("Iz") is not None:                       # heat of appliances linked to a room
        known = known + np.nan_to_num(np.asarray(data["Iz"], float))
    q = pad_q(data["Qrad"]) + known + hv * data["T_o"][:, None]
    rows = np.outer(data["T_o"], Bd[:, 0]) + np.outer(data["T_att"], Bd[:, 1]) + q @ Bd[:, 2:].T
    if getattr(sys, "sun", None) is not None:
        rows = rows + (np.asarray(data["S"], float)[:, None] * p["g"]) @ sys.sun.T
    return rows, hv


def fill_rooms(Tz):
    """Room temperatures without gaps: a missing reading is the mean of its floor, else of the house, else the last
    known value of that room (20 °C when there never was one)."""
    Tz = np.asarray(Tz, float)
    if np.isfinite(Tz).all():
        return Tz
    Tz = Tz.copy()
    for f in range(NF):
        z = np.flatnonzero(FLOOR == f)
        Tz[:, z] = np.where(np.isfinite(Tz[:, z]), Tz[:, z], nanmean0(Tz[:, z], axis=1)[:, None])
    Tz = np.where(np.isfinite(Tz), Tz, nanmean0(Tz, axis=1)[:, None])
    for z in range(NZ):
        ok = np.flatnonzero(np.isfinite(Tz[:, z]))
        Tz[:, z] = Tz[ok[np.maximum(np.searchsorted(ok, np.arange(len(Tz)), side="right") - 1, 0)], z] if len(ok) else 20.0
    return Tz


def mass_history(sys, p, data, drive=None):
    """Mass temperature per floor at every step (n, NF), from the measured rooms and heat before it.

    Nobody measures the mass, but the history gives it away: a floor that was heated until just now is warm,
    whatever the rooms say. The model runs along with the rooms held at their measured temperature, and a small
    share of what it did not expect in the rooms corrects the mass. A missing room reading (fill_rooms) corrects
    nothing; over a step without weather or heat data the mass keeps its temperature. drive: drive_rows(), when
    the caller has it already.

    What is missed is heat, so a mass above its prior is corrected in proportion less. With the same share of
    degrees for every mass, a fit could hide any error of the heat balance in a hundredfold mass, where a small
    correction stands for kilowatts that nobody supplied."""
    Ad, Bd = sys
    n, seen = len(data["Tz"]), np.isfinite(np.asarray(data["Tz"], float))
    Tz = data["Tz_full"] if data.get("Tz_full") is not None else fill_rooms(data["Tz"])
    rows, hv = drive or drive_rows(sys, p, data)
    drive = rows + Tz @ Ad[:, :NZ].T - (hv * Tz) @ Bd[:, 2:].T
    gain = np.zeros((NF, NZ))
    prior = next(np.broadcast_to(v, n_) for name, n_, v, *_ in PARAM_SPEC if name == "Cm")
    for f in range(NF):
        share = MASS_GAIN * min(1.0, float(prior[f]) / float(p["Cm"][f]))
        gain[f, FLOOR == f] = share / max(int((FLOOR == f).sum()), 1)
    # x[k+1] = Amm x[k] + drive_m[k] + gain * (Tz[k+1] - Azm x[k] - drive_z[k]): one linear recursion
    usable = np.isfinite(drive[:-1]).all(axis=1)
    if seen.all() and usable.all():
        A = Ad[NZ:, NZ:] - gain @ Ad[:NZ, NZ:]
        push = drive[:-1, NZ:] + (Tz[1:] - drive[:-1, :NZ]) @ gain.T
        steps = ((A, b) for b in push)
    else:
        G = gain[None] * seen[1:, None, :]
        A = Ad[NZ:, NZ:] - G @ Ad[:NZ, NZ:]
        push = drive[:-1, NZ:] + np.einsum("kfz,kz->kf", G, Tz[1:] - drive[:-1, :NZ])
        A[~usable], push[~usable] = np.eye(NF), 0.0
        steps = zip(A, push)
    out = np.empty((n, NF))
    x = out[0] = start_state(Tz, 0)[NZ:]              # gaps filled: the log may start without a single reading
    for k, (a, b) in enumerate(steps, 1):
        x = out[k] = a @ x + b
    return out


def segment_sim(sys, p, data, starts, L):
    """Open-loop simulation with measured emitter heat, batched over segments. Returns predicted T_z (S, L, NZ)."""
    Ad, Bd = sys
    S = len(starts)
    if data.get("Tz_full") is None:
        data = dict(data, Tz_full=fill_rooms(data["Tz"]))
    rows, hv = drive_rows(sys, p, data)
    x = np.hstack([data["Tz_full"][starts], mass_history(sys, p, data, (rows, hv))[starts]]) if S else np.zeros((0, NX))
    step, vent = Ad.T, Bd[:, 2:].T
    out = np.empty((S, L, NZ))
    for k in range(L):
        idx = starts + k
        x = x @ step + rows[idx] - (hv[idx] * x[:, :NZ]) @ vent
        out[:, k] = x[:, :NZ]
    return out


def make_segments(n, L, stride, valid):
    """Start indices of fit segments of length L with at least 90 % valid data.

    Args:
        n: Number of steps in the data.
        L: Segment length (steps).
        stride: Distance between segment starts (steps).
        valid: Boolean array, True where all zone temperatures are known.

    Returns:
        Integer array of start indices.
    """
    starts = []
    for s in range(0, n - L, stride):
        if valid[s:s + L + 1].mean() > 0.9 and valid[s]:
            starts.append(s)
    return np.array(starts, int)


def model_h(p):
    """Steady-state transmission loss of the model to outdoors (W/K); an attic counts half because it sits
    roughly halfway between indoor and outdoor temperature, a roof without attic node counts fully."""
    return float(p["k_env"][0] * H_AIR_PRIOR.sum() + p["H_floor"][0] + (0.5 if ATTIC else 1.0) * p["Hc"][0] * TOP.sum())


def mass_tau_h(p):
    """Lumped mass time constant (h) of the fitted model: total heat capacity over total transmission
    loss, C/H. A heavy building (large Cm, small H) has a large tau; a light direct-air room a small one."""
    return float(np.sum(p["Cm"])) / max(model_h(p), 1e-6) / 3600.0


def estimate_tau(Tz, T_o, Q=None, dt=None, min_dT=3.0, min_pts=8, q_max=300.0, win=8, pct=50):
    """Lumped thermal time constant tau (s) from free-cooldown steps, the same observable as open-window
    detection: with no heat input a lumped building follows dT/dt = -(T_in - T_out)/tau, so every
    cooldown step gives tau_k = (T_in - T_out)/(-dT/dt). Slopes come from a short sliding linear fit
    (robust to sensor noise); the 80th percentile of tau_k picks the slow (mass-dominated) mode of a
    two-node building instead of the fast air mode; the median is robust to the noisy tail of a cooldown.

    Tz (n, NZ) zone temperatures, T_o (n,) outdoor temperature, Q (n,) total heat input (W) or None.
    Only steps with Q < q_max, T_in - T_out > min_dT and a falling temperature count.
    Returns {"tau_s", "tau_h", "n"} or None when there is too little cooldown data.
    """
    dt = DT if dt is None else float(dt)
    Tz = np.asarray(Tz, float)
    T_o = np.asarray(T_o, float)
    Tm = nanmean0(Tz[:, :NC], axis=1)
    n = min(len(Tm), len(T_o))
    if n < min_pts + 1:
        return None
    t = np.arange(n) * dt
    half = max(1, int(win) // 2)
    slope = np.full(n - 1, np.nan)
    for k in range(n - 1):
        a, b = max(0, k + 1 - half), min(n, k + 1 + half)
        if b - a >= 3:
            slope[k] = np.polyfit(t[a:b], Tm[a:b], 1)[0]
    dT = Tm[:n - 1] - T_o[:n - 1]
    ok = np.isfinite(slope) & np.isfinite(dT) & (dT > min_dT) & (slope < -1e-7)
    if Q is not None:
        Q = np.asarray(Q, float)
        ok &= Q[:n - 1] < q_max
    if int(ok.sum()) < min_pts:
        return None
    tau_k = dT[ok] / -slope[ok]
    tau = float(np.percentile(tau_k, pct))
    if not (1800.0 < tau < 30 * 86400.0):
        return None
    return {"tau_s": tau, "tau_h": tau / 3600.0, "n": int(ok.sum())}


def house_b_sigma():
    """How much constant heat (W) the rooms together may gain or lose unmeasured: as much as one room, for a big building half a
    kelvin of its loss."""
    return max(HOUSE_B_SIGMA, 0.5 * float(H_AIR_PRIOR.sum() + H_FLOOR_PRIOR))


def residuals(theta, data, starts, L, theta0, sig, w_prior, h_target=None, w_h=0.0,
              cm_target=None, w_cm=0.0):
    """Residual vector for the Levenberg–Marquardt fit.

    Prediction errors of all segments (open loop, measured emitter heat), plus prior terms
    w_prior·(theta − theta0)/sigma and, with h_target, a term that pulls the model's heat-loss coefficient
    towards the measured one. cm_target does the same for the total thermal mass (tau*H from a measured
    cooldown time constant), about 30 % tolerance.

    Args:
        theta: Fit vector.
        data: Dataset (see MPCEngine.dataset).
        starts: Segment start indices.
        L: Segment length (steps).
        theta0: Prior fit vector.
        sig: Prior sigma per element.
        w_prior: Weight of the prior terms.
        h_target: Measured transmission loss (W/K) or None.
        w_h: Weight of the h_target term.
        cm_target: Mass target from the cooldown tau (J/K) or None.
        w_cm: Weight of the cm_target term.

    Returns:
        1-D residual array.
    """
    p = unpack(theta)
    sysd = build_system(p)
    pred = segment_sim(sysd, p, data, starts, L)
    meas = data["Tz"][starts[:, None] + 1 + np.arange(L)[None, :]]
    r = pred - meas
    if data.get("w") is not None:                       # per-step trust (fitdata.trust_weights)
        r = r * np.asarray(data["w"], float)[starts[:, None] + 1 + np.arange(L)[None, :]][:, :, None]
    r = np.where(np.isnan(r), 0.0, r).ravel()
    extra = [w_prior * (theta - theta0) / sig]
    if NZ > 1:
        # heat can end up in another room than the model thinks; that all rooms together gain or lose many hundreds of
        # watts that nobody measures is unlikely, and it lets the fit trade heat loss against a constant (in a week of
        # the same weather they look alike)
        b = np.array(p["b"], float)
        if SHOWER >= 0:
            b[SHOWER] = 0.0
        extra.append(np.array([w_prior * float(b.sum()) / house_b_sigma()]))
    if h_target:
        # anchor to the measured heat-loss coefficient (soft, about 20 % tolerance)
        extra.append(np.array([w_h * math.log(model_h(p) / h_target) / 0.2]))
    if cm_target:
        # anchor the total mass to tau*H from the measured cooldown (soft, about 30 % tolerance)
        extra.append(np.array([w_cm * math.log(float(np.sum(p["Cm"])) / cm_target) / 0.3]))
    return np.concatenate([r] + extra)


def fit_building(data, p_init=None, L=4 * 24, stride=4 * 12, iters=25, w_prior=None, log=None,
                 h_target=None, cm_target=None):
    """Regularised Levenberg-Marquardt on 24 h free-run simulation error."""
    n = len(data["T_o"])
    valid = ~np.isnan(data["Tz"][:, :NC]).any(axis=1)
    starts = make_segments(n - 1, L, stride, valid)
    if len(starts) < 3:
        raise ValueError(f"too little data for a fit ({len(starts)} segments of 24 h)")
    data = dict(data, Tz_full=fill_rooms(data["Tz"]))            # the same for every trial
    p0 = p_init or default_params()
    lo, hi = bounds()
    theta = np.clip(pack(p0), lo, hi)
    theta0 = pack(default_params())
    sig = prior_sigma()
    if w_prior is None:
        w_prior = math.sqrt(len(starts) * L * NZ) * 0.03    # 1 sigma off the prior costs as much as 0.03 K RMS error
    w_h = math.sqrt(len(starts) * L * NZ) * 0.05
    w_cm = math.sqrt(len(starts) * L * NZ) * 0.05
    res = lambda th: residuals(th, data, starts, L, theta0, sig, w_prior, h_target, w_h, cm_target, w_cm)
    lam = 1e-2
    r = res(theta)
    cost = r @ r
    JtJ = None
    for it in range(iters):
        J = np.empty((len(r), len(theta)))
        for i in range(len(theta)):
            h = 1e-4 * max(1.0, abs(theta[i]))
            if theta[i] + h > hi[i]:
                h = -h                                       # beyond a bound the model does not notice anything
            t2 = theta.copy()
            t2[i] += h
            J[:, i] = (res(t2) - r) / h
        JtJ, Jtr = J.T @ J, J.T @ r
        # a parameter on its bound that wants to go further stays there; the others move without it
        free = ~(((theta <= lo) & (Jtr > 0)) | ((theta >= hi) & (Jtr < 0)))
        A, g = JtJ[np.ix_(free, free)], Jtr[free]
        improved = False
        for _ in range(8):
            step = np.zeros(len(theta))
            step[free] = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            t_new = np.clip(theta + step, lo, hi)
            r_new = res(t_new)
            c_new = r_new @ r_new
            if c_new < cost:
                theta, r, lam = t_new, r_new, max(lam / 3, 1e-6)
                improved = cost - c_new > 1e-6 * cost
                cost = c_new
                break
            lam *= 4
        if log:
            log(f"LM iter {it}: cost {cost:.2f}, lambda {lam:.1e}")
        if not improved:
            break
    p = unpack(theta)
    sc = score(p, data, starts, L)
    if JtJ is not None:
        sc["unc"] = learned_ratio(JtJ, sig, w_prior)
    return p, sc


def learned_ratio(JtJ, sig, w_prior):
    """How much each parameter group is still prior-dominated, from the fit's Gauss-Newton matrix.

    Posterior standard deviation over prior standard deviation per element (1 = the data told nothing,
    near 0 = well determined), averaged per PARAM_SPEC name. JtJ includes the prior rows, so the ratio
    never exceeds 1.
    """
    try:
        cov = np.linalg.inv(JtJ + 1e-12 * np.eye(len(JtJ)))
    except np.linalg.LinAlgError:
        return None
    prior_var = (np.asarray(sig, float) / max(float(w_prior), 1e-9)) ** 2
    ratio = np.sqrt(np.clip(np.diag(cov), 0, None) / prior_var)
    out, i = {}, 0
    for name, n, *_ in PARAM_SPEC:
        out[name] = round(float(np.clip(np.mean(ratio[i:i + n]), 0.0, 1.0)), 3)
        i += n
    return out


def score(p, data, starts=None, L=4 * 24, leads=(4, 24)):
    """RMSE per zone at given lead times (steps) for 24 h free-run segments. To judge a held-out stretch, pass
    all data with the starts in that stretch: what came before it warms up the mass temperature."""
    n = len(data["T_o"])
    if starts is None:
        valid = ~np.isnan(data["Tz"][:, :NC]).any(axis=1)
        starts = make_segments(n - 1, L, 4 * 6, valid)
    if len(starts) == 0:
        return {"n": 0}
    sysd = build_system(p)
    pred = segment_sim(sysd, p, data, starts, L)
    meas = data["Tz"][starts[:, None] + 1 + np.arange(L)[None, :]]
    err = pred - meas
    out = {"n": int(len(starts)), "rmse_all": float(np.sqrt(np.nanmean(err ** 2)))}
    for lead in leads:
        e = err[:, lead - 1, :]
        out[f"rmse_{lead // STEPS_PER_H}h"] = [float(v) for v in np.sqrt(nanmean0(e ** 2))]
    return out


def fit_plant(data, plant=None):
    """Stooklijn, emitter UA, buffer loss and COP from measured heat-pump data (15-min arrays)."""
    plant = dict(plant or DEFAULT_PLANT)
    plant["q_loss"] = min(float(plant["q_loss"]), DEFAULT_PLANT["q_loss"])      # up to 1.31 this could hold 800 W of radiators
    run = (data["Qhp"] > 500) & (data["dhw"] < 0.05) & ~np.isnan(data["Tw_meas"]) & ~np.isnan(data["sup_sp"])
    # diagnostics: how many 15-minute steps pass each condition
    info = {"steps": int(len(run)), "heat_on": int((data["Qhp"] > 500).sum()), "no_tapwater": int((data["dhw"] < 0.05).sum()),
            "outlet_known": int((~np.isnan(data["Tw_meas"])).sum()), "supply_sp_known": int((~np.isnan(data["sup_sp"])).sum()),
            "usable": int(run.sum())}
    if run.sum() > 30:
        X = np.column_stack([np.ones(run.sum()), data["sup_sp"][run], data["T_o"][run]])
        y = data["Tw_meas"][run]
        if np.ptp(data["sup_sp"][run]) < 1.0:       # setpoint never changed: c1 not identifiable -> keep slope 1
            c = np.linalg.lstsq(X[:, [0, 2]], y - X[:, 1], rcond=None)[0]
            st = [float(c[0]), 1.0, float(c[1])]
        else:
            st = [float(v) for v in np.linalg.lstsq(X, y, rcond=None)[0]]
        if st[2] > 0:
            # weather compensation never raises the water temperature when it gets warmer outside; a positive
            # coefficient is a correlation in the data (long cycles on mild afternoons). Fit without it.
            info["stooklijn_note"] = f"buitencoëfficiënt {st[2]:+.2f} op 0 gezet"
            if np.ptp(data["sup_sp"][run]) < 1.0:
                st = [float(np.mean(y - X[:, 1])), 1.0, 0.0]
            else:
                c = np.linalg.lstsq(X[:, :2], y, rcond=None)[0]
                st = [float(c[0]), float(c[1]), 0.0]
        plant["stooklijn"] = st
        info["stooklijn_n"] = int(run.sum())
        # COP only from steady running: compressor on in this and the previous step (>= 30 min)
        steady = run & np.concatenate([[False], run[:-1]])
        pel = data["Pel"][run] - plant["standby"]
        ok = (pel > 200) & steady[run]
        if ok.sum() > 20 and not plant.get("cop_fixed"):
            cop_m = data["Qhp"][run][ok] / pel[ok]
            tw, to = data["Tw_meas"][run][ok], data["T_o"][run][ok]
            carnot = (tw + 273.15) / np.maximum(tw - to + plant["lift"], 5)
            plant["eta"] = float(np.clip(np.median(cop_m / carnot), 0.2, 0.7))
            info["cop_median"] = float(np.median(cop_m))
        plant["q_max"] = float(max(4000.0, np.percentile(data["Qhp"][run], 95)))
    # emitters: 2-hour means of space-heating heat vs valve-weighted driving temperature
    space = np.where(data["dhw"] < 0.05, data["Qhp"], np.nan)
    Tw = water_temp(plant, data["sup_sp"], data["T_o"])
    drive = data["valve"] * np.maximum(Tw[:, None] - data["Tz"][:, :NC], 0)
    w = 8
    nb = len(space) // w
    Xb, yb = [], []
    for i in range(nb):
        sl = slice(i * w, (i + 1) * w)
        if np.isnan(space[sl]).any() or np.isnan(drive[sl]).any():
            continue
        Xb.append(np.concatenate([drive[sl].mean(axis=0), [1.0 if data["valve"][sl].sum() > 0 else 0.0]]))
        yb.append(space[sl].mean())
    if len(yb) > 20:
        Xb, yb = np.array(Xb), np.array(yb)
        coef = nnls(Xb, yb)
        pred0 = Xb @ coef
        r2 = 1 - np.sum((yb - pred0) ** 2) / max(np.sum((yb - yb.mean()) ** 2), 1e-9)
        info["emitter_r2"] = float(r2)
        info["emitter_used"] = bool(r2 > 0.3)
        # with a buffer tank, 2-hour heat-pump output and valve-weighted demand need not line up;
        # only trust the per-zone emitter capacities when they explain the data
        if r2 > 0.3 and coef[:NC].sum() > 10:
            ua = coef[:NC]
            ua = np.where(ua < 10, np.median(ua[ua >= 10]) if (ua >= 10).any() else 40.0, ua)
            ua = np.clip(ua, 10.0, 400.0)
            plant["UA"] = [float(v) for v in ua]
            # what the valves do not explain: radiators without a valve, thermostats that already say "idle", and pipes. The
            # first two warm the house (split_heat gives them their share); only what is left can be lost on the way
            known = np.where(np.isfinite(data["Tz"][:, NC:NZ]), data["Tz"][:, NC:NZ], 20.0)
            passive = np.nan_to_num((passive_ua(plant) * np.maximum(Tw[:, None] - known, 0)).sum(axis=1))
            plant["q_loss"] = float(np.clip(coef[NC] - passive[run].mean() if run.any() else coef[NC], 0.0, DEFAULT_PLANT["q_loss"]))
        info["emitter_n"] = int(len(yb))
    s, sol = data.get("solcast"), data["S"]
    if s is not None:
        fit = fit_solar_ratio(data.get("grid"), sol, s)
        if fit:
            plant["sol_ratio"] = fit["ratio"]
            plant["sol_ratio_h"] = fit["hourly"]
            info["sol_ratio"] = fit
    return plant, info


def fit_solar_ratio(grid, sol, pv, min_pv=150.0):
    """Window solar gain [W] per Solcast PV [W], overall and per hour of the day.

    Windows and panels rarely face the same way (here the windows peak around 10:30, the panels around 12:30),
    so one ratio gets the shape of the day wrong; the hourly profile fixes that. Days on which the gain sensor
    reads (almost) nothing while PV is clearly there are skipped: that is a missing or gap-filled sensor, not shade.

    Args:
        grid: Interval start times (epoch s), or None (then only the overall ratio).
        sol: Measured window gains (W).
        pv: Solcast PV estimate for the same intervals (W).
        min_pv: Only intervals with at least this much PV count.

    Returns:
        dict(ratio, hourly (24 values), n) or None with too little data.
    """
    sol = np.asarray(sol, float)
    pv = np.asarray(pv, float)
    ok = (pv > min_pv) & np.isfinite(sol) & np.isfinite(pv)
    hours = None
    if grid is not None:
        import time as _t
        lt = [_t.localtime(float(g)) for g in grid]
        hours = np.array([t.tm_hour for t in lt])
        day = np.array([t.tm_yday for t in lt])
        for dd in np.unique(day):
            m = day == dd
            if np.nanmax(np.where(m & np.isfinite(pv), pv, 0)) > 500 and np.nanmax(np.where(m & np.isfinite(sol), sol, 0)) < 50:
                ok &= ~m
    if ok.sum() <= 8:
        return None
    ratio = float(np.clip(np.sum(sol[ok] * pv[ok]) / np.sum(pv[ok] ** 2), 0.05, 8.0))
    hourly = [ratio] * 24
    if hours is not None:
        for h in range(24):
            m = ok & (hours == h)
            if m.sum() >= 4:
                hourly[h] = float(np.clip(np.median(sol[m] / pv[m]), 0.05, 8.0))
    return {"ratio": round(ratio, 3), "hourly": [round(v, 3) for v in hourly], "n": int(ok.sum())}


def solar_gain_forecast(plant, grid, pv):
    """Window gains (W) from a PV forecast, with the hourly ratio profile when it is known."""
    pv = np.asarray(pv, float)
    prof = plant.get("sol_ratio_h")
    if not prof or len(prof) != 24:
        return plant.get("sol_ratio", 1.0) * pv
    import time as _t
    h = np.array([_t.localtime(float(g)).tm_hour for g in grid])
    return np.asarray(prof, float)[h] * pv


def closed_loop_score(p, plant, data, starts, L=4 * 24):
    """RMSE of closed-loop predictions (emulated thermostats, real setpoints and supply setpoint) over 24 h
    segments: exactly what the MPC relies on. Data before the first start warms up the mass temperature."""
    sysd = build_system(p)
    mass = mass_history(sysd, p, data) if len(starts) else None
    errs = []
    for s0 in starts:
        sl = slice(s0, s0 + L)
        x0 = start_state(data["Tz"], s0)
        x0[NZ:] = mass[s0]
        inp = {k: data[k][sl] for k in ("T_o", "T_att", "S", "I", "Qv")}
        res = simulate(sysd, p, plant, x0, np.zeros(NZ), inp, data["sp"][sl], data["sup_sp"][sl])
        errs.append(res["T"][1:, :NZ] - data["Tz"][s0 + 1:s0 + 1 + L])
    E = np.array(errs)
    return float(np.sqrt(np.nanmean(E ** 2))) if len(errs) else float("nan")


def calibrate_emitters(p, plant, data, L=4 * 24, factors=(0.5, 0.7, 1.0, 1.4, 2.0, 2.8), passes=2, log=None,
                       leaks=(0.0, 0.1, 0.2, 0.3, 0.45, 0.6)):
    """Emitter capacity per zone (W/K) from closed-loop behaviour. The 2-hour regression of heat-pump output
    against valve states fails with a buffer tank; this asks instead: with which radiator capacities do the
    emulated thermostats reproduce the measured room temperatures? Afterwards the passive share ``leak``
    (emission of zones that do not ask for heat while the heat pump runs) is chosen the same way."""
    n = len(data["T_o"])
    valid = ~np.isnan(data["Tz"][:, :NC]).any(axis=1) & ~np.isnan(data["sp"]).any(axis=1)
    starts = make_segments(n - 1, L, 4 * 12, valid)
    if len(starts) < 2:
        return plant, {"emitter_cl": "te weinig data"}
    ua0 = np.asarray(plant["UA"], float)
    pl = dict(plant)

    def cost(ua):
        """Closed-loop error squared plus a small log-prior on the change of the emitter capacities."""
        pl["UA"] = [float(v) for v in ua]
        return closed_loop_score(p, pl, data, starts, L) ** 2 + 0.002 * float(np.sum(np.log(ua / ua0) ** 2))

    ua = ua0.copy()
    best = cost(ua)
    before = math.sqrt(max(best, 0))
    for _ in range(passes):
        for z in range(NC):
            base = ua[z]
            for f in factors:
                trial = ua.copy()
                trial[z] = float(np.clip(base * f, 15.0, 600.0))
                c = cost(trial)
                if c < best - 1e-6:
                    best, ua = c, trial
        factors = tuple(math.sqrt(f) for f in factors)        # finer second pass
    pl["UA"] = [round(float(v), 1) for v in ua]
    # passive radiators of uncontrolled rooms: same closed-loop search (the measured rooms judge it;
    # an unmeasured room's radiator is judged through its neighbours)
    upa = passive_ua(plant).copy()
    if upa.any():
        base_err = closed_loop_score(p, pl, data, starts, L)
        for j in np.flatnonzero(upa):
            b0 = upa[j]
            for f in (0.5, 0.7, 1.4, 2.0):
                trial = upa.copy()
                trial[j] = float(np.clip(b0 * f, 5.0, 600.0))
                pl["UA_p"] = [float(v) for v in trial]
                e = closed_loop_score(p, pl, data, starts, L)
                if e < base_err - 0.005:            # a real improvement, not noise (it drifted 0.5x a night)
                    base_err, upa = e, trial
        pl["UA_p"] = [round(float(v), 1) for v in upa]
    # passive emission of emitters in zones that do not call for heat while the heat pump runs (fan convectors,
    # leaky valves): the share of the capacity that still comes out, chosen by the same closed-loop error
    leak0 = float(plant.get("leak", 0.0))
    best_leak, best_err = leak0, closed_loop_score(p, pl, data, starts, L)
    for lk in leaks:
        if abs(lk - leak0) < 1e-9:
            continue
        pl["leak"] = lk
        e = closed_loop_score(p, pl, data, starts, L)
        if e < best_err * 0.98:
            best_leak, best_err = lk, e
    pl["leak"] = best_leak
    after = closed_loop_score(p, pl, data, starts, L)
    if log:
        log(f"emitters: {pl['UA']}, leak {best_leak:.2f} (closed-loop RMSE {before:.2f} -> {after:.2f} K)")
    return pl, {"emitter_cl_before": round(before, 3), "emitter_cl_after": round(after, 3), "UA": pl["UA"],
                "leak": best_leak, **({"UA_p": pl["UA_p"]} if pl.get("UA_p") and any(pl["UA_p"]) else {})}


def thermostat_offsets(data, min_steps=40, max_spread=None):
    """Where each zone thermostat really holds the temperature: median of (setpoint - T) over the steps in
    which it is cycling (valve open part of the hour, setpoint unchanged for 1 h, no tap water).
    An on/off thermostat with a cold tolerance hovers a bit under its setpoint; that is what the
    prediction should aim for. Returns (offsets, counts); None for zones without enough data.
    max_spread (K): also None when the middle half of the samples is wider than this. A room that is still
    warming up or cooling down (a heavy floor) is not held, and its median says nothing about the thermostat."""
    sp, T, v = data["sp"], data["Tz"], data["valve"]
    n = len(T)
    out, cnt = [], []
    kern = np.ones(4) / 4
    for z in range(NC):
        vf = np.convolve(np.nan_to_num(v[:, z]), kern, mode="same")
        steady = np.zeros(n, bool)
        steady[4:] = np.abs(sp[4:, z] - sp[:-4, z]) < 0.05       # setpoint unchanged for the last hour
        ok = (vf > 0.1) & (vf < 0.9) & steady & np.isfinite(T[:, z]) & np.isfinite(sp[:, z]) & (data["dhw"] < 0.05)
        e = (sp[:, z] - T[:, z])[ok]
        e = e[np.abs(e) < 1.5]
        cnt.append(int(len(e)))
        held = len(e) >= min_steps and (max_spread is None or np.subtract(*np.percentile(e, [75, 25])) <= max_spread)
        out.append(float(np.clip(np.median(e), -0.2, 0.7)) if held else None)
    return out, cnt


def gating_curve(dx, on, min_on=20):
    """Probability that a gating thermostat (e.g. Tado) calls for heat as a function of
    dx = setpoint - its own temperature. Logistic fit by Newton steps.
    Returns {"x50", "x90", "slope", "n", "n_on"} or None."""
    dx = np.asarray(dx, float)
    on = np.asarray(on, float)
    ok = np.isfinite(dx) & np.isfinite(on) & (np.abs(dx) < 4)
    dx, on = dx[ok], on[ok]
    n_on = int((on > 0.5).sum())
    if n_on < min_on or (len(on) - n_on) < min_on:
        return None
    X = np.column_stack([np.ones(len(dx)), dx])
    w = np.zeros(2)
    for _ in range(40):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (on - p) - 0.01 * w
        Hm = X.T @ (X * (p * (1 - p))[:, None]) + 0.01 * np.eye(2)
        w = w + np.linalg.solve(Hm, g)
    a, b = w
    if b <= 0.2:
        return {"n": int(len(on)), "n_on": n_on, "x50": None, "x90": None, "slope": round(float(b), 2),
                "note": "geen duidelijk verband tussen setpoint-afstand en vrijgave"}
    return {"n": int(len(on)), "n_on": n_on, "x50": round(float(-a / b), 2),
            "x90": round(float((math.log(9) - a) / b), 2), "slope": round(float(b), 2)}


def split_heat(plant, heat, Tw, Tz, valve):
    """Share the heat of the heating system (W) over the rooms: what the open valves and the radiators without a valve can give
    first, by size and by how much warmer the water is than the room. What is more than that came out of radiators that said
    "idle" (a pump that runs on, a valve that lags, a thermostat without a state) and goes to all of them by size.

    Args: heat (n,), Tw (n,) water, Tz (n, NZ) rooms (NaN = unknown), valve (n, NC) 0..1. Returns (n, NZ)."""
    heat, Tz = np.maximum(np.nan_to_num(np.asarray(heat, float)), 0.0), np.asarray(Tz, float)
    if np.isnan(Tz).any():
        known = np.isfinite(Tz)
        mean = np.where(known, Tz, 0.0).sum(axis=1) / np.maximum(known.sum(axis=1), 1)
        Tz = np.where(known, Tz, mean[:, None])
    v, leak = np.nan_to_num(np.asarray(valve, float)), float(plant.get("leak", 0.0))
    size = np.concatenate([np.asarray(plant["UA"], float), passive_ua(plant)])
    every = np.nan_to_num(size * np.maximum(np.asarray(Tw, float)[:, None] - Tz, 0.0))
    can = every * np.concatenate([v + leak * (1 - v), np.ones((len(heat), NZ - NC))], axis=1)
    total, all1 = can.sum(axis=1), every.sum(axis=1)
    first = np.minimum(heat, total)
    part = lambda w, t: np.divide(w, np.where(t > 0, t, 1.0)[:, None])
    # water that is not warmer than the rooms says nothing about the shares: by size alone
    rest = np.where(all1[:, None] > 0, part(every, all1), size / size.sum())
    return part(can, total) * first[:, None] + rest * (heat - first)[:, None]


def measured_emitter_heat(plant, data):
    """Split measured space-heating heat over the zones by valve-weighted emitter capacity."""
    space = np.where(data["dhw"] < 0.05, data["Qhp"], 0.0)
    space = np.convolve(np.nan_to_num(space), np.ones(4) / 4, mode="same")     # 1 h smoothing for the buffer
    Tw = water_temp(plant, data["sup_sp"], data["T_o"])
    return split_heat(plant, np.maximum(space - plant["q_loss"], 0), Tw, data["Tz"][:, :NZ], data["valve"])


# ----------------------------------------------------------------------------- Kalman filter
class Estimator:
    """Kalman filter on [T_z, T_m, d_z]; d_z are heat disturbances (W) per zone, random walk."""

    GATE = 3.0                      # a reading further off than this many standard deviations counts less

    def __init__(self, p, q_temp=0.06, q_mass=0.01, q_dist=15.0, r_meas=0.12):
        """Create the filter for parameter set ``p``.

        Args:
            p: Building parameters.
            q_temp: Process noise of the zone temperatures (K per step).
            q_mass: Process noise of the mass temperatures (K per step).
            q_dist: Random-walk step of the disturbances (W per step).
            r_meas: Measurement noise of the thermostats (K).
        """
        self.set_model(p)
        self.x = None
        self.P = None
        # an unmeasured room's disturbance is not observable: no random walk for it (stays 0)
        self.Qn = np.diag([q_temp ** 2] * NZ + [q_mass ** 2] * NF
                          + [q_dist ** 2 if MEASURED[z] else 0.0 for z in range(NZ)])
        self.r_meas = float(r_meas)
        self.R = np.eye(NZ) * r_meas ** 2

    def set_resolution(self, step):
        """Smallest step each thermometer can show (K, NZ): a sensor that rounds to whole degrees is off by up to half of it."""
        step = np.nan_to_num(np.asarray(step, float).ravel()[:NZ])
        self.R = np.diag(self.r_meas ** 2 + np.clip(step, 0.0, 2.0) ** 2 / 12.0)

    def set_model(self, p):
        """Rebuild the augmented system [T, d] for new parameters (after a refit)."""
        self.p = p
        self.system = build_system(p)
        self.sun = self.system.sun
        Ad, Bd = self.system
        self.Ad, self.Bd = Ad, Bd
        n = NX + NZ
        F = np.eye(n)
        F[:NX, :NX] = Ad
        F[:NX, NX:] = Bd[:, 2:]
        self.F = F
        self.H = np.zeros((NZ, n))
        self.H[:, :NZ] = np.eye(NZ)

    def init(self, Tz, Tm=None):
        """Start the filter from measured zone temperatures; mass slightly below, disturbances zero.

        Args:
            Tz: Zone temperatures (°C).
            Tm: Mass temperatures per floor (°C), estimated from Tz when None.
        """
        Tz = np.array(Tz, float)
        if np.isnan(Tz).any():                     # a room without a reading starts at the mean of its floor/house
            Tz = start_state(Tz[None, :], 0, 0)[:NZ]
        Tm = Tm if Tm is not None else [Tz[FLOOR == f].mean() - 0.3 for f in range(NF)]
        self.x = np.concatenate([Tz, Tm, np.zeros(NZ)])
        self.P = np.diag([0.1 if MEASURED[z] else 1.0 for z in range(NZ)] + [1.0] * NF
                         + [300.0 ** 2 if MEASURED[z] else 0.0 for z in range(NZ)])

    def step(self, u_To, u_Tatt, q_known, y, sun=None):
        """Predict with known inputs, then update with measurement y (NaN entries skipped). Returns innovation.
        sun: the part of q_known that is sunlight (W per zone), for houses with sun_to_mass."""
        x, Bd = self.x, self.Bd
        xp = self.F @ x
        xp[:NX] += Bd[:, 0] * u_To + Bd[:, 1] * u_Tatt + Bd[:, 2:] @ q_known
        if self.sun is not None and sun is not None:
            xp[:NX] += self.sun @ np.asarray(sun, float)
        Pp = self.F @ self.P @ self.F.T + self.Qn
        y = np.asarray(y, float)
        ok = ~np.isnan(y)
        innov = np.full(NZ, np.nan)
        if ok.any():
            H = self.H[ok]
            S = H @ Pp @ H.T + self.R[np.ix_(ok, ok)]
            e = y[ok] - H @ xp
            # a jump the house cannot make (a sensor in the sun, a bad value) is followed with care, not at once
            far = np.abs(e) / np.maximum(self.GATE * np.sqrt(np.diag(S)), 1e-9)
            S[np.diag_indices_from(S)] += np.diag(self.R)[ok] * (np.maximum(far, 1.0) ** 2 - 1.0)
            K = Pp @ H.T @ np.linalg.inv(S)
            innov[ok] = e
            xp = xp + K @ e
            Pp = (np.eye(len(xp)) - K @ H) @ Pp
        self.x, self.P = xp, Pp
        return innov

    @property
    def T(self):
        """Estimated temperatures of all nodes (zones, then mass)."""
        return self.x[:NX].copy()

    @property
    def d(self):
        """Estimated heat disturbance per zone (W)."""
        return self.x[NX:].copy()


# ----------------------------------------------------------------------------- criteria (multi-objective cost)
# Every term is expressed in euro, so a weight reads as "what is this worth to me":
#   energie      electricity x effective price (heat pump + fan)            [EUR]
#   comfort      below the lower limit of the comfort band (quadratic)      [EUR per K²h]  w_under
#                above the upper limit (overheating)                         [EUR per K²h]  w_over
#                below the preferred temperature, inside the band (linear)   [EUR per Kh]   w_track
#   lucht        CO2 above the target (linear) and above the maximum         [EUR per 100 ppm·h]  w_iaq
#   rust         heat pump on/off transitions                                [EUR per start]  w_cycle
#                changes of setpoint, supply, fan and blinds                 w_move...
# The effective price mixes the dynamic price with its mean (alpha: 0 = minimise kWh, 1 = minimise EUR) and,
# with w_pv, values electricity during an expected PV surplus at the export price ("eigen zon").
PROFILES = {
    "Comfort":       {"band": 0.3, "w_under": 8.0, "w_over": 2.0, "w_track": 0.20, "alpha": 0.5, "w_iaq": 0.10, "w_cycle": 0.00, "w_pv": 0.0, "w_warm": 0.5},
    "Balans":        {"band": 0.6, "w_under": 6.0, "w_over": 1.0, "w_track": 0.05, "alpha": 0.7, "w_iaq": 0.05, "w_cycle": 0.02, "w_pv": 0.0, "w_warm": 0.3},
    "Zuinig":        {"band": 1.0, "w_under": 4.0, "w_over": 0.5, "w_track": 0.005, "alpha": 0.0, "w_iaq": 0.02, "w_cycle": 0.03, "w_pv": 0.0, "w_warm": 0.2},
    "Goedkoop":      {"band": 1.0, "w_under": 4.0, "w_over": 0.5, "w_track": 0.005, "alpha": 1.0, "w_iaq": 0.02, "w_cycle": 0.02, "w_pv": 0.0, "w_warm": 0.1, "raise_max": 1.0},
    "Gezonde lucht": {"band": 0.5, "w_under": 6.0, "w_over": 1.0, "w_track": 0.05, "alpha": 0.7, "w_iaq": 0.30, "w_cycle": 0.02, "w_pv": 0.0, "w_warm": 0.3},
    "Zon":           {"band": 0.8, "w_under": 5.0, "w_over": 0.5, "w_track": 0.01, "alpha": 1.0, "w_iaq": 0.05, "w_cycle": 0.02, "w_pv": 1.0, "w_warm": 0.05, "raise_max": 1.0},
}
DEFAULT_WEIGHTS = dict(PROFILES["Balans"], w_move=0.01, w_move_fan=0.01, w_move_blind=0.05, w_term=0.7, w_iaq_hi=1.0,
                       raise_max=0.5, sun_w=1000.0, warm_k=1.0, w_preheat=0.10)
# mass time constant (h) from which the optimiser treats the building as heavy: at or above it the
# preheat penalty is zero, towards zero it grows to full strength (light direct-air rooms must not
# be preheated: the heat does not store)
TAU_HEAVY_H = 100.0
AIR_TARGETS = {"Ruim": (800, 1000), "Normaal": (1000, 1200), "Zuinig": (1200, 1400)}     # target, maximum ppm
ATG_CLASSES = {"I": (2.0, 3.0), "II": (3.0, 4.0), "III": (4.0, 5.0)}                    # +upper, -lower (EN 16798-1)
COOLED_LIMITS = {"I": 25.5, "II": 26.0, "III": 27.0}     # upper limit of a home that has cooling (EN 16798-1, table for living spaces)


def running_mean_outdoor(daily_means):
    """EN 16798-1 running mean outdoor temperature from the daily means of the previous days (newest last)."""
    w = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2]
    d = [v for v in daily_means[::-1] if v is not None and np.isfinite(v)][:7]
    if not d:
        return None
    ww = w[:len(d)]
    return float(np.dot(ww, d) / sum(ww))


def atg_limits(trm, cls="II"):
    """Adaptive comfort limits (°C): comfort temperature 0.33·Trm + 18.8; upper valid from Trm 10, lower from 15."""
    up, lo = ATG_CLASSES.get(cls, ATG_CLASSES["II"])
    t_up = 0.33 * float(np.clip(trm, 10, 30)) + 18.8 + up
    t_lo = 0.33 * float(np.clip(trm, 15, 30)) + 18.8 - lo
    return t_lo, t_up


def comfort_band(pref_sp, band, atg_lo, atg_up, night=None, night_min=None):
    """Temperatures (not setpoints) per step and zone.
    pref   preferred temperature = baseline setpoint - thermostat offset
    lower  pref - band, but a zone kept warmer than the ATG lower limit is not let below that limit;
           a zone the user keeps cooler (bedroom) keeps the plain band
    upper  ATG upper limit, never below pref + 0.5
    night  bool per step: inside the night window the lower limit drops to night_min and pref = lower
           (the setpoint is released; MPC decides whether lowering pays off)"""
    pref = np.asarray(pref_sp, float) - THERMOSTAT_OFFSET
    lo = np.asarray(atg_lo, float)
    lo = lo[:, None] if lo.ndim == 1 else lo
    lower = pref - band
    keep = pref >= lo
    lower = np.where(keep, np.minimum(pref, np.maximum(lower, lo)), lower)
    up = np.asarray(atg_up, float)
    up = up[:, None] if up.ndim == 1 else up
    upper = np.maximum(up, pref + 0.5)
    if night is not None and night_min is not None:
        nm = np.asarray(night_min, float)[None, :]
        lower = np.where(night[:, None], np.minimum(lower, nm), lower)
        pref = np.where(night[:, None], lower, pref)
    return pref, lower, upper


def effective_price(price, w, pv=None, base_load=400.0, export=0.05):
    """Price the optimiser counts electricity at.

    alpha mixes the dynamic price with its mean (0 = minimise kWh, 1 = minimise EUR). With w_pv, steps with
    an expected PV surplus (PV minus base load) move towards the export price.

    Args:
        price: Price per step (EUR/kWh).
        w: Weights with ``alpha`` and ``w_pv``.
        pv: PV forecast per step (W) or None.
        base_load: Household load that PV covers first (W).
        export: Export price (EUR/kWh).

    Returns:
        Effective price per step.
    """
    price = np.asarray(price, float)
    a = float(np.clip(w.get("alpha", 1.0), 0, 1))
    eff = a * price + (1 - a) * float(np.mean(price))
    if pv is not None and w.get("w_pv", 0) > 0:
        s = np.clip((np.asarray(pv, float)[:len(eff)] - base_load) / 1000.0, 0, 1) * float(w["w_pv"])
        eff = (1 - s) * eff + s * np.minimum(export, eff)
    return eff


def plan_terms(res, ctx, w):
    """Cost terms (EUR) and their physical measures for one simulated plan, or arrays of them for several."""
    P = np.asarray(res["P"])
    N = P.shape[-1]
    dth = DT / 3600.0
    T = res["T"][..., 1:, :NC]
    room_steps = (-2, -1)
    aux = res.get("Pfan", 0.0) + res.get("Pcool", 0.0) + res.get("Ppump", 0.0)
    P = P + aux
    q = res["Q"].sum(axis=-1)
    if ctx.get("heat_carrier") == "gas" and ctx.get("price_gas") is not None:
        # gas boiler: delivered heat is priced per kWh_thermal at the gas price; only auxiliary
        # electric (fans, cooling, pump) stays on the electricity price. kWh reported as thermal kWh.
        eta = float(ctx.get("gas_eta", 0.95))
        qloss = float(ctx.get("q_loss_w", 0.0))
        fuel = res.get("F")                              # what the boiler burns, with a storage tank in between too
        if fuel is None:
            fuel = (q + (res["Qp"].sum(axis=-1) if res.get("Qp") is not None else 0.0) + qloss) / eta
        kwh = np.sum(fuel, axis=-1) * DT / 3.6e6
        energy = np.sum(np.asarray(ctx["price_gas"][:N], float) * fuel, axis=-1) * DT / 3.6e6
        energy = energy + np.sum(ctx["price_eff"][:N] * np.broadcast_to(aux, P.shape), axis=-1) * DT / 3.6e6
    else:
        kwh = np.sum(P, axis=-1) * DT / 3.6e6
        energy = np.sum(ctx["price_eff"][:N] * P, axis=-1) * DT / 3.6e6
    under = np.maximum(ctx["lower"][:N] - T, 0)
    over = np.maximum(T - ctx["upper"][:N], 0)
    kh_under, kh_over = np.sum(under, axis=room_steps), np.sum(over, axis=room_steps)
    kh_pref = np.sum(np.maximum(ctx["pref"][:N] - T, 0), axis=room_steps)
    # warmer than wanted: inside the ATG band, but more than warm_k above the preferred temperature is what makes
    # residents reach for the thermostat. Linear and mild, so sun overshoot costs little, but heating into it does.
    kh_warm = np.sum(np.maximum(T - ctx["warm"][:N], 0), axis=room_steps) if ctx.get("warm") is not None else 0.0 * kwh
    comfort = (w["w_under"] * (np.sum(under * under, axis=room_steps) + 0.5 * kh_under)
               + w["w_over"] * (np.sum(over * over, axis=room_steps) + 0.5 * kh_over)
               + w["w_track"] * kh_pref + w.get("w_warm", 0.0) * kh_warm) * dth
    out = {"energie": energy, "comfort": comfort, "kwh": kwh, "kh_onder": kh_under * dth, "kh_boven": kh_over * dth,
           "kh_voorkeur": kh_pref * dth, "kh_warm": kh_warm * dth, "lucht": 0.0 * kwh, "ppmh": 0.0 * kwh, "co2_max": None}
    C = res.get("C")
    if C is not None:
        ex = np.maximum(C[..., 1:] - ctx["co2_target"], 0)
        hi = np.maximum(C[..., 1:] - ctx["co2_max"], 0)
        out["lucht"] = (w["w_iaq"] * np.sum(ex, axis=-1) / 100 + w["w_iaq_hi"] * np.sum((hi / 100) ** 2, axis=-1)) * dth
        out["ppmh"] = np.sum(ex, axis=-1) * dth
        out["co2_max"] = np.max(C, axis=-1)
    on = q > 300
    out["starts"] = np.sum(on[..., 1:] & ~on[..., :-1], axis=-1)
    out["rust"] = w["w_cycle"] * out["starts"]
    out["totaal"] = out["energie"] + out["comfort"] + out["lucht"] + out["rust"]
    if P.ndim == 1:
        out = {k: v if v is None else int(v) if k == "starts" else float(v) for k, v in out.items()}
    return out


def under_kh(res, sp_ref, tol=0.2):
    """Comfort shortfall in degree-hours (K h) against the setpoints, summed over zones."""
    T = res["T"][1:, :NC]
    return float(np.sum(np.maximum(sp_ref[:len(T)] - THERMOSTAT_OFFSET - tol - T, 0)) * DT / 3600)


# ----------------------------------------------------------------------------- island operation / autonomy
def extend_inputs(inp, n):
    """Extend forecast arrays to n steps by repeating their last 24 h."""
    out = {}
    day = 24 * STEPS_PER_H
    for k, v in inp.items():
        v = np.asarray(v, float)
        if len(v) >= n:
            out[k] = v[:n]
            continue
        last = v[-day:] if len(v) >= day else v
        reps = int(math.ceil((n - len(v)) / len(last)))
        # 2-D arrays (Iz: n x NZ) must repeat along axis 0 only; a scalar reps would tile
        # every column (np.tile((96, 7), 4) -> (96, 28)) and break the concatenate
        out[k] = np.concatenate([v, np.tile(last, (reps,) + (1,) * (v.ndim - 1))])[:n]
    return out


def autonomy(sys, p, plant, x0, d0, inp, *, t_min=17.0, sup=35.0, essential_w=300.0,
             pv_w=None, battery_kwh=0.0, battery_cap_kwh=0.0, days=7, infiltration=45.0):
    """What happens if the grid is gone now.

    coast_h        hours until the coldest zone drops below t_min without any heating
    heat_kwh_24h   electricity needed to keep every zone at >= t_min for the next 24 h
    hours          hours the battery (+ pessimistic PV) carries essential load + that survival heating
    hours_noheat   same, without heating (house coasts)
    Pessimistic: no solar gains through windows, only people as internal gain."""
    n = days * 24 * STEPS_PER_H
    e = extend_inputs(inp, n)
    e["S"] = np.zeros(n)
    e["I"] = np.full(n, 150.0 + 0.8 * essential_w)     # people + the essential load that still runs
    p = dict(p, b=np.minimum(p["b"], 0.0))              # unexplained extra gains are not counted on
    tt = np.arange(n) * DT
    e["T_att"] = e["T_o"] + (e["T_att"][0] - e["T_o"]) * np.exp(-tt / (24 * 3600))   # no buffer heat: attic cools
    e["Qv"] = np.full(n, infiltration)                  # fan off, only infiltration
    d0 = np.minimum(np.asarray(d0, float), 0.0)
    off = np.full((n, NC), 5.0)
    coast = simulate(sys, p, plant, x0, d0, e, off, np.full(n, sup))
    tmin = coast["T"][1:, :NC].min(axis=1)
    below = np.nonzero(tmin < t_min)[0]
    coast_h = float(below[0] / STEPS_PER_H) if len(below) else float(days * 24)
    hold = simulate(sys, p, plant, x0, d0, e, np.full((n, NC), t_min + THERMOSTAT_OFFSET), np.full(n, sup))
    heat = np.nan_to_num(np.where(hold["Q"].sum(axis=1) > 1, hold["P"], 0.0))
    pv = np.zeros(n) if pv_w is None else extend_inputs({"pv": pv_w}, n)["pv"]

    def carry(load):
        """Hours until the battery is empty for a given load profile (PV covers what it can)."""
        soc = battery_kwh
        for k in range(n):
            soc = min(battery_cap_kwh, soc - (load[k] - pv[k]) * DT / 3.6e6)
            if soc < 0:
                return k / STEPS_PER_H
        return float(days * 24)

    ess = np.full(n, essential_w)
    return {"coast_h": round(coast_h, 1),
            "heat_kwh_24h": round(float(np.nansum(heat[:24 * STEPS_PER_H]) * DT / 3.6e6), 1),
            # electricity per day once the house has cooled down to t_min (last day of the horizon)
            "heat_kwh_day": round(float(np.nansum(heat[-24 * STEPS_PER_H:]) * DT / 3.6e6), 1),
            "hours": round(carry(ess + heat), 1), "hours_noheat": round(carry(ess), 1),
            "t_min": t_min, "battery_kwh": round(battery_kwh, 1), "days": days,
            "coast_curve": [round(float(v), 2) for v in tmin[::STEPS_PER_H]]}


def fan_flow(fan, pct):
    """Mechanical ventilation (m³/h) and fan power (W) for a fan percentage."""
    pct = np.asarray(pct, float)
    return fan["qv_a"] + fan["qv_b"] * pct, fan["power_w"] * (pct / 100.0) ** 3 + 2.0


def blind_effect(bl, pos, N):
    """Solar factor per zone and reduction of the heat-loss coefficient (W/K) for blind positions (100 = open)."""
    closed = 1.0 - np.asarray(pos, float) / 100.0
    Fsol = np.ones(closed.shape[:-1] + (N, NZ))
    dH = np.zeros(Fsol.shape)
    Fsol[..., bl["zone"]] = 1.0 - (1.0 - bl["fc"]) * closed
    dH[..., bl["zone"]] = bl["dH"] * closed
    return Fsol, dH


def evaluate_plan(sys, p, plant, x0, d0, inp, sp, sup, ctx, fan_pct=None, blind_pos=None, weights=None):
    """Simulate one fixed plan (per-step arrays) with the actuator models of ctx and return (res, terms)."""
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    N = len(sup)
    ik = dict(inp)
    Pfan = np.zeros(N)
    fan, blind, co2 = ctx.get("fan"), ctx.get("blind"), ctx.get("co2")
    if fan is not None and fan_pct is not None:
        ik["Qv"], Pfan = fan_flow(fan, fan_pct)
    if blind is not None and blind_pos is not None:
        ik["Fsol"], ik["dH"] = blind_effect(blind, blind_pos, N)
    res = simulate(sys, p, plant, x0, d0, ik, sp, sup)
    res["Pfan"] = Pfan
    if co2:
        res["C"] = co2_sim(co2["C0"], co2["E"][:N], np.asarray(ik["Qv"][:N], float), co2["qinf"], co2["V"], co2["cout"])
    return res, plan_terms(res, ctx, w)


def block_starts(n, length, events=()):
    """First step of every decision block over n steps: a new block at every event and at least every
    ``length`` steps. Without events: 0, length, 2*length, ..."""
    cuts = sorted({0, int(n), *(int(e) for e in events if 0 < e < n)})
    if len(cuts) == 2:
        return np.arange(0, n, length)
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        parts = int(math.ceil((b - a) / length))
        out += [a + (b - a) * i // parts for i in range(parts)]
    return np.array(out)


def price_steps(price, most=8):
    """Steps at which the price really changes: jumps of more than a quarter of its range over the
    horizon, at most the ``most`` largest. Returns (all steps, steps where it goes up)."""
    jump = np.diff(np.asarray(price, float))
    k = np.flatnonzero(np.abs(jump) > 0.25 * max(float(np.ptp(price)), 1e-9))
    k = np.sort(k[np.argsort(-np.abs(jump[k]), kind="stable")][:most])
    return k + 1, k[jump[k] > 0] + 1


def optimise(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, *,
             block_h=2, shift_set=(-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5),
             sup_delta=(-10, -8, -6, -4, -2, 0, 2, 4), sup_limits=(28.0, 55.0), fixed_zones=None,
             weights=None, passes=3, init=None, tau_d=6 * 3600.0, zone_offsets=(-0.5, 0.0, 0.5, 1.0)):
    """Coordinate descent over block-wise decisions (2 h blocks):
       shift  common setpoint shift (K) on every zone's baseline setpoint, kept inside the comfort band
       sup    supply (stooklijn) setpoint
       fan    ventilation level (%)                    when ctx["fan"] is set
       blind  blind position (%, 100 = open)           when ctx["blind"] is set
    ctx: pref/lower/upper (N, NC) temperatures of the controlled zones, price_eff (N), optional co2 / fan / blind models.
    A trial change in block b only re-simulates from the start of that block. Trials that do not depend on each other
    are simulated together (see search); the result is that of trying them one by one.
    init: decisions of an earlier solution to start from (warm start).
    Optional, off by default:
       ctx["lead_set"]  optimal start: for every rise of the schedule, how many steps earlier the higher
                        setpoint applies, and whether it pauses from the last price rise before it
       ctx["align"]     start a new block at price jumps and schedule changes, so that "warm until the
                        price goes up" is a plan that exists; init["age"] = steps since that solution."""
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    N = len(sup_base)
    bl = block_h * STEPS_PER_H
    gas = ctx.get("heat_carrier") == "gas" and ctx.get("price_gas") is not None
    jumps, dearer = price_steps((ctx["price_gas"] if gas else ctx["price_eff"])[:N])
    sched = 1 + np.flatnonzero((np.abs(np.diff(sp_base[:N], axis=0)) > 0.3).any(axis=1))
    bs = block_starts(N, bl, [*jumps, *sched] if ctx.get("align") else ())
    nb = len(bs)
    be = np.append(bs[1:], N)                        # end of every block
    bi = np.repeat(np.arange(nb), be - bs)           # block of every step
    fixed = np.zeros(NC, bool) if fixed_zones is None else np.asarray(fixed_zones, bool)
    fan, blind, co2 = ctx.get("fan"), ctx.get("blind"), ctx.get("co2")
    # the setpoint that keeps a room on a limit lies the thermostat's own offset above it: measured per
    # room when the fit knows it, the common default otherwise
    th_off = np.asarray(plant.get("th_offset") or THERMOSTAT_OFFSET, float)
    # Rooms may lag behind the limit (comfort_ref), but the thermostat keeps asking for it: a lower setpoint with
    # hotter water looks as good in the model, while a slow floor stores that heat and overshoots.
    sp_lo = np.minimum(ctx["lower"][:N] + th_off, sp_base)       # normal control is always allowed
    sp_hi = np.maximum(ctx["upper"][:N] + th_off, sp_base)
    if ctx.get("sp_cap") is not None:
        # no pre-heating far above the normal setpoint (and none at all in sunny hours): the ATG upper limit
        # is ~25 °C in winter, which is allowed but not what anyone expects from their thermostat
        sp_hi = np.maximum(np.minimum(sp_hi, ctx["sp_cap"][:N]), sp_base)
    # optimal start (ctx["lead_set"], quarters): per rise of the schedule, how long before it the higher
    # setpoint already applies. Without it the schedule itself is followed, as before.
    leads = tuple(int(v) for v in (ctx.get("lead_set") or ()))
    edges = (1 + np.flatnonzero((np.diff(sp_base[:N], axis=0) > 0.3).any(axis=1))) if leads else np.array([], int)

    def early(arr, lead, pause):
        out = np.array(arr[:N], float)
        for e, L, P in zip(edges, lead, pause):
            a, b = max(0, int(e - L)), max(0, int(e - P))
            out[a:b] = np.maximum(out[a:b], arr[e])
        return out

    first = lambda arr, b: arr[bs[b]]
    snap = lambda v, levels: float(min(levels, key=lambda L: abs(L - v)))

    dec = {"shift": np.zeros(nb), "sup": np.array([first(sup_base, b) for b in range(nb)], float), "zoff": np.zeros(NC)}
    if len(edges):
        dec["lead"], dec["pause"] = np.zeros(len(edges)), np.zeros(len(edges))
    if fan:
        dec["fan"] = np.array([snap(first(fan["base"], b), fan["levels"]) for b in range(nb)])
    if blind:
        dec["blind"] = np.array([snap(first(blind["base"], b), blind["levels"]) for b in range(nb)])
    normal = {k: v.copy() for k, v in dec.items()}
    if init and init.get("starts") is not None:
        # an aligned plan: look up what it decided for the same moment, age steps ago
        old, age = np.asarray(init["starts"]), int(init.get("age", 0))
        for k in ("shift", "sup", "fan", "blind"):
            if k in dec and init.get(k) is not None:
                dec[k] = np.asarray(init[k], float)[np.searchsorted(old, np.minimum(bs + age, N - 1), side="right") - 1]
        dec["zoff"] = np.array(init["zoff"], float)
        was = {int(e) - age: i for i, e in enumerate(init.get("edges", ()))}
        for i, e in enumerate(edges):
            if int(e) in was:
                dec["lead"][i], dec["pause"][i] = init["lead"][was[int(e)]], init["pause"][was[int(e)]]
    elif init:
        for k, v in init.items():
            if k in dec and len(v) == len(dec[k]):
                dec[k] = np.array(v, float)

    def arrays(d, base=False):
        """Per-step setpoints, supply, fan and blinds for a set of block decisions (or the normal plan). With an extra
        first axis on every decision: for several sets at once."""
        if base:
            sp = sp_base
            su = np.clip(sup_base, *sup_limits)
        else:
            b0, lo, hi = sp_base, sp_lo, sp_hi
            if len(edges) and d["lead"].any():
                b0, lo = started(d["lead"], d["pause"])
                hi = np.maximum(sp_hi, b0)
            sp = np.where(fixed, sp_base, np.clip(b0 + d["shift"][..., bi, None] + d["zoff"][..., None, :], lo, hi))
            su = np.clip(d["sup"][..., bi], *sup_limits)
        out = {"sp": sp, "sup": su}
        if fan:
            f = fan["base"] if base else d["fan"][..., bi]
            if fan.get("least") is not None:
                f = np.maximum(f, fan["least"])
            out["fan"] = np.where(np.isnan(fan["fixed"]), f, fan["fixed"])
        if blind:
            b_ = blind["base"] if base else d["blind"][..., bi]
            out["blind"] = np.where(np.isnan(blind["fixed"]), b_, blind["fixed"])
        return out

    risen = {}

    def started(lead, pause):
        """The schedule and its lower limit with these early starts."""
        if lead.ndim > 1:
            return tuple(np.stack(x) for x in zip(*(started(*row) for row in zip(lead, pause))))
        key = (lead.tobytes(), pause.tobytes())
        if key not in risen:
            risen[key] = early(sp_base, lead, pause), early(sp_lo, lead, pause)
        return risen[key]

    def run(a, k0=0, prev=None):
        """Simulate from step k0, re-using prev (same decisions before k0). ``a`` may hold several plans."""
        ik = {k: (v[k0:] if hasattr(v, "__len__") and len(v) == N else v) for k, v in inp.items()} if k0 else dict(inp)
        qv, Pfan = np.broadcast_to(np.asarray(inp["Qv"][:N], float), a["sup"].shape), np.zeros(a["sup"].shape)
        if fan:
            qv, Pfan = fan_flow(fan, a["fan"])
            ik["Qv"] = qv[..., k0:]
        if blind:
            ik["Fsol"], ik["dH"] = (v[..., k0:, :] for v in blind_effect(blind, a["blind"], N))
        pl = dict(plant, storage_T0=float(prev["Tw"][k0])) if k0 and plant.get("storage_c") else plant
        res = simulate(sys, p, pl, prev["T"][k0] if k0 else x0, np.asarray(d0) * math.exp(-k0 * DT / tau_d), ik,
                       a["sp"][..., k0:, :], a["sup"][..., k0:], tau_d)
        if co2:
            res["C"] = co2_sim(prev["C"][k0] if k0 else co2["C0"], co2["E"][k0:N], qv[..., k0:], co2["qinf"], co2["V"],
                               co2["cout"])
        if k0:
            many = a["sup"].shape[:-1]
            for k, v in res.items():
                if k != "Tw_end":
                    old = prev[k][:k0]
                    res[k] = np.concatenate([np.broadcast_to(old, many + old.shape), v], axis=len(many))
        res["Pfan"] = Pfan
        return res

    # terminal value: heat left in the building at the end of the horizon (relative to the baseline plan)
    # is worth what it would cost to deliver later, discounted for losses. Without this the plan
    # "coasts" into the end of the horizon because the future after it is free.
    base_a = arrays(dec, base=True)
    base_res = run(base_a)
    # the hard comfort limit never asks more than normal control would achieve: a zone that cannot reach its
    # setpoint anyway (small emitter, tap-water run, model error) must not drive the whole plan to its maximum.
    # Below the setpoint, inside that, only the mild linear preference (w_track) applies.
    # ctx["comfort_ref"] (n, NC) replaces that yardstick: the temperatures the house would have had if the existing
    # control had simply kept running, so that a plan never uses the cold it caused itself as an excuse. It is
    # given, not simulated, so it holds as it is: 0.05 K below it all winter counts as discomfort.
    ref = ctx.get("comfort_ref")
    ref = base_res["T"][1:, :NC] - 0.05 if ref is None else np.asarray(ref, float)[:N]
    ctx = dict(ctx, lower=np.minimum(ctx["lower"][:N], ref))
    Cap = np.concatenate([p["Cz"], p["Cm"]])
    tail = slice(max(0, N - 12 * STEPS_PER_H), N)
    if gas:
        # gas boiler: heat left in the building at the horizon end is valued at the gas price
        # (per kWh_thermal over boiler efficiency), so the plan pre-charges before a gas peak
        p_end = float(np.mean(np.asarray(ctx["price_gas"], float)[:N][tail]))
        cop_end = float(ctx.get("gas_eta", 0.95))
    else:
        p_end = float(np.mean(ctx["price_eff"][:N][tail]))
        cop_end = float(np.mean(cop(plant, base_res["Tw"][tail], inp["T_o"][:N][tail])))
    # term_scale > 1 when the 7-day outlook predicts a cold snap: heat left in the building at the end of
    # the horizon is then worth more, so the plan pre-heats before the snap (set by the engine, see cold_snap)
    eur_per_j = w["w_term"] * p_end / cop_end / 3.6e6 * float(ctx.get("term_scale", 1.0))
    # preheat penalty for light buildings: a positive shift (or per-zone offset) only stores heat when the
    # mass time constant is large; in a light direct-air room it is lost straight away, so it is penalised
    tau_mass_h = ctx.get("tau_mass_h")
    if tau_mass_h is None:
        tau_mass_h = mass_tau_h(p)
    light = min(1.0, max(0.0, 1.0 - float(tau_mass_h) / TAU_HEAVY_H))

    def moves(d):
        """Penalty for changes between blocks and for per-zone offsets (EUR)."""
        m = w["w_move"] * (np.abs(np.diff(d["sup"])).sum(-1) + 5 * np.abs(np.diff(d["shift"])).sum(-1)
                           + 2 * np.abs(d["zoff"]).sum(-1))
        if fan:
            # only increases are penalised: a level the plan comes DOWN from must not be sticky
            # (the energy saved by lowering the fan is smaller than the move penalty, so a wrong
            # high level would otherwise survive every warm start)
            m = m + w["w_move_fan"] * np.maximum(np.diff(d["fan"]), 0.0).sum(-1) / 20.0
        if blind:
            m = m + w["w_move_blind"] * np.count_nonzero(np.diff(d["blind"]), axis=-1)
        return m

    def total(d, res):
        """Total cost of a plan (or of several): criteria terms, terminal value, move and preheat penalties."""
        t = plan_terms(res, ctx, w)
        term = -eur_per_j * ((res["T"][..., -1, :] - base_res["T"][-1]) @ Cap)
        if res.get("Tw_end") is not None and base_res.get("Tw_end") is not None:
            # heat left in the stored water counts like heat left in the building
            term = term - eur_per_j * float(plant.get("storage_c", 0.0)) * (res["Tw_end"] - base_res["Tw_end"])
        pre = w.get("w_preheat", 0.0) * light * (np.maximum(d["shift"], 0.0).sum(-1)
                                                 + np.maximum(d["zoff"], 0.0).sum(-1))
        return t["totaal"] + term + moves(d) + pre, t, term

    cur_res = run(arrays(dec))
    best = total(dec, cur_res)[0]
    n_eval = 1

    def search(groups):
        """Try groups of changes in order and keep every change that lowers the cost; True when one did.

        A group is a function that returns (step, trials): alternatives for the same decisions, which differ from the
        plan so far (dec) from that step on. The groups after an improvement start from the improved plan. So that they
        can still be simulated together, several groups are tried on the plan as it is: when one of them improves it,
        the groups after that one are done again. As long as nothing improves, more go together."""
        nonlocal best, dec, cur_res, n_eval
        changed, i, width = False, 0, 1
        while i < len(groups):
            some = [(g, k0, t) for g in range(i, min(i + width, len(groups)))
                    for k0, trials in [groups[g]()] for t in trials]
            hit = None
            if some:
                D = {k: np.stack([t[k] for *_, t in some]) for k in dec}
                res = run(arrays(D), min(k0 for _, k0, _ in some), cur_res)
                for j, c in enumerate(total(D, res)[0]):
                    if hit is not None and some[j][0] != some[hit][0]:
                        break
                    n_eval += 1
                    if c < best - 1e-5:
                        best, hit = float(c), j
            if hit is None:
                i, width = i + width, 2 * width
            else:
                i, width, changed, dec = some[hit][0] + 1, 1, True, some[hit][2]
                cur_res = {k: v[hit] for k, v in res.items()}
        return changed

    def change(**new):
        """The plan so far with other values for some decisions (which are never changed in place)."""
        return {**dec, **new}

    def one(var, i, v):
        """The plan so far with one other value."""
        new = dec[var].copy()
        new[i] = v
        return new

    def candidates(var, b, pass_no):
        """Values to try for one decision in one block (all on the first pass, neighbours later)."""
        if var == "sup":
            base = first(sup_base, b)
            opts = sorted({float(np.clip(base + c, *sup_limits)) for c in sup_delta})
        elif var == "shift":
            if fixed.all():
                return []
            opts = list(shift_set)
        elif var == "fan":
            sl = slice(bs[b], be[b])
            if not np.isnan(fan["fixed"][sl]).any():
                return []
            opts = list(fan["levels"])
        else:
            sl = slice(bs[b], be[b])
            if not np.isnan(blind["fixed"][sl]).any():
                return []
            day = blind["day"][sl].mean() > 0.5
            if day:
                opts = [L for L in blind["levels"] if L >= blind["min_day"] or blind["close_ok"][sl].any()]
            else:
                opts = list(blind["levels"])
        if pass_no == 0:
            return opts
        i = min(range(len(opts)), key=lambda j: abs(opts[j] - dec[var][b])) if opts else 0
        return opts[max(0, i - 2): i + 3]

    def lead_moves(rises):
        """(lead, pause) to try before these schedule rises: hold on from the start, or pause while the price is
        up; for several rises at once the pauses are taken from the first one."""
        if not len(rises):
            return []
        pauses = sorted({0, *(int(rises[0]) - int(j) for j in dearer)})
        return [(v, q) for v in leads for q in pauses if 0 <= q < max(v, 1)]

    def early_start():
        # optimal start before anything else, and from the normal programme: once the search has settled on
        # another level for the whole day, a start time that needs the normal level is never found any more.
        # Together with the water temperature, because an early start is what makes cooler water possible.
        water = sorted({0, *sup_delta[::2]})
        return 0, [dict(normal, lead=np.full(len(edges), float(v)), pause=np.full(len(edges), float(pause)),
                        sup=np.clip(normal["sup"] + ds, *sup_limits))
                   for v, pause in lead_moves(edges) for ds in water]

    def whole(var, values):
        """The same for every block (a level change that only pays off as a whole is never found block by block,
        because each single block pays the move penalty twice)."""
        return lambda: (0, [change(**{var: v}) for v in values if not np.allclose(v, dec[var])])

    def lead_of(i, e):
        # hold on from the start, or pause while the price is up
        return lambda: (max(0, int(e) - max(leads)),
                        [change(lead=one("lead", i, v), pause=one("pause", i, q)) for v, q in lead_moves([e])
                         if (v, q) != (dec["lead"][i], dec["pause"][i])])

    def offset_of(z):
        # per zone a fixed extra offset over the whole horizon: a zone that cannot keep up (small emitter) can be
        # raised without lifting every other room with it
        return lambda: (0, [change(zoff=one("zoff", z, v)) for v in zone_offsets if abs(v - dec["zoff"][z]) >= 1e-6])

    def block_of(var, b, pass_no):
        return lambda: (int(bs[b]), [change(**{var: one(var, b, v)}) for v in candidates(var, b, pass_no)
                                     if abs(v - dec[var][b]) >= 1e-6])

    order = ["sup", "shift"] + (["fan"] if fan else []) + (["blind"] if blind else [])
    sup_blocks = np.asarray(sup_base, float)[bs]
    for pass_no in range(passes):
        groups = [early_start] if pass_no == 0 and len(edges) else []
        if not fixed.all():
            groups.append(whole("shift", [np.full(nb, float(v)) for v in shift_set]))
        groups.append(whole("sup", [np.clip(sup_blocks + v, *sup_limits) for v in sup_delta]))
        groups += [lead_of(i, e) for i, e in enumerate(edges)]
        groups += [offset_of(z) for z in range(NC) if not fixed[z]]
        if fan and pass_no == 0:
            # coming down from a wrong 100 % only pays off as a whole: the need-based pattern and every constant level
            groups.append(whole("fan", [np.asarray(fan["base"], float)[bs], *(np.full(nb, float(L)) for L in fan["levels"])]))
        groups += [block_of(var, b, pass_no) for b in range(nb) for var in order]
        if not search(groups):
            break
    a = arrays(dec)
    res = run(a)
    cost, terms, term = total(dec, res)
    base_terms = plan_terms(base_res, ctx, w)
    if ctx.get("align"):
        dec["starts"], dec["edges"] = bs, edges
    return {"sp": a["sp"], "sup": a["sup"], "fan": a.get("fan"), "blind": a.get("blind"), "res": res,
            "cost": cost, "terms": terms, "terminal": term, "base_terms": base_terms,
            "energy_cost": terms["energie"], "comfort_cost": terms["comfort"],
            "shift_blocks": dec["shift"], "decisions": {k: [float(x) for x in v] for k, v in dec.items()},
            "n_eval": n_eval, "base_res": base_res, "base": base_a}


# ----------------------------------------------------------------------------- time-series helpers
def resample_steps(changes, grid, dt=DT):
    """Time-weighted mean of a step-held signal on a grid of interval starts (epoch s).

    changes: list of (epoch_s, value or None), sorted. None/NaN = unavailable (excluded from the mean).
    Returns array len(grid); NaN where the signal was unavailable during the whole interval."""
    grid = np.asarray(grid, float)
    out = np.full(len(grid), np.nan)
    if not changes:
        return out
    t = np.array([c[0] for c in changes], float)
    v = np.array([np.nan if c[1] is None else c[1] for c in changes], float)
    edges = np.concatenate([grid, [grid[-1] + dt]])
    # breakpoints: change times inside the window and the grid edges
    bp = np.unique(np.concatenate([edges, t[(t > edges[0]) & (t < edges[-1])]]))
    idx = np.searchsorted(t, bp[:-1], side="right") - 1
    val = np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)
    dur = np.diff(bp)
    good = ~np.isnan(val)
    cum_v = np.concatenate([[0], np.cumsum(np.where(good, val * dur, 0))])
    cum_t = np.concatenate([[0], np.cumsum(np.where(good, dur, 0))])
    pos = np.searchsorted(bp, edges)
    sv = cum_v[pos[1:]] - cum_v[pos[:-1]]
    st = cum_t[pos[1:]] - cum_t[pos[:-1]]
    ok = st > 0.2 * dt
    out[ok] = sv[ok] / st[ok]
    return out


def interp_forecast(points, grid):
    """Linear interpolation of (epoch_s, value) forecast points onto grid, held flat at the ends."""
    if not points:
        return None
    pts = sorted(points)
    t = np.array([a for a, _ in pts], float)
    v = np.array([b for _, b in pts], float)
    return np.interp(np.asarray(grid, float) + DT / 2, t, v)
