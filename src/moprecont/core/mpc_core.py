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
from functools import lru_cache

import numpy as np

DT = 900.0                      # s, model step
STEPS_PER_H = int(3600 / DT)
RHO_C = 1204.0 / 3600.0         # W per (m3/h) per K
THERMOSTAT_OFFSET = 0.15        # on/off thermostat (cold tolerance 0.3, hot 0) hovers ~0.15 K under setpoint


def _finite(value):
    """Return True when ``value`` is a finite scalar (not NaN/inf)."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False

# ----------------------------------------------------------------------------- building description
# Incremented on every configure() call so cached system matrices can never
# survive a house/topology change with the same numeric parameter vector.
CONFIG_REVISION = 0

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

    Controlled zones must come first: index 0..NC-1 are the zones with a setpoint, NC..NZ-1 the uncontrolled
    rooms. Setpoints, emitter heat and capacities (UA) have NC columns; temperatures and states have NZ."""
    global SHOWER, PLANT, PASSIVE, MEASURED, ZONES, NZ, NC, CTRL, ATTIC, FLOOR, FLOOR_LEVELS, NF, TOP, NEIGH, NEIGH_V, H_AIR_PRIOR, H_FLOOR_PRIOR, INT_SHARE, SOL_PRIOR, NX, \
        PARAM_SPEC, EMITTER_TYPES, CONFIG_REVISION
    CONFIG_REVISION += 1
    b = dict(DEFAULT_BUILDING, **(building or {}))
    zs = list(b["zones"])
    ctrl = [z.get("controlled", True) is not False for z in zs]
    if any(c and not ctrl[i - 1] for i, c in enumerate(ctrl) if i):
        raise ValueError("controlled zones must come before uncontrolled rooms")
    ZONES = [z["id"] for z in zs]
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
        ("Cm", NF, cm_prior, "log", 0.8),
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
        ("r_zone", 1, 0.25, "lin", 0.15),  # radiant gain entering the zone/inner-surface node directly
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

# A physically zero gain is valid for an uncontrolled room, but log-parameters
# need a finite prior.  This floor is numerically negligible and keeps pack /
# bounds finite for passive rooms with no solar or internal gain.
LOG_PRIOR_FLOOR = 1e-9


def default_params():
    """Prior building parameters for the configured network.

    Returns:
        dict name -> array, one entry per PARAM_SPEC row (solar shares from the zone configuration).
    """
    p = {}
    for name, n, prior, transform, _ in PARAM_SPEC:
        if name == "g":
            p[name] = SOL_PRIOR.copy()
        elif np.ndim(prior) > 0:
            p[name] = np.broadcast_to(np.asarray(prior, float), (n,)).astype(float).copy()
        else:
            p[name] = np.full(n, float(prior))
        if transform == "log":
            p[name] = np.maximum(p[name], LOG_PRIOR_FLOOR)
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
        # Older serialized state files predate the radiant-route parameter.
        value = p.get(name, default_params()[name]) if name == "r_zone" else p[name]
        v = np.asarray(value, float).reshape(n)
        out.append(np.log(np.maximum(v, LOG_PRIOR_FLOOR)) if tr == "log" else v)
    return np.concatenate(out)


def bounds():
    """Hard limits: prior +/- 3 sigma (log params: a factor e^(3*sigma)), biases +/- 600 W."""
    c, s = pack(default_params()), prior_sigma()
    lo, hi = c - 3 * s, c + 3 * s
    offset = 0
    for name, n, *_ in PARAM_SPEC:
        if name == "r_zone":
            # A radiant fraction is a physical share, not a free signed bias.
            lo[offset] = 0.0
            hi[offset] = 1.0
        elif name == "fs":
            # `fs` describes floor-slab emission only.  A radiator or direct-air
            # coil has fs=0 by definition; fitting it otherwise lets a building
            # fit disguised emitter dynamics as a case-specific correction.
            for z in range(n):
                if z < len(EMITTER_TYPES) and "floor" in EMITTER_TYPES[z]:
                    lo[offset + z] = 0.0
                    hi[offset + z] = 1.0
                else:
                    lo[offset + z] = 0.0
                    hi[offset + z] = 0.0
        offset += n
    return lo, hi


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
def _build_system_uncached(p, dt=DT):
    """Discrete system x+ = Ad x + Bd u,  u = [T_o, T_att, q_1..q_NZ].

    ``dt`` is optional so the FCU/PI path can integrate its fast controller and
    room response on a 60 s grid without changing the production 900 s model.
    """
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
    B = np.zeros((NX, 2 + NZ))
    B[:, :2] = gb / C[:, None]
    fs = np.clip(np.asarray(p["fs"], float), 0.0, 1.0)   # per-zone share of emitter heat into the floor slab
    for z in range(NZ):
        m = NZ + FLOOR[z]
        B[z, 2 + z] = (1.0 - fs[z]) / C[z]
        B[m, 2 + z] += fs[z] / C[m]
    n, m = NX, B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A * dt
    M[:n, n:] = B * dt
    E = expm(M)
    return E[:n, :n], E[:n, n:]


def _system_cache_key(p, dt):
    values = []
    defaults = default_params()
    for name, n, *_ in PARAM_SPEC:
        # r_zone was added after older state files were written.
        value = p.get(name, defaults[name]) if name == "r_zone" else p[name]
        values.append((name, tuple(np.asarray(value, float).ravel())))
    return CONFIG_REVISION, float(dt), tuple(values)


@lru_cache(maxsize=512)
def _build_system_cached(key):
    revision, dt, values = key
    p = {name: np.asarray(value, float) for name, value in values}
    return _build_system_uncached(p, dt=dt)


def build_system(p, dt=DT):
    """Cached discrete system; the key includes every fitted value and configure() revision."""
    return _build_system_cached(_system_cache_key(p, dt))


def heat_input_matrices(p, dt=DT):
    """Return direct-zone and floor-mass input matrices for known heat.

    ``build_system``'s heat columns describe emitter heat and therefore include
    the fitted emitter ``fs`` split.  Known solar/internal/ventilation heat must
    not use that split.  These two matrices provide the two physical routes:
    direct zone injection and injection into the floor/mass node.  The state
    transition is identical; only the input columns differ.
    """
    direct_p = dict(p)
    direct_p["fs"] = np.zeros(NZ)
    mass_p = dict(p)
    mass_p["fs"] = np.ones(NZ)
    _, bd_direct = build_system(direct_p, dt=dt)
    _, bd_mass = build_system(mass_p, dt=dt)
    return bd_direct[:, 2:], bd_mass[:, 2:]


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


def circuit_loss_eligible(plant):
    """Whether a plant class can take the algebraic circuit-loss Qsrc path.

    Only generic supply-actuator plants without water storage, a direct
    source model, a coil/FCU controller or valve dynamics reach the Cs==0
    branch of :func:`simulate` that can emit a circuit-loss ``Qsrc``.
    Storage/source plants emit their own Qsrc; every other class keeps the
    established fallback behaviour.
    """
    if plant is None:
        return False
    if float(plant.get("storage_c", 0.0) or 0.0) > 0.0:
        return False
    if (plant.get("source_q") is not None or plant.get("coil_target") is not None
            or plant.get("fcu_pi") is not None):
        return False
    if _valve_dynamics(plant) is not None:
        return False
    return True


def emits_circuit_qsrc(plant):
    """True when :func:`simulate` emits Qsrc from the identified circuit loss.

    Plant classes without the circuit model keep Qsrc ABSENT (not zero) so the
    plan_terms fallback branch is unchanged.
    """
    return bool(plant is not None and plant.get("circuit_loss") is not None
                and circuit_loss_eligible(plant))


def circuit_loss_w(coef, t_water, flow_fraction, t_amb):
    """Identified boiler-circuit loss L = a + b*max(T_w - T_amb, 0) + c*flow (W).

    Losses are non-negative by definition; the fit rejects coefficients that
    would need negative losses inside the identification window, and this
    evaluation clips at zero as a final physical safety net outside it.
    """
    a, b, c = (float(v) for v in coef)
    return max(a + b * max(float(t_water) - float(t_amb), 0.0)
               + c * float(flow_fraction), 0.0)


def _source_feedback_command(source_q, heat_need, water_room_delta, q_max):
    """Compressor command that follows a one-step room-heat request.

    Direct-source FMUs do not emulate a thermostat when their compressor input
    is overridden.  The tail therefore needs an explicit, model-based feedback
    policy instead of replaying an open-loop baseline compressor trace.  The
    fitted source map is monotone on [0, 1]; bisection avoids assuming a
    particular quadratic coefficient sign and keeps the passive emitter term.
    """
    c1, c2, ua_emit = (float(v) for v in source_q)
    passive = ua_emit * max(float(water_room_delta), 0.0)
    required = float(np.clip(heat_need, 0.0, float(q_max))) - passive
    if required <= 0.0:
        return 0.0

    def controlled(u):
        return c1 * u + c2 * u * u

    if controlled(1.0) <= required:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if controlled(mid) < required:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pi_output(error, integral, k, ymin, ymax):
    """Limited, reverse-acting PI output before the supply-temperature map."""
    u = float(k) * (float(error) + float(integral))
    return float(np.clip(u, float(ymin), float(ymax))), u


def pi_step(error, integral, dt, k, ti, ymin, ymax, ni=0.9):
    """Exact zero-order-hold update of the Buildings ``LimPID`` integrator.

    The FMU uses ``u = k*(error + I)``, ``y = clip(u, ymin, ymax)`` and
    ``dI/dt = (error + (y-u)/(k*Ni))/Ti``.  During saturation this is an
    exponential approach to an equilibrium with time constant ``Ni*Ti``;
    outside saturation it is a linear integrator.  A single explicit Euler
    step is not valid for the bench's 900 s (or 3600 s) control interval.
    ``error`` is held constant over ``dt``; callers can use the interval mean
    when they have both endpoint temperatures.
    """
    e = float(error)
    i = float(integral)
    duration = max(0.0, float(dt))
    k, ti = float(k), float(ti)
    ymin, ymax = float(ymin), float(ymax)
    ni = float(ni)
    if k <= 0.0 or ti <= 0.0:
        raise ValueError("PI gain and Ti must be positive")
    if duration == 0.0:
        y, u = pi_output(e, i, k, ymin, ymax)
        return i, y, u
    if ni <= 0.0:
        # A zero anti-windup time constant is not a usable Buildings
        # configuration, but retain the plain integrator as a safe fallback.
        i += e * duration / ti
        y, u = pi_output(e, i, k, ymin, ymax)
        return i, y, u

    i_lo = ymin / k - e
    i_hi = ymax / k - e
    tau = ni * ti
    remaining = duration
    # At most a few region transitions occur for a constant error.  The
    # boundary derivatives agree, so there is no chattering at a limit.
    for _ in range(12):
        tol = 1e-12 * max(1.0, abs(i), abs(i_lo), abs(i_hi))
        if i < i_lo - tol or (i <= i_lo + tol and e < 0.0):
            region = -1
        elif i > i_hi + tol or (i >= i_hi - tol and e > 0.0):
            region = 1
        else:
            region = 0
        if region == 0:
            rate = e / ti
            if abs(rate) < 1e-15:
                remaining = 0.0
                break
            boundary = i_hi if rate > 0.0 else i_lo
            t_boundary = (boundary - i) / rate
            if t_boundary < -tol:
                # This can only be round-off at a region boundary.
                i = boundary
                continue
            t_boundary = max(0.0, t_boundary)
            if t_boundary >= remaining:
                i += rate * remaining
                remaining = 0.0
                break
            i = boundary
            remaining -= t_boundary
            continue

        limit = ymin if region < 0 else ymax
        equilibrium = (ni - 1.0) * e + limit / k
        # A saturated integrator leaves its region only when its equilibrium
        # lies beyond the corresponding unsaturated boundary.
        crosses = equilibrium > i_lo if region < 0 else equilibrium < i_hi
        if crosses:
            if region < 0:
                ratio = (equilibrium - i_lo) / (equilibrium - i)
            else:
                ratio = (equilibrium - i_hi) / (equilibrium - i)
            if 0.0 < ratio < 1.0:
                t_boundary = -tau * math.log(ratio)
                if t_boundary < remaining:
                    i = i_lo if region < 0 else i_hi
                    remaining -= max(0.0, t_boundary)
                    continue
        i = equilibrium + (i - equilibrium) * math.exp(-remaining / tau)
        remaining = 0.0
        break
    y, u = pi_output(e, i, k, ymin, ymax)
    return i, y, u


def _pump_pi_step_linear(error0, error1, integral, dt, k, ti, ymin, ymax, ni,
                         substeps=None):
    """Integrate a LimPID over ``dt`` with error linear from ``error0`` to ``error1``.

    Returns ``(integral_end, y_mean, y_end)``: the end integrator state, the
    time-averaged limited output (trapezoid over the substeps) and the end
    output.  Each substep uses :func:`pi_step` with its midpoint error, so the
    exact anti-windup dynamics are retained; the output average uses boundary
    values, which makes the flow fraction an interval mean instead of an
    endpoint sample.  A single 900 s ZOH error is not accurate enough when the
    room temperature moves within the step.
    """
    e0, e1 = float(error0), float(error1)
    i = float(integral)
    duration = max(0.0, float(dt))
    if substeps is None:
        if duration <= 0.0:
            substeps = 1
        else:
            # Adapt the resolution to the error change: a nearly constant
            # error needs one exact pi_step, while a fast transient gets up to
            # 60 s substeps.  This keeps the MPC horizon affordable without
            # losing accuracy (validated on the FMU identification data).
            base = max(1, int(round(duration / 60.0)))
            substeps = max(1, min(base, int(math.ceil(abs(e1 - e0) / 0.05))))
    n = max(1, int(substeps))
    if duration == 0.0:
        y, _ = pi_output(e0, i, k, ymin, ymax)
        return i, y, y
    h = duration / n
    y_start, _ = pi_output(e0, i, k, ymin, ymax)
    bounds = [y_start]
    for j in range(n):
        e_mid = e0 + (e1 - e0) * (j + 0.5) / n
        i, _, _ = pi_step(e_mid, i, h, k, ti, ymin, ymax, ni)
        e_bound = e0 + (e1 - e0) * (j + 1) / n
        y_bound, _ = pi_output(e_bound, i, k, ymin, ymax)
        bounds.append(y_bound)
    y_mean = float(np.mean([0.5 * (bounds[j] + bounds[j + 1]) for j in range(n)]))
    return i, y_mean, bounds[-1]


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


SPLIT_HEAT_KEYS = ("S_rad", "S_con", "I_rad", "I_con", "I_lat")


def has_split_heat_inputs(data):
    """Whether the input carries explicit radiant/convective heat channels."""
    return any(k in data for k in SPLIT_HEAT_KEYS)


def _heat_channel(value, n, name):
    """Return a scalar/total or per-zone heat channel on an ``n`` row grid.

    One-dimensional channels are total watts over time.  Two-dimensional
    channels may already be per-zone (the final dimension is NZ); a singleton
    final dimension is broadcast in the allocation below.  This keeps the
    legacy ``S``/``I`` convention and also accepts FMU's per-room channels.
    """
    if value is None:
        return None
    a = np.asarray(value, float)
    n = max(1, int(n))
    if a.ndim == 0:
        return np.full(n, float(a))
    if a.ndim == 1:
        if len(a) == n:
            return a
        if len(a) == 1:
            return np.full(n, float(a[0]))
        if len(a) == NZ:
            return np.tile(a, (n, 1))
        raise ValueError(f"{name} has {len(a)} rows; {n} required")
    if a.ndim == 2 and a.shape[1] in (1, NZ):
        if a.shape[0] == n:
            return a
        if a.shape[0] == 1:
            return np.repeat(a, n, axis=0)
    raise ValueError(f"{name} has shape {a.shape}; expected ({n},) or ({n}, {NZ})")


def _solar_heat(channel, g):
    """Allocate a solar channel with the per-zone solar coefficients."""
    g = np.asarray(g, float)
    if channel.ndim == 1:
        return channel[:, None] * g[None, :]
    return channel * g


def _internal_heat(channel, p):
    """Allocate an internal-gain channel with the zone internal shares."""
    k = float(np.asarray(p["kI"], float).ravel()[0])
    if channel.ndim == 1:
        return k * channel[:, None] * INT_SHARE[None, :]
    if channel.shape[-1] == 1:
        return k * channel * INT_SHARE
    # A two-dimensional NZ channel is already room-allocated.
    return k * channel


def zone_heat_inputs_split(p, S, I, Qv, Tz, Iz=None, Sh=None, Tp=None,
                           S_rad=None, S_con=None, I_rad=None, I_con=None, I_lat=None):
    """Return ``(direct_zone, mass_radiant, ventilation)`` heat inputs in W.

    The legacy ``S``/``I`` channels remain valid and are routed directly to
    the zone.  Optional ``S_rad``/``S_con`` and ``I_rad``/``I_con``/``I_lat``
    channels describe the physical FMU split: transmitted solar and radiant
    internal gains enter the surface/mass node, while convective and latent
    gains enter the zone air.  Missing halves are inferred from the legacy
    total rather than silently discarded.

    Emitter heat is deliberately not an argument here.  It keeps its own
    ``fs`` split in :func:`build_system`; applying that split to solar,
    internal gains or ventilation was a structural error.
    """
    tz = np.asarray(Tz, float)
    s0 = np.asarray(S)
    if s0.ndim and s0.shape[0] > 1:
        n = int(s0.shape[0])
    elif tz.ndim > 1:
        n = int(tz.shape[0])
    else:
        n = 1
    st = _heat_channel(S, n, "S")
    it = _heat_channel(I, n, "I")
    g = np.asarray(p["g"], float)

    if S_rad is not None or S_con is not None:
        if S_rad is not None:
            sr = _heat_channel(S_rad, n, "S_rad")
            sc = _heat_channel(S_con, n, "S_con") if S_con is not None else st - sr
        else:
            sc = _heat_channel(S_con, n, "S_con")
            sr = st - sc
        solar_direct = _solar_heat(sc, g)
        solar_mass = _solar_heat(sr, g)
    else:
        solar_direct = _solar_heat(st, g)
        solar_mass = np.zeros((n, NZ))

    if I_rad is not None or I_con is not None or I_lat is not None:
        if I_rad is not None:
            ir = _heat_channel(I_rad, n, "I_rad")
            ic = _heat_channel(I_con, n, "I_con") if I_con is not None else it - ir
        elif I_con is not None:
            ic = _heat_channel(I_con, n, "I_con")
            ir = it - ic
        else:
            ir = np.zeros(n)
            ic = it
        il = _heat_channel(I_lat, n, "I_lat") if I_lat is not None else np.zeros(n)
        # MixedAirHeatMassBalance connects both convective and latent heat to
        # vol.heatPort.  Latent gain also drives a moisture flow in the FMU;
        # this dry-air RC model retains the heat port, not that moisture state.
        internal_direct = _internal_heat(ic, p) + _internal_heat(il, p)
        internal_mass = _internal_heat(ir, p)
    else:
        internal_direct = _internal_heat(it, p)
        internal_mass = np.zeros((n, NZ))

    if S_rad is not None or S_con is not None or I_rad is not None or I_con is not None:
        # The inner surface/zone node receives a fitted share of radiant heat;
        # the remainder enters the thermal-mass node.  This is a global model
        # parameter, not a per-case threshold or an evaluation-set calibration.
        r_zone = float(np.clip(np.asarray(p.get("r_zone", 0.25), float).ravel()[0], 0.0, 1.0))
        solar_direct = solar_direct + r_zone * solar_mass
        solar_mass = (1.0 - r_zone) * solar_mass
        internal_direct = internal_direct + r_zone * internal_mass
        internal_mass = (1.0 - r_zone) * internal_mass

    direct = solar_direct + internal_direct + np.asarray(p["b"], float)[None, :]
    mass = solar_mass + internal_mass
    if Iz is not None:
        direct = direct + np.asarray(Iz, float)
    if Sh is not None and SHOWER >= 0:
        sh = np.ravel(np.asarray(Sh, float))
        direct = direct + shower_gain(p, sh[0] if sh.size == 1 else sh)
    if Tp is not None and PLANT >= 0:
        tp = np.ravel(np.asarray(Tp, float))
        direct = direct + plant_gain(p, tp[0] if tp.size == 1 else tp)
    qv = _heat_channel(Qv, n, "Qv")
    vent = RHO_C * (qv[:, None] if qv.ndim == 1 else qv) / NZ
    return direct, mass, vent


def zone_dc_gain(sys):
    """Steady-state temperatuurstijging per zone per watt warmte in die zone zelf (K/W).

    x_ss = (I - Ad)^-1 Bd u; per zone de eigen warmte-inbreng-kolom. De inverse
    1/dc_gain is de effectieve watt-per-kelvin (H_eff) waarmee de engine een geleerd
    apparaat-contrast (delta_k in K) terugrekenen naar warmtestroom in W."""
    Ad, Bd = sys
    M = np.linalg.inv(np.eye(Ad.shape[0]) - Ad) @ Bd
    return np.array([float(M[z, 2 + z]) for z in range(NZ)])


# ----------------------------------------------------------------------------- simulation (prediction mode)
def _fcu_vector(value, n, name):
    """Return a scalar-filled or correctly sized FCU forecast vector.

    Short forecasts are an error, not an implicit edge hold: silently padding
    them would change the meaning of a receding-horizon plan.
    """
    arr = np.asarray(value, float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if len(arr) < n:
        raise ValueError(f"{name} forecast has {len(arr)} rows; {n} required")
    return arr[:n]


def _actuator_vector(value, n):
    """Return one normalized actuator command per step without hidden edge holds."""
    arr = np.asarray(value, float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    arr = arr.reshape(-1)
    if len(arr) < n:
        raise ValueError(f"actuator forecast has {len(arr)} rows; {n} required")
    return np.clip(arr[:n], 0.0, 1.0)


def _supply_override(inp, sup, n):
    """Return the optional measured-supply mask and its validated supply vector."""
    sup_arr = _fcu_vector(sup, n, "sup")
    raw = inp.get("supply_override")
    if raw is None:
        return None, sup_arr
    mask = np.asarray(raw, bool).reshape(-1)
    if len(mask) == 1 and n > 1:
        mask = np.full(n, bool(mask[0]))
    if len(mask) != n:
        raise ValueError("supply_override must have one entry per simulation step")
    if mask.any() and not np.all(np.isfinite(sup_arr[mask])):
        raise ValueError("supply_override requires finite measured supply values")
    return mask, sup_arr


def _simulation_heat_inputs(p, inp, n, d0=None, tau_d=6 * 3600.0):
    """Prepare direct/mass known-heat arrays for a forecast simulation."""
    S = _fcu_vector(inp["S"], n, "S")[:, None]
    split = {k: _fcu_vector(inp[k], n, k) for k in SPLIT_HEAT_KEYS if inp.get(k) is not None}
    if inp.get("Fsol") is not None:
        fsol = _fcu_vector(inp["Fsol"], n, "Fsol")
        S = S * fsol
        for key in ("S_rad", "S_con"):
            if key in split:
                split[key] = split[key] * fsol
    direct, mass, hv = zone_heat_inputs_split(
        p, S, _fcu_vector(inp["I"], n, "I")[:, None],
        _fcu_vector(inp["Qv"], n, "Qv"), np.zeros((n, NZ)),
        Iz=inp.get("Iz"), Sh=inp.get("Sh"), Tp=inp.get("Tp"), **split)
    if d0 is not None:
        direct = direct + np.outer(np.exp(-np.arange(n) * DT / max(float(tau_d), 1e-9)),
                                   np.asarray(d0, float))
    return direct, mass, hv


def simulate_fcu_pi(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
    """Coupled RC/PI simulation for the BESTEST air FCU.

    The room temperature and the PI error are integrated together on a short
    substep grid.  Heat and supply temperature are reported as interval
    averages/endpoints on the production 900 s grid.  ``_pi_substep_s`` is a
    diagnostic/runtime setting; the default is 180 s (the 60 s and 180 s
    trajectories were checked to converge on the FCU identification trace).
    """
    _require_fan_filter_compatible(plant)
    if plant["fcu_pi"].get("cool") is not None:
        return simulate_fcu_two_pi(sys, p, plant, x0, d0, inp, sp, sup, tau_d, actuator)
    N = len(sup)
    supply_override, sup_arr = _supply_override(inp, sup, N)
    flow = np.ones(N, float) if actuator is None else _actuator_vector(actuator, N)
    heat_flow = ((flow > 1e-6).astype(float) if plant.get("actuator_heat_binary")
                 else flow.copy())
    pi_params = plant["fcu_pi"]
    pi_k = float(pi_params["k"])
    pi_ti = float(pi_params["ti"])
    pi_ni = float(pi_params.get("ni", 0.9))
    pi_ymin = float(pi_params["ymin"])
    pi_ymax = float(pi_params["ymax"])
    pi_gain = float(pi_params["gain"])
    pi_ua = float(pi_params["ua"])
    pi_offset = pi_params.get("offset")
    pi_t_min = float(pi_params.get("t_min", -np.inf))
    pi_t_max = float(pi_params.get("t_max", np.inf))

    pi_dt = float(plant.get("_pi_substep_s", 180.0))
    n_sub = max(1, int(math.ceil(DT / pi_dt)))
    dt_sub = DT / n_sub
    # Build from the current parameters on every call; a cached sub-system can
    # otherwise survive a refit with a different parameter vector.
    sub_sys = build_system(p, dt=dt_sub)
    Ad, Bd = sub_sys
    Bq = Bd[:, 2:]
    Bc = Bq[:, :NC]
    Bp = Bq[:, NC:]

    T_o = _fcu_vector(inp["T_o"], N, "T_o")
    T_att = _fcu_vector(inp.get("T_att", T_o + 3.0), N, "T_att")
    direct, mass, hv = _simulation_heat_inputs(p, inp, N, d0, tau_d)
    if inp.get("dH") is not None:
        hv = hv - np.asarray(inp["dH"][:N], float)
    B0, B1 = heat_input_matrices(p, dt=dt_sub)

    x = np.array(x0, float)
    T = np.empty((N + 1, NX))
    T[0] = x
    Q = np.zeros((N, NC))
    Qheat = np.zeros((N, NC))
    Qcool = np.zeros((N, NC))
    Qp = np.zeros((N, NZ - NC))
    Tw = np.empty(N)
    ua_p = passive_ua(plant)
    has_p = bool(ua_p.any())
    qcap = plant["q_max"]
    avail = (np.ones(N) if inp.get("hp_avail") is None
            else np.clip(_fcu_vector(inp["hp_avail"], N, "hp_avail"), 0.0, 1.0))
    pi_i = float(plant.get("pi_integral0", 0.0))
    pi_i0 = pi_i
    pi_trace = []
    pi_t_sup = None

    def supply(y, setpoint, k):
        if supply_override is not None and supply_override[k]:
            return float(sup_arr[k])
        if pi_offset is None:
            return float(setpoint) + pi_gain * y
        return float(np.clip(float(pi_offset) + pi_gain * y, pi_t_min, pi_t_max))

    for k in range(N):
        hk = float(heat_flow[k])
        setpoint = float(sp[k, 0])
        y_start, _ = pi_output(setpoint - x[0], pi_i, pi_k, pi_ymin, pi_ymax)
        ts_start = supply(y_start, setpoint, k)
        Tw[k] = ts_start
        q_interval = np.zeros(NC)
        q_heat_interval = np.zeros(NC)
        q_cool_interval = np.zeros(NC)
        qp_interval = np.zeros(NZ - NC)
        ext_sub = (Bd[:, :2] @ np.array([T_o[k], T_att[k]])
                   + direct[k] @ B0.T + mass[k] @ B1.T)

        def heat_at(x_eval, ts, flow_k):
            # An air FCU can also cool: supply air colder than the zone gives
            # a negative heat flow.  Hydronic emitters keep their one-way
            # max(...) behaviour; this branch is specifically the FCU/PI path.
            qd = (np.array([pi_ua * (ts - x_eval[0])])
                  if flow_k > 0.0 else np.zeros(NC))
            qd = qd * flow_k
            qp = (ua_p * flow_k * np.maximum(ts - x_eval[NC:], 0.0)
                  if has_p and qd.sum() > 1.0 else np.zeros(NZ - NC))
            # q_max is a machine limit, independent of the fan fraction;
            # qd/qp already contain that fraction exactly once.
            cap = qcap * avail[k]
            # Limit delivered heating, never turn cooling into a negative
            # capacity or a cost credit.  Cooling has its own input-power
            # conversion below.
            if qd.sum() + qp.sum() > cap:
                f = cap / (qd.sum() + qp.sum()) if qd.sum() + qp.sum() > 0.0 else 0.0
                qd, qp = qd * f, qp * f
            return qd, qp

        for _ in range(n_sub):
            xz = x[:NZ]
            error0 = setpoint - xz[0]
            y0, _ = pi_output(error0, pi_i, pi_k, pi_ymin, pi_ymax)
            ts0 = supply(y0, setpoint, k)
            q0, qp0 = heat_at(x, ts0, hk)
            base = Ad @ x + ext_sub + (hv[k] * (T_o[k] - xz)) @ B0.T
            x_pred = base + Bc @ q0 + (Bp @ qp0 if has_p else 0.0)
            error1 = setpoint - x_pred[0]
            pi_i, _, _ = pi_step(0.5 * (error0 + error1), pi_i, dt_sub,
                                 pi_k, pi_ti, pi_ymin, pi_ymax, pi_ni)
            y1, _ = pi_output(error1, pi_i, pi_k, pi_ymin, pi_ymax)
            ts1 = supply(y1, setpoint, k)
            q1, qp1 = heat_at(x_pred, ts1, hk)
            q_mean = 0.5 * (q0 + q1)
            qp_mean = 0.5 * (qp0 + qp1)
            x = base + Bc @ q_mean + (Bp @ qp_mean if has_p else 0.0)
            q_interval += q_mean
            q_heat_interval += 0.5 * (np.maximum(q0, 0.0) + np.maximum(q1, 0.0))
            q_cool_interval += 0.5 * (np.maximum(-q0, 0.0) + np.maximum(-q1, 0.0))
            qp_interval += qp_mean
        Q[k] = q_interval / n_sub
        Qheat[k] = q_heat_interval / n_sub
        Qcool[k] = q_cool_interval / n_sub
        Qp[k] = qp_interval / n_sub
        T[k + 1] = x
        y_end, _ = pi_output(setpoint - x[0], pi_i, pi_k, pi_ymin, pi_ymax)
        pi_t_sup = supply(y_end, setpoint, k)
        pi_trace.append(pi_i)

    heat_eta = float(plant.get("heat_eta", pi_params.get("heat_eta", 1.0)))
    cool_cop = float(plant.get("cool_cop", pi_params.get("cool_cop", 1.0)))
    p_heat = Qheat.sum(axis=1) / max(heat_eta, 1e-6)
    p_cool = Qcool.sum(axis=1) / max(cool_cop, 1e-6)
    # In the BOPTEST air case heating is GasPower and cooling is
    # ElectricPower.  Keep the source input separate from electric power;
    # plan_terms applies the corresponding price to each channel.
    p_electric = np.zeros(N)
    fuel = plant.get("heat_fuel", "electric")
    if fuel == "electric":
        p_electric = p_heat + p_cool
    elif fuel == "gas":
        p_electric = p_cool.copy()
    else:
        raise ValueError(f"unknown FCU heat_fuel: {fuel!r}")
    result = {"T": T, "Q": Q, "Qheat": Qheat, "Qcool": Qcool,
              "Pheat": p_heat, "Pcool": p_cool, "P": p_electric,
              "Qp": Qp, "Tw": Tw, "Tw_end": pi_t_sup,
              "pi_integral": np.array([pi_i0] + pi_trace, float),
              "pi_integral_end": pi_i, "actuator": flow}
    if plant.get("actuator_power_w") is not None:
        # The FMU fan curve is cubic through the origin (173 W at design
        # flow and approximately 21.6 W at half flow).
        result["Pfan"] = np.where(flow > 1e-6,
                                  float(plant["actuator_power_w"]) * flow ** 3, 0.0)
    return result


def _fan_filter_rate(plant):
    """Critical-damping fan-filter rate from the FMU's riseTime/order.

    The Buildings second-order filter is two cascaded first-order states.
    For a normalized filter, alpha=sqrt(10^(3/(10*order))-1), and
    f_cut=5/(2*pi*riseTime); therefore w=5/(riseTime*alpha).
    """
    rise = float(plant.get("fan_rise_time", 0.0) or 0.0)
    if rise <= 0.0:
        return None
    order = int(round(float(plant.get("fan_filter_order", 2.0))))
    if order != 2:
        raise ValueError("only the FMU's second-order fan filter is supported")
    normalized = bool(plant.get("fan_filter_normalized", True))
    alpha = math.sqrt(10.0 ** (3.0 / (10.0 * order)) - 1.0) if normalized else 1.0
    return 5.0 / (rise * alpha)


def _require_fan_filter_compatible(plant):
    """Fan-filter metadata requires a simulator that can propagate its state.

    The two-PI FCU simulator is the only path that integrates the second-order
    fan filter and returns its terminal state.  A raw/generic plant or a
    single-PI plant must not silently borrow fan metadata and then fail in a
    tail simulation.
    """
    if _fan_filter_rate(plant) is None:
        return
    pi = plant.get("fcu_pi")
    if not isinstance(pi, dict) or pi.get("cool") is None:
        raise ValueError("fan-filter dynamics require a complete two-PI FCU plant "
                         "with cooling and fan-filter state propagation")


def _fan_filter_step(state, command, dt, rate):
    """Exact zero-order-hold update of the two cascaded filter states."""
    if rate is None:
        return float(command), float(command)
    x1, x2 = float(state[0]), float(state[1])
    command = float(command)
    a = math.exp(-rate * float(dt))
    y1, y2 = x1 - command, x2 - command
    return command + y1 * a, command + (y2 + rate * float(dt) * y1) * a


# Cache of substep-invariant second-order filter constants keyed by
# (h, w).  Repeated calls with the same step size and rate (every substep of
# every simulate call) reuse the exact same values; the cache only avoids
# recomputation and never changes results.  Bounded size.
_FILTER_LINEAR_STEP_PLAN_CACHE = {}


def _fan_filter_linear_step(state, command0, command1, dt, rate):
    """Exact update and interval averages for a linearly changing command.

    The FMU filter is two cascaded first-order states.  Writing the command as
    ``u(t) = u0 + v*t``, the second state has the form
    ``u(t) - 2*v/w + (D + w*C*t)*exp(-w*t)``.  Integrating that expression
    gives the mean flow without a trapezoidal approximation over a fast
    transient.  The returned averages are for both filter states.
    """
    x10, x20 = float(state[0]), float(state[1])
    u0, u1, h = float(command0), float(command1), float(dt)
    if rate is None:
        mean = 0.5 * (u0 + u1)
        return (u1, u1), (mean, mean)
    if h <= 0.0:
        return (x10, x20), (x10, x20)
    w = float(rate)
    # Substep-invariant terms (exp decay, w*h, small-argument series,
    # expm1) are computed once per (h, w) pair and reused; every expression
    # is identical to the former inline recomputation, so results are
    # bit-identical.
    plan = _FILTER_LINEAR_STEP_PLAN_CACHE.get((h, w))
    if plan is None:
        a = math.exp(-w * h)
        x = w * h
        if x < 1.0e-3:
            resonant = x * x * (0.5 - x / 3.0 + x * x / 8.0 - x ** 3 / 30.0)
        else:
            resonant = 1.0 - (1.0 + x) * a
        plan = (a, x, resonant, -math.expm1(-x))
        if len(_FILTER_LINEAR_STEP_PLAN_CACHE) >= 256:
            _FILTER_LINEAR_STEP_PLAN_CACHE.clear()
        _FILTER_LINEAR_STEP_PLAN_CACHE[(h, w)] = plan
    a, x, resonant, em1 = plan
    v = (u1 - u0) / h
    # v_pr / two_v_pr reuse subexpressions the former inline code computed
    # twice with identical operation order (v/w and 2.0*v/w).
    v_pr = v / w
    two_v_pr = 2.0 * v / w
    A = x10 - u0
    B = x20 - u0
    C = A + v_pr
    D = B + two_v_pr
    x1 = u1 - v_pr + C * a
    x2 = u1 - two_v_pr + (D + w * C * h) * a
    int_u = u0 * h + 0.5 * v * h * h
    int1 = int_u - v * h / w + C * em1 / w
    int2 = (int_u - 2.0 * v * h / w + D * em1 / w
            + C * resonant / w)
    return (x1, x2), (int1 / h, int2 / h)


def _fan_filter_advance(state, command0, command1, dt, rate):
    """Backward-compatible endpoint update for a linearly changing command."""
    return _fan_filter_linear_step(state, command0, command1, dt, rate)[0]


# Fixed Gauss--Legendre quadrature is used only when the fast FMU fan filter
# is present.  Twenty-four points resolve both the exponential transient and
# its cube (fan power), while leaving the non-filter simulation inexpensive.
_FAN_GL_X, _FAN_GL_W = np.polynomial.legendre.leggauss(24)
_FAN_GL_T = 0.5 * (_FAN_GL_X + 1.0)
_FAN_GL_W = 0.5 * _FAN_GL_W
_SETTLED_GL_X, _SETTLED_GL_W = np.polynomial.legendre.leggauss(8)
_SETTLED_GL_T = 0.5 * (_SETTLED_GL_X + 1.0)
_SETTLED_GL_W = 0.5 * _SETTLED_GL_W


def _fan_filter_initial(plant, command):
    rate = _fan_filter_rate(plant)
    if rate is None:
        return None
    raw = plant.get("fan_filter_state0")
    if raw is None:
        # Backward-compatible explicit steady-state fallback.  New bench
        # captures provide the measured FMU states instead of inventing a
        # start-up transient.
        return float(command), float(command)
    state = np.asarray(raw, float).reshape(-1)
    if state.size != 2 or not np.all(np.isfinite(state)):
        raise ValueError("fan_filter_state0 must contain two finite normalized states")
    return float(state[0]), float(state[1])


def simulate_fcu_two_pi(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None):
    """Coupled room/F CU simulation with both PI loops and the FMU supply switch.

    This is the four-pipe BESTEST air controller: heating and cooling errors
    have opposite signs, the supply switch has a -1/0 K hysteresis, and the
    fan command is the limited sum of both PI outputs.  An explicit actuator
    overrides only the fan; it does not disable the controller's supply map.
    """
    _require_fan_filter_compatible(plant)
    if NC != 1:
        raise ValueError("two-PI FCU simulation currently supports exactly one controlled zone")
    pi = plant["fcu_pi"]
    cool = pi["cool"]
    N = len(sup)
    override = None if actuator is None else _actuator_vector(actuator, N)
    # ``actuator_heat_binary`` gates heat delivery only.  The analog fan
    # override remains analog for the cubic fan-power curve.

    hk, hti, hni = float(pi["k"]), float(pi["ti"]), float(pi.get("ni", 0.9))
    hymin, hymax = float(pi["ymin"]), float(pi["ymax"])
    ck, cti, cni = float(cool["k"]), float(cool["ti"]), float(cool.get("ni", 0.9))
    cymin, cymax = float(cool["ymin"]), float(cool["ymax"])
    h_offset, h_gain = float(pi["offset"]), float(pi["gain"])
    h_min, h_max = float(pi["t_min"]), float(pi["t_max"])
    c_offset, c_gain = float(cool["offset"]), float(cool["gain"])
    c_min, c_max = float(cool["t_min"]), float(cool["t_max"])
    pi_ua = float(pi["ua"])

    x = np.array(x0, float)
    hi = float(plant.get("pi_integral0", 0.0))
    ci = float(plant.get("pi_cool_integral0", 0.0))
    hi0, ci0 = hi, ci
    mode = bool(plant.get("cooling_mode0", False))
    mode0_initial = mode
    T = np.empty((N + 1, NX))
    T[0] = x
    Q = np.zeros((N, NC))
    Qheat = np.zeros((N, NC))
    Qcool = np.zeros((N, NC))
    Qp = np.zeros((N, NZ - NC))
    Tw = np.empty(N)
    flow_avg = np.zeros(N)
    flow3_avg = np.zeros(N)
    pi_trace, coo_trace, mode_trace = [], [], [float(mode0_initial)]
    ua_p = passive_ua(plant)
    has_p = bool(ua_p.any())
    qcap = float(plant["q_max"])
    cool_cap = float(plant.get("cool_q_max", qcap))
    avail = (np.ones(N) if inp.get("hp_avail") is None
            else np.clip(_fcu_vector(inp["hp_avail"], N, "hp_avail"), 0.0, 1.0))

    pi_dt = float(plant.get("_pi_substep_s", 180.0))
    n_sub = max(1, int(math.ceil(DT / pi_dt)))
    dt_sub = DT / n_sub
    # Build from the current parameters on every call; a cached sub-system can
    # otherwise survive a refit with a different parameter vector.
    sub_sys = build_system(p, dt=dt_sub)
    Ad, Bd = sub_sys
    Bq = Bd[:, 2:]
    Bc = Bq[:, :NC]
    Bp = Bq[:, NC:]

    T_o = _fcu_vector(inp["T_o"], N, "T_o")
    T_att = _fcu_vector(inp.get("T_att", T_o + 3.0), N, "T_att")
    direct, mass, hv = _simulation_heat_inputs(p, inp, N, d0, tau_d)
    if inp.get("dH") is not None:
        hv = hv - np.asarray(inp["dH"][:N], float)
    B0, B1 = heat_input_matrices(p, dt=dt_sub)
    t_cool = _fcu_vector(inp.get("T_set_cool", np.asarray(sp[:, 0]) + 3.0), N, "T_set_cool")
    # Thermostat_T's hysteresis is driven by the original CombiTimeTable,
    # not by the cooling PI's overwrite setpoint.  Keep both signals distinct.
    t_cool_raw = _fcu_vector(inp.get("T_set_cool_raw", t_cool), N, "T_set_cool_raw")

    def switched_mode(previous, error):
        # Buildings.Logical.Hysteresis(uLow=-1, uHigh=0), followed by the
        # Logical.Switch: true selects the cooling supply map.
        if error >= 0.0:
            return True
        if error <= -1.0:
            return False
        return bool(previous)

    def controls(x_eval, hi_eval, ci_eval, previous_mode):
        eh = float(sp[k, 0] - x_eval[0])
        ec = float(x_eval[0] - t_cool[k])
        yh = float(np.clip(hk * (eh + hi_eval), hymin, hymax))
        yc = float(np.clip(ck * (ec + ci_eval), cymin, cymax))
        switch_error = float(x_eval[0] - t_cool_raw[k])
        mode_now = switched_mode(previous_mode, switch_error)
        if mode_now:
            ts = float(np.clip(c_offset + c_gain * yc, c_min, c_max))
        else:
            ts = float(np.clip(h_offset + h_gain * yh, h_min, h_max))
        flow_k = (float(override[k]) if override is not None
                  else float(np.clip(yh + yc, 0.0, 1.0)))
        return eh, ec, yh, yc, ts, flow_k, mode_now

    def heat_at(x_eval, ts, flow_k):
        qd = np.array([pi_ua * (ts - x_eval[0]) * flow_k])
        qp = (ua_p * flow_k * np.maximum(ts - x_eval[NC:], 0.0)
              if has_p and qd.sum() > 1.0 else np.zeros(NZ - NC))
        # Machine capacities are independent of fan flow; qd/qp already
        # include the flow fraction once.
        cap = qcap * avail[k]
        if qd.sum() + qp.sum() > cap:
            f = cap / (qd.sum() + qp.sum()) if qd.sum() + qp.sum() > 0.0 else 0.0
            qd, qp = qd * f, qp * f
        cooling_limit = cool_cap * avail[k]
        if qd.sum() < -cooling_limit:
            f = cooling_limit / max(-qd.sum(), 1e-9)
            qd = qd * f
        return qd, qp

    supply_override, sup_arr = _supply_override(inp, sup, N)

    def actual_supply(k, ts):
        if supply_override is not None and supply_override[k]:
            return float(sup_arr[k])
        return float(ts)

    def heat_flow(value):
        return float(value > 1e-6) if plant.get("actuator_heat_binary") else float(value)

    filter_rate = _fan_filter_rate(plant)
    fan_state = None
    fan_trace = []
    ts_last = 0.0
    for k in range(N):
        if k == 0:
            initial_command = controls(x, hi, ci, mode)[5]
            fan_state = _fan_filter_initial(plant, initial_command)
            if fan_state is not None:
                fan_trace = [fan_state]
        ext_sub = (Bd[:, :2] @ np.array([T_o[k], T_att[k]])
                   + direct[k] @ B0.T + mass[k] @ B1.T)
        q_interval = np.zeros(NC)
        q_heat_interval = np.zeros(NC)
        q_cool_interval = np.zeros(NC)
        qp_interval = np.zeros(NZ - NC)
        flow_interval = flow3_interval = 0.0
        for substep in range(n_sub):
            eh0, ec0, yh0, yc0, ts0, cmd0, mode_now = controls(x, hi, ci, mode)
            mode = mode_now
            ts0 = actual_supply(k, ts0)
            if substep == 0:
                Tw[k] = ts0
            actual_flow0 = cmd0 if fan_state is None else fan_state[1]
            q0, qp0 = heat_at(x, ts0, heat_flow(actual_flow0))
            base = Ad @ x + ext_sub + (hv[k] * (T_o[k] - x[:NZ])) @ B0.T
            x_pred = base + Bc @ q0 + (Bp @ qp0 if has_p else 0.0)
            eh1 = float(sp[k, 0] - x_pred[0])
            ec1 = float(x_pred[0] - t_cool[k])
            hi_new = pi_step(0.5 * (eh0 + eh1), hi, dt_sub,
                             hk, hti, hymin, hymax, hni)[0]
            ci_new = pi_step(0.5 * (ec0 + ec1), ci, dt_sub,
                             ck, cti, cymin, cymax, cni)[0]
            # Re-evaluate both maps after the exact PI update and at the
            # predicted room state.  The switch still uses the raw schedule.
            _, _, yh1, yc1, ts1, cmd1, mode1 = controls(x_pred, hi_new, ci_new, mode)
            ts1 = actual_supply(k, ts1)
            if fan_state is not None:
                # The command is linearly interpolated over this substep.  Use
                # the exact filter trajectory for heat and fan-power integrals;
                # endpoint trapezoids are badly wrong for a 30 s rise time on a
                # 180 s substep.
                fan_end, fan_mean = _fan_filter_linear_step(
                    fan_state, cmd0, cmd1, dt_sub, filter_rate)
                steady = (cmd0 == cmd1 and
                          np.allclose(fan_state, cmd0, atol=1e-12, rtol=0.0))
                if steady:
                    # Flow is constant, but room temperature and PI supply can
                    # still vary within the substep.  Integrate those smooth
                    # terms with a small rule instead of using endpoints.
                    q_mean = np.zeros(NC)
                    qp_mean = np.zeros(NZ - NC)
                    q_heat_mean = np.zeros(NC)
                    q_cool_mean = np.zeros(NC)
                    for frac, weight in zip(_SETTLED_GL_T, _SETTLED_GL_W):
                        x_t = x + frac * (x_pred - x)
                        ts_t = ts0 + frac * (ts1 - ts0)
                        qt, qpt = heat_at(x_t, ts_t, heat_flow(cmd0))
                        q_mean += weight * qt
                        qp_mean += weight * qpt
                        q_heat_mean += weight * np.maximum(qt, 0.0)
                        q_cool_mean += weight * np.maximum(-qt, 0.0)
                    actual_flow1 = fan_end[1]
                    flow_mean = fan_mean[1]
                    flow3_mean = cmd0 ** 3
                else:
                    q_mean = np.zeros(NC)
                    qp_mean = np.zeros(NZ - NC)
                    q_heat_mean = np.zeros(NC)
                    q_cool_mean = np.zeros(NC)
                    flow3_mean = 0.0
                    for frac, weight in zip(_FAN_GL_T, _FAN_GL_W):
                        cmd_t = cmd0 + frac * (cmd1 - cmd0)
                        state_t, _ = _fan_filter_linear_step(
                            fan_state, cmd0, cmd_t, frac * dt_sub, filter_rate)
                        flow_t = state_t[1]
                        x_t = x + frac * (x_pred - x)
                        ts_t = ts0 + frac * (ts1 - ts0)
                        qt, qpt = heat_at(x_t, ts_t, heat_flow(flow_t))
                        q_mean += weight * qt
                        qp_mean += weight * qpt
                        q_heat_mean += weight * np.maximum(qt, 0.0)
                        q_cool_mean += weight * np.maximum(-qt, 0.0)
                        flow3_mean += weight * flow_t ** 3
                fan_state = fan_end
                actual_flow1 = fan_state[1]
                flow_mean = fan_mean[1]
            else:
                actual_flow1 = cmd1
                q1, qp1 = heat_at(x_pred, ts1, heat_flow(actual_flow1))
                q_mean = 0.5 * (q0 + q1)
                qp_mean = 0.5 * (qp0 + qp1)
                q_heat_mean = 0.5 * (np.maximum(q0, 0.0) + np.maximum(q1, 0.0))
                q_cool_mean = 0.5 * (np.maximum(-q0, 0.0) + np.maximum(-q1, 0.0))
                flow_mean = 0.5 * (actual_flow0 + actual_flow1)
                flow3_mean = 0.5 * (actual_flow0 ** 3 + actual_flow1 ** 3)
            x = base + Bc @ q_mean + (Bp @ qp_mean if has_p else 0.0)
            hi, ci, mode = hi_new, ci_new, mode1
            q_interval += q_mean
            # Split heating and cooling before averaging.  A sign change inside
            # a substep must not cancel in the energy channels.
            q_heat_interval += q_heat_mean
            q_cool_interval += q_cool_mean
            qp_interval += qp_mean
            flow_interval += flow_mean
            flow3_interval += flow3_mean
            ts_last = ts1
        Q[k] = q_interval / n_sub
        Qheat[k] = q_heat_interval / n_sub
        Qcool[k] = q_cool_interval / n_sub
        Qp[k] = qp_interval / n_sub
        flow_avg[k] = flow_interval / n_sub
        flow3_avg[k] = flow3_interval / n_sub
        T[k + 1] = x
        pi_trace.append(hi)
        coo_trace.append(ci)
        mode_trace.append(float(mode))
        if fan_state is not None:
            fan_trace.append(fan_state)

    heat_eta = float(plant.get("heat_eta", pi.get("heat_eta", 1.0)))
    cool_cop = float(plant.get("cool_cop", pi.get("cool_cop", 1.0)))
    p_heat = Qheat.sum(axis=1) / max(heat_eta, 1e-6)
    p_cool = Qcool.sum(axis=1) / max(cool_cop, 1e-6)
    p_electric = np.zeros(N)
    fuel = plant.get("heat_fuel", "electric")
    if fuel == "electric":
        p_electric = p_heat + p_cool
    elif fuel == "gas":
        p_electric = p_cool.copy()
    else:
        raise ValueError(f"unknown FCU heat_fuel: {fuel!r}")
    result = {"T": T, "Q": Q, "Qheat": Qheat, "Qcool": Qcool,
              "Pheat": p_heat, "Pcool": p_cool, "P": p_electric,
              "Qp": Qp, "Tw": Tw, "Tw_end": ts_last,
              "pi_integral": np.array([hi0] + pi_trace, float),
              "pi_integral_end": hi, "pi_cool_integral": np.array([ci0] + coo_trace, float),
              "pi_cool_integral_end": ci, "cooling_mode": np.asarray(mode_trace, bool),
              "cooling_mode_end": mode, "actuator": flow_avg, "fan_flow": flow_avg,
              "fan_filter_state": (np.asarray(fan_trace, float) if fan_state is not None else None),
              "fan_filter_state_end": fan_state}
    if plant.get("actuator_power_w") is not None:
        result["Pfan"] = np.where(flow_avg > 1e-6,
                                  float(plant["actuator_power_w"]) * flow3_avg, 0.0)
    return result


# ----------------------------------------------------------------------------- twozone valve/emitter dynamics

def _valve_dynamics(plant):
    """Return explicit twozone valve metadata, or ``None`` for other plants."""
    cfg = plant.get("valve_dynamics") if isinstance(plant, dict) else None
    if cfg is None or cfg is False:
        return None
    if not isinstance(cfg, dict):
        raise ValueError("valve_dynamics must be a metadata dictionary")
    return cfg


def _valve_array(cfg, key, n, default=None, *, boolean=False):
    """Read one scalar/per-zone FMU parameter without implicit broadcasting."""
    value = cfg.get(key, default)
    if value is None:
        raise ValueError(f"valve_dynamics requires {key}")
    dtype = bool if boolean else float
    arr = np.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        arr = np.full(n, arr.item(), dtype=dtype)
    else:
        arr = arr.reshape(-1)
    if arr.size != n:
        raise ValueError(f"valve_dynamics {key} must have {n} entries; got {arr.size}")
    if not boolean and not np.all(np.isfinite(arr)):
        raise ValueError(f"valve_dynamics {key} contains non-finite values")
    return arr


def _critical_damping_rate(rise_time, order=2, normalized=True):
    """Buildings CriticalDamping second-order filter rate in s^-1.

    This is the same normalized-filter relation as the FCU fan filter.  For
    the twozone valve, ``riseTime=240 s`` and order two give
    ``0.0324359799231895 s^-1``.
    """
    rise = float(rise_time)
    order = int(round(float(order)))
    if rise <= 0.0:
        raise ValueError("filter riseTime must be positive")
    if order != 2:
        raise ValueError("only the FMU's second-order CriticalDamping filter is supported")
    alpha = math.sqrt(10.0 ** (3.0 / (10.0 * order)) - 1.0) if normalized else 1.0
    return 5.0 / (rise * alpha)


def _valve_filter_rate(rise_time, order=2, normalized=True):
    """Public valve-filter alias for the FMU-derived rate calculation."""
    return _critical_damping_rate(rise_time, order, normalized)


def _valve_filter_step(state, command, dt, rate):
    """Exact ZOH update of one valve/pump second-order filter."""
    return _fan_filter_step(state, command, dt, rate)


def _valve_filter_interval(state, command, dt, rate):
    """Exact ZOH endpoint and interval means for a constant command."""
    return _fan_filter_linear_step(state, command, command, dt, rate)


def _valve_filter_linear_step(state, command0, command1, dt, rate):
    """Exact endpoint/means for a linearly changing valve or pump command."""
    return _fan_filter_linear_step(state, command0, command1, dt, rate)


def _valve_phi(y, R=50.0, leakage=1.0e-4, delta0=0.01):
    """TwoWayEqualPercentage opening characteristic, including low opening.

    Above ``delta0`` this is exactly ``R**(y-1)``.  Below it, the linear
    segment joins ``leakage`` at y=0 to ``R**(delta0-1)`` at delta0, so the
    law is continuous and reduces to the FMU leakage at a closed valve.
    Scalar and per-zone array parameters are supported.
    """
    y, R, leakage, delta0 = np.broadcast_arrays(
        np.asarray(y, float), np.asarray(R, float),
        np.asarray(leakage, float), np.asarray(delta0, float))
    if np.any(R <= 0.0) or np.any(leakage < 0.0) or np.any(delta0 <= 0.0):
        raise ValueError("phi requires R>0, leakage>=0 and delta0>0")
    y = np.clip(y, 0.0, 1.0)
    low = y <= delta0
    low_value = leakage + (np.power(R, delta0 - 1.0) - leakage) * y / delta0
    high_value = np.power(R, y - 1.0)
    out = np.where(low, low_value, high_value)
    return out[()] if out.ndim == 0 else out


def _onoff_latch(previous, temperature, setpoint, bandwidth):
    """Modelica OnOffController with a symmetric bandwidth and memory.

    Open below ``setpoint-bandwidth/2``, close above
    ``setpoint+bandwidth/2`` and retain the previous state in between.
    """
    previous, temperature, setpoint, bandwidth = np.broadcast_arrays(
        np.asarray(previous, bool), np.asarray(temperature, float),
        np.asarray(setpoint, float), np.asarray(bandwidth, float))
    out = previous.copy()
    out = np.where(temperature < setpoint - 0.5 * bandwidth, True, out)
    out = np.where(temperature > setpoint + 0.5 * bandwidth, False, out)
    return out[()] if out.ndim == 0 else out


def _valve_latch(previous, temperature, setpoint, bandwidth):
    """Valve-specific alias for :func:`_onoff_latch`."""
    return _onoff_latch(previous, temperature, setpoint, bandwidth)


def _valve_zone_requests(actual, cfg):
    """Per-zone pump requests in kg/s from measured/predicted y_actual."""
    n = np.asarray(actual).size
    threshold = _valve_array(cfg, "pump_threshold", n, 0.9)
    gain = _valve_array(cfg, "nominal_zone_flow", n,
                        cfg.get("pump_gain", 1.0))
    return gain * (np.asarray(actual, float).reshape(-1) > threshold)


def _valve_pump_request(actual, cfg):
    """Total circulation-pump request in kg/s."""
    return float(np.sum(_valve_zone_requests(actual, cfg)))


def _valve_pump_nominal(cfg):
    n = _valve_array(cfg, "pump_threshold", NC, 0.9).size
    gain = _valve_array(cfg, "nominal_zone_flow", n, cfg.get("pump_gain", 1.0))
    value = cfg.get("pump_nominal_flow", float(np.sum(gain)))
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("pump_nominal_flow must be finite and positive")
    return value


def _valve_initial_state(cfg, x0, sp0):
    """Initialize valve/latch/pump states, with an explicit steady fallback."""
    n = NC
    bandwidth = _valve_array(cfg, "bandwidth", n, 2.0)
    raw = cfg.get("state0", cfg.get("valve_filter_state0"))
    actual0 = cfg.get("actual0", cfg.get("valve_actual0"))
    command0 = cfg.get("command0", cfg.get("valve_command0"))
    if raw is None:
        if actual0 is not None:
            base = _valve_array(cfg, "actual0", n, actual0)
        elif command0 is not None:
            base = _valve_array(cfg, "command0", n, command0)
        else:
            base = np.zeros(n)
        state = np.repeat(base.reshape(n, 1), 2, axis=1)
    else:
        state = np.asarray(raw, float)
        if state.size != 2 * n:
            raise ValueError(f"valve filter state0 must contain {2 * n} values")
        state = state.reshape(n, 2).copy()
    if not np.all(np.isfinite(state)):
        raise ValueError("valve filter state0 must be finite")

    raw_latch = cfg.get("latch0", cfg.get("valve_latch0"))
    if raw_latch is not None:
        latch_values = np.asarray(raw_latch, float).reshape(-1)
        if latch_values.size != n or not np.all(np.isfinite(latch_values)):
            raise ValueError(f"valve latch0 must contain {n} finite values")
        latch = latch_values.astype(bool)
    elif command0 is not None:
        latch = _valve_array(cfg, "command0", n, command0) >= 0.5
    else:
        latch = _onoff_latch(np.zeros(n, bool), np.asarray(x0, float)[:n], sp0, bandwidth)

    raw_pump = cfg.get("pump_state0", cfg.get("pump_filter_state0"))
    if raw_pump is None:
        request = _valve_pump_request(state[:, 1], cfg)
        pump_command = request / _valve_pump_nominal(cfg)
        pump_state = np.array([pump_command, pump_command], float)
    else:
        pump_state = np.asarray(raw_pump, float).reshape(-1)
        if pump_state.size != 2 or not np.all(np.isfinite(pump_state)):
            raise ValueError("pump_filter_state0 must contain two finite states")
        pump_state = pump_state.copy()
    return state, latch, pump_state


def _valve_plant_with_states(plant, filter_state=None, latch=None, pump_state=None):
    """Copy a plant and replace only its current dynamic start states."""
    cfg = _valve_dynamics(plant)
    if cfg is None:
        return dict(plant)
    out = dict(plant)
    new_cfg = dict(cfg)
    if filter_state is not None:
        new_cfg["state0"] = np.asarray(filter_state, float).copy()
    if latch is not None:
        new_cfg["latch0"] = np.asarray(latch, bool).copy()
    if pump_state is not None:
        new_cfg["pump_state0"] = np.asarray(pump_state, float).copy()
    out["valve_dynamics"] = new_cfg
    out["constant_flow"] = False
    return out


def _require_valve_dynamics_compatible(plant):
    """Fail closed for dynamics that this reduced simulator cannot represent."""
    cfg = _valve_dynamics(plant)
    if cfg is None:
        return
    if NC < 1 or NZ < NC:
        raise ValueError("valve dynamics require controlled zones first")
    if "zones" in cfg and "pump" in cfg and "bandwidth" not in cfg:
        raise ValueError("valve_dynamics must contain evaluated FMU parameters and states, not a variable map")
    if (plant.get("fcu_pi") is not None or plant.get("source_q") is not None
            or plant.get("coil_target") is not None):
        raise ValueError("valve_dynamics cannot be combined with FCU/source/coil simulation")
    if float(plant.get("storage_c", 0.0) or 0.0) > 0.0:
        raise ValueError("valve_dynamics with water storage is not implemented")
    if float(plant.get("emitter_tau", 0.0) or 0.0) > 0.0:
        raise ValueError("valve_dynamics already includes emitter lag; emitter_tau must be zero")
    _valve_array(cfg, "bandwidth", NC, 2.0)
    rise = _valve_array(cfg, "rise_time", NC, 240.0)
    order = _valve_array(cfg, "filter_order", NC, 2.0)
    normalized = _valve_array(cfg, "filter_normalized", NC, True, boolean=True)
    for z in range(NC):
        _critical_damping_rate(rise[z], order[z], normalized[z])
    _valve_array(cfg, "R", NC, 50.0)
    _valve_array(cfg, "leakage", NC, 1.0e-4)
    _valve_array(cfg, "delta0", NC, 0.01)
    _valve_array(cfg, "pump_threshold", NC, 0.9)
    _valve_array(cfg, "nominal_zone_flow", NC, cfg.get("pump_gain", 1.0))
    _valve_pump_nominal(cfg)
    # Optional closed-loop-calibrated scales (issue #55).  Fail closed on
    # non-finite or non-positive values instead of simulating garbage heat/power.
    for key in ("emitter_scale", "source_power_scale"):
        value = plant.get(key)
        if value is not None:
            value = float(value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"valve plant {key} must be finite and positive")
    _critical_damping_rate(cfg.get("pump_rise_time", 10.0),
                           cfg.get("pump_filter_order", 2),
                           cfg.get("pump_filter_normalized", True))


# Twelve points resolve the fast pump transient without making steady-state
# optimiser evaluations expensive.  Filter endpoints/means themselves are
# analytical; quadrature is only for the nonlinear UA*phi heat product.
_VALVE_GL_X, _VALVE_GL_W = np.polynomial.legendre.leggauss(12)
_VALVE_GL_T = 0.5 * (_VALVE_GL_X + 1.0)
_VALVE_GL_W = 0.5 * _VALVE_GL_W


def simulate_valve_dynamics(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0,
                            actuator=None, feedback=False):
    """Reduced twozone valve/emitter simulation with causal controller states.

    The FMU thermostat owns a binary command per zone.  Its second-order
    filter drives ``y_actual=x2`` and the equal-percentage ``phi`` law.  The
    pump request is the sum of the FMU's per-zone gains for ``y_actual>threshold``
    and has its own second-order filter.  Heat is the reduced physical product
    ``UA * phi * max(Tw-Tz,0) * pump_gate``; the gate is pump flow/request,
    capped at one, with a nominal-zone fallback during pump rundown.  Thus a
    closed circuit emits no heat while a closing valve/pump can still emit
    during their physical transient.

    ``actuator`` and any measured valve/pump trajectory in ``inp`` are
    deliberately ignored.  Future commands are regenerated from predicted
    temperatures and the propagated latch state; only ``state0/latch0/
    pump_state0`` may initialize a segment from a measurement.
    """
    _require_valve_dynamics_compatible(plant)
    cfg = _valve_dynamics(plant)
    N = len(sup)
    sp = _setpoint_matrix(sp, N)
    if N < 1:
        raise ValueError("valve simulation requires at least one step")
    # ``actuator`` is accepted for API compatibility but is not an oracle or a
    # scalar twozone flow.  The pump is generated by the valve states below.
    del actuator, feedback
    supply_override, sup_arr = _supply_override(inp, sup, N)
    del supply_override  # the algebraic twozone supply curve is the source map
    T_o = np.asarray(inp["T_o"][:N], float)
    T_att = np.asarray(inp.get("T_att", T_o + 3.0)[:N], float)
    Tw = np.asarray(water_temp(plant, sup_arr, T_o), float)
    if Tw.ndim == 0:
        Tw = np.full(N, float(Tw))

    substep_s = float(cfg.get("substep_s", 60.0))
    if not math.isfinite(substep_s) or substep_s <= 0.0:
        raise ValueError("valve_dynamics substep_s must be positive")
    n_sub = max(1, int(math.ceil(DT / substep_s)))
    dt_sub = DT / n_sub
    Ad, Bd = build_system(p, dt=dt_sub)
    Bq = Bd[:, 2:]
    Bc = Bq[:, :NC]
    Bp = Bq[:, NC:]
    B0, B1 = heat_input_matrices(p, dt=dt_sub)
    direct, mass, hv = _simulation_heat_inputs(p, inp, N, d0, tau_d)
    if inp.get("dH") is not None:
        hv = hv - np.asarray(inp["dH"][:N], float)

    bandwidth = _valve_array(cfg, "bandwidth", NC, 2.0)
    rise = _valve_array(cfg, "rise_time", NC, 240.0)
    order = _valve_array(cfg, "filter_order", NC, 2.0)
    normalized = _valve_array(cfg, "filter_normalized", NC, True, boolean=True)
    rates = np.asarray([_critical_damping_rate(rise[z], order[z], normalized[z])
                        for z in range(NC)])
    R = _valve_array(cfg, "R", NC, 50.0)
    leakage = _valve_array(cfg, "leakage", NC, 1.0e-4)
    delta0 = _valve_array(cfg, "delta0", NC, 0.01)
    threshold = _valve_array(cfg, "pump_threshold", NC, 0.9)
    nominal_zone = _valve_array(cfg, "nominal_zone_flow", NC, cfg.get("pump_gain", 1.0))
    if np.any(nominal_zone <= 0.0):
        raise ValueError("nominal_zone_flow must be positive")
    pump_nominal = _valve_pump_nominal(cfg)
    pump_rate = _critical_damping_rate(cfg.get("pump_rise_time", 10.0),
                                       cfg.get("pump_filter_order", 2),
                                       cfg.get("pump_filter_normalized", True))
    UA = np.asarray(plant["UA"], float).reshape(-1)
    if UA.size != NC or not np.all(np.isfinite(UA)):
        raise ValueError(f"plant UA must contain {NC} finite emitter coefficients")
    # Optional closed-loop-calibrated emitter heat scale (issue #55:
    # calibrate_valve_source).  Absent or exactly 1.0 keeps the established UA
    # bit-identical; the guard avoids even a multiplication in that case.
    emitter_scale = float(plant.get("emitter_scale", 1.0) or 1.0)
    if emitter_scale != 1.0:
        UA = UA * emitter_scale

    # ``R ** (delta0 - 1)`` is invariant across all substeps and quadrature
    # points; compute it once per simulation instead of on every phi_law call
    # inside the substep loop (identical values, identical operation order).
    phi_r_delta = np.power(R, delta0 - 1.0)
    # ``phi_r_delta - leakage`` is likewise substep-invariant.
    phi_r_delta_minus_leak = phi_r_delta - leakage

    def phi_law(y):
        # The FMU parameters were validated above.  Keep this inner hot path
        # free of repeated broadcast/validation work: optimise() calls this
        # function for every coordinate candidate.
        opening = np.clip(np.asarray(y, float), 0.0, 1.0)
        low = opening <= delta0
        low_value = leakage + phi_r_delta_minus_leak * opening / delta0
        return np.where(low, low_value, np.power(R, opening - 1.0))

    upa = passive_ua(plant)
    if emitter_scale != 1.0 and upa.any():
        upa = upa * emitter_scale
    has_p = bool(upa.any())
    qcap = float(plant.get("q_max", np.inf))
    avail = (np.ones(N) if inp.get("hp_avail") is None
             else np.clip(_fcu_vector(inp["hp_avail"], N, "hp_avail"), 0.0, 1.0))

    # ------------------------------------------------------------------
    # Substep-invariant constants.  The inner substep loop used to recompute
    # these on every substep (millions of tiny ufunc calls during
    # coordinate-descent optimisation).  Each is a pure function of
    # constants evaluated with the identical operation order as before, so
    # the hoisted values are bit-identical to the per-substep recomputation.
    h = dt_sub
    w = np.asarray(rates, float)
    a_end = np.exp(-w * h)                 # endpoint ZOH decay (was `a`)
    z = w * h
    resonant = np.where(
        z < 1.0e-3,
        z * z * (0.5 - z / 3.0 + z * z / 8.0 - z ** 3 / 30.0),
        1.0 - (1.0 + z) * a_end)
    em1_z = -np.expm1(-z)                  # was -np.expm1(-z) inline, twice
    fracs = _VALVE_GL_T
    n_fracs = len(fracs)
    fracs_col = fracs[:, None]
    t_q = fracs_col * dt_sub               # quadrature times (was `t`)
    a_q = np.exp(-rates[None, :] * t_q)    # quadrature decay (was shadowing `a`)
    rt_q = rates[None, :] * t_q            # rates * t for the v_t second state
    if pump_rate is None:
        h_fracs = None
        a_p = None
    else:
        h_fracs = fracs * dt_sub           # was `h` inside the pump block
        a_p = np.exp(-pump_rate * h_fracs)
    nominal_zone_max = float(np.max(nominal_zone))
    # Reusable work buffers; both are fully overwritten on every substep.
    valve_end_buf = np.empty((NC, 2), float)
    v_t_buf = np.empty((n_fracs, NC, 2), float)
    p_t_buf = np.empty((n_fracs, 2), float)
    # Zero passive-heat quadrature buffer, returned when the plant has no
    # passive radiators (heat_many only reads it; einsum never writes).
    qp_zero_buf = np.zeros((n_fracs, NZ - NC), float)

    # Scalar two-zone helpers.  The twozone FMU model has NC == 2 controlled
    # zones; for these fixed tiny shapes the scalar paths below are
    # bit-identical to the numpy ufunc implementations (IEEE-754 arithmetic,
    # and math.exp/pow/expm1 agree with the numpy ufuncs on this platform --
    # asserted by exact-equality tests).  Other zone counts keep the numpy
    # path unchanged.
    if NC == 2:
        _bw = (float(bandwidth[0]), float(bandwidth[1]))
        _thr = (float(threshold[0]), float(threshold[1]))
        _nz = (float(nominal_zone[0]), float(nominal_zone[1]))
        _R = (float(R[0]), float(R[1]))
        _leak = (float(leakage[0]), float(leakage[1]))
        _d0 = (float(delta0[0]), float(delta0[1]))
        _phi_rd_ml = (float(phi_r_delta_minus_leak[0]),
                      float(phi_r_delta_minus_leak[1]))
        _UA = (float(UA[0]), float(UA[1]))

        def latch_step(previous, temp, sp_row):
            """Scalar equivalent of _onoff_latch for NC == 2 (bit-exact)."""
            out0 = bool(previous[0])
            out1 = bool(previous[1])
            t0 = float(temp[0])
            t1 = float(temp[1])
            s0 = float(sp_row[0])
            s1 = float(sp_row[1])
            lo0 = s0 - 0.5 * _bw[0]
            hi0 = s0 + 0.5 * _bw[0]
            lo1 = s1 - 0.5 * _bw[1]
            hi1 = s1 + 0.5 * _bw[1]
            # Two independent passes, matching the two np.where passes of
            # _onoff_latch (also for degenerate/negative bandwidths).
            if t0 < lo0:
                out0 = True
            if t0 > hi0:
                out0 = False
            if t1 < lo1:
                out1 = True
            if t1 > hi1:
                out1 = False
            return np.array([out0, out1], bool)

        def request_sum(actual):
            """Scalar equivalent of float(np.sum(requests(actual))) for NC == 2."""
            t0 = _nz[0] if float(actual[0]) > _thr[0] else 0.0
            t1 = _nz[1] if float(actual[1]) > _thr[1] else 0.0
            return t0 + t1
    else:
        def latch_step(previous, temp, sp_row):
            return _onoff_latch(previous, temp, sp_row, bandwidth)

        def request_sum(actual):
            return float(np.sum(nominal_zone * (np.asarray(actual, float) > threshold)))

    x = np.array(x0, float)
    valve_state, latch, pump_state = _valve_initial_state(cfg, x, sp[0])
    valve_trace = [valve_state.copy()]
    latch_trace = [latch.copy()]
    pump_trace = [pump_state.copy()]
    T = np.empty((N + 1, NX))
    T[0] = x
    Q = np.zeros((N, NC))
    Qp = np.zeros((N, NZ - NC))
    valve_command = np.zeros((N, NC))
    valve_actual = np.zeros((N, NC))
    valve_phi = np.zeros((N, NC))
    valve_flow = np.zeros((N, NC))
    pump_request = np.zeros(N)
    pump_flow = np.zeros(N)
    pump_flow_normalized = np.zeros(N)

    def heat_qp(x_eval, v_state, p_state, request):
        """Substep-start emitter heat ``(q, qp)`` only.

        The interval traces (phi/flow/gate) returned by the former
        ``heat_at`` closure were discarded by its only call site, so they are
        not computed here.  For NC == 2 the per-zone phi and q use scalar
        Python arithmetic that is bit-identical to the numpy path (see the
        hoisting note above); qp keeps the numpy path because its shape
        (NZ - NC,) is configuration-dependent.
        """
        pump_flow_now = max(0.0, pump_nominal * float(p_state[1]))
        request = max(0.0, float(request))
        # During rundown request can be zero while the pump is still turning.
        # Use one nominal zone as the denominator then; phi leakage keeps the
        # closed-zone heat small and the gate remains bounded by one.
        denominator = request if request > 1.0e-12 else nominal_zone_max
        gate = min(1.0, pump_flow_now / denominator) if denominator > 0.0 else 0.0
        if NC == 2:
            y0 = float(v_state[0, 1])
            y1 = float(v_state[1, 1])
            o0 = min(max(y0, 0.0), 1.0)
            o1 = min(max(y1, 0.0), 1.0)
            if o0 <= _d0[0]:
                phi0 = _leak[0] + _phi_rd_ml[0] * o0 / _d0[0]
            else:
                phi0 = _R[0] ** (o0 - 1.0)
            if o1 <= _d0[1]:
                phi1 = _leak[1] + _phi_rd_ml[1] * o1 / _d0[1]
            else:
                phi1 = _R[1] ** (o1 - 1.0)
            dT0 = Tw_k - float(x_eval[0])
            dT1 = Tw_k - float(x_eval[1])
            # np.maximum(dT, 0.0) maps -0.0 to +0.0; the conditional below
            # reproduces that exactly (Python max would keep -0.0).
            q0 = _UA[0] * phi0 * (0.0 if dT0 <= 0.0 else dT0) * gate
            q1 = _UA[1] * phi1 * (0.0 if dT1 <= 0.0 else dT1) * gate
            q = np.array([q0, q1])
        else:
            phi = phi_law(v_state[:, 1])
            q = UA * phi * np.maximum(Tw_k - x_eval[:NC], 0.0) * gate
        if has_p:
            qp = (upa * max(0.0, pump_flow_now / pump_nominal)
                  * np.maximum(Tw_k - x_eval[NC:], 0.0))
        else:
            qp = None
        return q, qp

    def heat_many(x_eval, v_state, p_state, request):
        """Vectorized quadrature counterpart of :func:`heat_qp`."""
        # All inputs are float64 ndarrays built in the substep loop, so the
        # former defensive np.asarray conversions were redundant no-ops;
        # request_t is a convex combination of non-negative endpoint requests.
        request = np.maximum(0.0, request)
        phi = phi_law(v_state[..., 1])
        pump_flow_now = np.maximum(0.0, pump_nominal * p_state[..., 1])
        denominator = np.where(request > 1.0e-12, request, nominal_zone_max)
        gate = np.minimum(1.0, pump_flow_now / denominator)
        q = (UA * phi * np.maximum(Tw_k - x_eval[..., :NC], 0.0)
             * gate[..., None])
        phi_sum = np.sum(phi, axis=-1)
        flow = np.zeros_like(phi)
        np.divide(pump_flow_now[..., None] * phi, phi_sum[..., None],
                  out=flow, where=(pump_flow_now > 0.0)[..., None]
                  & (phi_sum > 1.0e-15)[..., None])
        qp = (upa * np.maximum(pump_flow_now / pump_nominal, 0.0)[..., None]
              * np.maximum(Tw_k - x_eval[..., NC:], 0.0)
              if has_p else qp_zero_buf)
        return q, qp, phi, flow, pump_flow_now, gate

    for k in range(N):
        q_interval = np.zeros(NC)
        qp_interval = np.zeros(NZ - NC)
        command_interval = np.zeros(NC)
        actual_interval = np.zeros(NC)
        phi_interval = np.zeros(NC)
        flow_interval = np.zeros(NC)
        request_interval = 0.0
        pump_flow_interval = 0.0
        pump_flow_norm_interval = 0.0
        # This term is constant across the substeps of model row k.
        ext_sub = (Bd[:, :2] @ np.array([T_o[k], T_att[k]])
                   + direct[k] @ B0.T + mass[k] @ B1.T)
        # Per-row constants, hoisted out of the substep loop (identical
        # values; the substep loop previously re-indexed these every step).
        Tw_k = Tw[k]
        To_k = T_o[k]
        hv_k = hv[k]
        cap_k = qcap * avail[k]
        sp_k = sp[k]
        for _ in range(n_sub):
            # The latch is evaluated from the current predicted temperature;
            # no measured future command enters this calculation.
            latch = latch_step(latch, x[:NC], sp_k)
            command = latch.astype(float)
            request0 = request_sum(valve_state[:, 1])
            # Vectorized exact ZOH endpoint and interval means for all zones.
            # This is the constant-command special case of
            # _fan_filter_linear_step, including its small-argument series.
            # The decay/series terms (a_end, z, resonant, em1_z) are
            # substep-invariant and hoisted above; ``z * y1`` keeps the same
            # operation order as the former ``w * h * y1``.
            y1 = valve_state[:, 0] - command
            y2 = valve_state[:, 1] - command
            valve_end_buf[:, 0] = command + y1 * a_end
            valve_end_buf[:, 1] = command + (y2 + z * y1) * a_end
            int1 = command * h + y1 * em1_z / w
            int2 = (command * h + y2 * em1_z / w
                    + y1 * resonant / w)
            valve_mean = np.column_stack((int1 / h, int2 / h))
            request1 = request_sum(valve_end_buf[:, 1])
            pump_end, pump_mean = _fan_filter_linear_step(
                pump_state, request0 / pump_nominal, request1 / pump_nominal,
                dt_sub, pump_rate)

            base = Ad @ x + ext_sub + (hv_k * (To_k - x[:NZ])) @ B0.T
            q0, qp0 = heat_qp(x, valve_state, pump_state, request0)
            x_pred = base + Bc @ q0 + (Bp @ qp0 if has_p else 0.0)
            # Evaluate all quadrature points together.  This is algebraically
            # the same exact filter trajectory and UA*phi integral as the
            # scalar loop, but avoids thousands of tiny NumPy calls during
            # coordinate-descent optimisation.  y1/y2 are reused from above:
            # the former recomputation read the same not-yet-updated
            # valve_state with the same command, so the values are identical.
            # The quadrature constants (t_q, a_q, rt_q, h_fracs, a_p) are
            # substep-invariant and hoisted above.
            v_t_buf[..., 0] = command + y1 * a_q
            v_t_buf[..., 1] = command + (y2 + rt_q * y1) * a_q
            request_t = request0 + fracs * (request1 - request0)
            # Endpoint of the exact linearly-changing-command pump filter at
            # each quadrature point.  The interval-mean formula is not needed
            # here; retaining it would add avoidable work.
            if pump_rate is None:
                u = request_t / pump_nominal
                p_t_buf[:, 0] = u
                p_t_buf[:, 1] = u
            else:
                u0 = request0 / pump_nominal
                u1 = request_t / pump_nominal
                v = (u1 - u0) / h_fracs
                # v_pr / two_v_pr reuse subexpressions that the former inline
                # code computed twice with identical operation order.
                v_pr = v / pump_rate
                two_v_pr = 2.0 * v / pump_rate
                A = pump_state[0] - u0
                B = pump_state[1] - u0
                C = A + v_pr
                D = B + two_v_pr
                p_t_buf[:, 0] = u1 - v_pr + C * a_p
                p_t_buf[:, 1] = (u1 - two_v_pr
                                 + (D + pump_rate * C * h_fracs) * a_p)
            x_t = x + fracs_col * (x_pred - x)
            qt, qpt, phit, flowt, _, _ = heat_many(x_t, v_t_buf, p_t_buf, request_t)
            q_mean = np.einsum("g,g...->...", _VALVE_GL_W, qt)
            qp_mean = np.einsum("g,g...->...", _VALVE_GL_W, qpt)
            phi_mean = np.einsum("g,g...->...", _VALVE_GL_W, phit)
            flow_mean = np.einsum("g,g...->...", _VALVE_GL_W, flowt)

            total = float(np.sum(q_mean) + np.sum(qp_mean))
            if total > cap_k and total > 0.0:
                scale = cap_k / total
                q_mean *= scale
                qp_mean *= scale
            x = base + Bc @ q_mean + (Bp @ qp_mean if has_p else 0.0)
            # Ping-pong the endpoint buffer: within this substep valve_state
            # still holds the old state for heat_qp/heat_many, and the freshly
            # computed endpoint becomes the next substep's state.
            valve_state, valve_end_buf = valve_end_buf, valve_state
            # _fan_filter_linear_step returns a plain (x1, x2) float tuple;
            # keeping it avoids a per-substep np.asarray conversion.  All
            # consumers only index [0]/[1]; traces materialise arrays at the
            # row boundary below.
            pump_state = pump_end
            q_interval += q_mean
            qp_interval += qp_mean
            command_interval += command
            actual_interval += valve_mean[:, 1]
            phi_interval += phi_mean
            flow_interval += flow_mean
            # The pump request is linearly interpolated between the exact
            # endpoint requests, so its interval mean is the endpoint mean.
            request_interval += 0.5 * (request0 + request1)
            pump_flow_interval += pump_nominal * pump_mean[1]
            pump_flow_norm_interval += pump_mean[1]

        # Evaluate the latch at the endpoint as well.  This is the state that
        # suffix simulation and the terminal tail must inherit.
        latch = latch_step(latch, x[:NC], sp_k)
        T[k + 1] = x
        Q[k] = q_interval / n_sub
        Qp[k] = qp_interval / n_sub
        valve_command[k] = command_interval / n_sub
        valve_actual[k] = actual_interval / n_sub
        valve_phi[k] = phi_interval / n_sub
        valve_flow[k] = flow_interval / n_sub
        pump_request[k] = request_interval / n_sub
        pump_flow[k] = pump_flow_interval / n_sub
        pump_flow_normalized[k] = pump_flow_norm_interval / n_sub
        valve_trace.append(valve_state.copy())
        latch_trace.append(latch.copy())
        pump_trace.append(np.array(pump_state, float))

    tot = Q.sum(axis=1) + Qp.sum(axis=1)
    q_hp = tot + np.where(tot > 1.0, plant.get("q_loss", 0.0), 0.0)
    pump_on = (pump_flow > 1.0e-8).astype(float)
    q_elec = q_hp / cop(plant, Tw, T_o)
    # Optional closed-loop-calibrated source power map scale (issue #55:
    # calibrate_valve_source).  Multiplies the heat-pump electric term only;
    # absent or exactly 1.0 keeps the established power bit-identical.
    power_scale = float(plant.get("source_power_scale", 1.0) or 1.0)
    if power_scale != 1.0:
        q_elec = q_elec * power_scale
    P = q_elec + float(plant.get("standby", 0.0)) * pump_on
    result = {
        "T": T, "Q": Q, "Qp": Qp, "P": P, "Tw": Tw,
        "actuator": pump_flow_normalized,
        "valve_command": valve_command,
        "valve_filter_state": np.asarray(valve_trace, float),
        "valve_filter_state_end": valve_state.copy(),
        "valve_latch": np.asarray(latch_trace, bool),
        "valve_latch_end": latch.copy(),
        "valve_actual": valve_actual,
        "valve_actual_end": valve_state[:, 1].copy(),
        "valve_phi": valve_phi,
        "valve_flow": valve_flow,
        "pump_request": pump_request,
        "pump_flow": pump_flow,
        "pump_flow_normalized": pump_flow_normalized,
        "pump_filter_state": np.asarray(pump_trace, float),
        "pump_filter_state_end": np.array(pump_state, float),
        "pump_flow_end": pump_nominal * pump_state[1],
        "pump_request_end": _valve_pump_request(valve_state[:, 1], cfg),
        # A single dictionary is convenient for callers that propagate all
        # dynamic states together; the explicit fields remain the public API.
        "valve_state_end": {
            "filter": valve_state.copy(), "latch": latch.copy(),
            "pump_filter": np.array(pump_state, float),
        },
    }
    result["valve_y_actual"] = result["valve_actual"]
    result["valve_m_flow"] = result["valve_flow"]
    result["valve_command_end"] = latch.astype(float)
    result["valve_phi_end"] = phi_law(valve_state[:, 1])
    if plant.get("actuator_power_w") is not None:
        result["Pfan"] = (float(plant["actuator_power_w"])
                          * np.maximum(pump_flow_normalized, 0.0) ** 3)
    return result


def _setpoint_matrix(sp, n_steps):
    """Return an ``(N, NC)`` setpoint array without implicit zone broadcasting."""
    values = np.asarray(sp, float)
    if values.ndim == 1:
        if NC == 1:
            values = values.reshape(-1, 1)
        elif n_steps == 1 and values.size == NC:
            values = values.reshape(1, NC)
        else:
            raise ValueError(f"setpoints must have shape (N, {NC}) for a multizone model")
    if values.ndim != 2 or values.shape[1] != NC or values.shape[0] < n_steps:
        raise ValueError(f"setpoints must have shape (N, {NC}); got {values.shape}")
    return values[:n_steps]


def simulate(sys, p, plant, x0, d0, inp, sp, sup, tau_d=6 * 3600.0, actuator=None,
             feedback=False):
    """Closed-loop prediction with emulated thermostats.

    Each zone thermostat delivers the heat needed to hold setpoint − offset, limited by the emitter capacity
    UA·(T_water − T_zone) and the heat pump maximum. The disturbance d0 fades out with time constant tau_d.

    Args:
        sys: Discrete system (Ad, Bd) from :func:`build_system`.
        p: Building parameters.
        plant: Plant parameters (UA, stooklijn, eta, lift, q_loss, q_max, standby, th_offset).
        x0: Start state, temperatures of zones then mass nodes (°C).
        d0: Start disturbance per zone (W).
        inp: dict of arrays of length N: T_o, T_att (°C), S (W solar into the house), I (W internal),
            Qv (m³/h mechanical ventilation); optional Fsol (N, NZ) solar factor per zone and
            dH (N, NZ) reduction of the heat-loss coefficient (W/K), both for blinds, and Iz (N, NZ)
            per-zone heat in W from accepted appliance links (fase 3; cooling appliances negative).
        sp: Zone setpoints (N, NC), controlled zones only.
        sup: Supply setpoints (N,).
        tau_d: Fade-out time constant of the disturbance (s).
        actuator: Optional normalized pump/flow/fan state (N,), 0 = off and 1 = design flow.
            Without it, a prescribed ``inp["actuator"]`` trajectory is used when present;
            otherwise the legacy always-on behavior is preserved.
    feedback: for a direct-source plant with water storage, choose the
        compressor command from the current one-step heat request.  This is a
        reference controller for terminal cost-to-go, not a change to the
        open-loop FMU plant semantics.

    Returns:
        dict with T (N+1, NX) node temperatures (all rooms, then mass), Q (N, NC) emitter heat (W),
        Qp (N, NZ-NC) heat of the passive radiators in uncontrolled rooms (W), P (N,) electric power (W)
        and Tw (N,) water temperature (°C).
    """
    if _valve_dynamics(plant) is not None:
        return simulate_valve_dynamics(sys, p, plant, x0, d0, inp, sp, sup,
                                       tau_d, actuator=actuator, feedback=feedback)
    _require_fan_filter_compatible(plant)
    topology = plant.get("water_topology")
    if topology and (not isinstance(topology, dict)
                     or not topology.get("supported_single_tank", True)) \
            and float(plant.get("storage_c", 0.0) or 0.0) > 0.0:
        raise ValueError("simulation with storage requires a supported single-tank water topology")
    N = len(sup)
    sp = _setpoint_matrix(sp, N)
    if plant.get("fcu_pi") is not None:
        if NC != 1:
            raise ValueError("FCU PI simulation currently supports exactly one controlled zone")
        if (float(plant.get("storage_c", 0.0) or 0.0) > 0.0
                or float(plant.get("emitter_tau", 0.0) or 0.0) > 0.0):
            raise ValueError("FCU PI with water storage or emitter lag is not implemented; "
                             "refusing the inconsistent generic simulation path")
        return simulate_fcu_pi(sys, p, plant, x0, d0, inp, sp, sup, tau_d, actuator)
    Ad, Bd = sys
    supply_override, sup_arr = _supply_override(inp, sup, N)
    # Endogenous circulation-pump PI mode: the pump flow is computed inside
    # the simulation loop from a LimPID controller on a zone temperature.
    # Active only when no exogenous actuator is supplied (neither as an
    # argument nor in the input dict), so identification/fit paths that pass
    # a measured actuator trajectory keep their exogenous behaviour.
    pump_mode = bool(plant.get("pump_pi") is not None and actuator is None
                     and inp.get("actuator") is None)
    if pump_mode:
        _pump_pi = plant["pump_pi"]
        if not isinstance(_pump_pi, dict):
            raise ValueError("plant['pump_pi'] must be a dict")
        for _key in ("k", "ti", "ni", "ymin", "ymax", "gain", "nominal", "zone", "setpoint"):
            if _key not in _pump_pi:
                raise ValueError(f"plant['pump_pi'] requires '{_key}'")
        pump_k = float(_pump_pi["k"])
        pump_ti = float(_pump_pi["ti"])
        pump_ni = float(_pump_pi["ni"])
        pump_ymin = float(_pump_pi["ymin"])
        pump_ymax = float(_pump_pi["ymax"])
        pump_gain = float(_pump_pi["gain"])
        pump_nominal = float(_pump_pi["nominal"])
        pump_zone = int(_pump_pi["zone"])
        pump_setpoint = float(plant.get("pump_setpoint0", _pump_pi["setpoint"]))
        if not (np.isfinite(pump_k) and np.isfinite(pump_ti) and np.isfinite(pump_ni)
                and np.isfinite(pump_ymin) and np.isfinite(pump_ymax)
                and np.isfinite(pump_gain) and np.isfinite(pump_nominal)
                and np.isfinite(pump_setpoint)):
            raise ValueError("plant['pump_pi'] values must be finite")
        if pump_k <= 0.0:
            raise ValueError("plant['pump_pi']['k'] must be positive")
        if pump_ti <= 0.0:
            raise ValueError("plant['pump_pi']['ti'] must be positive")
        if pump_ni < 0.0:
            raise ValueError("plant['pump_pi']['ni'] must be non-negative")
        if pump_ymin > pump_ymax:
            raise ValueError("plant['pump_pi']['ymin'] must be <= 'ymax'")
        if pump_gain < 0.0:
            raise ValueError("plant['pump_pi']['gain'] must be non-negative")
        if pump_nominal <= 0.0:
            raise ValueError("plant['pump_pi']['nominal'] must be positive")
        if not (0 <= pump_zone < NC):
            raise ValueError(f"plant['pump_pi']['zone']={pump_zone} out of range for {NC} controlled zones")
        pump_i = float(plant.get("pump_integral0", 0.0))
        if not np.isfinite(pump_i):
            raise ValueError("plant['pump_integral0'] must be finite")
        pump_i0 = pump_i
        # Optional exogenous pump-PI setpoint trajectory (degC).  The FMU's
        # pump controller follows the baseline living-room schedule, which is
        # independent of the MPC zone setpoint/supply overrides.  Accept a
        # per-step-start array of length N (ZOH) or N+1 (start values plus the
        # final end value for the two-pass end-error estimate).
        pump_setpoint_traj = None
        if inp.get("pump_setpoint") is not None:
            raw_sp = np.asarray(inp["pump_setpoint"], float).reshape(-1)
            if len(raw_sp) not in (N, N + 1):
                raise ValueError(
                    f"inp['pump_setpoint'] has length {len(raw_sp)}; {N} or {N + 1} required")
            if not np.all(np.isfinite(raw_sp)):
                raise ValueError("inp['pump_setpoint'] must contain only finite values")
            pump_setpoint_traj = raw_sp
        pump_trace = []
        pump_out_trace = []
        pump_flow_trace = []
        # Placeholder; the actual flow is computed per step inside the loop.
        flow = np.zeros(N, float)
        flow_used = np.zeros(N, float)
    else:
        if actuator is None and inp.get("actuator") is not None:
            # A non-override pump has a measured/baseline trajectory, not a new
            # decision variable.  Keep it exogenous so fitting and prediction use
            # the same flow; an explicit actuator argument still takes precedence.
            actuator = inp["actuator"]
        flow = np.ones(N, float) if actuator is None else _actuator_vector(actuator, N)
        flow_used = np.array(flow, float, copy=True)
    # A direct heat-source actuator (e.g. a heat-pump compressor signal) is not
    # a pump/flow fraction.  The circulation pump stays on and the identified
    # source model determines the heat input and room emission.
    source_q = plant.get("source_q")
    source_mode = bool(source_q is not None and NC == 1
                       and float(plant.get("storage_c", 0.0) or 0.0) > 0.0)
    coil_mode = bool(plant.get("coil_target") is not None and NC == 1)
    pi_mode = bool(plant.get("fcu_pi") is not None and NC == 1)
    if pump_mode:
        # heat_flow is recomputed per step from the endogenous flow fraction.
        heat_flow = np.zeros(N, float)
    elif source_mode:
        # A fitted direct-source plant may have identified a complete off
        # event (zero heat, zero source input and constant water state).  Keep
        # the legacy passive off behavior for plants without that evidence.
        heat_flow = ((flow > 1e-6).astype(float)
                     if plant.get("source_off_gate", False) else np.ones(N, float))
    else:
        heat_flow = (flow > 1e-6).astype(float) if plant.get("actuator_heat_binary") else flow.copy()
    Bq = Bd[:, 2:]
    Bc = Bq[:, :NC]                                       # effect of the emitters (controlled zones only)
    Minv = np.linalg.inv(Bq[:NC, :NC])
    x = np.array(x0, float)
    T = np.empty((N + 1, NX))
    T[0] = x
    Q = np.zeros((N, NC))
    T_o = np.asarray(inp["T_o"][:N], float)
    Tw = water_temp(plant, sup_arr, T_o)
    UA = np.asarray(plant["UA"])
    # Everything that does not depend on the state is computed for all steps at once.
    # Emitter heat keeps its own fs split; known gains and ventilation use B0.
    direct, mass, hv = _simulation_heat_inputs(p, inp, N, d0, tau_d)
    if inp.get("dH") is not None:
        hv = hv - np.asarray(inp["dH"][:N], float)
    B0, B1 = heat_input_matrices(p)
    ext = (np.outer(T_o, Bd[:, 0]) + np.outer(np.asarray(inp["T_att"][:N], float), Bd[:, 1])
           + direct @ B0.T + mass @ B1.T)
    target = sp - np.asarray(plant.get("th_offset") or THERMOSTAT_OFFSET, float)
    qcap = plant["q_max"]
    # share of each step the heat pump is free for space heating: the boiler (tap water) has priority
    avail = (np.ones(N) if inp.get("hp_avail") is None
            else np.clip(_fcu_vector(inp["hp_avail"], N, "hp_avail"), 0.0, 1.0))
    leak = float(plant.get("leak", 0.0))
    upa = passive_ua(plant)                                # passive radiators of uncontrolled rooms
    has_p = bool(upa.any())
    Bp = Bq[:, NC:]
    zp = np.zeros(NZ - NC)
    Qp = np.zeros((N, NZ - NC))
    # water storage (#54): buffer / system water / combi tank as a state. The heat source charges it
    # towards the curve's water temperature (the supply decision), the emitters draw from it, so a
    # higher supply in cheap hours stores heat that the emitters use later. Without storage_c the
    # water follows the curve at once (the algebraic model).
    Cs = float(plant.get("storage_c") or 0.0)
    emitter_tau = float(plant.get("emitter_tau", 0.0) or 0.0)
    if emitter_tau < 0.0:
        raise ValueError("emitter_tau must be non-negative")
    emitter_alpha = math.exp(-DT / emitter_tau) if emitter_tau > 0.0 else 0.0
    # With no circulation the radiator water still cools through the emitter
    # surfaces.  This is a physical state loss, not an emitter-lag tuning knob.
    storage_off_ua = float(plant.get("storage_off_ua", float(np.sum(UA))))
    emitter_q = np.asarray(plant.get("emitter_q0", np.zeros(NC)), float).ravel()
    if emitter_q.size != NC:
        emitter_q = np.zeros(NC)
    # Generic supply-actuator plants without storage/source mode have no source
    # energy balance at all: with an identified circuit-loss model, emit
    # Qsrc = emitted heat + circuit loss so the objective gas axis matches the
    # KPI boiler input (issue #55).  Limitation: the algebraic Tw ignores
    # transient charging energy.  Plant classes without the circuit model keep
    # Qsrc absent so the plan_terms fallback branch is unchanged.
    circuit_qsrc = emits_circuit_qsrc(plant)
    if circuit_qsrc:
        q_src = np.zeros(N)
        circuit_coef = np.asarray(plant["circuit_loss"], float).ravel()
        if circuit_coef.size != 3 or not np.all(np.isfinite(circuit_coef)):
            raise ValueError("plant['circuit_loss'] must be three finite coefficients [a, b, c]")
    if Cs > 0:
        Tw_tgt = Tw.copy()
        tw = float(plant.get("storage_T0", Tw_tgt[0]))
        Tw = np.empty(N)
        q_src = np.zeros(N)
        ua_s = float(plant.get("storage_ua", 0.0))
        t_amb = float(plant.get("storage_amb", 20.0))
        qcol = np.zeros(N) if inp.get("Qcol") is None else np.asarray(inp["Qcol"], float)[:N]
        qdraw = np.zeros(N) if inp.get("Qdraw") is None else np.asarray(inp["Qdraw"], float)[:N]
        t_max = float(plant.get("storage_t_max", 90.0))
    coil_tw = None
    if coil_mode:
        # Direct-air FCU: the coil supply temperature is an algebraic setpoint
        # signal, not a physical water state (it can sit at its limits with the
        # fan off).
        coil_ua = float(plant["coil_ua"])
        coil_min = float(plant["coil_min"])
        coil_max = float(plant.get("coil_max", coil_min + 20.0))
        coil_target = tuple(float(v) for v in plant["coil_target"])
        Tw = np.empty(N)
    pi_i = None
    pi_t_sup = None
    pi_trace = []
    if pi_mode:
        pi_params = plant["fcu_pi"]
        pi_k = float(pi_params["k"])
        pi_ti = float(pi_params["ti"])
        pi_ymin = float(pi_params["ymin"])
        pi_ymax = float(pi_params["ymax"])
        pi_gain = float(pi_params["gain"])
        pi_ua = float(pi_params["ua"])
        pi_ni = float(pi_params.get("ni", 0.9))
        # New identified plants carry the FMU's supply-temperature map.  The
        # offset fallback keeps older serialized plants readable; benchmark
        # identification always supplies the measured FMU values.
        pi_offset = pi_params.get("offset")
        pi_t_min = pi_params.get("t_min", -np.inf)
        pi_t_max = pi_params.get("t_max", np.inf)
        pi_i = float(plant.get("pi_integral0", 0.0))
        pi_i0 = pi_i
        Tw = np.empty(N)
    pump_generic = bool(pump_mode and Cs == 0 and not source_mode and not pi_mode
                        and not coil_mode and emitter_tau == 0.0
                        and not plant.get("constant_flow"))
    for k in range(N):
        xz = x[:NZ]
        # The no-heat prediction is independent of the actuator model; computing
        # it first lets the endogenous pump PI refine its end-of-step error.
        free = Ad @ x + ext[k] + (hv[k] * (T_o[k] - xz)) @ B0.T
        if pump_mode and pump_generic:
            # Endogenous pump PI with a causal two-pass error refinement: a
            # first pass estimates the end-of-step room temperature, later
            # passes integrate the LimPID with the error linearly interpolated
            # between the start and that predicted end temperature.  Only model
            # states are used - never a measured future temperature - and the
            # flow fraction is the interval mean of the PI output.
            # The exogenous setpoint trajectory (baseline schedule) provides
            # sp_start at this step and sp_end at the next step boundary; with
            # only an N-length trajectory or the scalar fallback, sp_end = sp_start.
            if pump_setpoint_traj is not None:
                sp_start = float(pump_setpoint_traj[k])
                sp_end = (float(pump_setpoint_traj[k + 1])
                          if len(pump_setpoint_traj) > N else sp_start)
            else:
                sp_start = pump_setpoint
                sp_end = pump_setpoint
            pump_error0 = sp_start - float(xz[pump_zone])
            pump_i_step = pump_i
            qmax = UA * np.maximum(Tw[k] - xz[:NC], 0.0)
            demand0 = Minv @ (target[k] - free[:NC])
            cap_k = qcap * avail[k]

            def _deliver(hk_value):
                qmax_flow = hk_value * qmax
                q_dem = (np.clip(demand0, 0.0, qmax_flow) if hk_value > 0.0
                         else np.zeros(NC))
                if leak > 0 and q_dem.sum() > 1.0:
                    q_dem = np.maximum(q_dem, leak * qmax_flow)
                qz_l = q_dem
                qp_l = (upa * hk_value * np.maximum(Tw[k] - xz[NC:], 0.0)
                        if (has_p and hk_value > 1e-6) else zp)
                total = qz_l.sum() + qp_l.sum()
                if total > cap_k:
                    f = cap_k / total if total > 0.0 else 0.0
                    qz_l, qp_l = qz_l * f, qp_l * f
                x_l = free + Bc @ qz_l + (Bp @ qp_l if has_p else 0.0)
                return qz_l, qp_l, x_l

            # Secant-accelerated fixed point on the end-of-step error: plain
            # substitution oscillates because more flow heats the room and
            # lowers the error again.  Every pass still starts from the same
            # measured/model step integrator.
            error_prev = pump_error0
            error_end = pump_error0
            f_prev = None
            for _ in range(8):
                pump_i, y_mean, _ = _pump_pi_step_linear(
                    pump_error0, error_end, pump_i_step, DT, pump_k, pump_ti,
                    pump_ymin, pump_ymax, pump_ni)
                fk = pump_gain * y_mean / pump_nominal
                hk = ((1.0 if fk > 1.0e-6 else 0.0)
                      if plant.get("actuator_heat_binary") else float(fk))
                qz, qp, x_new = _deliver(hk)
                new_error_end = sp_end - float(x_new[pump_zone])
                f_curr = new_error_end - error_end
                if abs(f_curr) < 1.0e-8:
                    error_end = new_error_end
                    break
                if f_prev is not None and abs(f_curr - f_prev) > 1.0e-12:
                    error_next = error_end - f_curr * (error_end - error_prev) / (f_curr - f_prev)
                else:
                    error_next = new_error_end
                error_prev, f_prev = error_end, f_curr
                error_end = error_next
            # Final pass: integrator, interval-mean flow and delivered heat all
            # use the same end-error estimate.
            pump_i, y_mean, _ = _pump_pi_step_linear(
                pump_error0, error_end, pump_i_step, DT, pump_k, pump_ti,
                pump_ymin, pump_ymax, pump_ni)
            fk = pump_gain * y_mean / pump_nominal
            hk = ((1.0 if fk > 1.0e-6 else 0.0)
                  if plant.get("actuator_heat_binary") else float(fk))
            qz, qp, x_new = _deliver(hk)
            pump_trace.append(pump_i)
            pump_out_trace.append(y_mean)
            pump_flow_trace.append(fk)
            flow[k] = fk
            flow_used[k] = fk
            heat_flow[k] = hk
            x = x_new
            T[k + 1] = x
            Q[k] = qz
            Qp[k] = qp
            if circuit_qsrc:
                # Endogenous-pump generic plant (Cs==0): the source covers the
                # delivered heat plus the identified circuit losses.
                q_src[k] = float(qz.sum() + qp.sum() + circuit_loss_w(
                    circuit_coef, Tw[k], fk, float(np.mean(xz[:NZ]))))
            continue
        if pump_mode:
            # Endogenous circulation-pump LimPID: the error is evaluated at
            # the START of the step (ZOH), the integrator is updated with the
            # exact FMU anti-windup dynamics, and the flow fraction is the
            # normalized PI output.  This mirrors the FMU-owned pump controller.
            # Uses the exogenous setpoint trajectory when present, otherwise
            # the scalar fallback.
            pump_sp_k = (float(pump_setpoint_traj[k])
                         if pump_setpoint_traj is not None else pump_setpoint)
            pump_error = pump_sp_k - float(xz[pump_zone])
            pump_i, y_pi, _ = pi_step(pump_error, pump_i, DT, pump_k, pump_ti,
                                      pump_ymin, pump_ymax, pump_ni)
            pump_trace.append(pump_i)
            pump_out_trace.append(y_pi)
            fk = pump_gain * y_pi / pump_nominal
            pump_flow_trace.append(fk)
            flow[k] = fk
            flow_used[k] = fk
            # heat_flow/hk follows the same rule as the exogenous path: the
            # flow fraction scales the emitter directly, or acts as an on/off
            # gate when actuator_heat_binary is set.
            hk = (1.0 if fk > 1.0e-6 else 0.0) if plant.get("actuator_heat_binary") else float(fk)
            heat_flow[k] = hk
        else:
            fk = float(flow[k])
            hk = float(heat_flow[k])
        source_off = bool(source_mode and plant.get("source_off_gate", False)
                          and fk <= 1.0e-6)
        if feedback and source_mode:
            heat_need = float((Minv @ (target[k] - free[:NC]))[0])
            fk = _source_feedback_command(source_q, heat_need, tw - xz[0], qcap)
            flow_used[k] = fk
        if Cs > 0:
            Tw[k] = tw
        elif pi_mode:
            # Replicate the FMU heating PI controller, including its exact
            # anti-windup dynamics and the separate supply-temperature map.
            error = float(sp[k, 0]) - xz[0]
            pi_i, y_pi, _ = pi_step(error, pi_i, DT, pi_k, pi_ti,
                                    pi_ymin, pi_ymax, pi_ni)
            pi_trace.append(pi_i)
            if pi_offset is None:
                pi_t_sup = float(sp[k, 0]) + pi_gain * y_pi
            else:
                pi_t_sup = float(np.clip(float(pi_offset) + pi_gain * y_pi,
                                         float(pi_t_min), float(pi_t_max)))
            if supply_override is not None and supply_override[k]:
                pi_t_sup = float(sup_arr[k])
            Tw[k] = pi_t_sup
        elif coil_mode:
            c0, c1, c2 = coil_target
            coil_tw = float(np.clip(c0 + c1 * float(sp[k, 0]) + c2 * float(T_o[k]),
                                    coil_min, coil_max))
            if supply_override is not None and supply_override[k]:
                coil_tw = float(sup_arr[k])
            Tw[k] = coil_tw
        # Emitter capacity at design flow.  q_demand below is delivered heat
        # before the optional emitter lag, so the flow fraction is applied
        # exactly once.  A thermostat demand is a watt requirement, while the
        # emitter capacity at the current flow is hk * UA * (Tw - Tz).
        qmax = UA * np.maximum(Tw[k] - xz[:NC], 0.0)
        qmax_flow = hk * qmax
        if pi_mode:
            q_demand = (hk * np.array([pi_ua * max(pi_t_sup - xz[0], 0.0)])
                        if hk > 0.0 else np.zeros(NC))
        elif coil_mode:
            # Fan-coil heat is released in proportion to coil supply minus room
            # temperature and the actual fan flow.
            q_demand = (hk * np.array([coil_ua * max(coil_tw - xz[0], 0.0)])
                        if hk > 0.0 else np.zeros(NC))
        elif source_mode:
            # Identified compressor/source map plus the physical emitter term.
            # q_src below uses the same water/room difference, which gives a
            # stable water-temperature equilibrium instead of unlimited heating.
            # For a non-gated plant fk is the compressor signal, not a pump
            # fraction, and must not scale the emitter a second time.  A fitted
            # off-gate instead closes the complete path at exactly zero command.
            if source_off:
                q_demand = np.zeros(NC)
            else:
                c1, c2, ua_emit = (float(v) for v in source_q)
                # Off-state emitter baseline: residual heat at zero compressor
                # command fitted from identification rows (warm pipes/emitters
                # still release heat at u=0).  Added as a constant so the model
                # reproduces the measured off-state instead of forcing q=0.
                q_off = float(plant.get("source_q_off", 0.0) or 0.0)
                q_demand = np.array([max(c1 * fk + c2 * fk * fk
                                         + ua_emit * max(Tw[k] - xz[0], 0.0)
                                         + q_off, 0.0)])
        elif plant.get("constant_flow") and hk > 0.0:
            # Constant-flow radiators emit according to their water and room
            # temperatures; the room thermostat controls the source, not an
            # instantaneous valve closing the emitter heat to zero.
            q_demand = qmax_flow.copy()
        else:
            q_demand = (np.clip(Minv @ (target[k] - free[:NC]), 0.0, qmax_flow)
                        if hk > 0.0 else np.zeros(NC))
        tot_demand = q_demand.sum()
        if leak > 0 and tot_demand > 1.0 and not (source_mode or coil_mode or pi_mode):
            # while the heat pump delivers, hot water also flows through emitters of zones that do not ask for
            # heat (convector fan off, valve not tight): they still give off a part of their capacity
            q_demand = np.maximum(q_demand, leak * qmax_flow)
        if emitter_tau > 0.0:
            # Hydronic valves/radiators do not switch instantly.  Both the
            # carried state and the new demand are in delivered-heat space;
            # filtering after multiplying by hk would apply flow twice.
            qz = emitter_alpha * emitter_q + (1.0 - emitter_alpha) * q_demand
        else:
            qz = q_demand
        tot = qz.sum()
        # Passive radiators are driven by circulating water, not by whether a
        # controlled zone currently requests heat.  Flow is the physical gate;
        # a hot circuit can heat an uncontrolled room even at zero thermostat
        # demand, while a closed circuit cannot emit heat at all.
        qp = (upa * hk * np.maximum(Tw[k] - xz[NC:], 0.0)
              if (has_p and hk > 1e-6) else zp)
        # q_max is the heat-source/machine limit, not a delivery curve.  The
        # emitter terms already contain the flow fraction; do not scale this
        # cap by hk again.  At hk=0 the emitter terms are zero, so the cap is
        # harmless there.  Storage charging below keeps an explicit on/off
        # gate because a closed circuit cannot be charged.
        cap_k = qcap * avail[k]
        if Cs > 0:
            # The emitters draw from the stored water; the source refills it up
            # to the target.  With the pump closed the source cannot charge the
            # circuit, while the water loses heat through the emitter surfaces.
            out_k = qz.sum() + qp.sum() + qdraw[k] + ua_s * (tw - t_amb)
            off_amb = float(np.mean(xz[:NC])) if NC else t_amb
            if source_off:
                # The identified off event closes both heat paths and freezes
                # the FMU water state.  Keep only an explicit external draw;
                # never invent passive heat or storage loss at zero command.
                q_src[k] = 0.0
                out_k = qdraw[k]
            elif source_mode:
                # Direct heat-source model: the compressor injects q_src into
                # the measured water volume.  The pump remains on, so a lower
                # compressor signal is not a closed circulation path.
                d1, d2, ua_src = (float(v) for v in plant.get("source_input_q", source_q))
                q_src[k] = max(d1 * fk + d2 * fk * fk
                               + ua_src * max(tw - off_amb, 0.0), 0.0)
            else:
                if fk < 1.0:
                    out_k += (1.0 - fk) * storage_off_ua * max(tw - off_amb, 0.0)
                need = Cs * (Tw_tgt[k] - tw) / DT + out_k - qcol[k]
                # A closed circulation path cannot be charged.  At partial
                # flow the machine can still use its full q_max; only the
                # on/off gate depends on hk, not the machine capacity itself.
                q_src[k] = min(max(need, 0.0), cap_k * (hk > 0.0))
            tw = min(max(tw + (q_src[k] + qcol[k] - out_k) * DT / Cs, -50.0), t_max)
        elif tot + qp.sum() > cap_k:
            f = cap_k / (tot + qp.sum()) if tot + qp.sum() > 0 else 0.0
            qz, qp = qz * f, qp * f
        if circuit_qsrc:
            # Cs==0 generic branch: qz/qp are final after the capacity cap, so
            # the source heat is emitted heat plus the identified circuit
            # losses L(Tw, flow) evaluated at this step's water and flow.
            q_src[k] = float(qz.sum() + qp.sum() + circuit_loss_w(
                circuit_coef, Tw[k], fk, float(np.mean(xz[:NZ]))))
        if emitter_tau > 0.0:
            emitter_q = qz.copy()
        x = free + Bc @ qz + (Bp @ qp if has_p else 0.0)
        T[k + 1] = x
        Q[k] = qz
        Qp[k] = qp
    tot = Q.sum(axis=1) + Qp.sum(axis=1)
    if Cs > 0:
        q_hp = q_src + np.where(q_src > 1, plant["q_loss"], 0.0)
        if source_mode and plant.get("source_p") is not None:
            # Identified electrical power of the direct heat source; compressor
            # off is exactly zero through the quadratic-through-origin fit.
            # The aux-electric constant covers the circulation pump/fan that
            # the KPI bills but the compressor-only Psrc channel does not.
            p1, p2 = (float(v) for v in plant["source_p"])
            p_aux = float(plant.get("source_p_aux", 0.0) or 0.0)
            P = np.clip(p1 * flow_used + p2 * flow_used * flow_used + p_aux, 0.0, None)
        else:
            # the source works at the charge temperature (the higher of the target and the water)
            P = q_hp / cop(plant, np.maximum(Tw_tgt, Tw), T_o) + plant["standby"] * heat_flow
        result = {"T": T, "Q": Q, "Qp": Qp, "P": P, "Tw": Tw, "Tw_end": tw, "Qsrc": q_src}
    else:
        q_hp = tot + np.where(tot > 1, plant["q_loss"], 0.0)
        P = q_hp / cop(plant, Tw, T_o) + plant["standby"] * heat_flow
        result = {"T": T, "Q": Q, "Qp": Qp, "P": P, "Tw": Tw}
        if circuit_qsrc:
            # Generic supply-actuator plant without storage: Qsrc closes the
            # source energy balance (emitted heat + identified circuit
            # losses), so plan_terms prices the gas axis from Qsrc.  Plant
            # classes without the circuit model keep Qsrc absent here.
            result["Qsrc"] = q_src
        if coil_mode:
            # The bench prices the FCU coil heat thermally; there is no separate
            # heat-pump electrical load in this model.
            result["P"] = np.zeros(N)
            result["Tw_end"] = coil_tw
        if pi_mode:
            result["P"] = np.zeros(N)
            result["Tw_end"] = pi_t_sup
            result["pi_integral"] = np.array([pi_i0] + pi_trace, float)
            result["pi_integral_end"] = pi_i
    if pump_mode:
        result["pump_integral"] = np.array([pump_i0] + pump_trace, float)
        result["pump_integral_end"] = pump_i
        result["pump_output"] = np.array(pump_out_trace, float)
        result["pump_flow"] = np.array(pump_flow_trace, float)
        # Audit trail: the setpoint trajectory actually used per step.
        if pump_setpoint_traj is not None:
            result["pump_setpoint"] = np.array(pump_setpoint_traj[:N], float, copy=True)
        else:
            result["pump_setpoint"] = np.full(N, pump_setpoint, float)
    if plant.get("actuator_power_w") is not None:
        # The BESTEST FCU fan characteristic is cubic through the origin;
        # unlike the separate ventilation model it has no 2 W standby term.
        result["Pfan"] = np.where(flow > 1e-6,
                                  float(plant["actuator_power_w"]) * flow ** 3, 0.0)
    result["actuator"] = flow_used
    if emitter_tau > 0.0:
        result["emitter_q_end"] = emitter_q.copy()
    return result


def co2_sim(C0, E, Qv, qinf=45.0, V=268.0, cout=420.0):
    """Well-mixed CO2 balance of the house, solved exactly per step: V·dC/dt = E − (Qv + qinf)·(C − cout).

    Args:
        C0: Start concentration (ppm).
        E: CO2 source per step (ppm·m³/h; about 13 300 per sleeping adult).
        Qv: Mechanical ventilation per step (m³/h).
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
    C = np.empty(len(E) + 1)
    C[0] = C0
    c = C0
    for k in range(len(E)):
        c = eq[k] + (c - eq[k]) * a[k]
        C[k + 1] = c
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
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=axis)


def pad_q(Q):
    """Emitter heat with NC columns -> NZ columns (zero for uncontrolled rooms).

    A narrow heat channel must never be broadcast over controlled zones: that
    would silently assign zone 0's measured heat to every other zone.
    """
    Q = np.asarray(Q, float)
    if Q.ndim == 0:
        Q = Q.reshape(1)
    if Q.shape[-1] == NZ:
        return Q
    if Q.shape[-1] != NC:
        raise ValueError(f"emitter heat must have {NC} controlled columns or {NZ} total columns; "
                         f"got {Q.shape}")
    out = np.zeros(Q.shape[:-1] + (NZ,))
    out[..., :NC] = Q
    return out


def segment_sim(sys, p, data, starts, L):
    """Open-loop simulation with measured emitter heat, batched over segments. Returns predicted T_z (S, L, NZ)."""
    Ad, Bd = sys
    Bq = Bd[:, 2:]
    B0, B1 = heat_input_matrices(p)
    S = len(starts)
    x = np.array([start_state(data["Tz"], s) for s in starts]).reshape(S, NX)
    Qrad = pad_q(data["Qrad"])
    out = np.empty((S, L, NZ))
    for k in range(L):
        idx = starts + k
        split = {key: np.asarray(data[key])[idx] for key in SPLIT_HEAT_KEYS if key in data}
        solar = data["S"][idx][:, None]
        if data.get("Fsol") is not None:
            fsol = np.asarray(data["Fsol"])[idx]
            solar = solar * fsol
            for key in ("S_rad", "S_con"):
                if key in split:
                    split[key] = split[key] * fsol
        direct, mass, hv = zone_heat_inputs_split(
            p, solar, data["I"][idx][:, None], data["Qv"][idx][:, None], x[:, :NZ],
            Iz=(np.asarray(data["Iz"])[idx] if data.get("Iz") is not None else None),
            Sh=(np.asarray(data["Sh"])[idx] if data.get("Sh") is not None else None),
            Tp=(np.asarray(data["Tp"])[idx] if data.get("Tp") is not None else None), **split)
        vent = hv * (data["T_o"][idx][:, None] - x[:, :NZ])
        x = (x @ Ad.T + np.outer(data["T_o"][idx], Bd[:, 0])
             + np.outer(data["T_att"][idx], Bd[:, 1]) + Qrad[idx] @ Bq.T
             + (direct + vent) @ B0.T + mass @ B1.T)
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


def regime_coverage_subset(starts, key_a, key_b=None, L=48, max_segments=9):
    """Deterministic, score-independent subset of segment starts spanning regimes.

    A fixed-stride grid on a short identification/validation slice can land
    every segment in a single operating regime (for example a constant-supply
    night), so the held-out scores and the closed-loop calibration never see
    the eval-like supply/flow regimes.  Each candidate segment is
    characterised by its mean ``key_a`` (e.g. the supply setpoint) and,
    optionally, its mean ``key_b`` (e.g. the circulation flow) over its rows.
    The returned subset keeps one representative per occupied low/middle/high
    tercile cell of both axes, so the held-out segments span the observed
    regimes.  Only the arrays passed in are read: no scoring quantity and no
    evaluation data is involved, and the selection never depends on model
    performance.

    Args:
        starts: Candidate segment start indices.
        key_a: Per-row primary regime channel (e.g. ``sup_sp``).
        key_b: Optional per-row secondary regime channel (e.g. flow); rows may
            be multi-column (the row mean is used).
        L: Segment length in rows.
        max_segments: Coverage cap.  When the candidate grid already fits,
            all starts are returned unchanged.

    Returns:
        Integer array of selected start indices, in ascending order.
    """
    starts = np.asarray(starts, int)
    max_segments = int(max_segments)
    if max_segments < 1:
        raise ValueError("max_segments must be positive")
    if len(starts) <= max_segments:
        return starts

    def seg_mean(key):
        arr = np.asarray(key, float)
        out = np.full(len(starts), np.nan)
        for i, s in enumerate(starts):
            with np.errstate(invalid="ignore"):
                out[i] = np.nanmean(arr[s:s + L]) if arr.ndim else float(arr)
        return out

    a = seg_mean(key_a)
    b = seg_mean(key_b) if key_b is not None else None
    if not np.isfinite(a).any() or (b is not None and not np.isfinite(b).any()):
        # No regime information at all: fall back to even spacing, the same
        # deterministic coverage rule as the policy-rollout segment cap.
        idx = np.rint(np.linspace(0, len(starts) - 1, max_segments)).astype(int)
        return starts[idx]

    def fill_median(v):
        v = np.array(v, float, copy=True)
        finite = np.isfinite(v)
        v[~finite] = np.median(v[finite]) if finite.any() else 0.0
        return v

    a = fill_median(a)
    b = fill_median(b) if b is not None else None

    def tercile(v):
        if len(v) < 3 or float(np.ptp(v)) <= 0.0:
            return np.zeros(len(v), int)
        lo, hi = np.quantile(v, [1.0 / 3.0, 2.0 / 3.0])
        return np.clip(np.digitize(v, [lo, hi]), 0, 2)

    ta = tercile(a)
    tb = tercile(b) if b is not None else np.zeros(len(a), int)
    spread_a = max(float(np.ptp(a)), 1e-9)
    spread_b = max(float(np.ptp(b)), 1e-9) if b is not None else 1.0
    cells = {}
    for i in range(len(starts)):
        cells.setdefault((int(ta[i]), int(tb[i])), []).append(i)
    reps = []
    for cell in sorted(cells):
        idxs = cells[cell]
        ca, cb = float(np.median(a[idxs])), float(np.median(b[idxs])) if b is not None else 0.0
        # Representative nearest the cell median on both axes (ties: lowest
        # start index), so the kept segment sits inside its regime cell.
        best = min(idxs, key=lambda i: (abs(a[i] - ca) / spread_a
                                        + (abs(b[i] - cb) / spread_b if b is not None else 0.0), i))
        reps.append(int(starts[best]))
    reps = np.array(sorted(reps), int)
    if len(reps) > max_segments:
        idx = np.rint(np.linspace(0, len(reps) - 1, max_segments)).astype(int)
        reps = reps[idx]
    if len(reps) < max_segments:
        # Fewer occupied regime cells than the cap (e.g. a constant supply
        # setpoint): top up with evenly spaced candidates so the subset keeps
        # a useful number of segments instead of collapsing to one cell.
        chosen = set(int(s) for s in reps)
        order = list(np.rint(np.linspace(0, len(starts) - 1, 2 * max_segments)).astype(int))
        order += list(range(len(starts)))            # deterministic guarantee
        for idx in order:
            if len(chosen) >= max_segments:
                break
            s = int(starts[idx])
            if s not in chosen:
                chosen.add(s)
        reps = np.array(sorted(chosen), int)
    return np.array(sorted(reps), int)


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
    Tm = np.nanmean(Tz[:, :NC], axis=1)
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
    p0 = p_init or default_params()
    theta = pack(p0)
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
            t2 = theta.copy()
            t2[i] += h
            J[:, i] = (res(t2) - r) / h
        JtJ, Jtr = J.T @ J, J.T @ r
        improved = False
        for _ in range(8):
            step = np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ) + 1e-9), -Jtr)
            t_new = theta + step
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
    lo, hi = bounds()
    p = unpack(np.clip(theta, lo, hi))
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
    """RMSE per zone at given lead times (steps) for 24 h free-run segments."""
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
        out[f"rmse_{lead // STEPS_PER_H}h"] = [float(np.sqrt(np.nanmean(e[:, z] ** 2))) for z in range(NZ)]
    return out


def fit_plant(data, plant=None):
    """Stooklijn, emitter UA, buffer loss and COP from measured heat-pump data (15-min arrays)."""
    plant = dict(plant or DEFAULT_PLANT)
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
        if ok.sum() > 20:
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
            plant["q_loss"] = float(min(coef[NC], 800.0))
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


def _validation_actuator(data):
    """Choose the actuator trajectory that validation is allowed to deploy.

    New bench datasets carry explicit provenance.  Legacy datasets retain the
    previous measured-replay behaviour, while ``internal_pi`` and
    ``supply_derived`` never replay an identification-only actuator trace.
    """
    # Recorded twozone valve/pump channels are measurements, never a deployable
    # scalar actuator forecast.  The reduced simulator regenerates them from
    # predicted temperatures after the segment-start state.
    if ("valve_metadata" in data or "valve_filter_start" in data
            or "valve_filter_state_start" in data):
        return None
    policy = data.get("actuator_policy")
    if policy is None:
        if not bool(data.get("actuator_deployable", True)):
            actuator = data.get("actuator")
            if actuator is None:
                raise ValueError("non-override validation requires a deployable actuator trajectory")
            return actuator
        return data.get("actuator_meas", data.get("actuator"))
    if policy == "internal_pi":
        return None
    if policy == "supply_derived":
        supply = data.get("sup_sp")
        off_supply = data.get("actuator_off_supply")
        if supply is None or off_supply is None:
            raise ValueError("supply-derived validation requires supply and off-state metadata")
        return (np.asarray(supply, float) > float(off_supply) + 1e-6).astype(float)
    if data.get("causal_reference"):
        # This trajectory was generated by the FMU baseline controller with
        # env.step(None), not by identification excitation.  Its measured
        # interval actuator is therefore an exogenous baseline input, not a
        # future measurement borrowed from the excited fitting trajectory.
        # Non-deployable actuator policies still fail closed above/below.
        if not bool(data.get("actuator_deployable", True)):
            raise ValueError("causal reference uses a non-deployable actuator policy")
        actuator = data.get("actuator_meas", data.get("actuator"))
        if actuator is None:
            raise ValueError("causal reference requires a measured baseline actuator trajectory")
        return actuator
    actuator = data.get("actuator")
    if actuator is None:
        raise ValueError(f"actuator policy {policy!r} requires a deployable command trajectory")
    if not bool(data.get("actuator_deployable", True)):
        raise ValueError(f"actuator policy {policy!r} is not deployable in validation")
    return actuator


def _water_topology_supported(data):
    topology = data.get("water_topology")
    if not topology:
        return True
    return isinstance(topology, dict) and bool(topology.get("supported_single_tank", True))


def _water_row(data, key, index):
    """Return one measured water row without inventing missing channels."""
    if key not in data:
        return None
    values = np.asarray(data[key], float)
    if values.ndim == 0 or index >= len(values):
        return None
    return np.atleast_1d(values[index]).astype(float, copy=False)


def _measured_water_observation(data, index, require_start=False):
    """Return ``(capacity_J_per_K, temperature_C)`` from one measured start row.

    ``water_mass_start`` and ``Tw_start`` are the deployment-time state.  Older
    recorders only have interval-average ``water_mass``/``Tw``; those are an
    explicit diagnostic fallback, never a mixture of start temperature with
    another time's mass.  ``require_start=True`` is the deployment boundary:
    interval-only data and missing start mass are then hard errors.  Multiple
    temperatures require their matching mass vector so independent volumes are
    never averaged as though they were one tank.
    """
    if not _water_topology_supported(data):
        raise ValueError("closed-loop water validation is unavailable for mixed/multi-tank topology")
    start_t = _water_row(data, "Tw_start", index)
    start_m = _water_row(data, "water_mass_start", index)
    interval_t = _water_row(data, "Tw", index)
    interval_m = _water_row(data, "water_mass", index)

    def usable_temperature(row):
        return row is not None and bool(np.isfinite(row).any())

    def usable_mass(row):
        return row is not None and bool(np.isfinite(row).any() and (row[np.isfinite(row)] > 0.0).any())

    if require_start:
        if not usable_temperature(start_t):
            raise ValueError(f"deployment validation requires finite Tw_start at {index}")
        if "water_mass_start" in data or "water_mass" in data:
            if not usable_mass(start_m):
                raise ValueError(f"deployment validation requires finite water_mass_start at {index}")
            temp, mass = start_t, start_m
        else:
            # A fixed-capacity legacy plant has no measured mass channel.  Its
            # scalar start temperature can still be used with that explicit
            # capacity; multiple volumes still require a mass vector below.
            temp, mass = start_t, None
    elif usable_temperature(start_t) and usable_mass(start_m):
        temp, mass = start_t, start_m
    elif usable_temperature(interval_t) and usable_mass(interval_m):
        temp, mass = interval_t, interval_m
    elif usable_temperature(start_t):
        temp, mass = start_t, None
    elif usable_temperature(interval_t):
        temp, mass = interval_t, None
    else:
        raise ValueError(f"closed-loop validation has no finite water state at {index}")

    if mass is None:
        if temp.size != 1:
            raise ValueError(f"closed-loop validation requires matching water mass at {index}")
        if not np.isfinite(temp[0]):
            raise ValueError(f"closed-loop validation has no finite water state at {index}")
        return None, float(temp[0])

    if temp.size == 1 and mass.size >= 1:
        # A single mixed-circuit temperature can legitimately have several
        # physical volumes; their masses still determine total capacity.
        if not np.isfinite(temp[0]) or not np.all(np.isfinite(mass)) or np.any(mass <= 0.0):
            raise ValueError(f"closed-loop validation has invalid water mass at {index}")
        return float(np.sum(mass) * 4186.0), float(temp[0])
    if temp.size != mass.size:
        raise ValueError(f"closed-loop validation has mismatched water temperature/mass at {index}")
    if not np.all(np.isfinite(temp)) or not np.all(np.isfinite(mass)) or np.any(mass <= 0.0):
        raise ValueError(f"closed-loop validation has invalid water state at {index}")
    capacity = float(np.sum(mass) * 4186.0)
    temperature = float(np.sum(temp * mass) / np.sum(mass))
    return capacity, temperature


def _has_measured_water_mass(data, index):
    """Whether a finite positive mass channel exists at this transition."""
    for key in ("water_mass_start", "water_mass"):
        row = _water_row(data, key, index)
        if row is not None:
            finite = row[np.isfinite(row)]
            if finite.size and np.any(finite > 0.0):
                return True
    return False


def _measured_water_state(data, index):
    """Read the mass-weighted water temperature for a closed-loop segment.

    Never reuse a plant's identification-time ``storage_T0`` when the held-out
    measurement is missing: that silently validates a different initial state.
    """
    return _measured_water_observation(data, index)[1]


def _emitter_start_heat(data, index):
    """Return measured emitter heat at the start of transition ``index``.

    ``Qrad[k]`` belongs to the interval ``k -> k+1``.  It is therefore not a
    valid initial state for a segment beginning at ``k``; the previous
    transition (or an explicit start-state channel) is required.
    """
    if "emitter_q_start" in data:
        values = np.asarray(data["emitter_q_start"], float)
        if values.ndim == 1 and values.size == NC:
            row = values
        elif values.ndim >= 1 and index < len(values):
            row = np.asarray(values[index], float).reshape(-1)
        else:
            raise ValueError(f"closed-loop validation has no emitter start state at {index}")
    else:
        if index <= 0:
            raise ValueError(
                "closed-loop validation requires emitter_q_start at segment index 0; "
                "Qrad[0] is a future transition, not a start state")
        row = np.asarray(pad_q(data["Qrad"])[index - 1], float).reshape(-1)
    if row.size < NC or not np.all(np.isfinite(row[:NC])):
        raise ValueError(f"closed-loop validation has invalid emitter start heat at {index}")
    return row[:NC].copy()


def _valve_segment_plant(plant, data, index):
    """Initialize valve dynamics from one measured segment-start row only."""
    cfg = _valve_dynamics(plant)
    if cfg is None:
        return dict(plant)

    def state(keys, label, size):
        for key in keys:
            if key in data:
                value = np.asarray(data[key][index], float).reshape(-1)
                if value.size != size or not np.all(np.isfinite(value)):
                    raise ValueError(f"closed-loop validation has invalid {label} at {index}")
                return value
        raise ValueError(f"closed-loop validation requires {label} ({keys[0]})")

    filter_state = state(("valve_filter_start", "valve_filter_state_start"),
                         "valve filter start state", 2 * NC)
    latch_state = state(("valve_latch_start",), "valve latch start state", NC)
    pump_state = state(("pump_filter_start", "pump_filter_state_start"),
                       "pump filter start state", 2)
    return _valve_plant_with_states(plant, filter_state.reshape(NC, 2),
                                    latch_state.astype(bool), pump_state)


def closed_loop_heat_score(p, plant, data, starts, L=48, storage_c=None,
                           require_measured_start=False):
    """One-step closed-loop RMSE of emitter heat with measured initial states.

    This complements :func:`closed_loop_score_sim`: the latter free-runs the
    room and water for a whole segment, while a receding-horizon controller
    corrects its states at every step.  Here each transition starts from the
    measured room and water state and is judged on the measured emitter heat.
    The same water capacity is used for the prior and candidate plants.
    """
    if plant.get("fcu_pi") is not None or plant.get("coil_target") is not None \
            or plant.get("source_q") is not None:
        return float("nan")
    Qrad = pad_q(data["Qrad"])
    sysd = build_system(p)
    input_keys = ["T_o", "T_att", "S", "I", "Qv", "Iz", "Sh", "Tp", "dH", "Fsol",
                  "hp_avail", "supply_override", *SPLIT_HEAT_KEYS]
    for key in ("T_set_cool", "t_set_cool", "T_set_cool_raw", "t_set_cool_raw"):
        if key in data:
            input_keys.append(key)
    input_keys = [key for key in input_keys if key in data]
    explicit_capacity = float(storage_c) if storage_c is not None else None
    if explicit_capacity is not None and explicit_capacity <= 0.0:
        explicit_capacity = None
    plant_capacity = (float(plant["storage_c"])
                      if plant.get("storage_c") is not None and float(plant["storage_c"]) > 0.0
                      else None)
    valve_mode = _valve_dynamics(plant) is not None
    # An endogenous pump PI owns the circulation flow: never replay the
    # synthetic supply-derived binary (or a measured future flow) here.
    pump_mode = plant.get("pump_pi") is not None
    actuator = None if (valve_mode or pump_mode) else _validation_actuator(data)
    if data.get("actuator_policy") == "internal_pi" and plant.get("fcu_pi") is None:
        raise ValueError("internal-PI validation requires the fitted FCU PI plant")
    errors = []
    for s0 in np.asarray(starts, int):
        for k in range(int(s0), min(int(s0) + int(L), len(data["T_o"]) - 1)):
            inp = {key: data[key][k:k + 1] for key in input_keys}
            for raw, canonical in (("t_set_cool", "T_set_cool"),
                                   ("t_set_cool_raw", "T_set_cool_raw")):
                if raw in data and canonical not in inp:
                    inp[canonical] = inp.pop(raw)
            plant_s = dict(plant)
            if valve_mode:
                # Each one-step transition is its own segment start.  Later
                # commands are still generated by simulate from predicted T.
                plant_s = _valve_segment_plant(plant_s, data, k)
            if pump_mode and actuator is None:
                # Each transition also starts from its measured pump-PI state;
                # a missing integrator measurement fails closed.
                if "pump_integral_start" not in data:
                    raise ValueError("closed-loop heat validation requires pump_integral_start "
                                     "for an endogenous pump PI")
                integral = np.asarray(data["pump_integral_start"][k], float).reshape(-1)
                if integral.size != 1 or not np.isfinite(integral[0]):
                    raise ValueError(f"closed-loop heat validation has invalid pump PI integrator at {k}")
                plant_s["pump_integral0"] = float(integral[0])
                if "pump_setpoint_start" in data:
                    setpoint = np.asarray(data["pump_setpoint_start"][k], float).reshape(-1)
                    if setpoint.size != 1 or not np.isfinite(setpoint[0]):
                        raise ValueError(f"closed-loop heat validation has invalid pump PI setpoint at {k}")
                    plant_s["pump_setpoint0"] = float(setpoint[0])
                    # Build the exogenous setpoint trajectory for this
                    # one-step transition: [start of row k, end of row k].
                    # The end value comes from pump_setpoint_end when the
                    # dataset carries it, otherwise from the next row's start
                    # (or the same start as a ZOH fallback).
                    sp_traj = [float(setpoint[0])]
                    if "pump_setpoint_end" in data:
                        end_sp = np.asarray(data["pump_setpoint_end"][k], float).reshape(-1)
                        if end_sp.size == 1 and np.isfinite(end_sp[0]):
                            sp_traj.append(float(end_sp[0]))
                        elif k + 1 < len(data["pump_setpoint_start"]):
                            next_sp = np.asarray(data["pump_setpoint_start"][k + 1], float).reshape(-1)
                            sp_traj.append(float(next_sp[0]) if next_sp.size == 1 and np.isfinite(next_sp[0])
                                           else float(setpoint[0]))
                        else:
                            sp_traj.append(float(setpoint[0]))
                    elif k + 1 < len(data["pump_setpoint_start"]):
                        next_sp = np.asarray(data["pump_setpoint_start"][k + 1], float).reshape(-1)
                        sp_traj.append(float(next_sp[0]) if next_sp.size == 1 and np.isfinite(next_sp[0])
                                       else float(setpoint[0]))
                    else:
                        sp_traj.append(float(setpoint[0]))
                    inp["pump_setpoint"] = np.array(sp_traj, float)
            if _has_measured_water_mass(data, k) or explicit_capacity is not None or plant_capacity is not None:
                measured_capacity, measured_tw = _measured_water_observation(
                    data, k, require_start=require_measured_start)
                capacity = measured_capacity or explicit_capacity or plant_capacity
                # Initialise every transition from this episode's measured
                # water state; never inherit a stale identification state.
                # Measured mass wins so validation matches run_mpc's FMU anchor.
                plant_s["storage_c"] = float(capacity)
                plant_s["storage_ua"] = float(plant.get("storage_ua", 0.0) or 0.0)
                plant_s["storage_off_ua"] = float(plant.get(
                    "storage_off_ua", np.sum(np.asarray(plant["UA"], float))))
                plant_s["storage_T0"] = measured_tw
            if float(plant_s.get("emitter_tau", 0.0) or 0.0) > 0.0:
                plant_s["emitter_q0"] = _emitter_start_heat(data, k)
            x0 = start_state(data["Tz"], k)
            d0 = np.zeros(NZ)
            if "d0" in data:
                raw_d0 = np.asarray(data["d0"], float)
                if raw_d0.ndim == 0:
                    d0 = np.full(NZ, float(raw_d0))
                elif raw_d0.ndim == 1 and len(raw_d0) == NZ:
                    d0 = raw_d0
                elif raw_d0.shape[0] == len(data["T_o"]):
                    d0 = raw_d0[k]
            res = simulate(sysd, p, plant_s, x0, d0, inp, data["sp"][k:k + 1],
                           data["sup_sp"][k:k + 1],
                           actuator=(actuator[k:k + 1] if actuator is not None else None))
            predicted = pad_q(res["Q"])[0]
            if res.get("Qp") is not None:
                # Controlled emitters are in Q; passive rooms are in Qp.
                predicted[NC:] += np.asarray(res["Qp"], float)[0]
            errors.append(predicted - Qrad[k])
    if not errors:
        return float("nan")
    return float(np.sqrt(np.nanmean(np.asarray(errors, float) ** 2)))


def closed_loop_score_sim(p, plant, data, starts, L=4 * 24,
                          require_measured_start=False):
    """RMSE of emulated-thermostat simulations (the emitter-calibration metric)."""
    sysd = build_system(p)
    errs = []
    valve_mode = _valve_dynamics(plant) is not None
    for s0 in starts:
        sl = slice(s0, s0 + L)
        x0 = start_state(data["Tz"], s0)
        input_keys = ["T_o", "T_att", "S", "I", "Qv", "Iz", "Sh", "Tp", "dH", "Fsol",
                      "hp_avail", "supply_override", *SPLIT_HEAT_KEYS]
        for key in ("T_set_cool", "t_set_cool", "T_set_cool_raw", "t_set_cool_raw"):
            if key in data:
                input_keys.append(key)
        input_keys = [key for key in input_keys if key in data]
        inp = {k: data[k][sl] for k in input_keys}
        for raw, canonical in (("t_set_cool", "T_set_cool"),
                               ("t_set_cool_raw", "T_set_cool_raw")):
            if raw in data and canonical not in inp:
                inp[canonical] = inp.pop(raw)
        # Missing keeps the legacy default; explicit false-like values
        # (including np.bool_(False) and 0) must never select an oracle trace.
        # An endogenous pump PI owns the flow, so no exogenous trajectory is
        # replayed in this mode either.
        actuator = (None if (valve_mode or plant.get("pump_pi") is not None)
                    else _validation_actuator(data))
        if data.get("actuator_policy") == "internal_pi" and plant.get("fcu_pi") is None:
            raise ValueError("internal-PI validation requires the fitted FCU PI plant")
        # Every dynamic state is initialized from this segment's measurement.
        # Never let a missing/NaN measurement silently reuse the plant's first
        # identification state: that biases held-out closed-loop validation.
        plant_s = dict(plant)
        if valve_mode:
            # Only s0 is a measured segment start.  The simulator propagates
            # all later valve/latch/pump states from predicted temperatures.
            plant_s = _valve_segment_plant(plant_s, data, s0)

        def segment_state(key, label):
            if key not in data:
                raise ValueError(f"closed-loop validation requires {label} ({key})")
            value = np.asarray(data[key][s0], float).reshape(-1)
            if value.size != 1 or not np.isfinite(value[0]):
                raise ValueError(f"closed-loop validation has missing/non-finite {label} at {s0}")
            return float(value[0])

        if _has_measured_water_mass(data, s0) or float(plant.get("storage_c", 0.0) or 0.0) > 0.0:
            # Use the same measured mass and mass-weighted temperature as the
            # one-step heat validation and the receding-horizon FMU anchor.
            measured_capacity, measured_tw = _measured_water_observation(
                data, s0, require_start=require_measured_start)
            if measured_capacity is not None:
                plant_s["storage_c"] = measured_capacity
            plant_s["storage_T0"] = measured_tw
        if float(plant.get("emitter_tau", 0.0) or 0.0) > 0.0:
            # Emitter lag is independent of whether a water tank is present.
            # Qrad[s0] describes the future transition and must not initialize
            # the state at the beginning of that same transition.
            plant_s["emitter_q0"] = _emitter_start_heat(data, s0)
        if plant.get("fcu_pi") is not None:
            plant_s["pi_integral0"] = segment_state("pi_integral_start", "heating PI integrator")
            if plant["fcu_pi"].get("cool") is not None:
                plant_s["pi_cool_integral0"] = segment_state("coo_integral_start", "cooling PI integrator")
                mode = segment_state("cooling_mode_start", "cooling hysteresis state")
                plant_s["cooling_mode0"] = bool(mode)
        if plant.get("pump_pi") is not None:
            if "pump_integral_start" in data:
                plant_s["pump_integral0"] = segment_state("pump_integral_start", "pump PI integrator")
            elif actuator is None:
                # Endogenous pump PI prediction: fail closed instead of
                # silently starting the integrator at zero.  Fit paths that
                # supply a measured actuator trajectory keep working unchanged.
                raise ValueError(f"closed-loop validation requires pump PI integrator (pump_integral_start) at {s0}")
            if "pump_setpoint_start" in data:
                plant_s["pump_setpoint0"] = segment_state("pump_setpoint_start", "pump PI setpoint")
                # Build the exogenous setpoint trajectory for this segment of
                # L rows: start values of each row plus the final row's end.
                # Length L+1 so the two-pass end-error estimate has its
                # trajectory endpoint at every step.
                n_data = len(data["pump_setpoint_start"])
                sp_traj = np.empty(L + 1, float)
                for j in range(L):
                    row = s0 + j
                    if row >= n_data:
                        sp_traj[j] = sp_traj[j - 1] if j > 0 else plant_s["pump_setpoint0"]
                        continue
                    val = np.asarray(data["pump_setpoint_start"][row], float).reshape(-1)
                    sp_traj[j] = float(val[0]) if val.size == 1 and np.isfinite(val[0]) else sp_traj[j - 1] if j > 0 else plant_s["pump_setpoint0"]
                # Final end value: pump_setpoint_end of the last row when
                # available, else the next row's start, else repeat the last.
                last_row = s0 + L - 1
                end_val = None
                if "pump_setpoint_end" in data and last_row < len(data["pump_setpoint_end"]):
                    ev = np.asarray(data["pump_setpoint_end"][last_row], float).reshape(-1)
                    if ev.size == 1 and np.isfinite(ev[0]):
                        end_val = float(ev[0])
                if end_val is None and last_row + 1 < n_data:
                    nv = np.asarray(data["pump_setpoint_start"][last_row + 1], float).reshape(-1)
                    if nv.size == 1 and np.isfinite(nv[0]):
                        end_val = float(nv[0])
                sp_traj[L] = end_val if end_val is not None else sp_traj[L - 1]
                inp["pump_setpoint"] = sp_traj
        if _fan_filter_rate(plant) is not None:
            if "fan_filter_start" not in data:
                raise ValueError("closed-loop validation requires fan_filter_start for the FCU fan filter")
            state = np.asarray(data["fan_filter_start"][s0], float).reshape(-1)
            if state.size != 2 or not np.all(np.isfinite(state)):
                raise ValueError(f"closed-loop validation has invalid fan filter state at {s0}")
            plant_s["fan_filter_state0"] = state.copy()
        if "d0" in data:
            raw_d0 = np.asarray(data["d0"], float)
            if raw_d0.ndim == 0:
                d0 = np.full(NZ, float(raw_d0))
            elif raw_d0.ndim == 1 and len(raw_d0) == NZ:
                d0 = raw_d0
            elif raw_d0.shape[0] == len(data["T_o"]):
                d0 = raw_d0[s0]
            else:
                d0 = raw_d0
        elif "d" in data:
            d0 = np.asarray(data["d"], float)[s0]
        else:
            d0 = np.zeros(NZ)
        if d0.ndim == 0:
            d0 = np.full(NZ, float(d0))
        res = simulate(sysd, p, plant_s, x0, d0, inp, data["sp"][sl], data["sup_sp"][sl],
                       actuator=(actuator[sl] if actuator is not None else None))
        errs.append(res["T"][1:, :NZ] - data["Tz"][s0 + 1:s0 + 1 + L])
    E = np.array(errs)
    return float(np.sqrt(np.nanmean(E ** 2))) if len(errs) else float("nan")


# ----------------------------------------------------------------------------- deployment rollout
# Strict candidate-in-the-loop free-run rollout for deployment validation.
# Unlike closed_loop_score_sim / closed_loop_heat_score, which replay measured
# sp/sup/actuator/Qrad trajectories, this rollout generates candidate actions
# from an injected policy (forecast_fn + action_fn + optimise) and never reads
# future measurements as inputs.  Measured sp/sup_sp/actuator_meas/Qrad/Tz
# after the segment start are scoring targets only.

# Exogenous forecast keys that forecast_fn may return.  Measured control
# targets (sp, sup_sp, actuator_meas, Qrad, Tz) are NEVER forecast inputs:
# they are scoring targets only.  The allowlist mirrors the bench run_mpc
# context so a deployment validator can drive the exact production optimiser.
_ROLLOUT_FORECAST_KEYS = frozenset({
    # Exogenous weather
    "T_o", "T_att", "S", "Fsol", "dH",
    # Exogenous schedule / internal gains
    "I", "Qv", "Iz", "Sh", "Tp",
    "S_rad", "S_con", "I_rad", "I_con", "I_lat",
    # Heat-pump availability
    "hp_avail",
    # Cooling setpoint schedules
    "T_set_cool", "t_set_cool", "T_set_cool_raw", "t_set_cool_raw",
    # Baseline policy schedule (the policy's own plan, NOT measured future
    # sp/sup_sp).  These are exogenous schedule inputs for the optimiser.
    "sp_base", "sup_base",
    # Exogenous circulation-pump PI setpoint schedule (the FMU pump controller
    # follows the baseline living-room schedule, independent of MPC overrides).
    # Routed into the simulator inputs, not the optimiser context.
    "pump_setpoint",
    # Price / optimiser context
    "price_eff", "price_gas",
    # Comfort band schedule
    "pref", "lower", "upper", "warm", "comfort_weight", "control_substeps",
    "comfort_guard_all_rows", "tail_comfort_guard_all_rows",
    # Hard control band (bench run_boptest: _control_band_intersection)
    "control_lower", "control_upper",
    # Optional official per-signal scoring view (static map + time bands).
    # Command/guard modes are explicit so official KPI scoring cannot silently
    # turn into an official hard-command policy.
    "score_map", "score_lower", "score_upper",
    "tail_score_lower", "tail_score_upper",
    "official_command", "official_guard",
    # Setpoint cap
    "sp_cap",
    # Optional model dicts and baseline schedules
    "fan", "blind", "co2", "actuator_base", "fan_base", "blind_base",
    # Actuator decision spec (dict: {"base": array, "levels": list})
    "actuator",
    # Supply-derived off/low state threshold
    "actuator_off_supply",
    # Gas / thermal carrier pricing
    "heat_carrier", "gas_eta", "q_loss_w",
    # Terminal comfort guard
    "terminal_comfort_guard",
    # Tail (terminal cost-to-go) context
    "tail_n", "tail_inp",
    "tail_sp", "tail_sup", "tail_price_eff", "tail_price_gas",
    "tail_pref", "tail_lower", "tail_upper", "tail_warm",
    "tail_comfort_weight", "tail_actuator", "tail_fan", "tail_blind",
    "tail_pump_setpoint",
    # Optimiser tuning scalars
    "term_scale", "tau_mass_h",
})

# Keys that belong to the optimiser context (ctx / sp_base / sup_base), not to
# the simulator's input dictionary.  They are filtered out before simulate().
_ROLLOUT_CONTEXT_KEYS = frozenset({
    "sp_base", "sup_base", "pref", "lower", "upper", "warm",
    "price_eff", "price_gas", "comfort_weight", "control_substeps", "fan", "blind", "co2",
    "comfort_guard_all_rows", "tail_comfort_guard_all_rows",
    "actuator_base", "fan_base", "blind_base",
    "control_lower", "control_upper", "sp_cap",
    "score_map", "score_lower", "score_upper",
    "tail_score_lower", "tail_score_upper",
    "official_command", "official_guard",
    "actuator", "actuator_off_supply",
    "heat_carrier", "gas_eta", "q_loss_w",
    "terminal_comfort_guard",
    "tail_n", "tail_inp",
    "tail_sp", "tail_sup", "tail_price_eff", "tail_price_gas",
    "tail_pref", "tail_lower", "tail_upper", "tail_warm",
    "tail_comfort_weight", "tail_actuator", "tail_fan", "tail_blind",
    "tail_pump_setpoint",
    "term_scale", "tau_mass_h",
})

# Measured channels that must NEVER appear as forecast inputs (as arrays).
# Dict specs such as ctx["actuator"] = {"base": ..., "levels": ...} are allowed.
_ROLLOUT_FORBIDDEN_KEYS = frozenset({"sp", "sup_sp", "actuator_meas", "Qrad", "Tz"})


def _rollout_segment_start(p, plant, data, s0):
    """Initialize x0/d0/plant_s from MEASURED state at segment start ``s0`` only.

    This is the deployment boundary: every dynamic state must come from a
    measurement at ``s0``.  Missing required state raises ValueError; interval-
    only water data and mixed/multi-tank topology fail closed.  Identification-
    time plant states are never reused.

    Returns (x0, d0, plant_s).
    """
    s0 = int(s0)
    valve_mode = _valve_dynamics(plant) is not None

    # Room/mass temperatures from the measured segment-start row.
    if "Tz" not in data:
        raise ValueError(f"rollout requires measured Tz at segment start {s0}")
    x0 = start_state(data["Tz"], s0)

    # Disturbance state from measured channels (or zero when unmeasured).
    if "d0" in data:
        raw_d0 = np.asarray(data["d0"], float)
        if raw_d0.ndim == 0:
            d0 = np.full(NZ, float(raw_d0))
        elif raw_d0.ndim == 1 and len(raw_d0) == NZ:
            d0 = raw_d0
        elif raw_d0.shape[0] == len(data["T_o"]):
            d0 = raw_d0[s0]
        else:
            d0 = raw_d0
    elif "d" in data:
        d0 = np.asarray(data["d"], float)[s0]
    else:
        d0 = np.zeros(NZ)
    d0 = np.atleast_1d(np.asarray(d0, float)).reshape(-1)
    if d0.size == 1:
        d0 = np.full(NZ, float(d0[0]))
    if d0.size != NZ:
        raise ValueError(f"rollout disturbance state at {s0} must have {NZ} entries")

    plant_s = dict(plant)
    if "actuator_start" in data:
        raw_actuator = np.asarray(data["actuator_start"], float)
        if raw_actuator.ndim > 0 and s0 < len(raw_actuator):
            value = np.atleast_1d(raw_actuator[s0]).reshape(-1)
            if value.size == 1 and np.isfinite(value[0]):
                # Only the measured segment-start command is state.  Later
                # commands are propagated from candidate simulations.
                plant_s["actuator0"] = float(value[0])

    # For plants without a supply actuator, the measured supply/water
    # temperature is the episode's causal operating point.  Keep it separate
    # from sup_sp (a requested setpoint) and from identification-time state.
    if "t_sup" in data:
        raw_supply = np.asarray(data["t_sup"], float)
        if raw_supply.ndim > 0 and s0 < len(raw_supply):
            value = np.atleast_1d(raw_supply[s0]).reshape(-1)
            finite = value[np.isfinite(value)]
            if finite.size:
                plant_s["supply_T0"] = float(np.mean(finite))

    # Twozone valve/latch/pump states from the measured segment-start row.
    if valve_mode:
        plant_s = _valve_segment_plant(plant_s, data, s0)

    # Water storage: measured start mass + temperature, fail closed.
    if _has_measured_water_mass(data, s0) or float(plant.get("storage_c", 0.0) or 0.0) > 0.0:
        measured_capacity, measured_tw = _measured_water_observation(
            data, s0, require_start=True)
        if measured_capacity is not None:
            plant_s["storage_c"] = measured_capacity
        plant_s["storage_T0"] = measured_tw

    # Emitter lag: the previous transition's delivered heat is the start state.
    if float(plant.get("emitter_tau", 0.0) or 0.0) > 0.0:
        plant_s["emitter_q0"] = _emitter_start_heat(data, s0)

    # FCU PI integrator / cooling-mode start states.
    def _segment_state(key, label):
        if key not in data:
            raise ValueError(f"rollout requires {label} ({key}) at segment start {s0}")
        value = np.asarray(data[key][s0], float).reshape(-1)
        if value.size != 1 or not np.isfinite(value[0]):
            raise ValueError(f"rollout has missing/non-finite {label} at {s0}")
        return float(value[0])

    if plant.get("fcu_pi") is not None:
        plant_s["pi_integral0"] = _segment_state("pi_integral_start", "heating PI integrator")
        if plant["fcu_pi"].get("cool") is not None:
            plant_s["pi_cool_integral0"] = _segment_state(
                "coo_integral_start", "cooling PI integrator")
            mode = _segment_state("cooling_mode_start", "cooling hysteresis state")
            plant_s["cooling_mode0"] = bool(mode)

    # Endogenous circulation-pump PI integrator / setpoint start states.
    if plant.get("pump_pi") is not None:
        if "pump_integral_start" in data:
            plant_s["pump_integral0"] = _segment_state("pump_integral_start", "pump PI integrator")
        else:
            # Endogenous pump PI rollout: fail closed instead of silently
            # starting the integrator at zero.
            raise ValueError(f"rollout requires pump PI integrator (pump_integral_start) at segment start {s0}")
        if "pump_setpoint_start" in data:
            plant_s["pump_setpoint0"] = _segment_state("pump_setpoint_start", "pump PI setpoint")

    # FCU fan filter start state.
    if _fan_filter_rate(plant) is not None:
        if "fan_filter_start" not in data:
            raise ValueError("rollout requires fan_filter_start for the FCU fan filter")
        state = np.asarray(data["fan_filter_start"][s0], float).reshape(-1)
        if state.size != 2 or not np.all(np.isfinite(state)):
            raise ValueError(f"rollout has invalid fan filter state at {s0}")
        plant_s["fan_filter_state0"] = state.copy()

    return x0, d0, plant_s


def _measured_pump_setpoint_pair(data, k):
    """Return the measured start/end pump setpoint for one transition."""
    if "pump_setpoint_start" not in data:
        return None
    start = np.asarray(data["pump_setpoint_start"][k], float).reshape(-1)
    if start.size != 1 or not np.isfinite(start[0]):
        raise ValueError(f"measured pump setpoint is invalid at transition {k}")
    end = None
    if "pump_setpoint_end" in data and k < len(data["pump_setpoint_end"]):
        row = np.asarray(data["pump_setpoint_end"][k], float).reshape(-1)
        if row.size == 1 and np.isfinite(row[0]):
            end = float(row[0])
    if end is None and k + 1 < len(data["pump_setpoint_start"]):
        row = np.asarray(data["pump_setpoint_start"][k + 1], float).reshape(-1)
        if row.size == 1 and np.isfinite(row[0]):
            end = float(row[0])
    return np.array([float(start[0]), float(start[0]) if end is None else end], float)


def _power_for_measurement(res, power_key):
    """Compose predicted power on the same boundary as the measured channel.

    ``Pelec`` includes the separate fan/pump channel, whereas ``Psrc`` is the
    source-only signal.  Do not fold ``Pfan`` into ``P`` itself: planners and
    logging already add it exactly once for the total electric boundary.
    """
    pred = np.asarray(res["P"], float).reshape(-1)
    if power_key == "Pelec":
        pred = pred + np.asarray(res.get("Pfan", 0.0), float).reshape(-1)
    return pred


def measured_action_score(p, plant, data, starts, L=None):
    """Action-matched, teacher-forced closed-loop model errors.

    Unlike :func:`candidate_policy_rollout`, this function does **not** ask a
    policy which actions to apply.  Every transition starts from the measured
    room/water/controller state and replays the measured ``sp``, ``sup_sp`` and
    deployable actuator trajectory.  Consequently ``Tz``, ``Qrad`` and
    ``Pelec``/``Psrc`` are targets for the *same* actions that produced the
    simulation; a candidate policy choosing a different actuator cannot create
    a spurious heat or power residual.

    The water state, emitter lag, valve, PI and fan-filter states are initialized
    at each transition by :func:`_rollout_segment_start`; no identification-time
    state is reused.  ``L`` is the number of transitions per segment start.  If
    it is ``None``, each segment runs to the final measured transition.  Missing
    required states or malformed action channels raise instead of silently
    replaying an oracle or reusing stale state.

    Returns a dict with ``rmse_Tz``, ``rmse_Q`` and ``rmse_P`` plus finite
    sample counts.  Heat is compared per model zone (including passive-zone
    ``Qp``); power uses the first of ``Pelec``/``Psrc`` with finite measurements.
    Missing measurement targets remain NaN and are counted out, while malformed
    actions, excited rows and non-finite predictions raise.
    """
    required = ("T_o", "Tz", "sp", "sup_sp", "Qrad")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"measured-action validation lacks channels: {missing}")
    n_data = len(data["T_o"])
    if n_data < 2:
        raise ValueError("measured-action validation requires at least one transition")
    starts_arr = np.asarray(starts, int).reshape(-1)
    if not len(starts_arr):
        raise ValueError("measured-action validation requires segment starts")
    length = None if L is None else int(L)
    if length is not None and length < 1:
        raise ValueError("measured-action validation L must be positive")

    input_keys = ["T_o", "T_att", "S", "I", "Qv", "Iz", "Sh", "Tp", "dH", "Fsol",
                  "hp_avail", "supply_override", "Qcol", "Qdraw", *SPLIT_HEAT_KEYS]
    for key in ("T_set_cool", "t_set_cool", "T_set_cool_raw", "t_set_cool_raw"):
        input_keys.append(key)
    input_keys = [key for key in input_keys if key in data]
    power_key = None
    for candidate_key in ("Pelec", "Psrc"):
        if candidate_key in data and np.isfinite(np.asarray(data[candidate_key], float)).any():
            power_key = candidate_key
            break
    valve_mode = _valve_dynamics(plant) is not None
    pump_mode = plant.get("pump_pi") is not None
    if data.get("actuator_policy") == "internal_pi" and plant.get("fcu_pi") is None:
        raise ValueError("internal-PI validation requires the fitted FCU PI plant")
    if pump_mode and "pump_setpoint_start" not in data:
        raise ValueError("measured-action validation requires pump_setpoint_start for pump PI")
    actuator = None if (valve_mode or pump_mode) else _validation_actuator(data)
    sysd = build_system(p)
    tz_errors, q_errors, p_errors = [], [], []
    n_transitions = 0

    for s0_raw in starts_arr:
        s0 = int(s0_raw)
        if s0 < 0 or s0 >= n_data - 1:
            raise ValueError(f"measured-action segment start {s0} is outside the data")
        end = n_data - 1 if length is None else min(s0 + length, n_data - 1)
        for k in range(s0, end):
            try:
                n_transitions += 1
                # Excitation/overwrite rows are identification-only.  Never
                # silently replay them as deployment evidence, even when a
                # caller supplied a segment longer than the clean-row filter.
                for mask_key in ("actuator_excited", "overwrite_excited"):
                    if mask_key not in data:
                        continue
                    mask = np.asarray(data[mask_key])
                    if mask.shape != (n_data,):
                        raise ValueError(f"{mask_key} must have one entry per data row")
                    if np.issubdtype(mask.dtype, np.number):
                        values = mask.astype(float)
                        if not np.all(np.isfinite(values)) or not np.all((values == 0) | (values == 1)):
                            raise ValueError(f"{mask_key} contains malformed values")
                    elif not np.issubdtype(mask.dtype, np.bool_):
                        raise ValueError(f"{mask_key} must be boolean or binary numeric")
                    if bool(mask[k]):
                        raise ValueError(f"row {k} is marked {mask_key}")
                sp_row = np.asarray(data["sp"][k], float)
                sup_row = np.asarray(data["sup_sp"][k], float)
                if not np.all(np.isfinite(sp_row)) or not np.all(np.isfinite(sup_row)):
                    raise ValueError("non-finite measured setpoint/supply action")
                if actuator is not None:
                    actuator_row = np.asarray(actuator[k], float)
                    if not np.all(np.isfinite(actuator_row)):
                        raise ValueError("non-finite measured actuator action")
                x0, d0, plant_s = _rollout_segment_start(p, plant, data, k)
                inp = {key: data[key][k:k + 1] for key in input_keys}
                for raw, canonical in (("t_set_cool", "T_set_cool"),
                                       ("t_set_cool_raw", "T_set_cool_raw")):
                    if raw in inp and canonical not in inp:
                        inp[canonical] = inp.pop(raw)
                if pump_mode:
                    pump_sp = _measured_pump_setpoint_pair(data, k)
                    if pump_sp is not None:
                        inp["pump_setpoint"] = pump_sp
                res = simulate(
                    sysd, p, plant_s, x0, d0, inp,
                    data["sp"][k:k + 1], data["sup_sp"][k:k + 1],
                    actuator=(actuator[k:k + 1] if actuator is not None else None))
                pred_t = np.asarray(res["T"], float)[1, :NZ]
                if not np.all(np.isfinite(pred_t)):
                    raise ValueError("simulation returned non-finite zone temperatures")
                meas_t = np.asarray(data["Tz"], float)[k + 1, :NZ]
                tz_errors.append(pred_t - meas_t)

                pred_q = pad_q(np.asarray(res["Q"], float))
                if res.get("Qp") is not None:
                    pred_q[:, NC:] += np.asarray(res["Qp"], float)
                if not np.all(np.isfinite(pred_q)):
                    raise ValueError("simulation returned non-finite emitter heat")
                meas_q = pad_q(np.asarray(data["Qrad"], float))[k]
                q_errors.append(pred_q - meas_q)

                if power_key is not None and res.get("P") is not None:
                    pred_p = _power_for_measurement(res, power_key)
                    if not np.all(np.isfinite(pred_p)):
                        raise ValueError("simulation returned non-finite electric power")
                    meas_p = np.asarray(data[power_key], float).reshape(-1)[k]
                    p_errors.append(pred_p - meas_p)
            except Exception as exc:
                raise ValueError(
                    f"measured-action validation failed at transition {k}: {exc}") from exc

    def _rmse(chunks):
        if not chunks:
            return float("nan"), 0
        values = np.concatenate([np.atleast_1d(np.asarray(chunk, float)) for chunk in chunks])
        finite = np.isfinite(values)
        if not finite.any():
            return float("nan"), 0
        # Predicted values were checked above; only missing measured targets
        # are excluded here.  Never hide a non-finite model/action channel.
        return float(np.sqrt(np.mean(values[finite] ** 2))), int(finite.sum())

    rmse_tz, n_tz = _rmse(tz_errors)
    rmse_q, n_q = _rmse(q_errors)
    rmse_p, n_p = _rmse(p_errors)
    return {"rmse_Tz": rmse_tz, "rmse_Q": rmse_q, "rmse_P": rmse_p,
            "n_Tz": n_tz, "n_Q": n_q, "n_P": n_p,
            "n_transitions": n_transitions}


def _rollout_advance_state(plant, res, x_end, d_end):
    """Advance plant dynamic states from a ``simulate`` result.

    Extracts Tw_end, emitter_q_end, valve/PI/cooling/fan terminal states and
    returns a new plant dict initialized with them.  A missing required dynamic
    end state raises ValueError; stale identification states are never reused.

    Returns (x_end, d_end, plant_next).
    """
    plant_next = dict(plant)
    if "actuator0" in plant and res.get("actuator") is not None \
            and len(np.asarray(res["actuator"]).reshape(-1)):
        # In a strict free-run the next optimizer origin sees the previous
        # candidate action as its current state, not a measured future command.
        plant_next["actuator0"] = float(np.asarray(res["actuator"], float).reshape(-1)[-1])

    # Water storage end temperature.
    if float(plant.get("storage_c", 0.0) or 0.0) > 0.0:
        if res.get("Tw_end") is None:
            raise ValueError("simulation did not return Tw_end for a storage plant")
        plant_next["storage_T0"] = float(res["Tw_end"])

    # Emitter lag end state.
    if float(plant.get("emitter_tau", 0.0) or 0.0) > 0.0:
        if res.get("emitter_q_end") is not None:
            plant_next["emitter_q0"] = np.asarray(res["emitter_q_end"], float).copy()
        elif res.get("Q") is not None and len(res["Q"]):
            plant_next["emitter_q0"] = np.asarray(res["Q"][-1], float).copy()
        else:
            raise ValueError("simulation did not return an emitter end state")

    # FCU PI integrator / cooling-mode end states.
    if plant.get("fcu_pi") is not None:
        if res.get("pi_integral_end") is None:
            raise ValueError("FCU PI simulation did not return pi_integral_end")
        plant_next["pi_integral0"] = float(res["pi_integral_end"])
        if plant["fcu_pi"].get("cool") is not None:
            if res.get("pi_cool_integral_end") is None:
                raise ValueError("two-PI simulation did not return pi_cool_integral_end")
            plant_next["pi_cool_integral0"] = float(res["pi_cool_integral_end"])
            if res.get("cooling_mode_end") is None:
                raise ValueError("two-PI simulation did not return cooling_mode_end")
            plant_next["cooling_mode0"] = bool(res["cooling_mode_end"])

    # Endogenous circulation-pump PI integrator end state.
    if plant.get("pump_pi") is not None and res.get("pump_integral_end") is not None:
        plant_next["pump_integral0"] = float(res["pump_integral_end"])

    # FCU fan filter end state.
    if _fan_filter_rate(plant) is not None:
        if res.get("fan_filter_state_end") is None:
            raise ValueError("FCU simulation did not return fan_filter_state_end")
        state = np.asarray(res["fan_filter_state_end"], float).reshape(-1)
        if state.size != 2 or not np.all(np.isfinite(state)):
            raise ValueError("fan_filter_state_end must contain two finite states")
        plant_next["fan_filter_state0"] = state.copy()

    # Twozone valve/latch/pump end states.
    if _valve_dynamics(plant) is not None:
        state = res.get("valve_state_end") or {}
        filter_state = res.get("valve_filter_state_end")
        if filter_state is None:
            filter_state = state.get("filter")
        latch_state = res.get("valve_latch_end")
        if latch_state is None:
            latch_state = state.get("latch")
        pump_state = res.get("pump_filter_state_end")
        if pump_state is None:
            pump_state = state.get("pump_filter")
        if filter_state is None or latch_state is None or pump_state is None:
            raise ValueError("valve simulation did not return all terminal dynamic states")
        plant_next = _valve_plant_with_states(
            plant_next, np.asarray(filter_state, float).copy(),
            np.asarray(latch_state, bool).copy(),
            np.asarray(pump_state, float).copy())

    return np.asarray(x_end, float).copy(), np.asarray(d_end, float).copy(), plant_next


def _rollout_check_forecast(forecast, horizon_steps, tail_n, k, s0):
    """Validate a forecast_fn result against the allowlist and length requirements.

    Horizon arrays (weather/schedule/price/band) must be at least
    ``horizon_steps`` long; tail arrays must be at least ``tail_n`` long.
    Short forecasts raise (no edge-padding).  Dicts (fan/blind/co2/actuator
    spec/tail_inp) and scalars (tail_n, terminal_comfort_guard, ...) pass
    through unchanged.  Measured target channels (sp/sup_sp/actuator_meas/
    Qrad/Tz) are rejected as arrays.

    Returns the validated forecast dict with arrays truncated to their
    required length (horizon arrays to ``horizon_steps``, tail arrays to
    ``tail_n``).
    """
    if not isinstance(forecast, dict):
        raise ValueError(f"forecast_fn must return a dict at segment {s0} block {k}")
    bad = sorted(set(forecast.keys()) - _ROLLOUT_FORECAST_KEYS)
    if bad:
        raise ValueError(
            f"forecast_fn returned keys outside the exogenous allowlist at "
            f"segment {s0} block {k}: {bad}.  Measured sp/sup_sp/actuator_meas/"
            f"Qrad/Tz are scoring targets, never forecast inputs.")
    # Measured target channels must never appear as arrays.
    for key in _ROLLOUT_FORBIDDEN_KEYS:
        if key in forecast and not isinstance(forecast[key], dict):
            raise ValueError(
                f"forecast_fn returned measured target {key!r} at segment {s0} "
                f"block {k}; measured sp/sup_sp/actuator_meas/Qrad/Tz are "
                f"scoring targets, never forecast inputs")
    # ``actuator`` is a valid ctx key only as a decision-spec dict; a raw
    # array is the measured actuator channel and must be rejected.
    if "actuator" in forecast and not isinstance(forecast["actuator"], dict):
        raise ValueError(
            f"forecast_fn returned measured target 'actuator' as an array at "
            f"segment {s0} block {k}; only a decision-spec dict "
            f"({{'base': ..., 'levels': ...}}) is allowed")
    for key in ("official_command", "official_guard"):
        if key in forecast and not isinstance(forecast[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be a boolean")
    score_band_keys = {"score_lower", "score_upper", "tail_score_lower", "tail_score_upper"}
    if forecast.get("score_map") is None and score_band_keys.intersection(forecast):
        raise ValueError("official score bands require a non-null static score_map")
    out = {}
    for key, val in forecast.items():
        if key == "score_map" and val is None:
            # None consistently means disabled, just as in _comfort_score_view.
            out[key] = None
            continue
        if isinstance(val, dict):
            if key == "tail_inp":
                # Tail input dict: each array must be at least tail_n long.
                checked = {}
                for tk, tv in val.items():
                    arr = np.asarray(tv, float)
                    if arr.ndim == 0:
                        arr = np.full(tail_n, float(arr))
                    if len(arr) < tail_n:
                        raise ValueError(
                            f"tail_inp[{tk!r}] has {len(arr)} steps but {tail_n} "
                            f"are required at segment {s0} block {k}")
                    checked[tk] = arr[:tail_n]
                out[key] = checked
            elif key == "actuator":
                # Actuator decision spec: base must cover the horizon.
                base = np.asarray(val.get("base", []), float).reshape(-1)
                if base.size and len(base) < horizon_steps:
                    raise ValueError(
                        f"actuator base has {len(base)} steps but {horizon_steps} "
                        f"are required at segment {s0} block {k}")
                out[key] = val
            else:
                out[key] = val
            continue
        if isinstance(val, (bool, int, str)) or np.isscalar(val):
            # Scalar context values (tail_n, terminal_comfort_guard,
            # actuator_off_supply, heat_carrier, gas_eta, q_loss_w, ...).
            out[key] = val
            continue
        arr = np.asarray(val, float)
        if arr.ndim == 0:
            out[key] = np.full(horizon_steps, float(arr))
            continue
        # Tail arrays are validated against tail_n; everything else against
        # the horizon length.
        required = tail_n if key.startswith("tail_") else horizon_steps
        if len(arr) < required:
            raise ValueError(
                f"forecast {key!r} has {len(arr)} steps but {required} are required "
                f"at segment {s0} block {k}; short forecasts must not be edge-padded")
        out[key] = arr[:required]
    return out


def _rollout_sim_inputs(forecast, n_steps):
    """Split a validated forecast into simulator inputs truncated to ``n_steps``.

    Optimiser-context keys are filtered out; simulation inputs are truncated
    to the requested number of steps (horizon length for optimise, block
    length for simulate).
    """
    out = {}
    for k, v in forecast.items():
        if k in _ROLLOUT_CONTEXT_KEYS:
            continue
        if isinstance(v, dict):
            continue
        arr = np.asarray(v, float)
        if arr.ndim == 0:
            out[k] = np.full(n_steps, float(arr))
        else:
            out[k] = arr[:n_steps]
    return out


def _rollout_build_ctx(forecast, horizon_steps, tail_n):
    """Build the complete optimise() context dict from validated forecast entries.

    Legacy forecasts retain their established broadcasting behavior.  An
    official per-signal score forecast is stricter about its score grids and
    model indices.  Hard command and guard bands have independent modes:
    ``official_command=False``/``official_guard=False`` explicitly select the
    legacy controlled-zone policy while retaining the official soft KPI score.
    """
    score_map = forecast.get("score_map")
    official = score_map is not None
    score_band_keys = {"score_lower", "score_upper", "tail_score_lower", "tail_score_upper"}
    if not official and score_band_keys.intersection(forecast):
        raise ValueError("official score bands require a non-null static score_map")
    for key in ("official_command", "official_guard"):
        if key in forecast and not isinstance(forecast[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be a boolean")
    if not official and ("official_command" in forecast or "official_guard" in forecast):
        raise ValueError("official command/guard modes require a non-null static score_map")
    command_official = bool(forecast.get("official_command", official))
    guard_official = bool(forecast.get("official_guard", official))
    tail_len = int(forecast.get("tail_n", tail_n or 1))
    if tail_len < 1:
        raise ValueError("tail_n must be positive")

    def _band(key, default, n, *, official_band=False, required=False):
        val = forecast.get(key)
        if val is None:
            if required:
                label = "official scoring" if official_band else "forecast"
                raise ValueError(f"{label} requires explicit {key}")
            return np.full((n, NC), float(default))
        arr = np.asarray(val, float)
        if arr.ndim == 1:
            if official_band and NC > 1:
                raise ValueError(f"official {key} must have explicit (time, NC) columns")
            if NC == 1:
                arr = arr.reshape(-1, 1)
            elif not official_band:
                arr = np.repeat(arr.reshape(-1, 1), NC, axis=1)
            else:
                raise ValueError(f"official {key} must have explicit (time, NC) columns")
        if arr.ndim != 2 or arr.shape[1] != NC or len(arr) < n:
            raise ValueError(f"{key} does not match the {n}x{NC} band grid")
        if official_band and not np.all(np.isfinite(arr)):
            raise ValueError(f"official {key} contains non-finite bands")
        return arr[:n]

    def _vec(key, default, n):
        val = forecast.get(key)
        if val is None:
            return np.full(n, float(default))
        arr = np.asarray(val, float).reshape(-1)
        if arr.size == 1:
            return np.full(n, float(arr[0]))
        if len(arr) < n:
            raise ValueError(f"{key} has {len(arr)} steps but {n} are required")
        return arr[:n]

    def _score_band(key, n):
        if key not in forecast:
            raise ValueError(f"official scoring requires {key}")
        arr = np.asarray(forecast[key], float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[1] != expected_score_columns or len(arr) < n:
            raise ValueError(f"{key} does not match the official score grid")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{key} contains non-finite official bands")
        return arr[:n]

    if official:
        try:
            raw_indices = np.asarray(score_map["model_zone_indices"], float)
        except (KeyError, TypeError) as exc:
            raise ValueError("score_map lacks model_zone_indices") from exc
        if (raw_indices.ndim != 1 or not len(raw_indices)
                or not np.all(np.isfinite(raw_indices))
                or not np.all(raw_indices == np.floor(raw_indices))):
            raise ValueError("score_map model_zone_indices must be finite integral indices")
        indices = raw_indices.astype(int)
        if np.any(indices < 0) or np.any(indices >= NZ):
            raise ValueError("score_map model_zone_indices must address room zones, not mass nodes")
        expected_score_columns = len(indices)
        try:
            control_substeps_float = float(forecast.get("control_substeps", 1))
        except (TypeError, ValueError) as exc:
            raise ValueError("control_substeps must be a positive integer") from exc
        if (not math.isfinite(control_substeps_float) or control_substeps_float < 1
                or control_substeps_float != math.floor(control_substeps_float)):
            raise ValueError("control_substeps must be a positive integer")
        control_substeps = int(control_substeps_float)

        def _require_weight_grid(key, n):
            if key not in forecast:
                raise ValueError(f"block-aggregated official forecast requires {key}")
            arr = np.asarray(forecast[key], float)
            if (arr.ndim != 1 or len(arr) < n or not np.all(np.isfinite(arr))
                    or np.any(arr < 0.0)):
                raise ValueError(f"{key} must be a finite non-negative endpoint weight vector")

        if control_substeps > 1:
            _require_weight_grid("comfort_weight", horizon_steps)
            _require_weight_grid("tail_comfort_weight", tail_len)

    ctx = {
        "pref": _band("pref", 21.0, horizon_steps,
                      official_band=command_official, required=official),
        "lower": _band("lower", 18.0, horizon_steps,
                       official_band=guard_official, required=official),
        "upper": _band("upper", 24.0, horizon_steps,
                       official_band=guard_official, required=official),
        "price_eff": _vec("price_eff", 0.0, horizon_steps),
    }
    # Hard control band (bench: _control_band_intersection).  In the split
    # mode these remain legacy controlled-zone bands, never official KPI bands.
    # Every official-score forecast must provide its command/guard inputs;
    # missing bands are errors, never silent defaults.
    for key in ("control_lower", "control_upper"):
        if key in forecast or official:
            ctx[key] = _band(key, 0.0, horizon_steps,
                             official_band=command_official, required=official)
    if official:
        ctx["score_map"] = score_map
        ctx["official_command"] = command_official
        ctx["official_guard"] = guard_official
        for key in ("score_lower", "score_upper"):
            ctx[key] = _score_band(key, horizon_steps)
        for key in ("tail_score_lower", "tail_score_upper"):
            ctx[key] = _score_band(key, tail_len)
    # Optional horizon arrays.
    for key in ("warm", "comfort_weight", "sp_cap", "price_gas"):
        if key in forecast:
            ctx[key] = (_band(key, 24.0, horizon_steps, official_band=command_official)
                        if key == "warm" else _vec(key, 0.0, horizon_steps))
    # Scalars and model dicts.
    for key in ("fan", "blind", "co2", "actuator", "heat_carrier"):
        if key in forecast:
            ctx[key] = forecast[key]
    for key in ("actuator_off_supply", "gas_eta", "q_loss_w", "control_substeps",
                "comfort_guard_all_rows", "tail_comfort_guard_all_rows",
                "terminal_comfort_guard", "term_scale", "tau_mass_h"):
        if key in forecast:
            ctx[key] = forecast[key]
    # Tail context (terminal cost-to-go).
    ctx["tail_n"] = tail_len
    if "tail_inp" in forecast:
        ctx["tail_inp"] = forecast["tail_inp"]
    if "tail_pump_setpoint" in forecast:
        # Route the exogenous pump-PI tail setpoint into the tail simulator
        # inputs (the bench may also provide it explicitly in tail_inp).
        tail_inp = dict(ctx.get("tail_inp") or {})
        tail_inp.setdefault("pump_setpoint", _vec("tail_pump_setpoint", 0.0, tail_len))
        ctx["tail_inp"] = tail_inp
    for key in ("tail_sup", "tail_price_eff", "tail_price_gas",
                "tail_comfort_weight", "tail_actuator", "tail_fan", "tail_blind"):
        if key in forecast:
            ctx[key] = _vec(key, 0.0, tail_len)
    for key in ("tail_sp", "tail_pref", "tail_lower", "tail_upper", "tail_warm"):
        if key in forecast or (official and key in {"tail_pref", "tail_lower", "tail_upper"}):
            required = official and key in {"tail_pref", "tail_lower", "tail_upper"}
            band_official = (guard_official if key in {"tail_lower", "tail_upper"}
                             else command_official)
            ctx[key] = _band(key, 0.0, tail_len, official_band=band_official,
                             required=required)
    return ctx


# Module-global rollout chain context, inherited by forked pool workers.
# Closures such as forecast_fn/action_fn are not picklable, so the context
# reaches the workers by fork inheritance rather than by task pickling.
_ROLLOUT_CHAIN_KWARGS = None


def _rollout_chain_worker(args):
    """Pool worker: run one segment chain from the inherited context."""
    s0, seg_end = args
    kwargs = _ROLLOUT_CHAIN_KWARGS
    if kwargs is None:
        raise RuntimeError("rollout chain context was not inherited by the worker")
    return _rollout_segment_chain(s0=s0, seg_end=seg_end, **kwargs)


def _rollout_chains_parallel(pairs, chain_kwargs, max_workers=None):
    """Run independent segment chains in a fork-based process pool.

    Returns the per-chain results in ``pairs`` order (``Pool.map``
    preserves order), or ``None`` when process-based parallelism is
    unavailable or unsafe -- the caller then falls back to sequential
    execution, which is bit-identical.  Only the independent chains are
    parallelised; blocks within a chain stay sequential.
    """
    n = len(pairs)
    if n < 2:
        return None
    import multiprocessing as mp
    import os
    import threading
    try:
        cpus = os.cpu_count() or 1
    except Exception:
        cpus = 1
    workers = min(n, cpus)
    if max_workers is not None:
        workers = min(workers, max(1, int(max_workers)))
    if workers < 2:
        return None
    # Forking a multi-threaded process can deadlock the child; stay
    # sequential in that case.
    if threading.active_count() != 1:
        return None
    try:
        ctx = mp.get_context("fork")
    except (ValueError, AttributeError):
        return None  # platform without fork
    global _ROLLOUT_CHAIN_KWARGS
    _ROLLOUT_CHAIN_KWARGS = chain_kwargs
    try:
        with ctx.Pool(processes=workers) as pool:
            return pool.map(_rollout_chain_worker, pairs)
    finally:
        _ROLLOUT_CHAIN_KWARGS = None


def _rollout_segment_chain(p, plant, data, s0, seg_end, time_grid, sysd,
                           forecast_fn, action_fn, optimise_fn, simulate_fn,
                           block_h, action_len, horizon, tail, tau_d, weights,
                           optimise_options, measured_band, band_fn, apply_all):
    """Run one independent segment chain of :func:`candidate_policy_rollout`.

    Extracted from the starts loop so that independent segment starts can
    run in separate processes.  Blocks within a chain stay strictly
    sequential.  Returns the per-chain partial results; the caller merges
    them in start order, which reproduces sequential execution exactly.
    """
    records = []
    tz_errors = []
    q_errors = []
    p_errors = []
    valid = True
    validity_reasons = []
    # --- Segment start: measured state only ---
    try:
        x, d, plant_cur = _rollout_segment_start(p, plant, data, s0)
    except Exception as exc:
        validity_reasons.append(f"segment {s0}: start initialization failed: {exc}")
        return {"records": records, "tz_errors": tz_errors,
                "q_errors": q_errors, "p_errors": p_errors, "valid": False,
                "validity_reasons": validity_reasons}

    init = None
    k = s0
    # Causal measured-band history is episode-local.  last_plan always
    # denotes the most recent optimisation, so a plan superseded by a
    # shorter control interval can never be mistaken for a 1 h prediction.
    last_plan = None
    squared_errors = []
    band_rmse = None
    while k < seg_end:
        origin_time = float(time_grid[k])
        if measured_band and last_plan is not None:
            lead = origin_time - float(last_plan["time"])
            if abs(lead - 3600.0) <= 1.0e-6:
                # The current measurement is available at this origin.
                # Only the exact one-hour-old, still-active plan is
                # eligible; use its timestamp to find the endpoint row.
                row_float = lead / DT
                row = int(round(row_float))
                if abs(row_float - row) > 1.0e-6 or row < 1:
                    raise ValueError("one-hour safe-band lead is not on the model grid")
                predicted = np.asarray(last_plan["T"], float)
                measured = np.asarray(data["Tz"][k], float).reshape(-1)
                if predicted.ndim != 2 or len(predicted) <= row:
                    raise ValueError("one-hour safe-band plan lacks its endpoint row")
                if predicted.shape[1] < NZ:
                    raise ValueError("one-hour safe-band plan lacks every model zone")
                score_map = last_plan.get("score_map")
                if score_map is not None:
                    raw_error_indices = np.asarray(score_map["error_zone_indices"], float)
                    if (raw_error_indices.ndim != 1 or not len(raw_error_indices)
                            or not np.all(np.isfinite(raw_error_indices))
                            or not np.all(raw_error_indices == np.floor(raw_error_indices))):
                        raise ValueError("safe-band error_zone_indices must be finite integral indices")
                    error_indices = raw_error_indices.astype(int)
                    if (np.any(error_indices < 0)
                            or np.any(error_indices >= NZ) or np.any(error_indices >= len(measured))):
                        raise ValueError("safe-band score map has invalid measured zone indices")
                    predicted_value = predicted[row, error_indices]
                    measured_value = measured[error_indices]
                elif apply_all:
                    predicted_value = np.asarray(
                        [np.mean(predicted[row, :NZ])], float)
                    measured_value = np.asarray([np.mean(measured)], float)
                else:
                    predicted_value = predicted[row, :NC]
                    measured_value = measured[:NC]
                if predicted_value.size != measured_value.size:
                    raise ValueError("safe-band measured and predicted zone dimensions differ")
                with np.errstate(invalid="ignore"):
                    squared_errors.append((measured_value - predicted_value) ** 2)
                # Keep the trailing window bounded without using future rows.
                squared_errors = squared_errors[-48:]
        # n_block is the ACTION HOLD length, limited by the remaining
        # scoring segment.  The optimizer block (bl) and horizon are
        # independent and always use the full values.
        n_block = min(action_len, seg_end - k)
        state = {"x": x, "d": d, "plant": plant_cur, "k": k, "s0": s0,
                 "n_block": n_block}

        # --- (a) Exogenous forecast (full horizon + tail) ---
        try:
            raw_forecast = forecast_fn(k, state, init)
            # Determine tail_n from the forecast or the explicit parameter.
            fc_tail_n = int(raw_forecast.get("tail_n", tail)) if isinstance(raw_forecast, dict) else tail
            forecast = _rollout_check_forecast(
                raw_forecast, horizon, fc_tail_n, k, s0)
        except Exception as exc:
            valid = False
            validity_reasons.append(f"segment {s0} block {k}: forecast failed: {exc}")
            break

        # Split: horizon inputs for optimise, block inputs for simulate.
        horizon_inp = _rollout_sim_inputs(forecast, horizon)
        block_inp = _rollout_sim_inputs(forecast, n_block)

        # --- (b) Optimise candidate plan over the FULL horizon ---
        try:
            sp_base = forecast.get("sp_base")
            if sp_base is None:
                sp_base = np.full((horizon, NC), 21.0)
            sp_base = _setpoint_matrix(sp_base, horizon)
            sup_base = forecast.get("sup_base")
            if sup_base is None:
                sup_base = np.full(horizon, 40.0)
            sup_base = np.asarray(sup_base, float).reshape(-1)
            if sup_base.size == 1:
                sup_base = np.full(horizon, float(sup_base[0]))
            if sup_base.size < horizon:
                raise ValueError(f"sup_base too short at segment {s0} block {k}")

            fc_tail_n = int(forecast.get("tail_n", tail)) if forecast.get("tail_n") is not None else tail
            ctx = _rollout_build_ctx(forecast, horizon, fc_tail_n)
            if (forecast.get("score_map") is not None
                    and not forecast.get("official_command", True)):
                # The action extractor receives the raw forecast, not ctx.
                # Normalize legacy 1-D command bands in split mode as well,
                # otherwise fallback clipping can broadcast on the wrong axis.
                for key in ("lower", "upper", "control_lower", "control_upper",
                            "tail_lower", "tail_upper"):
                    if key in ctx:
                        forecast[key] = ctx[key]
            if measured_band:
                band_rmse = band_fn(ctx, np.asarray(squared_errors, float))
                # The action extractor receives the forecast rather than
                # ctx.  Copy the adjusted bands back so fallback command
                # clipping cannot silently use the static band.
                for key in ("lower", "control_lower", "tail_lower",
                            "score_lower", "tail_score_lower"):
                    if key in ctx and key in forecast:
                        forecast[key] = ctx[key]
            opt_kwargs = dict(optimise_options or {})
            reserved = {"block_h", "weights", "init", "tau_d"}.intersection(opt_kwargs)
            if reserved:
                raise ValueError(
                    f"optimise_options must not override rollout-controlled arguments: "
                    f"{sorted(reserved)}")
            opt_kwargs.update(block_h=block_h, weights=weights, init=init, tau_d=tau_d)
            opt = optimise_fn(
                sysd, p, plant_cur, x, d, horizon_inp,
                sp_base, sup_base, ctx, **opt_kwargs)
            if measured_band:
                last_plan = {"origin": k, "time": origin_time,
                             "T": np.array(opt["res"]["T"], copy=True),
                             "score_map": ctx.get("score_map")}
        except Exception as exc:
            valid = False
            validity_reasons.append(f"segment {s0} block {k}: optimise failed: {exc}")
            break

        # --- (c) Extract the first action to hold for the block ---
        try:
            action = action_fn(opt, forecast, state)
            if not isinstance(action, dict):
                raise ValueError("action_fn must return a dict")
            if "sp" not in action or "sup" not in action:
                raise ValueError("action_fn must return 'sp' and 'sup'")
            a_sp = _setpoint_matrix(action["sp"], n_block)
            a_sup = np.asarray(action["sup"], float).reshape(-1)
            if a_sup.size == 1:
                a_sup = np.full(n_block, float(a_sup[0]))
            elif a_sup.size >= n_block:
                a_sup = a_sup[:n_block]
            else:
                raise ValueError(f"action sup too short at segment {s0} block {k}")
            a_act = action.get("actuator")
            if a_act is not None:
                a_act = np.asarray(a_act, float).reshape(-1)
                if a_act.size == 1:
                    a_act = np.full(n_block, float(a_act[0]))
                elif a_act.size >= n_block:
                    a_act = a_act[:n_block]
                else:
                    raise ValueError(f"action actuator too short at segment {s0} block {k}")
        except Exception as exc:
            valid = False
            validity_reasons.append(f"segment {s0} block {k}: action_fn failed: {exc}")
            break

        # --- (d) Simulate ONLY the first block with the held action ---
        try:
            res = simulate_fn(
                sysd, p, plant_cur, x, d, block_inp,
                a_sp, a_sup, tau_d=tau_d,
                actuator=a_act)
        except Exception as exc:
            valid = False
            validity_reasons.append(f"segment {s0} block {k}: simulate failed: {exc}")
            break

        # --- (e) Score against measured targets ONLY ---
        pred_tz = np.asarray(res["T"], float)[1:, :NZ]
        meas_tz = np.asarray(data["Tz"], float)[k + 1:k + 1 + n_block]
        n_score = min(len(pred_tz), len(meas_tz))
        if n_score > 0:
            tz_errors.append(pred_tz[:n_score] - meas_tz[:n_score])
        pred_q = None
        meas_q = None
        if "Qrad" in data and res.get("Q") is not None:
            pred_q = pad_q(np.asarray(res["Q"], float))
            meas_q = pad_q(np.asarray(data["Qrad"], float))[k:k + n_block]
            n_q = min(len(pred_q), len(meas_q))
            if n_q > 0:
                q_errors.append(pred_q[:n_q] - meas_q[:n_q])
        # Electric power axis: predicted P from simulate() against the
        # measured total interval electric Pelec (p_hp+p_pump+p_ele).
        # Fall back to Psrc only when Pelec is entirely missing from the
        # dataset.  NaN-safe: rows with missing measurements are skipped.
        pred_p = None
        meas_p = None
        power_key = "Pelec" if "Pelec" in data else ("Psrc" if "Psrc" in data else None)
        if res.get("P") is not None:
            pred_p = _power_for_measurement(res, power_key)
            if power_key is not None:
                meas_p = np.asarray(data[power_key], float).reshape(-1)[k:k + n_block]
            if meas_p is not None:
                n_p = min(len(pred_p), len(meas_p))
                if n_p > 0:
                    diff = pred_p[:n_p] - meas_p[:n_p]
                    finite = np.isfinite(diff)
                    if np.any(finite):
                        p_errors.append(diff[finite])

        for j in range(n_block):
            records.append({
                "segment": s0,
                "step": k + j,
                "pred_Tz": pred_tz[j].copy() if j < len(pred_tz) else None,
                "meas_Tz": meas_tz[j].copy() if j < len(meas_tz) else None,
                "pred_Q": pred_q[j].copy() if pred_q is not None and j < len(pred_q) else None,
                "meas_Q": meas_q[j].copy() if meas_q is not None and j < len(meas_q) else None,
                "action_sp": a_sp[j].copy() if j < len(a_sp) else None,
                "action_sup": float(a_sup[j]) if j < len(a_sup) else None,
                "action_actuator": (float(a_act[j])
                                    if a_act is not None and j < len(a_act) else None),
                **({"safe_band_rmse": band_rmse} if measured_band else {}),
            })

        # --- (f) Propagate predicted state ---
        try:
            x_end = np.asarray(res["T"], float)[-1]
            d_end = d * math.exp(-n_block * DT / tau_d)
            x, d, plant_cur = _rollout_advance_state(plant_cur, res, x_end, d_end)
        except Exception as exc:
            valid = False
            validity_reasons.append(f"segment {s0} block {k}: state propagation failed: {exc}")
            break

        # --- (g) Pass decisions to the next forecast_fn call ---
        init = opt.get("decisions")
        k += n_block
    return {"records": records, "tz_errors": tz_errors,
            "q_errors": q_errors, "p_errors": p_errors, "valid": valid,
            "validity_reasons": validity_reasons}


def candidate_policy_rollout(p, plant, data, starts, forecast_fn, action_fn,
                             block_h=2, action_steps=None, horizon_steps=None,
                             tail_steps=None, segment_len=None, tau_d=6 * 3600.0,
                             weights=None, optimise_fn=None, simulate_fn=None,
                             optimise_options=None, measured_band=False,
                             band_fn=None, apply_all=False, max_workers=None):
    """Strict candidate-in-the-loop free-run rollout for deployment validation.

    For each held-out segment start ``s0``:

    1. Initialize ``x0``/``d0``/``plant_s`` from MEASURED state at ``s0`` only
       (:func:`_rollout_segment_start`).  Missing required state raises.
    2. For each action hold of ``action_steps`` model steps:
       a. Call ``forecast_fn(k, state, init)`` for exogenous weather/schedule/
          price inputs ONLY.  ``init`` is ``opt['decisions']`` from the previous
          block's optimise call (None for the first block).  Future measured
          sp/sup_sp/actuator_meas/Qrad are NEVER forecast inputs.
          The forecast must cover the full MPC horizon (``horizon_steps``)
          plus any tail (``tail_steps`` / ``tail_n``).
       b. Call ``optimise`` with the FULL horizon inputs and optimizer
          ``block_h`` planning block to produce a candidate plan ``opt``.
       c. Call ``action_fn(opt, forecast, state)`` to extract the first action
          to hold for ``action_steps`` model steps.  ``state['n_block']`` is
          the action hold length.
       d. Call ``simulate`` for ONLY the action hold with the held action.
       e. Score predictions against measured targets (Tz, Qrad) ONLY.
       f. Propagate the predicted state via :func:`_rollout_advance_state`.
       g. Pass ``init=opt['decisions']`` to the next call and advance the
          origin by ``action_steps``.

    ``block_h`` is used ONLY for optimizer planning (the ``block_h`` argument
    passed to ``optimise``) and horizon validation.  ``action_steps`` is used
    for the simulated action hold (``n_block``), scoring, state propagation
    and the next origin.  This mirrors bench ``run_mpc``: it optimizes with
    ``block_h=max(2, ceil(control_substeps/4))`` but applies the first row(s)
    for ``control_substeps`` 900 s rows.

    Never calls ``_validation_actuator`` or ``advance_bench_estimator``.
    Optimizer/forecast/state failures mark the rollout invalid; there is no
    silent fallback to measured replay.  Segment/forecast boundaries are
    explicit and fail closed: a segment_len exceeding the data, a forecast
    shorter than the horizon, or a missing start state raises instead of
    silently shortening or edge-padding.

    Args:
        p: Building parameters.
        plant: Plant parameters (the exact (p, plant) pair under test).
        data: Held-out measured dataset.  ``Tz`` is read only at segment starts
            (for initialization) and for scoring; ``Qrad`` only for scoring.
            ``sp``/``sup_sp``/``actuator_meas``/``actuator`` are never read.
        starts: Segment start indices.
        forecast_fn: ``forecast_fn(k, state, init) -> dict`` of exogenous
            inputs for the MPC horizon starting at absolute step ``k``.
            Horizon arrays must have at least ``horizon_steps`` rows; tail
            arrays must have at least ``tail_n`` rows.  ``state`` is a dict
            with ``x``/``d``/``plant``/``k``/``s0``; ``init`` is the previous
            optimise decisions (None for the first block).
        action_fn: ``action_fn(opt, forecast, state) -> dict`` returning the
            first action to hold for the block, with keys ``sp`` (block, NC),
            ``sup`` (block,), and optionally ``actuator``.
        block_h: Optimizer planning block length in hours (default 2).  Used
            only for the ``optimise`` call and horizon validation.
        action_steps: Action hold length in model steps (default:
            ``block_h * STEPS_PER_H`` for backwards compatibility).  Used for
            ``n_block``, simulate, scoring, state propagation and the next
            origin.  Mirrors run_mpc: it optimizes with ``block_h`` but
            applies the first row(s) for ``control_substeps`` 900 s rows.
        horizon_steps: MPC horizon in model steps.  Defaults to the optimizer
            block length (no separate horizon).  Must be >= the optimizer
            block length; otherwise raises.  The forecast must always provide
            the full horizon, even when the scoring segment is shorter.
        tail_steps: Tail length in model steps for the terminal cost-to-go.
            Defaults to 0 (no explicit tail; optimise uses its own default).
        segment_len: Scoring steps per segment (default: to the end of the
            data).  It may be shorter than the MPC horizon: the full horizon
            is still required from forecast_fn and is never shortened.
        tau_d: Disturbance fade-out time constant (s).
        weights: Optimiser weights (default: DEFAULT_WEIGHTS).
        optimise_fn: Injectable optimiser (default: module ``optimise``).
        simulate_fn: Injectable simulator (default: module ``simulate``).
        optimise_options: Additional keyword arguments for the optimiser, such as
            the deployment ``sup_limits`` and case-independent fan-only options.
            These must match the production policy; the rollout does not silently
            fall back to the optimiser's generic defaults.
        measured_band: Enable the production measured safe-band feedback in a
            causal closed-loop mode.  At each optimisation origin, only the
            latest plan made exactly one hour earlier may be scored against the
            measurement at that origin.  The endpoint row is derived from the
            timestamp grid.  Superseded plans and other control-step sizes never
            contribute an error sample.  The
            building state itself remains predicted; this flag changes only the
            causal comfort-band feedback, not the free-run state propagation.
        band_fn: Callable ``band_fn(ctx, squared_errors)`` applying the measured
            band to a complete rollout context.  Required when measured_band is
            true.  Adjusted horizon/control/tail bands are also returned to the
            action function so command clipping uses the same bands.
        apply_all: Interpret the measured zone vector as one lumped mean when
            computing safe-band errors, matching the bench's lumped recorder.
        max_workers: Maximum number of segment chains to run in parallel
            (fork-based process pool).  None (default) picks min(len(starts),
            cpu count) when safe; 1 forces sequential execution.  Chains are
            independent (each starts from measured data) and results are
            merged in start order, so parallel and sequential execution
            produce identical output.  Blocks within a chain stay sequential.

    Returns:
        dict with keys:
          - ``records``: list of per-step dicts with predictions, measurements,
            and applied actions (first block only)
          - ``errors``: dict with aggregate ``rmse_Tz``, ``rmse_Q`` and
            ``rmse_P`` (NaN when unavailable)
          - ``valid``: bool, False when any optimizer/forecast/state step failed
          - ``validity_reasons``: list of failure descriptions
    """
    optimise_fn = optimise if optimise_fn is None else optimise_fn
    simulate_fn = simulate if simulate_fn is None else simulate_fn
    if measured_band and band_fn is None:
        raise ValueError("measured_band requires an explicit causal band_fn")
    sysd = build_system(p)
    bl = int(round(float(block_h) * STEPS_PER_H))
    if bl < 1:
        raise ValueError("block_h must cover at least one model step")
    # Action hold length: defaults to the optimizer block length (backwards
    # compatible).  This is independent of block_h, matching run_mpc where the
    # optimizer block and the applied control interval can differ.
    action_len = bl if action_steps is None else int(action_steps)
    if action_len < 1:
        raise ValueError("action_steps must cover at least one model step")
    # Explicit horizon: defaults to the block length (backwards compatible).
    horizon = bl if horizon_steps is None else int(horizon_steps)
    if horizon < bl:
        raise ValueError(
            f"horizon_steps ({horizon}) must be >= the control block length ({bl})")
    tail = 0 if tail_steps is None else int(tail_steps)
    if tail < 0:
        raise ValueError("tail_steps must be non-negative")
    n_data = len(data["T_o"])
    if "time" in data:
        time_grid = np.asarray(data["time"], float).reshape(-1)
        if len(time_grid) != n_data:
            raise ValueError("measured time grid must match the identification rows")
    else:
        # Legacy synthetic datasets have no timestamps; their row grid is the
        # documented 900 s model grid.
        time_grid = np.arange(n_data, dtype=float) * DT

    def seg_end_for(s0):
        if segment_len is None:
            return n_data - 1
        seg_end = s0 + int(segment_len)
        if seg_end > n_data - 1:
            raise ValueError(
                f"segment_len ({segment_len}) at start {s0} exceeds the "
                f"available data ({n_data - 1 - s0} steps remaining); "
                f"refusing to silently shorten the segment")
        return seg_end

    chain_kwargs = dict(
        p=p, plant=plant, data=data, time_grid=time_grid, sysd=sysd,
        forecast_fn=forecast_fn, action_fn=action_fn,
        optimise_fn=optimise_fn, simulate_fn=simulate_fn,
        block_h=block_h, action_len=action_len, horizon=horizon, tail=tail,
        tau_d=tau_d, weights=weights, optimise_options=optimise_options,
        measured_band=measured_band, band_fn=band_fn, apply_all=apply_all)

    chain_results = None
    starts_arr = np.asarray(starts, int)
    if max_workers != 1 and len(starts_arr) > 1:
        try:
            pairs = [(int(s0_raw), seg_end_for(int(s0_raw)))
                     for s0_raw in starts_arr]
            chain_results = _rollout_chains_parallel(pairs, chain_kwargs,
                                                     max_workers)
        except Exception:
            # Any parallel-path failure (including a segment_len boundary
            # error) falls back to the sequential path, which reproduces
            # the original execution order exactly.
            chain_results = None
    if chain_results is None:
        # Sequential path: identical ordering to the original loop.
        chain_results = [
            _rollout_segment_chain(s0=int(s0_raw),
                                   seg_end=seg_end_for(int(s0_raw)),
                                   **chain_kwargs)
            for s0_raw in starts_arr]

    # Merge the per-chain partial results in start order; this reproduces
    # the sequential accumulation exactly (records/errors/reasons in
    # order, valid = AND over chains).
    records = []
    tz_errors = []
    q_errors = []
    p_errors = []
    valid = True
    validity_reasons = []
    for r in chain_results:
        records.extend(r["records"])
        tz_errors.extend(r["tz_errors"])
        q_errors.extend(r["q_errors"])
        p_errors.extend(r["p_errors"])
        valid = valid and r["valid"]
        validity_reasons.extend(r["validity_reasons"])

    # --- Aggregate errors ---
    errors = {"rmse_Tz": float("nan"), "rmse_Q": float("nan"), "rmse_P": float("nan")}
    if tz_errors:
        E = np.concatenate([np.atleast_2d(e) for e in tz_errors], axis=0)
        errors["rmse_Tz"] = float(np.sqrt(np.nanmean(E ** 2)))
    if q_errors:
        E = np.concatenate([np.atleast_2d(e) for e in q_errors], axis=0)
        errors["rmse_Q"] = float(np.sqrt(np.nanmean(E ** 2)))
    if p_errors:
        E = np.concatenate([np.atleast_1d(e) for e in p_errors], axis=0)
        errors["rmse_P"] = float(np.sqrt(np.nanmean(E ** 2)))

    return {
        "records": records,
        "errors": errors,
        "valid": valid,
        "validity_reasons": validity_reasons,
    }


def closed_loop_score(p, plant, data, starts, L=4 * 24):
    """Kalman closed-loop RMSE on held-out 15-minute transitions.

    Each segment starts with the production estimator.  For every transition we
    compare the prediction *before* the measurement update with the measured
    zone temperatures, then update the estimator with the measured heat inputs.
    This is the closed-loop quantity used for fit acceptance; the old emulated
    thermostat metric remains available as ``closed_loop_score_sim`` for emitter
    calibration.
    """
    Qrad = pad_q(data["Qrad"])
    errs = []
    for s0 in starts:
        est = Estimator(p)
        est.init(np.asarray(data["Tz"][s0, :NZ], float))
        for k in range(L):
            idx = s0 + k
            tm = est.T[:NZ]
            split = {key: np.array([data[key][idx]]) for key in SPLIT_HEAT_KEYS if key in data}
            direct, mass, hv = zone_heat_inputs_split(
                p, np.array([data["S"][idx]]), np.array([data["I"][idx]]),
                np.array([data["Qv"][idx]]), tm,
                Iz=(np.asarray(data["Iz"])[idx] if data.get("Iz") is not None else None),
                Sh=(np.array([data["Sh"][idx]]) if data.get("Sh") is not None else None),
                Tp=(np.array([data["Tp"][idx]]) if data.get("Tp") is not None else None), **split)
            direct = np.asarray(direct, float).ravel()[:NZ]
            mass = np.asarray(mass, float).ravel()[:NZ]
            vent = np.asarray(hv, float).ravel()[:NZ] * (float(data["T_o"][idx]) - tm)
            y = np.asarray(data["Tz"][idx + 1, :NZ], float)
            est.step(float(data["T_o"][idx]), float(data["T_att"][idx]), direct + vent, y,
                     Qrad[idx], mass)
            pred = est.T_predict[:NZ]
            errs.append(pred - y)
    E = np.asarray(errs, float)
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
        return closed_loop_score_sim(p, pl, data, starts, L) ** 2 + 0.002 * float(np.sum(np.log(ua / ua0) ** 2))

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
        base_err = closed_loop_score_sim(p, pl, data, starts, L)
        for j in np.flatnonzero(upa):
            b0 = upa[j]
            for f in (0.5, 0.7, 1.4, 2.0):
                trial = upa.copy()
                trial[j] = float(np.clip(b0 * f, 5.0, 600.0))
                pl["UA_p"] = [float(v) for v in trial]
                e = closed_loop_score_sim(p, pl, data, starts, L)
                if e < base_err - 0.005:            # a real improvement, not noise (it drifted 0.5x a night)
                    base_err, upa = e, trial
        pl["UA_p"] = [round(float(v), 1) for v in upa]
    # passive emission of emitters in zones that do not call for heat while the heat pump runs (fan convectors,
    # leaky valves): the share of the capacity that still comes out, chosen by the same closed-loop error
    leak0 = float(plant.get("leak", 0.0))
    best_leak, best_err = leak0, closed_loop_score_sim(p, pl, data, starts, L)
    for lk in leaks:
        if abs(lk - leak0) < 1e-9:
            continue
        pl["leak"] = lk
        e = closed_loop_score_sim(p, pl, data, starts, L)
        if e < best_err * 0.98:
            best_leak, best_err = lk, e
    pl["leak"] = best_leak
    after = closed_loop_score_sim(p, pl, data, starts, L)
    if log:
        log(f"emitters: {pl['UA']}, leak {best_leak:.2f} (closed-loop RMSE {before:.2f} -> {after:.2f} K)")
    return pl, {"emitter_cl_before": round(before, 3), "emitter_cl_after": round(after, 3), "UA": pl["UA"],
                "leak": best_leak, **({"UA_p": pl["UA_p"]} if pl.get("UA_p") and any(pl["UA_p"]) else {})}


def _valve_start_state_ok(data, s):
    """Whether row ``s`` carries a complete, finite valve/pump start state."""
    for key, size in (("valve_filter_start", 2 * NC), ("valve_latch_start", NC),
                      ("pump_filter_start", 2)):
        if key not in data:
            return False
        value = np.asarray(data[key][s], float).reshape(-1)
        if value.size != size or not np.all(np.isfinite(value)):
            return False
    return True


def _closed_loop_heat_power_series(p, plant, data, starts, L):
    """Closed-loop predicted and measured heat and electric-power series.

    Replays the measured ``sp``/``sup_sp`` trajectory per segment with emulated
    thermostats and the measured dynamic start states (the same deployment
    boundary as :func:`closed_loop_score_sim`), then collects the predicted
    emitted heat against the measured ``Qrad`` and the predicted electric power
    against the measured ``Pelec`` (fallback ``Psrc``).  Rows with missing
    measurements are dropped; no future measurement ever enters a simulation.

    Returns ``(heat_pred, heat_meas, power_pred, power_meas)``: concatenated 1-D
    arrays (empty when a channel is unavailable).
    """
    sysd = build_system(p)
    Qrad = pad_q(data["Qrad"])
    power_key = "Pelec" if "Pelec" in data else ("Psrc" if "Psrc" in data else None)
    input_keys = ["T_o", "T_att", "S", "I", "Qv", "Iz", "Sh", "Tp", "dH", "Fsol",
                  "hp_avail", "supply_override", *SPLIT_HEAT_KEYS]
    for key in ("T_set_cool", "t_set_cool", "T_set_cool_raw", "t_set_cool_raw"):
        if key in data:
            input_keys.append(key)
    input_keys = [key for key in input_keys if key in data]
    valve_mode = _valve_dynamics(plant) is not None
    q_pred, q_meas, p_pred, p_meas = [], [], [], []
    for s0 in np.asarray(starts, int):
        sl = slice(s0, s0 + L)
        n = len(data["sp"][sl])
        if n < 1:
            continue
        x0 = start_state(data["Tz"], s0)
        inp = {key: data[key][sl] for key in input_keys}
        for raw, canonical in (("t_set_cool", "T_set_cool"), ("t_set_cool_raw", "T_set_cool_raw")):
            if raw in data and canonical not in inp:
                inp[canonical] = inp.pop(raw)
        plant_s = _valve_segment_plant(dict(plant), data, s0) if valve_mode else dict(plant)
        if "d0" in data:
            raw_d0 = np.asarray(data["d0"], float)
            if raw_d0.ndim == 0:
                d0 = np.full(NZ, float(raw_d0))
            elif raw_d0.ndim == 1 and len(raw_d0) == NZ:
                d0 = raw_d0
            elif raw_d0.shape[0] == len(data["T_o"]):
                d0 = raw_d0[s0]
            else:
                d0 = raw_d0
        elif "d" in data:
            d0 = np.asarray(data["d"], float)[s0]
        else:
            d0 = np.zeros(NZ)
        if np.ndim(d0) == 0:
            d0 = np.full(NZ, float(d0))
        res = simulate(sysd, p, plant_s, x0, d0, inp, data["sp"][sl], data["sup_sp"][sl])
        pred_q = pad_q(np.asarray(res["Q"], float))
        if res.get("Qp") is not None:
            pred_q[:, NC:] += np.asarray(res["Qp"], float)
        pred_total = pred_q.sum(axis=1)
        meas_total = Qrad[s0:s0 + n].sum(axis=1)
        mask = np.isfinite(pred_total) & np.isfinite(meas_total)
        if mask.any():
            q_pred.append(pred_total[mask])
            q_meas.append(meas_total[mask])
        if power_key is not None and res.get("P") is not None:
            pred_p = _power_for_measurement(res, power_key)[:n]
            meas_p = np.asarray(data[power_key], float).reshape(-1)[s0:s0 + n]
            mask = np.isfinite(pred_p) & np.isfinite(meas_p)
            if mask.any():
                p_pred.append(pred_p[mask])
                p_meas.append(meas_p[mask])
    empty = np.zeros(0)
    return (np.concatenate(q_pred) if q_pred else empty,
            np.concatenate(q_meas) if q_meas else empty,
            np.concatenate(p_pred) if p_pred else empty,
            np.concatenate(p_meas) if p_meas else empty)


def calibrate_valve_source(p, plant, data, L=48, starts=None, log=None,
                           heat_bounds=(0.5, 3.0), power_bounds=(0.25, 4.0),
                           max_segments=6, data_split="train",
                           min_improvement=0.02, min_abs_improvement=0.01):
    """Closed-loop source-power/emitter calibration for valve-driven plants.

    Valve-driven plants without a direct source model derive their electric
    power from the emitted heat through the Carnot COP map
    (``P = q_hp / COP + standby``) and their delivered heat from
    ``UA * phi * max(Tw - Tz, 0) * gate``.  When that chain is biased — a wrong
    heat-pump efficiency or undersized emitters — both the delivered heat and
    the electric power drift from the measured ones in the eval regime, while
    the temperature-only :func:`calibrate_emitters` cannot see it and no
    direct-source power map is fitted for these plants.

    This calibration asks, on the closed-loop segments of the data passed in
    (the caller passes the train split only; validation and evaluation rows
    never enter the fit): with which bounded multipliers do the
    emulated-thermostat segments reproduce the MEASURED emitted heat (``Qrad``)
    and the MEASURED electric power (``Pelec``, fallback ``Psrc``)?

    Two physical correction factors are fitted by coordinate search:
    ``emitter_scale`` multiplies the emitter capacities (heat axis) and
    ``source_power_scale`` multiplies the heat-pump electric term (power
    axis).  Both default to exactly 1.0, which keeps :func:`simulate`
    bit-identical, and are bounded to physically plausible ranges.  The
    objective is the systematic energy balance of each axis — the log of the
    ratio ``sum(predicted) / sum(measured)`` over the scored train steps —
    which targets the systematic under/over-prediction (the eval-regime
    ``P_pred/P`` and ``q_pred/q_heat`` ratios) instead of the per-step replay
    noise of the on/off thermostat; a log-prior keeps the search at the
    incoming value when the data cannot identify a bias.  An axis whose
    incoming ratio already sits within the noise floor (``|log ratio| <=
    ``min_abs_improvement``) is left untouched, and a scale is only accepted
    on a real improvement — both a relative reduction (``min_improvement``)
    and an absolute reduction (``min_abs_improvement``) of ``|log ratio|`` —
    over the incoming plant.  The default segment grid spans
    the supply/flow regimes of the data via :func:`regime_coverage_subset`, so
    the fit sees eval-like regimes without reading any evaluation row.

    Provenance is recorded on the plant (``_valve_source_fit``,
    ``_valve_source_split``) and in the info dict (axes, segments, channels,
    ratio/RMSE before and after, bounds, split name).

    Returns ``(plant, info)``.  When no bias is identifiable the ORIGINAL plant
    object is returned unchanged (identity preserved), like the other
    identification fits.
    """
    info = {"available": False}
    if _valve_dynamics(plant) is None:
        return plant, {**info, "skipped": "no valve dynamics"}
    if plant.get("source_q") is not None:
        return plant, {**info, "skipped": "direct source mode owns its power map"}
    if not all(k in data for k in ("Tz", "sp", "sup_sp", "Qrad", "T_o")):
        return plant, {**info, "skipped": "missing closed-loop channels"}
    if not all(k in data for k in ("valve_filter_start", "valve_latch_start", "pump_filter_start")):
        return plant, {**info, "skipped": "missing valve start-state channels"}
    power_key = "Pelec" if "Pelec" in data else ("Psrc" if "Psrc" in data else None)
    n = len(data["T_o"])
    valid = ~np.isnan(data["Tz"][:, :NC]).any(axis=1) & ~np.isnan(data["sp"]).any(axis=1)
    if starts is None:
        cand = make_segments(n - 1, L, max(1, L // 4), valid)
        flow_key = next((k for k in ("pump_flow", "valve_flow", "actuator_meas", "actuator")
                         if k in data), None)
        starts = regime_coverage_subset(cand, data["sup_sp"],
                                        data[flow_key] if flow_key is not None else None,
                                        L=L, max_segments=max_segments)
    # Only segments with a complete measured start state and a fully measured
    # sp/sup_sp window can be replayed closed loop.
    starts = [int(s) for s in np.asarray(starts, int)
              if 0 <= s and s + L <= n and valid[s] and _valve_start_state_ok(data, s)
              and np.isfinite(np.asarray(data["sp"][s:s + L], float)).all()
              and np.isfinite(np.asarray(data["sup_sp"][s:s + L], float)).all()]
    if len(starts) < 2:
        return plant, {**info, "skipped": "te weinig closed-loop segmenten"}

    def axis_stats(pred, meas):
        """Systematic energy-balance ratio and per-step RMSE of one axis."""
        mask = np.isfinite(pred) & np.isfinite(meas)
        if not mask.any():
            return {"ratio": float("nan"), "rmse": float("nan"), "n": 0}
        p_, m_ = pred[mask], meas[mask]
        meas_sum = float(m_.sum())
        ratio = float(p_.sum() / meas_sum) if meas_sum > 1e-9 else float("nan")
        return {"ratio": ratio, "rmse": float(np.sqrt(np.mean((p_ - m_) ** 2))),
                "n": int(mask.sum())}

    def axes(pl_arg):
        hp, hm, pp, pm = _closed_loop_heat_power_series(p, pl_arg, data, starts, L)
        return axis_stats(hp, hm), axis_stats(pp, pm)

    info.update(n_segments=len(starts), starts=[int(s) for s in starts], segment_len=int(L),
                split=data_split, power_channel=power_key,
                heat_bounds=[float(heat_bounds[0]), float(heat_bounds[1])],
                power_bounds=[float(power_bounds[0]), float(power_bounds[1])])

    pl = dict(plant)
    heat_scale0 = float(pl.get("emitter_scale", 1.0) or 1.0)
    power_scale0 = float(pl.get("source_power_scale", 1.0) or 1.0)

    def search(base_scale, bounds, axis):
        """Coordinate search of one bounded scale on one closed-loop axis.

        The objective is ``log(ratio)^2`` of the axis energy balance plus a
        small log-prior toward the incoming scale, so the search corrects the
        systematic under/over-prediction and stays at the incoming value when
        the train data cannot identify a bias.  The base statistics are taken
        from the plant as it enters this search (including any correction of
        the other axis fitted before it).
        """
        key = "emitter_scale" if axis == "heat" else "source_power_scale"
        base = axes(pl)[0 if axis == "heat" else 1]
        if not np.isfinite(base["ratio"]):
            return base_scale, False
        if abs(math.log(base["ratio"])) <= min_abs_improvement:
            return base_scale, False      # already balanced within the noise floor

        if axis == "power":
            # P(sc) = sc * q_elec + standby * pump_on is exactly linear in the
            # scale, so the energy-balance ratio is analytic in sc: evaluate
            # the electric series once with the scale and standby removed
            # (q_elec) and once with the plant as-is, then minimise the
            # penalised ratio objective on the log-scale analytically.
            off = dict(pl)
            off[key] = 1.0
            off["standby"] = 0.0
            on = dict(pl)
            on[key] = 1.0
            _hp0, _hm0, pp0, pm0 = _closed_loop_heat_power_series(p, off, data, starts, L)
            _hp1, _hm1, pp1, pm1 = _closed_loop_heat_power_series(p, on, data, starts, L)
            mask = (np.isfinite(pp0) & np.isfinite(pm0)
                    & np.isfinite(pp1) & np.isfinite(pm1))
            A = float(pp0[mask].sum())            # sum of the heat-pump electric term
            B = float((pp1 - pp0)[mask].sum())    # sum of standby * pump_on
            M = float(pm0[mask].sum())            # sum of the measured power
            if not mask.any() or A <= 1e-9 or M <= 1e-9:
                return base_scale, False

            def power_cost(lsc):
                ratio = (math.exp(lsc) * A + B) / M
                if ratio <= 0.0:
                    return np.inf
                return math.log(ratio) ** 2 + 0.002 * (lsc - math.log(base_scale)) ** 2

            lo, hi = math.log(bounds[0]), math.log(bounds[1])
            gr = (math.sqrt(5.0) - 1.0) / 2.0     # golden-section ratio
            a, b = lo, hi
            c, d = b - gr * (b - a), a + gr * (b - a)
            fc, fd = power_cost(c), power_cost(d)
            for _ in range(60):
                if abs(b - a) < 1e-10:
                    break
                if fc < fd:
                    b, d, fd = d, c, fc
                    c = b - gr * (b - a)
                    fc = power_cost(c)
                else:
                    a, c, fc = c, d, fd
                    d = a + gr * (b - a)
                    fd = power_cost(d)
            best_scale = float(np.clip(math.exp(0.5 * (a + b)), bounds[0], bounds[1]))
        else:
            # Heat axis: the emitter scale acts through the closed-loop
            # temperatures, so search a log-spaced grid over the full bounds
            # (plus the incoming scale) and refine locally around the best.
            def cost(sc):
                trial = dict(pl)
                trial[key] = sc
                stats = axes(trial)[0]
                if not np.isfinite(stats["ratio"]):
                    return np.inf
                return math.log(stats["ratio"]) ** 2 + 0.002 * math.log(sc / base_scale) ** 2

            best, best_scale = cost(base_scale), base_scale
            grid = np.unique(np.concatenate([np.geomspace(bounds[0], bounds[1], 9),
                                             [base_scale]]))
            for sc in grid:
                sc = float(np.clip(sc, bounds[0], bounds[1]))
                if abs(sc - best_scale) < 1e-9:
                    continue
                c = cost(sc)
                if c < best - 1e-6:
                    best, best_scale = c, sc
            for step in (0.25, 0.125):           # finer local refinement passes
                for f in (2.0 ** (-step), 2.0 ** step):
                    trial_scale = float(np.clip(best_scale * f, bounds[0], bounds[1]))
                    if abs(trial_scale - best_scale) < 1e-9:
                        continue
                    c = cost(trial_scale)
                    if c < best - 1e-6:
                        best, best_scale = c, trial_scale

        if abs(best_scale - base_scale) < 1e-9:
            return base_scale, False          # no change: nothing fitted
        # Accept only a real improvement of the systematic ratio over the
        # incoming plant (the same discipline as the leak search in
        # calibrate_emitters).
        stats = axes({**pl, key: best_scale})
        new_ratio = stats[0 if axis == "heat" else 1]["ratio"]
        if not np.isfinite(new_ratio):
            return base_scale, False
        base_abs, new_abs = abs(math.log(base["ratio"])), abs(math.log(new_ratio))
        improved = bool(new_abs < (1.0 - min_improvement) * base_abs
                        and (base_abs - new_abs) > min_abs_improvement)
        return (best_scale, True) if improved else (base_scale, False)

    heat_base = axes(plant)[0]
    heat_scale, heat_fitted = search(heat_scale0, heat_bounds, "heat")
    if heat_fitted:
        pl["emitter_scale"] = heat_scale
    power_base = axes(pl)[1]          # after any heat-axis correction
    power_scale, power_fitted = search(power_scale0, power_bounds, "power")
    if power_fitted:
        pl["source_power_scale"] = power_scale

    heat1, power1 = axes(pl)
    changed = bool(heat_fitted or power_fitted)
    info.update(available=changed, heat_fitted=bool(heat_fitted), power_fitted=bool(power_fitted),
                emitter_scale_in=heat_scale0, source_power_scale_in=power_scale0,
                emitter_scale=heat_scale, source_power_scale=power_scale,
                heat_ratio_before=heat_base["ratio"], rmse_heat_before=heat_base["rmse"],
                heat_ratio_after=heat1["ratio"], rmse_heat_after=heat1["rmse"],
                power_ratio_before=power_base["ratio"], rmse_P_before=power_base["rmse"],
                power_ratio_after=power1["ratio"], rmse_P_after=power1["rmse"],
                min_improvement=float(min_improvement))
    if not changed:
        return plant, info
    pl["_valve_source_fit"] = True
    pl["_valve_source_split"] = data_split
    if log:
        log(f"valve source: emitter_scale {heat_scale:.2f} (heat ratio {heat_base['ratio']:.2f} -> "
            f"{heat1['ratio']:.2f}), source_power_scale {power_scale:.2f} (power ratio "
            f"{power_base['ratio']:.2f} -> {power1['ratio']:.2f})")
    return pl, info


def thermostat_offsets(data, min_steps=40):
    """Where each zone thermostat really holds the temperature: median of (setpoint - T) over the steps in
    which it is cycling (valve open part of the hour, setpoint unchanged for 1 h, no tap water).
    An on/off thermostat with a cold tolerance hovers a bit under its setpoint; that is what the
    prediction should aim for. Returns (offsets, counts); None for zones without enough data."""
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
        out.append(float(np.clip(np.median(e), -0.2, 0.7)) if len(e) >= min_steps else None)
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


def measured_emitter_heat(plant, data):
    """Split measured space-heating heat over zones using causal, masked data.

    The four-row buffer average is trailing, never centered.  A missing heat
    sample stays missing instead of becoming zero or being backfilled from a
    future sample; valid samples use only the current and prior three rows.
    """
    qhp = np.asarray(data["Qhp"], float)
    dhw = np.asarray(data["dhw"], float)
    raw_space = np.where(np.isfinite(qhp) & np.isfinite(dhw),
                         np.where(dhw < 0.05, qhp, 0.0), np.nan)
    valid_space = np.isfinite(raw_space)
    numerator = np.convolve(np.where(valid_space, raw_space, 0.0), np.ones(4), mode="full")[:len(raw_space)]
    denominator = np.convolve(valid_space.astype(float), np.ones(4), mode="full")[:len(raw_space)]
    trailing = np.divide(numerator, denominator, out=np.full(len(raw_space), np.nan),
                         where=denominator > 0)
    space = np.where(valid_space, trailing, np.nan)
    Tw = water_temp(plant, data["sup_sp"], data["T_o"])
    leak = float(plant.get("leak", 0.0))
    valve = np.asarray(data["valve"], float)
    # Missing valve state affects only the allocation weights, never the heat
    # measurement mask.  Zero is the legacy no-valve fallback weight.
    v = np.where(np.isfinite(valve), valve, 0.0)
    w = (v + leak * (1 - v)) * np.asarray(plant["UA"]) * np.maximum(Tw[:, None] - data["Tz"][:, :NC], 0)
    tot = w.sum(axis=1)
    usable = np.maximum(space - plant["q_loss"], 0)
    # heat delivered while no valve reports "heating" (buffer discharging, valve state lagging, or no valve
    # information at all) still ends up in the house: split it by emitter capacity instead of dropping it
    ua = np.asarray(plant["UA"], float)
    upa = passive_ua(plant)
    if upa.any():
        # passive radiators (no valve) take their share whenever the heating water flows
        tz_u = np.asarray(data["Tz"][:, NC:NZ], float)
        fill = np.nanmean(np.asarray(data["Tz"][:, :NC], float), axis=1)
        tz_u = np.where(np.isfinite(tz_u), tz_u, fill[:, None])
        wp = upa * np.maximum(Tw[:, None] - tz_u, 0)
        w = np.concatenate([w, wp], axis=1)
        ua = np.concatenate([ua, upa])
        tot = w.sum(axis=1)
    frac = np.full(w.shape, np.nan)
    positive = np.isfinite(tot) & (tot > 0)
    zero = np.isfinite(tot) & (tot <= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac[positive] = w[positive] / tot[positive, None]
        frac[zero] = ua / ua.sum()
    return frac * usable[:, None]


# ----------------------------------------------------------------------------- Kalman filter
class Estimator:
    """Kalman filter on [T_z, T_m, d_z]; d_z are heat disturbances (W) per zone, random walk."""

    def __init__(self, p, q_temp=0.03, q_mass=0.01, q_dist=40.0, r_meas=0.12):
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
        self.x_predict = None
        # an unmeasured room's disturbance is not observable: no random walk for it (stays 0)
        self.Qn = np.diag([q_temp ** 2] * NZ + [q_mass ** 2] * NF
                          + [q_dist ** 2 if MEASURED[z] else 0.0 for z in range(NZ)])
        self.R = np.eye(NZ) * r_meas ** 2

    def set_model(self, p):
        """Rebuild the augmented system [T, d] for new parameters (after a refit)."""
        self.p = p
        Ad, Bd = build_system(p)
        self.Ad, self.Bd = Ad, Bd
        self.Bdirect, self.Bmass = heat_input_matrices(p)
        n = NX + NZ
        F = np.eye(n)
        F[:NX, :NX] = Ad
        # A disturbance is a zone heat offset, not emitter heat with an fs split.
        F[:NX, NX:] = self.Bdirect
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
        self.x_predict = None
        self.P = np.diag([0.1 if MEASURED[z] else 1.0 for z in range(NZ)] + [1.0] * NF
                         + [300.0 ** 2 if MEASURED[z] else 0.0 for z in range(NZ)])

    def step(self, u_To, u_Tatt, q_known, y, q_emitter=None, q_mass=None):
        """Predict with known inputs, then update with measurement y.

        The legacy four-argument form keeps its original combined-input
        behaviour.  New callers pass ``q_emitter`` and optionally ``q_mass``:
        ``q_known`` is then direct zone heat, emitter heat uses its own ``fs``
        matrix, and radiant mass heat uses the mass matrix.  NaN measurements
        are skipped as before.
        """
        x, Bd = self.x, self.Bd
        xp = self.F @ x
        if q_emitter is None and q_mass is None:
            xp[:NX] += Bd[:, 0] * u_To + Bd[:, 1] * u_Tatt + Bd[:, 2:] @ q_known
        else:
            emitter = np.zeros(NZ) if q_emitter is None else np.asarray(q_emitter, float)
            mass = np.zeros(NZ) if q_mass is None else np.asarray(q_mass, float)
            xp[:NX] += (Bd[:, 0] * u_To + Bd[:, 1] * u_Tatt
                        + self.Bdirect @ q_known + self.Bmass @ mass
                        + Bd[:, 2:] @ emitter)
        Pp = self.F @ self.P @ self.F.T + self.Qn
        self.x_predict = xp.copy()  # prediction before the measurement update
        y = np.asarray(y, float)
        ok = ~np.isnan(y)
        innov = np.full(NZ, np.nan)
        if ok.any():
            H = self.H[ok]
            S = H @ Pp @ H.T + self.R[np.ix_(ok, ok)]
            K = Pp @ H.T @ np.linalg.inv(S)
            e = y[ok] - H @ xp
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
    def T_predict(self):
        """Predicted node temperatures before the latest measurement update."""
        return None if self.x_predict is None else self.x_predict[:NX].copy()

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


def _score_band_rows(band, n_rows, n_columns, label, *, allow_broadcast=False,
                     require_finite=False):
    """Return a time-aligned band matrix without hiding shape errors."""
    arr = np.asarray(band, float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] < n_rows:
        raise ValueError(f"{label} does not match the simulation time grid")
    if arr.shape[1] == 1 and allow_broadcast and n_columns > 1:
        arr = np.repeat(arr, n_columns, axis=1)
    if arr.shape[1] != n_columns:
        raise ValueError(f"{label} has {arr.shape[1]} columns, expected {n_columns}")
    arr = arr[:n_rows]
    if require_finite and not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    return arr


def _official_command_enabled(ctx):
    """Whether hard actuator bands use the official per-signal view."""
    return bool(ctx.get("official_command", ctx.get("score_map") is not None))


def _official_guard_enabled(ctx):
    """Whether hard comfort guards use the official per-signal view."""
    return bool(ctx.get("official_guard", ctx.get("score_map") is not None))


def _comfort_score_view(ctx, temperatures, *, for_guard=False):
    """Return temperatures and bands for scoring or hard comfort guarding.

    Legacy callers retain the controlled-zone ``lower``/``upper`` contract.
    When ``score_map`` is present, each official temperature signal gets its
    own column, including passive model zones; no averaging or source-count
    normalization is performed here.  ``for_guard=True`` honors the independent
    ``official_guard`` switch, allowing official soft scoring with legacy hard
    guards without mixing the two contracts.
    """
    temperatures = np.asarray(temperatures, float)
    if temperatures.ndim != 2:
        raise ValueError("comfort temperatures must be a (time, zone) matrix")
    n_rows = len(temperatures)
    if ctx.get("score_map") is None or (for_guard and not _official_guard_enabled(ctx)):
        if temperatures.shape[1] < NC:
            raise ValueError("controlled temperature dimension is smaller than NC")
        lower = _score_band_rows(ctx["lower"], n_rows, NC, "lower", allow_broadcast=True)
        upper = _score_band_rows(ctx["upper"], n_rows, NC, "upper", allow_broadcast=True)
        return temperatures[:, :NC], lower, upper
    if temperatures.shape[1] < NZ:
        raise ValueError("official comfort requires every model zone, not only mass nodes")
    score_map = ctx["score_map"]
    try:
        raw_indices = np.asarray(score_map["model_zone_indices"])
    except (KeyError, TypeError) as exc:
        raise ValueError("score_map lacks model_zone_indices") from exc
    if raw_indices.ndim != 1 or not len(raw_indices):
        raise ValueError("score_map model_zone_indices must be a non-empty vector")
    if (not np.all(np.isfinite(raw_indices))
            or not np.all(raw_indices == np.floor(raw_indices))):
        raise ValueError("score_map model_zone_indices must be finite integers")
    indices = raw_indices.astype(int)
    if np.any(indices < 0) or np.any(indices >= NZ):
        raise ValueError("score_map model_zone_indices must address room zones, not mass nodes")
    if "signals" in score_map and len(score_map["signals"]) != len(indices):
        raise ValueError("score_map signals and model_zone_indices have different lengths")
    lower = _score_band_rows(ctx["score_lower"], n_rows, len(indices), "score_lower",
                             require_finite=True)
    upper = _score_band_rows(ctx["score_upper"], n_rows, len(indices), "score_upper",
                             require_finite=True)
    return temperatures[:, indices], lower, upper


def plan_terms(res, ctx, w):
    """Cost terms (EUR) and their physical measures for one simulated plan."""
    N = len(res["P"])
    dth = DT / 3600.0
    T_all = np.asarray(res["T"], float)[1:]
    if T_all.shape[1] < NC:
        raise ValueError("simulation temperature dimension is smaller than NC")
    T, score_lower, score_upper = _comfort_score_view(ctx, T_all)
    # Preference and warm tracking remain controlled-zone behavior.  Official
    # per-signal under/over scoring must not duplicate or remove that term.
    # Direct callers (not only rollout forecasts) must not broadcast one
    # zone's preference/warm band over every controlled zone.
    command_official = _official_command_enabled(ctx)
    pref = _score_band_rows(ctx["pref"], N, NC, "pref",
                            allow_broadcast=not command_official,
                            require_finite=command_official)
    warm_ctx = ctx.get("warm")
    if warm_ctx is not None:
        warm_ctx = _score_band_rows(warm_ctx, N, NC, "warm",
                                    allow_broadcast=not command_official,
                                    require_finite=command_official)
    T_controlled = T_all[:, :NC]
    P = res["P"] + res.get("Pfan", 0.0)
    if ctx.get("heat_carrier") == "gas" and ctx.get("price_gas") is not None:
        # Gas boiler: price the heat source per kWh_thermal at the gas price; only
        # auxiliary electric (fans) stays on the electricity price.  With storage,
        # Qsrc (not just emitter heat Q) is the energy that charges the water and
        # therefore must be visible to both the horizon and the tail cost-to-go.
        eta = float(ctx.get("gas_eta", 0.95))
        qloss = float(ctx.get("q_loss_w", 0.0))
        q_src = res.get("Qsrc")
        split_fcu = any(k in res for k in ("Qheat", "Qcool", "Pcool"))
        # Passive-zone emitter heat (Qp) is part of the gas bill whenever no
        # source-heat measurement (Qsrc) is available: without Qsrc the only
        # gas-axis signal is emitter heat, and passive rooms still consume gas.
        # With Qsrc present the source heat already covers passive zones and
        # pipe/standby losses, so Qp must not be added again.
        qp = res.get("Qp")
        if qp is None:
            qp_sum = 0.0
        else:
            qp_arr = np.asarray(qp, float)
            qp_sum = qp_arr.sum(axis=1) if qp_arr.ndim >= 2 else float(qp_arr.sum())
        if q_src is not None:
            q_src = np.asarray(q_src, float)
            q_th = q_src + np.where(q_src > 1.0, qloss, 0.0)
        elif split_fcu:
            # Q is signed room heat.  Only positive heat consumes gas; cooling
            # is a separate electric load and must never become a negative bill.
            q_th = (np.asarray(res.get("Qheat", np.maximum(res["Q"], 0.0))).sum(axis=1)
                    + qp_sum + qloss)
        else:
            q_th = res["Q"].sum(axis=1) + qp_sum + qloss
        p_fan = np.asarray(res.get("Pfan", 0.0), float)
        p_aux = p_fan + (np.asarray(res.get("Pcool", 0.0), float) if split_fcu else 0.0)
        kwh = float(np.sum(q_th / eta) * DT / 3.6e6)
        energy = float(np.sum(np.asarray(ctx["price_gas"][:N], float) * q_th / eta) * DT / 3.6e6)
        energy += float(np.sum(ctx["price_eff"][:N] * p_aux) * DT / 3.6e6)
        if split_fcu:
            # The KPI energy axis includes both carrier inputs, not just gas.
            kwh += float(np.sum(p_aux) * DT / 3.6e6)
    else:
        kwh = float(np.sum(P) * DT / 3.6e6)
        energy = float(np.sum(ctx["price_eff"][:N] * P) * DT / 3.6e6)
    under = np.maximum(score_lower - T, 0)
    over = np.maximum(T - score_upper, 0)
    below_pref = np.maximum(pref - T_controlled, 0)
    # warmer than wanted: inside the ATG band, but more than warm_k above the preferred temperature is what makes
    # residents reach for the thermostat. Linear and mild, so sun overshoot costs little, but heating into it does.
    warm = (np.maximum(T_controlled - warm_ctx, 0)
            if warm_ctx is not None else np.zeros_like(T_controlled))
    # A bench can score comfort only at control-interval endpoints.  The weight
    # includes the number of 900 s substeps so each endpoint retains the full
    # control-interval duration; production callers leave it unset (all steps).
    comfort_weight = ctx.get("comfort_weight")
    if comfort_weight is None:
        if ctx.get("score_map") is not None:
            raise ValueError("official comfort scoring requires an explicit comfort_weight grid")
        comfort_weight = np.ones(N)
    else:
        comfort_weight = np.asarray(comfort_weight, float).reshape(-1)
        if len(comfort_weight) < N:
            raise ValueError("comfort_weight forecast is shorter than the simulation")
        comfort_weight = comfort_weight[:N]
    if not np.all(np.isfinite(comfort_weight)) or np.any(comfort_weight < 0.0):
        raise ValueError("comfort_weight must be finite and non-negative")
    if ctx.get("score_map") is not None and not np.any(comfort_weight > 0.0):
        raise ValueError("official comfort scoring requires at least one scored endpoint")
    weighted = comfort_weight[:, None]
    track_pen = w["w_track"] * np.sum(below_pref * weighted)
    warm_pen = w.get("w_warm", 0.0) * np.sum(warm * weighted)
    comfort = float((w["w_under"] * np.sum((under ** 2 + 0.5 * under) * weighted)
                     + w["w_over"] * np.sum((over ** 2 + 0.5 * over) * weighted)
                     + track_pen + warm_pen) * dth)
    out = {"energie": energy, "comfort": comfort, "kwh": kwh,
           "kh_onder": float(np.sum(under * weighted) * dth),
           "kh_boven": float(np.sum(over * weighted) * dth),
           "kh_voorkeur": float(np.sum(below_pref * weighted) * dth),
           "kh_warm": float(np.sum(warm * weighted) * dth)}
    C = res.get("C")
    if C is not None:
        ex = np.maximum(C[1:] - ctx["co2_target"], 0)
        hi = np.maximum(C[1:] - ctx["co2_max"], 0)
        out["lucht"] = float((w["w_iaq"] * np.sum(ex) / 100 + w["w_iaq_hi"] * np.sum((hi / 100) ** 2)) * dth)
        out["ppmh"] = float(np.sum(ex) * dth)
        out["co2_max"] = float(np.max(C))
    else:
        out["lucht"], out["ppmh"], out["co2_max"] = 0.0, 0.0, None
    on = res["Q"].sum(axis=1) > 300
    starts = int(np.sum(on[1:] & ~on[:-1]))
    out["starts"] = starts
    out["rust"] = w["w_cycle"] * starts
    out["totaal"] = out["energie"] + out["comfort"] + out["lucht"] + out["rust"]
    return out


def under_kh(res, sp_ref, tol=0.2):
    """Comfort shortfall in degree-hours (K h) against the setpoints, summed over zones."""
    T = res["T"][1:, :NC]
    return float(np.sum(np.maximum(sp_ref[:len(T)] - THERMOSTAT_OFFSET - tol - T, 0)) * DT / 3600)


# ----------------------------------------------------------------------------- island operation / autonomy
def extend_inputs(inp, n):
    """Extend forecast arrays to ``n`` steps by repeating their last 24 h.

    Scalar inputs are constant forecasts.  Empty arrays and short non-scalar
    inputs are not silently padded with an invented edge value.
    """
    n = int(n)
    if n < 0:
        raise ValueError("forecast length must be non-negative")
    out = {}
    day = 24 * STEPS_PER_H
    for k, v in inp.items():
        v = np.asarray(v, float)
        if v.ndim == 0:
            out[k] = np.full(n, float(v))
            continue
        if len(v) >= n:
            out[k] = v[:n]
            continue
        if len(v) == 0:
            raise ValueError(f"cannot extend empty forecast input {k!r}")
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
    source_mode = (plant.get("source_q") is not None and NC == 1
                   and float(plant.get("storage_c", 0.0) or 0.0) > 0.0)
    coil_mode = plant.get("coil_target") is not None and NC == 1
    coast_actuator = (np.zeros(n) if (plant.get("fcu_pi") is not None or source_mode or coil_mode)
                      else None)
    coast = simulate(sys, p, plant, x0, d0, e, off, np.full(n, sup),
                     actuator=coast_actuator)
    tmin = coast["T"][1:, :NC].min(axis=1)
    below = np.nonzero(tmin < t_min)[0]
    coast_h = float(below[0] / STEPS_PER_H) if len(below) else float(days * 24)
    if plant.get("fcu_pi") is not None and plant["fcu_pi"].get("cool") is not None:
        # Do not let the coast/hold helper's low heating setpoint accidentally
        # select the FCU cooling map.
        e["T_set_cool"] = np.full(n, 60.0)
        e["T_set_cool_raw"] = np.full(n, 60.0)
    hold = simulate(sys, p, plant, x0, d0, e, np.full((n, NC), t_min + THERMOSTAT_OFFSET), np.full(n, sup))
    if plant.get("heat_fuel") == "gas":
        # Pheat is gas input, not battery electricity.  For a gas-fired FCU,
        # P contains the separate electric cooling channel and Pfan the fan.
        heat_power = np.asarray(hold.get("P", 0.0), float) + np.asarray(hold.get("Pfan", 0.0), float)
    else:
        heat_power = np.asarray(hold["P"], float) + np.asarray(hold.get("Pfan", 0.0), float)
    heat = np.nan_to_num(np.where(hold["Q"].sum(axis=1) > 1, heat_power, 0.0))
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
    Fsol = np.ones((N, NZ))
    dH = np.zeros((N, NZ))
    Fsol[:, bl["zone"]] = 1.0 - (1.0 - bl["fc"]) * closed
    dH[:, bl["zone"]] = bl["dH"] * closed
    return Fsol, dH


def evaluate_plan(sys, p, plant, x0, d0, inp, sp, sup, ctx, fan_pct=None, blind_pos=None, weights=None):
    """Simulate one fixed plan with the same actuator models as the optimiser."""
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    N = len(sup)
    ik = dict(inp)
    Pfan = np.zeros(N)
    fan, blind, co2 = ctx.get("fan"), ctx.get("blind"), ctx.get("co2")
    if fan is not None and fan_pct is not None:
        qv, pfan = fan_flow(fan, fan_pct)
        ik["Qv"] = np.full(N, float(qv)) if np.asarray(qv).ndim == 0 else np.asarray(qv, float)
        Pfan = np.full(N, float(pfan)) if np.asarray(pfan).ndim == 0 else np.asarray(pfan, float)
    if blind is not None and blind_pos is not None:
        ik["Fsol"], ik["dH"] = blind_effect(blind, blind_pos, N)
    actuator = None
    # When the pump PI controller is endogenous, the pump flow is computed
    # inside simulate(); any ctx actuator specification or supply-derived
    # on/off trajectory must be ignored.
    pump_endogenous = plant.get("pump_pi") is not None
    if pump_endogenous:
        ik.pop("actuator", None)
    else:
        act_spec = ctx.get("actuator")
        if act_spec is not None:
            raw_actuator = act_spec.get("base") if isinstance(act_spec, dict) else act_spec
            if raw_actuator is None:
                raise ValueError("ctx actuator specification has no base forecast")
            actuator = _actuator_vector(raw_actuator, N)
        elif ctx.get("actuator_off_supply") is not None:
            actuator = (np.asarray(sup, float) > float(ctx["actuator_off_supply"]) + 1e-6).astype(float)
    res = simulate(sys, p, plant, x0, d0, ik, sp, sup, actuator=actuator)
    # Ventilation fan power is additional to the FCU fan power, not a replace.
    res["Pfan"] = np.asarray(res.get("Pfan", 0.0), float) + Pfan
    if co2:
        qv = _fcu_vector(ik["Qv"], N, "Qv")
        res["C"] = co2_sim(co2["C0"], co2["E"][:N], qv, co2["qinf"], co2["V"], co2["cout"])
    return res, plan_terms(res, ctx, w)


def tail_cost_to_go(sys, p, plant, x_end, d_end, tw_end, inp_tail, sp_tail, sup_tail,
                    ctx_tail, weights=None, fan_pct=None, blind_pos=None, tau_d=6 * 3600.0,
                    include_comfort=False, emitter_q_end=None, actuator_tail=None,
                    pi_integral_end=None, pi_cool_integral_end=None, cooling_mode_end=None,
                    fan_filter_state_end=None, feedback=False,
                    valve_filter_state_end=None, valve_latch_end=None,
                    pump_filter_state_end=None, valve_state_end=None,
                    pump_integral_end=None, pump_setpoint_end=None):
    """Finite-horizon cost-to-go under reference controls, including water storage.

    ``inp_tail``/``sp_tail``/``sup_tail`` start immediately after the MPC
    horizon.  The candidate and baseline are evaluated with the same tail
    inputs and controls, so their difference values stored heat without a
    scalar tau/retention heuristic.  ``tw_end`` initialises the dynamic water
    state when ``storage_c`` is present.  ``feedback=True`` uses the
    model-based source controller for direct-source plants instead of an
    open-loop compressor trace.
    """
    if ctx_tail.get("comfort_weight") is None and ctx_tail.get("tail_comfort_weight") is not None:
        ctx_tail = dict(ctx_tail)
        ctx_tail["comfort_weight"] = ctx_tail["tail_comfort_weight"]
    tail_n = len(sup_tail)
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    plant_tail = dict(plant)
    valve_tail = _valve_dynamics(plant_tail) is not None
    if valve_tail:
        if valve_state_end is not None:
            valve_filter_state_end = valve_state_end.get("filter")
            valve_latch_end = valve_state_end.get("latch")
            pump_filter_state_end = valve_state_end.get("pump_filter")
        if valve_filter_state_end is None or valve_latch_end is None or pump_filter_state_end is None:
            raise ValueError("tail simulation with valve dynamics requires valve, latch and pump end states")
        plant_tail = _valve_plant_with_states(
            plant_tail, valve_filter_state_end, valve_latch_end, pump_filter_state_end)
    if plant_tail.get("fcu_pi") is not None:
        if pi_integral_end is None:
            raise ValueError("tail simulation with the FCU PI controller requires pi_integral_end")
        plant_tail["pi_integral0"] = float(pi_integral_end)
        if plant_tail["fcu_pi"].get("cool") is not None:
            if pi_cool_integral_end is None or cooling_mode_end is None:
                raise ValueError("two-PI tail simulation requires cooling integrator and mode end states")
            plant_tail["pi_cool_integral0"] = float(pi_cool_integral_end)
            plant_tail["cooling_mode0"] = bool(cooling_mode_end)
    # Endogenous circulation-pump PI: the tail simulation is endogenous only
    # when no actuator is supplied.  In that case the LimPID integrator state
    # must be propagated from the horizon simulation; a measured future flow
    # trajectory must never be replayed as a forecast.
    pump_tail_endogenous = bool(plant_tail.get("pump_pi") is not None
                                and actuator_tail is None)
    if pump_tail_endogenous:
        if pump_integral_end is None:
            raise ValueError("tail simulation with an endogenous pump PI controller requires pump_integral_end")
        plant_tail["pump_integral0"] = float(pump_integral_end)
        if pump_setpoint_end is not None:
            plant_tail["pump_setpoint0"] = float(pump_setpoint_end)
    elif float(plant_tail.get("storage_c", 0.0)) > 0:
        if tw_end is None:
            raise ValueError("tail simulation with storage requires tw_end")
        plant_tail["storage_T0"] = float(tw_end)
    if _fan_filter_rate(plant_tail) is not None:
        if fan_filter_state_end is None:
            raise ValueError("tail simulation with the FCU fan filter requires fan_filter_state_end")
        state = np.asarray(fan_filter_state_end, float).reshape(-1)
        if state.size != 2 or not np.all(np.isfinite(state)):
            raise ValueError("fan_filter_state_end must contain two finite normalized states")
        plant_tail["fan_filter_state0"] = state.copy()
    if float(plant_tail.get("emitter_tau", 0.0) or 0.0) > 0.0:
        if emitter_q_end is None:
            raise ValueError("tail simulation with emitter lag requires emitter_q_end")
        plant_tail["emitter_q0"] = np.asarray(emitter_q_end, float).copy()
    ik = dict(inp_tail)
    if valve_tail:
        for key in ("actuator", "valve_command", "pump_request",
                    "valve_filter_state", "pump_filter_state"):
            ik.pop(key, None)
        actuator_tail = None
    elif pump_tail_endogenous:
        # Remove any measured future flow trajectory so it can never be
        # replayed as a forecast; the endogenous PI controller regenerates it.
        ik.pop("actuator", None)
        actuator_tail = None
    pfan = np.zeros(tail_n)
    fan, blind = ctx_tail.get("fan"), ctx_tail.get("blind")
    if fan is not None and fan_pct is not None:
        ik["Qv"], pfan = fan_flow(fan, fan_pct)
        pfan = np.asarray(pfan, float)
        if pfan.ndim == 0:
            pfan = np.full(tail_n, float(pfan))
    if blind is not None and blind_pos is not None:
        ik["Fsol"], ik["dH"] = blind_effect(blind, blind_pos, tail_n)
    if actuator_tail is not None:
        res = simulate(sys, p, plant_tail, x_end, d_end, ik, sp_tail, sup_tail, tau_d,
                       actuator=actuator_tail, feedback=feedback)
    else:
        res = simulate(sys, p, plant_tail, x_end, d_end, ik, sp_tail, sup_tail, tau_d,
                       feedback=feedback)
    if fan is not None and fan_pct is not None:
        res["Pfan"] = np.asarray(res.get("Pfan", 0.0), float) + pfan
    elif "Pfan" not in res:
        res["Pfan"] = pfan
    if ctx_tail.get("terminal_comfort_guard", False):
        # Comfort is a constraint over the complete tail, not a freely
        # traded terminal credit.  Missing/short bands are errors, never a
        # reason to clip a forecast or ignore a tail excursion.
        tail_T, lo, hi = _comfort_score_view(
            ctx_tail, np.asarray(res["T"], float)[1:], for_guard=True
        )
        if len(tail_T) != tail_n:
            raise ValueError("tail temperature trajectory does not match the tail grid")
        if (not np.all(np.isfinite(tail_T)) or not np.all(np.isfinite(lo))
                or not np.all(np.isfinite(hi))):
            return float("inf")
        legacy_split_guard = (
            ctx_tail.get("score_map") is not None
            and not _official_guard_enabled(ctx_tail)
        )
        if legacy_split_guard:
            # The split mode uses the legacy controlled-zone hard guard on
            # every tail row, independently of the official soft KPI weights.
            mask = np.ones(tail_n, dtype=bool)
        else:
            # The official bench supplies per-900-second score bands and marks
            # tail_comfort_guard_all_rows.  The physical guard therefore checks
            # every model row, while comfort_weight remains exclusively the soft
            # official-KPI endpoint weighting.  Other legacy callers retain their
            # established endpoint-weight behavior when weights are supplied.
            cw = ctx_tail.get("comfort_weight")
            all_rows = bool(ctx_tail.get("tail_comfort_guard_all_rows", False))
            if cw is None:
                mask = np.ones(tail_n, dtype=bool)
            else:
                cw = np.asarray(cw, float).reshape(-1)
                if len(cw) < tail_n:
                    raise ValueError("tail comfort_weight is shorter than the tail trajectory")
                cw = cw[:tail_n]
                if not np.all(np.isfinite(cw)) or np.any(cw < 0.0):
                    raise ValueError("tail comfort_weight must be finite and non-negative")
                if not np.any(cw > 0.0):
                    raise ValueError("tail comfort weights select no scored endpoints")
                mask = np.ones(tail_n, dtype=bool) if all_rows else cw > 0.0
            if not np.any(mask):
                raise ValueError("tail comfort weights select no scored endpoints")
        tail_T, lo, hi = tail_T[mask], lo[mask], hi[mask]
        if np.any(tail_T < lo - 1e-9) or np.any(tail_T > hi + 1e-9):
            return float("inf")
    # The optimizer requests energy + comfort: stored hot water can reduce the
    # future bill but also cause future overheating.  The energy-only mode is
    # retained for diagnostics and backwards-compatible callers.
    terms = plan_terms(res, ctx_tail, w)
    return float(terms["energie"] + (terms["comfort"] if include_comfort else 0.0))


def optimise(sys, p, plant, x0, d0, inp, sp_base, sup_base, ctx, *,
             block_h=2, shift_set=(-3.0, -2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5),
             # Include the full downward range: a boiler/heat-pump plan must be
             # able to select the low/off supply state, not only small trims.
             sup_delta=(-30, -20, -10, -8, -6, -4, -2, 0, 2, 4), sup_limits=(28.0, 55.0), fixed_zones=None,
             weights=None, passes=3, init=None, tau_d=6 * 3600.0, zone_offsets=(-0.5, 0.0, 0.5, 1.0)):
    """Coordinate descent over block-wise decisions (2 h blocks):
       shift  common setpoint shift (K) on every zone's baseline setpoint, kept inside the comfort band
       sup    supply (stooklijn) setpoint
       fan    ventilation level (%)                    when ctx["fan"] is set
       blind  blind position (%, 100 = open)           when ctx["blind"] is set
    ctx: pref/lower/upper (N, NC) temperatures of the controlled zones, price_eff (N), optional co2 / fan / blind models.
    A trial change in block b only re-simulates from the start of that block.
    init: decisions of an earlier solution to start from (warm start)."""
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    N = len(sup_base)
    # Validate before any candidate arithmetic can broadcast a narrow baseline
    # over all controlled zones.
    sp_base = _setpoint_matrix(sp_base, N)
    block_rows = float(block_h) * STEPS_PER_H
    bl = int(round(block_rows))
    if bl < 1 or abs(block_rows - bl) > 1e-9:
        raise ValueError("block_h must cover a whole number of 900 s model rows")
    nb = int(math.ceil(N / bl))
    fixed = np.zeros(NC, bool) if fixed_zones is None else np.asarray(fixed_zones, bool)
    fan, blind, co2 = ctx.get("fan"), ctx.get("blind"), ctx.get("co2")
    valve_mode = _valve_dynamics(plant) is not None
    # A scalar supply/pump trajectory is not a twozone valve command.  The
    # reduced simulator generates both from predicted temperatures instead.
    # When the circulation-pump PI controller is endogenous, the pump flow is
    # computed inside simulate(); any ctx actuator specification or
    # supply-derived on/off trajectory must be ignored as a decision variable.
    pump_mode = plant.get("pump_pi") is not None
    act_spec = None if (valve_mode or pump_mode) else ctx.get("actuator")
    off_supply = None if (valve_mode or pump_mode) else ctx.get("actuator_off_supply")
    control_lower = ctx.get("control_lower", ctx["lower"])
    control_upper = ctx.get("control_upper", ctx["upper"])
    command_official = _official_command_enabled(ctx)
    control_lower = _score_band_rows(control_lower, N, NC, "control_lower",
                                     allow_broadcast=not command_official,
                                     require_finite=True)
    control_upper = _score_band_rows(control_upper, N, NC, "control_upper",
                                     allow_broadcast=not command_official,
                                     require_finite=True)
    sp_lo = control_lower[:N] + THERMOSTAT_OFFSET
    # The bench supplies an explicit control_upper for the hard KPI band at
    # both ends of a held interval.  In that mode the upper bound is a real
    # constraint, not merely a preference that can be bypassed by the baseline.
    # Legacy callers without control_upper keep the established baseline
    # exception and their existing behaviour.
    explicit_control_upper = "control_upper" in ctx
    if explicit_control_upper:
        sp_hi = control_upper[:N] + THERMOSTAT_OFFSET
    else:
        sp_hi = np.maximum(control_upper[:N] + THERMOSTAT_OFFSET, sp_base)
    if ctx.get("sp_cap") is not None:
        # no pre-heating far above the normal setpoint (and none at all in sunny hours): the ATG upper limit
        # is ~25 °C in winter, which is allowed but not what anyone expects from their thermostat
        if explicit_control_upper:
            sp_hi = np.minimum(sp_hi, ctx["sp_cap"][:N])
        else:
            sp_hi = np.maximum(np.minimum(sp_hi, ctx["sp_cap"][:N]), sp_base)
    if np.any(sp_lo > sp_hi + 1e-9):
        raise ValueError("control comfort bands are empty after applying thermostat/cap limits")
    if explicit_control_upper and np.any(fixed):
        # Fixed zones cannot be used to bypass the same hard band either.
        fixed_base = sp_base[:, fixed]
        if np.any(fixed_base < sp_lo[:, fixed] - 1e-9) or np.any(fixed_base > sp_hi[:, fixed] + 1e-9):
            raise ValueError("a fixed zone baseline lies outside the hard control band")
    first = lambda arr, b: arr[min(b * bl, N - 1)]
    snap = lambda v, levels: float(min(levels, key=lambda L: abs(L - v)))

    dec = {"shift": np.zeros(nb), "sup": np.array([first(sup_base, b) for b in range(nb)], float), "zoff": np.zeros(NC)}
    if fan:
        dec["fan"] = np.array([snap(first(fan["base"], b), fan["levels"]) for b in range(nb)])
    if blind:
        dec["blind"] = np.array([snap(first(blind["base"], b), blind["levels"]) for b in range(nb)])
    if act_spec:
        levels = act_spec.get("levels", [0.0, 1.0])
        dec["actuator"] = np.array([snap(first(act_spec["base"], b), levels) for b in range(nb)])
    if init:
        for k, v in init.items():
            if k in dec and len(v) == len(dec[k]):
                dec[k] = np.array(v, float)

    def arrays(d, base=False):
        """Per-step setpoints, supply, fan and blinds for a set of block decisions (or the normal plan)."""
        if base:
            sp = sp_base
            su = np.clip(sup_base, *sup_limits)
        else:
            s = np.repeat(d["shift"], bl)[:N]
            sp = np.where(fixed[None, :], sp_base, np.clip(sp_base + s[:, None] + d["zoff"][None, :], sp_lo, sp_hi))
            su = np.clip(np.repeat(d["sup"], bl)[:N], *sup_limits)
        out = {"sp": sp, "sup": su}
        if act_spec:
            av = (np.asarray(act_spec["base"], float) if base
                  else np.repeat(d["actuator"], bl)[:N])
            out["actuator"] = np.clip(av, 0.0, 1.0)
        elif off_supply is not None:
            # The minimum supply is the documented off/low state of the FMU;
            # the pump/flow override makes that state physically real.
            out["actuator"] = (su > float(off_supply) + 1e-6).astype(float)
        if fan:
            f = fan["base"] if base else np.repeat(d["fan"], bl)[:N]
            out["fan"] = np.where(np.isnan(fan["fixed"]), f, fan["fixed"])
        if blind:
            b_ = blind["base"] if base else np.repeat(d["blind"], bl)[:N]
            out["blind"] = np.where(np.isnan(blind["fixed"]), b_, blind["fixed"])
        return out

    source_reference = bool(plant.get("source_q") is not None and NC == 1
                            and float(plant.get("storage_c", 0.0) or 0.0) > 0.0)

    def run(a, k0=0, prev=None, feedback=False):
        """Simulate from step k0, re-using prev (same decisions before k0).

        ``feedback`` is used only for the direct-source reference trajectory:
        its compressor follows the model-based heat request instead of being
        frozen at the last measured command.
        """
        ik = dict(inp)
        if valve_mode:
            # Never smuggle a measured future valve/pump trajectory in through
            # a generic input dictionary during a suffix simulation.
            for key in ("actuator", "valve_command", "pump_request",
                        "valve_filter_state", "pump_filter_state"):
                ik.pop(key, None)
        elif pump_mode:
            # The endogenous pump PI controller regenerates the flow; a
            # measured future actuator trajectory must not be replayed.
            ik.pop("actuator", None)
        Pfan = 0.0
        if fan:
            ik["Qv"], Pfan = fan_flow(fan, a["fan"])
        if blind:
            ik["Fsol"], ik["dH"] = blind_effect(blind, a["blind"], N)

        def simulate_plan(plant_arg, start_x, start_d, inputs, setpoints, supplies,
                          actuator_values=None):
            # Keep the legacy call shape for ordinary plans and test doubles.
            # Only a direct-source reference opts into feedback simulation.
            feedback_kw = {"feedback": True} if feedback else {}
            if actuator_values is not None:
                return simulate(sys, p, plant_arg, start_x, start_d, inputs, setpoints, supplies,
                                tau_d, actuator=actuator_values, **feedback_kw)
            return simulate(sys, p, plant_arg, start_x, start_d, inputs, setpoints, supplies,
                            tau_d, **feedback_kw)

        if k0:
            suffix_n = N - k0
            sliced = {}
            for key, value in ik.items():
                arr = np.asarray(value)
                if arr.ndim == 0:
                    sliced[key] = value
                    continue
                if len(arr) < N:
                    raise ValueError(f"suffix input {key} is shorter than the horizon")
                # Always select the same absolute time window, including when
                # the caller supplied a longer forecast array.  The pump
                # setpoint trajectory may carry an extra final end value
                # (length N+1); preserve it so the two-pass end-error estimate
                # keeps its trajectory endpoint in suffix simulations.
                if key == "pump_setpoint" and len(arr) == N + 1:
                    sliced[key] = arr[k0:k0 + suffix_n + 1]
                else:
                    sliced[key] = arr[k0:k0 + suffix_n]
            ik = sliced
            plant_k0 = plant
            emitter_tau = float(plant.get("emitter_tau", 0.0) or 0.0)
            if (float(plant.get("storage_c", 0.0)) > 0.0 or emitter_tau > 0.0
                    or plant.get("fcu_pi") is not None or pump_mode
                    or _fan_filter_rate(plant) is not None
                    or valve_mode):
                plant_k0 = dict(plant)
                if float(plant.get("storage_c", 0.0)) > 0.0:
                    initial_tw = (prev["Tw"][k0] if k0 < len(prev["Tw"]) else prev.get("Tw_end"))
                    if initial_tw is not None:
                        plant_k0["storage_T0"] = float(initial_tw)
                if plant.get("fcu_pi") is not None:
                    initial_pi = (prev["pi_integral"][k0] if k0 < len(prev.get("pi_integral", []))
                                  else prev.get("pi_integral_end"))
                    if initial_pi is not None:
                        plant_k0["pi_integral0"] = float(initial_pi)
                    if prev.get("pi_cool_integral") is not None:
                        initial_cool = (prev["pi_cool_integral"][k0]
                                        if k0 < len(prev["pi_cool_integral"])
                                        else prev.get("pi_cool_integral_end"))
                        if initial_cool is not None:
                            plant_k0["pi_cool_integral0"] = float(initial_cool)
                    if prev.get("cooling_mode") is not None:
                        initial_mode = (prev["cooling_mode"][k0]
                                        if k0 < len(prev["cooling_mode"])
                                        else prev.get("cooling_mode_end"))
                        if initial_mode is not None:
                            plant_k0["cooling_mode0"] = bool(initial_mode)
                if pump_mode:
                    initial_pump_pi = (prev["pump_integral"][k0]
                                       if k0 < len(prev.get("pump_integral", []))
                                       else prev.get("pump_integral_end"))
                    if initial_pump_pi is not None:
                        plant_k0["pump_integral0"] = float(initial_pump_pi)
                if _fan_filter_rate(plant) is not None:
                    initial_fan = prev.get("fan_filter_state")
                    fan_state = (initial_fan[k0] if initial_fan is not None and k0 < len(initial_fan)
                                 else prev.get("fan_filter_state_end"))
                    if fan_state is None:
                        raise ValueError("suffix simulation requires the FCU fan filter state")
                    plant_k0["fan_filter_state0"] = np.asarray(fan_state, float).copy()
                if emitter_tau > 0.0:
                    # Q[k0-1] is the actuator state at the end of the preceding
                    # step, i.e. the initial state for this suffix simulation.
                    plant_k0["emitter_q0"] = np.asarray(prev["Q"][k0 - 1], float).copy()
                if valve_mode:
                    initial_filter = (prev["valve_filter_state"][k0]
                                      if prev.get("valve_filter_state") is not None
                                      and k0 < len(prev["valve_filter_state"])
                                      else prev.get("valve_filter_state_end"))
                    initial_latch = (prev["valve_latch"][k0]
                                     if prev.get("valve_latch") is not None
                                     and k0 < len(prev["valve_latch"])
                                     else prev.get("valve_latch_end"))
                    initial_pump = (prev["pump_filter_state"][k0]
                                    if prev.get("pump_filter_state") is not None
                                    and k0 < len(prev["pump_filter_state"])
                                    else prev.get("pump_filter_state_end"))
                    if initial_filter is None or initial_latch is None or initial_pump is None:
                        raise ValueError("suffix simulation requires valve, latch and pump start states")
                    plant_k0 = _valve_plant_with_states(
                        plant_k0, initial_filter, initial_latch, initial_pump)
            actuator_values = (None if (valve_mode or pump_mode) else
                               (a["actuator"][k0:] if a.get("actuator") is not None else None))
            r = simulate_plan(plant_k0, prev["T"][k0],
                              np.asarray(d0) * math.exp(-k0 * DT / tau_d), ik,
                              a["sp"][k0:], a["sup"][k0:], actuator_values)
            res = {"T": np.vstack([prev["T"][:k0], r["T"]]), "Q": np.vstack([prev["Q"][:k0], r["Q"]]),
                   "Qp": np.vstack([prev["Qp"][:k0], r["Qp"]]),
                   "P": np.concatenate([prev["P"][:k0], r["P"]]), "Tw": np.concatenate([prev["Tw"][:k0], r["Tw"]])}
            if valve_mode:
                # Boundary traces have N+1 rows; interval channels have N.
                # Concatenate at the same absolute boundary, never at a
                # measured future valve/pump row.
                for key in ("valve_filter_state", "valve_latch", "pump_filter_state"):
                    if r.get(key) is not None or prev.get(key) is not None:
                        if prev.get(key) is not None:
                            before = prev[key][:k0]
                        else:
                            before = np.repeat(r[key][:1], k0, axis=0)
                        res[key] = np.concatenate([before, r[key]], axis=0)
                for key in ("actuator", "valve_command", "valve_actual", "valve_phi",
                            "valve_flow", "pump_request", "pump_flow", "pump_flow_normalized"):
                    if r.get(key) is not None or prev.get(key) is not None:
                        if prev.get(key) is not None:
                            before = prev[key][:k0]
                        else:
                            before = np.zeros((k0,) + np.asarray(r[key]).shape[1:],
                                              dtype=np.asarray(r[key]).dtype)
                        res[key] = np.concatenate([before, r[key]], axis=0)
                for key in ("valve_filter_state_end", "valve_latch_end", "valve_actual_end",
                            "valve_phi_end", "valve_command_end", "pump_filter_state_end",
                            "pump_flow_end", "pump_request_end", "valve_state_end"):
                    if r.get(key) is not None:
                        res[key] = r[key]
            # Preserve split thermal/electric FCU channels across block suffixes;
            # otherwise later candidates silently fall back to net room heat.
            for key in ("Qheat", "Qcool", "Pheat", "Pcool"):
                if r.get(key) is not None or prev.get(key) is not None:
                    res[key] = np.concatenate([
                        np.asarray(prev.get(key, np.zeros_like(prev["P"][:k0])), float)[:k0],
                        np.asarray(r.get(key, np.zeros(len(r["P"]))), float)])
            if r.get("Pfan") is not None or prev.get("Pfan") is not None:
                res["Pfan"] = np.concatenate([
                    np.asarray(prev.get("Pfan", np.zeros(k0)), float)[:k0],
                    np.asarray(r.get("Pfan", np.zeros(len(r["P"]))), float)])
            if r.get("Tw_end") is not None:
                res["Tw_end"] = r["Tw_end"]
            if r.get("pi_integral") is not None or prev.get("pi_integral") is not None:
                res["pi_integral"] = np.concatenate([prev["pi_integral"][:k0], r["pi_integral"]])
                res["pi_integral_end"] = r.get("pi_integral_end")
            if r.get("pump_integral") is not None or prev.get("pump_integral") is not None:
                before_pump = (prev["pump_integral"][:k0] if prev.get("pump_integral") is not None
                               else np.full(k0, r["pump_integral"][0], float))
                res["pump_integral"] = np.concatenate([before_pump, r["pump_integral"]])
                res["pump_integral_end"] = r.get("pump_integral_end")
            if r.get("pump_flow") is not None or prev.get("pump_flow") is not None:
                before_flow = (prev["pump_flow"][:k0] if prev.get("pump_flow") is not None
                               else np.zeros(k0, float))
                res["pump_flow"] = np.concatenate([before_flow, r["pump_flow"]])
            for key, end_key, dtype in (("pi_cool_integral", "pi_cool_integral_end", float),
                                        ("cooling_mode", "cooling_mode_end", bool)):
                if r.get(key) is not None or prev.get(key) is not None:
                    before = (prev[key][:k0] if prev.get(key) is not None
                              else np.full(k0, r[key][0], dtype=dtype))
                    res[key] = np.concatenate([before, r[key]])
                if r.get(end_key) is not None:
                    res[end_key] = r[end_key]
            if r.get("fan_filter_state") is not None or prev.get("fan_filter_state") is not None:
                before = (prev["fan_filter_state"][:k0] if prev.get("fan_filter_state") is not None
                          else np.tile(np.asarray(r["fan_filter_state"][0], float), (k0, 1)))
                res["fan_filter_state"] = np.vstack([before, r["fan_filter_state"]])
            if r.get("fan_filter_state_end") is not None:
                res["fan_filter_state_end"] = np.asarray(r["fan_filter_state_end"], float).copy()
            if r.get("fan_flow") is not None or prev.get("fan_flow") is not None:
                res["fan_flow"] = np.concatenate([
                    np.asarray(prev.get("fan_flow", np.zeros(k0)), float)[:k0],
                    np.asarray(r.get("fan_flow", np.zeros(len(r["P"]))), float)])
            if r.get("emitter_q_end") is not None:
                res["emitter_q_end"] = r["emitter_q_end"]
            if r.get("Qsrc") is not None and prev.get("Qsrc") is not None:
                res["Qsrc"] = np.concatenate([prev["Qsrc"][:k0], r["Qsrc"]])
        else:
            actuator_values = None if (valve_mode or pump_mode) else a.get("actuator")
            res = simulate_plan(plant, x0, d0, ik, a["sp"], a["sup"], actuator_values)
        if fan is not None:
            ventilation = np.asarray(Pfan, float)
            if ventilation.ndim == 0:
                ventilation = np.full(N, float(ventilation))
            addition = np.zeros(N)
            addition[k0:] = ventilation[k0:]
            res["Pfan"] = np.asarray(res.get("Pfan", 0.0), float) + addition
        elif "Pfan" not in res:
            res["Pfan"] = np.zeros(N)
        if co2:
            qv = (ik["Qv"] if not k0 else fan_flow(fan, a["fan"])[0]) if fan else _fcu_vector(inp["Qv"], N, "Qv")
            if k0 and prev.get("C") is not None:
                c = co2_sim(prev["C"][k0], co2["E"][k0:N], qv[k0:], co2["qinf"], co2["V"], co2["cout"])
                res["C"] = np.concatenate([prev["C"][:k0], c])
            else:
                res["C"] = co2_sim(co2["C0"], co2["E"][:N], qv, co2["qinf"], co2["V"], co2["cout"])
        return res

    # terminal value: heat left in the building at the end of the horizon (relative to the baseline plan)
    # is worth what it would cost to deliver later, discounted for losses. Without this the plan
    # "coasts" into the end of the horizon because the future after it is free.
    base_a = arrays(dec, base=True)
    base_res = run(base_a, feedback=source_reference)
    terminal_guard = bool(ctx.get("terminal_comfort_guard", False))

    def terminal_comfort_ok(res):
        """Whether the endpoint is inside every official scored band.

        The official view includes passive measured rooms, while legacy callers
        retain their controlled-zone view.  A relative tail cost is meaningful
        only when the reference terminal
        state is feasible.  Otherwise a candidate can look better merely by
        removing heat from an already overheated reference model.
        """
        if not terminal_guard:
            return True
        T_score, lo_all, hi_all = _comfort_score_view(
            ctx, np.asarray(res["T"], float)[1:], for_guard=True
        )
        if not len(T_score):
            return False
        end, lo, hi = T_score[-1], lo_all[-1], hi_all[-1]
        return bool(np.all(np.isfinite(end)) and np.all(np.isfinite(lo))
                    and np.all(np.isfinite(hi)) and np.all(end >= lo - 1e-9)
                    and np.all(end <= hi + 1e-9))

    def endpoint_comfort_ok(res):
        """Whether ALL weighted control-interval endpoints are inside the KPI band.

        The bench scores comfort at control-interval endpoints (``comfort_weight``
        is non-zero only at those rows).  When ``terminal_comfort_guard`` is set,
        the same hard KPI band applies at every weighted endpoint inside the
        horizon, not only at the final tail boundary.
        """
        if not terminal_guard:
            return True
        T_all = np.asarray(res["T"], float)[1:]
        T, lo, hi = _comfort_score_view(ctx, T_all, for_guard=True)
        cw = ctx.get("comfort_weight")
        if cw is None:
            if _official_guard_enabled(ctx):
                raise ValueError("official endpoint guard requires explicit comfort weights")
            return True  # no endpoint weighting: only the tail guard applies
        cw = np.asarray(cw, float).reshape(-1)
        if len(cw) < len(T):
            raise ValueError("comfort_weight forecast is shorter than the simulated trajectory")
        cw = cw[:len(T)]
        if not np.all(np.isfinite(cw)) or np.any(cw < 0.0):
            raise ValueError("comfort_weight must be finite and non-negative")
        mask = cw > 0
        if not np.any(mask):
            if _official_guard_enabled(ctx):
                raise ValueError("official endpoint guard requires at least one scored endpoint")
            return True
        T_ep = T[mask]
        lo_ep = lo[mask]
        hi_ep = hi[mask]
        return bool(np.all(np.isfinite(T_ep)) and np.all(np.isfinite(lo_ep))
                    and np.all(np.isfinite(hi_ep))
                    and np.all(T_ep >= lo_ep - 1e-9)
                    and np.all(T_ep <= hi_ep + 1e-9))

    # Mutable guard state: the hard endpoint constraint can be disabled
    # mid-optimisation when no feasible candidate exists (capacity-limited
    # cold snap), falling back to the soft penalty in plan_terms.
    # Issue #55: a hard KPI-band constraint at every horizon endpoint blocks
    # beneficial coasting inside the allowed comfort margin and sharply reduces
    # energy/cost savings (heatpump short -40% -> -6%).  Keep the established
    # soft in-horizon penalty and the hard tail guard only; endpoint hard guard
    # is disabled pending a model-fidelity fix rather than a comfort override.
    guard_state = {"endpoint_active": False, "any_finite": False}

    base_terminal_ok = terminal_comfort_ok(base_res)
    initial_res = run(arrays(dec))
    initial_terminal_ok = terminal_comfort_ok(initial_res)
    # Keep the measured comfort band unchanged.  If the reference model cannot
    # reach it, that is a model/validation defect to surface, not a reason to
    # silently reward underheating by moving the KPI threshold downwards.
    ctx = dict(ctx, lower=ctx["lower"][:N])
    # A finite reference tail values the state at the horizon end with the
    # same dynamics as the plan.  The default is one daily cycle, never a
    # case-specific tau/threshold.  Explicit tail arrays can be supplied by
    # the bench; otherwise extend_inputs repeats the last 24 h in a documented
    # zero-order-hold fashion.
    tail_n = max(1, int(ctx.get("tail_n", min(24 * STEPS_PER_H, N))))

    def after_horizon(values):
        arr = np.asarray(values, float)
        return extend_inputs({"x": arr}, N + tail_n)["x"][N:]

    if ctx.get("tail_inp") is not None:
        tail_inp = {k: np.asarray(v, float) for k, v in ctx["tail_inp"].items()}
        if any(len(v) < tail_n for v in tail_inp.values()):
            raise ValueError("explicit tail_inp is shorter than tail_n")
        tail_inp = {k: v[:tail_n] for k, v in tail_inp.items()}
    else:
        tail_inp = {k: v[N:] for k, v in extend_inputs(inp, N + tail_n).items()}

    def tail_array(key, fallback):
        value = ctx.get(key)
        if value is not None:
            arr = np.asarray(value, float)
            if len(arr) < tail_n:
                raise ValueError(f"explicit {key} is shorter than tail_n")
            return arr[:tail_n]
        return after_horizon(fallback)

    tail_sp = tail_array("tail_sp", base_a["sp"])
    tail_sup = tail_array("tail_sup", base_a["sup"])
    if act_spec:
        # Match arrays(): an explicitly deployable actuator takes precedence
        # over the supply-derived fallback.  This matters when a boiler pump
        # and a supply-temperature actuator are controlled independently.
        tail_actuator = tail_array("tail_actuator", base_a.get("actuator"))
    elif off_supply is not None:
        # For a non-override pump the supply-derived on/off trajectory is
        # deployable by construction; never substitute a future measurement.
        tail_actuator = (tail_sup > float(off_supply) + 1e-6).astype(float)
    else:
        tail_actuator = None
    # A direct compressor trace is an open-loop plant input, not a reference
    # controller.  Use feedback in the terminal tail so different terminal
    # states are compared under the same comfort-following policy.
    source_tail = bool(plant.get("source_q") is not None and NC == 1
                       and float(plant.get("storage_c", 0.0) or 0.0) > 0.0)
    if source_tail:
        tail_actuator = None
    tail_fan = tail_array("tail_fan", base_a.get("fan")) if fan else None
    tail_blind = tail_array("tail_blind", base_a.get("blind")) if blind else None
    official = ctx.get("score_map") is not None
    try:
        control_substeps = float(ctx.get("control_substeps", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("control_substeps must be a positive integer") from exc
    if (not math.isfinite(control_substeps) or control_substeps < 1
            or control_substeps != math.floor(control_substeps)):
        raise ValueError("control_substeps must be a positive integer")
    if official and ctx.get("comfort_weight") is None:
        raise ValueError("official optimise requires an explicit comfort_weight grid")
    if (official and control_substeps > 1 and ctx.get("tail_comfort_weight") is None):
        raise ValueError("block-aggregated official optimise requires tail_comfort_weight")
    tail_ctx = dict(ctx)
    if ctx.get("tail_comfort_weight") is not None:
        tail_ctx["comfort_weight"] = tail_array("tail_comfort_weight", np.ones(tail_n))
    elif "comfort_weight" in ctx:
        # A caller that supplied horizon-only endpoint weights must not reuse
        # them with a different tail length.  The tail defaults to all steps.
        tail_ctx["comfort_weight"] = np.ones(tail_n)
    for key in ("pref", "lower", "upper", "warm"):
        if ctx.get(key) is not None:
            tail_ctx[key] = tail_array("tail_" + key, ctx[key])
    if ctx.get("score_map") is not None:
        # Official scoring needs its own tail resource bands.  Reusing the
        # horizon's last band would silently change the KPI at the year
        # boundary or during a setpoint transition.
        for key in ("score_lower", "score_upper"):
            tail_key = "tail_" + key
            if tail_key not in ctx:
                raise ValueError(f"official scoring requires {tail_key}")
            tail_ctx[key] = tail_array(tail_key, ctx[key])
    tail_ctx["price_eff"] = tail_array("tail_price_eff", ctx["price_eff"])
    if ctx.get("price_gas") is not None:
        tail_ctx["price_gas"] = tail_array("tail_price_gas", ctx["price_gas"])

    d_end = np.asarray(d0, float) * math.exp(-N * DT / tau_d)

    def water_end(res):
        if res.get("Tw_end") is not None:
            return float(res["Tw_end"])
        # ``Tw[-1]`` is the water temperature at the start of the last step,
        # not at its end.  Never substitute it for Tw_end: storage simulations
        # return Tw_end explicitly, and a missing value must be an error rather
        # than a silently mistimed terminal state.
        return None

    def emitter_end(res):
        if res.get("emitter_q_end") is not None:
            return np.asarray(res["emitter_q_end"], float).copy()
        if float(plant.get("emitter_tau", 0.0) or 0.0) > 0.0 and res.get("Q") is not None and len(res["Q"]):
            # Q[-1] is the actuator heat at the end of the last horizon step.
            return np.asarray(res["Q"][-1], float).copy()
        return None

    def pi_end(res):
        if res.get("pi_integral_end") is not None:
            return float(res["pi_integral_end"])
        if plant.get("fcu_pi") is not None:
            raise ValueError("FCU PI simulation did not return pi_integral_end")
        return None

    def pump_end(res):
        if plant.get("pump_pi") is not None:
            if res.get("pump_integral_end") is None:
                raise ValueError("pump PI simulation did not return pump_integral_end")
            return float(res["pump_integral_end"])
        return None

    def pi_cool_end(res):
        if plant.get("fcu_pi") is not None and plant["fcu_pi"].get("cool") is not None:
            if res.get("pi_cool_integral_end") is None:
                raise ValueError("two-PI simulation did not return pi_cool_integral_end")
            return float(res["pi_cool_integral_end"])
        return None

    def cooling_mode_end_state(res):
        if plant.get("fcu_pi") is not None and plant["fcu_pi"].get("cool") is not None:
            if res.get("cooling_mode_end") is None:
                raise ValueError("two-PI simulation did not return cooling_mode_end")
            return bool(res["cooling_mode_end"])
        return None

    def fan_filter_end(res):
        if _fan_filter_rate(plant) is not None:
            if res.get("fan_filter_state_end") is None:
                raise ValueError("FCU simulation did not return fan_filter_state_end")
            return np.asarray(res["fan_filter_state_end"], float).copy()
        return None

    def valve_end_states(res):
        if not valve_mode:
            return None
        state = res.get("valve_state_end") or {}
        filter_state = res.get("valve_filter_state_end")
        latch_state = res.get("valve_latch_end")
        pump_state = res.get("pump_filter_state_end")
        if filter_state is None:
            filter_state = state.get("filter")
        if latch_state is None:
            latch_state = state.get("latch")
        if pump_state is None:
            pump_state = state.get("pump_filter")
        if filter_state is None or latch_state is None or pump_state is None:
            raise ValueError("valve simulation did not return all terminal dynamic states")
        return {"filter": np.asarray(filter_state, float).copy(),
                "latch": np.asarray(latch_state, bool).copy(),
                "pump_filter": np.asarray(pump_state, float).copy()}

    tail_cache = {}

    def tail_cost(res):
        tw = water_end(res)
        eq = emitter_end(res)
        pi_end_value = pi_end(res)
        pump_end_value = pump_end(res)
        cool_end_value = pi_cool_end(res)
        mode_end_value = cooling_mode_end_state(res)
        fan_state_value = fan_filter_end(res)
        valve_state_value = valve_end_states(res)
        valve_cache_value = None
        if valve_state_value is not None:
            valve_cache_value = (
                tuple(np.round(np.asarray(valve_state_value["filter"], float).ravel(), 8)),
                tuple(bool(v) for v in valve_state_value["latch"]),
                tuple(np.round(np.asarray(valve_state_value["pump_filter"], float).ravel(), 8)))
        # Many coordinate candidates converge to the same terminal state.  Cache
        # that pure calculation; rounding only removes numerical noise far below
        # the cost tolerance used by the optimiser.  Both PI integrators, the
        # hysteresis latch and all valve/pump states are part of that state.
        key = (tuple(np.round(np.asarray(res["T"][-1], float), 8)),
               None if tw is None else round(float(tw), 8),
               None if eq is None else tuple(np.round(eq, 8)),
               None if pi_end_value is None else round(pi_end_value, 8),
               None if pump_end_value is None else round(pump_end_value, 8),
               None if cool_end_value is None else round(cool_end_value, 8),
               mode_end_value,
               None if fan_state_value is None else tuple(np.round(fan_state_value, 8)),
               valve_cache_value)
        if key not in tail_cache:
            tail_cache[key] = tail_cost_to_go(
                sys, p, plant, res["T"][-1], d_end, tw, tail_inp, tail_sp, tail_sup,
                tail_ctx, weights=w, fan_pct=tail_fan, blind_pos=tail_blind, tau_d=tau_d,
                include_comfort=not terminal_guard_active, emitter_q_end=eq, actuator_tail=tail_actuator,
                pi_integral_end=pi_end_value, pi_cool_integral_end=cool_end_value,
                cooling_mode_end=mode_end_value, fan_filter_state_end=fan_state_value,
                feedback=source_tail, valve_state_end=valve_state_value,
                pump_integral_end=pump_end_value)
        return tail_cache[key]

    tail_scale = float(w["w_term"]) * float(ctx.get("term_scale", 1.0))
    if terminal_guard and (not base_terminal_ok or not initial_terminal_ok):
        # Never price a difference against an infeasible reference or starting
        # plan.  The optimizer remains usable without a terminal term; the bench
        # logs this explicitly instead of inventing a reward for heat depletion.
        tail_scale = 0.0
    terminal_guard_active = bool(terminal_guard and tail_scale != 0
                                 and base_terminal_ok and initial_terminal_ok)
    terminal_guard_error = None
    base_tail_cost = 0.0
    if tail_scale != 0:
        try:
            base_tail_cost = tail_cost(base_res)
            if terminal_guard_active and not _finite(base_tail_cost):
                terminal_guard_error = "baseline tail violates the comfort band"
            if terminal_guard_active:
                initial_tail_cost = tail_cost(initial_res)
                if not _finite(initial_tail_cost):
                    terminal_guard_error = "initial plan tail violates the comfort band"
            if terminal_guard_active and terminal_guard_error is not None:
                tail_scale = 0.0
                terminal_guard_active = False
                base_tail_cost = 0.0
        except Exception as err:  # noqa: BLE001
            if not terminal_guard_active:
                raise
            terminal_guard_error = str(err)
            tail_scale = 0.0
            terminal_guard_active = False
            base_tail_cost = 0.0
    # The separate move/preheat regularisation is retained for compatibility;
    # it is not used to calculate the terminal value.
    tau_mass_h = ctx.get("tau_mass_h")
    if tau_mass_h is None:
        tau_mass_h = mass_tau_h(p)
    light = min(1.0, max(0.0, 1.0 - float(tau_mass_h) / TAU_HEAVY_H))

    def moves(d):
        """Penalty for changes between blocks and for per-zone offsets (EUR)."""
        m = w["w_move"] * (np.abs(np.diff(d["sup"])).sum() + 5 * np.abs(np.diff(d["shift"])).sum() + 2 * np.abs(d["zoff"]).sum())
        if act_spec:
            m += w.get("w_move_actuator", w["w_move"]) * float(np.abs(np.diff(d["actuator"])).sum())
        if fan:
            # only increases are penalised: a level the plan comes DOWN from must not be sticky
            # (the energy saved by lowering the fan is smaller than the move penalty, so a wrong
            # high level would otherwise survive every warm start)
            m += w["w_move_fan"] * float(np.maximum(np.diff(d["fan"]), 0.0).sum()) / 20.0
        if blind:
            m += w["w_move_blind"] * np.count_nonzero(np.diff(d["blind"]))
        return float(m)

    def total(d, res):
        """Total cost of a plan: criteria terms, terminal value, move and preheat penalties."""
        t = plan_terms(res, ctx, w)
        if terminal_guard_active and not terminal_comfort_ok(res):
            # With a feasible reference, an infeasible candidate must not win
            # by exploiting a fictional terminal credit.
            return float("inf"), t, 0.0
        if guard_state["endpoint_active"] and not endpoint_comfort_ok(res):
            # Hard KPI band at every weighted control-interval endpoint.  If
            # no feasible candidate exists, the optimisation loop disables
            # this guard and falls back to the soft penalty in plan_terms.
            return float("inf"), t, 0.0
        tail_value = tail_cost(res) if tail_scale != 0 else 0.0
        if terminal_guard_active and not _finite(tail_value):
            return float("inf"), t, 0.0
        term = tail_scale * (tail_value - base_tail_cost) if tail_scale != 0 else 0.0
        pre = w.get("w_preheat", 0.0) * light * (float(np.maximum(d["shift"], 0.0).sum())
                                                 + float(np.maximum(d["zoff"], 0.0).sum()))
        return t["totaal"] + term + moves(d) + pre, t, term

    cur_res = initial_res
    best = total(dec, cur_res)[0]
    guard_state["any_finite"] = _finite(best)
    n_eval = 1

    def candidates(var, b, pass_no):
        """Values to try for one decision in one block (all on the first pass, neighbours later)."""
        if var == "sup":
            base = first(sup_base, b)
            opts = sorted({float(np.clip(base + c, *sup_limits)) for c in sup_delta}
                          | {float(sup_limits[0]), float(sup_limits[1])})
        elif var == "shift":
            if fixed.all():
                return []
            opts = list(shift_set)
        elif var == "actuator":
            opts = list(act_spec.get("levels", [0.0, 1.0]))
        elif var == "fan":
            sl = slice(b * bl, min(N, (b + 1) * bl))
            if not np.isnan(fan["fixed"][sl]).any():
                return []
            opts = list(fan["levels"])
        else:
            sl = slice(b * bl, min(N, (b + 1) * bl))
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

    order = (["sup", "shift"] + (["actuator"] if act_spec else [])
             + (["fan"] if fan else []) + (["blind"] if blind else []))
    for pass_no in range(passes):
        changed = False
        # global moves first: the same offset for every block (a level change that only pays off as a whole
        # is never found block by block, because each single block pays the move penalty twice)
        for var, opts in (("shift", shift_set if not fixed.all() else ()), ("sup", sup_delta)):
            for v in opts:
                trial = {k: a.copy() for k, a in dec.items()}
                if var == "sup":
                    trial["sup"] = np.clip(np.array([first(sup_base, b) for b in range(nb)]) + v, *sup_limits)
                else:
                    trial["shift"] = np.full(nb, float(v))
                if np.allclose(trial[var], dec[var]):
                    continue
                res = run(arrays(trial))
                c = total(trial, res)[0]
                if _finite(c):
                    guard_state["any_finite"] = True
                n_eval += 1
                if c < best - 1e-5:
                    best, dec, cur_res, changed = c, trial, res, True
        # Joint global moves: preheating can pay only as a combination of a
        # setpoint shift and a supply change.  Evaluating them separately can
        # leave coordinate descent in a local optimum even with a correct
        # cost-to-go.  These are general moves, not case-specific candidates.
        if pass_no == 0 and tail_scale != 0 and not fixed.all():
            for shift_v in shift_set:
                if shift_v == 0:
                    continue
                for sup_v in sup_delta:
                    if sup_v == 0:
                        continue
                    trial = {k: a.copy() for k, a in dec.items()}
                    trial["shift"] = np.full(nb, float(shift_v))
                    trial["sup"] = np.clip(np.array([first(sup_base, b) for b in range(nb)]) + sup_v,
                                           *sup_limits)
                    res = run(arrays(trial))
                    c = total(trial, res)[0]
                    if _finite(c):
                        guard_state["any_finite"] = True
                    n_eval += 1
                    if c < best - 1e-5:
                        best, dec, cur_res, changed = c, trial, res, True
        # per zone a fixed extra offset over the whole horizon: a zone that cannot keep up (small emitter) can be
        # raised without lifting every other room with it
        for z in range(NC):
            if fixed[z]:
                continue
            for v in zone_offsets:
                if abs(v - dec["zoff"][z]) < 1e-6:
                    continue
                trial = {k: a.copy() for k, a in dec.items()}
                trial["zoff"][z] = v
                res = run(arrays(trial))
                c = total(trial, res)[0]
                if _finite(c):
                    guard_state["any_finite"] = True
                n_eval += 1
                if c < best - 1e-5:
                    best, dec, cur_res, changed = c, trial, res, True
        if act_spec and pass_no == 0:
            base_blocks = np.asarray(act_spec["base"])[[min(b * bl, N - 1) for b in range(nb)]]
            levels = act_spec.get("levels", [0.0, 1.0])
            # The baseline profile is a reference candidate, not a new set of
            # actuator levels: snap it so fractional source/fan commands cannot
            # leak into the plant through the global move.
            base_blocks = np.array([snap(float(v), levels) for v in base_blocks])
            for cand in [base_blocks] + [np.full(nb, float(level)) for level in levels]:
                trial = {k: a.copy() for k, a in dec.items()}
                trial["actuator"] = np.array(cand, float)
                if np.allclose(trial["actuator"], dec["actuator"]):
                    continue
                res = run(arrays(trial))
                c = total(trial, res)[0]
                if _finite(c):
                    guard_state["any_finite"] = True
                n_eval += 1
                if c < best - 1e-5:
                    best, dec, cur_res, changed = c, trial, res, True
        if fan and pass_no == 0:
            # a fan level that only pays off as a whole (coming down from a wrong 100 %, for
            # instance) is never found block by block: every single block pays the move penalty
            # at its borders. So try, for ALL blocks at once, the need-based base pattern and
            # every constant level - exactly like the global sup / shift moves above.
            base_blocks = np.asarray(fan["base"])[[min(b * bl, N - 1) for b in range(nb)]]
            for cand in [base_blocks] + [np.full(nb, float(L)) for L in fan["levels"]]:
                trial = {k: a.copy() for k, a in dec.items()}
                trial["fan"] = np.array(cand, float)
                if np.allclose(trial["fan"], dec["fan"]):
                    continue
                res = run(arrays(trial))
                c = total(trial, res)[0]
                if _finite(c):
                    guard_state["any_finite"] = True
                n_eval += 1
                if c < best - 1e-5:
                    best, dec, cur_res, changed = c, trial, res, True
        for b in range(nb):
            k0 = b * bl
            for var in order:
                for v in candidates(var, b, pass_no):
                    if abs(v - dec[var][b]) < 1e-6:
                        continue
                    trial = {k: a.copy() for k, a in dec.items()}
                    trial[var][b] = v
                    res = run(arrays(trial), k0, cur_res)
                    c = total(trial, res)[0]
                    if _finite(c):
                        guard_state["any_finite"] = True
                    n_eval += 1
                    if c < best - 1e-5:
                        best, dec, cur_res, changed = c, trial, res, True
        if pass_no == 0 and guard_state["endpoint_active"] and not guard_state["any_finite"]:
            # No feasible candidate was found among all first-pass moves:
            # the hard KPI-band endpoint constraint is capacity-limited and
            # impossible (cold snap).  Fall back to the soft penalty in
            # plan_terms instead of returning inf for every candidate.
            guard_state["endpoint_active"] = False
            best = total(dec, cur_res)[0]
            guard_state["any_finite"] = _finite(best)
        if not changed:
            break
    a = arrays(dec)
    res = run(a)
    cost, terms, term = total(dec, res)
    base_terms = plan_terms(base_res, ctx, w)
    return {"sp": a["sp"], "sup": a["sup"], "actuator": a.get("actuator"),
            "fan": a.get("fan"), "blind": a.get("blind"), "res": res,
            "cost": cost, "terms": terms, "terminal": term, "base_terms": base_terms,
            "terminal_guard": terminal_guard, "terminal_enabled": bool(terminal_guard_active),
            "terminal_base_feasible": bool(base_terminal_ok),
            "terminal_start_feasible": bool(initial_terminal_ok),
            "terminal_guard_error": terminal_guard_error,
            "endpoint_guard_active": bool(guard_state["endpoint_active"]),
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
