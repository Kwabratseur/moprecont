"""Constants for the Home Heating MPC integration (HACS transition skeleton)."""
from datetime import timedelta

DOMAIN = "mpc_heating"
DEFAULT_NAME = "HeatMind"   # config-entry default name; domain stays mpc_heating (switch.mpc_heating_active is the AppDaemon hacs_marker)
# data format the dashboard reads (status attributes + mpc.json). Bump on a breaking change in
# their shape; heatmind-dashboard knows which range it understands and warns outside it.
API_VERSION = 2
SOURCE_LABEL = "mpc_heating (HACS)"   # bron-label op sensoren + mpc.json/live.json, zodat HACS- vs AppDaemon-status te onderscheiden is

SCAN_INTERVAL = timedelta(minutes=15)   # full MPC cycle (later phase; the skeleton only snapshots)
LIVE_INTERVAL = timedelta(seconds=60)    # near-realtime diagnostics, like live.json in the AppDaemon app

# top-level config-entry keys
CONF_ROOMS = "rooms"            # list of room dicts from the per-room wizard steps
CONF_HOUSE = "house"            # {floor_envelope, calibration, attic: [sensor, ...]}
CONF_T_OUT = "t_out"            # outdoor temperature sensor (optional)
CONF_HP_POWER = "hp_power"      # heat-pump power sensor (optional)
CONF_PRICE = "price"            # dynamic energy price sensor (optional)

# extended entity keys (wizard/options step "advanced"); consumed by health.detect() and the engine
CONF_T_OUT_FALLBACK = "t_out_fallback"            # reserve outdoor temperature sensor
CONF_WEATHER = "weather"                          # weather entity with hourly forecast
CONF_HP_CAPACITY_KW = "hp_capacity_kw"            # heat-pump thermal capacity (number/sensor, kW)
CONF_HP_OUTLET = "hp_outlet"                      # supply (aanvoer) temperature sensor
CONF_HP_COMPRESSOR = "hp_compressor"              # compressor frequency sensor
CONF_SUPPLY_SETPOINT = "supply_setpoint"          # writable supply setpoint (number)
CONF_SUPPLY_BASELINE = "supply_baseline"          # weather-dependent baseline sensor
CONF_DHW = "dhw"                                  # tap-water signal (binary_sensor)
CONF_SOLCAST_NOW = "solcast_now"                  # PV forecast sensor (e.g. solcast)
CONF_INTERNAL_GAINS = "internal_gains"            # internal gains sensor (W)
CONF_MASTER = "master"                            # master thermostat (climate/switch)
CONF_BATTERY_SOC = "battery_soc"                  # home battery SoC sensor
CONF_BATTERY_CAPACITY_KWH = "battery_capacity_kwh"  # home battery capacity (kWh, plain number)
CONF_PRICE_FALLBACK = "price_fallback"            # reserve price sensor
CONF_PRESENCE = "presence"                        # who can tell (person/binary_sensor/input_boolean/device_tracker): any of them home = home
CONF_PRESENCE_OVERRIDE = "presence_override"      # the switch "somebody is home" (input_boolean/switch): on counts as one more resident
CONF_HOLIDAY_CALENDAR = "holiday_calendar"      # optional calendar.*: an event running now = away
CONF_PRESENCE_AWAY_K = "presence_away_k"          # setpoint drop (K) when nobody is home (plain number)
CONF_PRESENCE_AWAY_HOURS = "presence_away_hours"  # default duration (h) of the "I'm away" button
CONF_PRESENCE_PREDICT = "presence_predict"        # use learned presence prediction when live state is unknown
CONF_WAKE_ENTITY = "wake_entity"                  # heat-pump setpoint entity to nudge when stale/unavailable
CONF_CV_FLOW = "cv_flow"                          # CV water flowing: pump/flow binary or flow rate (L/h, m³/h, …)
CONF_WAKE_IN_SHADOW = "wake_in_shadow"            # also wake while in shadow mode
CONF_VENTILATION = "ventilation"                  # ventilation airflow sensor (m³/h)
CONF_SOLAR_GAIN = "solar_gain"                    # measured solar gain through the windows (W), optional
CONF_INTERNAL_GAINS_MAX = "internal_gains_max"    # cap (W) for the internal-gains input (plausibility guard)
CONF_SOLCAST_DAYS = "solcast_days"                # Solcast day sensors with detailedForecast p10/p50/p90 (7-day outlook)
CONF_DHW_TANK = "dhw_tank"                        # hot-water tank temperature sensor (°C), optional
CONF_WATER_METER = "water_meter"                  # whole-house cold-water meter (m³/L total, or L/min flow), optional
CONF_WATER_TANK_L = "water_tank_l"                # hot-water tank volume (L) for the hot-share estimate
CONF_WATER_COLD_C = "water_cold_c"                # inlet water temperature (°C)

# entity keys of the "advanced" step, with the HA domains offered in the selector
# the heat source, whatever it runs on (sources.py): its own meter, burner level (%) and burner on/off, its rated heat
# output, the energy in a m³ of gas, and the price of its fuel (a sensor, or a fixed one per m³ of gas or GJ of heat)
CONF_SOURCE_METER = "source_meter"
CONF_SOURCE_LEVEL = "source_level"
CONF_SOURCE_ON = "source_on"
CONF_SOURCE_MAX_KW = "source_max_kw"
CONF_GAS_KWH_M3 = "gas_kwh_m3"
CONF_PRICE_GAS = "price_gas"
CONF_FUEL_PRICE = "fuel_price"
ADVANCED_ENTITIES = [CONF_T_OUT_FALLBACK, CONF_WEATHER, CONF_HP_CAPACITY_KW, CONF_HP_OUTLET,
                     CONF_HP_COMPRESSOR, CONF_SUPPLY_SETPOINT, CONF_SUPPLY_BASELINE, CONF_DHW,
                     CONF_SOLCAST_NOW, CONF_SOLAR_GAIN, CONF_VENTILATION, CONF_MASTER, CONF_BATTERY_SOC,
                     CONF_PRICE_FALLBACK, CONF_PRESENCE, CONF_PRESENCE_OVERRIDE, CONF_WAKE_ENTITY, CONF_CV_FLOW,
                     CONF_DHW_TANK, CONF_WATER_METER, CONF_SOURCE_METER, CONF_SOURCE_LEVEL, CONF_SOURCE_ON, CONF_PRICE_GAS]
# entity keys that take several entities (stored as a list; an old single string is still accepted)
ADVANCED_MULTI = [CONF_INTERNAL_GAINS, CONF_SOLCAST_DAYS, CONF_PRESENCE, CONF_T_OUT_FALLBACK, CONF_PRICE_FALLBACK]
ADVANCED_NUMBERS = [CONF_SOURCE_MAX_KW, CONF_GAS_KWH_M3, CONF_FUEL_PRICE, CONF_WATER_TANK_L, CONF_WATER_COLD_C, CONF_INTERNAL_GAINS_MAX, CONF_BATTERY_CAPACITY_KWH, CONF_PRESENCE_AWAY_K, CONF_PRESENCE_AWAY_HOURS]
ADVANCED_BOOLS = [CONF_PRESENCE_PREDICT, CONF_WAKE_IN_SHADOW]
ADVANCED_DOMAINS = {
    CONF_T_OUT_FALLBACK: ("sensor",),
    CONF_WEATHER: ("weather",),
    CONF_HP_CAPACITY_KW: ("number", "sensor"),
    CONF_HP_OUTLET: ("sensor",),
    CONF_HP_COMPRESSOR: ("sensor",),
    CONF_SOURCE_METER: ("sensor",),
    CONF_SOURCE_LEVEL: ("sensor", "number"),
    CONF_SOURCE_ON: ("binary_sensor", "sensor", "switch", "climate", "input_boolean"),
    CONF_PRICE_GAS: ("sensor", "number", "input_number"),
    CONF_SUPPLY_SETPOINT: ("number", "climate"),
    CONF_SUPPLY_BASELINE: ("sensor",),
    CONF_DHW: ("binary_sensor", "sensor"),
    CONF_SOLCAST_NOW: ("sensor",),
    CONF_INTERNAL_GAINS: ("sensor",),
    CONF_SOLCAST_DAYS: ("sensor",),
    CONF_SOLAR_GAIN: ("sensor",),
    CONF_VENTILATION: ("sensor",),
    CONF_MASTER: ("climate", "switch"),
    CONF_BATTERY_SOC: ("sensor",),
    CONF_PRICE_FALLBACK: ("sensor",),
    CONF_PRESENCE: ("binary_sensor", "person", "input_boolean", "device_tracker"),
    CONF_PRESENCE_OVERRIDE: ("input_boolean", "switch"),
    CONF_WAKE_ENTITY: ("number",),
    CONF_CV_FLOW: ("binary_sensor", "sensor", "switch", "input_boolean"),
    CONF_DHW_TANK: ("sensor",),
    CONF_WATER_METER: ("sensor",),
}

# per-room keys (wizard step "room")
ROOM_NAME = "name"
ROOM_FLOOR = "floor"
ROOM_CONTROLLED = "controlled"
ROOM_CLIMATE = "climate"
ROOM_SENSOR = "sensor"
ROOM_ENVELOPE = "envelope"
ROOM_SOLAR = "solar"
ROOM_INTERNAL = "internal"
ROOM_EMITTER = "emitter"
ROOM_EMITTER_TYPES = "emitter_types"   # per-room list: ["radiator"], ["floor"], ["floor", "radiator"], ...
ROOM_NEIGHBOURS = "neighbours"

EMITTER_TYPE_OPTIONS = ("radiator", "convector", "floor", "hvac_split", "hvac_water")

CONF_FLOOR_ENVELOPE = "floor_envelope"
CONF_CALIBRATION = "calibration"
CONF_ATTIC = "attic"

# Marker switch exposed by this integration. While it is ON, the AppDaemon MPC engine
# (hacs_marker in apps.yaml) forces itself into shadow mode. Default OFF, so installing
# this integration next to a running AppDaemon MPC changes nothing until you flip it.
MARKER_SWITCH_NAME = "MPC heating active"   # -> entity switch.mpc_heating_active (must stay: AppDaemon hacs_marker default)

# control-entities van de integratie (allemaal onder het device in Apparaten & services)
PROFILES = ["Comfort", "Balans", "Zuinig", "Goedkoop", "Gezonde lucht", "Zon", "Eigen"]
CV_MODES = ["Auto", "Verwarmen", "Koelen", "Uit"]
AIR_MODES = ["Ruim", "Normaal", "Zuinig"]
COMFORT_CLASSES = ["I", "II", "III"]
PV_POLICIES = ["auto", "self_consume", "export_first"]

ENT_PROFIEL = "select.mpc_heating_profiel"
ENT_CV_MODUS = "select.mpc_heating_cv_modus"
ENT_LUCHT = "select.mpc_heating_lucht"
ENT_COMFORTKLASSE = "select.mpc_heating_comfortklasse"
ENT_NACHT = "switch.mpc_heating_nachtverlaging"
ENT_OFFSET = "number.mpc_heating_offset"
ENT_BEZOEKERS = "number.mpc_heating_bezoekers"
ENT_PRESENCE_OVERRIDE = "switch.mpc_heating_presence_override"
ENT_AWAY_K = "number.mpc_heating_away_k"
ENT_AWAY_HOURS = "number.mpc_heating_away_hours"
ZONE_PREF_PREFIX = "number.mpc_heating_voorkeur_"   # + zone id
ENT_BOILER = "switch.mpc_heating_boiler_actief"
ENT_LEER_AUTO = "switch.mpc_heating_leermodus_auto"       # auto-learning on/off (AppDaemon input_boolean.mpc_leermodus_auto)
ENT_LEER_SCHAAL = "number.mpc_heating_leermodus_schaal"   # auto-learning amplitude (x session amplitude)
ENT_LEER_BUDGET = "number.mpc_heating_leermodus_budget"   # auto-learning daily budget (EUR)
ENT_NACHT_START = "time.mpc_heating_nacht_start"
ENT_NACHT_END = "time.mpc_heating_nacht_end"
ENT_NACHT_MIN = "number.mpc_heating_nacht_min"
ENT_BAND = "number.mpc_heating_band"
ENT_W_COMFORT = "number.mpc_heating_w_comfort"
ENT_W_AIR = "number.mpc_heating_w_air"
ENT_W_PRICE = "number.mpc_heating_w_price"
ENT_W_CALM = "number.mpc_heating_w_calm"
ENT_W_SUN = "number.mpc_heating_w_sun"
# hot water ready for the evening showers (Goals page; dhw.deadline_plan, showers.stats)
# anticipation switches (Goals page; default on when the entity is missing)
ENT_PREHEAT = "switch.mpc_heating_preheat"                 # store heat ahead of cold/expensive spells
ENT_PRECOOL = "switch.mpc_heating_precool"                 # cool ahead of a heatwave
ENT_ANT_COLD = "switch.mpc_heating_anticipate_cold_snap"   # react to a cold snap in the outlook
ENT_ANT_HEAT = "switch.mpc_heating_anticipate_heatwave"    # react to a heatwave in the outlook
ENT_ANT_HOURS = "number.mpc_heating_anticipation_hours"    # how many hours before it comes (0-120)
ENT_PV_POLICY = "select.mpc_heating_pv_policy"             # solar surplus policy (overrides the option)
# home battery (Electric goals)
ENT_BAT_MODE = "select.mpc_heating_battery_mode"              # own_use | bill | arbitrage
ENT_BAT_SAFETY = "number.mpc_heating_battery_safety"          # % kept for power cuts
ENT_BAT_RES_EV = "number.mpc_heating_battery_reserve_ev"      # kWh kept for the EV
ENT_BAT_RES_FLEX = "number.mpc_heating_battery_reserve_flex"  # kWh kept for flexible loads
ENT_BAT_CONTROL = "switch.mpc_heating_battery_control"        # off = plan only (shadow)
ENT_LOWEST_SUPPLY = "switch.mpc_heating_lowest_supply"      # off = the weather curve as baseline
ENT_USUAL = "switch.mpc_heating_usual_control"             # on = heat as without the optimiser (usual.py)
ENT_FELT_WEIGHT = "number.mpc_heating_felt_weight"          # 0 = air temperature, 1 = felt temperature
ENT_EXPORT_CAP = "switch.mpc_heating_export_cap"              # cap the export at negative sell prices
# EV smart charging (1.8): HeatMind's own entities; the car and charger entities are in extras.ev
ENT_EV_CONTROL = "switch.mpc_heating_ev_control"              # off = plan only (shadow)
ENT_EV_MODE = "select.mpc_heating_ev_mode"                    # cheapest | solar | now | off
ENT_EV_TARGET = "number.mpc_heating_ev_target"                # % at the ready-by time
ENT_EV_MIN = "number.mpc_heating_ev_min"                      # % charged at once when below
ENT_EV_OPP = "number.mpc_heating_ev_opportunistic"            # % charged in cheap quarters
ENT_EV_OPP_PRICE = "number.mpc_heating_ev_cheap_price"        # EUR/kWh: a quarter this cheap counts
ENT_EV_READY = "time.mpc_heating_ev_ready"                    # ready by
ENT_EV_DAYS = tuple(f"switch.mpc_heating_ev_day_{d}" for d in ("mon", "tue", "wed", "thu", "fri", "sat", "sun"))
ENT_DHW_PLAN = "switch.mpc_heating_tapwater_plan"            # on: plan the boiler around the shower window
ENT_DHW_READY = "time.mpc_heating_tapwater_klaar"            # hot water ready at (weekdays)
ENT_DHW_UNTIL = "time.mpc_heating_tapwater_tot"              # ... and enough of it until
ENT_DHW_READY_WE = "time.mpc_heating_tapwater_klaar_weekend"
ENT_DHW_UNTIL_WE = "time.mpc_heating_tapwater_tot_weekend"
ENT_DHW_SHOWERS = "number.mpc_heating_tapwater_douches"      # showers per evening, 0 = learn
ENT_DHW_MINUTES = "number.mpc_heating_tapwater_minuten"      # minutes per shower, 0 = learn
ENT_DHW_MAX = "number.mpc_heating_tapwater_max"              # hottest the plan may make the tank (°C)
ENT_DHW_FLOOR = "number.mpc_heating_tapwater_grens"          # tank below this: the shower turns lukewarm (°C)
ENT_DHW_STATUS = "sensor.mpc_heating_tapwater"               # expected tank at ready + learned showers

# options step "outlook" (7-day outlook / week planning): plain numbers and switches with their
# defaults (AppDaemon DEFAULTS); everything here is optional and falls back to the default
OUTLOOK_NUMBERS = {
    "outlook_members": 40,          # ensemble members of the 7-day RC outlook
    "base_load_w": 400.0,           # household base load (W) in the load forecast
    "dhw_max_w": 3000.0,            # max tap-water power per step when shifting tap water
    "ev_max_w": 7400.0,             # EV charger max power (W) for the recommended windows
    "ev_daily_kwh": 0.0,            # fallback daily EV energy without a HAEO plan (0 = none)
    "ev_heat_penalty": 0.02,        # EUR per kW heat-pump p90 in the EV window score
    "battery_max_w": 5000.0,        # inverter limit for the 7-day battery plan
    "battery_reserve": 0.10,        # share of the battery that is never discharged
    "essential_load_w": 300.0,      # load during a grid outage (island operation)
    "survival_temp": 17.0,          # island: keep every zone at least this warm
    "comfort_alert_margin": 1.0,    # K below setpoint in the zone p10 band = comfort alert
    "snap_delta_k": 4.0,            # K colder than now (p10) within 24-120 h = cold snap
    "snap_boost": 1.5,              # extra terminal-value weight at full snap strength
    "snap_horizon_h": 72,           # plan horizon (h) during a cold snap
}
OUTLOOK_BOOLS = {"dhw_shift": True}   # shift tap water to the cheapest hours in the outlook
