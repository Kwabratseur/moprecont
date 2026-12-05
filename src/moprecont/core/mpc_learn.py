"""Learning mode and manual controls for the MPC engine (mixed into MPCEngine).

Why a learning mode: under normal operation the data are poorly exciting. Setpoints repeat every day,
the supply setpoint hardly moves, and the master thermostat is always far above its own temperature. Then the fit cannot
separate emitter capacity from building capacity or the stooklijn slope from its offset, and parameters
end up at their bounds. Identification needs inputs that vary independently ("persistent excitation").

So, for a chosen number of days and only while MPC is active, the plan gets small deliberate variations:
  supply setpoint  -4 / 0 / +4 K per 2 h block                   -> stooklijn, emitter capacity, COP
  zone setpoints   -0.4 / 0 / +0.4 K, each zone its own rhythm   -> capacities, couplings between rooms
                   (2, 3 or 4 h blocks), always inside the comfort band
  master thermostat offset      0.3 / 0.6 / 1.0 / 1.5 K per block, until the  -> when the master thermostat really lets the heat pump run
                   release curve is learned
Every variation is first simulated: if it would cost comfort (more than 0.5 K·h below the band over 36 h
compared with the plan) it is halved, and dropped if still too costly. The extra electricity is counted
and shown as the price of learning. At the end a refit runs automatically.

Manual controls arrive as an HA event "mpc_command" with data {cmd: ...}:
  refit          fit now (same rules as the nightly fit: only accepted if it validates better)
  restore        put the previous model back
  learn_on       start the learning mode (days: 1-14, default 3)
  learn_off      stop it
The dashboard sends these from the Gezondheid tab; an automation or script can send them too.

Two changes make it learn continuously instead of in manual bursts:

1. Slack-scaled amplitudes. The variation of each zone in each step is scaled by the predicted distance to
   the comfort band: near the lower limit the downward amplitude shrinks, near the "too warm" line the
   upward amplitude shrinks. A zone without room is left alone; the rest continue. This is what makes
   daytime excitation possible at all: the plan hugs the lower band during the day and the old
   all-or-nothing gate then dropped the whole excitation, quarter after quarter.

2. Auto-learning. With learn_auto (default on) a low-amplitude excitation (learn_auto_scale, default 0.25)
   runs permanently while MPC actively controls, within a daily budget of learn_auto_budget euro that
   self-pauses when spent. No manual session needed: the nightly fit picks the richer data up. An explicit
   learn_on session still runs at full amplitude on top."""
from datetime import datetime
import time

import numpy as np

from . import mpc_core as mc

DT = int(mc.DT)
BLOCK = 2 * 3600
PROBE_BLOCK = 2 * 3600       # a thermostat-probe setpoint is held this long

# HA helpers that override learn_auto/-scale/-budget live from the dashboard (see leer_auto_cfg).
# Missing helpers simply fall back to the apps.yaml values, so an installation without them keeps working.
LEER_HELPERS = ("input_boolean.mpc_leermodus_auto",
                "input_number.mpc_leermodus_schaal",
                "input_number.mpc_leermodus_budget")


class LearnMixin:

    """Learning mode (persistent excitation) and manual commands for MPCEngine. See the module docstring."""
    def setup_learning(self):
        """Listen for ``mpc_command`` events."""
        self.listen_event(self.on_command, "mpc_command")
        self.listen_event(lambda ev, data, kw: self.event((data or {}).get("message", "Huisscan klaar")),
                          "mpc_house_scanned")
        self.learn_info = None

    # ------------------------------------------------------------------ commands
    def on_command(self, event_name, data, kwargs):
        """Handle an ``mpc_command`` event: refit, restore, learn_on (with days), learn_off or clear_override (zone).

        Args:
            event_name: Event type (``mpc_command``).
            data: Event data with ``cmd`` and optionally ``days``.
            kwargs: AppDaemon callback arguments.
        """
        cmd = (data or {}).get("cmd")
        self.log(f"command {cmd} {data}")
        if cmd == "refit":
            self.event("Handmatige fit gestart vanaf het dashboard")
            self.run_in(self.refit_cb, 1, reason="handmatig")
        elif cmd == "restore":
            self.restore_previous_model()
        elif cmd == "learn_on":
            days = float(np.clip(float((data or {}).get("days", 3)), 0.5, 14))
            self.st["learn"] = {"start": time.time(), "until": time.time() + days * 86400, "days": days,
                                "seed": int(time.time()) % 100000, "cost_eur": 0.0, "kwh": 0.0, "steps": 0, "scaled": 0, "dropped": 0}
            self.event(f"Leermodus gestart voor {days:g} dagen" + ("" if self.mode() == "active" else
                       " (werkt pas als MPC stuurt; in schaduwmodus wordt niets gevarieerd)"))
            self.run_in(self.cycle, 2)
        elif cmd == "learn_off":
            if self.st.get("learn"):
                self.finish_learning("handmatig gestopt")
        elif cmd == "clear_override":
            zone = (data or {}).get("zone")
            if zone in self.st.get("overrides", {}):
                del self.st["overrides"][zone]
                self.event(f"Handmatige wijziging {self.zone_name(zone)} opgeheven vanaf het dashboard: weer de voorkeur")
                self.run_in(self.cycle, 1)
        elif cmd == "discover":
            return                                    # handled by the house_discovery app
        else:
            self.log(f"unknown command {cmd}", level="WARNING")
            return
        self.st["last_command"] = {"cmd": cmd, "t": int(time.time())}
        self.save_state()

    def restore_previous_model(self):
        """Swap the current model with the one from before the last accepted fit."""
        prev = self.st.get("prev_model")
        if not prev or not prev.get("params"):
            self.event("Geen vorig model om terug te zetten")
            return
        cur = {"params": self.st.get("params"), "plant": self.st.get("plant"), "fit": self.st.get("fit")}
        self.st["params"], self.st["plant"], self.st["fit"] = prev["params"], prev["plant"], prev["fit"]
        self.st["prev_model"] = cur
        self.p = mc.params_from_json(self.st["params"])
        self.plant = dict(mc.DEFAULT_PLANT, **(self.st["plant"] or {}))
        self.est.set_model(self.p)
        self.event(f"Vorig model teruggezet (fit van {(prev.get('fit') or {}).get('time', '?')}); "
                   "nogmaals 'vorig model' wisselt weer terug")
        self.run_in(self.cycle, 2)

    # ------------------------------------------------------------------ learning mode
    def learning_active(self):
        """True while the learning period runs; ends it (and schedules a refit) when the time is up."""
        L = self.st.get("learn")
        if not L:
            return False
        if time.time() > L["until"]:
            self.finish_learning("periode voorbij")
            return False
        return True

    def finish_learning(self, why):
        """End the learning period, keep a summary and schedule a refit.

        Args:
            why: Reason, shown in the event list.
        """
        L = self.st.pop("learn", None) or {}
        self.st.setdefault("learn_history", []).append({k: L.get(k) for k in ("start", "days", "cost_eur", "kwh", "steps", "scaled", "dropped")}
                                                       | {"end": int(time.time()), "why": why})
        self.st["learn_history"] = self.st["learn_history"][-10:]
        self.event(f"Leermodus klaar ({why}): {L.get('steps', 0)} kwartieren gevarieerd, "
                   f"leerkosten € {L.get('cost_eur', 0):.2f}. Er volgt een fit.")
        self.learn_master_offset = None
        self.run_in(self.refit_cb, 30, reason="na leermodus")

    @staticmethod
    def _level(seed, channel, block, levels):
        """Deterministic pseudo-random level per block and channel (stable across the cycles of a block)."""
        h = (seed * 2654435761 + channel * 40503 + block * 9176) & 0xFFFFFFFF
        h ^= h >> 13
        h = (h * 1274126177) & 0xFFFFFFFF
        return levels[h % len(levels)]

    def _auto_acc(self):
        """Accounting dict for the permanent auto-learning: same counters as an explicit session,
        reset per calendar day."""
        day = int(time.time() // 86400)
        acc = self.st.setdefault("learn_auto", {})
        if acc.get("day") != day:
            acc.update({"day": day, "cost_eur": 0.0, "kwh": 0.0, "steps": 0, "scaled": 0, "dropped": 0})
        return acc

    def _leer_helper_init(self):
        """Lees de leermodus-helpers één keer en houd ze daarna bij via events.

        AppDaemon vult zijn state-cache alleen bij de start van het proces: entities die later
        worden aangemaakt geeft get_state() voor altijd None, terwijl state-events wél binnenkomen
        (listen_state werkt gewoon). Eerste lezing dus via get_state (direct na een AppDaemon-herstart
        zit alles erin), daarna live bijgehouden met listen_state."""
        self._leer_vals = {}
        for eid in LEER_HELPERS:
            try:
                v = self.get_state(eid)
            except Exception:
                v = None
            if v not in (None, "", "unavailable", "unknown"):
                self._leer_vals[eid] = v
            try:
                self.listen_state(self._leer_helper_cb, eid)
            except Exception:
                pass

    def _leer_helper_cb(self, entity, attribute, old, new, kwargs):
        """Live update van een leermodus-helper (zie _leer_helper_init)."""
        vals = getattr(self, "_leer_vals", None)
        if vals is None:
            return
        if new in (None, "", "unavailable", "unknown"):
            vals.pop(entity, None)
        else:
            vals[entity] = new

    def _leer_helper_warn(self, eid):
        """Log één keer per app-start dat een leermodus-helper nog geen waarde heeft geleverd."""
        seen = getattr(self, "_leer_helper_warned", None)
        if seen is None:
            seen = set()
            self._leer_helper_warned = seen
        if eid not in seen:
            seen.add(eid)
            self.log(f"Leermodus-helper {eid} nog zonder waarde (nog niet bediend, of AppDaemon "
                     f"een keer herstarten); MPC valt terug op apps.yaml", level="WARNING")

    def leer_auto_cfg(self):
        """Live auto-learning settings: the HA helpers (input_boolean/-number, see configuration_mpc.yaml)
        override apps.yaml, so the dashboard can turn auto-learning on/off and change its amplitude and
        budget without a restart. Missing helpers fall back to learn_auto/-scale/-budget."""
        vals = getattr(self, "_leer_vals", None)
        if vals is None:            # initialize() draait normaal al vóór de eerste cyclus
            self._leer_helper_init()
            vals = self._leer_vals
        def hent(eid):
            v = vals.get(eid)
            if v is None:
                self._leer_helper_warn(eid)
                return None
            return v
        aan = hent(LEER_HELPERS[0])
        if aan is None:
            aan, bron = bool(self.cfg.get("learn_auto", True)), "apps.yaml"
        else:
            aan, bron = str(aan) == "on", "helper"
        s = hent(LEER_HELPERS[1])
        schaal = float(self.cfg.get("learn_auto_scale", 0.25)) if s is None else float(s)
        b = hent(LEER_HELPERS[2])
        budget = float(self.cfg.get("learn_auto_budget", 0.15)) if b is None else float(b)
        return {"aan": aan, "schaal": schaal, "budget": budget, "bron": bron}

    def excitation(self, grid, sp_plan, sup_plan, ctx, fixed, scale=1.0, T_pred=None, L=None, use_sup=True):
        """Deliberate variations on top of the plan for the whole horizon.

        Supply -4/0/+4 K per 2 h block; zone setpoints -0.4/0/+0.4 K with a 2, 3 or 4 h rhythm per zone,
        kept inside the comfort band. Levels are deterministic per block, so all cycles of a block agree.

        Slack scaling: the amplitude of each zone in each step follows the predicted distance to the band.
        The excursion of a -0.4 K step arrives over a few hours; reserving 0.25 K margin, amplitude
        factor = (free distance - 0.25)/0.4, clipped to [0, 1]. Down variants are limited by the lower band,
        up variants by the "too warm" line (warm), so excitation survives daytime: smaller, but present,
        and per zone instead of all-or-nothing.

        Auto mode (L is None): blocks are counted absolutely (stable across cycles) and the pattern shifts
        per calendar day, so days complement each other instead of repeating the same daily pattern.

        Thermostat probe: only in an explicit learning session (L), unchanged: a zone whose switching point
        is not known yet gets, in quiet hours, a setpoint held for 2 h at about its own temperature.

        Args:
            grid: Interval start times (epoch s).
            sp_plan: Planned setpoints (N, >=NC).
            sup_plan: Planned supply (N,).
            ctx: Optimisation context (comfort band).
            fixed: Zones not to vary.
            scale: Amplitude factor (e.g. 1, 0.5 or the auto-learning 0.25).
            T_pred: Predicted states of the plan (N, >=NZ), for the slack and the probe level.
            L: The learning-session dict, or None for auto-learning.
            use_sup: False to vary setpoints only (second-chance attempt when supply variation was too costly).

        Returns:
            (setpoints, supply) with the variations applied.
        """
        L = L or self.st.get("learn")
        # in auto mode the pattern shifts per day (a different combination of levels every day separates
        # the parameters better than the same daily repeat would)
        seed = L["seed"] if L else 100003 + int(grid[0] // 86400)
        t_start = L["start"] if L else 0.0
        sp = sp_plan.copy()
        sup = sup_plan.copy()
        lo, hi = self.cfg["supply_limits"]
        sc = self.level["caps"]["supply_control"]
        sunny = ctx.get("sunny")
        cap = ctx.get("sp_cap")
        warm = ctx.get("warm")
        probe = self.probe_zones(fixed) if L else set()
        quiet = ctx.get("night")
        if quiet is None:
            quiet = np.array([1 <= datetime.fromtimestamp(t).hour < 6 for t in grid])
        held = (L or {}).setdefault("probe", {})
        offs = self.plant.get("th_offset") or [mc.THERMOSTAT_OFFSET] * mc.NC
        lower, upper = ctx["lower"], ctx["upper"]
        free = np.asarray(fixed, bool)[:mc.NC]
        margin = 0.25                     # K kept untouched between the excursion and the band
        span = 0.4                        # K of a full (unscaled) excursion
        for k, t in enumerate(grid):
            b = int((t - t_start) // BLOCK)
            # no extra heat in sunny steps: that is exactly when residents notice it
            up_ok = not (sunny is not None and bool(sunny[k]))
            # per-step room to the band, per zone (T_pred is the plan without variations)
            if T_pred is not None:
                tp = np.asarray(T_pred[k], float)[:mc.NC]
                down_room = tp - lower[k][:mc.NC]
                up_line = (warm[k][:mc.NC] if warm is not None else upper[k][:mc.NC])
                up_room = up_line - tp
                down_amp = np.clip((down_room - margin) / span, 0.0, 1.0)
                up_amp = np.clip((up_room - margin) / span, 0.0, 1.0)
                m_down = float(np.mean(down_amp[~free])) if (~free).any() else 0.0
                m_up = float(np.mean(up_amp[~free])) if (~free).any() else 0.0
            else:
                down_amp = np.ones(mc.NC)
                up_amp = np.ones(mc.NC)
                m_down = m_up = 1.0
            if sc and use_sup:
                ds = scale * self._level(seed, 99, b, (-4.0, 0.0, 4.0))
                if not up_ok:
                    ds = min(ds, 0.0)
                # the supply excursion only sees the light through the zones that have room for it
                ds *= m_down if ds < 0 else m_up
                sup[k] = float(np.clip(sup_plan[k] + ds, lo, hi))
            for z in range(mc.NC):
                if fixed[z]:
                    continue
                period = (2 + z % 3) * 3600
                bz = int((t - t_start) // period)
                d = scale * self._level(seed, z, bz, (-0.4, 0.0, 0.4))
                if not up_ok:
                    d = min(d, 0.0)
                d *= float(down_amp[z] if d < 0 else up_amp[z])
                hi_z = ctx["upper"][k, z] + mc.THERMOSTAT_OFFSET
                if cap is not None:
                    hi_z = min(hi_z, cap[k, z] + 0.4)      # a learning step may go 0.4 K past the normal cap
                sp[k, z] = float(np.clip(sp_plan[k, z] + d, ctx["lower"][k, z] + mc.THERMOSTAT_OFFSET,
                                         max(hi_z, sp_plan[k, z])))
                if z in probe and bool(quiet[k]) and T_pred is not None:
                    pb = f"{z}:{int(t // PROBE_BLOCK)}"
                    if pb not in held:
                        bias = self._level(seed, 50 + z, int(t // PROBE_BLOCK), (0.0, 0.2, -0.1))
                        held[pb] = round(float(T_pred[k, z]) + float(offs[z]) + bias, 1)
                    sp[k, z] = float(np.clip(held[pb], ctx["lower"][k, z] + mc.THERMOSTAT_OFFSET,
                                             max(ctx["upper"][k, z] + mc.THERMOSTAT_OFFSET, held[pb])))
        # forget probe blocks that are over
        for key in [k_ for k_ in held if (int(k_.split(":")[1]) + 1) * PROBE_BLOCK < grid[0]]:
            del held[key]
        return sp, sup

    def probe_zones(self, fixed):
        """Zones whose thermostat switching point is still unknown: fewer than ``learn_probe_target`` cycling
        quarters in the last fit (and not overridden or on the safety net)."""
        last = self.st.get("fit_last") or self.st.get("fit") or {}
        n = (last.get("plant_info") or {}).get("th_offset_n") or []
        target = self.cfg.get("learn_probe_target", 40)
        return {z for z in range(mc.NC) if not fixed[z] and (z >= len(n) or (n[z] or 0) < target)}

    def apply_learning(self, opt, ctx, grid, inp, fixed, price):
        """Replace the plan by an excited plan when that costs no comfort. Returns opt (possibly changed).

        An explicit learning session runs at full amplitude. Without one, the persistent auto-learning runs
        at cfg["learn_auto_scale"] (default 0.25) while MPC actively controls, until cfg["learn_auto_budget"]
        euro of learning costs is spent that day.

        The safety ladder is per channel, not all-or-nothing: full variation, then at half amplitude, then
        setpoints only (no supply variation). Slack-scaled amplitudes (see excitation()) keep each zone inside
        its own room; a zone without room simply does not vary.
        """
        self.learning_active()                  # side effect: an expired session ends here and schedules its refit
        L = self.st.get("learn")
        ac = self.leer_auto_cfg()
        auto = (not L) and ac["aan"]
        if not L and not auto:
            self.learn_info = None
            return opt
        if self.mode() != "active":
            self.learn_info = {"state": "wacht", "text": "Leermodus wacht: MPC stuurt nog niet (schaduwmodus)"}
            return opt
        acc = L if L else self._auto_acc()
        amp = 1.0 if L else ac["schaal"]
        budget = None if L else ac["budget"]
        if budget is not None and float(acc.get("cost_eur", 0.0)) >= budget:
            self.learn_info = {"state": "pauze", "text":
                               f"Autoleermodus gepauzeerd: dagbudget € {budget:.2f} bereikt "
                               f"(€ {float(acc.get('cost_eur', 0.0)):.2f} geleerd vandaag)"}
            return opt
        sysd = (self.est.Ad, self.est.Bd)
        w = self.last_plan["criteria"]["w"] if self.last_plan and self.last_plan.get("criteria") else None
        base_kh = opt["terms"]["kh_onder"]
        base_warm = opt["terms"].get("kh_warm", 0.0)
        lp = self.last_plan or {}
        found = None
        reason = None
        for frac, use_sup in ((1.0, True), (0.5, True), (1.0, False)):
            sp, sup = self.excitation(grid, opt["sp"], opt["sup"], ctx, fixed, amp * frac,
                                      T_pred=opt["res"]["T"][:-1], L=L, use_sup=use_sup)
            res, terms = mc.evaluate_plan(sysd, lp.get("p", self.p), self.plant, self.est.T, lp.get("d0", self.est.d),
                                          inp, sp, sup, ctx, opt.get("fan"), opt.get("blind"), w)
            if terms["kh_onder"] <= base_kh + 0.5 and terms.get("kh_warm", 0.0) <= base_warm + 0.25:
                found = (sp, sup, res, terms, frac, use_sup)
                reason = "setpoint + aanvoer" if use_sup else "alleen setpoints (aanvoer vast)"
                break
        if found is None:
            acc["dropped"] = int(acc.get("dropped", 0)) + 1
            self.learn_info = {"state": "pauze",
                               "text": "Leermodus pauzeert dit kwartier: variatie zou comfort kosten"}
            return opt
        sp, sup, res, terms, frac, use_sup = found
        if frac < 1:
            acc["scaled"] = int(acc.get("scaled", 0)) + 1
        dP = float(res["P"][0] + res["Pfan"][0] - opt["res"]["P"][0] - np.atleast_1d(opt["res"].get("Pfan", 0.0))[0])
        acc["cost_eur"] = round(float(acc.get("cost_eur", 0.0)) + dP * float(price[0]) * DT / 3.6e6, 3)
        acc["kwh"] = round(float(acc.get("kwh", 0.0)) + dP * DT / 3.6e6, 3)
        acc["steps"] = int(acc.get("steps", 0)) + 1
        # master thermostat offset sweep until its release curve is known (explicit sessions only: it touches the master)
        if L:
            gate = self.st.get("tado_gate") or {}
            if self.cfg.get("master") and gate.get("x90") is None:
                b = int((time.time() - L["start"]) // BLOCK)
                self.learn_master_offset = self._level(L["seed"], 77, b, (0.3, 0.6, 1.0, 1.5))
            else:
                self.learn_master_offset = None
        new = dict(opt, sp=sp, sup=sup, res=res, terms=terms, energy_cost=terms["energie"], comfort_cost=terms["comfort"])
        if L:
            left = (L["until"] - time.time()) / 3600
            self.learn_info = {"state": "actief", "scale": amp * frac,
                               "text": f"Leermodus actief, nog {left:.0f} u ({reason}): aanvoer {sup[0] - opt['sup'][0]:+.0f} K, "
                                       f"setpoints {', '.join(f'{d:+.1f}' for d in sp[0] - opt['sp'][0])} K"
                                       + (f", master thermostat-offset {self.learn_master_offset:.1f} K" if self.learn_master_offset else "")
                                       + (f"; thermostaatproef: {', '.join(self.zones[z]['name'] for z in sorted(self.probe_zones(fixed)))}"
                                          if self.probe_zones(fixed) else "")}
        else:
            self.learn_info = {"state": "auto", "scale": amp * frac,
                               "text": f"Autoleermodus ({reason}): aanvoer {sup[0] - opt['sup'][0]:+.0f} K, "
                                       f"setpoints {', '.join(f'{d:+.1f}' for d in sp[0] - opt['sp'][0])} K; "
                                       f"vandaag € {float(acc['cost_eur']):.2f} van € {budget:.2f}"}
        return new

    def learning_json(self):
        """Learning-mode block of the dashboard JSON, including the learned master thermostat and thermostat behaviour."""
        L = self.st.get("learn")
        return {"active": bool(L), "until": int(L["until"]) if L else None, "days": L.get("days") if L else None,
                "cost_eur": L.get("cost_eur") if L else None, "kwh": L.get("kwh") if L else None,
                "steps": L.get("steps") if L else None, "scaled": L.get("scaled") if L else None,
                "dropped": L.get("dropped") if L else None,
                "info": self.learn_info, "history": self.st.get("learn_history", [])[-3:],
                "auto": self._auto_json(),
                "prev_model": (self.st.get("prev_model") or {}).get("fit", {}).get("time") if self.st.get("prev_model") else None,
                "last_command": self.st.get("last_command"),
                "tado_gate": self.st.get("tado_gate"),
                "th_offset": self.plant.get("th_offset"),
                "th_offset_n": ((self.st.get("fit_last") or self.st.get("fit") or {}).get("plant_info") or {}).get("th_offset_n"),
                "learn_hist": self.st.get("learn_hist", [])[-60:]}

    def _auto_json(self):
        """Auto-learning block for the dashboard JSON: amplitude, budget and today's counters."""
        acc = self.st.get("learn_auto") or {}
        ac = self.leer_auto_cfg()
        on = ac["aan"] and not self.st.get("learn")
        return {"active": on if self.mode() == "active" else False,
                "scale": ac["schaal"], "budget": ac["budget"], "source": ac["bron"],
                "today_eur": acc.get("cost_eur"), "today_kwh": acc.get("kwh"),
                "steps": acc.get("steps"), "scaled": acc.get("scaled"), "dropped": acc.get("dropped")}
