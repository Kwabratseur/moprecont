"""Graded trust instead of all-or-nothing fallback (mixed into MPCEngine).

Each zone gets an authority between 0 and 1: how far MPC may move that zone away from its normal setpoint.
    alpha_z  from the zone's own 1 h prediction error (last 48 h): 1 up to trust_rmse[0] (0.4 K),
             falling linearly to 0 at trust_rmse[1] (1.0 K)
    hold     a zone that got too cold while MPC gave it less heat than normal (see tracking), or whose
             alpha reached 0, goes back to its normal setpoint for zone_hold_hours; the other zones go on
    g        overall factor from the model's validation error (6 h ahead): 1 up to quality_rmse[0] (0.6 K),
             falling to 0.3 at quality_rmse[1] (1.0 K)
The applied plan is   setpoint = normal + g·alpha_z·(MPC - normal)   per zone, and the supply moves by
g·(mean alpha of the zones that are not held). The blended plan is simulated again, so the logged predictions
match what is really sent.

A full fallback (MPC writes nothing, normal schedule back) is left for real trouble only:
    no fitted model, validation error above quality_rmse_stop (1.5 K), the mean 1 h error above
    fallback_rmse (1.5 K) for fallback_cycles (3) cycles in a row, or more than half the zones held."""
import numpy as np

from . import mpc_core as mc

TRUST_DEFAULTS = {
    "trust_rmse": [0.4, 1.0],
    "quality_rmse": [0.6, 1.0],
    "quality_rmse_stop": 1.5,
    "zone_hold_hours": 2,
    "fallback_cycles": 3,
}


class TrustMixin:

    """Graded trust per zone instead of an all-or-nothing fallback. See the module docstring."""
    def tcfg(self, key):
        """Trust setting from the configuration, else its default."""
        return self.cfg.get(key, TRUST_DEFAULTS[key])

    def authority(self, now):
        """Per-zone authority from the tracking of the previous cycle. Updates the zone holds."""
        track = self.st.get("track") or {}
        holds = self.st.setdefault("zone_hold", {})
        for k in [k for k, v in holds.items() if v["until"] <= now]:
            self.event(f"{self.zone_name(k)}: weer onder MPC (vangnet voorbij)")
            del holds[k]
        lo, hi = self.tcfg("trust_rmse")
        r1 = track.get("rmse_1h") or [None] * mc.NC
        n1 = track.get("rmse_1h_n", 0)
        cold = track.get("cold") or [0] * mc.NC
        alpha = np.ones(mc.NC)
        notes = [None] * mc.NC
        for z, zone in enumerate(self.zones):
            zid = zone["id"]
            if n1 >= 8 and r1[z] is not None:
                alpha[z] = float(np.clip((hi - r1[z]) / (hi - lo), 0.0, 1.0))
                if alpha[z] < 1:
                    notes[z] = f"voorspelfout {r1[z]:.2f} K"
            reason = None
            if (cold[z] or 0) > self.cfg["fallback_cold"]:
                reason = f"{cold[z]:.1f} K te koud terwijl MPC minder warmte gaf"
            elif alpha[z] <= 0:
                reason = f"voorspelfout {r1[z]:.2f} K"
            if reason and zid not in holds:
                holds[zid] = {"until": now + self.tcfg("zone_hold_hours") * 3600, "reason": reason}
                self.event(f"{zone['name']}: terug naar normaal voor {self.tcfg('zone_hold_hours')} u ({reason}); "
                           "de andere zones blijven onder MPC")
        held = np.array([z["id"] in holds for z in self.zones])
        alpha[held] = 0.0
        q = [v for v in ((self.st.get("fit", {}).get("val") or {}).get("rmse_6h") or [])[:mc.NC] if v is not None]
        qm = float(np.mean(q)) if q else None
        qlo, qhi = self.tcfg("quality_rmse")
        g = 1.0 if qm is None else float(np.clip(1.0 - 0.7 * (qm - qlo) / (qhi - qlo), 0.3, 1.0))
        free = ~held
        a_sup = g * (float(np.mean(alpha[free])) if free.any() else 0.0)
        return {"alpha": alpha, "g": g, "a_sup": a_sup, "held": held, "notes": notes, "quality": qm}

    def zone_name(self, zid):
        """Readable name of a zone id (the id itself when unknown)."""
        for z in self.zones:
            if z["id"] == zid:
                return z["name"]
        return zid

    def blend(self, opt, auth, sp_base, sup_base, ctx, inp, weights):
        """Scale the plan towards normal by the authority; re-simulate when anything changed."""
        a = auth["g"] * auth["alpha"]
        if np.all(a >= 0.999) and auth["a_sup"] >= 0.999:
            return opt
        sp = sp_base + (opt["sp"] - sp_base) * a[None, :]
        sup = sup_base + (opt["sup"] - sup_base) * auth["a_sup"]
        lp = self.last_plan or {}
        res, terms = mc.evaluate_plan((self.est.Ad, self.est.Bd), lp.get("p", self.p), self.plant, self.est.T,
                                      lp.get("d0", self.est.d), inp, sp, sup, ctx, opt.get("fan"), opt.get("blind"), weights)
        return dict(opt, sp=sp, sup=sup, res=res, terms=terms, energy_cost=terms["energie"], comfort_cost=terms["comfort"],
                    unblended_terms=opt["terms"])

    def safety_hard(self, track, now):
        """Only the reasons that stop MPC altogether."""
        if not self.st.get("params"):
            return "Nog geen gefit model"
        q = self.st.get("fit", {}).get("val", {}).get("rmse_6h")
        q = [v for v in (q or [])[:mc.NC] if v is not None]
        if q and float(np.mean(q)) > self.tcfg("quality_rmse_stop"):
            return f"Model niet goed genoeg (6 u-fout {np.mean(q):.2f} K)"
        r1 = track.get("rmse_1h_mean")
        bad = r1 is not None and track.get("rmse_1h_n", 0) >= 8 and r1 > self.cfg["fallback_rmse"]
        self.st["bad_cycles"] = self.st.get("bad_cycles", 0) + 1 if bad else 0
        if self.st["bad_cycles"] >= self.tcfg("fallback_cycles"):
            return f"Voorspelfout 1 u {self.st['bad_cycles']} kwartieren achter elkaar te groot ({r1:.2f} K)"
        held = len(self.st.get("zone_hold", {}))
        if held > mc.NC / 2:
            return f"{held} van de {mc.NC} zones op het vangnet"
        return None

    def trust_json(self):
        """Trust block of the dashboard JSON: overall factor, supply authority and per-zone authority and holds."""
        auth = getattr(self, "auth", None)
        if not auth:
            return None
        holds = self.st.get("zone_hold", {})
        return {"g": round(auth["g"], 2), "a_sup": round(auth["a_sup"], 2), "quality": auth["quality"],
                "zones": [{"id": z["id"], "alpha": round(float(auth["alpha"][i]), 2), "note": auth["notes"][i],
                           "hold_until": int(holds[z["id"]]["until"]) if z["id"] in holds else None,
                           "hold_reason": holds[z["id"]]["reason"] if z["id"] in holds else None}
                          for i, z in enumerate(self.zones)]}
