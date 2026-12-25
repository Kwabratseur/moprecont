"""Does the hot-water signal of the heat pump mean what its name says?

Some heat pumps report the position of a valve, and an integration can name it the wrong way round: "producing hot
water" is then on all day and goes off while the tank is loaded. The temperatures tell which it is. Water that is
colder than the tank cannot warm it, and a tank that gets warmer while the heat pump runs is being loaded. Every
run (or part of a run with the same signal) gives one vote; the signal counts as the other way round when both a
run for the rooms and a run for the tank said so, and hardly anything says otherwise.

Even a signal with the right name can be on while the heat pump stands still, or be late. So for what happens now
(``making_hot_water``) the temperatures go first, and the signal only counts where they do not tell."""

ROOM_S, TANK_S = 900, 480               # a run says something after this long
RISE_K, COLDER_K = 2.0, 3.0             # the tank got this much warmer; the water was this much colder than the tank
SETTLE_S, GAP_S, KEEP = 300, 300, 6     # the first minutes of a run say nothing; a longer gap ends it; votes kept
LOOK_S = 900                            # the tank has to have become warmer within this time


def follow(track, now, running, on, t_out, t_tank):
    """Take in one reading (about once a minute); ``track`` is kept between restarts. True when the verdict changed."""
    before, run = inverted(track), track.get("run")
    seen = track.get("seen") or []                        # [time, °C of the tank] while the heat pump runs, signal or not
    if not running or seen and now - seen[-1][0] > GAP_S:
        seen = []
        track.pop("began", None)
    if running:
        track.setdefault("began", now)
        if t_tank is not None:
            seen = [s for s in seen if now - s[0] <= LOOK_S] + [[now, float(t_tank)]]
    track["seen"] = seen
    if run and (not running or None in (on, t_out, t_tank) or bool(on) != run["on"] or now - run["last"] > GAP_S):
        vote = _vote(track.pop("run"))
        if vote:
            track["votes"] = (track.get("votes") or [])[1 - KEEP:] + [vote]
        run = None
    if running and None not in (on, t_out, t_tank):
        if run is None:
            run = track["run"] = {"on": bool(on), "start": now, "tank": float(t_tank), "low": float(t_tank), "n": 0, "colder": 0}
        run.update(last=now, end=float(t_tank), low=min(run["low"], float(t_tank)), warmer=t_out > t_tank)
        if now - run["start"] >= SETTLE_S:
            run["n"] += 1
            run["colder"] += t_out < t_tank - COLDER_K
    return inverted(track) != before


def _vote(run):
    """[what the run was for, whether the signal said so], or None when the temperatures do not tell."""
    took = run["last"] - run["start"]
    if took >= TANK_S and run["end"] - run["low"] >= RISE_K and run["warmer"]:
        return ["tank", run["on"]]
    if took >= ROOM_S and run["end"] - run["tank"] <= 1 and run["colder"] * 2 >= run["n"] > 0:
        return ["rooms", not run["on"]]
    return None


def inverted(track):
    votes = (track or {}).get("votes") or []
    wrong = [what for what, right in votes if not right]
    return {"tank", "rooms"} <= set(wrong) and len(wrong) >= 4 * (len(votes) - len(wrong))


def making_hot_water(track, on, running, now=None, t_out=None, t_tank=None):
    """Is the heat pump warming the tank now? ``on`` is the signal, None without one."""
    if not running:
        return False
    track = track or {}
    if None not in (now, t_out, t_tank):
        if t_out > t_tank and t_tank - min([t for _, t in track.get("seen") or []] or [t_tank]) >= RISE_K:
            return True
        if t_out < t_tank - COLDER_K and now - track.get("began", now) >= SETTLE_S:
            return False
    return on is not None and bool(on) != inverted(track)
