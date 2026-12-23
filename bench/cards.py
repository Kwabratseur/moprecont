"""Results cards (PNG, 1920x1080) for the README: the BOPTEST benchmark and the battery benchmark.

    python -m bench.cards boptest  --out docs/boptest_benchmark.png  results/*.json
    python -m bench.cards battery  --out docs/battery_benchmark.png  battery_bench.json

Both are drawn with matplotlib only (no browser), so CI can regenerate them on every release.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BG, PANEL, LINE = "#11161c", "#19202a", "#2a333e"
FG, DIM, MUTE = "#eef2f6", "#a3adb8", "#7d8894"
GREEN, AMBER, RED, GREY = "#2fbf71", "#f2b04c", "#e05252", "#7a858f"
SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"

SYSTEMS = {"bestest_hydronic_heat_pump": "house · heat pump · floor", "twozone_apartment_hydronic": "2 rooms · heat pump · floor",
           "bestest_hydronic": "house · gas · radiators", "multizone_residential_hydronic": "5 rooms + hall · gas · radiators",
           "bestest_air": "house · fan coil", "singlezone_commercial_hydronic": "office 8500 m² · district heat",
           "multizone_office_simple_hydronic": "2-zone office · fan coils", "multizone_office_simple_air": "5-zone office · ventilation",
           "multizone_office_complex_air": "12 floors, 15 zones · ventilation"}
ORDER = list(SYSTEMS)
PERIODS = ("peak_heat_day", "typical_heat_day")
WEEKS = {"peak_heat_day": "coldest two weeks", "typical_heat_day": "typical two weeks"}
# what the card shows: BOPTEST's own scores
SCORES = {"cost": "cost_tot", "energy": "ener_tot", "discomfort": "tdis_tot", "air": "idis_tot", "peak": "pele_tot"}
GATED = {"cost": ("cost",), "energy": ("energy",), "discomfort": ("kh_under", "kh_over")}
SAME = {"cost": 0.0005, "energy": 0.0005, "discomfort": 0.05, "air": 5.0, "peak": 0.00005}     # smaller is no difference
SCORE_LABELS = {"cost": "cost", "energy": "energy", "discomfort": "discomfort"}


def period_of(result):
    """(official period, price scenario) of a result; None when it was not an official test."""
    name = (result.get("scenario") or {}).get("name") or ""
    for period in PERIODS:
        if name.startswith(f"boptest_{period}_"):
            return period, name[len(f"boptest_{period}_"):]
    return None


def boptest_rows(results):
    """What the card shows: per official test the scores of BOPTEST, each "better" than the building's own
    controller, "same", "worse", or "beyond" the limit our CI gate puts on it. BOPTEST itself has no pass mark."""
    from bench.run_boptest import benchmark_gate, change_pct
    order = {case: i for i, case in enumerate(ORDER)}
    tests = [(r, *period_of(r)) for r in results if period_of(r)]
    if len(tests) != len(results):
        raise ValueError("the card shows official tests only (run_boptest --period ...)")
    rows = []
    for r, period, prices in sorted(tests, key=lambda t: (order.get(t[0]["testcase"], 99), PERIODS.index(t[1]), t[2])):
        base, mpc = r["baseline"], r["mpc"]
        gate = benchmark_gate(r["testcase"], change_pct(mpc["cost_eur"], base["cost_eur"]),
                              change_pct(mpc["energy_kwh"], base["energy_kwh"]), base, mpc)
        scores = {}
        for name, key in SCORES.items():
            b, m = float(base[key]), float(mpc[key])
            failed = any(gate["axes"].get(axis, {}).get("passed") is False for axis in GATED.get(name, ()))
            state = "beyond" if failed else "better" if m < b - SAME[name] else "worse" if m > b + SAME[name] else "same"
            scores[name] = {"base": b, "mpc": m, "delta_pct": change_pct(m, b), "state": state}
        rows.append({"testcase": r["testcase"], "system": SYSTEMS.get(r["testcase"], ""), "period": period,
                     "prices": prices, "scores": scores, "passed": gate["passed"],
                     "beyond": [SCORE_LABELS[n] for n in SCORE_LABELS if scores[n]["state"] == "beyond"]})
    return rows


def _canvas(title, sub, version=None):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1920)
    ax.set_ylim(1080, 0)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((22, 22), 1876, 1036, boxstyle="round,pad=0,rounding_size=18",
                                fc=PANEL, ec=LINE, lw=1.5))
    ax.text(70, 70, title, color=FG, fontsize=30, fontweight="bold", family=SANS, va="center")
    if version:
        ax.text(1850, 70, f"moprecont {version}", color=MUTE, fontsize=15, family=MONO, va="center", ha="right")
    ax.text(70, 110, sub, color=DIM, fontsize=14.5, family=SANS, va="center")
    return fig, ax


def _hline(ax, y):
    ax.plot([60, 1860], [y, y], color=LINE, lw=1)


def boptest(results, out, version=None):
    rows = boptest_rows(results)
    first = results[0]
    prices = " and ".join(sorted({row["prices"].replace("_", " ") for row in rows}))
    fig, ax = _canvas("BOPTEST, the official heating tests",
                      f"moprecont against each building's own controller: {first['eval_days']:.0f} days, {prices} prices and scores "
                      "as BOPTEST defines them", version)

    def put(x, y, text, color=FG, size=13.5, family=SANS, ha="left", bold=False):
        ax.text(x, y, text, color=color, fontsize=size, family=family, ha=ha, va="center",
                fontweight="bold" if bold else "normal")

    tone = {"better": GREEN, "same": FG, "worse": AMBER, "beyond": RED}
    ends = {"cost": 850, "energy": 1075, "discomfort": 1290, "air": 1465, "peak": 1640}
    heads = {"cost": ("cost", "€/m²"), "energy": ("energy", "kWh/m²"), "discomfort": ("discomfort", "K·h per room"),
             "air": ("stale air", "ppm·h per room"), "peak": ("peak power", "W/m²")}
    digits = {"cost": 3, "energy": 2, "discomfort": 1, "air": 0, "peak": 1}
    put(70, 156, "building", DIM, bold=True)
    put(480, 156, "test", DIM, bold=True)
    for name, (title, unit) in heads.items():
        put(ends[name], 148, title, DIM, ha="right", bold=True)
        put(ends[name], 170, unit, MUTE, 11, ha="right")
    put(1850, 148, "within our limits", DIM, ha="right", bold=True)
    _hline(ax, 186)
    height = min(50.0, 712.0 / max(len(rows), 1))
    y = 186 + height / 2
    for i, row in enumerate(rows):
        up, down = y - 0.2 * height, y + 0.23 * height
        if i == 0 or rows[i - 1]["testcase"] != row["testcase"]:
            put(70, up, row["testcase"], family=MONO, size=12.5)
            put(70, down, row["system"], MUTE, 11)
        put(480, y, WEEKS[row["period"]], DIM, 12)
        for name in SCORES:
            a, end, scale = row["scores"][name], ends[name], 1000.0 if name == "peak" else 1.0
            b, m = f"{a['base'] * scale:.{digits[name]}f}", f"{a['mpc'] * scale:.{digits[name]}f}"
            if name in ("cost", "energy"):
                put(end, up, f"{a['delta_pct']:+.1f} %".replace("-", "−"), tone[a["state"]], 14, ha="right", bold=True)
                put(end, down, f"{b} → {m}", MUTE, 11, ha="right")
            else:
                put(end, y, f"{b} → {m}" if b != m or a["base"] else "–", tone[a["state"]] if b != m else DIM, 13, ha="right",
                    bold=name == "discomfort")
        if row["passed"] is None:
            put(1850, y, "no limits", MUTE, 13, ha="right")
        elif row["passed"]:
            put(1850, y, "✓ yes", GREEN, 14, ha="right", bold=True)
        else:
            put(1850, up, "✗ no", RED, 14, ha="right", bold=True)
            beyond = row["beyond"]
            put(1850, down, " and ".join(beyond) if len(beyond) < 3 else "on all three", MUTE, 11, ha="right")
        if i == len(rows) - 1 or rows[i + 1]["testcase"] != row["testcase"]:
            _hline(ax, y + height / 2)
        y += height
    n = len(rows)
    good = {name: sum(row["scores"][name]["state"] in ("better", "same") for row in rows) for name in SCORES}
    both = sum(all(row["scores"][name]["state"] in ("better", "same") for name in ("cost", "discomfort")) for row in rows)
    figures = [(f"{both} of {n}", "not dearer and not less comfortable"), (f"{good['cost']} of {n}", "not dearer"),
               (f"{good['discomfort']} of {n}", "not less comfortable"),
               (f"{sum(bool(row['passed']) for row in rows)} of {n}", "within our own limits")]
    for x, (value, label) in zip((70, 560, 960, 1420), figures):
        put(x, 926, value, size=19, bold=True)
        put(x, 954, label, DIM, 13)
    put(70, 996, "own controller → moprecont · green = better, white = same, amber = worse, red = beyond our limit · discomfort = "
        "degrees outside the comfort band × hours", DIM, 12.5)
    put(70, 1024, "BOPTEST has no pass mark; the limits are those of our CI gate: " + limits_text(), DIM, 12.5)
    fig.savefig(out, facecolor=BG)
    return fig


def limits_text():
    from bench.run_boptest import GATE_COMFORT_ABS_MARGIN_KH, GATE_COMFORT_REL_MARGIN, GATE_MAX_DELTA_COST_PCT, GATE_MAX_DELTA_ENERGY_PCT
    looser = ", ".join(f"{case}: +{limit:.0f} %" for case, limit in GATE_MAX_DELTA_COST_PCT.items() if limit)
    return (f"cost not higher{f' ({looser})' if looser else ''}, energy +{GATE_MAX_DELTA_ENERGY_PCT:.0f} %, "
            f"discomfort +{100 * GATE_COMFORT_REL_MARGIN:.0f} % + {GATE_COMFORT_ABS_MARGIN_KH:.0f} K·h")


BAT_COLS = [("naive", "no battery", GREY), ("simple", "self-consumption", "#5ab4e6"),
            ("advanced", "LP on forecasts", "#c08ae0"), ("moprecont", "moprecont", GREEN),
            ("best", "perfect foresight", "#f2c94c")]


def battery(res, out):
    fig, ax = _canvas("Home battery benchmark",
                      "moprecont's battery planner against four reference controllers — same house, same forecasts, "
                      "4 weeks of Dutch day-ahead prices (one per season)", res.get("version"))
    houses = res["houses"]
    x0 = [70, 560, 770, 980, 1190, 1400, 1610, 1850]
    heads = ["house", "no battery", "self-consumption", "LP on forecasts", "perfect foresight", "moprecont",
             "default slider", "% of max"]
    for i, h in enumerate(heads):
        ax.text(x0[i], 157, h, color=DIM, fontsize=14, fontweight="bold", family=SANS,
                ha="left" if i == 0 else "right", va="center")
    _hline(ax, 178)
    y = 212
    for key, hres in houses.items():
        c, cap = hres["cost_eur"], hres["capture"]
        ax.text(70, y, hres["label"], color=FG, fontsize=14.5, family=SANS, va="center")
        vals = [("naive", MUTE), ("simple", DIM), ("advanced", DIM), ("best", DIM), ("moprecont", FG),
                ("moprecont_bill", DIM)]
        for i, (k, col) in enumerate(vals, start=1):
            if k not in c:
                continue
            ax.text(x0[i], y - 9, f"€{c[k]:.2f}", color=col, fontsize=13.5, family=MONO, ha="right", va="center",
                    fontweight="bold" if k == "moprecont" else "normal")
            if k != "naive" and cap.get(k) is not None:
                ax.text(x0[i], y + 13, f"{100 * cap[k]:.0f} % of max", color=MUTE, fontsize=11, family=SANS,
                        ha="right", va="center")
        cm = cap.get("moprecont")
        gate = res.get("gate_min_capture", 0.0)
        ax.text(1850, y, f"{100 * cm:.0f} %", color=GREEN if cm >= gate else RED, fontsize=18, fontweight="bold",
                family=SANS, ha="right", va="center")
        _hline(ax, y + 34)
        y += 68
    # bars: share of the maximum saving per controller and house
    y += 26
    ax.text(70, y, "share of the maximum saving (perfect foresight = 100 %)", color=DIM, fontsize=14.5,
            fontweight="bold", family=SANS, va="center")
    lx = 1040
    for k, lab, col in BAT_COLS[1:]:
        ax.add_patch(plt.Rectangle((lx, y - 6), 22, 12, color=col))
        ax.text(lx + 30, y, lab, color=DIM, fontsize=12, family=SANS, va="center")
        lx += 30 + 9.5 * len(lab) + 34
    y += 36
    W = 1250.0
    for key, hres in houses.items():
        cap = hres["capture"]
        ax.text(70, y + 33, hres["label"], color=DIM, fontsize=12.5, family=SANS, va="center")
        yy = y
        for k, lab, col in BAT_COLS[1:]:
            v = cap.get(k) or 0.0
            ax.add_patch(plt.Rectangle((480, yy), max(W * max(v, 0.0), 2), 14, color=col))
            ax.text(490 + W * max(v, 0.0), yy + 7, f"{100 * v:.0f} %", color=FG if k == "moprecont" else MUTE,
                    fontsize=10, family=SANS, va="center", fontweight="bold" if k == "moprecont" else "normal")
            yy += 17
        y += 86
    gate = res.get("gate_min_capture", 0.0)
    ax.text(70, 1000, "4 weeks · buy at market + tax/markup + VAT, sell at market · energy left over valued at the median "
            "buy price · moprecont at trading 1; default slider 0.5 = lower bill, no selling for profit", color=DIM, fontsize=12.5, family=SANS, va="center")
    ax.text(70, 1030, f"CI gate: moprecont ≥ {100 * gate:.0f} % of the maximum on every house and never worse than "
            "self-consumption · synthetic houses and forecast errors, seeded · no data from any real home",
            color=DIM, fontsize=12.5, family=SANS, va="center")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("boptest", "battery"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--version")
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args(argv)
    data = []
    for p in a.inputs:
        with open(p) as f:
            data.append(json.load(f))
    if a.kind == "boptest":
        plt.close(boptest(data, a.out, a.version))
    else:
        battery(data[0], a.out)
    print("card written to", a.out)


if __name__ == "__main__":
    main()
