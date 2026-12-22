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
GREEN, RED, GREY = "#2fbf71", "#e05252", "#7a858f"
SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"

SYSTEMS = {"bestest_hydronic_heat_pump": "1 zone · HP · floor", "twozone_apartment_hydronic": "2 zones · HP · floor",
           "bestest_hydronic": "1 zone · gas · radiators", "multizone_residential_hydronic": "5 zones + hall · gas · radiators",
           "bestest_air": "1 zone · direct air"}
ORDER = list(SYSTEMS)
SCENARIOS = {"custom_cold_week": "day/night/peak prices", "custom_cold_snap": "day/night/peak prices",
             "official_constant": "constant price", "official_winter_peak": "winter peak-day prices",
             "official_winter_typical": "winter typical-day prices", "official_autumn_typical": "autumn typical-day prices"}
AXES = ("cost", "energy", "kh_under", "kh_over")
AXIS_LABELS = {"cost": "cost", "energy": "energy", "kh_under": "too cold", "kh_over": "too warm"}


def boptest_rows(results):
    """What the card shows: per run the four gated figures, each "better" than the baseline, "within"
    its limit or "beyond" it. The limits are the ones of the CI gate, applied to the longer window."""
    from bench.run_boptest import benchmark_gate, change_pct
    order = {case: i for i, case in enumerate(ORDER)}
    rows = []
    for r in sorted(results, key=lambda r: (order.get(r["testcase"], 99), -float(r["start_day"]),
                                            (r.get("scenario") or {}).get("name") or "")):
        base, mpc = r["baseline"], r["mpc"]
        gate = benchmark_gate(r["testcase"], change_pct(mpc["cost_eur"], base["cost_eur"]),
                              change_pct(mpc["energy_kwh"], base["energy_kwh"]), base, mpc)
        axes = {}
        for name, key in zip(AXES, ("cost_eur", "energy_kwh", "kh_under", "kh_over")):
            axis = gate["axes"].get(name) or {"limit": None, "passed": None}
            b, m = float(base[key]), float(mpc[key])
            state = "beyond" if axis["passed"] is False else "better" if m < b - 0.005 else "within"
            axes[name] = {"base": b, "mpc": m, "delta_pct": axis.get("delta_pct"), "limit": axis["limit"], "state": state}
        scenario = (r.get("scenario") or {}).get("name")
        rows.append({"testcase": r["testcase"], "system": SYSTEMS.get(r["testcase"], ""),
                     "week": f"from day {float(r['start_day']):.0f}", "prices": SCENARIOS.get(scenario, scenario or ""),
                     "rmse": (r.get("fit") or {}).get("rmse_all"), "axes": axes, "passed": gate["passed"],
                     "beyond": [AXIS_LABELS[name] for name in AXES if axes[name]["state"] == "beyond"]})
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
    fig, ax = _canvas("BOPTEST benchmark",
                      "moprecont MPC against the building's own controller: same weather, "
                      f"{first['eval_days']:.0f} days measured after {first['ident_days']:.0f} days of learning, "
                      f"a decision every {float(first.get('step_s') or 900) / 60:.0f} minutes", version)

    def put(x, y, text, color=FG, size=13.5, family=SANS, ha="left", bold=False):
        ax.text(x, y, text, color=color, fontsize=size, family=family, ha=ha, va="center",
                fontweight="bold" if bold else "normal")

    tone = {"better": GREEN, "within": FG, "beyond": RED}
    ends = {"cost": 955, "energy": 1240, "kh_under": 1462, "kh_over": 1688}
    put(70, 160, "building", DIM, bold=True)
    put(500, 160, "week and prices", DIM, bold=True)
    for name, title in (("cost", "cost"), ("energy", "energy"), ("kh_under", "too cold (K·h)"), ("kh_over", "too warm (K·h)")):
        put(ends[name], 160, title, DIM, ha="right", bold=True)
    put(1850, 160, "within limits", DIM, ha="right", bold=True)
    _hline(ax, 182)
    height = min(50.0, 700.0 / max(len(rows), 1))
    y = 182 + height / 2
    for row in rows:
        up, down = y - 0.2 * height, y + 0.22 * height
        put(70, up, row["testcase"], family=MONO, size=12.5)
        put(70, down, row["system"] + (f" · model error {row['rmse']:.2f} K" if row["rmse"] is not None else " · start model"),
            MUTE, 11)
        put(500, up, row["week"], size=12.5)
        put(500, down, row["prices"], MUTE, 11)
        for name in AXES:
            a, end = row["axes"][name], ends[name]
            if name in ("cost", "energy"):
                text = f"€{a['base']:.2f} → €{a['mpc']:.2f}" if name == "cost" else f"{a['base']:.1f} → {a['mpc']:.1f} kWh"
                delta = "–" if a["delta_pct"] is None or a["delta_pct"] != a["delta_pct"] else f"{a['delta_pct']:+.1f} %".replace("-", "−")
                put(end, up, delta, tone[a["state"]], 15, ha="right", bold=True)
                put(end, down, text + (f"  (max {a['limit']:+.0f} %)".replace("+0 ", "0 ") if a["limit"] is not None else ""), MUTE, 11, ha="right")
            else:
                put(end, up, f"{a['base']:.1f} → {a['mpc']:.1f}", tone[a["state"]], 14, ha="right", bold=True)
                put(end, down, f"max {a['limit']:.1f}" if a["limit"] is not None else "no limit", MUTE, 11, ha="right")
        if row["passed"] is None:
            put(1850, y, "no limits", MUTE, 13, ha="right")
        elif row["passed"]:
            put(1850, y, "✓ yes", GREEN, 15, ha="right", bold=True)
        else:
            put(1850, up, "✗ no", RED, 15, ha="right", bold=True)
            beyond = row["beyond"]
            put(1850, down, ", ".join(beyond) if len(beyond) < 3 else f"{len(beyond)} of 4 limits", MUTE, 11, ha="right")
        _hline(ax, y + height / 2)
        y += height
    count = {name: sum(row["axes"][name]["state"] == "better" for row in rows) for name in AXES}
    figures = [(f"{sum(bool(row['passed']) for row in rows)} of {len(rows)}", "within every limit"),
               (f"{count['cost']} of {len(rows)}", "cheaper"), (f"{count['energy']} of {len(rows)}", "less energy"),
               (f"{count['kh_under']} of {len(rows)}", "less cold"),
               (f"{sum(row['axes']['kh_over']['mpc'] <= row['axes']['kh_over']['base'] + 0.005 for row in rows)} of {len(rows)}",
                "no warmer")]
    for x, (value, label) in zip((70, 425, 780, 1135, 1490), figures):
        put(x, 922, value, size=20, bold=True)
        put(x, 952, label, DIM, 13)
    put(70, 996, "building's own controller → moprecont · green = better than that controller, white = not better but within the "
        "limit, red = beyond the limit", DIM, 12.5)
    put(70, 1024, "limits of the CI gate, here on the full week: cost not higher (bestest_hydronic: +20 %), energy +10 %, "
        "comfort 25 % + 2 K·h worse · K·h = degrees outside the BOPTEST comfort band × hours", DIM, 12.5)
    fig.savefig(out, facecolor=BG)
    return fig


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
