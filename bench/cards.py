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
WINDOW = {350.0: "cold week d350", 340.0: "cold snap d340"}


def _window_label(r):
    sc = r.get("scenario") or {}
    return sc.get("name") or WINDOW.get(float(r["start_day"]), f"d{int(float(r['start_day']))}")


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
    rows = sorted(results, key=lambda r: (ORDER.index(r["testcase"]) if r["testcase"] in ORDER else 99,
                                          -float(r["start_day"])))
    fig, ax = _canvas("BOPTEST benchmark",
                      "moprecont MPC vs the test case's own baseline controller — same weather for both, "
                      f"{rows[0]['eval_days']:.0f}-day eval after {rows[0]['ident_days']:.0f}-day identification, "
                      "1 h control step", version)
    cols = [(70, "test case", "left"), (480, "weather", "left"), (660, "system", "left"), (1050, "model", "left"),
            (1410, "baseline", "right"), (1670, "moprecont MPC", "right"), (1850, "Δ cost", "right")]
    for x, t, ha in cols:
        ax.text(x, 157, t, color=DIM, fontsize=14.5, fontweight="bold", family=SANS, ha=ha, va="center")
    _hline(ax, 178)
    rh = min(47.0, 470.0 / max(len(rows), 1))
    y = 208
    for r in rows:
        b, m, d = r["baseline"], r["mpc"], r["delta_cost_pct"]
        rm = (r.get("fit") or {}).get("rmse_all")
        ax.text(70, y, r["testcase"], color=FG, fontsize=14, family=MONO, va="center")
        ax.text(480, y, _window_label(r), color=DIM, fontsize=13,
                family=SANS, va="center")
        ax.text(660, y, SYSTEMS.get(r["testcase"], ""), color=DIM, fontsize=13, family=SANS, va="center")
        ax.text(1050, y, f"RMSE {rm:.2f} K" if rm is not None else "prior", color=DIM, fontsize=13, family=SANS,
                va="center")
        ax.text(1410, y, f"{b['energy_kwh']:.1f} kWh · €{b['cost_eur']:.2f}", color=MUTE, fontsize=13, family=MONO,
                ha="right", va="center")
        ax.text(1670, y, f"{m['energy_kwh']:.1f} kWh · €{m['cost_eur']:.2f}", color=FG, fontsize=13, family=MONO,
                ha="right", va="center")
        ax.text(1850, y, f"{d:+.1f} %", color=GREEN if d <= 0 else RED, fontsize=16, fontweight="bold",
                family=SANS, ha="right", va="center")
        _hline(ax, y + rh / 2)
        y += rh
    y += 28
    ax.text(70, y, "cost per case (EUR)", color=DIM, fontsize=14.5, fontweight="bold", family=SANS, va="center")
    y += 32
    mx = max(max(r["baseline"]["cost_eur"], r["mpc"]["cost_eur"]) for r in rows) or 1.0
    bh = min(30.0, (1000 - y) / max(len(rows), 1))
    for r in rows:
        b, m = r["baseline"]["cost_eur"], r["mpc"]["cost_eur"]
        lab = r["testcase"].replace("bestest_", "").replace("_hydronic", "")
        ax.text(70, y, f"{lab} d{r['start_day']:.0f}", color=DIM, fontsize=11.5, family=MONO, va="center")
        wb, wm = 1060 * b / mx, 1060 * m / mx
        ax.add_patch(plt.Rectangle((480, y - 6), max(wb, 2), 7, color=GREY))
        ax.add_patch(plt.Rectangle((480, y + 5), max(wm, 2), 7, color=GREEN if m <= b else RED))
        ax.text(490 + wb, y - 3, f"€{b:.2f}", color=MUTE, fontsize=10.5, family=SANS, va="center")
        ax.text(490 + wm, y + 9, f"€{m:.2f}", color=FG, fontsize=10.5, family=SANS, va="center")
        y += bh
    ax.text(70, 1030, "grey = baseline controller, colored = moprecont MPC (green cheaper, red more expensive) · "
            "cost = energy × synthetic day/night/peak prices over the eval · comfort Kh in the run logs",
            color=DIM, fontsize=13, family=SANS, va="center")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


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
        boptest(data, a.out, a.version)
    else:
        battery(data[0], a.out)
    print("card written to", a.out)


if __name__ == "__main__":
    main()
