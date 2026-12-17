"""Generate a PDF report of a finished replay run.

    python3 bench/make_report.py [--live bench/live.jsonl] [--out bench/replay_year.json]
                                  [--pdf bench/replay_year_report.pdf]

Reads the merged report (JSON) and the live JSONL feed, renders charts + KPI
pages to a PDF with matplotlib (no LaTeX needed).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def load(live_path, out_path):
    recs = []
    with open(live_path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    recs.append(json.loads(ln))
                except Exception:
                    pass
    report = json.load(open(out_path))
    rows = [r for r in recs if r.get("k") is not None and r.get("t") is not None]
    done = next((r for r in recs if r.get("done")), None)
    if done:
        report = done.get("report") or report
    return report, rows


def col(rows, key):
    return np.array([r.get(key) for r in rows], dtype=object)


def numcol(rows, key):
    v = [r.get(key) for r in rows]
    return np.array([np.nan if x is None else float(x) for x in v])


def arrcol(rows, key, zi):
    v = [r.get(key) for r in rows]
    return np.array([np.nan if (a is None or zi >= len(a) or a[zi] is None) else float(a[zi]) for a in v])


def dates(rows):
    return [np.datetime64(int(r["t"]), "s") for r in rows]


def page_text(pdf, title, lines, subtitle=""):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.text(0.08, 0.94, title, fontsize=20, fontweight="bold")
    if subtitle:
        fig.text(0.08, 0.905, subtitle, fontsize=10, color="#555")
    y = 0.86
    for ln in lines:
        if isinstance(ln, tuple):
            txt, style = ln
        else:
            txt, style = ln, {}
        fig.text(0.08, y, txt, fontsize=style.get("size", 10),
                 fontweight=style.get("weight", "normal"),
                 family=style.get("family", "sans-serif"),
                 color=style.get("color", "#111"))
        y -= style.get("dy", 0.022)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default="bench/live.jsonl")
    ap.add_argument("--out", default="bench/replay_year.json")
    ap.add_argument("--pdf", default="bench/replay_year_report.pdf")
    ap.add_argument("--log", default="bench/control.log")
    args = ap.parse_args()

    report, rows = load(args.live, args.out)
    t = dates(rows)
    pdf = PdfPages(args.pdf)

    # ---- page 1: summary
    viol = report.get("violations", {})
    lines = [
        ("moprecont — offline replay jaarsimulatie (PR #78 + #79 tooling)", {"size": 13, "weight": "bold"}),
        (f"seed {report.get('seed')} · {report.get('days')} dagen · step {report.get('step_s')} s · {report.get('cycles')} cycli", {}),
        (f"parallel: {report.get('workers')} workers · wall time {report.get('seconds')} s", {}),
        ("", {}),
        ("KPI's (merged over alle slices)", {"weight": "bold", "size": 12}),
        (f"  ok (alle invariants)      : {report.get('ok')}", {"weight": "bold", "color": "#1a7a1a" if report.get("ok") else "#b00"}),
        (f"  cost MPC plan             : {report.get('cost_plan')} EUR", {}),
        (f"  cost baseline             : {report.get('cost_base')} EUR", {}),
        (f"  delta                     : {report.get('delta_cost_pct')} %  (negatief = MPC goedkoper)", {"weight": "bold"}),
        (f"  comfort onder setpoint    : {report.get('under_kh')} K·u (cumulatief)", {}),
        ("", {}),
        ("Invariants / violaties", {"weight": "bold", "size": 12}),
    ]
    for k, v in viol.items():
        n = len(v) if isinstance(v, list) else v
        lines.append((f"  {k:16s}: {n}", {"color": "#1a7a1a" if not n else "#b00"}))
    # goals switches during the run
    goals_seen = {}
    for r in rows:
        g = r.get("goals")
        if g:
            key = json.dumps(g, sort_keys=True)
            goals_seen.setdefault(key, [r["k"], r["k"], g])
            goals_seen[key][1] = r["k"]
    if len(goals_seen) > 1:
        lines.append(("", {}))
        lines.append(("House goals gewisseld tijdens de run:", {"weight": "bold", "size": 12}))
        for key, (k0, k1, g) in sorted(goals_seen.items(), key=lambda kv: kv[1][0]):
            sp = g.get("setpoints", {})
            lines.append((f"  cycle {k0}-{k1}: mode={g.get('mode')} presence={g.get('presence')} away_k={g.get('away_k')} "
                          f"preheat={g.get('preheat')} sp={sp} ev={g.get('ev_target')}% bat={g.get('battery_mode')}/{g.get('battery_safety')}% "
                          f"hp_supply={g.get('hp_supply')}", {"size": 8.5}))
    lines.append(("", {}))
    lines.append(("Output: bench/replay_year.json (dit rapport), bench/live.jsonl (per-cyclus feed), "
                  "bench/.report.part*.json (per slice), bench/control.log (control-acties)", {"size": 8.5, "color": "#555"}))
    page_text(pdf, "Replay jaarrapport — samenvatting", lines,
              subtitle="moprecont bench/replay.py · synthetisch jaar (geanonimiseerd, seeded) · live dashboard PR #79")

    # ---- page 2: cost
    fig, ax = plt.subplots(figsize=(8.27, 5.5))
    ax.plot(t, numcol(rows, "cost_base"), label="baseline", color="#888")
    ax.plot(t, numcol(rows, "cost_plan"), label="MPC plan", color="#2f6fd0")
    ax.fill_between(t, numcol(rows, "cost_plan"), numcol(rows, "cost_base"), color="#8CCB9B", alpha=0.3, label="besparing")
    ax.set_title(f"Cumulatieve kosten — plan {report.get('cost_plan')} € vs baseline {report.get('cost_base')} € ({report.get('delta_cost_pct')}%)")
    ax.set_ylabel("EUR"); ax.legend(); ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # price + solar/t_out
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.27, 7.5), sharex=True)
    a1.plot(t, numcol(rows, "price"), color="#f2994a", lw=0.8)
    a1.set_title("Day-ahead prijs (€/kWh)"); a1.grid(alpha=0.3)
    a2.plot(t, numcol(rows, "t_out"), color="#56ccf2", lw=0.8, label="T_out °C")
    a2b = a2.twinx(); a2b.fill_between(t, numcol(rows, "solar"), color="#f2c94c", alpha=0.5, label="solar W")
    a2b.set_ylabel("solar W", color="#b8860b"); a2.set_ylabel("°C")
    a2.set_title("Weer"); a2.grid(alpha=0.3)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # ---- page 3: energy flows
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.27, 7.5), sharex=True)
    grid = numcol(rows, "grid_w"); fuse = numcol(rows, "fuse_w")
    a1.plot(t, grid, color="#333", lw=0.7, label="grid import W (negatief = export)")
    a1.axhline(fuse[0] if len(fuse) else 17250, color="#E2675A", ls="--", lw=1, label="fuse 17250 W")
    a1.axhline(0, color="#999", lw=0.5)
    a1.set_title("Netvermogen (grid)"); a1.set_ylabel("W"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
    a2.fill_between(t, numcol(rows, "bat_p"), color="#b28dff", alpha=0.6, label="accu ±W")
    a2b = a2.twinx(); a2b.plot(t, numcol(rows, "soc_pct"), color="#1a7a1a", lw=0.8, label="SoC %")
    a2b.set_ylabel("SoC %", color="#1a7a1a"); a2.set_ylabel("W"); a2.axhline(0, color="#999", lw=0.5)
    a2.set_title("Acchu + SoC"); a2.grid(alpha=0.3)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # ---- page 4: rooms
    fig, ax = plt.subplots(figsize=(8.27, 5.5))
    rooms = list((rows[0].get("measured") or {}).keys())
    colors = ["#2f6fd0", "#1a7a1a", "#f2994a", "#56ccf2", "#b28dff"]
    for i, rm in enumerate(rooms):
        vals = np.array([(r.get("measured") or {}).get(rm) for r in rows], dtype=object)
        vals = np.array([np.nan if v is None else float(v) for v in vals])
        ax.plot(t, vals, lw=0.8, color=colors[i % len(colors)], label=rm)
    zones = list((rows[0].get("setpoints") or {}).keys())
    for i, zn in enumerate(zones[:4]):
        vals = np.array([(r.get("setpoints") or {}).get(zn) for r in rows], dtype=object)
        vals = np.array([np.nan if v is None else float(v) for v in vals])
        ax.plot(t, vals, lw=0.6, ls="--", color=colors[i % len(colors)], alpha=0.7)
    ax.set_title("Kamertemperaturen (lijn) + setpoints (stippel)")
    ax.set_ylabel("°C"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # ---- page 5: HP performance + model
    fig, axs = plt.subplots(2, 2, figsize=(8.27, 10))
    a = axs[0, 0]
    a.plot(t, numcol(rows, "hp_th_w"), color="#f2c94c", lw=0.7, label="Q th (P×COP)")
    a.plot(t, numcol(rows, "hp_el_w"), color="#2f6fd0", lw=0.7, label="P el plan")
    a.plot(t, numcol(rows, "hp_meas_w"), color="#f2994a", lw=0.5, label="P el measured")
    a.set_title("Warmtepomp vermogen"); a.set_ylabel("W"); a.legend(fontsize=7); a.grid(alpha=0.3)
    a = axs[0, 1]
    a.plot(t, numcol(rows, "cop_now"), color="#2f6fd0", lw=0.7, label="COP")
    a.set_title("COP"); a.grid(alpha=0.3); a.legend(fontsize=7)
    a = axs[1, 0]
    for i, zn in enumerate(zones[:4]):
        a.plot(t, arrcol(rows, "rmse", i), lw=0.8, color=colors[i % len(colors)], label=zn)
    a.set_title("RMSE per zone (running, 1-stap ahead) °C"); a.legend(fontsize=7); a.grid(alpha=0.3)
    a = axs[1, 1]
    for i, zn in enumerate(zones[:4]):
        a.plot(t, arrcol(rows, "res", i), lw=0.4, color=colors[i % len(colors)], label=zn)
    a.axhline(0, color="#999", lw=0.5)
    a.set_title("Residu per zone °C"); a.legend(fontsize=7); a.grid(alpha=0.3)
    for a in axs.flat:
        a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # ---- page 6: control log
    try:
        entries = [json.loads(l) for l in open(args.log) if l.strip()]
    except FileNotFoundError:
        entries = []
    lines = [("Control log (bench/control.log)", {"weight": "bold", "size": 12}), ("", {})]
    for e in entries[-40:]:
        d = {k: v for k, v in e.items() if k not in ("ts", "iso", "action")}
        lines.append((f"{e.get('iso')}  {e.get('action'):8s} {json.dumps(d)[:150]}", {"size": 8, "family": "monospace"}))
    page_text(pdf, "Process control & goals log", lines, subtitle="elke start/stop/pause/resume/restart/goals actie tijdens de run")

    pdf.close()
    print(f"PDF geschreven: {args.pdf}")


if __name__ == "__main__":
    main()
