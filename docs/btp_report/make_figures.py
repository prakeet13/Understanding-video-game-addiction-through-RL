"""Figures for the B.Tech project report (docs/btp_report/).

    python docs/btp_report/make_figures.py

Reads results/tables/safe_limit_study.json and marker_transfer.json, writes
PNGs next to this file. Colours follow the reference palette of the dataviz
skill (light mode): slot 1 blue for our system, slot 2 orange for baselines.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SURF, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
OURS, BASE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.size": 10})


def axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def tradeoff(W):
    w = W[0]                       # nominal world
    P = {r["policy"]: r for r in w["control"]}
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    axes(ax)
    base = [("hard timer", "hard timer"), ("stop at life boundary", "stop at boundary"),
            ("one-size soft controls", "same rules for everyone")]
    for k, lab in base:
        r = P[k]
        ax.plot(100 * r["intervened_share"], r["hard_stops_per_100_sessions"], "o", ms=8,
                color=BASE, mec="white", mew=1.5)
        dx, ha = (2, "left") if r["intervened_share"] < 0.5 else (-2, "right")
        dy = 0.35 if k == "hard timer" else -0.65
        ax.annotate(lab, (100 * r["intervened_share"], r["hard_stops_per_100_sessions"]),
                    xytext=(100 * r["intervened_share"] + dx, r["hard_stops_per_100_sessions"] + dy),
                    fontsize=9, color=INK, ha=ha)
    sweep = [("safe-limit controller (delta=0.3)", "0.3"),
             ("safe-limit controller (day-aware)", "0.1"),
             ("safe-limit controller (delta=0.03)", "0.03")]
    xs = [100 * P[k]["intervened_share"] for k, _ in sweep]
    ys = [P[k]["hard_stops_per_100_sessions"] for k, _ in sweep]
    ax.plot(xs, ys, "-", color=OURS, lw=2)
    ax.plot(xs, ys, "o", ms=8, color=OURS, mec="white", mew=1.5)
    offs = {"0.3": (2, 0.35, "left"), "0.1": (-2.5, -0.95, "right"), "0.03": (2, -0.95, "left")}
    for x, y, (_, d) in zip(xs, ys, sweep):
        dx, dy, ha = offs[d]
        ax.annotate(f"our system, risk level {d}", (x, y), xytext=(x + dx, y + dy),
                    fontsize=9, color=INK, ha=ha)
    ax.set_xlabel("lives played with any setting changed (%)")
    ax.set_ylabel("hard stops per 100 sessions")
    ax.set_xlim(-5, 110)
    ax.set_ylim(0, 13)
    fig.tight_layout()
    fig.savefig(HERE / "fig_tradeoff.png", dpi=220)
    plt.close(fig)


def worlds(W):
    ev = [w for w in W if w["params"]["model"] == "event"]
    names = ["nominal"] + [f"world {i + 1}" for i in range(len(ev) - 1)]
    t = [next(r for r in w["control"] if r["policy"] == "hard timer")["hard_stops_per_100_sessions"] for w in ev]
    s = [next(r for r in w["control"] if r["policy"] == "safe-limit controller (day-aware)")
         ["hard_stops_per_100_sessions"] for w in ev]
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(ev))[::-1]
    for yi, a, b in zip(y, t, s):
        ax.plot([b, a], [yi, yi], color=GRID, lw=2.5, zorder=1)
    ax.plot(t, y, "o", ms=8, color=BASE, mec="white", mew=1.5, label="hard timer", zorder=2)
    ax.plot(s, y, "o", ms=8, color=OURS, mec="white", mew=1.5, label="our system", zorder=3)
    for yi, a, b in zip(y, t, s):
        ax.text(a + 0.4, yi, f"{1 - b / a:.0%} fewer", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, names)
    ax.set_xlabel("hard stops per 100 sessions")
    ax.set_xlim(0, 18)
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "fig_worlds.png", dpi=220)
    plt.close(fig)


def main():
    W = json.loads((ROOT / "results/tables/safe_limit_study.json").read_text(encoding="utf-8"))["worlds"]
    tradeoff(W)
    worlds(W)
    print("figures written to", HERE)


if __name__ == "__main__":
    main()
