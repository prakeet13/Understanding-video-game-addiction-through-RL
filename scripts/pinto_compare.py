"""Compare the human in the Pinto dataset with our Super Mario agents.

    python scripts/pinto_compare.py

Inputs (all produced by other scripts):
  results/tables/pinto_human_episodes.json   scripts/pinto_human.py
  results/tables/pinto_agent_runs.json       scripts/pinto_agents.py
  results/tables/mario_run_library.json      scripts/mario_build_run_library.py
  results/datasets/mario_personas/attempts.csv  scripts/synthesize_mario_personas.py

Two halves, as everywhere in this project.

GAMEPLAY, on the three levels both played (1-1, 2-1, 4-1): completion, speed,
buttons held, jumps, near-miss exposure, how deaths happen, and how long a
level really is.

DECISIONS, from the human alone: how often they retried after dying, whether
dying close to their best changed that, the time between attempts, and how
sessions ended. This is the half our player model assumes, and the only real
evidence on it the project has so far, from one player.

Outputs: results/tables/pinto_comparison.json, docs/figures/pinto_*.png
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T = Path("results/tables")
FIG = Path("docs/figures")
LEVELS = ["1-1", "2-1", "4-1"]
STYLES = ["standard", "cautious", "collector"]
BUTTONS = ["right", "B", "A", "left", "nothing"]
BUTTON_LABEL = {"right": "right", "B": "run (B)", "A": "jump (A)", "left": "left", "nothing": "nothing"}
NEAR_PX = 24.0
# reference palette, light mode (dataviz skill)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = {"human": "#2a78d6", "standard": "#eb6834", "cautious": "#1baf7a", "collector": "#eda100"}


def style_axes(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def ts(s):
    return datetime.fromisoformat(s)


# ------------------------------------------------------------------ human
def human_gameplay(eps):
    out = {}
    for lv in LEVELS + ["all"]:
        e = [x for x in eps if lv == "all" or x["level"] == lv]
        frames = np.array([x["play_frames"] for x in e], float)
        w = frames / frames.sum()
        out[lv] = {
            "attempts": len(e), "clears": sum(x["outcome"] == "win" for x in e),
            "speed_px_s": float(np.median([x["x_max"] / (x["play_frames"] / 60) for x in e])),
            "buttons": {b: float(sum(wi * x["buttons"][b] for wi, x in zip(w, e))) for b in BUTTONS},
            "jumps_per_s": float(sum(x["jumps"] for x in e) / (frames.sum() / 60)),
            "jump_hold_frames": float(np.mean([x["jump_hold_frames"] for x in e])),
            "near_miss_per_s": float(sum(x["near_miss_frames"] for x in e) / (frames.sum() / 60)),
            "seconds_to_clear": float(np.median([x["play_frames"] / 60 for x in e if x["outcome"] == "win"]))
            if any(x["outcome"] == "win" for x in e) else None,
            "flag_x": float(np.median([x["x_max"] for x in e if x["outcome"] == "win"]))
            if any(x["outcome"] == "win" for x in e) else None,
        }
    deaths = [x["death"] for x in eps if x["death"]]
    out["deaths"] = {"n": len(deaths), "gap_share": float(np.mean([d["type"] == "gap" for d in deaths])),
                     "small_share": float(np.mean([d["power"] == 0 for d in deaths]))}
    return out


def human_decisions(eps):
    eps = sorted(eps, key=lambda x: (x["t_first"], x["episode"]))
    by_sess = defaultdict(list)
    for x in eps:
        by_sess[x["session"]].append(x)
    for s in by_sess.values():
        s.sort(key=lambda x: x["episode"])
    best = defaultdict(float)
    fails, gaps_fail, gaps_win = [], [], []
    for x in eps:
        sess = by_sess[x["session"]]
        k = sess.index(x)
        nxt = sess[k + 1] if k + 1 < len(sess) else None
        if x["outcome"] == "fail":
            prev_best = best[x["level"]]
            fate = "quit" if nxt is None else ("retry" if nxt["level"] == x["level"] else "other level")
            fails.append({"level": x["level"], "near_best": prev_best > 0 and x["x_max"] >= 0.85 * prev_best,
                          "first_try": prev_best == 0, "fate": fate})
        if nxt is not None:
            g = (ts(nxt["t_first"]) - ts(x["t_last"])).total_seconds()
            (gaps_fail if x["outcome"] == "fail" else gaps_win).append(g)
        best[x["level"]] = max(best[x["level"]], x["x_max"])

    def rate(rows, fate):
        return float(np.mean([r["fate"] == fate for r in rows])) if rows else None
    nb = [f for f in fails if f["near_best"]]
    other = [f for f in fails if not f["near_best"] and not f["first_try"]]
    per_level = {}
    for x in eps:
        d = per_level.setdefault(x["level"], {"attempts": 0, "clears": 0})
        d["attempts"] += 1
        d["clears"] += x["outcome"] == "win"
    sessions = []
    for sid, s in by_sess.items():
        sessions.append({"session": sid, "episodes": len(s),
                         "minutes": (ts(s[-1]["t_last"]) - ts(s[0]["t_first"])).total_seconds() / 60,
                         "date": s[0]["t_first"][:10], "ended_on": s[-1]["outcome"],
                         "ended_level": s[-1]["level"]})
    streaks, cur = [], defaultdict(int)
    for x in eps:
        if x["outcome"] == "fail":
            cur[x["level"]] += 1
        else:
            if cur[x["level"]]:
                streaks.append(cur[x["level"]])
            cur[x["level"]] = 0
    return {
        "fails": len(fails),
        "after_fail": {f: rate(fails, f) for f in ("retry", "other level", "quit")},
        "after_near_best_fail": {"n": len(nb), **{f: rate(nb, f) for f in ("retry", "quit")}},
        "after_other_fail": {"n": len(other), **{f: rate(other, f) for f in ("retry", "quit")}},
        "near_best_share_of_repeat_fails": len(nb) / max(len(nb) + len(other), 1),
        "gap_after_fail_s": {"n": len(gaps_fail), "median": float(np.median(gaps_fail)),
                             "p10": float(np.percentile(gaps_fail, 10)),
                             "p90": float(np.percentile(gaps_fail, 90)), "values": gaps_fail},
        "gap_after_clear_s": {"n": len(gaps_win), "median": float(np.median(gaps_win)),
                              "values": gaps_win},
        "fail_streaks_before_clear": {"n": len(streaks), "median": float(np.median(streaks)) if streaks else 0,
                                      "max": int(max(streaks)) if streaks else 0},
        "per_level": per_level, "sessions": sessions,
    }


# ------------------------------------------------------------------ agents
def agent_gameplay(ag):
    acts = [set(a) for a in ag["actions"]]
    fs = ag["frame_skip"]
    out = {}
    for style in STYLES:
        for lv in LEVELS + ["all"]:
            runs = [r for c in ag["cells"] if c["style"] == style and c["skill"] == 0.0
                    and (lv == "all" or c["level"] == lv) for r in c["runs"]]
            steps = [s for r in runs for s in r["steps"]]
            A = np.array([s[0] for s in steps])
            held = {b: float(np.mean([b in acts[a] for a in A])) for b in ("right", "B", "A", "left")}
            held["nothing"] = float(np.mean([acts[a] == {"NOOP"} for a in A]))
            secs = len(steps) * fs / 60
            jumps, holds = 0, []
            for r in runs:
                on = [("A" in acts[s[0]]) for s in r["steps"]]
                cur = 0
                for i, o in enumerate(on):
                    if o and (i == 0 or not on[i - 1]):
                        jumps += 1
                    if o:
                        cur += 1
                    elif cur:
                        holds.append(cur * fs)
                        cur = 0
            deaths = [r for r in runs if r["died"]]
            out[f"{style}/{lv}"] = {
                "attempts": len(runs), "clears": sum(r["flag"] for r in runs),
                "speed_px_s": float(np.median([r["x"] / (r["frames"] / 60) for r in runs])),
                "buttons": held, "jumps_per_s": jumps / secs,
                "jump_hold_frames": float(np.mean(holds)) if holds else 0.0,
                "near_miss_per_s": float(sum(s[3] <= NEAR_PX for s in steps) / secs),
                "gap_death_share": float(np.mean([r["gap_death"] for r in deaths])) if deaths else None,
                "x_median": float(np.median([r["x"] for r in runs])),
            }
    return out


def model_gaps(path, limit=200000):
    """Between-attempt gaps in the synthetic personas: dead time + latency."""
    gaps, last = [], {}
    with open(path, encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i >= limit:
                break
            key = (row["player_id"], row["session"])
            if key in last:
                gaps.append((float(row["t_start_h"]) - last[key]) * 3600)
            last[key] = float(row["t_end_h"])
    return np.array(gaps)


# ------------------------------------------------------------------ figures
def fig_buttons(H, A):
    fig, ax = plt.subplots(figsize=(7.2, 3.2), facecolor=SURF)
    style_axes(ax)
    series = [("human", H["all"]["buttons"], "human, all 32 levels")] + \
             [(s, A[f"{s}/all"]["buttons"], f"{s} agent") for s in STYLES]
    w = 0.19
    x = np.arange(len(BUTTONS))
    for k, (key, b, lab) in enumerate(series):
        ax.bar(x + (k - 1.5) * (w + 0.01), [b[k_] for k_ in BUTTONS], w, color=C[key],
               label=lab, edgecolor=SURF, linewidth=1.0)
    ax.set_xticks(x, [BUTTON_LABEL[b] for b in BUTTONS])
    ax.set_ylabel("share of play time held")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15),
              labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "pinto_buttons.png", dpi=200, facecolor=SURF)
    plt.close(fig)


def fig_trajectories(eps, ag):
    fig, ax = plt.subplots(figsize=(7.2, 3.2), facecolor=SURF)
    style_axes(ax)
    first = True
    for e in eps:
        if e["level"] != "1-1":
            continue
        t = [f / 60 for f, _ in e["trajectory"]]
        x = [v for _, v in e["trajectory"]]
        ax.plot(t, x, color=C["human"], linewidth=2, label="human (5 clears)" if first else None)
        first = False
    fs = ag["frame_skip"]
    for style in STYLES:
        lab = True
        for c in ag["cells"]:
            if c["level"] != "1-1" or c["style"] != style or c["skill"] != 0.0:
                continue
            for r in c["runs"][:6]:
                st = r["steps"]
                ax.plot([i * fs / 60 for i in range(len(st))], [s[1] for s in st], color=C[style],
                        linewidth=1.2, alpha=0.85, label=f"{style} agent" if lab else None)
                lab = False
    ax.set_xlabel("seconds into the attempt")
    ax.set_ylabel("distance x (pixels)")
    ax.set_xlim(0, 45)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "pinto_trajectories_1-1.png", dpi=200, facecolor=SURF)
    plt.close(fig)


def fig_levels(D):
    order = [f"{w}-{l}" for w in range(1, 9) for l in range(1, 5)]
    pl = D["per_level"]
    clears = [pl.get(k, {}).get("clears", 0) for k in order]
    fails = [pl.get(k, {}).get("attempts", 0) - pl.get(k, {}).get("clears", 0) for k in order]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), facecolor=SURF)
    style_axes(ax)
    x = np.arange(len(order))
    ax.bar(x, clears, 0.7, color=C["human"], label="cleared", edgecolor=SURF, linewidth=1.0)
    ax.bar(x, fails, 0.7, bottom=clears, color=C["standard"], label="died", edgecolor=SURF, linewidth=1.0)
    ax.set_xticks(x, order, rotation=90, fontsize=7)
    ax.set_ylabel("attempts")
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "pinto_attempts_per_level.png", dpi=200, facecolor=SURF)
    plt.close(fig)


def fig_gaps(D, mg):
    fig, ax = plt.subplots(figsize=(7.2, 3.0), facecolor=SURF)
    style_axes(ax)
    h = np.sort(np.array(D["gap_after_fail_s"]["values"]))
    m = np.sort(mg)
    ax.step(h, np.arange(1, len(h) + 1) / len(h), where="post", color=C["human"], linewidth=2,
            label=f"human, after a death (n={len(h)})")
    ax.step(m, np.arange(1, len(m) + 1) / len(m), where="post", color=C["standard"], linewidth=2,
            label="our player model, synthetic personas")
    ax.set_xscale("log")
    ax.set_xlabel("seconds from the end of one attempt to the start of the next (log scale)")
    ax.set_ylabel("share of attempts")
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "pinto_gaps.png", dpi=200, facecolor=SURF)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    eps = json.loads((T / "pinto_human_episodes.json").read_text(encoding="utf-8"))["episodes"]
    ag = json.loads((T / "pinto_agent_runs.json").read_text(encoding="utf-8"))
    lib = json.loads((T / "mario_run_library.json").read_text(encoding="utf-8"))
    H, D, A = human_gameplay(eps), human_decisions(eps), agent_gameplay(ag)
    mg = model_gaps(Path("results/datasets/mario_personas/attempts.csv"))
    lengths = {lv: {"library_p99": lib["level_length"][lv], "human_flag_x": H[lv]["flag_x"]} for lv in LEVELS}

    # Which agent style moves most like the human? L1 distance between
    # button-hold profiles, all levels pooled for the human.
    hb = np.array([H["all"]["buttons"][b] for b in BUTTONS])
    dist = {s: float(np.abs(np.array([A[f"{s}/all"]["buttons"][b] for b in BUTTONS]) - hb).sum())
            for s in STYLES}

    # Early pace: seconds to first reach x = 600. Whole-level speed is not
    # comparable: the human takes 1-1's underground pipe, which moves x
    # through a separate coordinate range, and the agents die early.
    X0 = 600
    pace = {}
    for lv in LEVELS:
        hs = [next((f / 60 for f, x in e["trajectory"] if x >= X0), None)
              for e in eps if e["level"] == lv]
        pace[f"human/{lv}"] = {"reached": sum(t is not None for t in hs), "of": len(hs),
                               "median_s": float(np.median([t for t in hs if t is not None]))}
        for st in STYLES:
            ts = [next((i * ag["frame_skip"] / 60 for i, s_ in enumerate(r["steps"]) if s_[1] >= X0), None)
                  for c in ag["cells"] if c["level"] == lv and c["style"] == st and c["skill"] == 0.0
                  for r in c["runs"]]
            ok = [t for t in ts if t is not None]
            pace[f"{st}/{lv}"] = {"reached": len(ok), "of": len(ts),
                                  "median_s": float(np.median(ok)) if ok else None}

    out = {"pace_to_600px": pace, "human_gameplay": H, "human_decisions": {k: v for k, v in D.items()},
           "agent_gameplay": A, "level_lengths": lengths, "button_profile_L1": dist,
           "model_gap_s": {"n": int(len(mg)), "median": float(np.median(mg)),
                           "p10": float(np.percentile(mg, 10)), "p90": float(np.percentile(mg, 90))}}
    (T / "pinto_comparison.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    fig_buttons(H, A)
    fig_trajectories(eps, ag)
    fig_levels(D)
    fig_gaps(D, mg)

    print("GAMEPLAY on 1-1, 2-1, 4-1")
    print(f"  {'':<18}{'clears':>9}{'px/s':>8}{'jumps/s':>9}{'hold f':>8}{'near/s':>8}")
    for lv in LEVELS:
        h = H[lv]
        print(f"  human {lv:<12}{h['clears']:>4}/{h['attempts']:<4}{h['speed_px_s']:>8.0f}"
              f"{h['jumps_per_s']:>9.2f}{h['jump_hold_frames']:>8.1f}{h['near_miss_per_s']:>8.2f}")
        for s in STYLES:
            a = A[f"{s}/{lv}"]
            print(f"  {s:<9} {lv:<8}{a['clears']:>4}/{a['attempts']:<4}{a['speed_px_s']:>8.0f}"
                  f"{a['jumps_per_s']:>9.2f}{a['jump_hold_frames']:>8.1f}{a['near_miss_per_s']:>8.2f}")
    print("\nbuttons held (share of play time), human all levels vs agents all levels")
    print("  " + "".join(f"{BUTTON_LABEL[b]:>11}" for b in BUTTONS))
    print(f"  {'human':<10}" + "".join(f"{H['all']['buttons'][b]:>11.2f}" for b in BUTTONS))
    for s in STYLES:
        print(f"  {s:<10}" + "".join(f"{A[s + '/all']['buttons'][b]:>11.2f}" for b in BUTTONS)
              + f"   L1 distance to human {dist[s]:.2f}")
    print(f"\nlevel length: {lengths}")
    print(f"human deaths: {H['deaths']}")
    for s in STYLES:
        print(f"  {s} gap-death share {A[s + '/all']['gap_death_share']}")
    print("\nDECISIONS (human)")
    for k in ("after_fail", "after_near_best_fail", "after_other_fail", "fail_streaks_before_clear"):
        print(f"  {k}: {D[k]}")
    g = D["gap_after_fail_s"]
    print(f"  gap after a death: median {g['median']:.0f} s (p10 {g['p10']:.0f}, p90 {g['p90']:.0f}, n {g['n']})")
    print(f"  our model: median {np.median(mg):.1f} s (p10 {np.percentile(mg, 10):.1f}, "
          f"p90 {np.percentile(mg, 90):.1f})")
    for s in D["sessions"]:
        print(f"  session {s['session']} {s['date']}: {s['episodes']} attempts, {s['minutes']:.0f} min, "
              f"ended on a {s['ended_on']} at {s['ended_level']}")


if __name__ == "__main__":
    main()
