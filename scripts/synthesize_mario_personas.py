"""Generate a labelled synthetic Super Mario dataset of six player personas.

    python scripts/synthesize_mario_personas.py --per-persona 30 --days 28

Writes to results/datasets/mario_personas/:

  attempts.csv   one row per life: the game-agnostic attempt log (timestamps,
                 outcome, distance, near misses, jackpots, restart latency,
                 levers in force) plus ground-truth columns prefixed gt_
  sessions.csv   one row per session, with the markers of harm computed from
                 the attempt log by the marker engine
  days.csv       one row per player-day
  players.csv    each player's persona, kind, play style, skill and every
                 hidden parameter of their decision model
  personas.json  the persona definitions
  summary.json   per-persona statistics and how separable the personas are
  README.md      the data card: what is real, what is modelled, how to use it

The stock game is Super Mario Bros 1-1, small Mario, with the designer's
variable-ratio coin bonus at 15% and no limits: nothing intervenes, so this is
what each persona does when left alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harm.control import StockGame
from harm.markers import FEATURES, GameProfile, session_markers, sessionise, window_features
from harm.personas import PERSONAS, STYLES, persona_players
from harm.players import Game, World, simulate

ATTEMPT_COLS = ["player_id", "persona", "day", "session", "attempt", "t_start_h", "t_end_h",
                "clock_hour", "duration_s", "outcome", "x", "progress", "personal_best",
                "died_near_best", "early_death_streak", "near_miss", "opportunities",
                "jackpots", "jackpot_rate", "restart_delay_s", "break_prompt", "continued",
                "restart_latency_s", "session_end", "gt_healthy_pull", "gt_compulsive_pull",
                "gt_p_continue"]


def rng_for(*key):
    return np.random.default_rng([zlib.crc32(k.encode()) if isinstance(k, str) else int(k)
                                  for k in key])


def attempt_row(p, e):
    return [p.uid, p.persona, e["day"], e["session"], e["idx"], round(e["t_start"], 6),
            round(e["t_end"], 6), round(e["t_start"] % 24.0, 3), round(e["dur_s"], 2),
            e["outcome"], round(e["score"], 1), round(e["progress"], 4),
            int(e.get("improved", False)), int(e.get("so_close", False)), e.get("early", 0),
            round(e["near_miss"], 3), e["opportunities"], e["rewards"], e["vr"],
            e["delay_s"], int(e["prompt"]), int(e["continued"]),
            "" if e["latency_s"] is None else round(e["latency_s"], 3),
            e["session_end"] or "", round(e.get("_healthy", 0.0), 4),
            round(e.get("_comp", 0.0), 4), round(e.get("_p", 0.0), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-persona", type=int, default=30)
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/datasets/mario_personas")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    game = Game("mario", level="1-1", powerup="small")
    prof = GameProfile.from_game(game)
    world = World()
    players = persona_players(args.per_persona, world, rng_for(args.seed, "personas"))

    feats, labels, game_feats = [], [], []
    per = {k: {"days_played": [], "min_per_day": [], "session_min": [], "lives_per_session": [],
               "impulsive": [], "chasing": [], "persistence": [], "late_share": [],
               "progress": [], "death_rate": [], "pb_rate": [], "near_miss": []} for k in PERSONAS}
    n_att = n_sess = 0
    fa = open(out / "attempts.csv", "w", newline="", encoding="utf-8")
    fs = open(out / "sessions.csv", "w", newline="", encoding="utf-8")
    fd = open(out / "days.csv", "w", newline="", encoding="utf-8")
    wa, ws, wd = csv.writer(fa), csv.writer(fs), csv.writer(fd)
    wa.writerow(ATTEMPT_COLS)
    ws.writerow(["player_id", "persona", "day", "start_h", "minutes", "lives", "best_x",
                 "impulsive_restarts", "restarts", "near_best_deaths", "chased",
                 "persistence", "ended_by"])
    wd.writerow(["player_id", "persona", "day", "minutes", "sessions", "lives",
                 "gt_healthy_sum", "gt_compulsive_mean"])
    for i, p in enumerate(players):
        ev, dl, _ = simulate(p, game, StockGame(), args.days, rng_for(args.seed, "play", i), world)
        for e in ev:
            wa.writerow(attempt_row(p, e))
        n_att += len(ev)
        by_sess = {}
        for e in ev:
            by_sess.setdefault(e["session"], []).append(e)
        for sid, s in by_sess.items():
            m = session_markers(s, prof)
            ws.writerow([p.uid, p.persona, m["day"], round(m["start"], 4), round(m["minutes"], 2),
                         m["attempts"], max(e["score"] for e in s), m["impulsive_n"], m["restarts"],
                         m["close_n"], m["chase_n"], round(m["persistence"], 3),
                         s[-1]["session_end"]])
        n_sess += len(by_sess)
        for d in dl:
            if d["minutes"] > 0:
                wd.writerow([p.uid, p.persona, d["day"], round(d["minutes"], 2), d["sessions"],
                             d["attempts"], round(d["healthy"], 3),
                             round(d["comp_sum"] / max(d["decisions"], 1), 4)])
        # summaries
        f = window_features(ev, prof, 0, args.days)
        live = [e for e in ev if e["outcome"] != "cut"]
        g = np.array([np.mean([e["progress"] for e in live]) if live else 0,
                      np.mean([e["outcome"] == "fail" for e in live]) if live else 0,
                      np.mean([e.get("improved", 0) for e in live]) if live else 0,
                      np.mean([e["near_miss"] for e in live]) if live else 0])
        feats.append(f)
        game_feats.append(g)
        labels.append(p.persona)
        r = per[p.persona]
        played = [d for d in dl if d["minutes"] > 0]
        r["days_played"].append(len(played) / args.days)
        r["min_per_day"].append(np.mean([d["minutes"] for d in played]) if played else 0)
        sess_min = [s[-1]["session_min"] for s in by_sess.values()]
        r["session_min"].append(np.mean(sess_min) if sess_min else 0)
        r["lives_per_session"].append(len(ev) / max(len(by_sess), 1))
        for k in ("impulsive", "chasing", "persistence", "late_share"):
            r[k].append(f[FEATURES.index(k)])
        r["progress"].append(g[0])
        r["death_rate"].append(g[1])
        r["pb_rate"].append(g[2])
        r["near_miss"].append(g[3])
    for fh in (fa, fs, fd):
        fh.close()

    with open(out / "players.csv", "w", newline="", encoding="utf-8") as fp:
        cols = list(players[0].to_dict())
        w = csv.writer(fp)
        w.writerow(cols + ["play_style", "skill_label"])
        for p in players:
            d = p.to_dict()
            w.writerow([d[c] if not isinstance(d[c], float) else round(d[c], 5) for c in cols]
                       + [STYLES[p.style_i], "as trained" if p.skill_i == 0 else "20% random actions"])
    (out / "personas.json").write_text(json.dumps(PERSONAS, indent=1), encoding="utf-8")

    # How distinguishable are the personas, from observables only?
    X = np.hstack([np.array(feats), np.array(game_feats)])
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    y = np.array(labels)
    names = list(PERSONAS)
    conf = np.zeros((len(names), len(names)), int)
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        cents = np.array([Z[mask & (y == n)].mean(0) for n in names])
        pred = int(np.argmin(((cents - Z[i]) ** 2).sum(1)))
        conf[names.index(y[i]), pred] += 1
    acc = float(np.trace(conf) / conf.sum())

    stats = {k: {m: float(np.mean(v)) for m, v in r.items()} for k, r in per.items()}
    summary = {"players": len(players), "attempts": n_att, "sessions": n_sess, "days": args.days,
               "persona_stats": stats, "separability": {
                   "method": "leave-one-out nearest centroid on standardised 28-day markers "
                             "plus gameplay features (observables only)",
                   "accuracy": acc, "chance": 1 / len(names), "labels": names,
                   "confusion": conf.tolist()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print(f"{len(players)} players, {n_att} lives, {n_sess} sessions over {args.days} days "
          f"({time.time() - t0:.0f}s)\n")
    cols = [("days_played", "days", "{:.0%}"), ("min_per_day", "min/day", "{:.1f}"),
            ("session_min", "min/sess", "{:.1f}"), ("lives_per_session", "lives/sess", "{:.1f}"),
            ("impulsive", "impulsive", "{:.2f}"), ("chasing", "chasing", "{:.2f}"),
            ("persistence", "persist", "{:.2f}"), ("late_share", "late", "{:.0%}"),
            ("progress", "progress", "{:.2f}"), ("death_rate", "deaths", "{:.0%}"),
            ("pb_rate", "new best", "{:.0%}")]
    print(f"{'persona':<19}" + "".join(f"{h:>11}" for _, h, _ in cols))
    for k in names:
        print(f"{k:<19}" + "".join(f"{fmt.format(stats[k][m]):>11}" for m, _, fmt in cols))
    print(f"\npersona recovered from observables: {acc:.0%} (chance {1 / len(names):.0%})")
    print("confusion (rows true, columns predicted):")
    for n, row in zip(names, conf):
        print(f"  {n:<19}" + "".join(f"{v:>5}" for v in row))
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
