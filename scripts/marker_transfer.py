"""Do the markers, and a detector trained on them, carry across games?

    python scripts/marker_transfer.py

The same synthetic people play three games with very different paces: Flappy
Bird (attempts of seconds), Super Mario Bros (about 12 s) and Hill Climb Racing
(over a minute). The marker engine sees only the attempt log of each.

  1  COMPUTE      the engine runs on all three logs with no game-specific code
  2  SEPARATE     at-risk players score higher than healthy ones, in every game
  3  SAME LEVERS  a cooldown and a jackpot cut move the markers the same way in
                  every game
  4  TRANSFER     a detector trained on two games, tested on the third, which
                  it has never seen. Three versions of the input:
                    raw         impulsive = faster than 1.5 s, in every game
                    tempo       impulsive = faster than 12% of a typical attempt
                    tempo+std   as tempo, and each game's features standardised
                                on that game's own *unlabelled* players, so a
                                new game needs data but no labels
                  against a detector trained on the target game itself.

Step 4 is run under three assumptions about how restart latency scales with a
game's pace (beta_tempo 0, 0.4, 0.8), because whether raw thresholds transfer
depends entirely on that, and nobody has measured it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harm.control import STOCK, StockGame
from harm.markers import (FEATURES, GameProfile, ProfileEstimator, pooled_markers,
                          window_features)
from harm.models import Detector, auc, ppv, threshold_at_recall
from harm.players import Game, World, sample_players, simulate

GAMES = {"flappy": dict(), "mario": dict(level="1-1", powerup="small"), "hcr": dict()}


def rng_for(*key):
    return np.random.default_rng([zlib.crc32(k.encode()) if isinstance(k, str) else int(k)
                                  for k in key])


class Fixed(StockGame):
    def __init__(self, name, **lev):
        self.name, self.lev = name, {**STOCK, **lev}

    def session_start(self, ctx):
        return {**self.lev, "delay": 0}

    def between(self, ctx, ev):
        return dict(self.lev), False


def windows(players, game, world, seed, prof, days=28):
    raw, norm, y, own = [], [], [], []
    for i, p in enumerate(players):
        ev, _, _ = simulate(p, game, StockGame(), days, rng_for(seed, game.name, i), world)
        for w in range(days // 7):
            raw.append(window_features(ev, prof, 7 * w, 7 * w + 7, normalised=False))
            norm.append(window_features(ev, prof, 7 * w, 7 * w + 7, normalised=True))
            y.append(float(p.at_risk))
            own.append(i)
    return {"raw": np.array(raw), "tempo": np.array(norm), "y": np.array(y), "own": np.array(own),
            "yp": np.array([float(p.at_risk) for p in players])}


def auto_windows(players, game, world, seed, n_cal=None):
    """The engine told nothing about the game. Pass 1 learns the profile from
    the first `n_cal` players' logs (all of them if None), pass 2 computes
    features with it; standardisation also uses only those players. The logs
    are regenerated identically from the same seeds, so nothing is stored."""
    n_cal = n_cal or len(players)
    est = ProfileEstimator()
    for i, p in enumerate(players[:n_cal]):
        ev, _, _ = simulate(p, game, StockGame(), 28, rng_for(seed, game.name, i), world)
        est.add(ev)
    prof = est.profile(game.name)
    X, y, own = [], [], []
    for i, p in enumerate(players):
        ev, _, _ = simulate(p, game, StockGame(), 28, rng_for(seed, game.name, i), world)
        for w in range(4):
            X.append(window_features(ev, prof, 7 * w, 7 * w + 7, normalised=True))
            y.append(float(p.at_risk))
            own.append(i)
    X, own = np.array(X), np.array(own)
    ref = X[own < n_cal]
    return {"auto": (X - ref.mean(0)) / (ref.std(0) + 1e-9), "y": np.array(y), "own": own,
            "yp": np.array([float(p.at_risk) for p in players]),
            "profile": {"median_attempt_s": prof.median_attempt_s, "dead_time_s": prof.overhead_s,
                        "session_gap_min": prof.session_gap_min,
                        "impulsive_s": prof.impulsive_s(True)}}


def pscores(det, X, own, n):
    s = det.score(X)
    return np.array([s[own == i].mean() for i in range(n)])


def standardise(X, ref):
    return (X - ref.mean(0)) / (ref.std(0) + 1e-9)


def evaluate(det, tr_sets, te, key, n_te):
    """Threshold set on the training games (recall 0.8), applied unchanged."""
    s_tr = np.concatenate([pscores(det, d[key], d["own"], len(d["yp"])) for d in tr_sets])
    y_tr = np.concatenate([d["yp"] for d in tr_sets])
    thr = threshold_at_recall(s_tr, y_tr, 0.8)
    s = pscores(det, te[key], te["own"], n_te)
    flag = s >= thr
    tpr = float(flag[te["yp"] > 0.5].mean())
    fpr = float(flag[te["yp"] < 0.5].mean())
    return {"auc": auc(s, te["yp"]), "recall": tpr, "fpr": fpr,
            "precision_at_3pct": ppv(tpr, fpr, 0.03)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=200)
    ap.add_argument("--lever-players", type=int, default=150)
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--out", default="results/tables/marker_transfer.json")
    args = ap.parse_args()
    t0 = time.time()
    games = {g: Game(g, **kw) for g, kw in GAMES.items()}
    profs = {g: GameProfile.from_game(games[g]) for g in games}
    out = {"games": {g: {"median_attempt_s": profs[g].median_attempt_s,
                         "impulsive_raw_s": profs[g].impulsive_s(False),
                         "impulsive_tempo_s": profs[g].impulsive_s(True)} for g in games}}
    for g, v in out["games"].items():
        print(f"{g:<7} typical attempt {v['median_attempt_s']:5.1f} s   impulsive threshold: "
              f"raw {v['impulsive_raw_s']:.2f} s, tempo {v['impulsive_tempo_s']:.2f} s")

    # ---------------------------------------------------- 2, 3 at beta 0.4
    world = World(beta_tempo=0.4)
    sep, lev = {}, {}
    for g, game in games.items():
        ppl = sample_players(args.lever_players, world, rng_for(args.seed, "lv"), prevalence=0.1)
        lev[g] = {}
        for pol in (Fixed("stock"), Fixed("cooldown 3 s", delay=3), Fixed("cooldown 10 s", delay=10),
                    Fixed("no jackpots", vr=0.0)):
            n_imp = n_r = n_ch = n_c = mins = sess = comp = dec = 0.0
            for i, p in enumerate(ppl):
                ev, dl, _ = simulate(p, game, pol, 14, rng_for(args.seed, g, i), world)
                pm = pooled_markers(ev, profs[g])
                n_imp += pm["impulsive"] * pm["restarts"]
                n_r += pm["restarts"]
                n_ch += pm["chasing"] * pm["close"]
                n_c += pm["close"]
                mins += sum(d["minutes"] for d in dl)
                sess += sum(d["sessions"] for d in dl)
                comp += sum(d["comp_sum"] for d in dl)
                dec += sum(d["decisions"] for d in dl)
            lev[g][pol.name] = {"impulsive": n_imp / max(n_r, 1), "chasing": n_ch / max(n_c, 1),
                                "session_min": mins / max(sess, 1),
                                "compulsive_pull": comp / max(dec, 1)}
        print(f"\n{g}: lever effects (vs stock)  ({time.time() - t0:.0f}s)")
        base = lev[g]["stock"]
        for k, v in lev[g].items():
            print(f"  {k:<14} impulsive {v['impulsive']:.2f}  chasing {v['chasing']:.2f}  "
                  f"session {v['session_min']:5.1f} min  pull {v['compulsive_pull']:.2f}")
    directions = {}
    for k in ("cooldown 3 s", "cooldown 10 s", "no jackpots"):
        for m in ("impulsive", "chasing", "session_min"):
            signs = {g: float(np.sign(lev[g][k][m] - lev[g]["stock"][m])) for g in games}
            directions[f"{k} -> {m}"] = {"signs": signs, "same_in_all": len(set(signs.values())) == 1}
    print("\nsame direction in every game:")
    for k, v in directions.items():
        print(f"  {k:<32} {'yes' if v['same_in_all'] else 'NO '}  {v['signs']}")

    # ---------------------------------------------------- 1, 2, 4 per beta
    transfer = {}
    for beta in (0.0, 0.4, 0.8):
        world = World(beta_tempo=beta)
        data = {}
        for g, game in games.items():
            tr = sample_players(args.players, world, rng_for(args.seed, "tr", int(beta * 10)), prevalence=0.2)
            te = sample_players(args.players, world, rng_for(args.seed, "te", int(beta * 10)), prevalence=0.2)
            data[g] = (windows(tr, game, world, args.seed + 1, profs[g]),
                       windows(te, game, world, args.seed + 2, profs[g]))
            for d in data[g]:
                d["tempo+std"] = standardise(d["tempo"], d["tempo"])
            # the test set is standardised on its own unlabelled windows
        if beta == 0.4:
            out["computable"] = {g: bool(np.isfinite(np.vstack([data[g][0]["tempo"], data[g][1]["tempo"]])).all())
                                 for g in games}
            for g in games:
                X, yp, own = data[g][1]["tempo"], data[g][1]["yp"], data[g][1]["own"]
                Xp = np.array([X[own == i].mean(0) for i in range(len(yp))])
                a, h = Xp[yp > 0.5], Xp[yp < 0.5]
                sd = np.sqrt((a.var(0) + h.var(0)) / 2) + 1e-9
                sep[g] = dict(zip(FEATURES, map(float, (a.mean(0) - h.mean(0)) / sd)))
            print("\nat-risk minus healthy, in pooled standard deviations (beta 0.4):")
            print("  " + " ".join(f"{f[:10]:>11}" for f in FEATURES))
            for g in games:
                print(f"  {g:<7}" + " ".join(f"{sep[g][f]:>11.2f}" for f in FEATURES))
        # The engine told nothing: profiles learned from each game's own logs.
        auto = {}
        for g, game in games.items():
            tr = sample_players(args.players, world, rng_for(args.seed, "tr", int(beta * 10)), prevalence=0.2)
            te = sample_players(args.players, world, rng_for(args.seed, "te", int(beta * 10)), prevalence=0.2)
            auto[g] = (auto_windows(tr, game, world, args.seed + 1),
                       auto_windows(te, game, world, args.seed + 2),
                       auto_windows(te, game, world, args.seed + 2, n_cal=20))
        if beta == 0.4:
            out["learned_profiles"] = {g: auto[g][1]["profile"] for g in games}
            out["learned_profiles_20"] = {g: auto[g][2]["profile"] for g in games}
            print("\nprofiles the engine learned with no game information (true dead time: "
                  "flappy 1 s, mario 3 s, hcr 2 s):")
            for g in games:
                for lab, d in (("all players", auto[g][1]), ("20 players", auto[g][2])):
                    pr = d["profile"]
                    print(f"  {g:<7} {lab:<12} attempt {pr['median_attempt_s']:5.1f} s  dead time "
                          f"{pr['dead_time_s']:4.2f} s  session gap {pr['session_gap_min']:5.1f} min  "
                          f"impulsive < {pr['impulsive_s']:.2f} s")
        transfer[beta] = {}
        print(f"\nTRANSFER, beta_tempo {beta}  ({time.time() - t0:.0f}s)")
        print(f"  {'held-out game':<14}{'input':<22}{'AUC':>7}{'recall':>8}{'FPR':>7}{'prec@3%':>9}")
        for g in games:
            others = [h for h in games if h != g]
            res = {}
            for key in ("raw", "tempo", "tempo+std"):
                Xtr = np.vstack([data[h][0][key] for h in others])
                ytr = np.concatenate([data[h][0]["y"] for h in others])
                det = Detector().fit(Xtr, ytr)
                res[key] = evaluate(det, [data[h][0] for h in others], data[g][1], key, args.players)
            Xtr = np.vstack([auto[h][0]["auto"] for h in others])
            ytr = np.concatenate([auto[h][0]["y"] for h in others])
            det = Detector().fit(Xtr, ytr)
            res["self-calibrated"] = evaluate(det, [auto[h][0] for h in others], auto[g][1],
                                              "auto", args.players)
            res["self-cal, 20 players"] = evaluate(det, [auto[h][0] for h in others], auto[g][2],
                                                   "auto", args.players)
            det = Detector().fit(data[g][0]["tempo"], data[g][0]["y"])
            res["trained on this game"] = evaluate(det, [data[g][0]], data[g][1], "tempo", args.players)
            transfer[beta][g] = res
            for k, v in res.items():
                print(f"  {g:<14}{k:<22}{v['auc']:>7.3f}{v['recall']:>8.0%}{v['fpr']:>7.1%}"
                      f"{v['precision_at_3pct']:>9.0%}")
    out.update({"separation": sep, "levers": lev, "directions": directions,
                "transfer": {str(k): v for k, v in transfer.items()}})
    Path(args.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"\nwritten to {args.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
