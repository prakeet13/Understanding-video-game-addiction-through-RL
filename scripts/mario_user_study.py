"""Does the architecture identify and reduce each user's compulsive play?

    python scripts/mario_user_study.py --users 30 --explore 20 --adapt 20

A population of synthetic Super Mario players, each with their own (hidden)
susceptibility, goes through two phases.

PHASE 1  profiling. Each user plays `--explore` sessions under varied settings.
         A per-user model is fitted to their logs and asked: which settings make
         this user play most compulsively, and which lever drives it? Scored
         against the ground truth computed from the hidden latents.

PHASE 2  control. Starting from the stock game, the harm-minimising controller
         picks each next session's settings for `--adapt` sessions, updating
         its model after each. Scored on the true expected compulsion and
         healthy engagement of the settings it chose, against five baselines.

Read every result in this script as a test of the pipeline. The decision half
of each synthetic user is a model we wrote, so the system can at best recover
what that model encodes. What it does show is whether the architecture can
find and correct a susceptibility *when one exists* -- the precondition for
running it on real players, whose logs `scripts/mario_record_human.py` writes
in the same schema.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mario.adaptive import (HarmMinimisingController, UserModel, fit_population,
                            lever_effects, profile)
from mario.settings import DEFAULT, describe, grid, key
from mario.users import (RunLibrary, expected_scores, sample_population,
                         session_scores, simulate_session)

TABLES = Path("results/tables")


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=30)
    ap.add_argument("--explore", type=int, default=20)
    ap.add_argument("--adapt", type=int, default=20)
    ap.add_argument("--truth-sessions", type=int, default=60)
    ap.add_argument("--floor", type=float, default=0.85)
    ap.add_argument("--max-changes", type=int, default=2)
    ap.add_argument("--library", default="results/tables/mario_run_library.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    lib = RunLibrary(args.library)
    users = sample_population(args.users, seed=args.seed)
    G = grid()
    gi = {key(t): i for i, t in enumerate(G)}
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    # ---------------------------------------------------- ground truth
    print(f"ground truth: {len(users)} users x {len(G)} settings x "
          f"{args.truth_sessions} sessions", flush=True)
    TC = np.zeros((len(users), len(G)))
    TE = np.zeros((len(users), len(G)))
    for u_i, u in enumerate(users):
        for j, th in enumerate(G):
            TC[u_i, j], TE[u_i, j] = expected_scores(u, th, lib,
                                                     n=args.truth_sessions,
                                                     seed=1000 * u_i + j)
    d0 = gi[key(DEFAULT)]
    print(f"  done in {time.time() - t0:.0f}s\n", flush=True)

    # Is compulsion just score dispersion again? It was, four times, for
    # every churn rule built on score-versus-expectation. Check before
    # trusting it.
    probe_C, probe_cv = [], []
    for u in users[:10]:
        for j in range(0, len(G), 9):
            s = session_scores(simulate_session(u, G[j], lib, rng))
            if s["runs"] >= 3:
                probe_C.append(s["C"])
                probe_cv.append(s["score_cv"])
    r_cv = float(np.corrcoef(probe_C, probe_cv)[0, 1])

    # ------------------------------------------------------- phase 1
    def explore_sessions(mode: str):
        """Each user's exploration logs. 'safe' never offers a setting in the
        population's most compulsive quartile -- what you would have to do
        with real people -- and pays for it in identification accuracy."""
        pop_C = TC.mean(0)
        unsafe = pop_C >= np.quantile(pop_C, 0.75)
        allowed = [j for j in range(len(G)) if not (mode == "safe" and unsafe[j])]
        logs = []
        for u_i, u in enumerate(users):
            ul = []
            for s_i in range(args.explore):
                th = G[allowed[int(rng.integers(0, len(allowed)))]]
                sc = session_scores(simulate_session(u, th, lib, rng, s_i))
                ul.append((th, sc["C"], sc["E"]))
            logs.append(ul)
        return logs

    def evaluate_profiling(logs, model_kind: str):
        rows = []
        for u_i, u in enumerate(users):
            if model_kind == "per-user":
                pop = None
            else:
                pooled = [x for v_i, v in enumerate(logs) if v_i != u_i for x in v]
                pop = fit_population(pooled)
            m = UserModel(pop)
            if model_kind != "population":
                for th, c, e in logs[u_i]:
                    m.add(th, c, e)
            m.fit()
            mc = m.predict(G)[0]
            jhat = int(np.argmax(mc))
            true_rank = int((TC[u_i] > TC[u_i, jhat]).sum()) + 1
            true_eff = lever_effects(lambda ts: TC[u_i][[gi[key(t)] for t in ts]], G)
            true_levers = {k: v for k, v in true_eff.items() if not k.startswith("_")}
            p = profile(m, G)
            rows.append({
                "uid": u.uid, "archetype": u.archetype,
                "spearman": spearman(mc, TC[u_i]),
                "argmax_true_rank": true_rank,
                "argmax_regret": float(TC[u_i].max() - TC[u_i, jhat]),
                "top5pct": true_rank <= max(1, int(0.05 * len(G))),
                "dominant_pred": p["dominant_lever"],
                "dominant_true": max(true_levers, key=true_levers.get),
            })
        return rows

    print("PHASE 1  profiling", flush=True)
    profiling = {}
    for mode in ("uniform", "safe"):
        logs = explore_sessions(mode)
        for kind in ("population", "per-user", "hierarchical"):
            rows = evaluate_profiling(logs, kind)
            profiling[f"{mode}/{kind}"] = rows
            print(f"  {mode:<8} {kind:<13} Spearman {np.nanmean([r['spearman'] for r in rows]):.3f}"
                  f"   argmax in top 5%: {np.mean([r['top5pct'] for r in rows]):.0%}"
                  f"   median true rank {int(np.median([r['argmax_true_rank'] for r in rows])):>3}/{len(G)}"
                  f"   dominant lever right: "
                  f"{np.mean([r['dominant_pred'] == r['dominant_true'] for r in rows]):.0%}",
                  flush=True)
        if mode == "uniform":
            uniform_logs = logs

    # ------------------------------------------------------- phase 2
    print("\nPHASE 2  control", flush=True)
    floors = args.floor * TE[:, d0]
    pop_C, pop_E = TC.mean(0), TE.mean(0)
    studio = int(np.argmax(pop_C))
    feas = pop_E >= args.floor * pop_E[d0]
    one_size = int(np.flatnonzero(feas)[np.argmin(pop_C[feas])])

    ctrl = HarmMinimisingController(floor_frac=args.floor, max_changes=args.max_changes)
    adaptive_C, adaptive_E, unconstrained_C, unconstrained_E, final = [], [], [], [], []
    # A controller that never leaves the stock game scores exactly the stock
    # game, which reads as "no harm done" rather than "did nothing". Track how
    # much it actually moved so that failure is visible instead of inferred.
    visited, at_default = [], []
    for u_i, u in enumerate(users):
        pooled = [x for v_i, v in enumerate(uniform_logs) if v_i != u_i for x in v]
        pop = fit_population(pooled)
        m = UserModel(pop)
        cur = dict(DEFAULT)
        cs, es, path = [], [], []
        for s_i in range(args.adapt):
            path.append(dict(cur))
            sc = session_scores(simulate_session(u, cur, lib, rng, 5000 + s_i))
            m.add(cur, sc["C"], sc["E"])
            cs.append(TC[u_i, gi[key(cur)]])
            es.append(TE[u_i, gi[key(cur)]])
            m.fit()
            cur, _ = ctrl.choose(m, cur)
        visited.append(len({gi[key(t)] for t in path}))
        at_default.append(float(np.mean([key(t) == key(DEFAULT) for t in path])))
        adaptive_C.append(np.mean(cs[len(cs) // 2:]))   # after it has settled
        adaptive_E.append(np.mean(es[len(es) // 2:]))
        final.append(cur)
        # Unconstrained: minimise predicted compulsion and ignore engagement.
        mc = m.predict(G)[0]
        j = int(np.argmin(mc))
        unconstrained_C.append(TC[u_i, j])
        unconstrained_E.append(TE[u_i, j])

    oracle_C, oracle_E = [], []
    for u_i in range(len(users)):
        ok = TE[u_i] >= floors[u_i]
        j = int(np.flatnonzero(ok)[np.argmin(TC[u_i][ok])])
        oracle_C.append(TC[u_i, j])
        oracle_E.append(TE[u_i, j])

    def row(name, C, E):
        C, E = np.asarray(C), np.asarray(E)
        return {"policy": name, "C": float(C.mean()), "E": float(E.mean()),
                "meets_floor": float((E >= floors - 1e-9).mean())}

    table = [
        row("stock game (default)", TC[:, d0], TE[:, d0]),
        row("engagement-maximising studio", TC[:, studio], TE[:, studio]),
        row("one-size-fits-all harm reduction", TC[:, one_size], TE[:, one_size]),
        row("minimise compulsion, no floor", unconstrained_C, unconstrained_E),
        row("adaptive per-user controller", adaptive_C, adaptive_E),
        row("per-user oracle", oracle_C, oracle_E),
    ]
    c_def = table[0]["C"]
    c_orc = table[-1]["C"]
    print(f"\n  {'policy':<36}{'compulsion':>11}{'engagement':>12}{'meets floor':>13}")
    print("  " + "-" * 72)
    for t in table:
        print(f"  {t['policy']:<36}{t['C']:>11.3f}{t['E']:>12.3f}{t['meets_floor']:>12.0%}")
    gap = (c_def - table[4]["C"]) / (c_def - c_orc) if c_def > c_orc else float("nan")
    beats_one_size = float(np.mean(np.asarray(adaptive_C) < TC[:, one_size]))
    print(f"\n  adaptive visited {np.mean(visited):.1f} distinct settings per user on "
          f"average, and spent {np.mean(at_default):.0%} of sessions on the stock game")
    print(f"  adaptive closes {gap:.0%} of the gap between the stock game and the oracle")
    print(f"  adaptive beats one-size-fits-all for {beats_one_size:.0%} of users")
    print(f"  studio setting:   {describe(G[studio])}")
    print(f"  one-size setting: {describe(G[one_size])}")
    print(f"\n  compulsion vs score dispersion across sessions: r = {r_cv:+.3f}")
    print(f"  ({time.time() - t0:.0f}s total)")

    TABLES.mkdir(parents=True, exist_ok=True)
    # The exploration sessions double as the population prior for the first
    # real participants, before there are enough humans to pool.
    (TABLES / "mario_user_study_sessions.json").write_text(json.dumps(
        [{"settings": th, "C": c, "E": e} for ul in uniform_logs for th, c, e in ul],
        default=float), encoding="utf-8")
    (TABLES / "mario_user_study.json").write_text(json.dumps({
        "users": [u.to_dict() for u in users],
        "args": vars(args),
        "profiling": profiling,
        "control": table,
        "gap_closed": gap, "beats_one_size": beats_one_size,
        "settings_visited_mean": float(np.mean(visited)),
        "share_sessions_at_default": float(np.mean(at_default)),
        "studio_setting": G[studio], "one_size_setting": G[one_size],
        "final_settings": final,
        "C_vs_score_cv_r": r_cv,
    }, indent=1, default=float), encoding="utf-8")
    print(f"\nwritten to {TABLES}/mario_user_study.json")


if __name__ == "__main__":
    main()
