"""Train and test the safe-limit system on synthetic Super Mario players.

    python scripts/safe_limit_study.py --worlds 6

For each world (a draw of the population-level assumptions from their ranges,
plus the nominal world and one world where players follow a deliberately
different model):

  1. TRAIN THE FORECASTER on a studio's historical logs: a population that
     played with the levers varying at random and no limit.
  2. CONTROL. A new population of protected players plays 28 days under each
     policy -- stock game, hard timer, stop-at-boundary, one-size soft
     controls, and the safe-limit controller in two variants -- and each is
     scored on compliance, hard stops, intervention, enjoyment and markers.
  3. DETECT. An at-risk detector is trained on a week of markers from adults
     playing the stock game, and tested on new players at realistic
     prevalence, alongside a time-only detector and the skill confound.

In the nominal world only:

  4. GOODHART. Does protecting a flagged player hide the markers that flagged
     them? Eight weeks, a naive detector that re-decides weekly versus a
     sticky one that releases a flag only after three quiet weeks.

Every claim in the printed summary is checked in every event-model world, and
reported as holding only if it holds in all of them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harm.control import (STOCK, BoundaryOnly, HardTimer, Limits, OneSizeSoft,
                          Randomised, SafeLimit, StockGame)
from harm.markers import (ATTEMPT_FEATURES, FEATURES, TIME_FEATURES,
                          GameProfile, pooled_markers, window_features)
from harm.models import (Detector, PlayerModel, Population, auc, ppv,
                         threshold_at_recall)
from harm.players import Game, World, draw_world, new_state, sample_players, simulate

TABLES = Path("results/tables")
GRACE = 0.5   # minutes: an overrun shorter than this is not counted as a breach


def rng_for(*key):
    return np.random.default_rng([zlib.crc32(k.encode()) if isinstance(k, str) else int(k)
                                  for k in key])


# ------------------------------------------------------------------ control
def evaluate_policy(players, game, policy, days, world, seed, prof, limits):
    agg = defaultdict(float)
    kind_sessions, kind_stops = defaultdict(float), defaultdict(float)
    over, H_risk = [], []
    imp_n = imp_d = chase_n = chase_d = 0
    for i, p in enumerate(players):
        ev, dl, st = simulate(p, game, policy, days, rng_for(seed, i), world)
        for d in dl:
            played = d["minutes"] > 0 or d["blocked"] > 0
            if not played:
                continue
            agg["days"] += 1
            od = max(0.0, d["minutes"] - limits.daily_cap)
            osess = max(0.0, d["max_session"] - limits.session_cap)
            o = max(od, osess)
            agg["breach"] += o > GRACE
            agg["breach_strict"] += o > 1e-6
            if o > GRACE:
                over.append(o)
            for k in ("minutes", "sessions", "blocked", "hard_stops", "cuts", "healthy",
                      "attempts", "delay_min", "prompts", "nonstock", "comp_sum", "decisions"):
                agg[k] += d[k]
            kind_sessions[p.kind] += d["sessions"]
            kind_stops[p.kind] += d["hard_stops"]
        pm = pooled_markers(ev, prof)
        imp_n += pm["impulsive"] * pm["restarts"]
        imp_d += pm["restarts"]
        chase_n += pm["chasing"] * pm["close"]
        chase_d += pm["close"]
        if p.at_risk:
            H_risk.append(st["H"])
    D, S, A = max(agg["days"], 1), max(agg["sessions"], 1), max(agg["attempts"], 1)
    return {
        "policy": policy.name,
        "compliance": 1 - agg["breach"] / D,
        "compliance_strict": 1 - agg["breach_strict"] / D,
        "overrun_mean_min": float(np.mean(over)) if over else 0.0,
        "overrun_max_min": float(np.max(over)) if over else 0.0,
        "hard_stops_per_100_sessions": 100 * agg["hard_stops"] / S,
        "midrun_cuts_per_100_sessions": 100 * agg["cuts"] / S,
        "blocked_per_100_days": 100 * agg["blocked"] / D,
        "minutes_per_day": agg["minutes"] / D,
        "attempts_per_day": agg["attempts"] / D,
        "enjoyment_per_day": agg["healthy"] / D,
        "enjoyment_per_minute": agg["healthy"] / max(agg["minutes"], 1e-9),
        "intervened_share": agg["nonstock"] / A,
        "delay_min_per_day": agg["delay_min"] / D,
        "prompts_per_session": agg["prompts"] / S,
        "impulsive": imp_n / max(imp_d, 1), "chasing": chase_n / max(chase_d, 1),
        "true_compulsive_pull": agg["comp_sum"] / max(agg["decisions"], 1),
        "habit_at_risk_end": float(np.mean(H_risk)) if H_risk else 0.0,
        "hard_stops_by_kind": {k: 100 * kind_stops[k] / max(kind_sessions[k], 1)
                               for k in kind_sessions},
        "ladder": dict(getattr(policy, "choices", {})),
    }


# ------------------------------------------------------------------ calibration
class ForecastProbe(BoundaryOnly):
    """The stock game with the boundary stop, and the forecaster running
    silently alongside: every fifth decision it predicts whether this session
    will end at a closed door, and the prediction is scored against what
    happened. If the forecast is not calibrated, delta means nothing."""
    name = "forecast calibration probe"

    def __init__(self, limits, pop, overhead_s):
        super().__init__(limits, pop, overhead_s)
        self.pop, self.models, self.open, self.pairs = pop, {}, {}, []

    def model(self, uid):
        if uid not in self.models:
            self.models[uid] = PlayerModel(self.pop)
        return self.models[uid]

    def session_start(self, ctx):
        self.open[ctx["uid"]] = []
        return super().session_start(ctx)

    def _levers(self, ctx, ev):
        if ctx["attempts"] % 5 == 1:
            uid = ctx["uid"]
            rem = self.allow[uid] - ctx["session_min"]
            p = self.model(uid).p_exceed(ev, ctx, [(0, STOCK["vr"], False)], rem, self.oh)[0]
            self.open[uid].append(float(p))
        return dict(STOCK)

    def observe(self, ev):
        super().observe(ev)
        self.model(ev["uid"]).add(ev)
        if not ev["continued"]:
            hit = 0.0 if ev["decided"] else 1.0
            self.pairs += [(p, hit) for p in self.open.get(ev["uid"], [])]
            self.open[ev["uid"]] = []

    def end_day(self, uid, day):
        if uid in self.models:
            self.models[uid].refit()

    def calibration(self):
        P = np.array([p for p, _ in self.pairs])
        Y = np.array([h for _, h in self.pairs])
        edges = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0001]
        bins = []
        for lo, hi in zip(edges, edges[1:]):
            m = (P >= lo) & (P < hi)
            if m.sum():
                bins.append({"range": [lo, min(hi, 1.0)], "n": int(m.sum()),
                             "predicted": float(P[m].mean()), "observed": float(Y[m].mean())})
        return {"brier": float(np.mean((P - Y) ** 2)), "brier_base": float(np.mean((Y.mean() - Y) ** 2)),
                "bins": bins}


# ------------------------------------------------------------------ detection
def weekly_windows(players, game, world, seed, prof, days=28):
    rows, labels, owner = [], [], []
    for i, p in enumerate(players):
        ev, _, _ = simulate(p, game, StockGame(), days, rng_for(seed, i), world)
        for w in range(days // 7):
            rows.append(window_features(ev, prof, 7 * w, 7 * w + 7))
            labels.append(float(p.at_risk))
            owner.append(i)
    return np.array(rows), np.array(labels), np.array(owner)


def player_scores(det, X, owner, n):
    s = det.score(X)
    return np.array([s[owner == i].mean() for i in range(n)])


def evaluate_detection(train, test, game, world, seed, prof):
    Xtr, ytr, otr = weekly_windows(train, game, world, seed + 1, prof)
    Xte, yte, ote = weekly_windows(test, game, world, seed + 2, prof)
    ytr_p = np.array([float(p.at_risk) for p in train])
    yte_p = np.array([float(p.at_risk) for p in test])
    out, dets = {}, {}
    sets = {"all markers": None,
            "time only": [FEATURES.index(f) for f in TIME_FEATURES],
            "attempt markers only": [FEATURES.index(f) for f in ATTEMPT_FEATURES]}
    for name, cols in sets.items():
        det = Detector(cols).fit(Xtr, ytr)
        s_tr = player_scores(det, Xtr, otr, len(train))
        s_te = player_scores(det, Xte, ote, len(test))
        thr = threshold_at_recall(s_tr, ytr_p, 0.8)
        flag = s_te >= thr
        tpr = float(flag[yte_p > 0.5].mean())
        fpr = float(flag[yte_p < 0.5].mean())
        kinds = np.array([p.kind for p in test])
        skill = np.array([p.skill_i for p in test])
        healthy = yte_p < 0.5
        out[name] = {
            "auc": auc(s_te, yte_p), "recall": tpr, "fpr": fpr,
            "precision_at_3pct": ppv(tpr, fpr, 0.03),
            "precision_at_10pct": ppv(tpr, fpr, 0.10),
            "fpr_enthusiast": float(flag[kinds == "enthusiast"].mean()),
            "fpr_casual": float(flag[kinds == "casual"].mean()),
            "fpr_skilled": float(flag[healthy & (skill == 0)].mean()),
            "fpr_unskilled": float(flag[healthy & (skill == 1)].mean()),
            "coefficients": (dict(zip([FEATURES[c] for c in (cols or range(len(FEATURES)))],
                                      map(float, det.beta[1:])))),
        }
        dets[name] = (det, thr)
    # Skill confound: how far apart are skilled and unskilled healthy players on
    # each marker, compared with how far apart at-risk and healthy players are?
    Xp = np.array([Xte[ote == i].mean(0) for i in range(len(test))])
    skill = np.array([p.skill_i for p in test])
    healthy = yte_p < 0.5

    def d(a, b):
        s = np.sqrt((a.var() + b.var()) / 2) + 1e-9
        return float((a.mean() - b.mean()) / s)
    conf = {f: {"at_risk_vs_healthy": d(Xp[~healthy, j], Xp[healthy, j]),
                "unskilled_vs_skilled": d(Xp[healthy & (skill == 1), j], Xp[healthy & (skill == 0), j]),
                "enthusiast_vs_casual": d(Xp[np.array([p.kind == "enthusiast" for p in test]), j],
                                          Xp[np.array([p.kind == "casual" for p in test]), j])}
            for j, f in enumerate(FEATURES)}
    return out, conf, dets["all markers"], (Xtr, ytr)


# ------------------------------------------------------------------ Goodhart
def goodhart(game, world, seed, prof, limits, pop, det_week, weeks=8, n=150):
    """Weekly flagging under protection, naive versus sticky."""
    det, _ = det_week
    players = sample_players(n, world, rng_for(seed, "gh"), prevalence=0.3,
                             enthusiasts=0.2, prefix="g")
    res = {}
    for mode in ("naive", "sticky"):
        ctrl = SafeLimit(limits, pop, game.overhead_s)
        stock = StockGame()
        states = {p.uid: new_state() for p in players}
        prot = {p.uid: False for p in players}
        quiet = {p.uid: 0 for p in players}
        flips = defaultdict(int)
        hist = defaultdict(list)
        mins = defaultdict(list)
        for w in range(weeks):
            for i, p in enumerate(players):
                pol = ctrl if prot[p.uid] else stock
                ev, dl, states[p.uid] = simulate(p, game, pol, 7, rng_for(seed, mode, w, i),
                                                 world, state=states[p.uid], day0=7 * w)
                s = float(det.score(window_features(ev, prof, 7 * w, 7 * w + 7)[None])[0])
                hist[p.uid].append(prot[p.uid])
                mins[p.uid].append(sum(d["minutes"] for d in dl) / 7)
                if mode == "naive":
                    new = s >= THR_WEEK[0]
                else:
                    if prot[p.uid]:
                        quiet[p.uid] = quiet[p.uid] + 1 if s < THR_WEEK[0] / 2 else 0
                        new = quiet[p.uid] < 3
                    else:
                        new = s >= THR_WEEK[0]
                if new != prot[p.uid]:
                    flips[p.uid] += 1
                prot[p.uid] = new
        risk = [p.uid for p in players if p.at_risk]
        well = [p.uid for p in players if not p.at_risk]
        res[mode] = {
            "flag_changes_per_at_risk_player": float(np.mean([flips[u] for u in risk])),
            "at_risk_weeks_protected": float(np.mean([np.mean(hist[u][1:]) for u in risk])),
            "healthy_weeks_protected": float(np.mean([np.mean(hist[u][1:]) for u in well])),
            "at_risk_min_per_day_last4": float(np.mean([np.mean(mins[u][-4:]) for u in risk])),
        }
    return res


THR_WEEK = [0.5]


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=6, help="random worlds besides nominal and habit")
    ap.add_argument("--train-players", type=int, default=120)
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--players", type=int, default=200)
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--det-players", type=int, default=300)
    ap.add_argument("--session-cap", type=float, default=30.0)
    ap.add_argument("--daily-cap", type=float, default=60.0)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--no-goodhart", action="store_true")
    ap.add_argument("--out", default="results/tables/safe_limit_study.json")
    args = ap.parse_args()

    game = Game("mario", level="1-1", powerup="small")
    prof = GameProfile.from_game(game)
    limits = Limits(args.session_cap, args.daily_cap)
    wr = np.random.default_rng(args.seed)
    worlds = [("nominal", World())] + \
             [(f"random-{k}", draw_world(wr)) for k in range(args.worlds)] + \
             [("habit-model", World(model="habit"))]
    t0 = time.time()
    results = []
    for wi, (wname, world) in enumerate(worlds):
        seed = args.seed * 100 + wi
        print(f"\n=== world {wname}  {world.to_dict()}", flush=True)
        # 1. historical data -> population forecaster
        hist_players = sample_players(args.train_players, world, rng_for(seed, "h"),
                                      prevalence=0.1, prefix="h")
        hist = []
        for i, p in enumerate(hist_players):
            ev, _, _ = simulate(p, game, Randomised(rng_for(seed, "r", i)), args.train_days,
                                rng_for(seed, "hs", i), world)
            hist += ev
        pop = Population.fit(hist)
        del hist
        print(f"  forecaster trained ({time.time() - t0:.0f}s)", flush=True)

        # 2. control
        players = sample_players(args.players, world, rng_for(seed, "e"), prevalence=0.1,
                                 prefix="e")
        policies = [StockGame(), HardTimer(limits), BoundaryOnly(limits, pop, game.overhead_s),
                    OneSizeSoft(limits, pop, game.overhead_s),
                    SafeLimit(limits, pop, game.overhead_s, delta=args.delta, day_aware=False),
                    SafeLimit(limits, pop, game.overhead_s, delta=args.delta, day_aware=True)]
        if wname == "nominal":
            # delta is the regulator's number; show what it trades off
            for dl in (0.03, 0.3):
                s_ = SafeLimit(limits, pop, game.overhead_s, delta=dl, day_aware=True)
                s_.name = f"safe-limit controller (delta={dl})"
                policies.append(s_)
        table = []
        for pol in policies:
            r = evaluate_policy(players, game, pol, args.days, world, seed, prof, limits)
            table.append(r)
            print(f"  {r['policy']:<38} compliance {r['compliance']:.1%}  "
                  f"hard stops/100 sess {r['hard_stops_per_100_sessions']:5.1f}  "
                  f"cuts {r['midrun_cuts_per_100_sessions']:4.1f}  "
                  f"blocked/100d {r['blocked_per_100_days']:4.1f}  "
                  f"intervened {r['intervened_share']:.1%}  "
                  f"enjoy/day {r['enjoyment_per_day']:6.1f}  min/day {r['minutes_per_day']:5.1f}  "
                  f"imp {r['impulsive']:.2f} chase {r['chasing']:.2f}  ({time.time() - t0:.0f}s)",
                  flush=True)

        # 3. detection
        tr = sample_players(args.det_players, world, rng_for(seed, "dt"), prevalence=0.2, prefix="t")
        te = sample_players(args.det_players, world, rng_for(seed, "dv"), prevalence=0.2, prefix="v")
        det, conf, det_all, (Xtr_w, ytr_w) = evaluate_detection(tr, te, game, world, seed, prof)
        for k, v in det.items():
            print(f"  detector {k:<22} AUC {v['auc']:.3f}  recall {v['recall']:.0%}  "
                  f"FPR {v['fpr']:.1%} (enthusiasts {v['fpr_enthusiast']:.0%}, casual "
                  f"{v['fpr_casual']:.0%})  precision at 3% prevalence {v['precision_at_3pct']:.0%}",
                  flush=True)
        rec = {"world": wname, "params": world.to_dict(), "population": pop.to_dict(),
               "control": table, "detection": det, "confound": conf}
        probe = ForecastProbe(limits, pop, game.overhead_s)
        evaluate_policy(players, game, probe, args.days, world, seed, prof, limits)
        rec["calibration"] = probe.calibration()
        print("  forecast calibration (predicted -> observed hard-stop rate): " +
              "  ".join(f"{b['predicted']:.2f}->{b['observed']:.2f} (n={b['n']})"
                        for b in rec["calibration"]["bins"]), flush=True)

        # 4. Goodhart, nominal world only
        if wname == "nominal" and not args.no_goodhart:
            THR_WEEK[0] = threshold_at_recall(det_all[0].score(Xtr_w), ytr_w, 0.8)
            rec["goodhart"] = goodhart(game, world, seed, prof, limits, pop, det_all)
            for k, v in rec["goodhart"].items():
                print(f"  goodhart {k:<7} flag changes/at-risk player "
                      f"{v['flag_changes_per_at_risk_player']:.2f}  at-risk weeks protected "
                      f"{v['at_risk_weeks_protected']:.0%}  healthy weeks protected "
                      f"{v['healthy_weeks_protected']:.0%}", flush=True)
        results.append(rec)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"args": vars(args), "worlds": results},
                                             indent=1, default=float), encoding="utf-8")

    # ---------------------------------------------------------- robustness
    def pol(rec, name):
        return next(r for r in rec["control"] if r["policy"] == name)
    ev_worlds = [r for r in results if r["params"]["model"] == "event"]
    T, B, O = "hard timer", "stop at life boundary", "one-size soft controls"
    S = "safe-limit controller (day-aware)"
    claims = {
        "compliance >= 99% (30 s grace)": lambda r: pol(r, S)["compliance"] >= 0.99,
        "fewer hard stops than the timer": lambda r: pol(r, S)["hard_stops_per_100_sessions"]
        < pol(r, T)["hard_stops_per_100_sessions"],
        "fewer hard stops than boundary-only": lambda r: pol(r, S)["hard_stops_per_100_sessions"]
        < pol(r, B)["hard_stops_per_100_sessions"],
        "less intervention than one-size": lambda r: pol(r, S)["intervened_share"]
        < pol(r, O)["intervened_share"],
        "fewer hard stops than one-size": lambda r: pol(r, S)["hard_stops_per_100_sessions"]
        < pol(r, O)["hard_stops_per_100_sessions"],
        "enjoyment per minute >= 95% of the timer's": lambda r: pol(r, S)["enjoyment_per_minute"]
        >= 0.95 * pol(r, T)["enjoyment_per_minute"],
        "enjoyment per day >= 90% of the timer's": lambda r: pol(r, S)["enjoyment_per_day"]
        >= 0.90 * pol(r, T)["enjoyment_per_day"],
        "no life ever cut mid-run": lambda r: pol(r, S)["midrun_cuts_per_100_sessions"] == 0,
        "fewer impulsive restarts than stock": lambda r: pol(r, S)["impulsive"]
        < pol(r, "stock game, no limit")["impulsive"],
        "detector precision at 3% prevalence > time-only": lambda r:
            r["detection"]["all markers"]["precision_at_3pct"]
            > r["detection"]["time only"]["precision_at_3pct"],
    }
    print("\nROBUSTNESS over event-model worlds "
          f"({len(ev_worlds)} worlds); habit-model world shown separately")
    summary = {}
    habit = next((r for r in results if r["params"]["model"] == "habit"), None)
    for k, f in claims.items():
        held = [bool(f(r)) for r in ev_worlds]
        hm = bool(f(habit)) if habit else None
        summary[k] = {"holds_in": int(sum(held)), "of": len(held), "habit_model": hm}
        print(f"  {k:<50} {sum(held)}/{len(held)}   habit model: {hm}")
    Path(args.out).write_text(json.dumps({"args": vars(args), "worlds": results,
                                          "robustness": summary}, indent=1, default=float),
                              encoding="utf-8")
    print(f"\nwritten to {args.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
