"""Proof of concept for the production pipeline, on synthetic players.

    python scripts/twin_pipeline.py                 # every stage, cached
    python scripts/twin_pipeline.py --stages sweep  # re-run the analysis only

From a player's telemetry alone: build a twin of the player, find what drives
their long sessions, and choose the mildest restriction that keeps them inside
a limit. Then check every step against the truth, which is known because the
players are synthetic. That is the reason for doing it this way: with a real
player nobody can check whether the drivers a pipeline reports are the right
ones.

WHAT THE PIPELINE SEES about each player, written as one JSON "telemetry
export" per player (the way commercial games keep a player profile):
  - gameplay frames: the 12 RAM features and the action taken, every step,
    for `--record-lives` lives of the stock game
  - a 28-day session log: every life with its timestamps, outcome, distance,
    near misses and jackpots, and whether the player went again and how fast.
    The game runs live A/B tests -- restart delay, bonus rate and break
    prompts vary at random, as they do in live games -- so the log contains
    some variation in the levers.
WHAT IT NEVER SEES: the persona, the kind, or any parameter of the player's
decision model.

STAGES
  record   the player's own policy plays the stock level in the emulator; every
           step is logged
  logs     their 28-day session log
  clone    behaviour cloning: a gameplay twin learned from the frames
  rollout  the clone plays every level x power-up cell in the emulator
  sweep    the decision twin (population prior + this player's log) is fitted;
           session length is predicted on all 54 settings with the twin and
           computed for the real player; restrictions are chosen and judged

Settings: level (1-1, 2-1, 4-1) x starting power-up (small, super) x bonus
jackpot rate (0, 0.15 stock, 0.35) x restart delay (0 stock, 3, 10 s).
Limit: a session longer than 30 minutes; target P(longer) <= 0.1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from flappy.algos import ActorCritic, TrainerConfig
from harm.control import Randomised, StockGame
from harm.models import Population, PlayerModel
from harm.personas import persona_players
from harm.players import (STOCK_VR, Game, World, _session, new_state,
                          sample_players, simulate)
from mario.config import PRESETS
from mario.env import OBS_DIM, MarioEnv
from mario_build_run_library import STYLES as POLICY_DIRS
from mario_build_run_library import load_policy

OUT = ROOT / "results/datasets/mario_twins"
LEVELS, POWERUPS = ["1-1", "2-1", "4-1"], ["small", "super"]
BONUS, DELAYS = [0.0, STOCK_VR, 0.35], [0, 3, 10]
STYLE_NAMES, SKILLS = ["standard", "cautious", "collector"], [0.0, 0.2]
CAP, DELTA, SPS, OVERHEAD = 30.0, 0.1, 15.0, 3.0
STOCK = ("1-1", "small", STOCK_VR, 0)
SETTINGS = [(lv, pu, b, d) for lv in LEVELS for pu in POWERUPS for b in BONUS for d in DELAYS]


def rng_for(*key):
    return np.random.default_rng([zlib.crc32(k.encode()) if isinstance(k, str) else int(k)
                                  for k in key])


def cost(s):
    """Intervention: how many steps the setting is from the stock game."""
    lv, pu, b, d = s
    return (lv != "1-1") + (pu != "small") + abs(BONUS.index(b) - 1) + DELAYS.index(d)


# ------------------------------------------------------------------ emulator
def make_env(level, powerup, seed=0):
    w, s = (int(v) for v in level.split("-"))
    cfg = PRESETS["vanilla"].variant(world=w, stage=s, max_steps=600,
                                     forced_powerup=1 if powerup == "super" else None,
                                     powerup_once=True)
    return MarioEnv(cfg, seed=seed)


def play(env, act, eps, rng, seed, record=False):
    """One life, summarised in the run-library schema, plus the frames."""
    o = env.reset(seed=seed)
    near = opps = 0
    info = env.last_info
    obs, acts, hist = [], [], np.zeros(env.n_actions, int)
    while not env.done:
        a = int(rng.integers(0, env.n_actions)) if rng.random() < eps else act(o)
        if record:
            obs.append(np.asarray(o, np.float32))
            acts.append(a)
        hist[a] += 1
        o, _, _, info = env.step(a)
        m = float(info.get("margin", 999.0))
        near += m < 999.0 and m <= env.cfg.near_enemy_px
        opps += bool(info.get("scored"))
    run = {"x": int(env.x_pos), "died": bool(info.get("died")), "flag": bool(info.get("flag_get")),
           "frames": int(env.t), "near_miss_frames": int(near), "opportunities": int(opps),
           "actions": hist.tolist()}
    return run, obs, acts


def sampler(net):
    return lambda o: net.act_sample(o)[0]


def train_clone(obs, acts, n_act, seed, epochs=40):
    """Behaviour cloning: the same network shape as the source policies,
    trained by cross-entropy on (state, action) pairs. 20% held out."""
    torch.manual_seed(seed)
    net = ActorCritic(TrainerConfig(hidden_units=128, num_layers=2), obs_dim=OBS_DIM, n_actions=n_act)
    X = torch.as_tensor(np.array(obs), dtype=torch.float32)
    Y = torch.as_tensor(np.array(acts), dtype=torch.long)
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = int(0.8 * len(X))
    tr, va = idx[:cut], idx[cut:]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    r = np.random.default_rng(seed + 1)
    for _ in range(epochs):
        r.shuffle(tr)
        for b in range(0, len(tr), 256):
            j = tr[b:b + 256]
            loss = F.cross_entropy(net(X[j])[0], Y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        logits = net(X[va])[0]
        acc = float((logits.argmax(-1) == Y[va]).float().mean())
        nll = float(F.cross_entropy(logits, Y[va]))
    net.eval()
    return net, {"val_accuracy": acc, "val_nll": nll, "samples": int(len(X))}


# ------------------------------------------------------------------ sessions
class Fixed(StockGame):
    def __init__(self, d, v):
        self.lev = {"delay": d, "vr": v, "prompt": False}

    def session_start(self, ctx):
        return {"delay": 0, "vr": self.lev["vr"], "prompt": False}

    def between(self, ctx, ev):
        return dict(self.lev), False


def true_sessions(p, game, d, v, world, rng, n):
    """The real player, one setting, n independent sessions. The player is
    taken to have adapted to the setting's bonus rate (no extinction burst):
    a restriction is a standing setting, not a sudden cut."""
    tempo = (game.median_attempt_s / 12.4) ** world.beta_tempo
    pol = Fixed(d, v)
    mins, heal = np.zeros(n), np.zeros(n)
    for i in range(n):
        st = new_state()
        st["e_slow"] = st["e_fast"] = v
        rec = {k: 0.0 for k in ("minutes", "sessions", "blocked", "hard_stops", "cuts", "max_session",
                                "healthy", "attempts", "delay_min", "prompts", "nonstock", "comp_sum",
                                "decisions")}
        _, m = _session(p, game, pol, rng, world, st, rec, 0, 18.0, 0, [], tempo, 0.0)
        mins[i], heal[i] = m, rec["healthy"]
    return mins, heal


def runs_arrays(runs, level_len, nm_scale):
    x = np.array([r["x"] for r in runs], float)
    return {"dur": np.array([r["frames"] for r in runs], float) / SPS,
            "prog": np.minimum(x / level_len, 1.0), "x": x,
            "died": np.array([r["died"] for r in runs], bool),
            "nm": np.minimum(np.array([r["near_miss_frames"] for r in runs], float) / nm_scale, 2.5),
            "opps": np.array([r["opportunities"] for r in runs], int)}


def twin_sessions(beta, R, d, v, lat, rng, n, max_k=400):
    """The twin, one setting, n sessions in parallel: lives are drawn from the
    gameplay twin's runs, and each decision to go again from the decision
    twin's hazard model (same features as harm.models.hazard_row)."""
    b = beta
    m, best, early = np.zeros(n), np.zeros(n), np.zeros(n)
    alive = np.ones(n, bool)
    dd = d / 10.0
    for _ in range(max_k):
        if not alive.any():
            break
        i = rng.integers(0, len(R["dur"]), n)
        jp = np.log1p(rng.binomial(R["opps"][i], v)) if v > 0 else np.zeros(n)
        m_new = m + R["dur"][i] / 60.0
        xi, died = R["x"][i], R["died"][i]
        imp = xi > best
        sc = died & (best > 0) & (xi >= 0.85 * best)
        early_new = np.where(died & (R["prog"][i] < 0.2), early + 1, 0)
        z = (b[0] + b[1] * m_new / 10 + b[2] * R["prog"][i] + b[3] * imp + b[4] * sc + b[5] * jp
             + b[6] * R["nm"][i] + b[7] * dd + b[8] * dd * sc + b[9] * dd * jp + b[10] * dd * R["nm"][i]
             + b[12] * np.minimum(early_new, 4) / 4)
        cont = rng.random(n) < 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        m = np.where(alive, m_new, m)
        best = np.where(alive, np.maximum(best, xi), best)
        early = np.where(alive, early_new, early)
        go = alive & cont
        m = np.where(go, m + (OVERHEAD + d + lat) / 60.0, m)
        alive = go
    return m


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------------ stages
def stage_record(players, args):
    probe = MarioEnv(PRESETS["vanilla"])
    n_act = probe.n_actions
    probe.close()
    pols = {k: load_policy(v, n_act) for k, v in POLICY_DIRS.items()}
    env = make_env("1-1", "small", seed=args.seed)
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(players):
        f = OUT / "frames" / f"{p.uid}.npz"
        if f.exists():
            continue
        rng = rng_for(args.seed, "rec", i)
        style, eps = STYLE_NAMES[p.style_i], SKILLS[p.skill_i]
        obs, acts, runs = [], [], []
        for k in range(args.record_lives):
            run, o, a = play(env, sampler(pols[style]), eps, rng, args.seed + 100 * i + k, record=True)
            obs += o
            acts += a
            runs.append(run)
        np.savez_compressed(f, obs=np.array(obs, np.float32), acts=np.array(acts, np.int16))
        (OUT / "frames" / f"{p.uid}_runs.json").write_text(json.dumps(runs), encoding="utf-8")
        print(f"  recorded {p.uid} ({p.persona}): {len(acts)} frames", flush=True)
    env.close()


def stage_logs(players, args):
    """The 28-day telemetry export, observable fields only."""
    (OUT / "players").mkdir(parents=True, exist_ok=True)
    game = Game("mario", level="1-1", powerup="small")
    keep = ("day", "session", "idx", "t_start", "t_end", "dur_s", "outcome", "score", "progress",
            "rewards", "opportunities", "near_miss", "vr", "delay_s", "prompt", "continued",
            "decided", "latency_s", "session_end", "improved", "so_close", "early",
            "session_min", "clock_h")
    for i, p in enumerate(players):
        ev, _, _ = simulate(p, game, Randomised(rng_for(args.seed, "ab", i)), 28,
                            rng_for(args.seed, "log", i), World())
        export = {"player_id": p.uid, "game": "Super Mario Bros", "frames_file": f"frames/{p.uid}.npz",
                  "attempts": [{k: e.get(k) for k in keep} for e in ev]}
        (OUT / "players" / f"{p.uid}.json").write_text(json.dumps(export, default=float), encoding="utf-8")
    print(f"  wrote {len(players)} telemetry exports", flush=True)


def stage_clone(players, args):
    probe = MarioEnv(PRESETS["vanilla"])
    n_act = probe.n_actions
    probe.close()
    (OUT / "clones").mkdir(parents=True, exist_ok=True)
    info = {}
    for i, p in enumerate(players):
        d = np.load(OUT / "frames" / f"{p.uid}.npz")
        net, stats = train_clone(d["obs"], d["acts"], n_act, args.seed + i)
        torch.save(net.state_dict(), OUT / "clones" / f"{p.uid}.pt")
        info[p.uid] = stats
        print(f"  cloned {p.uid}: held-out accuracy {stats['val_accuracy']:.2f} "
              f"on {stats['samples']} frames", flush=True)
    (OUT / "clones" / "training.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def stage_rollout(players, args):
    probe = MarioEnv(PRESETS["vanilla"])
    n_act = probe.n_actions
    probe.close()
    (OUT / "rollouts").mkdir(parents=True, exist_ok=True)
    nets = {}
    for p in players:
        net = ActorCritic(TrainerConfig(hidden_units=128, num_layers=2), obs_dim=OBS_DIM, n_actions=n_act)
        net.load_state_dict(torch.load(OUT / "clones" / f"{p.uid}.pt", map_location="cpu"))
        net.eval()
        nets[p.uid] = net
    t0 = time.time()
    for lv in LEVELS:
        for pu in POWERUPS:
            env = make_env(lv, pu, seed=args.seed)
            for i, p in enumerate(players):
                f = OUT / "rollouts" / f"{p.uid}_{lv}_{pu}.json"
                if f.exists():
                    continue
                rng = rng_for(args.seed, "roll", lv, pu, i)
                runs = [play(env, sampler(nets[p.uid]), 0.0, rng, args.seed + 7000 + k)[0]
                        for k in range(args.clone_lives)]
                f.write_text(json.dumps(runs), encoding="utf-8")
            env.close()
            print(f"  clone rollouts {lv} {pu} done ({time.time() - t0:.0f}s)", flush=True)


def stage_sweep(players, args):
    world = World()
    lib = json.loads((ROOT / "results/tables/mario_run_library.json").read_text(encoding="utf-8"))
    games = {(lv, pu): Game("mario", level=lv, powerup=pu) for lv in LEVELS for pu in POWERUPS}
    # The studio's history: a separate population under the live A/B tests.
    hist = []
    for i, q in enumerate(sample_players(120, world, rng_for(args.seed, "hist"), prevalence=0.1,
                                         prefix="h")):
        ev, _, _ = simulate(q, games[("1-1", "small")], Randomised(rng_for(args.seed, "hr", i)), 14,
                            rng_for(args.seed, "hs", i), world)
        hist += ev
    pop = Population.fit(hist)
    del hist
    pooled = {c: [r for cell in lib["cells"] if (cell["level"], cell["powerup"]) == c for r in cell["runs"]]
              for c in games}

    out, t0 = [], time.time()
    for i, p in enumerate(players):
        export = json.loads((OUT / "players" / f"{p.uid}.json").read_text(encoding="utf-8"))
        pm = PlayerModel(pop)
        for e in export["attempts"]:
            pm.add({**e, "uid": p.uid})
        pm.refit()
        lat = pm.stats()["lat"]
        style, skill = STYLE_NAMES[p.style_i], SKILLS[p.skill_i]
        truth_runs = {c: next(cell["runs"] for cell in lib["cells"]
                              if (cell["level"], cell["powerup"], cell["style"], float(cell["skill"]))
                              == (c[0], c[1], style, skill)) for c in games}
        clone_runs = {c: json.loads((OUT / "rollouts" / f"{p.uid}_{c[0]}_{c[1]}.json").read_text())
                      for c in games}
        variants = {  # (decision model, gameplay)
            "population model": (pop.beta, pooled, pop.d["lat"]),
            "personal decisions, average gameplay": (pm.beta, pooled, lat),
            "full twin (clone + personal decisions)": (pm.beta, clone_runs, lat),
            "personal decisions, true gameplay": (pm.beta, truth_runs, lat),
        }
        T_m, T_p, T_h, V = [], [], [], {k: ([], []) for k in variants}
        for j, (lv, pu, b, d) in enumerate(SETTINGS):
            g = games[(lv, pu)]
            mins, heal = true_sessions(p, g, d, b, world, rng_for(args.seed, "truth", i, j), args.sessions)
            T_m.append(mins.mean())
            T_p.append((mins > CAP).mean())
            T_h.append(heal.mean())
            L = float(lib["level_length"][lv])
            for k, (beta, gp, lt) in variants.items():
                R = runs_arrays(gp[(lv, pu)], L, g.nm_scale)
                m = twin_sessions(beta, R, d, b, lt, rng_for(args.seed, "twin", k, i, j), args.sessions)
                V[k][0].append(m.mean())
                V[k][1].append((m > CAP).mean())
        T_m, T_p, T_h = map(np.array, (T_m, T_p, T_h))
        rec = {"uid": p.uid, "persona": p.persona, "kind": p.kind, "style": style, "skill": skill,
               "truth_minutes": T_m.tolist(), "truth_p_exceed": T_p.tolist(),
               "truth_enjoyment": T_h.tolist(), "variants": {}}
        for k, (vm, vp) in V.items():
            vm, vp = np.array(vm), np.array(vp)
            rec["variants"][k] = {"minutes": vm.tolist(), "p_exceed": vp.tolist(),
                                  "spearman": spearman(vm, T_m),
                                  "mae_p_exceed": float(np.abs(vp - T_p).mean())}
        out.append(rec)
        print(f"  {p.uid} {p.persona:<18} stock: {T_m[SETTINGS.index(STOCK)]:5.1f} min, "
              f"P(>{CAP:.0f} min) {T_p[SETTINGS.index(STOCK)]:.2f}   twin rank agreement "
              f"{rec['variants']['full twin (clone + personal decisions)']['spearman']:+.2f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    (OUT / "sweep.json").write_text(json.dumps({"settings": SETTINGS, "cap": CAP, "delta": DELTA,
                                               "players": out}, indent=1), encoding="utf-8")


def fidelity(players, args):
    """Does the clone play like its player? Same yardstick as the human
    comparison: outcomes and the action profile, against a floor (the other
    play styles) and a ceiling (the player against themselves)."""
    lib = json.loads((ROOT / "results/tables/mario_run_library.json").read_text(encoding="utf-8"))
    rows = []
    for p in players:
        src = json.loads((OUT / "frames" / f"{p.uid}_runs.json").read_text())
        cl = json.loads((OUT / "rollouts" / f"{p.uid}_1-1_small.json").read_text())

        def prof(runs):
            h = np.sum([r["actions"] for r in runs], 0).astype(float)
            return h / h.sum()
        half = len(src) // 2
        rows.append({"uid": p.uid, "persona": p.persona, "style": STYLE_NAMES[p.style_i],
                     "x_source": float(np.mean([r["x"] for r in src])),
                     "x_clone": float(np.mean([r["x"] for r in cl])),
                     "deaths_source": float(np.mean([r["died"] for r in src])),
                     "deaths_clone": float(np.mean([r["died"] for r in cl])),
                     "nm_per_step_source": float(np.sum([r["near_miss_frames"] for r in src]) /
                                                 np.sum([r["frames"] for r in src])),
                     "nm_per_step_clone": float(np.sum([r["near_miss_frames"] for r in cl]) /
                                                np.sum([r["frames"] for r in cl])),
                     "actions_L1_clone": float(np.abs(prof(cl) - prof(src)).sum()),
                     "actions_L1_self": float(np.abs(prof(src[:half]) - prof(src[half:])).sum()),
                     "src_profile": prof(src).tolist()})
    # floor: each source against the sources of the other styles
    for r in rows:
        others = [q["src_profile"] for q in rows if q["style"] != r["style"]]
        r["actions_L1_other_styles"] = float(np.mean([np.abs(np.array(o) - np.array(r["src_profile"])).sum()
                                                      for o in others]))
    return rows


def analyse(players, args):
    S = json.loads((OUT / "sweep.json").read_text(encoding="utf-8"))
    settings = [tuple(s) for s in S["settings"]]
    si = {s: k for k, s in enumerate(settings)}
    stock = si[STOCK]
    costs = np.array([cost(s) for s in settings])
    singles = {"restart delay 10 s": si[("1-1", "small", STOCK_VR, 10)],
               "no bonus jackpots": si[("1-1", "small", 0.0, 0)],
               "start as super Mario": si[("1-1", "super", STOCK_VR, 0)],
               "level 2-1": si[("2-1", "small", STOCK_VR, 0)],
               "level 4-1": si[("4-1", "small", STOCK_VR, 0)]}

    # A reasonable restriction changes only what a regulator would: the
    # cooldown before the next life and the bonus jackpots. The level and the
    # power-up are part of the game itself; making the game harder to end play
    # is the trivial, miserable answer, so they are swept to find drivers but
    # never offered as restrictions.
    allowed = np.array([s[0] == "1-1" and s[1] == "small" and s[2] <= STOCK_VR for s in settings])
    restrict_levers = {"restart delay 10 s": singles["restart delay 10 s"],
                       "no bonus jackpots": singles["no bonus jackpots"]}

    def choose(pexc):
        pexc = np.asarray(pexc)
        ok = np.flatnonzero(allowed & (pexc <= DELTA))
        if len(ok):
            return int(ok[np.lexsort((pexc[ok], costs[ok]))[0]])
        cand = np.flatnonzero(allowed)              # nothing reasonable is enough:
        return int(cand[np.argmin(pexc[cand] + 1e-3 * costs[cand])])   # the strongest

    def top(eff):
        return max(eff, key=eff.get)

    res = {"variants": {}, "restrictions": {}, "players": []}
    names = list(S["players"][0]["variants"])
    for k in names:
        sp = [pl["variants"][k]["spearman"] for pl in S["players"]]
        mae = [pl["variants"][k]["mae_p_exceed"] for pl in S["players"]]
        dom, rdom = [], []
        for pl in S["players"]:
            tm, vm = np.array(pl["truth_minutes"]), np.array(pl["variants"][k]["minutes"])
            dom.append(top({n: tm[stock] - tm[j] for n, j in singles.items()})
                       == top({n: vm[stock] - vm[j] for n, j in singles.items()}))
            rdom.append(top({n: tm[stock] - tm[j] for n, j in restrict_levers.items()})
                        == top({n: vm[stock] - vm[j] for n, j in restrict_levers.items()}))
        res["variants"][k] = {"spearman_median": float(np.median(sp)), "spearman_min": float(np.min(sp)),
                              "mae_p_exceed": float(np.mean(mae)), "best_lever_right": float(np.mean(dom)),
                              "best_restriction_right": float(np.mean(rdom))}

    mild = si[("1-1", "small", STOCK_VR, 3)]
    strict = si[("1-1", "small", 0.0, 10)]
    pol = {"no restriction": lambda pl: stock,
           "same mild rule for all (3 s delay)": lambda pl: mild,
           "same strict rule for all (10 s delay, no jackpots)": lambda pl: strict,
           "personalised, from the twin": lambda pl: choose(
               pl["variants"]["full twin (clone + personal decisions)"]["p_exceed"]),
           "personalised, from the truth (best possible)": lambda pl: choose(pl["truth_p_exceed"])}
    for name, f in pol.items():
        P, C, E, M, need = [], [], [], [], []
        for pl in S["players"]:
            j = f(pl)
            P.append(pl["truth_p_exceed"][j])
            C.append(costs[j])
            E.append(pl["truth_enjoyment"][j] / max(pl["truth_enjoyment"][stock], 1e-9))
            M.append(pl["truth_minutes"][j])
            need.append(pl["truth_p_exceed"][stock] > DELTA)
        P, C, E, need = map(np.array, (P, C, E, need))
        res["restrictions"][name] = {
            "within_target": float((P <= DELTA + 0.02).mean()),
            "within_target_if_needed": float((P[need] <= DELTA + 0.02).mean()) if need.any() else None,
            "mean_p_exceed": float(P.mean()), "mean_changes": float(C.mean()),
            "changes_for_players_who_did_not_need_any": float(C[~need].mean()) if (~need).any() else None,
            "enjoyment_vs_stock": float(np.mean(E)), "mean_minutes": float(np.mean(M))}
    for pl in S["players"]:
        tw = choose(pl["variants"]["full twin (clone + personal decisions)"]["p_exceed"])
        tr = choose(pl["truth_p_exceed"])
        res["players"].append({"uid": pl["uid"], "persona": pl["persona"], "kind": pl["kind"],
                               "stock_minutes": pl["truth_minutes"][stock],
                               "stock_p_exceed": pl["truth_p_exceed"][stock],
                               "twin_choice": settings[tw], "twin_choice_true_p": pl["truth_p_exceed"][tw],
                               "best_choice": settings[tr]})
    res["fidelity"] = fidelity(players, args)
    res["clone_training"] = json.loads((OUT / "clones" / "training.json").read_text())
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    print("\nTWIN ACCURACY (rank agreement with the truth over 54 settings; did it name the right lever?)")
    for k, v in res["variants"].items():
        print(f"  {k:<42} rank agreement median {v['spearman_median']:+.2f} (worst {v['spearman_min']:+.2f})"
              f"   P(>30 min) error {v['mae_p_exceed']:.3f}   main driver right {v['best_lever_right']:.0%}"
              f"   best restriction right {v['best_restriction_right']:.0%}")
    print("\nRESTRICTIONS, judged on the real players")
    for k, v in res["restrictions"].items():
        print(f"  {k:<46} within target {v['within_target']:.0%} (of those who needed it "
              f"{v['within_target_if_needed'] if v['within_target_if_needed'] is None else format(v['within_target_if_needed'], '.0%')})"
              f"   changes {v['mean_changes']:.1f} (to players who needed none "
              f"{v['changes_for_players_who_did_not_need_any']})   enjoyment {v['enjoyment_vs_stock']:.0%} of stock")
    print("\nPER PLAYER")
    for r in res["players"]:
        print(f"  {r['uid']} {r['persona']:<18} {r['kind']:<10} stock {r['stock_minutes']:5.1f} min "
              f"P {r['stock_p_exceed']:.2f}  twin picks {r['twin_choice']} -> true P {r['twin_choice_true_p']:.2f}"
              f"   best {r['best_choice']}")
    print("\nCLONE FIDELITY on 1-1 (source vs clone)")
    for r in res["fidelity"]:
        print(f"  {r['uid']} {r['style']:<9} x {r['x_source']:6.0f} / {r['x_clone']:6.0f}   deaths "
              f"{r['deaths_source']:.2f} / {r['deaths_clone']:.2f}   action-profile distance: clone "
              f"{r['actions_L1_clone']:.2f}, itself {r['actions_L1_self']:.2f}, other styles "
              f"{r['actions_L1_other_styles']:.2f}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-persona", type=int, default=2)
    ap.add_argument("--record-lives", type=int, default=25)
    ap.add_argument("--clone-lives", type=int, default=15)
    ap.add_argument("--sessions", type=int, default=200)
    ap.add_argument("--seed", type=int, default=404)
    ap.add_argument("--stages", default="record,logs,clone,rollout,sweep,analyse")
    ap.add_argument("--out", default=None, help="output folder (default results/datasets/mario_twins)")
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    players = persona_players(args.per_persona, World(), rng_for(args.seed, "players"))
    (OUT / "players_truth.json").write_text(json.dumps([p.to_dict() for p in players], indent=1),
                                            encoding="utf-8")
    t0 = time.time()
    for st in args.stages.split(","):
        print(f"== {st}  ({time.time() - t0:.0f}s)", flush=True)
        {"record": stage_record, "logs": stage_logs, "clone": stage_clone, "rollout": stage_rollout,
         "sweep": stage_sweep, "analyse": analyse}[st](players, args)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
