"""Rollouts and the power-up risk analysis for Super Mario Bros."""
from __future__ import annotations

import numpy as np
import torch

from .env import MarioEnv


def rollout(policy, game, episodes: int = 20, seed: int = 0, norm=None,
            greedy: bool = False, with_geometry: bool = False):
    """Play `episodes` games, returning trajectories in the project's format.

    `with_geometry` also returns the maps the environment accumulated while
    traversing -- floor presence, the full column tile masks, and enemy
    sightings per column -- which is what the level-geometry and
    level-structure features are read from. Without it the caller has to replay
    every episode a second time purely to rebuild them.
    """
    env = MarioEnv(game, seed=seed)
    out, stats = [], []
    for ep in range(episodes):
        o = env.reset(seed=seed + ep)
        obs_seq, act_seq, infos, rewards = [], [], [], []
        while not env.done:
            x = norm(o[None])[0] if norm is not None else o
            with torch.no_grad():
                if greedy:
                    a = policy.act_greedy(x)
                else:
                    a, _, _ = policy.act_sample(x)
            obs_seq.append(o)
            act_seq.append(int(a))
            o, r, done, info = env.step(int(a))
            infos.append(info)
            rewards.append(r)
        out.append({"obs": np.asarray(obs_seq, dtype=np.float32),
                    "actions": np.asarray(act_seq, dtype=np.int64),
                    "rewards": np.asarray(rewards, dtype=np.float32),
                    "infos": infos})
        stats.append({"score": env.score, "return": env.total_reward,
                      "frames": env.t, "x_pos": env.x_pos,
                      "died": bool(infos[-1]["died"]) if infos else False,
                      "flag": bool(infos[-1]["flag_get"]) if infos else False})
    maps = {"floor": dict(env.floor_map),
            "tiles": dict(getattr(env, "tile_map", {})),
            "enemies": dict(getattr(env, "enemy_cols", {}))}
    env.close()
    if with_geometry:
        return out, stats, maps
    return out, stats


# ------------------------------------------------------------- risk analysis
def _frames(episodes: list[dict], near_px: float) -> dict:
    """Per-frame risk records, restricted to frames where a hazard is present.

    Frames with no enemy drawn carry a margin of 999 and say nothing about risk
    appetite -- including them would mean measuring how much of the level is
    empty. This is the same restriction the Flappy Bird analysis needed once it
    turned out that half its frames were reporting distance to the floor.
    """
    margin, xs, vel, air, nm = [], [], [], [], []
    for ep in episodes:
        obs = np.asarray(ep["obs"], dtype=np.float32)
        for k, info in enumerate(ep["infos"]):
            m = float(info.get("margin", 999.0))
            if m >= 999.0 or info.get("died"):
                continue
            margin.append(m)
            xs.append(int(info.get("x_pos", 0)))
            vel.append(float(obs[k, 0]) if k < len(obs) else 0.0)
            air.append(1.0 if info.get("airborne") else 0.0)
            nm.append(1.0 if m <= near_px else 0.0)
    return {"margin": np.asarray(margin), "x": np.asarray(xs),
            "vel": np.asarray(vel), "air": np.asarray(air),
            "near": np.asarray(nm)}


def powerup_risk(by_state: dict, near_px: float = 24.0, band: int = 128,
                 min_frames: int = 30) -> dict:
    """Compare risk-taking across pinned power-up states, matched on progress.

    `by_state` maps a state name to its rollouts. The comparison has to be
    matched on position: a buffered Mario survives longer and therefore reaches
    later parts of the level, which have different hazards, so an unmatched
    contrast would compare level sections rather than dispositions. Frames are
    binned by x-position and only bins populated in both states contribute.

    Returned per pair: the mean within-bin difference in enemy margin (negative
    means the buffered state flew closer), in near-miss rate, in forward
    velocity and in airborne fraction, plus a paired t across bins. The bins
    come from shared episodes, so the t is an upper bound on confidence.
    """
    f = {k: _frames(v, near_px) for k, v in by_state.items()}
    names = list(by_state)
    base = names[0]
    out = {"states": names, "near_px": near_px, "band": band, "pairs": {}}
    for k, v in f.items():
        out[f"n_frames_{k}"] = int(len(v["margin"]))
        out[f"mean_margin_{k}"] = (float(v["margin"].mean())
                                   if len(v["margin"]) else float("nan"))
        out[f"near_rate_{k}"] = (float(v["near"].mean())
                                 if len(v["near"]) else float("nan"))

    for other in names[1:]:
        a, b = f[base], f[other]
        if not len(a["margin"]) or not len(b["margin"]):
            out["pairs"][f"{other}-{base}"] = {"bands_used": 0}
            continue
        ba, bb = a["x"] // band, b["x"] // band
        rows = []
        for bin_id in sorted(set(ba) & set(bb)):
            sa, sb = ba == bin_id, bb == bin_id
            if sa.sum() < min_frames or sb.sum() < min_frames:
                continue
            rows.append({
                "band": int(bin_id) * band,
                "n_base": int(sa.sum()), "n_other": int(sb.sum()),
                "margin": float(b["margin"][sb].mean() - a["margin"][sa].mean()),
                "near": float(b["near"][sb].mean() - a["near"][sa].mean()),
                "vel": float(b["vel"][sb].mean() - a["vel"][sa].mean()),
                "air": float(b["air"][sb].mean() - a["air"][sa].mean()),
            })
        if not rows:
            out["pairs"][f"{other}-{base}"] = {"bands_used": 0}
            continue

        def paired(key):
            d = np.asarray([r[key] for r in rows], dtype=float)
            sd = d.std(ddof=1) if len(d) > 1 else 0.0
            t = d.mean() / (sd / np.sqrt(len(d))) if sd > 1e-12 else 0.0
            return float(d.mean()), float(t)

        m_d, m_t = paired("margin")
        n_d, n_t = paired("near")
        v_d, v_t = paired("vel")
        a_d, a_t = paired("air")
        out["pairs"][f"{other}-{base}"] = {
            "bands_used": len(rows), "bands": rows,
            "margin_delta": m_d, "margin_t": m_t,
            "near_delta": n_d, "near_t": n_t,
            "vel_delta": v_d, "vel_t": v_t,
            "air_delta": a_d, "air_t": a_t,
        }
    return out
