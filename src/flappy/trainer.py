"""The training loop shared by all four algorithms.

`Trainer` collects `buffer_size` transitions from `num_envs` parallel copies of
the game, computes GAE advantages, and runs `num_epoch` passes of minibatch
updates. Which algorithm you get depends only on the config:

    trainer_type: ppo                      -> PPO
    trainer_type: a2c                      -> A2C (one epoch, unclipped)
    behavioral_cloning: {...}              -> + BC pre-training and BC auxiliary loss
    gail: {...}                            -> + GAIL reward on top of the extrinsic one

which is exactly the factorisation the paper uses across its Tables 1-4.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .algos import (ActorCritic, Discriminator, ICM, RunningNorm,
                    TrainerConfig, DEVICE)
from .config import GameConfig
from .demos import Demonstration
from .env import FlappyBirdEnv, N_ACTIONS, OBS_DIM, obs_dim_for


class Trainer:
    #: An env factory plus the two widths is all this loop needs to be
    #: game-agnostic. Super Mario has a 12-input observation and seven actions
    #: against Flappy Bird's 8 and 2, and PPO, BC, GAIL and the curiosity
    #: module are identical in both cases -- so they are shared rather than
    #: reimplemented per game.
    def __init__(self, cfg: TrainerConfig, game: GameConfig | None = None,
                 demo: Demonstration | None = None,
                 run_dir: str | Path = "results/runs/run",
                 env_factory=None, obs_dim: int | None = None,
                 n_actions: int | None = None):
        self.cfg = cfg
        self.game = game if game is not None else GameConfig()
        self.demo = demo
        self.env_factory = env_factory
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        make_env = self.env_factory or (lambda g, seed: FlappyBirdEnv(g, seed=seed))
        self.envs = [make_env(self.game, cfg.seed + i) for i in range(cfg.num_envs)]
        self.n_actions = self.n_actions or getattr(self.envs[0], "n_actions",
                                                   N_ACTIONS)
        self.obs = np.stack([e.reset(seed=cfg.seed + i) for i, e in enumerate(self.envs)])

        # The observation width depends on the build: the risk-buffer lever
        # adds a ninth input. It has to be resolved before the network is
        # built, not after, or the policy is silently the wrong shape.
        if self.obs_dim is None:
            self.obs_dim = obs_dim_for(self.game)
        self.policy = ActorCritic(cfg, obs_dim=self.obs_dim,
                                  n_actions=self.n_actions).to(DEVICE)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.learning_rate, eps=1e-5)
        self.norm = RunningNorm(self.obs_dim) if cfg.normalize else None

        # --- GAIL --------------------------------------------------------
        g = cfg.gail or {}
        self.gail_on = bool(g) and demo is not None
        if self.gail_on:
            self.disc = Discriminator(
                self.obs_dim, self.n_actions,
                hidden=int(g.get("hidden_units", 64)),
                layers=int(g.get("num_layers", 2)),
                use_actions=bool(g.get("use_actions", False)),
                use_vail=bool(g.get("use_vail", False)),
            ).to(DEVICE)
            self.disc_opt = torch.optim.Adam(self.disc.parameters(),
                                             lr=float(g.get("learning_rate", 3e-4)))
            self.gail_strength = float(g.get("strength", 0.05))
            self.gail_gamma = float(g.get("gamma", 0.99))

        # --- curiosity (ICM) ---------------------------------------------
        cur = cfg.curiosity or {}
        self.icm_strength = float(cur.get("strength", 0.0))
        self.icm_on = self.icm_strength > 0.0
        if self.icm_on:
            self.icm = ICM(self.obs_dim, self.n_actions,
                           feature_dim=int(cur.get("feature_dim", 32)),
                           hidden=int(cur.get("hidden_units", 128)),
                           beta=float(cur.get("beta", 0.2))).to(DEVICE)
            self.icm_opt = torch.optim.Adam(
                self.icm.parameters(), lr=float(cur.get("learning_rate", 1e-3)))
            # Dying is the single most surprising thing available in this game:
            # the terminal state is rare and the forward model predicts it
            # badly, so an unmasked curiosity reward pays the agent to crash.
            # Masking terminal transitions is the standard guard, and turning
            # it off is how to show that the failure has this cause rather
            # than being a property of curiosity itself.
            self.icm_mask_terminal = bool(cur.get("mask_terminal", True))

        # --- BC ----------------------------------------------------------
        b = cfg.bc or {}
        self.bc_on = bool(b) and demo is not None
        self.bc_strength = float(b.get("strength", 0.0)) if self.bc_on else 0.0
        self.bc_steps = int(b.get("steps", 0)) if self.bc_on else 0
        self.bc_samples = int(b.get("samples_per_update", 0)) if self.bc_on else 0

        if demo is not None:
            self.demo_obs = torch.as_tensor(demo.obs, dtype=torch.float32, device=DEVICE)
            self.demo_act = torch.as_tensor(demo.actions, dtype=torch.long, device=DEVICE)

        self.step_count = 0
        self.history: list[dict] = []
        self.ep_returns: list[float] = []
        self.ep_scores: list[int] = []
        self._running_ret = np.zeros(cfg.num_envs)

    # --------------------------------------------------------------- helpers
    def _norm(self, obs: np.ndarray) -> np.ndarray:
        return self.norm(obs) if self.norm is not None else obs.astype(np.float32)

    def _lr_now(self) -> float:
        if self.cfg.learning_rate_schedule != "linear":
            return self.cfg.learning_rate
        frac = max(0.0, 1.0 - self.step_count / max(self.cfg.max_steps, 1))
        return self.cfg.learning_rate * frac

    # ------------------------------------------------------------- BC phase
    def pretrain_bc(self) -> None:
        """Supervised pre-training on the demonstrations.

        This is Behavioral Cloning on its own: maximum likelihood of the
        demonstrator's action given its observation, with no environment
        interaction at all. It is what gives the BC+PPO runs their head start.
        """
        if not self.bc_on or self.bc_steps <= 0:
            return
        bs = min(self.cfg.batch_size, len(self.demo_obs))
        opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.learning_rate)
        for i in range(self.bc_steps):
            idx = torch.randint(0, len(self.demo_obs), (bs,), device=DEVICE)
            logits, _ = self.policy(self.demo_obs[idx])
            loss = F.cross_entropy(logits, self.demo_act[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
            opt.step()
            if i % max(self.bc_steps // 5, 1) == 0:
                self.history.append({"phase": "bc", "step": i, "bc_loss": float(loss.item())})

    # ---------------------------------------------------------- rollout + GAE
    def collect(self):
        cfg = self.cfg
        n_env = cfg.num_envs
        horizon = max(cfg.buffer_size // n_env, 1)
        obs_b = np.zeros((horizon, n_env, self.obs_dim), dtype=np.float32)
        act_b = np.zeros((horizon, n_env), dtype=np.int64)
        logp_b = np.zeros((horizon, n_env), dtype=np.float32)
        rew_b = np.zeros((horizon, n_env), dtype=np.float32)
        val_b = np.zeros((horizon, n_env), dtype=np.float32)
        done_b = np.zeros((horizon, n_env), dtype=np.float32)
        # The curiosity reward is a function of the transition, so the next
        # observation has to be kept -- and captured *before* the episode
        # reset, or the transition straddles a boundary and the forward model
        # is asked to predict a fresh episode from a terminal state.
        nxt_raw = np.zeros((horizon, n_env, self.obs_dim), dtype=np.float32)

        for t in range(horizon):
            normed = self._norm(self.obs)
            with torch.no_grad():
                dist, value = self.policy.dist(
                    torch.as_tensor(normed, dtype=torch.float32, device=DEVICE))
                action = dist.sample()
                logp = dist.log_prob(action)
            a_np = action.cpu().numpy()

            obs_b[t], act_b[t] = normed, a_np
            logp_b[t], val_b[t] = logp.cpu().numpy(), value.cpu().numpy()

            for i, env in enumerate(self.envs):
                o, r, done, info = env.step(int(a_np[i]))
                rew_b[t, i], done_b[t, i] = r, float(done)
                nxt_raw[t, i] = o
                self._running_ret[i] += r
                if done:
                    self.ep_returns.append(float(self._running_ret[i]))
                    self.ep_scores.append(int(env.score))
                    self._running_ret[i] = 0.0
                    o = env.reset(seed=int(np.random.randint(1 << 30)))
                self.obs[i] = o
            self.step_count += n_env

        # Normalised with the stats in force during collection, exactly as
        # obs_b was, so the pair the ICM sees is self-consistent.
        nxt_b = self._norm(nxt_raw.reshape(-1, self.obs_dim)).reshape(
            horizon, n_env, self.obs_dim).astype(np.float32)

        if self.norm is not None:
            self.norm.update(obs_b.reshape(-1, self.obs_dim))

        # `strength` is ML-Agents' weight on the extrinsic reward signal, so it
        # scales the environment reward on every run -- not only when GAIL is
        # present. Setting it to 0 is what makes a pure-imitation arm possible:
        # the advantage collapses to zero and the BC term is the only thing
        # left driving the policy.
        rew_b = self.cfg.strength * rew_b
        if self.gail_on:
            flat_o = torch.as_tensor(obs_b.reshape(-1, self.obs_dim), device=DEVICE)
            flat_a = torch.as_tensor(act_b.reshape(-1), device=DEVICE)
            gail_r = self.disc.reward(flat_o, flat_a).cpu().numpy().reshape(horizon, n_env)
            rew_b = rew_b + self.gail_strength * gail_r
        if self.icm_on:
            with torch.no_grad():
                r_i, _, _, _ = self.icm(
                    torch.as_tensor(obs_b.reshape(-1, self.obs_dim), device=DEVICE),
                    torch.as_tensor(nxt_b.reshape(-1, self.obs_dim), device=DEVICE),
                    torch.as_tensor(act_b.reshape(-1), device=DEVICE))
            self.last_intrinsic = float(r_i.mean().item())
            r_i = r_i.cpu().numpy().reshape(horizon, n_env)
            if self.icm_mask_terminal:
                r_i = r_i * (1.0 - done_b)
            rew_b = rew_b + self.icm_strength * r_i

        with torch.no_grad():
            _, last_v = self.policy(torch.as_tensor(self._norm(self.obs),
                                                    dtype=torch.float32, device=DEVICE))
            last_v = last_v.cpu().numpy()

        adv = np.zeros_like(rew_b)
        gae = np.zeros(n_env, dtype=np.float32)
        for t in reversed(range(horizon)):
            next_v = last_v if t == horizon - 1 else val_b[t + 1]
            nonterminal = 1.0 - done_b[t]
            delta = rew_b[t] + cfg.gamma * next_v * nonterminal - val_b[t]
            gae = delta + cfg.gamma * cfg.lambd * nonterminal * gae
            adv[t] = gae
        ret = adv + val_b

        flat = lambda x, shape=(-1,): torch.as_tensor(x.reshape(*shape), device=DEVICE)
        return {
            "obs": flat(obs_b, (-1, self.obs_dim)).float(),
            "next_obs": flat(nxt_b, (-1, self.obs_dim)).float(),
            "act": flat(act_b).long(),
            "logp": flat(logp_b).float(),
            "adv": flat(adv).float(),
            "ret": flat(ret).float(),
            "val": flat(val_b).float(),
        }

    # --------------------------------------------------------------- updates
    def update_policy(self, batch) -> dict:
        cfg = self.cfg
        is_a2c = cfg.trainer_type.lower() == "a2c"
        epochs = 1 if is_a2c else cfg.num_epoch

        for group in self.opt.param_groups:
            group["lr"] = self._lr_now()

        n = len(batch["obs"])
        adv = batch["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        logs = {}
        for _ in range(epochs):
            order = torch.randperm(n, device=DEVICE)
            for start in range(0, n, cfg.batch_size):
                idx = order[start:start + cfg.batch_size]

                # The curiosity module trains on the same minibatches but on
                # its own optimiser: its gradients must not reach the policy.
                # If they did, the agent could lower its own intrinsic reward
                # by degrading the encoder rather than by exploring.
                if self.icm_on:
                    _, icm_loss, inv_l, fwd_l = self.icm(
                        batch["obs"][idx], batch["next_obs"][idx],
                        batch["act"][idx])
                    self.icm_opt.zero_grad(set_to_none=True)
                    icm_loss.backward()
                    self.icm_opt.step()
                    logs["icm_inverse"] = inv_l
                    logs["icm_forward"] = fwd_l

                dist, value = self.policy.dist(batch["obs"][idx])
                logp = dist.log_prob(batch["act"][idx])
                ratio = torch.exp(logp - batch["logp"][idx])

                if is_a2c:
                    # A2C: the plain advantage-weighted gradient, no trust region.
                    pi_loss = -(logp * adv[idx]).mean()
                else:
                    unclipped = ratio * adv[idx]
                    clipped = torch.clamp(ratio, 1 - cfg.epsilon, 1 + cfg.epsilon) * adv[idx]
                    pi_loss = -torch.min(unclipped, clipped).mean()

                v_loss = F.mse_loss(value, batch["ret"][idx])
                entropy = dist.entropy().mean()
                loss = pi_loss + cfg.value_coef * v_loss - cfg.beta * entropy

                # BC keeps tugging the policy toward the demonstrations for the
                # whole run, with `strength` setting how hard. The paper sweeps
                # this in Table 6 and settles on 0.3.
                if self.bc_on and self.bc_strength > 0:
                    k = self.bc_samples or cfg.batch_size
                    d_idx = torch.randint(0, len(self.demo_obs), (k,), device=DEVICE)
                    d_logits, _ = self.policy(self.demo_obs[d_idx])
                    bc_loss = F.cross_entropy(d_logits, self.demo_act[d_idx])
                    loss = loss + self.bc_strength * bc_loss
                    logs["bc_loss"] = float(bc_loss.item())

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.opt.step()

                logs.update(policy_loss=float(pi_loss.item()),
                            value_loss=float(v_loss.item()),
                            entropy=float(entropy.item()))
        return logs

    def update_discriminator(self, batch) -> dict:
        """One discriminator step per policy update, on a balanced batch."""
        if not self.gail_on:
            return {}
        k = min(self.cfg.batch_size, len(self.demo_obs), len(batch["obs"]))
        d_idx = torch.randint(0, len(self.demo_obs), (k,), device=DEVICE)
        p_idx = torch.randint(0, len(batch["obs"]), (k,), device=DEVICE)

        expert_logits, kl_e = self.disc(self.demo_obs[d_idx], self.demo_act[d_idx])
        policy_logits, kl_p = self.disc(batch["obs"][p_idx], batch["act"][p_idx])
        loss = (F.binary_cross_entropy_with_logits(expert_logits, torch.ones_like(expert_logits))
                + F.binary_cross_entropy_with_logits(policy_logits, torch.zeros_like(policy_logits)))
        if self.disc.use_vail:
            loss = loss + 0.5 * (kl_e + kl_p)

        self.disc_opt.zero_grad()
        loss.backward()
        self.disc_opt.step()
        acc = ((expert_logits > 0).float().mean() + (policy_logits < 0).float().mean()) / 2
        return {"disc_loss": float(loss.item()), "disc_acc": float(acc.item())}

    # ------------------------------------------------------------------ loop
    def train(self, verbose: bool = True) -> dict:
        t0 = time.time()
        self.pretrain_bc()
        next_summary = self.cfg.summary_freq
        while self.step_count < self.cfg.max_steps:
            batch = self.collect()
            logs = self.update_policy(batch)
            logs.update(self.update_discriminator(batch))
            if self.step_count >= next_summary:
                next_summary += self.cfg.summary_freq
                recent_r = self.ep_returns[-50:] or [0.0]
                recent_s = self.ep_scores[-50:] or [0]
                row = {"step": self.step_count,
                       "mean_reward": round(float(np.mean(recent_r)), 3),
                       "max_reward": round(float(np.max(recent_r)), 3),
                       "mean_score": round(float(np.mean(recent_s)), 2),
                       "max_score": int(np.max(recent_s)),
                       "episodes": len(self.ep_returns),
                       **{k: round(v, 4) for k, v in logs.items()}}
                self.history.append(row)
                if verbose:
                    print(f"  step {row['step']:>7,}  reward {row['mean_reward']:>7.2f}"
                          f"  max {row['max_reward']:>7.2f}  score {row['mean_score']:>5.2f}"
                          f"  eps {row['episodes']:>4}")
        summary = self.summary()
        summary["wall_seconds"] = round(time.time() - t0, 1)
        self.save(summary)
        return summary

    def summary(self) -> dict:
        rets = np.asarray(self.ep_returns or [0.0])
        scores = np.asarray(self.ep_scores or [0])
        window = max(len(rets) // 10, 1)
        return {
            "trainer_type": self.cfg.trainer_type,
            "max_steps": self.cfg.max_steps,
            "episodes": int(len(rets)),
            # The paper reports "highest average reward": the best any smoothed
            # window of training reached, not the best single episode.
            "highest_avg_reward": round(float(
                np.convolve(rets, np.ones(window) / window, mode="valid").max()), 3),
            "best_episode_reward": round(float(rets.max()), 3),
            "final_mean_reward": round(float(rets[-50:].mean()), 3),
            "mean_score": round(float(scores.mean()), 2),
            "best_score": int(scores.max()),
            "final_mean_score": round(float(scores[-50:].mean()), 2),
        }

    def save(self, summary: dict | None = None) -> None:
        torch.save(self.policy.state_dict(), self.run_dir / "policy.pt")
        (self.run_dir / "history.json").write_text(json.dumps(self.history, indent=2))
        # The network shape has to be recoverable to reload this checkpoint, so
        # the trainer and game configs are written alongside it.
        (self.run_dir / "trainer_config.json").write_text(
            json.dumps(asdict(self.cfg), indent=2))
        (self.run_dir / "game_config.json").write_text(
            json.dumps(self.game.to_dict(), indent=2))
        if self.norm is not None:
            (self.run_dir / "obs_norm.json").write_text(
                json.dumps(self.norm.to_dict(), indent=2))
        if summary:
            (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    def load(self, path: str | Path) -> None:
        self.policy.load_state_dict(torch.load(Path(path), map_location=DEVICE))


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def rollout_policy(policy: ActorCritic, game: GameConfig, episodes: int = 20,
                   seed: int = 0, greedy: bool = False, norm: RunningNorm | None = None):
    """Play `episodes` games and return the trajectories plus per-episode stats.

    The trajectories are what the similarity metrics consume: `obs` is the state
    vector of paper Table 14, `actions` the action vector of Table 13.
    """
    env = FlappyBirdEnv(game, seed=seed)
    episodes_out, stats = [], []
    for ep in range(episodes):
        o = env.reset(seed=seed + ep)
        obs_seq, act_seq, infos, rewards = [], [], [], []
        while not env.done:
            x = norm(o[None])[0] if norm is not None else o
            if greedy:
                a = policy.act_greedy(x)
            else:
                a, _, _ = policy.act_sample(x)
            obs_seq.append(o)
            act_seq.append(a)
            o, r, done, info = env.step(a)
            infos.append(info)
            rewards.append(r)
        # The per-step reward stream is kept because the payout-volatility
        # metric is defined over it. Reconstructing it afterwards from the
        # infos would mean re-deriving the schedule, which is the thing being
        # measured.
        episodes_out.append({"obs": np.asarray(obs_seq, dtype=np.float32),
                             "actions": np.asarray(act_seq, dtype=np.int64),
                             "rewards": np.asarray(rewards, dtype=np.float32),
                             "infos": infos})
        stats.append({"score": env.score, "return": env.total_reward, "frames": env.t})
    return episodes_out, stats
