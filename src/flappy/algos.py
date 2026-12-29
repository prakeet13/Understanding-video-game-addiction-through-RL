"""PPO, A2C, Behavioral Cloning and GAIL.

The paper runs these through Unity ML-Agents, so the hyper-parameter names here
are ML-Agents' names -- `beta`, `epsilon`, `lambd`, `time_horizon`,
`buffer_size`, `num_epoch`, `strength` -- and Tables 1-4 of the paper drop
straight into the YAML files under `configs/` without translation.

Two things are worth knowing about how the four algorithms relate:

  * A2C is PPO with one epoch per update and no ratio clipping (the paper cites
    Huang et al., "A2C is a special case of PPO"), so both share one trainer and
    differ only in `trainer_type`.
  * BC and GAIL are not standalone trainers here either. BC pre-trains the
    policy head and then keeps pulling it toward the demonstrations with weight
    `behavioral_cloning.strength`; GAIL adds a learned reward on top of the
    environment reward with weight `gail.strength`. Both sit on the same PPO
    loop, which is what the paper means by "BC with PPO" and "GAIL with PPO".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import OBS_DIM, N_ACTIONS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================== hyper-parameters
@dataclass
class TrainerConfig:
    """Mirrors an ML-Agents trainer block (paper Tables 1-4)."""
    trainer_type: str = "ppo"            # "ppo" | "a2c"
    batch_size: int = 64
    buffer_size: int = 10_000
    learning_rate: float = 3e-4
    beta: float = 1e-3                   # entropy coefficient
    epsilon: float = 0.2                 # PPO clip range
    lambd: float = 0.99                  # GAE lambda
    num_epoch: int = 3
    learning_rate_schedule: str = "linear"
    normalize: bool = False

    hidden_units: int = 256
    num_layers: int = 2

    gamma: float = 0.99                  # extrinsic reward signal
    strength: float = 1.0

    keep_checkpoints: int = 5
    max_steps: int = 50_000
    time_horizon: int = 1_000
    summary_freq: int = 2_500
    num_envs: int = 1

    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 0

    # --- imitation blocks (paper Tables 3 and 4) ---
    bc: dict = field(default_factory=dict)      # {steps, strength, samples_per_update}
    curiosity: dict = field(default_factory=dict)  # {strength, learning_rate,
                                                #  feature_dim, beta}
    gail: dict = field(default_factory=dict)    # {strength, gamma, learning_rate,
                                                #  use_actions, use_vail, hidden_units,
                                                #  num_layers}

    @classmethod
    def from_dict(cls, d: dict) -> "TrainerConfig":
        d = dict(d)
        known = {f for f in cls.__dataclass_fields__}
        extra_bc = d.pop("behavioral_cloning", None)
        if extra_bc is not None:
            d["bc"] = extra_bc
        return cls(**{k: v for k, v in d.items() if k in known})


# ======================================================================= networks
def mlp(in_dim: int, hidden: int, layers: int, out_dim: int) -> nn.Sequential:
    mods, d = [], in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class ActorCritic(nn.Module):
    """Shared-trunk actor-critic. `vis_encode_type: simple` in the paper's config
    refers to the visual encoder, which we do not need: the observation is
    already the vector the paper's agent receives."""

    def __init__(self, cfg: TrainerConfig, obs_dim: int = OBS_DIM,
                 n_actions: int = N_ACTIONS):
        super().__init__()
        self.body = mlp(obs_dim, cfg.hidden_units, cfg.num_layers, cfg.hidden_units)
        self.act = nn.Tanh()
        self.pi = nn.Linear(cfg.hidden_units, n_actions)
        self.v = nn.Linear(cfg.hidden_units, 1)
        nn.init.orthogonal_(self.pi.weight, gain=0.01)
        nn.init.orthogonal_(self.v.weight, gain=1.0)

    def forward(self, obs: torch.Tensor):
        h = self.act(self.body(obs))
        return self.pi(h), self.v(h).squeeze(-1)

    def dist(self, obs: torch.Tensor):
        logits, value = self(obs)
        return torch.distributions.Categorical(logits=logits), value

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray) -> int:
        logits, _ = self(torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)[None])
        return int(logits.argmax(-1).item())

    @torch.no_grad()
    def act_sample(self, obs: np.ndarray):
        d, v = self.dist(torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)[None])
        a = d.sample()
        return int(a.item()), float(d.log_prob(a).item()), float(v.item())


class RunningNorm:
    """Observation normaliser behind the `normalize` flag."""

    def __init__(self, dim: int):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        bm, bv, bc = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m_a, m_b = self.var * self.count, bv * bc
        self.var = (m_a + m_b + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    # These statistics are part of the policy. A network trained on normalised
    # observations produces nonsense if it is later fed raw ones, so the stats
    # have to travel with the checkpoint. Plain JSON rather than torch.save:
    # it is three small arrays, and it stays readable and loadable regardless
    # of what `weights_only` defaults to in a future torch.
    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(),
                "count": float(self.count)}

    @classmethod
    def from_dict(cls, d: dict) -> "RunningNorm":
        norm = cls(len(d["mean"]))
        norm.mean = np.asarray(d["mean"], dtype=np.float64)
        norm.var = np.asarray(d["var"], dtype=np.float64)
        norm.count = float(d["count"])
        return norm


class Discriminator(nn.Module):
    """GAIL discriminator: tells demonstrator transitions from policy ones.

    `use_actions` decides whether it sees (s, a) or only s. `use_vail` adds the
    variational bottleneck the paper tests in Sec. 5.2 -- it compresses the
    observation through a stochastic latent and penalises the KL to a unit
    Gaussian, which stops the discriminator from becoming too strong. The paper
    finds `use_vail: false` gives higher rewards, so that is the default.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64,
                 layers: int = 2, use_actions: bool = False, use_vail: bool = False):
        super().__init__()
        self.use_actions = use_actions
        self.use_vail = use_vail
        in_dim = obs_dim + (n_actions if use_actions else 0)
        self.z_size = 64
        if use_vail:
            self.encoder = mlp(in_dim, hidden, layers, self.z_size * 2)
            self.head = nn.Linear(self.z_size, 1)
        else:
            self.net = mlp(in_dim, hidden, layers, 1)
        self.n_actions = n_actions

    def _inputs(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        if not self.use_actions:
            return obs
        return torch.cat([obs, F.one_hot(act, self.n_actions).float()], dim=-1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = self._inputs(obs, act)
        if not self.use_vail:
            return self.net(x).squeeze(-1), torch.zeros((), device=x.device)
        stats = self.encoder(x)
        mu, logvar = stats[:, :self.z_size], stats[:, self.z_size:].clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()
        return self.head(z).squeeze(-1), kl

    @torch.no_grad()
    def reward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """The GAIL reward: -log(1 - D). High when the policy looks like the
        demonstrator, and unbounded above, so it is always scaled by
        `gail.strength` before being added to the environment reward."""
        logits, _ = self(obs, act)
        d = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
        return -torch.log1p(-d)


class ICM(nn.Module):
    """Intrinsic Curiosity Module (Pathak et al., ICML 2017).

    The agent is rewarded for being *surprised*: the intrinsic reward is the
    error of a forward model predicting the next state from the current one
    and the action taken. Where a novelty bonus over raw observations chases
    any change at all, including noise the agent cannot influence, this learns
    the feature space it predicts in via an inverse model --- predict the
    action from a pair of consecutive states. Features that do not help
    recover the action get no gradient, so parts of the observation the agent
    cannot affect are squeezed out of the representation, and cannot generate
    curiosity reward.

    Pathak's Mario result is the reason this is here: with no score signal at
    all the agent still learned to run and jump, because the unexplored parts
    of the level were the least predictable ones. The equivalent question for
    Flappy Bird is whether curiosity alone teaches an agent to fly.
    """

    def __init__(self, obs_dim: int, n_actions: int, feature_dim: int = 32,
                 hidden: int = 128, beta: float = 0.2):
        super().__init__()
        self.n_actions = n_actions
        #: Weight between the two auxiliary losses. Pathak uses 0.2, meaning
        #: the inverse model dominates -- the features exist to serve it.
        self.beta = beta
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, feature_dim),
        )
        self.inverse = nn.Sequential(
            nn.Linear(2 * feature_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + n_actions, hidden), nn.ReLU(),
            nn.Linear(hidden, feature_dim),
        )

    def _onehot(self, actions: torch.Tensor) -> torch.Tensor:
        return F.one_hot(actions.long(), self.n_actions).float()

    def forward(self, obs, next_obs, actions):
        phi, phi_next = self.encoder(obs), self.encoder(next_obs)
        a1h = self._onehot(actions)

        pred_logits = self.inverse(torch.cat([phi, phi_next], dim=-1))
        inv_loss = F.cross_entropy(pred_logits, actions.long())

        pred_next = self.forward_model(torch.cat([phi, a1h], dim=-1))
        # Per-sample error is the intrinsic reward; its mean is the loss. The
        # reward is detached: curiosity should shape the policy, but the
        # policy gradient must not be able to reduce it by making the world
        # easier to predict, which would be the agent rewarding itself for
        # standing still.
        per_sample = 0.5 * (pred_next - phi_next.detach()).pow(2).sum(-1)
        fwd_loss = per_sample.mean()

        loss = (1.0 - self.beta) * inv_loss + self.beta * fwd_loss
        return per_sample.detach(), loss, float(inv_loss.item()), float(fwd_loss.item())
