"""A flat-feature Super Mario Bros wrapper that the existing metrics can read.

`gym_super_mario_bros` hands back a 240x256x3 frame. Every trainer, metric and
similarity measure in this project works on small flat observation vectors and
an MLP, so feeding it pixels would mean a second pipeline. Instead the state is
read out of the emulator's RAM, which the NES makes cheap and which the
community RAM map for SMB1 documents thoroughly.

That choice buys the thing the image does not: a *per-frame distance to the
nearest lethal thing*. The info dict from the package reports `enemy_types` but
not enemy positions, and without positions there is no hazard margin and so no
near-miss or clutch-density measurement --- the two instruments that survived
scoring on the other games. Enemy coordinates live at 0x006E/0x0087 (x page and
offset) and 0x00CF (y), five slots, with draw flags at 0x000F.

The per-step info dict deliberately uses the same field names as the Flappy
Bird `StepInfo` and the Hill Climb wrapper --- `scored`, `payout`, `near_miss`,
`clearance`, `margin`, `margin_frac`, `died`, `in_gap` --- so that
`flappy.engagement`, `flappy.metrics6` and `flappy.risk` read this game without
modification. `powerup_level` is added, because here the risk buffer is the
game's own.
"""
from __future__ import annotations

import numpy as np

OBS_DIM = 12

# --- SMB1 RAM addresses (community map) ------------------------------------
A_MARIO_X_PAGE = 0x006D
A_MARIO_X_OFF = 0x0086
A_MARIO_Y = 0x00CE
A_MARIO_Y_VIEW = 0x00B5
A_ENEMY_DRAWN = 0x000F     # 5 slots
A_ENEMY_X_PAGE = 0x006E    # 5 slots
A_ENEMY_X_OFF = 0x0087     # 5 slots
A_ENEMY_Y = 0x00CF         # 5 slots
A_STATUS = 0x0756          # 0 small, 1 super, 2 fire
A_TILES = 0x0500           # screen tile buffer: 2 pages x 13 rows x 16 cols
FLOOR_ROWS = (11, 12)      # the two solid ground rows in an overworld stage
N_ENEMY_SLOTS = 5


def _action_list(name: str):
    from gym_super_mario_bros.actions import (COMPLEX_MOVEMENT, RIGHT_ONLY,
                                              SIMPLE_MOVEMENT)
    return {"right_only": RIGHT_ONLY, "simple": SIMPLE_MOVEMENT,
            "complex": COMPLEX_MOVEMENT}[name]


class MarioEnv:
    """Gymnasium-ish: `reset() -> obs`, `step(a) -> (obs, reward, done, info)`."""

    def __init__(self, config=None, seed: int | None = None):
        from gym_super_mario_bros import make
        from nes_py.wrappers import JoypadSpace

        from .config import MarioConfig
        self.cfg = config or MarioConfig()
        self.actions = _action_list(self.cfg.action_set)
        self.n_actions = len(self.actions)
        self._env = JoypadSpace(make(self.cfg.env_id()), self.actions)
        self.rng = np.random.default_rng(seed if seed is not None
                                         else self.cfg.seed)
        self.done = True
        self.reset()

    # ------------------------------------------------------------------ utils
    @property
    def ram(self) -> np.ndarray:
        return self._env.unwrapped.ram

    def _mario_xy(self) -> tuple[int, int]:
        r = self.ram
        return (int(r[A_MARIO_X_PAGE]) * 256 + int(r[A_MARIO_X_OFF]),
                int(r[A_MARIO_Y]))

    def _column_at(self, tile_col: int) -> int:
        """Bitmask of solid tiles in this level column, one bit per of 13 rows.

        The floor rows alone answer "is there a gap"; the whole column is what
        the level-structure metrics of Horn et al. need -- density counts solid
        tiles, and linearity fits a line through the surface height.
        """
        r = self.ram
        page = (tile_col // 16) % 2
        col = tile_col % 16
        base = A_TILES + page * 208
        mask = 0
        for row in range(13):
            if int(r[base + row * 16 + col]) != 0:
                mask |= (1 << row)
        return mask

    def _floor_at(self, tile_col: int) -> bool:
        """Is there solid ground in the two floor rows at this level column?

        The tile buffer holds only the two currently-loaded screen pages, so
        this is reliable for columns near Mario and meaningless far ahead. The
        caller keeps the lookahead short for that reason.
        """
        r = self.ram
        page = (tile_col // 16) % 2
        col = tile_col % 16
        base = A_TILES + page * 208
        for row in FLOOR_ROWS:
            if int(r[base + row * 16 + col]) != 0:
                return True
        return False

    def _scan_floor(self, mx: int, lookahead: int = 8) -> None:
        """Accumulate which level columns have ground, as Mario traverses them.

        This is what makes the Pedersen et al. controllable features --- gap
        count, mean gap width, gap-placement entropy --- measurable on a fixed
        ROM level instead of assumed. Their study generated levels to order and
        so knew the geometry; here it has to be read back out of the game.
        """
        col0 = mx // 16
        for k in range(-1, lookahead):
            c = col0 + k
            if c < 0 or c in self.floor_map:
                continue
            mask = self._column_at(c)
            self.tile_map[c] = mask
            self.floor_map[c] = bool(mask & ((1 << 11) | (1 << 12)))

    def _enemies(self) -> list[tuple[int, int]]:
        """Screen-relevant enemies as (x, y), only those the game is drawing."""
        r = self.ram
        out = []
        for i in range(N_ENEMY_SLOTS):
            if int(r[A_ENEMY_DRAWN + i]) == 0:
                continue
            x = int(r[A_ENEMY_X_PAGE + i]) * 256 + int(r[A_ENEMY_X_OFF + i])
            y = int(r[A_ENEMY_Y + i])
            out.append((x, y))
        return out

    def _force_powerup(self) -> None:
        """Pin Mario's power-up state, so the buffer is a controlled variable.

        Writing RAM is the only way to hold it: the game grants power-ups from
        item blocks, which an agent reaches at a rate that depends on its own
        skill, so an unpinned comparison of small against super would be a
        comparison of bad players against good ones.
        """
        want = self.cfg.forced_powerup
        if want is None:
            return
        try:
            self.ram[A_STATUS] = int(want)
        except (TypeError, ValueError, IndexError):
            pass

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        out = self._env.reset()
        self._raw = out[0] if isinstance(out, tuple) else out
        self.done = False
        self.t = 0
        self.total_reward = 0.0
        self.coins = 0
        self.score = 0                  # our score events, not the ROM's points
        self._x_max = 0
        self._next_payout_x = float(self.cfg.progress_per_payout)
        self._frames_since_score = 0
        self.floor_map = {}
        self.tile_map = {}
        self.enemy_cols = {}
        self._prev_score = 0
        self._prev_x, self._prev_y = self._mario_xy()
        self._vx = self._vy = 0.0
        self._force_powerup()
        self.last_info = self._blank_info()
        return self._obs()

    def _blank_info(self) -> dict:
        return {"scored": False, "payout": 0.0, "near_miss": False,
                "clearance": 0.0, "margin": 999.0, "margin_frac": 999.0,
                "died": False, "in_gap": False, "falling": False,
                "gap_death": False, "enemy_death": False,
                "gap_ahead_tiles": 99, "over_gap": False,
                "lives": 2, "kill_est": 0.0, "components": {},
                "frames_since_score": 0,
                "powerup_level": 0, "x_pos": 0, "coins": 0, "flag_get": False,
                "airborne": False, "action": 0}

    # -------------------------------------------------------------------- obs
    def _obs(self) -> np.ndarray:
        c = self.cfg
        mx, my = self._mario_xy()
        en = self._enemies()
        # Nearest two enemies ahead-or-behind, as offsets. Two, because a
        # single nearest distance cannot distinguish "one Goomba approaching"
        # from "pinned between two".
        rel = sorted(((e[0] - mx, e[1] - my) for e in en),
                     key=lambda d: abs(d[0]) + abs(d[1]))
        d1 = rel[0] if rel else (256, 0)
        d2 = rel[1] if len(rel) > 1 else (256, 0)
        return np.array([
            np.clip(self._vx / 8.0, -1, 1),
            (my / 240.0) * 2 - 1,
            np.clip(self._vy / 8.0, -1, 1),
            1.0 if self._airborne() else 0.0,
            int(self.ram[A_STATUS]) / 2.0,
            np.clip(d1[0] / 128.0, -1, 1),
            np.clip(d1[1] / 64.0, -1, 1),
            np.clip(d2[0] / 128.0, -1, 1),
            np.clip(d2[1] / 64.0, -1, 1),
            np.clip(len(en) / 3.0, 0, 1),
            np.clip((c.pit_y - my) / 64.0, -1, 1),
            np.log1p(self._x_max) / 8.0,
        ], dtype=np.float32)

    def _airborne(self) -> bool:
        # y grows downward; the floor line in 1-1 sits near 176-184.
        return bool(self._vy < -0.5 or self._vy > 0.5)

    # ------------------------------------------------------------------- step
    def step(self, action: int):
        if self.done:
            raise RuntimeError("step() on a finished episode; call reset()")
        c = self.cfg
        info_out = self._blank_info()

        reward = 0.0
        raw_info = {}
        terminated = False
        for k in range(max(c.frame_skip, 1)):
            res = self._env.step(int(action))
            if len(res) == 5:
                self._raw, r, term, trunc, raw_info = res
                terminated = bool(term or trunc)
            else:
                self._raw, r, terminated, raw_info = res
            reward += 0.0        # the ROM reward is discarded; see below
            if terminated:
                break
        self.t += 1

        if (c.forced_powerup is not None and not c.powerup_once
                and self.t % max(c.powerup_refresh, 1) == 0):
            self._force_powerup()

        mx, my = self._mario_xy()
        self._scan_floor(mx)
        # Enemy sightings per level column, for enemy density and compression.
        for ex, _ey in self._enemies():
            self.enemy_cols[ex // 16] = self.enemy_cols.get(ex // 16, 0) + 1
        self._vx = float(mx - self._prev_x)
        self._vy = float(my - self._prev_y)
        self._prev_x, self._prev_y = mx, my

        # --- our reward stream, not the ROM's -----------------------------
        # The package's own reward already mixes progress, time, score, coins
        # and death with fixed weights. Using it would mean the economy levers
        # are competing with a reward we do not control, so it is discarded and
        # rebuilt from observable quantities.
        gained = max(0, mx - self._x_max)
        self._x_max = max(self._x_max, mx)
        # --- reward components, before weighting --------------------------
        # Kills are *estimated*: SMB pays 200 points for a coin and 100+ for a
        # stomp, so score growth not explained by the coin counter is taken as
        # a kill. Good enough to shape behaviour; not good enough to report as
        # a stomp-versus-fireball split, which is why the challenge and fun
        # models from the literature stay unreported.
        raw_score = int(raw_info.get("score", self._prev_score))
        d_score = max(0, raw_score - self._prev_score)
        self._prev_score = raw_score
        d_coin_pts = 200 * max(0, int(raw_info.get("coins", self.coins)) - self.coins)
        kill_est = 1.0 if (d_score - d_coin_pts) >= 100 else 0.0

        reward = c.progress_reward * gained + c.step_reward

        self._frames_since_score += 1
        payout = 0.0
        coins_now = int(raw_info.get("coins", self.coins))
        got_coin = coins_now > self.coins
        self.coins = coins_now
        crossed = mx >= self._next_payout_x
        if got_coin or crossed:
            payout = self._payout()
            reward += payout
            self.score += 1
            info_out["scored"] = True
            info_out["payout"] = payout
            info_out["frames_since_score"] = self._frames_since_score
            self._frames_since_score = 0
            while mx >= self._next_payout_x:
                self._next_payout_x += c.progress_per_payout

        # --- how close to dying, this frame ------------------------------
        en = self._enemies()
        if en:
            margin = min(float(np.hypot(e[0] - mx, e[1] - my)) for e in en)
        else:
            margin = 999.0
        # Falling is the other way to die, but it is NOT a vertical distance
        # to a line: Mario's normal standing y in 1-1 is 176 and the floor line
        # sits at 200, so folding `pit_y - y` into the margin pinned it at ~24
        # on solid ground and reported 91% of frames as being inside a hazard.
        # A pit is a horizontal absence of floor. Until the tile map is read,
        # falling is recorded as its own flag rather than smuggled into the
        # enemy margin, which is what `near_enemy_px` is calibrated against.
        falling = my > c.pit_y
        info_out["falling"] = bool(falling)
        # Distance to the next missing floor column, in tiles, over the span
        # the tile buffer can actually answer for.
        col0 = mx // 16
        ahead = 99
        for k in range(0, 8):
            if self.floor_map.get(col0 + k, True) is False:
                ahead = k
                break
        info_out["gap_ahead_tiles"] = int(ahead)
        info_out["over_gap"] = bool(self.floor_map.get(col0, True) is False)
        info_out["margin"] = margin
        info_out["margin_frac"] = margin / max(c.near_enemy_px, 1e-6)
        info_out["clearance"] = float(np.clip(
            1.0 - margin / max(c.near_enemy_px, 1e-6), 0.0, 1.5))
        # `in_gap` in the other two games means "inside the region where a
        # mistake is fatal". Here that is being within reach of something.
        info_out["in_gap"] = margin <= 3.0 * c.near_enemy_px
        info_out["near_miss"] = margin <= c.near_enemy_px

        died = bool(raw_info.get("is_dying") or raw_info.get("is_dead")
                    or raw_info.get("death"))
        # The paper separates deaths by gap from deaths by opponent, and the
        # frustration model leans on that split. Falling below the floor line,
        # or dying with no ground underneath, is a gap death; anything else is
        # attributed to an opponent.
        gap_death = bool(died and (falling or info_out["over_gap"]))
        info_out["gap_death"] = gap_death
        info_out["enemy_death"] = bool(died and not gap_death)
        flag = bool(raw_info.get("flag_get"))
        if died:
            reward += c.death_penalty
        if flag:
            reward += c.completion_bonus

        self.done = bool(terminated or died or flag or self.t >= c.max_steps)
        info_out.update({
            "died": died, "flag_get": flag,
            "powerup_level": int(self.ram[A_STATUS]),
            "lives": int(raw_info.get("life", raw_info.get("lives", 2))),
            "x_pos": mx, "coins": self.coins,
            "airborne": self._airborne(), "action": int(action),
            "shields": int(self.ram[A_STATUS] > 0),   # buffer held, 0 or 1
        })
        if died:
            info_out["frames_since_score"] = self._frames_since_score

        # --- goal conditioning -------------------------------------------
        # With a weight vector set, the hand-built reward above is replaced
        # wholesale by w . r over named components. Same physics, a different
        # thing worth doing -- which is how one environment produces several
        # play personalities without being modified for each.
        comp = {
            "progress": float(gained),
            "coin": 1.0 if got_coin else 0.0,
            "kill": kill_est,
            "hazard": 1.0 if margin <= c.near_enemy_px else 0.0,
            "death": 1.0 if died else 0.0,
            "airtime": 1.0 if info_out["airborne"] else 0.0,
            "completion": 1.0 if flag else 0.0,
        }
        info_out["components"] = comp
        info_out["kill_est"] = kill_est
        if c.reward_weights:
            reward = sum(c.reward_weights.get(k, 0.0) * v for k, v in comp.items())

        self.total_reward += reward
        self.last_info = info_out
        return self._obs(), float(reward), self.done, info_out

    def _payout(self) -> float:
        c = self.cfg
        if c.payout_schedule == "variable_ratio":
            if self.rng.random() < c.vr_probability:
                return c.coin_payout * c.vr_multiplier
            return c.coin_payout * (1 - c.vr_probability * c.vr_multiplier) / (
                1 - c.vr_probability)
        return c.coin_payout

    @property
    def x_pos(self) -> int:
        return int(self._x_max)

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass
