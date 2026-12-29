# Flappy Bird replication notes

These are the detailed notes from the first part of the project, the Flappy Bird
replication. They were the repository's README before it was rewritten to cover the
whole B.Tech project. Paths and commands are relative to the repository root.

A working replication of

> Hafsa Gharbi, Lotfi Elaachak, Abdelhadi Fennan.
> *Replicating Video Game Players' Behavior Through Deep Reinforcement Learning Algorithms.*
> Journal of Theoretical and Applied Information Technology, **102**(15), 15 Aug 2024, pp. 5734–5749.

plus one extension: once you have an agent that plays like a human, you can use
it as an **instrument** — sweep the game's design levers and measure which ones
amplify the structural mechanisms behind compulsive play.

The paper trains in Unity ML-Agents. This is a dependency-light Python port that
keeps the paper's interface shape (8-D vector observation, one discrete action)
and its hyper-parameter vocabulary, so Tables 1–4 of the paper drop into
`configs/` unchanged.

---

## What is replicated

| Paper | Here |
|---|---|
| Flappy Bird env, vector obs, 1 action (Sec. 4.1.1) | `src/flappy/env.py` |
| PPO training, six brains (Table 1) | `configs/ppo.yaml` |
| A2C training, five brains (Table 2) | `configs/a2c.yaml` |
| BC + PPO (Table 3, sweeps in Tables 5–9) | `configs/bc_ppo.yaml` |
| GAIL + PPO (Table 4, sweeps in Tables 10–12) | `configs/gail_ppo.yaml` |
| Human demos: Demo_1 / Demo_2, three play styles (Sec. 5.3) | `src/flappy/demos.py` |
| Ten similarity measures (Sec. 3.2) | `src/flappy/similarity.py` |
| Action-vector comparison (Table 13) | `scripts/evaluate.py` |
| State-vector comparison (Table 14) | `scripts/evaluate.py` |

## What is new

| Addition | Where |
|---|---|
| Configurable design levers on the game | `src/flappy/config.py` |
| Behavioural engagement metrics + addictiveness index | `src/flappy/engagement.py` |
| One-lever-at-a-time sweep and effect attribution | `src/flappy/compare.py`, `scripts/probe.py` |
| Metric-reliability test: which similarity metrics actually discriminate | `src/flappy/compare.py` |

---

## Install

Nothing here needs a GPU — the networks are two-layer MLPs, and a 400k-step run
takes about four minutes on a laptop CPU. Installing from the CPU index keeps
torch to a ~200 MB wheel instead of ~2.5 GB.

Windows PowerShell — note that `&&` is not a statement separator in PowerShell
5.1, so these are two commands:

```powershell
python -m venv venv
```

```powershell
.\venv\Scripts\pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

bash / zsh:

```bash
python -m venv venv && ./venv/bin/pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

Then activate it (`.\venv\Scripts\Activate.ps1` on Windows, `source venv/bin/activate`
elsewhere) so plain `python` picks up the right interpreter. Every command below
assumes an activated venv and the repository root as the working directory.

## Run

```bash
# 1. demonstrations -- record yourself, or synthesise the three play styles
python scripts/record_demo.py --human --episodes 5 --label demo_1
python scripts/record_demo.py --scripted --episodes 25

# 2. train a brain (any block of any config)
python scripts/train.py --config configs/ppo.yaml  --brain brain_4
python scripts/train.py --config configs/a2c.yaml  --brain brain_2
python scripts/train.py --config configs/bc_ppo.yaml --brain bc_ppo --demo results/demos/demo_1_mid.npz
python scripts/train.py --config configs/gail_ppo.yaml --brain gail_ppo --demo results/demos/demo_1_mid.npz

# 3. the paper's comparison tables
python scripts/evaluate.py --runs results/runs/ppo-brain_4 results/runs/bc_ppo-bc_ppo \
                           --demos results/demos/demo_1_mid.npz results/demos/demo_2_mid.npz

# 4. the addictive-feature probe
python scripts/probe.py --agent scripted --episodes 60          # seconds
python scripts/probe.py --agent trained --train-steps 150000    # hours

# 5. see it play
python scripts/watch.py --run results/runs/ppo-brain_4
```

Add `--max-steps` to `train.py` to smoke-test a config before committing it to
its full budget.

## Outputs

Everything lands in `results/`:

```
results/demos/*.npz              obs / actions / rewards / episode boundaries
results/runs/<name>/policy.pt    the brain
results/runs/<name>/history.json training curve
results/runs/<name>/summary.json highest_avg_reward, best_score, ...
results/tables/table13_action_vectors.csv
results/tables/table14_state_vectors.csv
results/tables/metric_reliability.csv
results/tables/lever_sweep.csv
results/tables/lever_attribution.csv
```

---

## Notes from the replication

Three things worth knowing before reading any results out of this repo.

**The paper's `epsilon: 0.7` is unusual, and it matters for how results are
reported.** Brains 2–6 of Table 1 use a PPO clip range of 0.7, against a normal
range of 0.1–0.3. A clip that wide removes the trust region almost entirely.
Two seeds of brain_4 at 400k steps, everything else held fixed
(`scripts/_eps_check.py`):

| epsilon | seed | final mean score | best score | collapses | curve (mean score / 40k steps) |
|---|---|---|---|---|---|
| 0.2 | 0 | **30.2** | 123 | **0** | 0 · 0 · 0 · 0.2 · 1.8 · 6.4 · 11.8 · 23.2 · 26.0 · 30.2 |
| 0.2 | 1 | **59.2** | 210 | **0** | 0 · 0 · 0.6 · 4.3 · 11.3 · 26.8 · 28.4 · 35.9 · 50.2 · 59.2 |
| 0.7 | 0 | 1.4 | 213 | 3 | 0.3 · 5.5 · 0 · 0.2 · 3.9 · 0 · 0.1 · 13.4 · 0 · 1.4 |
| 0.7 | 1 | 0.02 | 119 | 3 | 0.2 · 9.5 · 1.6 · 0 · 0 · 13.2 · 0 · 0 · 0 · 0 |

At 0.2 the agent learns monotonically and keeps what it learns. At 0.7 it
reaches a comparable *peak* — 213 pipes, the best single run anywhere in these
experiments — and then loses it, three times per run, ending near zero.

The reporting consequence is the interesting part. The paper's headline metric
is the **highest** reward or highest average reward (Tables 5–12). That is a
peak statistic, and a peak statistic cannot distinguish these two rows: both
epsilons look excellent by it, while only one produces an agent that can still
play at the end of training. Our runs therefore report `final_mean_score` and
`final_mean_reward` alongside the paper's `highest_avg_reward`, and any
imitation claim is evaluated on the final policy rather than the best
checkpoint.

**The similarity metrics have very little resolution.** `scripts/null_band.py`
plays several controllers through the *same* 24 pipe layouts and compares each
against the mid-lane player, so only behaviour varies:

| compared against the mid-lane player | cosine | Dice | Pearson | Euclidean |
|---|---|---|---|---|
| the same player, a different sitting | 80.17 | 89.12 | 50.24 | 0.86 |
| the same skill, high lane | 80.09 | 88.99 | 50.63 | 0.87 |
| the same skill, low lane | 81.36 | 89.25 | 51.09 | 0.86 |
| the same lane, weak player (Demo_2) | 78.20 | 88.07 | 51.93 | 0.93 |
| random taps at the same flap rate | 72.01 | 84.48 | 48.63 | 1.31 |
| never tap at all | 68.51 | 79.91 | 51.14 | 1.67 |

Read the first three rows together. A player compared with a *different play
style* scores the same as that player compared with themselves — and the
low-lane row scores higher. Under these metrics the three play styles of Sec.
5.3 are not distinguishable from run-to-run noise. Skill is faintly detectable
(78.2 against a ceiling of 80.2); style is not detectable at all.

Two further consequences. Pearson is unusable here: never tapping scores 51.14,
above the 50.24 ceiling. And the ranking inverts relative to the paper's
conclusion — Euclidean distance has by far the widest spread between the random
floor and the ceiling (1.31 vs 0.86, a 52% gap), while cosine spans 11% and Dice
5%. The paper recommends cosine, Pearson and Mahalanobis over Euclidean and DTW.
On our reimplementation the opposite holds. The formulas behind the paper's
0–100 figures are not published, so this is a discrepancy to test at full
training budget, not a refutation.

**The metrics are what fails, not the training objective.** The obvious reading
of the result below is that BC+PPO diverges from the demonstrator because
`behavioral_cloning.strength: 0.3` against a full extrinsic reward lets PPO
outgrow it. So we ran the control: `configs/bc_pure.yaml` switches the
environment reward off entirely (`strength: 0.0`) and drops the entropy bonus,
leaving the BC term as the only thing driving the policy. Those agents can do
nothing *but* copy.

They still do not measurably copy anyone:

| brain | mean score | margin over the other two styles |
|---|---|---|
| bcpure-low | 36.1 | +0.02 ± 0.56 (t = +0.07) |
| bcpure-mid | 36.2 | −0.56 ± 0.65 (t = −2.12) |
| bcpure-high | 26.3 | +0.14 ± 0.48 (t = +0.71) |

The band makes the reason plain. All three brains score almost identically
against all three reference players:

```
                vs low   vs mid  vs high   spread across brains
bcpure-low       81.10    81.40    80.27
bcpure-mid       81.12    81.44    80.38
bcpure-high      80.95    81.82    80.68
                  0.17     0.41     0.41
column means     81.06    81.55    80.44   spread across columns 1.11
```

Variation across *brains* is 0.17–0.41; variation across *reference players* is
1.11. The score is set by who you compare against, not by who the agent copied.

Two things follow. Recording real human demonstrations will not fix this, and
neither will training longer -- an agent that did nothing but clone one
demonstrator is already indistinguishable from one that cloned another. And the
likely mechanism is the game itself: only flap lanes between about 0.0 and 0.35
half-gaps survive at all, so every competent player is in the same narrow
corridor doing the same thing. Flappy Bird may simply not admit three
distinguishable play styles, which would make the paper's Sec. 5.3 comparison
underdetermined rather than wrong. Our metric definitions are reconstructions --
the paper does not publish its formulas -- but the corridor is a property of the
game and would constrain any measure computed on state trajectories.

**Cloning alone beats the demonstrator.** A side result worth knowing: with the
reward off, the pure-BC agents average 26--36 pipes against a demonstrator
averaging about 20, and one run reached 244. Behavioural cloning learns the
observation-to-action mapping and, evaluated greedily, executes it without the
demonstrator's mistimed taps -- it inherits the strategy and discards the error
rate. Any imitation claim has to account for the clone being systematically
better than the human it copied.

**At 500k steps the agents play superbly and imitate nobody.** Three BC+PPO
brains, one per play style, trained on the paper's own Table 3 config for its
full step budget:

| brain | final mean score | best score | margin over the other two styles |
|---|---|---|---|
| bc500-low | 137.1 pipes | 276 (episode cap) | −0.04 ± 0.43 (t = −0.2) |
| bc500-mid | 156.4 pipes | 276 (episode cap) | −0.43 ± 0.60 (t = −1.7) |
| bc500-high | 120.8 pipes | 276 (episode cap) | +0.18 ± 0.44 (t = +1.0) |

The margin is how much more a brain resembles *its own* demonstrator than the
best of the other two, over six fresh draws of the reference players. All three
are indistinguishable from zero, against a usable band about 8 points wide.

The reason is not that the agents are weak — it is the opposite. They clear
120–156 pipes per run and routinely hit the 10,000-frame episode cap, while the
demonstrator dies around 20. `behavioral_cloning.strength: 0.3` against a full
extrinsic reward means BC is a mild prior, not an objective: once PPO finds a
policy better than the demonstration, it leaves the demonstration behind. So
"BC with PPO" at these settings produces a strong player that has stopped
resembling the human it started from, and no similarity metric can rescue that.

Testing imitation therefore needs either a pure-BC arm with the extrinsic reward
off, a much larger `strength`, or demonstrations from a player the agent cannot
outgrow.

**One measurement trap worth knowing.** The metrics put two trajectories on a
common time base by resampling. A brain that survives 10,000 frames against a
player who dies at 700 therefore contributes one frame in fourteen, which biases
the score upward by more than the entire effect being measured — before the fix,
all three brains scored ~83 against the low-lane player regardless of what they
were trained on, purely as an artefact. `null_band.py` caps episodes at
`EPISODE_CAP` to remove it.

**High similarity scores do not by themselves show imitation.** Three brains
trained on the three different play styles — but under-trained, at 60k steps and
a mean score near 1 — still score 75–86 on cosine similarity and Dice against
the human demos, which is the same range the paper reports for its matched
pairs. The `metric_reliability` table is the check that matters: it asks whether
a metric scores a brain higher against *its own* demo than against the other
two. At that training budget, none of the ten metrics does (every separation is
≤ 0). That is a statement about our under-trained brains, not a refutation of the
paper — but it does mean the absolute score is not evidence on its own, and the
separation test has to be reported alongside it.

**The viable band of play styles is narrow.** A flap sets vertical velocity to
−9 against gravity +1, so every tap buys the same ~45 px arc, and a 100 px gap
with a 24 px bird leaves only ~38 px of slack. In practice only flap lanes
between roughly 0.0 and 0.35 half-gaps survive at all. The paper's "low / mid /
high" play styles therefore differ by about 14 px of mean height — they are real
but subtle, which is worth remembering when reading similarity scores that
purport to tell them apart.

**A fixed-skill player cannot measure reward levers.** The scripted controller's
behaviour does not depend on reward, so sweeping `death_penalty` or
`combo_bonus` against it returns exactly zero effect. That is not a null result,
it is the wrong instrument — those levers need `--agent trained`. `probe.py`
warns about this.

## Scope of the addictiveness claim

The index in `engagement.py` measures the **structure of the risk-and-reward
stream** a build produces: how often a win lands, how unpredictable it is, how
close the near-misses are, how abruptly runs end. Those are the mechanisms the
behavioural literature ties to compulsive play — but an agent has no craving and
no free time, so this is a **relative proxy for addictive potential, not a
measurement of addiction**, and it is only comparable within one sweep.
Validation against human session data is the next study, not a claim this repo
makes.
