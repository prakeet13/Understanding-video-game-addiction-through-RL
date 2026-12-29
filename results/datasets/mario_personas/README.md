# Synthetic Super Mario player personas

180 synthetic players across six personas, each playing Super Mario Bros 1-1 for
28 simulated days: **237,770 lives in 4,111 sessions**, with full ground truth.

Regenerate with:

```
python scripts/synthesize_mario_personas.py --per-persona 30 --days 28 --seed 2026
```

## What is real and what is modelled

| layer | source | real? |
|---|---|---|
| each life: distance, death, duration, near misses, coin opportunities | trained agents playing the actual NES ROM (`results/tables/mario_run_library.json`) | **yes** |
| play style and skill | three trained policies (standard, cautious, collector) × two skill levels (as trained, 20% random actions) | **yes**, as agent behaviour |
| whether to play another life, how fast, when to come back, how habit builds | the decision model in `src/harm/players.py` | **no, modelled** |
| persona labels, at-risk labels | assigned by construction | **no** |

Use this to test pipelines: the marker engine, the at-risk detector, the safe-limit
controller. It is **not** evidence about real players. Any method trained on it can at
best recover what the decision model encodes.

## The personas

| persona | kind | play style | motivation | in one line |
|---|---|---|---|---|
| speedrunner | enthusiast | standard, skilled | competence | plays a lot and restarts instantly, to beat a best. Healthy; the classic false positive |
| completionist | enthusiast | collector, skilled | competence + bonus | collects everything, heavy but healthy |
| cautious casual | casual | cautious | competence, some frustration | short careful sessions |
| frustrated novice | casual | standard, low skill | frustration | dies early, quits after early deaths |
| near-miss chaser | **at-risk** | standard | near misses, near-best deaths | restarts instantly after almost making it, plays late, escalates |
| jackpot chaser | **at-risk** | collector | variable-ratio bonus | driven by the coin bonus, plays most of all |

Each player's motivation blends their persona's mixture (80%) with a random one (20%),
so players within a persona vary.

## What the personas do (means per player)

| persona | days played | min/day | min/session | lives/session | impulsive | chasing | late night | progress | new best |
|---|---|---|---|---|---|---|---|---|---|
| speedrunner | 73% | 17.8 | 14.4 | 61.7 | 0.59 | 0.70 | 2% | 0.41 | 6% |
| completionist | 69% | 27.8 | 21.6 | 40.6 | 0.68 | 0.78 | 3% | 0.24 | 8% |
| cautious casual | 45% | 14.6 | 13.0 | 35.1 | 0.45 | 0.59 | 3% | 0.34 | 10% |
| frustrated novice | 46% | 9.5 | 8.5 | 31.8 | 0.52 | 0.80 | 1% | 0.36 | 10% |
| near-miss chaser | 76% | 28.4 | 20.6 | 90.3 | 0.81 | 1.00 | 20% | 0.39 | 4% |
| jackpot chaser | 79% | 36.6 | 27.6 | 59.1 | 0.82 | 0.96 | 21% | 0.23 | 6% |

From observables alone, a leave-one-out nearest-centroid classifier recovers the
persona **83%** of the time (chance 17%). The confusions are the sensible ones:
jackpot chaser and completionist share the collector agent, and cautious casual and
frustrated novice are both light players.

## Files

**attempts.csv**: one row per life (the game-agnostic attempt log).

| column | meaning |
|---|---|
| `player_id`, `persona`, `day`, `session`, `attempt` | identifiers; `attempt` counts from 0 within a session |
| `t_start_h`, `t_end_h` | hours since 00:00 on day 0 |
| `clock_hour` | time of day the life started, 0 to 24 |
| `duration_s` | length of the life |
| `outcome` | `fail` (death), `complete` (flag), `timeout` (agent stalled until the step limit) |
| `x`, `progress` | distance reached; as a fraction of the level |
| `personal_best`, `died_near_best` | new best this session; died at 85%+ of the session's best |
| `early_death_streak` | consecutive deaths before 20% of the level |
| `near_miss` | near-miss frames, scaled to the game (1 = the 75th percentile) |
| `opportunities`, `jackpots`, `jackpot_rate` | progress events, bonuses paid, bonus rate in force |
| `restart_delay_s`, `break_prompt` | levers in force (always 0 and 0 here: stock game) |
| `continued`, `restart_latency_s` | took another life; seconds from being allowed to restarting |
| `session_end` | on the last life of a session: `quit` or `max` |
| `gt_healthy_pull`, `gt_compulsive_pull`, `gt_p_continue` | **ground truth**: the two halves of the urge to continue, and the resulting probability. Never available for real players |

**sessions.csv**: per session, with markers from the marker engine: minutes, lives,
best distance, impulsive restarts out of restarts, near-best deaths and how many were
chased, persistence (share of the session after the last personal best).

**days.csv**: per player-day played: minutes, sessions, lives, ground-truth totals.

**players.csv**: every hidden parameter of every player's decision model, plus
`persona`, `kind`, `play_style`, `skill_label`.

**personas.json**: the definitions. **summary.json**: the tables above and the
confusion matrix.

```python
import pandas as pd
a = pd.read_csv("results/datasets/mario_personas/attempts.csv")
a.groupby("persona")["restart_latency_s"].median()
```

## Limitations

- Decisions are modelled, not observed. The at-risk personas differ from the others
  because the model says they do.
- One level (1-1), small Mario, and only three agent play styles. The speedrunner and
  hunter agents from earlier work collapsed onto the standard policy, so a
  "speedrunner" here plays like the standard agent; what makes them a speedrunner is
  how they decide, not how they move.
- Agent deaths are not human deaths. The standard agent dies on nearly every life;
  the collector agent often stalls until the step limit.
- Adults' decision patterns only, by assumption; nothing here speaks to minors.

## Real data that could calibrate it

| dataset | what it has | what it could calibrate |
|---|---|---|
| Pinto SMB dataset (GitHub `rafaelcp/smbdataset`, CC-BY-4.0, 889 MB) | 1 human, 280 level attempts on the NES ROM, every frame with input, RAM snapshot and a timestamp | human death positions and progress vs the agents; gaps between attempts for one player |
| Toadstool (Simula) | 10 participants playing Super Mario Bros, video and wearable sensors | arousal around deaths and near misses |
| Platformer Experience Dataset | 58 players of a Mario clone, logs and self-reported frustration and engagement | whether the in-game markers track reported frustration |
| Super Mario Maker 2 (`TheGreatRambler/mm2_level`, `mm2_ninji`, CC-BY-NC-SA-4.0) | attempts and clears for 26.6M levels; 3M speedrun replays with position traces | population retry behaviour: attempts per clear against difficulty |
| AGAIN | 122 participants, nine games including three platformers, telemetry with continuous arousal | arousal response to in-game events |

None of them records the decision this dataset most needs: whether a player chose to
play again, and how fast. That still needs the pilot with the project's recorder.
