# Understanding Neurocognitive Mechanisms of Gaming Addiction: Pathways to Responsible Play

B.Tech project, Department of Electrical Engineering, IIT Delhi.
Prakeet Reddy and Atiksh Agarwal. Supervisor: Prof. Tapan Kumar Gandhi.

Some games are built in ways that make people keep playing longer than they meant to.
This project asks two questions:

1. **Which design features make a game compulsive?** We answer this with reinforcement
   learning (RL) agents. An RL agent learns from reward the way the brain's dopamine
   system is thought to: it repeats what paid off more than it expected. So we use agents
   as a measuring tool. We change one design feature at a time, let the agent adapt, and
   measure how its behaviour changes.
2. **How can a game keep play healthy without spoiling it?** We build a system that spots
   the behavioural signs of harmful play and steps in gently, instead of a fixed timer that
   cuts everyone off at the same point.

All the code is in Python and PyTorch. The RL algorithms are written from scratch, with no
RL library.

## The final report and presentation

| File | What it is |
|---|---|
| [`docs/btp_report/btp_report.pdf`](docs/btp_report/btp_report.pdf) | Final report, IIT Delhi thesis format (33 pages) |
| [`docs/btp_report/btp_report_ieee.pdf`](docs/btp_report/btp_report_ieee.pdf) | The same report in IEEE conference format (11 pages) |
| [`docs/BTP_final.pptx`](docs/BTP_final.pptx) | Final presentation (17 slides) |
| [`docs/BTP_progress_15.pptx`](docs/BTP_progress_15.pptx) | Mid-term presentation (15 slides) |
| [`docs/report.pdf`](docs/report.pdf) | Flappy Bird report (13 pages) |
| [`docs/hcr_report.pdf`](docs/hcr_report.pdf) | Hill Climb Racing report (4 pages) |
| [`docs/mario_report.pdf`](docs/mario_report.pdf) | Super Mario Bros report (14 pages) |
| [`docs/concept_safe_limits.md`](docs/concept_safe_limits.md) | The idea behind the safe-limit system |
| [`docs/flappy_bird_replication_notes.md`](docs/flappy_bird_replication_notes.md) | Detailed notes from the Flappy Bird replication |

## What we did

### Part 1: agents as a measuring tool (up to the mid-term)

**One trainer for every game.** PPO, A2C, behavioural cloning (BC), GAIL and a curiosity
module (ICM) all share one training loop and one small actor-critic network
([`src/flappy/algos.py`](src/flappy/algos.py), [`src/flappy/trainer.py`](src/flappy/trainer.py)).
The loop only needs the game's observation size and number of actions, so the same code
trains Flappy Bird (8 inputs, 2 actions) and Super Mario Bros (12 inputs, 7 actions).

**Flappy Bird: replicating a published study.** We rebuilt the setup of Gharbi, Elaachak and
Fennan (JATIT 102(15), 2024) and found three problems in it:

- Its PPO clip range of 0.7 makes training collapse 3 times per run, ending near zero. With
  the usual 0.2 it learns steadily. The paper picks settings by peak reward, and a peak
  cannot show a collapse.
- Its similarity scores look high (65 to 98), but they barely change between matched and
  mismatched players once you compare them with a random baseline.
- A cloned agent plays better than the player it copies (26 to 36 pipes against about 22),
  because cloning keeps the strategy and averages away the mistimed taps.

With each method at the paper's own settings and 500k training steps, PPO with a BC loss
scored 156 pipes, GAIL 112, PPO alone 8 and A2C 0.

**Hill Climb Racing: a control game.** Three driving styles can be told apart 97.2% of the
time from eleven behavioural features (chance is 33%). We also found two design settings
that did nothing at all: one was blocked by a chain of bugs, and the other had a default
value of zero. No error message had shown either.

**Super Mario Bros: does a safety net make players take more risk?** We read the game's
memory (NES RAM) every frame to get Mario's and the enemies' positions, which the game does
not normally report. One trained agent was then tested with its power-up locked to small
(one hit kills) or super (one hit only shrinks). At the same place in the level, super Mario
went 5.2 px closer to enemies (t = -4.95) and had about three times as many near misses
(4.0% of frames against 11.7%). Every level also has a "difficulty wall" where 67 to 100% of
deaths happen.

**A real player.** We compared our agents with a human from the Pinto Super Mario Bros
dataset. The agents press jump 3 to 4 times a second, the human less than once, so a
reward-maximising agent is not yet a stand-in for a person.

### Part 2: pathways to responsible play (after the mid-term)

**Signs of harmful play that work in any game.** The engine reads only a simple log of
attempts (start, fail, finish, score) and computes six markers
([`src/harm/markers.py`](src/harm/markers.py)):

- impulsive restarts: starting again almost instantly after dying;
- chasing: restarting at once after nearly beating your best;
- persistence: playing on long after your last new best;
- escalation: daily playtime growing over the weeks;
- rapid returns: coming back within 30 minutes of stopping;
- late-night play: the share of playtime between 10 pm and 6 am.

It calibrates itself to each new game, for example by learning how long a normal restart
takes there.

**Synthetic players.** Real player data was not available, so we built synthetic players
whose gameplay comes from real agent runs and whose decision to keep playing is modelled
([`src/harm/players.py`](src/harm/players.py)). The labelled set has 180 players across six
personas and 237,770 lives ([`results/datasets/mario_personas`](results/datasets/mario_personas)).

**The safe-limit system.** A forecaster predicts each player's chance of going past their
limit, and a controller steps in gradually instead of cutting play off
([`src/harm/models.py`](src/harm/models.py), [`src/harm/control.py`](src/harm/control.py)).
It first adds a short wait before the next life or makes surprise rewards rarer, then offers
a break, and only at the limit stops play, at the end of the current life. In a simulation
of 200 players over 28 days:

- every player stayed within their limit;
- there were 53% fewer hard stops than with a timer (38 to 58% across seven simulated worlds);
- for at-risk players, hard stops fell from 32.8 to 11.0 per 100 sessions;
- if players' habits are modelled differently, this advantage disappears, so the result
  depends on how players are assumed to behave.

**Detection.** Using all six markers, 22 to 63% of "at risk" flags were correct when 3% of
players are at risk, against 14 to 26% from playtime alone. On games the engine had never
seen, false alarms stayed under 6%.

**Digital twins.** For each player we clone their play with BC and fit a personal model of
their decisions. Personal data cut the error in predicting a player's long-session risk by
about a third (0.154 to 0.105). Restrictions chosen from each player's twin kept 61% of
players within target, against 39% for one mild rule for everyone, at about the same
enjoyment.

**Limits.** No brain activity was measured. The synthetic players' decisions are modelled,
not observed, and the reports say which claims this limits.

## Repository layout

| Folder | Contents |
|---|---|
| `src/flappy` | Flappy Bird game, the shared trainer and algorithms, demonstrations, engagement and similarity metrics |
| `src/hcr` | Hill Climb Racing game, scripted drivers and style features |
| `src/mario` | Super Mario Bros wrapper (RAM reading), director, options, personalities, play-style analyst |
| `src/harm` | Harm markers, synthetic players, risk forecaster and the safe-limit controller |
| `scripts` | One script per experiment; the first lines of each say how to run it |
| `configs` | Training settings, including the paper's Tables 1 to 4 |
| `docs` | Reports (with LaTeX source), decks and the scripts that generate them |
| `results/tables` | The numbers behind every table: one JSON or CSV file per experiment |
| `results/runs` | Trained agents (`policy.pt`) with their settings and training curves |
| `results/demos` | Demonstrations the imitation methods learn from |
| `results/datasets` | The synthetic persona dataset and the twin pipeline's outputs |
| `results/logs` | Console logs of the long runs |

## Setup

No GPU is needed: the networks are small, and a 400k-step run takes a few minutes on a
laptop CPU. Installing PyTorch from the CPU index keeps the download small.

```powershell
python -m venv venv
```

```powershell
.\venv\Scripts\pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

Super Mario Bros also needs the emulator packages:

```powershell
.\venv\Scripts\pip install gym-super-mario-bros nes-py
```

On macOS or Linux, use `venv/bin/pip` instead. Run every command from the repository root
with the venv active.

## Reproducing the main results

```bash
# Flappy Bird: train one agent (any block of any config)
python scripts/train.py --config configs/bc_ppo.yaml --brain bc_ppo --demo results/demos/demo_1_mid.npz

# Flappy Bird: the clip-range check
python scripts/_eps_check.py

# Hill Climb Racing: can driving styles be told apart?
python scripts/hcr_separability.py --runs 8

# Super Mario Bros: does a power-up make the agent take more risk?
python scripts/mario_risk.py --train-steps 200000 --episodes 20

# Synthetic personas, the safe-limit study, the markers on other games, the twins
python scripts/synthesize_mario_personas.py --per-persona 30 --days 28
python scripts/safe_limit_study.py --worlds 6
python scripts/marker_transfer.py
python scripts/twin_pipeline.py
```

Add `--max-steps` to `train.py` for a quick test run. The Pinto comparison
(`scripts/pinto_human.py`, `scripts/pinto_compare.py`) needs the dataset, which is not in
this repository: download it from
[github.com/rafaelcp/smbdataset](https://github.com/rafaelcp/smbdataset) and extract it into
`data/external/pinto_smb/frames/`.

## Credits

- Gharbi, H., Elaachak, L. and Fennan, A. (2024). Replicating video game players' behavior
  through deep reinforcement learning algorithms. *Journal of Theoretical and Applied
  Information Technology*, 102(15), 5734 to 5749.
- Pinto, R. C. Super Mario Bros gameplay dataset,
  [github.com/rafaelcp/smbdataset](https://github.com/rafaelcp/smbdataset), CC-BY-4.0.
  Only the summaries we derived from it are included here.
- Super Mario Bros runs through
  [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros) and
  [nes-py](https://github.com/Kautenja/nes-py).
