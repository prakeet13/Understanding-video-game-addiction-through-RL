# Final presentation script (20 minutes)
**Understanding Neurocognitive Mechanisms of Gaming Addiction: Pathways to Responsible Play** · 19 slides

Target: **about 19 minutes of speech, 1 minute of slack**, at a normal pace
(about 140 words a minute). Times are per slide, with the running total in
brackets.

- **Prakeet** presents slides 1 to 8 (the mechanisms, the games, the real player).
- **Atiksh** presents slides 9 to 19 (pathways to responsible play, results, conclusion).
- Lines marked **[CUT IF LONG]** can be dropped without breaking the story.
- Lines marked **→** are the sentence to land before moving to the next slide.

---

## Slide 1 · Title · Prakeet · 40s [0:40]

Good morning. Our project is titled *Understanding Neurocognitive Mechanisms of
Gaming Addiction: Pathways to Responsible Play.*

It has two halves. First, we use AI agents to understand what in a game's
design pulls players in. Second, we use what we learn to keep players within
safe limits, gently, without simply cutting them off.

We worked on three games: Flappy Bird, Hill Climb Racing and Super Mario Bros.

→ *I am Prakeet, this is Atiksh. I will cover the mechanisms and the games, and
Atiksh will cover the pathway to responsible play and our results.*

---

## Slide 2 · Problem statement · Prakeet · 75s [1:55]

Our problem statement asks two questions. How does gaming addiction work in the
brain? And what pathways lead players back to responsible play?

On the first: games act on the same reward-learning system as gambling. A
classic brain-imaging study showed that simply playing a video game releases
dopamine in the striatum, the core of the brain's reward circuit. For most
players that is harmless fun. For a few per cent, it becomes play they cannot
control.

The difficulty is testing it. You cannot ethically expose people, and certainly
not minors, to a game feature you suspect is harmful, just to measure the harm.

So we set four objectives. Model the mechanism. Measure its signatures in the
game's own data. Attribute those signatures to specific design features. And
build a pathway to responsible play.

→ *The first objective is the key idea of the project, so let me explain it.*

---

## Slide 3 · Four mechanisms · Prakeet · 90s [3:25]

Neuroscience describes four mechanisms behind gaming addiction. This table shows
each one, what happens in the brain, and where it shows up in our work.

**Reward learning.** Dopamine neurons fire when a reward is better than
expected. This is called a reward prediction error. Reinforcement-learning
agents learn by exactly the same error signal. That is why we can use them as a
computational model of this mechanism.

**Random rewards and near misses.** Rewards that come at unpredictable times,
like slot machines or loot boxes, keep behaviour going. And near misses, which
are actually losses, light up the brain's winning circuits. In our games, these
are the bonus jackpots and dying just short of your best.

**Impulsivity.** Weaker impulse control is central to modern models of internet
addiction. In a game, its simplest sign is restarting instantly after failing.

**Habit and compulsion.** With repetition, behaviour shifts from choice to
habit. In play data, that looks like sessions growing over days and players
coming back quickly.

The last column is the pathway: for each mechanism, the lever that works
against it.

→ *One honest point up front: we model these mechanisms; we did not image
anyone's brain.*

---

## Slide 4 · From telemetry to a personal restriction · Prakeet · 75s [4:40]

This is the pipeline the whole project builds towards. Four steps.

Telemetry: what the game already logs about each player. A twin: a copy of the
player, made of a cloned bot that plays like them and a model of when they keep
going. A sweep: the twin plays every version of the game, so we can see what
drives this particular player. And finally, a restriction: the mildest change
that keeps them within a safe limit.

This is not a fantasy. The industry already does the first three steps, to keep
players playing. Electronic Arts has published matchmaking tuned to each
player's chance of quitting, and difficulty tuned to maximise engagement. Subway
Surfers' gameplay data feeds a Google Play feature that, by their own account,
raised time in game by 45 per cent.

→ *Our contribution is the last step: the same machinery, pointed the other way.*

---

## Slide 5 · What the three games established · Prakeet · 75s [5:55]

This is a short recap of the first half, which you saw at the mid-term.

On Flappy Bird, we replicated a published paper and found three problems it
could not see: an unstable training setting, similarity scores with no floor,
and a cloned agent that plays better than the person it copies.

We also learned which design levers matter. Gap size and the size of random
payouts move behaviour most, but only when the agent re-learns each version of
the game, like a real returning player would.

Hill Climb Racing showed that play styles can be told apart at 97.2 per cent
with the right features. So the Flappy Bird failure was the measure, not the
game.

And on Super Mario, we read everything straight from the game's memory: enemy
positions, power-up state, the ground itself.

→ *The lesson that runs through everything: a number has to beat a random floor
before we believe it.*

---

## Slide 6 · A buffered Mario takes more risk · Prakeet · 70s [7:05]

This is our main design result, and it connects directly to risk-taking.

When Mario has a power-up, one hit only makes him small instead of killing him.
It is a safety net. We ran the same agent with the safety net on and off.

At the same point in the level, the protected Mario goes 5.2 pixels closer to
the nearest enemy. The t-value of minus 4.95 means this is very unlikely to be
chance. And he spends nearly three times as long in near misses.

Two independent checks agree. A shield we added to Flappy Bird gave the same
direction. And an automatic "director", which was never told about this
experiment, chose removing the power-up as its strongest way to make the game
hard.

**[CUT IF LONG]** Two corrections: speed actually goes down, so the buffer buys
closeness, not speed. And fire Mario is excluded, because he shoots enemies
instead of dodging them.

→ *The agent feels no fear, so this is arithmetic. What it shows is that the
mechanic itself creates the pull toward danger.*

---

## Slide 7 · Our agents against a real human player · Prakeet · 70s [8:15]

We then asked: how close are our agents to a real person? We used a public
dataset of one expert player: 280 attempts on the original NES game, with every
frame and button press saved. We measured the human with exactly the same
rules as our agents.

The difference is large. On the three levels both played, the human cleared all
13 attempts. Not one of our 108 agent lives reached the flag.

They also play differently. Our agents rush and tap jump three to four times a
second. The human moves steadily, jumps less than once a second, holds the run
button almost all the time, and keeps clear of enemies.

→ *So our agents are novices. Design results from them describe how a game
treats a weak player.*

---

## Slide 8 · What one real player says about decisions · Prakeet · 55s [9:10]

The same data tells us about decisions, which is the part of our player model
we had to assume.

After a death, this player tried the same level again 81 per cent of the time.
Dying close to their best made no difference, 81 against 80 per cent, so no
sign of chasing in this player.

But the time to restart was a surprise: a median of 42 seconds, where our model
assumed 3 to 7. Part of that is the game's own restart animation, but it tells
us the timing must be measured with real players, not guessed.

→ *With that, Atiksh will take you through the pathway to responsible play.*

---

## Slide 9 · A regulator's limit, enforced gently · Atiksh · 60s [10:10]

Thank you. The second half turns the mechanisms into a pathway to responsible
play.

A regulator decides what the limit is. In our tests, 30 minutes a session and
60 minutes a day. Our system decides how to keep each player under it.

Why not just a timer? A timer works, but it cuts players off mid-game, which
feels unfair and pushes people to find ways around it. It also cannot see warning
signs like impulsive restarts. And it treats everyone the same.

So our system follows a ladder. In the safe zone, nothing changes. When a player
is heading past the limit, it makes small changes: a short pause before
restarting, fewer bonus rewards. Near the limit, a break message. At the limit,
it stops at the next natural break, never in the middle of a life.

→ *One simple rule prevents overruns: never start a life that cannot finish
before the limit.*

---

## Slide 10 · Six markers · Atiksh · 45s [10:55]

To see the warning signs, we use six markers. Each is the behavioural sign of a
mechanism from slide 3.

Impulsive restarts show impulsivity. Chasing shows the pull of near misses.
Persistence without progress shows compulsion. Escalation, rapid return and
late-night play show growing habit and lost control.

All six come from three things any game already logs: when an attempt started,
when it ended, and the score. Nothing game-specific.

→ *Gambling regulators already watch for signs like these; what is new is
learning the thresholds from each game's own players.*

---

## Slide 11 · Players with known answers · Atiksh · 50s [11:45]

To test the system, we need players whose true answers we know. So we built
synthetic players. Their gameplay is real: every life is a run our agents played
in the actual game. Their decisions, whether to play again and how fast, are
modelled.

We made six personas. Two are at risk: a near-miss chaser and a jackpot chaser.
Two are deliberately the healthy look-alikes that detectors confuse with them:
heavy but healthy players like the speedrunner.

From the telemetry alone, a simple classifier recovers each player's persona 83
per cent of the time, against 17 per cent by chance.

→ *180 players, 28 days each, and every row carries the hidden truth we check
against.*

---

## Slide 12 · Half the hard stops of a timer · Atiksh · 70s [12:55]

Here is the main result: 200 protected players, 28 simulated days.

With no limit, players broke it on about one day in nine. Every limiting
policy kept everyone within the limit. The difference is how.

The timer cut players off mid-life in about 11 of every 100 sessions. One set
of rules for everyone cut that to 7, but changed every single life. Our system
needed 5.2 hard stops, 53 per cent fewer than the timer, and changed only 40
per cent of lives, each time because the forecast said that player needed it.

For at-risk players, hard stops fell from 32.8 to 11 per 100 sessions.

The cost is honest: players stop a little earlier, so enjoyment per day is 87
per cent of the timer's. But enjoyment per minute played is almost the same, 96
per cent.

**[CUT IF LONG]** The regulator's risk level trades the two: a looser setting
changes fewer lives but stops more players; a stricter one the opposite.

→ *But every number in this simulation rests on our guesses, so we tested the
guesses.*

---

## Slide 13 · Robustness · Atiksh · 55s [13:50]

We redrew every parameter of our player model at random, six times. In all
seven worlds, every player stayed within the limit, and our system needed 38 to
58 per cent fewer hard stops than the timer.

Then we tried something harsher: players who follow a completely different
model, where the urge comes from habit, not from events in the game. There, the
advantage almost disappeared: 15.3 against 16.3 hard stops.

→ *That is the honest reading: the system only helps when what it adjusts
really drives the player, and that is exactly what real player data must test.*

---

## Slide 14 · Finding at-risk players · Atiksh · 60s [14:50]

The markers also feed a detector that flags players who may be at risk.

Using all six markers, between 22 and 63 per cent of its flags were right at a
realistic 3 per cent prevalence, against 14 to 26 per cent from playtime alone.
We report it this way because, with a rare condition, even a good detector
raises many false alarms.

We also found that protection hides the signs: a protected player looks
healthier, so a weekly detector kept switching them on and off. Sticky flags
fixed that.

Finally, the table: we trained the detector on two games and tested it on the
third, which it had never seen. When the engine learns each game by itself from
unlabelled players, false alarms stay below 6 per cent, as good as training on
that game directly.

→ *No game has to be described to it: it even worked out each game's dead time
between attempts from timestamps alone.*

---

## Slide 15 · The twin · Atiksh · 70s [16:00]

Now the full pipeline from slide 4, run end to end on 18 synthetic players. The
pipeline sees only each player's telemetry file, never their hidden settings.

From the frames we train a gameplay twin by behavioural cloning. From the
session log we fit a decision twin. Then the twin plays all 54 versions of the
game.

Three results. The clones play like their players: the distance between a
clone's button pattern and its player is 0.04, no more than between two halves
of the player's own play. Personal data predicts each player's risk about a
third better than a model of the average player. And using the clone instead of
the real gameplay costs almost nothing.

**[CUT IF LONG]** What personal data does not change is the ranking of the 54
versions, because level and power-up affect everyone alike. It tells us how much
risk, not which setting.

→ *The question that matters: does it lead to better restrictions?*

---

## Slide 16 · The mildest restriction that works · Atiksh · 70s [17:10]

Restrictions could only change two things: the pause before restarting and the
bonus rewards. Making the game harder to end play was ruled out.

The twin's personal restrictions kept 61 per cent of players within target, at
85 per cent of normal enjoyment. One mild rule for everyone managed only 39 per
cent. A strict rule for everyone reached 72 per cent, but cut enjoyment to 57
per cent and changed every player's game. And the twin left the game almost
untouched for players who did not need help.

It is not perfect. The best possible choice reaches 78 per cent; the twin
under-estimated some players' risk. And for some players, no gentle change is
enough, so the time limit itself does the work.

→ *Better than one rule for everyone, short of the best possible: that is the
honest result.*

---

## Slide 17 · What we can claim · Atiksh · 50s [18:00]

So what can we claim? A measuring method that works, with every number checked
against a floor and a ceiling. Design effects, measured. And a safe-limit system
that works where the answer is known.

What we cannot claim yet: that we measured the brain, because we did not. That
our player model is right, because we wrote it, and one real expert already
contradicts our restart timing. Or that a playtime limit reduces harm, which is
the regulator's choice.

→ *The next step is a small pilot, about 15 adults over three sessions each,
recording the one thing no dataset has: when people choose to play again, and
how fast.*

---

## Slide 18 · Key contributions · Atiksh · 40s [18:40]

To sum up, six contributions. We linked the neurocognitive mechanisms to
telemetry. We replicated a published paper and found what it could not see. We
measured how design acts on reward and risk. We checked our agents against a
real player. We built a pathway to responsible play. And we ran the full
pipeline, from a player's data to a personal restriction.

→ *Everything is written up in the report, and every number is reproducible
from our scripts.*

---

## Slide 19 · Thank you · Atiksh · 15s [18:55]

Games act on the brain's reward-learning system. Our work shows that the same
tools that hold players there can also guide them to responsible play.

Thank you. We are happy to take questions.

---

# Questions and answers

## On the neurocognitive framing

**Q. Your title says "neurocognitive", but you measured no brains. How is this
neurocognitive?**
We study the mechanisms computationally and through their behavioural signs. The
mechanisms themselves come from published neuroscience: dopamine and reward
prediction error, near misses, impulsivity, habit. Our agents use the same
learning rule, and our markers are the behaviours those mechanisms produce. We
say clearly in the report that we did no imaging; linking our markers to EEG
during play is the natural next study.

**Q. Why should an RL agent tell us anything about a human brain?**
Because reinforcement learning was built on the same principle that dopamine
neurons were later found to signal: learning from the gap between expected and
received reward. So an agent shows how a game's reward structure shapes
learning. It does not show feelings or craving, and we never claim it does.

**Q. How do you know these factors are addictive?**
We do not claim to have discovered new addictive factors. The candidates (random
rewards, near misses, instant restarts) come from established research. Our
contribution is measuring how strongly each acts, per game and per player, and
acting on it gently.

## On method

**Q. Your synthetic players have weak spots you wrote yourselves. Isn't that
circular?**
For the claims about real people, yes, which is why we do not make them. The
synthetic players test whether the *method* can find a weak spot when one
exists; that needs a known answer. We also tested a deliberately different
player model, and the advantage mostly vanished, which shows exactly where the
results depend on our assumptions.

**Q. The clone's held-out accuracy is only about 20 to 34 per cent. Isn't the
clone bad?**
That accuracy is on predicting the exact button each frame, and the players
themselves are partly random, so even a perfect copy cannot predict every press.
We judge the clone by how it plays: its button pattern is as close to the
player as the player is to themselves, and its death rate matches.

**Q. Why compare with only one real player?**
It is the only public dataset with every frame, button and memory snapshot of
real Super Mario play. One expert proves the comparison works and already
corrected two assumptions; it cannot represent all players, and we say so.

**Q. What is the 42-second gap?**
The time from the last recorded frame of a death to the first frame of the next
attempt. It includes the game's own death and restart sequence and possibly the
recording tool, so it is an upper bound on decision time. Either way, it is far
from the 3 to 7 seconds our model assumed.

## On results

**Q. Why not just use a timer?**
A timer has perfect compliance, and so does our system. The difference is how:
ours needed 53 per cent fewer hard stops, changed the game only for players who
needed it, and can see warning signs a clock cannot.

**Q. Why did the advantage disappear under the habit model?**
Our levers act on the urge that comes from in-game events. If a player's urge
comes from habit instead, a cooldown or fewer rewards barely matter, and only
the time limit works. That is a real limitation, and it is why real data comes
next.

**Q. Only 22 to 63 per cent of flags are right. Is that useful?**
With a condition that affects about 3 per cent of players, every detector has
this problem. Ours is up to about three times better than using playtime alone. A
flag should lead to a review or a mild protection, never to a heavy penalty.

**Q. The twin reached 61 per cent when the best is 78. Why the gap?**
It under-estimated the risk of some players who needed help, so it left their
game unchanged. More personal data per player, or more varied A/B tests, should
narrow the gap; those players are still protected by the time limit.

## On ethics and practice

**Q. Isn't adjusting a game without telling players manipulative?**
Whether players are told is a policy choice, and we leave it open on purpose.
The system works either way. The same machinery is already used to keep players
playing; we use it to protect them.

**Q. How would a company use this?**
It plugs into telemetry games already collect, the same kind of data EA and
SYBO use for engagement. The marker engine needs no game-specific code, and it
learns a new game from about 20 unlabelled players.

**Q. What is the single most important next step?**
The pilot with real players, to measure when people choose to play again and
how fast. That one measurement would turn our player model from an assumption
into data.
