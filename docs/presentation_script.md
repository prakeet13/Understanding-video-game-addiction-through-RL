# Presentation script — 20 minutes
**Agents as behavioural probes** · 15 slides · mid-term BTP review

Target: **18 minutes of speech, 2 minutes of slack.** Spoken at a normal pace
(about 140 words a minute). Times are per slide, cumulative in brackets.

Lines marked **[CUT IF LONG]** can be dropped without breaking the argument.
Lines marked **→** are the sentence to land before moving on.

---

## Slide 1 · Title — 45s  [0:45]

Good morning. Our project asks a question that normally needs human
playtesters: which design features of a game make it compulsive to play?

We ask it with a reinforcement-learning agent instead. The agent plays the
game, and we read the answer out of how it plays.

We have worked on three games, in this order. Flappy Bird, where we replicated
a published paper and then looked hard at what it could and could not
show. Hill Climb
Racing, which we used as a control and have now paused. And Super Mario Bros,
which is where the literature we care about actually lives, and where we will
stay until the end of term.

→ *I am Prakeet, this is Atiksh, and most of what we will show you is about
when a measurement can be trusted.*

---

## Slide 2 · Introduction and motivation — 85s  [2:10]

The normal way to answer our question is to recruit players, have them play
variants of a game, and ask them how it felt. That is slow, it is expensive,
and the labels you get back are noisy, because people are not very good at
reporting their own engagement.

An agent can play thousands of variants overnight. The catch is in the second
half of the sentence: that only helps if we can read something meaningful out
of how it plays.

So we set three objectives.

First, instrument a game. Expose its design levers one at a time, and record
per-frame telemetry that the game does not normally emit, things like how
close you came to dying on each frame.

Second, train a player. Imitation and reinforcement learning, so the agent
adapts to each build the way a returning human would, rather than meeting
every build at fixed skill.

Third, attribute the result. Score the behaviour, work out which lever moved
it, and then the question that turned out to dominate the project: establish
whether that measurement means anything at all.

One scope note, and we will come back to it. An agent has no craving. We
measure the structure of the risk-and-reward stream a build produces, which is
where the behavioural literature locates compulsion. We are not claiming to
measure addiction.

---

## Slide 3 · Approach — 70s  [3:20]

Three stages, repeated for every game.

Build: a simulator where levers like gap size, difficulty ramp, payout
schedule and loss penalty can be set one at a time, so that a change in
behaviour is attributable to a single cause.

Train: PPO and A2C written from scratch, behavioural cloning, GAIL with a
learned discriminator, and intrinsic curiosity.

Read: risk-taking, payout variance, hazard structure, and where in the level
the player dies.

The important engineering point is that this is one pipeline. The shared
trainer takes an environment factory, so Super Mario trains through the same
loop at twelve inputs and seven actions while Flappy Bird keeps running at
eight and two. All three wrappers emit the same per-step fields, so the
metrics read all three games without modification.

→ *And the line at the bottom is the honest summary of the year so far. Most
of the work is establishing when a measurement means anything, and most
candidate measurements turn out not to.*

---

## Slide 4 · Flappy Bird — 115s  [5:15]

We started by replicating this paper. It trains agents on Flappy Bird with
PPO, A2C, behavioural cloning and GAIL, then compares each agent's trajectory
against human demonstrations using ten similarity measures.

We rebuilt it, and three things came out of that.

**One, the clip range.** The paper uses a PPO clip range of 0.7, against a
conventional 0.1 to 0.3. At 0.7 the agent reaches a high peak and then
collapses, three times per run, ending near zero. It only looks good on *peak*
reward, and peak reward is the statistic the paper scores all of its
hyper-parameter sweeps on. So every value it selects was chosen by a measure
that cannot see the collapse.

**Two, the similarity scores.** The paper reports similarities between 65 and
98 and reads them as evidence of imitation. We built a null band underneath
them: we scored a policy that never taps at all, random taps, a weak player,
and the same player on a second sitting. A policy that does nothing already
scores 68. The same human playing again only reaches 81. So the usable range
is thirteen points, not a hundred, and the real gap between a matched and a
mismatched pair is 0.18 points.

**Three, imitation itself.** Our clones beat the human they copy: 26 to 36
pipes against the demonstrator's 22. Cloning inherits the strategy and throws
away the mistimed taps. So any claim that an agent imitates a player has to
account for the agent being systematically better.

**[CUT IF LONG]** At a matched 500,000-step budget, behavioural cloning plus
PPO reaches 156, GAIL 112, PPO alone 7.9, and A2C zero. The demonstration, not
the tuning, is what makes this task learnable.

---

## Slide 5 · Hill Climb Racing — 85s  [6:40]

We then moved to a second game, to tell a property of our method from a
property of Flappy Bird.

**What it settled.** Three scripted driving styles separate at 97.2 per cent
on eleven behavioural features. In Flappy Bird our three play styles never
separated at all. That told us the Flappy Bird imitation failure was mostly
the *measure*, not the objective: give the measure a game with real stylistic
room and it works.

**What it cost.** Two design levers turned out to be wired to nothing. Motor
torque, behind four stacked faults, including a property that is write-only in
the physics library so our guard silently skipped it. And fuel, where the
default preset ships a burn rate of zero, so the lever was off before anyone
touched it. Both were found because a lever produced identical output at every
setting. Neither raised an error.

**Why Mario next.** It is the most studied environment in player-experience
research, so our method can be checked against published claims instead of
only against itself. Its health buffer is the game's own mechanic rather than
one we invented. And the NES exposes its RAM, which is what per-frame hazard
measurement needs.

→ *Hill Climb is paused, not abandoned. The separability result stands.*

---

## Slide 6 · Super Mario, what we built — 85s  [8:05]

The Mario environment hands back a 240 by 256 pixel frame. Every measurement
we actually need is in RAM, so we read that instead.

A twelve-input flat observation, so we reuse the existing trainer rather than
standing up a second pixel-based pipeline.

Per-frame enemy margin, read from three RAM addresses. This one matters: the
package reports enemy *types* but not enemy *positions*, and without positions
there is no near-miss and no hazard density, which are the two instruments
that survived scoring on all three games.

Power-up pinning, at address 0x0756. This turns Mario's health buffer from
something the agent earns by skill into something we control, which is what
makes the next slide an experiment rather than an observation.

And the tile map, which gives us gap count and gap width, plus a separation of
pit deaths from enemy deaths.

→ *Reading RAM rather than pixels is what makes the rest of this talk
possible.*

---

## Slide 7 · Principal result — 135s  [10:20]

This is our main result.

There is a claim in the player-experience literature that a health buffer
makes players bolder. Small Mario dies to one hit; super Mario loses the
power-up instead. The intuition is that when the cost of a mistake drops, you
take more risk.

As far as we can tell that specific claim has no published source, so we
treated it as a hypothesis to test rather than a fact to cite.

The design is one policy, trained with the power-up left alone so it
experiences all three states, then evaluated three times with each state
pinned in RAM. So it is the same weights throughout; only the buffer changes.

Two things we had to control for. A buffered Mario survives longer and
therefore reaches later parts of the level, which have different hazards, so
every comparison is binned by position and only bins populated under both
conditions count. And in our earlier Flappy Bird version of this experiment,
"unbuffered" meant "just spent a shield", which selected for having recently
crashed, and produced an effect with the wrong sign until we fixed it. Pinning
the state removes that problem entirely.

The result: at matched positions, super Mario flies 5.2 pixels closer to the
nearest enemy, with a t of minus 4.95, and spends nearly three times as many
frames within a sprite width of an enemy, 4 per cent against 11.7.

It replicates. The same sign came out of a shield we added to Flappy Bird. And
getting it from a commercial game's own mechanic is the stronger version,
because we did not design the mechanic.

Two corrections to the literature's version. Velocity goes *down*, not up. The
buffer buys proximity, not speed. And fire Mario had to be excluded: its
margin looks wider, but that is because it shoots enemies rather than avoiding
them, and our margin metric cannot tell "dodged it" from "shot it".

→ *And the caveat we state every time: a reinforcement learner has no loss
aversion. The buffer lowers the expected cost of contact, so flying closer is
arithmetic. What this establishes is that the mechanic creates the gradient.*

---

## Slide 8 · Player experience model — 110s  [12:10]

The engagement index we built asserts its weights from the literature and has
never been checked against a person. Pedersen, Togelius and Yannakakis fitted
models to 480 sessions of *reported* emotion on this exact game, so where we
can apply theirs, it is a better instrument than ours.

They fitted three. Frustration at 88.66 per cent, challenge at 77.77, fun at
69.18. Notice the ordering: frustration is far more predictable than fun.

Only frustration is fully reproducible for us, because all four of its inputs
are measurable from our wrapper: time standing still, share of time on the
last life, a jump-difficulty heuristic, and the proportion of deaths caused by
falling into gaps. The other two need us to tell a stomp kill from a fireball
kill, which means watching an enemy slot empty and inferring why, and we would
rather report nothing than a number that looks like theirs and is not.

Applied to six levels, it ranks World 1-1 as least frustrating and 6-1 as
most, which is the order a player would expect, and 1-1 is the only level our
agent ever completes.

Now the part worth your attention. Their *central* claim is that frustration
is reachable from the design parameters a designer sets, and that does not
reproduce for us. But the reason is ours, not theirs. We recover the level
design by playing it, so our geometry sample runs from 115 columns on World
2-1 down to 28 on 6-1. The levels where frustration is highest are exactly the
levels whose design we measured worst.

→ *So this is a null from weak instrumentation, not evidence against them, and
it makes a stronger agent the binding constraint on the question.*

---

## Slide 9 · Spatial hazard — 80s  [13:30]

A scalar death rate tells you a level is lethal. It does not tell you where.

This is the probability of dying in a 128-pixel bin, given that the bin was
reached. Every level we tested has a wall. Between 67 and 100 per cent of all
death in a level is carried by just two bins out of the twenty or so reached.

The clearest case is World 5-1, at the top. Fourteen of the fifteen runs that
reach x equals 1792 die there.

And here is why this matters. World 1-1 and 5-1 have similar overall death
rates, 0.82 and 1.00. Completely different shapes. 1-1 spreads its deaths
across two pits; 5-1 puts everything at one place.

→ *A difficulty curve and a difficulty wall are different design objects, and
only the spatial form separates them. The scalar death rate hid it.*

---

## Slide 10 · Agent architecture — 80s  [14:50]

We were asked to add four agent paradigms. Three are built as specified. One
is not buildable, and we would rather say so than approximate it quietly.

**Goal-conditioned personalities.** The reward becomes a weighted sum over
seven named components, so a personality is just a weight vector on identical
physics. To show the conditioning bites: one identical trajectory replayed
under three vectors returns 9.26, 1.83 and minus 7.54.

**The adversarial director.** The original idea was a reinforcement-learned
Bowser that intercepts Mario. That is not buildable here: Bowser appears only
in castle stages, his behaviour is ROM code, and enemy spawn logic is not
addressable. So we built a director over the conditions we *can* control,
which is the same idea one level up and is what the procedural-content
literature actually uses.

**The playstyle analyst**, which turns telemetry into a described profile
where every claim carries the statistic behind it.

**Hierarchical options**: gap-jump, enemy-stomp and advance, each with a
termination rule read from the tile map and the enemy margin.

→ *One nice check: we pointed the analyst at the small and super conditions
with no knowledge of the risk experiment, and it ranked hazard proximity
first. It recovered our main finding from the telemetry alone.*

---

## Slide 11 · What the four produced — 110s  [16:40]

Two clean positives, two bounded negatives, and we report them as they came
out.

**The director.** Given twelve conditions, four levels crossed with three
power-up states, and no knowledge of our risk result, it removed the power-up
rather than choosing a harder level. Every unbuffered condition outranks every
buffered one, with no overlap between the groups. So the buffer dominates
level selection as a difficulty lever. That is our main result arriving from
the opposite direction, from an agent that was never told about it.

**The personalities.** Two of five separate perfectly. Three collapse into
one. The hunter carries a kill weight of plus 4.0 and the speedrunner minus
0.5, a swing of 4.5 in the one component meant to separate them, and their
kill rates come out at 0.636 and 0.651. The hunter kills slightly less.
Stomping is a timed manoeuvre the agent never learns in 100,000 steps, so the
term never fires and a large weight on a quantity that stays near zero changes
nothing. The two that *do* separate, cautious and collector, ask for things
already in the repertoire: move slower, turn around.

→ *A reward vector can redirect competence the policy already has. It cannot
summon competence it lacks.*

**The options.** The scripted chooser reaches 892 pixels against a flat
policy's 840 at a matched budget. A t of 0.60. No difference. Choosing options
coherently does beat choosing them at random, t of 2.06, so the architecture
works. It just does not earn its complexity on a level that is mostly a
corridor.

**[CUT IF LONG]** And one note on honesty. The personalities first scored 80
per cent rather than 60, because a coin counter was secretly counting progress
milestones and separating three identical policies on a progress difference.
The symptom was a collector collecting less than a speedrunner.

---

## Slide 12 · Method evolution — 75s  [17:55]

This is the spine of the project, and each step was forced by a number that
turned out to mean nothing.

We started with the paper's raw similarity measures, with no floor underneath
them. We added a null band, which is what revealed the real gap is 0.18
points. We built an engagement index from eight behavioural channels. Then we
repaired near-miss, which had been reading 0.001 on every single build while
carrying the heaviest weight in that index, because it sampled the frame the
bird *left* the gap rather than the tightest point of the pass. We added the
per-frame hazard margin from RAM, which is the one metric that travels across
all three games. And finally we adopted a published affect model, which is the
first instrument in the project validated against actual people.

→ *Six measurement faults sit behind that list, and not one of them raised an
error. Each was found by an identical-output, impossible-value or wrong-sign
signature.*

---

## Slide 13 · Roadmap — 65s  [19:00]

Super Mario is the single game from here to the end of term.

**Milestone one, a stronger agent.** This is now the binding constraint, and
it gates three separate results at once. Design features are recovered by
traversal, so a weak agent measures the level badly. The kill-conditioned
personalities fail because stomping is never learned. And the option layer has
nothing to decompose while the agent dies in the first corridor.

**Milestone two, kill attribution.** That unlocks the challenge and fun
models, lets the fire condition be analysed instead of discarded, and makes
the hunter objective measurable rather than merely stated.

**Milestone three, replication and scale.** More training seeds, curiosity at
length, and a learned meta-controller on a stage whose sub-problems actually
separate.

---

## Slide 14 · Summary — 60s  [20:00]

To summarise.

We replicated the paper and found what it could not see. We built an
engagement index and a null-band protocol, then repaired a channel that was
reading 0.001 on every build. We extended to a second and third game, finding
97.2 per cent style separability in Hill Climb and two dead levers along the
way. We showed the power-up buffer shifts risk, at a t of minus 4.95,
replicated independently by a director that was never told about it. And we
built four agent paradigms and reported them straight: two clean positives,
two bounded negatives.

---

## Slide 15 · Thank you — 15s

Thank you. Happy to take questions.

---
---

# Questions and answers

## On validity and method

**Q. How do you know the agent plays anything like a human?**

We tested it and the honest answer is that the standard similarity measures
cannot tell us. We built a null band: a policy that never taps scores 68 out
of 100, and the same human playing a second time only reaches 81. Our trained
agents land at 80 to 81 against every demonstration, including the ones they
were not trained on, and the matched-minus-mismatched margin is 0.18 points
with two of three styles slightly negative. So we report that the measure does
not discriminate, rather than reporting a similarity score that looks
impressive. It also bounds what we claim: the index describes structural
properties of the build, not what a human would feel.

**Q. Then why use cosine similarity at all? What has it got to do with
addiction?**

Nothing directly, and the two should be kept apart. The addictiveness index is
built from near-miss rate, payout variance, hazard structure and score tails.
Cosine similarity is not one of its channels. The similarity measures come
from the paper we replicate, and they answer a different question: does the
agent play like the human. We care about that for one reason only, which is
that if the agent plays nothing like a person then the index is describing an
arbitrary policy's experience rather than a player's. It is a validity
precondition, not a probe.

**Q. An RL agent has no feelings. How can this say anything about compulsion?**

It cannot, and we say so on the objective slide. What we measure is the
structure of the risk-and-reward stream a build produces: how often a near
miss happens, how unpredictable the payouts are, how the hazard is distributed
through the level. That is where the behavioural literature locates the
mechanisms of compulsive play. Whether a person then feels it is an empirical
question that needs human data, and nothing in our work substitutes for that.

**Q. Your index weights are asserted, not fitted. Isn't that arbitrary?**

Yes, and it is the most contestable part of the method, which is why the
weights are exposed in one place rather than buried. That is also exactly why
we adopted the Pedersen frustration model: its feature set and signs come from
a model validated against 480 human sessions, so where we can apply it, it is
strictly better than our own weighting.

**Q. Isn't reading RAM cheating?**

It is reading the game's state rather than inferring it from pixels, and it is
what makes the measurements possible. The package exposes enemy *types* but
not positions, and without positions there is no per-frame hazard margin, no
near-miss and no clutch density. We are not giving the agent privileged
information to play better, incidentally: the agent sees a twelve-input
observation. The RAM is for *measurement*.

## On results

**Q. The hierarchy did not beat a flat policy. Did you implement it wrong?**

Possibly, but we built the controls to check. A random option chooser does
clearly worse than our scripted one, t of 2.06, so the option layer is
functioning. What we cannot show is that the hierarchy beats one ordinary
network trained for the same total budget, t of 0.60. We flagged that outcome
as likely *before* running it, because World 1-1 is a corridor where running
right and jumping solves most of it, so the sub-problems are not separable
enough to pay for the separation.

**Q. Three of five personalities collapsed. Is goal conditioning useless?**

No, it is bounded. The two that asked for behaviours already available, moving
slower and turning around, separated perfectly. The ones that failed asked for
precise stomping, which the agent never learns at this budget, so the reward
term stays near zero and a large weight on it changes nothing. The conclusion
is specific: a reward vector redirects competence the policy has, it does not
create competence it lacks.

**Q. The affect model did not reproduce. Doesn't that undermine the approach?**

It constrains it. Their claim is that frustration is reachable from design
parameters, and we could not show that on six levels. But our design
measurements come from traversal, so the sample runs from 115 columns on one
level down to 28 on another, and the levels where frustration is highest are
the ones we measured worst. That is a null from weak instrumentation. We
report it as bounding the test, not as refuting them.

**Q. Only one seed? Isn't that fragile?**

It is a real limitation and it is in the roadmap. What we can say is that
effect signs replicate across *conditions* within a run, and that the main
result arrives twice from two independent directions, once from the pinned
power-up experiment and once from a director that was never told about it.
That is not the same as replication across seeds, and we do not claim it is.

**Q. 5.2 pixels sounds tiny.**

It is about a third of Mario's own width, which is why we do not quote it
alone. The companion number is more intuitive: the fraction of frames spent
within a sprite width of an enemy goes from 4 per cent to 11.7, so nearly
triple. And the t of minus 4.95 is what tells you it is not noise.

**Q. Why is the director only a bandit? Is that really reinforcement
learning?**

The condition space is twelve arms, so a bandit is the right tool and we would
rather say that than wrap a neural network around twelve choices. It is still
a learning agent: it explores, it updates value estimates, and we compare it
against a uniform-random director over the same budget, plus an oracle that
always pulls the best arm, because an advantage over random is unreadable on
its own.

## On scope and ethics

**Q. Are you building tools to make games more addictive?**

The same measurements work in both directions, and we are conscious of it. The
instrument tells you which lever moves compulsive structure; a designer can
use that to add it or to remove it. What we would say is that the ability to
*measure* a dark pattern is a precondition for regulating it, and the
literature we draw on, on near-miss effects and variable-ratio schedules, is
largely written from the harm-reduction side.

**Q. Why these games and not a modern one?**

Because we need design levers we can set one at a time and a state we can
read. A modern commercial game gives us neither. Mario in particular is the
most studied environment in this literature, so our results can be checked
against published claims.

## On what is next

**Q. What will you have by the end of term?**

A stronger Mario agent, which gates three of our open results at once; kill
attribution, which unlocks two more of the published affect models; and
replication across seeds. The three reports and the full pipeline already
exist, so the remaining work is measurement quality rather than new
infrastructure.

**Q. What would you do with more time or human participants?**

Record a few hours of human play. It is the single input that would turn the
engagement index from a structural proxy into a calibrated measure, and it is
the only thing that would settle whether our agent's behaviour stands in for a
player's. We tested a synthetic substitute for it and showed it does not work:
every churn rule we tried collapsed into score dispersion.

---

## Three things to remember on stage

1. **Always quote a number against its floor.** 80 means nothing until you say
   doing nothing scores 68. A t means nothing until you say 2 is the
   threshold. 60 per cent means nothing until you say chance is 20.

2. **Do not claim the agent imitates the demonstrator well.** If someone
   quotes the 80 as evidence of imitation, the correction is that 68 is the
   floor.

3. **If you are running long**, cut the matched-budget numbers on slide 4 and
   the coin-counter story on slide 11. Everything else carries argument.
