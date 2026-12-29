# Concept: keeping players within a regulator-defined safe limit

Status: **finalized concept, before implementation.** Super Mario Bros is the
test-bed. Decisions recorded at the end.

---

## 1. The problem in one sentence

A regulator sets a safe limit on play. The system keeps each protected player
within it, adapting the game per player so the limit is respected without
abrupt cut-offs, and changing as little of the game as possible.

> The regulator decides **what** the limit is. The system decides **how** to
> keep each player under it.

This is a **constraint-satisfaction** problem, not an optimisation. Inside the
safe zone the game is left exactly as its designer made it. The system acts only
when a player is on course to cross the limit.

## 2. Why not just a timer

A countdown that locks the game enforces a playtime cap perfectly and needs no
learning. The system has to earn its place over that, and it does so in three
ways.

1. **Compliance without hard stops.** A timer cuts a player off mid-level. The
   system forecasts that a player will exceed the limit and adjusts early, so
   they reach a natural stopping point in time. The hard stop becomes a backstop
   that rarely fires. Abrupt cut-offs are what drive circumvention.
2. **Limits a timer cannot see.** Behavioural markers of harm (chasing near
   misses, impulsive restarts, playing on without progress) are invisible to a
   clock. The game's own telemetry measures them every frame.
3. **Least intervention, per player.** Players approach the limit through
   different levers: one through bonus jackpots, another through near misses.
   The system changes only what drives that player.

The headline evaluation follows directly: **the system must match a timer's
compliance while needing fewer hard stops, changing less of the game, and
preserving more enjoyment.** If it cannot, a timer is the better policy.

## 3. Who is protected

| group | how they enter | strength of intervention |
|---|---|---|
| **Minors** | age, verified by the platform | mandatory limit, enforced |
| **At-risk players** | flagged by markers of harm, or self-excluded | limit applied once flagged |
| **All players** (extension) | opt-in | same machinery, advisory by default |

Age verification and identity are the platform's job and out of scope. The
system assumes it knows which group a player is in, except for the at-risk
group, which it helps identify (section 4).

## 4. What the limit measures: playtime and markers

The two parts play different roles.

**Playtime is the limit.** Regulator-set, auditable, measured in minutes:

- maximum session length
- maximum daily total
- optionally a curfew window (no play late at night)

**Markers of harm do three jobs.**

1. **Early warning.** Rising markers predict that a session will run long, so
   the system can act before the playtime limit is near.
2. **At-risk identification.** Sustained markers move an adult into the
   protected group.
3. **A secondary limit.** A regulator can cap a marker directly, for example
   the rate of impulsive restarts, the way slot-machine rules cap spin speed.

| marker | what it detects | source |
|---|---|---|
| impulsive restarts | starting again within ~1.5 s of being allowed | restart latency |
| chasing | impulsive restart after dying close to a personal best | death position, latency |
| persistence without progress | playing on after the last personal best | session log |
| escalation | sessions growing longer across days | daily totals |
| rapid return | short gaps between sessions | session start times |
| late-night play | sessions inside the curfew window | clock |

The first three are already computed from session logs in the current code.
The last three need the day-level structure described in section 8.

## 5. The levers, and their real-world counterparts

The system may change only things a player actually experiences. Each maps to an
instrument regulators already use.

| lever | effect | regulatory counterpart *(to verify before citing)* |
|---|---|---|
| restart delay | cooling-off before the next life | UK online-slot rules: minimum time per spin, autoplay banned |
| bonus jackpot rate | variable-ratio reward | loot-box regulation; UK ban on celebrating "losses disguised as wins" |
| break prompt | take-a-break reminder | "reality checks" required of gambling operators |
| level | difficulty | none; a design lever |
| starting power-up | one free hit per life | none; a design lever |
| session / daily cap | the limit itself | China's playtime limits for minors |

## 6. The control loop: soft landing, then stop

```
 SAFE ZONE        projected to stay under the limit
                  -> no changes, the designer's game untouched

 APPROACHING      forecast says this session or day will exceed the limit
                  -> soft levers, only the ones that drive THIS player
                     (cooldown up, jackpots down)

 NEAR THE LIMIT   minutes remaining fall below a margin
                  -> break prompt; "finish this level" framing

 AT THE LIMIT     cap reached
                  -> stop at the next life or level boundary, never mid-run
```

Two timescales:

- **Between sessions**: the starting settings for the next session, chosen
  from the player's history.
- **Within a session**: the escalation ladder, applied between lives. A cooldown
  can lengthen and a prompt can appear without changing the level mid-run.

**Don't start a life you can't finish.** "Never mid-run" could let a player
overrun the limit by one life. The fix is to forecast how long the next life
will take, and not allow it to start if it would end past the cap. Mario lives
are short, so this keeps any overrun to seconds.

Formally, for each protected player:

> choose settings to **minimise deviation from the stock game**, subject to
> **P(exceeding the limit) <= delta** and **enjoyment staying near the stock
> game's.**

## 7. The learning components

| component | learns | role |
|---|---|---|
| **Per-player forecaster** | session minutes, daily minutes and marker rates, as a function of settings and history | predicts whether the player will cross the limit |
| **At-risk detector** | marker patterns over days | moves adults into the protected group |
| **Controller** | nothing new; uses the forecaster | picks the least-intervention settings that keep P(exceed) <= delta |
| **Population prior** | the typical response across players | lets a new player start from something sensible |
| **RL agents** | to play Mario | generate the gameplay half of synthetic players during development |

The forecaster is the current per-player profiler, re-targeted from a compulsion
score to minutes and marker rates.

## 8. Generating the data

**Synthetic players (development and testing).** Gameplay is real: each life is
a trained agent playing the actual ROM. Decisions are modelled: whether to play
another life, and how quickly. The current model needs one extension for a
daily limit: **when to come back** for another session, and at what time of
day. Hidden per-player parameters give ground truth to test against.

**Real players (validation).** The recorder already writes logs in the same
schema. Protocol: a baseline session on the stock game, then controller-chosen
sessions. A daily limit also needs multi-day participation.

Synthetic results show the pipeline works **when** a susceptibility exists.
They do not show real players respond the same way; only recorded human play
can.

## 9. How success is measured

| metric | good direction |
|---|---|
| compliance: share of player-days within the limit | up |
| overrun: minutes past the limit when it happens | down |
| hard-stop rate: sessions ended by enforcement | down |
| intervention: settings changed from the stock game | down |
| enjoyment retained vs the stock game | up |
| markers: impulsive restarts, chasing | down |
| at-risk detection: precision and recall | up |

Baselines: **stock game** (no control), **hard timer only**, **one-size soft
controls** (the same restrictions for everyone), and **this system**. The result
that justifies it is beating the timer on hard stops, intervention and
enjoyment at equal compliance.

## 10. Policy questions this work does not decide

These are flagged as policymakers' decisions. The system is built so each can be
set either way.

1. **Transparency.** Whether players are told the game adjusts itself.
   Disclosure avoids covert manipulation, which is hard to defend even for
   protective ends. Silent adjustment may be more effective. The system supports
   both; choosing is a policy decision.
2. **Threshold values.** The playtime caps, marker thresholds and the risk level
   delta. The system is parameterised; the numbers belong to the regulator.
3. **At-risk classification errors.** A false positive restricts an adult who
   was not at risk; a false negative misses one who was. Where to set that
   trade-off is a policy choice, not a technical one.
4. **Adult consent.** Extending the system to all players intervenes on adults;
   whether that is opt-in or default is a policy decision.
5. **Data protection.** Behavioural logs of minors are sensitive even under
   pseudonyms; retention and access rules are a policy decision.
6. **Circumvention.** Account sharing and similar workarounds are out of scope;
   the system assumes identity is verified upstream.

## 11. Decisions recorded

| question | decision |
|---|---|
| what the limit measures | playtime, plus markers of harm |
| who is protected | minors and at-risk players, extendable to all |
| at the limit | soft landing, then stop at the next natural boundary |
| transparency | not decided here; flagged as a policymaker's question |

## 12. What carries over from the existing code

Carries over unchanged: RAM telemetry, the session log schema, the five levers,
the per-player profiler, the population prior, the human recorder, the run
library and the synthetic population.

Changes: the controller's objective (constraint satisfaction with least
intervention, instead of minimising a compulsion score); the forecaster's
targets (minutes and markers); and two additions, the day-level user model
(when players return) and the at-risk detector.
