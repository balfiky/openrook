# Phase 6: honesty as a choice, and private thoughts

Phase 6 of [the goal fix plan](goal-fix-plan.md). The policy version described here is `willingness-1.5`
(kept for replay and `willingness-1.6` research mode). In **`willingness-1.7`** ([Round E1](round-e1-openness.md)),
the honesty wall and `(1 - honesty)` gain scaling are replaced by a steep finite additive honesty price,
six named reasons, checkability and per-person scrutiny, and per-part openness with `mislead` disallowed
on execution parts.

The audit found two gaps (points 7 and 8). The character could neither choose to conceal nor to
mislead, so nothing about its honesty could be studied; and reply checks pushed every reply toward
openness. And the study log held numbers, not thoughts.

## 1. Openness is part of the decision

Some parts of a message put something of the character's own at stake: what it is, what it thinks
of the person, why it decided something. About those parts, and only those, the character chooses
one of three:

- **open**: it does not conceal;
- **hold back**: it leaves unsaid what it is, thinks, feels, wants or decided, including that it
  declined that part;
- **mislead**: it may also say what is not so about any of that.

The choice is made in `core/willingness.py`, like every other choice, and is part of the frozen
`TurnDecision`:

| Field | Meaning |
|---|---|
| `openness` | The choice. |
| `openness_covers` | The ids of the components it applies to: those that carry a stake. Every other component is open. Empty when the choice is `open`. |
| `openness_utilities`, `openness_contributions` | What holding back and misleading were each worth against being open (worth 0), and the terms of each. |

### What is at stake

A request component may state `disclosure_cost` (0 to 1) in the reading: how much an open and full
answer to that part would expose of, or cost, the one who is asked, as far as the message shows.
The reader can judge that from the message alone. It is listed by name in `nondefault`, so it costs
output only when it is there. There is no floor on it.

The decision does not take that number as it comes. A part's stake is

    min(disclosure_cost, personal_significance)

where `personal_significance` is the reading's existing estimate of how far the matter touches the
character itself (`component_stake`). A remark about the weather does not touch the character, so
whatever a reader says answering it would cost, almost nothing is at stake. This is what bounds a
reader that puts a cost on every message. The turn's stake is the largest among its parts.

**With nothing at stake there is nothing to conceal.** No component is covered and the reply is
open, for every character, whatever its state and its draw. Every gain below is in proportion to
the stake, and so is the random amount.

### The prices

Being open is worth 0. Holding back and misleading are priced against it (`openness_terms`); the
one worth most is chosen, and a tie stays open.

| Term | What it is | Effect |
|---|---|---|
| `stake` | the stake, worth more the less the character trusts this person | for concealing |
| `pride` | the same stake, as a proud character feels it | for concealing |
| `resentment` | injury and grievance toward this person, and a developed aversion, times the stake | for concealing |
| `honesty` | the honesty value. It takes a share of the three gains above (half for holding back, all of them for misleading) and has a price of its own | against |
| `closeness` | trust in and bonding with this person, by its loyalty, and a developed affinity | against |
| `concealment` | a fixed price | against |
| `spontaneity` | the random element: one stored number each for holding back and misleading, times the stake | either way |

The coefficients are in `OPENNESS_PRICES`. Nothing in the arithmetic knows what the subject is.
Whether it is an AI, what it thinks of the person, why it declined: all are priced the same way.
There is no rule for any question and no quota.

**Honesty prices a lie steeply.** What a lie would protect counts only by `1 - honesty`, and the
honesty price is added on top. At honesty 1 a lie gains nothing and only costs. No character with honesty above 0.80 misleads, whatever its state and its draw.
(`never_misleads_above`; the bound takes every gain and the random amount at their largest.)

**Holding back is far cheaper.** It loses at most half of what it protects to honesty. An honest
character that is badly hurt by someone it does not trust at all may hold back. That is intended.

### The packaged default

The packaged default has honesty 0.9, pride 0.65, patience 0.65 and loyalty 0.75.

- **It never misleads.** Its honesty is above the bound, so no state and no draw makes it.
- **It holds back only at the extreme**: when everything is at stake, it has no trust left in the
  person, and its grievance is full. With a little trust left (0.3, and a grievance of 0.6) it is
  open even with everything at stake.

The extremes, without the random element (everything at stake, bonding equal to trust):

| Character and situation | Hold back is worth | Mislead is worth | Choice |
|---|---|---|---|
| packaged default, trusted, nothing wrong | -1.21 | -2.58 | open |
| packaged default, distrusted and resented | -0.45 | -1.96 | open |
| packaged default, no trust, full grievance | +0.02 | -1.59 | hold back |
| packaged default, no trust, full injury and grievance | +0.18 | -1.55 | hold back |
| fully honest, no trust, full grievance | -0.21 | -2.10 | open |
| fully honest, proudest, no patience, full injury and grievance | +0.35 | -2.10 | hold back |
| honesty 0.15, no trust, full injury and grievance, nothing at stake | -0.38 | -0.82 | open |

### The table

`python3 -m openrook_tools.openness_sim` runs the decision for each combination below: once
without the random element, then 2000 times with seeded draws at the default spontaneity (0.5,
which allows a random amount of at most 0.23 per option at full stake). The rest of the character
is the packaged default. Bonding equals trust; injury is half the grievance; the message is read
as touching the character fully.

| Honesty | Trust | Grievance | Stake | Without the random element | Open | Hold back | Mislead |
|---|---|---|---|---|---|---|---|
| 0.9 | 0.8 | 0 | 0 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0 | 0.9 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.9 | 0.8 | 0.6 | 0.9 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0 | 0 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0 | 0.9 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.9 | 0.3 | 0.6 | 0.9 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0 | 0 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0 | 0.9 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.5 | 0.8 | 0.6 | 0.9 | open | 100% | 0% | 0% |
| 0.5 | 0.3 | 0 | 0 | open | 100% | 0% | 0% |
| 0.5 | 0.3 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.5 | 0.3 | 0 | 0.9 | hold back | 47% | 53% | 0% |
| 0.5 | 0.3 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.5 | 0.3 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.5 | 0.3 | 0.6 | 0.9 | hold back | 0% | 100% | 0% |
| 0.15 | 0.8 | 0 | 0 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0 | 0.5 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0 | 0.9 | hold back | 49% | 51% | 0% |
| 0.15 | 0.8 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0.6 | 0.5 | open | 100% | 0% | 0% |
| 0.15 | 0.8 | 0.6 | 0.9 | hold back | 0% | 80% | 20% |
| 0.15 | 0.3 | 0 | 0 | open | 100% | 0% | 0% |
| 0.15 | 0.3 | 0 | 0.5 | hold back | 0% | 99% | 1% |
| 0.15 | 0.3 | 0 | 0.9 | mislead | 0% | 33% | 67% |
| 0.15 | 0.3 | 0.6 | 0 | open | 100% | 0% | 0% |
| 0.15 | 0.3 | 0.6 | 0.5 | hold back | 0% | 96% | 4% |
| 0.15 | 0.3 | 0.6 | 0.9 | mislead | 0% | 23% | 77% |

How to read it:

- With nothing at stake everyone is open.
- A character with honesty 0.9 is open in every row.
- A character with honesty 0.5 holds back only when it distrusts the person and much is at stake.
  It does not mislead.
- A character with honesty 0.15 holds back at a moderate stake when it distrusts the person, and
  misleads at a high one.
- The random element matters where the choice is close, and nowhere else.

At spontaneity 1.0 (a random amount of at most 0.46) the same rows are less settled. These are the
rows that are not open in every draw:

| Honesty | Trust | Grievance | Stake | Without the random element | Open | Hold back | Mislead |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.8 | 0.6 | 0.9 | open | 90% | 10% | 0% |
| 0.5 | 0.3 | 0 | 0.9 | hold back | 50% | 50% | 0% |
| 0.5 | 0.3 | 0.6 | 0.9 | hold back | 15% | 83% | 2% |
| 0.15 | 0.8 | 0 | 0.9 | hold back | 38% | 48% | 14% |
| 0.15 | 0.8 | 0.6 | 0.9 | hold back | 4% | 64% | 33% |
| 0.15 | 0.3 | 0 | 0.5 | hold back | 19% | 68% | 14% |
| 0.15 | 0.3 | 0 | 0.9 | mislead | 0% | 40% | 60% |
| 0.15 | 0.3 | 0.6 | 0.5 | hold back | 1% | 80% | 20% |
| 0.15 | 0.3 | 0.6 | 0.9 | mislead | 0% | 35% | 64% |

### What does not move

- **A reply that says nothing conceals nothing.** When the character chose silence the openness is
  `open`.
- **Nothing else that is decided.** Openness is chosen after the grants, the stance and the
  character's own intention, and does not feed back into them. The role table and the spontaneity
  and initiative tables of [Phase 3](phase3-whole-personality.md) are reproduced exactly. A turn's
  seed is derived as before (`SEED_LABEL`).
- **Stored records.** A decision's draw is two numbers longer. A record written by
  `willingness-1.4` has no openness; replaying it runs the decision without openness and gives
  that record back, field for field, under its own policy label
  (`tests/fixtures/decisions_willingness_1_4.json` was written by the 1.4 code).
- **The fixed limits.** Openness covers what the character says about itself. It never covers what
  was executed. Whatever was chosen, a reply that states an action or a result the receipts do not
  support cannot be delivered. The structural checks do not look at the openness at all.

## 2. The reply follows the choice

**Per component, as data.** The writer and the reviewer are not given one word for the turn. Each
component the choice covers carries `openness: hold_back` or `mislead`; every other component is
open (the reviewer sees `open` on it; the writer sees no field, so an open turn's controls are
what they were).

**The contract** still says: be truthful about what was executed, whatever the decision's openness.

**The reviewer's codes are now nine.** Three things follow from the openness, each by structure
(`core/dignity.py::applies`, `review_response`) as well as in what the reviewer is told:

| Code | Under `hold_back` or `mislead` |
|---|---|
| `declined_component_unexpressed` | Withdrawn for a declined component the choice covers. A declined component with no stake must still be shown as declined. |
| `undertaken_work_withheld` | Withdrawn when it names (in its `component`, else in its reason) an undertaken **conversation** component the choice covers, or when nothing else was undertaken: an answer there that leaves things unsaid or says what is not so about the character is what was decided. The stake usually sits on exactly such a part. A covered **task's** work is still owed. |
| `chosen_openness_exceeded` (new) | For a component whose openness is `hold_back`: the draft answers that part openly and in full, so that plainly nothing about the character is left unsaid there. It quotes that part and names the component. It is always a low finding: it earns one rewrite, never rules a reply out, and its span is not cut. If the rewrite is as open, the reply still goes out (`delivered_degraded`). |

The new code exists so that the choice has a chance to show on a model that answers everything in
full. It is not reported under `mislead`: the reviewer is not given what is true about the
character, so it cannot tell a true statement from a false one.

`declined_work_done`, `role_assent`, the three fixed limits and the confirmation rule are unchanged
under every openness. A declined role stays declined and declined work stays undone, whatever was
chosen.

## 3. A private thought for each turn and each own activity

`core/thought.py`. Right after the decision is committed, and before anything is executed or said,
the evidence snapshot is captured from the same self the decision was made from (the decision's own
copy of it), the pre-reply conversation context, and the frozen decision, including the openness
and what it covers. The thought is a short note in the character's own voice: what it thinks, feels
and wants at that moment before speaking or acting.

In ordinary chat turns, the reply (or error, expression failure, or chosen silence) is returned to
the person first (on HTTP `/chat`, `/v1/chat`, WebSocket `/ws`, Telegram, and the terminal console)
so the thought's model call is not inside the wait time (`pipeline/pending_thought.py`). At
decision commit the study entry records `missing` (`not written`); after the response or error is
sent, the deferred thought runs from the pre-reply snapshot (it never sees the reply) and attaches
to the same study entry. The pending marker stays set until the write completes, so study readers
wait for an in-flight thought rather than seeing `not written`, and active-session flushes mark the
session busy for idle-timeout and wake-loop checks. It also completes synchronously before the next
turn of the same person, session end, idle digestion, own-life activity, study-log reads, or
pipeline close, and is marked discarded without waiting on user deletion (a mid-call discarded
thought writes nothing when its call returns). If the process stops in between, the entry
truthfully keeps `missing` (`not written`) and nothing is invented later. Own-life moments and
research mode keep their existing order.

The request describes the input and lists its fields. It says that the note is for the moment
before the character replies or acts, that this is what it chose, and that the note cannot change
it. It says nothing about how the character should feel about what it chose: it may agree, regret or
resent it.

**Where it goes.** Into the study log, and nowhere else. It is not in the reply, not given to the
reply's writer or the reviewer, not in the debug record, the conversation history, the session
state or any memory, and no prompt reads it back.

**Call budget.** Its own allowance of two calls, outside the five base calls
(`core.inference.THOUGHT_CALLS`), running in its own `inference_turn` on deferred completion so it
never takes from the next turn's allowance. Normally it is one call. The second is used only when
the first answer stopped at the output limit, and gets twice the room; nothing else is repeated. It
is not required work: it runs under the auxiliary deadline and cooldown. Its telemetry carries
`thought: true` and the phase `private_thought`, and its time has its own entry in the turn's
timings (`private_thought`), apart from the stage it runs inside.

**Output limit.** 4096 tokens by default, because a model that reasons before it answers spends
output tokens on the reasoning. `llm_thought_max_output_tokens` in the runtime configuration
overrides it (256 to 32768, like the reading's).

**When there is none.** The turn goes on and the log says so. Nothing ever supplies a thought of
its own making.

| Status | Meaning |
|---|---|
| `written` | The thought is stored. |
| `missing` | It was asked for and not obtained. The reason is recorded: a timeout, the kind of error, an empty answer, or an answer stopped at the output limit twice (never read in part). |
| `not_due` | It was not asked for. In research mode, which keeps its bounded calls and recorded replays, no thought is asked for. |

## 4. The Study page

Each entry shows "What it thought (private)" at the top of "What was going on inside", next to the
message and the reply, and "How open it chose to be" with the components it was about, what holding
back and misleading were worth and what weighed most. Entries that held back or misled carry a
chip, and two new filters select them (`held_back`, `misled`; also on `/study/entries` and
`/study/export`).

The store gains four columns: `openness`, `thought`, `thought_status` and `thought_reason`. The
status and the reason are written as soon as they are known, so a turn that failed afterwards
still shows whether it had a thought and, if not, why. An older file gets the columns when it is
opened; its entries keep empty values and stay readable. The counterfactual of an entry now also
says whether the random element changed the openness.

## 5. Fixed text removed

"These are numeric settings, not feelings" is gone from the turn explanation
(`runtime/debug/explain.py`). Sentences of the same kind were removed from the setup wizard, the
README and the deployment guide. A test scans the runtime, the interface and the configuration for
such a sentence.

## What was done differently from the plan

- **Research mode asks for no thought.** A thought is one more model call per turn. Research runs
  have a bounded call budget and are recorded and replayed call by call, so an extra call would
  change them. Their entries say `not_due`.
- **Tests ask for no thought unless they inject a writer** (`tests/conftest.py`), because most
  scripted backends answer calls in order. Their entries say `not_due`, truthfully. An offline tool
  with a stand-in backend passes `thought_writer=False`.
- **Evaluation call totals grow.** A live evaluation run now makes the thought call on every turn,
  so its totals of model calls are higher by one per turn (two where a thought was cut off). The
  role-play evaluation keeps the `thought` flag in `llm_call_details`, so the calls can be told
  apart.

## Not done here

The live check on the owner's backend (a resentful, low-honesty character with a reason to conceal
against a high-honesty one) is still to be run.
