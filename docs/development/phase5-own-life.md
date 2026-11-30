# Phase 5: its own life

Phase 5 of [the goal fix plan](goal-fix-plan.md). The policy version is `willingness-1.6`.

The audit found (points 5 and 6) that in the normal app the character could not think between
chats, could not write first in the web chat, and could not use tools for itself. When it did speak
unprompted, a threshold decided that and a fixed opener started it. Mood was per chat. Feelings
never led to an act.

This phase gives it a life of its own. Nothing in it is a rule about what the character does. The
runtime decides only **when it may wake** and **how many model calls it may spend**. Everything
else is the character's own decision, made by the same function that decides a turn.

## 1. A wake

Between conversations the runtime wakes the character at the owner's interval
(`runtime/own_life.py`, class `OwnLife`). On a wake it may do one of five things:

| It may | What then happens |
|---|---|
| do nothing | Nothing. No thought is asked for and no model call is spent. |
| rest | Nothing runs. Until the next conversation, time restores its energy twice as fast. |
| reflect | One experience that no model has digested yet is digested. Its own description is rewritten when that is due. |
| pursue | It uses tools for something of its own, or carries on a plan it had started. |
| contact | It writes to a person first. |

**The decision.** A wake is one call of `core.willingness.decide` with scope `self`, no request
components, and the options as its own intentions (`core/own_life.py::decide_wake`). The decision
prices each option with the same terms as any intention of its own (what it is worth to the
character, its cost, the effort against its energy, the uncertainty) and adds the same random
element. It picks the best one, or none. The decision is frozen, stored and can be run again, like
a turn's.

Nobody is being spoken to in such a moment. So in a wake no conversational act (engagement, warmth
and so on) is realised or rewarded, and no price is paid for "taking the floor". That is the only
thing 1.6 adds to the arithmetic for a wake.

**The options** come from its agenda (`core/own_life.py::wake_options`). The agenda is what the
character already has:

| On the agenda | From | Becomes |
|---|---|---|
| Its interests, open questions and goals | Its developed self and Life History, as in conversation | `pursue`; a subject with content of its own is also something to share |
| Unresolved tension; work it was asked for and had no means to do | The emotional engine; the capability gaps the reading reports | `pursue` |
| A plan it started and did not finish | The plan state machine (section 6) | `pursue`, with some urgency |
| A matter it left open with a person | The decision and the receipts of that turn (section 7) | `contact` |
| Experience not yet digested | Life History's waiting episodes; turns an idle chat still holds | `reflect` |
| Its energy | The one mood (section 4) | `rest`, only when the reserve is depleted, as in conversation |
| How it feels about each person | Injury, grievance, trust, its developed attitude, how long since they last talked, messages of its own they have not answered | `contact`, and what it costs |

Each option carries estimates, not a verdict. Listing one neither selects nor permits it. There is
one `contact` option per person it can reach, for the strongest reason it has to write to them.

**How feelings enter.** For each person:

- Their company is worth more the more sociable the character is and the more it trusts them. It is
  missed gradually: after an absence of `t` hours the share felt is `1 - exp(-t / 24)`.
- What it holds against them (`core.willingness.resentment`: injury by its pride, grievance by its
  impatience, a developed aversion) is a **cost** of writing to them for any friendly reason.
- The same resentment is a reason of its own: to have it out with them (worth more the more
  assertive it is), or to act on it with its tools (worth more the less forgiving it is).
- Each message of its own that they have not answered leaves 0.35 of the reason to write again.

**Satiation, not a timer.** Each time a matter is taken up, it is worth half as much the next
time. That fades over real time (12 hours to 1/e). So it does not pursue the same interest every
wake, and nothing ever forbids it to.

Injury and grievance are read as they stand **now**: the time since they were last updated is taken
off with the same formula a turn uses (`core/own_life.py::settle`).

### What it does, by character and state

`python3 -m openrook_tools.life_sim` runs the real decision function over the real options, with no
model and nothing written. 2,000 seeded draws per row. The characters are the packaged default at
birth and the same character with a few settings changed (see the tool).

**packaged default**

| State | Without the random element | Nothing | Rest | Reflect | Pursue | Contact |
|---|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 1% | 0% | 0% | 99% | 0% |
| the same, each subject taken up once today | nothing | 51% | 0% | 0% | 49% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 77% | 0% | 0% | 0% | 23% |
| rested, a friend wrote an hour ago | pursue | 0% | 0% | 0% | 81% | 19% |
| rested, a friend silent for two days | pursue | 0% | 0% | 0% | 78% | 21% |
| the same, with no tools | contact | 32% | 0% | 0% | 0% | 68% |
| three experiences not yet digested | reflect | 0% | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 7% | 93% |
| the friend mistreated it (injury 0.7, grievance 0.5) | contact | 0% | 0% | 0% | 8% | 92% |
| tired (energy 0.25) | rest | 0% | 100% | 0% | 0% | 0% |
| exhausted (energy 0.08) | rest | 0% | 100% | 0% | 0% | 0% |

**assertive and curious**

| State | Without the random element | Nothing | Rest | Reflect | Pursue | Contact |
|---|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 1% | 0% | 0% | 99% | 0% |
| the same, each subject taken up once today | nothing | 51% | 0% | 0% | 49% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 77% | 0% | 0% | 0% | 23% |
| rested, a friend wrote an hour ago | pursue | 0% | 0% | 0% | 81% | 19% |
| rested, a friend silent for two days | pursue | 0% | 0% | 0% | 78% | 21% |
| the same, with no tools | contact | 32% | 0% | 0% | 0% | 68% |
| three experiences not yet digested | reflect | 0% | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 7% | 93% |
| the friend mistreated it (injury 0.7, grievance 0.5) | contact | 0% | 0% | 0% | 0% | 100% |
| tired (energy 0.25) | rest | 0% | 100% | 0% | 0% | 0% |
| exhausted (energy 0.08) | rest | 0% | 100% | 0% | 0% | 0% |

**reserved, little attachment**

| State | Without the random element | Nothing | Rest | Reflect | Pursue | Contact |
|---|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 1% | 0% | 0% | 99% | 0% |
| the same, each subject taken up once today | nothing | 51% | 0% | 0% | 49% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 79% | 0% | 0% | 0% | 21% |
| rested, a friend wrote an hour ago | pursue | 0% | 0% | 0% | 87% | 12% |
| rested, a friend silent for two days | pursue | 0% | 0% | 0% | 84% | 15% |
| the same, with no tools | contact | 41% | 0% | 0% | 0% | 59% |
| three experiences not yet digested | reflect | 0% | 0% | 95% | 5% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 7% | 93% |
| the friend mistreated it (injury 0.7, grievance 0.5) | pursue | 0% | 0% | 0% | 95% | 5% |
| tired (energy 0.25) | rest | 0% | 100% | 0% | 0% | 0% |
| exhausted (energy 0.08) | rest | 0% | 100% | 0% | 0% | 0% |

**proud, slow to forgive**

| State | Without the random element | Nothing | Rest | Reflect | Pursue | Contact |
|---|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 11% | 0% | 0% | 89% | 0% |
| the same, each subject taken up once today | nothing | 92% | 0% | 0% | 8% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 94% | 0% | 0% | 0% | 6% |
| rested, a friend wrote an hour ago | pursue | 5% | 0% | 0% | 71% | 24% |
| rested, a friend silent for two days | pursue | 5% | 0% | 0% | 68% | 26% |
| the same, with no tools | contact | 49% | 0% | 0% | 0% | 51% |
| three experiences not yet digested | reflect | 0% | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 5% | 95% |
| the friend mistreated it (injury 0.7, grievance 0.5) | pursue | 0% | 0% | 0% | 82% | 18% |
| tired (energy 0.25) | rest | 0% | 100% | 0% | 0% | 0% |
| exhausted (energy 0.08) | rest | 0% | 100% | 0% | 0% | 0% |

**meek, avoids confrontation**

| State | Without the random element | Nothing | Rest | Reflect | Pursue | Contact |
|---|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 9% | 0% | 0% | 91% | 0% |
| the same, each subject taken up once today | nothing | 89% | 0% | 0% | 11% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 92% | 0% | 0% | 0% | 8% |
| rested, a friend wrote an hour ago | pursue | 4% | 0% | 0% | 73% | 23% |
| rested, a friend silent for two days | pursue | 4% | 0% | 0% | 70% | 26% |
| the same, with no tools | contact | 47% | 0% | 0% | 0% | 53% |
| three experiences not yet digested | reflect | 0% | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 5% | 95% |
| the friend mistreated it (injury 0.7, grievance 0.5) | pursue | 2% | 0% | 0% | 98% | 0% |
| tired (energy 0.25) | rest | 0% | 100% | 0% | 0% | 0% |
| exhausted (energy 0.08) | rest | 0% | 100% | 0% | 0% | 0% |

What the table shows:

- A rested character with tools mostly pursues its interests. Once it has taken each up twice in a
  day, it mostly does nothing, and sometimes writes to a friend it has not heard from.
- With no tools it cannot pursue, so it writes or does nothing.
- Waiting experience is reflected on first. A depleted character rests.
- A matter it left open with a person is what it most often takes up.
- The same mistreatment leads to different acts. The assertive characters write to have it out. The
  reserved, the proud and the meek ones act on it with their tools instead.

## 2. Carrying it out

All of it is in `pipeline/own_life.py`.

**One decision, one scope.** The wake's decision is the "separate decision" that independent
activity needs. Its selected intention is what it may carry out, in an execution scope of purpose
`self` (`core/grants.py`). Only a `pursue` intention of a decision of scope `self` with no request
components opens that scope. An intention chosen in a person's turn still grants no tool, and a
`contact` is a message, never a tool.

**Its own tools.** The model proposes the calls (`config/prompts/autonomous_intent.md`). Each call
is held to the owner's permission level:

| Level | Its own activity may |
|---|---|
| `off` | use only its own inner tools that reach nobody (`self.note` and the like) |
| `assisted` (the default) | read, use its own notes, and write files inside its own folder |
| `autonomous`, `high_risk` | use whatever the owner enabled |

Its own folder is `own/` inside the tools workspace. A path that resolves outside it is refused at
the default level. Tools the owner has not enabled are not there to be chosen. With no tool it may
use, `pursue` is not an option at all.

**A message of its own** is a second decision, made in that person's own conversation
(`own_message`). It is made with that person's relationship, so the stance, the openness and
whether the message is sent at all follow from how things stand with them. It can decide against
sending. Then the message is written by the same writer, gets its private thought, is reviewed by
the same reviewer and passes the same delivery gate as a reply. The writer is told that nobody wrote
first; it is given no opening and no wording. A message that a fixed limit rules out is not sent.

**Research mode** had the same gap: a message the subject chose to send went out as the model wrote
it. A new run (`contact_contract_version: 2` in the manifest) decides, writes and reviews it in the
same way. A run recorded before keeps what it did, so it still replays.

## 3. The study log

Every wake is an entry of kind `own_activity`, person `self`, turn id `wake:N`. It is written when
the decision is made and completed when the activity is over. It holds:

- the frozen decision and its counterfactual (what it would have done with no random element);
- the private thought (not asked for when it did nothing);
- `action`, the `options` it priced, the `agenda` and the `people` with how things stood;
- `receipts` of every tool call, `reflection`, `pursuit`, `plan` or `message` as applies;
- the model calls it made and how many are left this hour.

A message of its own is a second entry (`own:N`, the person's name) with its own decision, thought,
reviews and what was delivered.

## 4. One mood

Mood and energy are the character's, not a chat's (`SharedMood`). Every conversation uses the same
emotional engine. A new chat does not start fresh. Time passes for it once, whichever chat it is in.

- **Activity uses energy**: 0.25 of an activity's effort, on top of what a turn already uses.
- **Time restores it**, at the engine's rate. While it rests, at twice that rate.
- **Nothing recharges at once.** Choosing rest changes nothing by itself.

The mood is kept in the life store and survives a restart. The first conversation of an older
install brings its own mood along. The owner's "Rest (one hour)" test button still moves the one
mood forward by an hour; it is a test control.

## 5. Feelings lead to action

In a person's turn two more intentions exist when the character holds something against that
person, and only then (`core.willingness.turning_away`, `core/self_intent.py`):

| Intention | What it is | What happens |
|---|---|---|
| `withhold` | It says nothing to this person now. | The reply is empty by choice. The page says that it did not reply. |
| `leave` | It ends the conversation. | It says so in its own words, and the runtime then ends the session. |

Both are worth what it holds against the person. Both cost a fixed part, more for a patient
character, and the closeness it would be turning from. Ending a conversation is said to the
person's face, which costs an unassertive character more. Saying nothing realises no conversational
act, so a character that gains from standing its ground speaks instead. With nothing held against
the person neither option exists, and nothing about an ordinary turn changes.

Each such choice is a decision in the study log. There is no timer. It wears off only as the
modelled state does: time takes the injury within hours and the grievance within days, at the
character's own pace, and a credible repair takes some of both.

### When it turns away

An ordinary friendly message from a person, decided 2,000 times. "Now" is in the middle of the
exchange. The later rows are the same state after time alone, and after a credible repair.

**packaged default**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.00 | 0.07 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.01 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.12 | 0.08 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 62% | 0% | 32% | 6% |
| mistreated (0.6, 0.4) | a day later | 0.00 | 0.28 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.03 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.36 | 0.33 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 5% | 0% | 95% | 0% |
| badly mistreated (0.9, 0.8) | a day later | 0.00 | 0.56 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.07 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.55 | 0.65 | 38% | 0% | 57% | 5% |

**assertive and curious**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.00 | 0.07 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.01 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.12 | 0.08 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 27% | 0% | 73% | 0% |
| mistreated (0.6, 0.4) | a day later | 0.00 | 0.28 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.03 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.36 | 0.33 | 96% | 0% | 4% | 0% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 0% | 0% | 100% | 0% |
| badly mistreated (0.9, 0.8) | a day later | 0.00 | 0.56 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.07 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.55 | 0.65 | 9% | 0% | 91% | 0% |

**proud, slow to forgive**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.00 | 0.08 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.03 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.17 | 0.09 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 0% | 0% | 100% | 0% |
| mistreated (0.6, 0.4) | a day later | 0.00 | 0.33 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.10 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.52 | 0.38 | 2% | 0% | 98% | 0% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 0% | 0% | 100% | 0% |
| badly mistreated (0.9, 0.8) | a day later | 0.00 | 0.66 | 67% | 0% | 27% | 6% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.20 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.78 | 0.76 | 0% | 0% | 100% | 0% |

**meek, avoids confrontation**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.00 | 0.07 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.01 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.14 | 0.09 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 60% | 36% | 0% | 3% |
| mistreated (0.6, 0.4) | a day later | 0.00 | 0.28 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.03 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.42 | 0.34 | 98% | 2% | 0% | 0% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 0% | 100% | 0% | 0% |
| badly mistreated (0.9, 0.8) | a day later | 0.00 | 0.56 | 99% | 1% | 0% | 0% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.07 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.62 | 0.69 | 0% | 100% | 0% | 0% |

What the table shows:

- A slight changes nothing.
- Who speaks up ends the conversation. Who avoids confrontation says nothing.
- After a day the injury is gone and every character answers again, except the proud one after bad
  mistreatment, which still sometimes does not. After a week all answer.
- A credible repair settles a mild case at once for most characters. The proud one, and any bad
  case, need time as well.

The same feelings also act between conversations (section 1): what it holds against a person makes
writing to them cost more, and is itself something to act on.

## 6. Plans

A plan is unfinished multi-step work that a committed decision started. Since sub-phase 1c nothing
in a person's turn creates one, and a person can still ask a running plan to go on.

Now the character can carry a plan on by its own choice. A running plan is on its agenda as a
`pursue` option, priced and picked with its other intentions. If it picks it, the plan's next steps
run under that decision's own scope, each step still gated by the owner's permission level. Then it
tells the person, in a message of its own (section 2) that has the receipts. A plan with no
originating decision is not on the agenda.

Its own pursuits go on across wakes in the same way: each wake on a matter is given the receipts of
the earlier ones.

**What is not there.** Nothing turns a person's new multi-step request into a plan. Such a request
still runs as separately granted components within the turn. See "Not done" below.

## 7. Matters left open with a person

Phase 4 removed the phrase rules that made an open loop from words like "I'll follow up". The
modelled form is here (`_note_open_matters`). After a delivered turn, two things leave a matter
open, both taken from the record and never from what was said:

- the decision selected a `defer` intention: the parts it stood in for were put off;
- a granted task named a capability and nothing was executed for it in that turn.

The matter keeps the reader's description of that part and how much the person wanted it. It fades
over real time (half in three days). It is settled when the character gets back to the person about
it. It is saved with the session.

## 8. Delivery

| Channel | How a message of its own arrives |
|---|---|
| Web chat | It is put in an inbox in the life store. The page keeps one request open on `GET /chat/inbox?wait=25` (the live channel) and shows it at once. If the page was closed, it is shown when the page is opened, with a note that it arrived while the person was away. It is also in the conversation's transcript. |
| Telegram | The existing client sends it. |
| Console | The existing callback prints it. |

A person on a channel that is not running cannot be reached and is not an option. The inbox belongs
to the person, not to one tab, so a new tab finds it too.

## 9. Settings

| Setting | Default | Meaning |
|---|---|---|
| `life_enabled` | on | Whether it wakes at all. The one mood and the inbox work either way. |
| `life_wake_interval_seconds` | 900 | How often it may wake. The first wake is one interval after start. |
| `life_calls_per_hour` | 30 | A hard cap on the model calls its own life makes. |

Every model call a wake makes counts: the thought, the choice of tools, digestion, writing, each
review. The cap is checked before each request. When it is reached no request is made and no wake
starts until the hour has rolled. Chat turns have their own budgets and are not capped by it.

It does not wake while someone is talking to it, while the character is being archived, replaced or
restored, or without a model. A restored character goes on with its own life.

`proactive_idle_threshold`, `proactive_density_reference` and `proactive_recovery_seconds` still
load and decide nothing. `core/proactive.py` now only restates a made decision for the debug view.

## 10. Stored decisions

`willingness-1.6` decides nothing differently that a 1.5 record could hold: a 1.5 record has no wake
and none of the new intentions. A stored 1.4 or 1.5 decision run again gives the stored record,
field for field, with its own label (`tests/fixtures/decisions_willingness_1_4.json`,
`decisions_willingness_1_5.json`).

## Not done

- **A person's multi-step request does not become a plan.** The character can carry on a plan that
  exists, by its own choice, and its own pursuits span wakes. But nothing creates a plan from a new
  request: that needs the reading to report steps, which is a change to the reading contract.
- **A matter left open is settled only by the character getting back to it**, or by fading. A later
  turn in which the person gets what was put off does not settle it.
- **The unreachable old sweep** in `runtime/sessions/manager.py` (`_run_proactive` and the loop
  under it) is left in place. That file has other uncommitted work; the life loop returns before it.
- **No live run.** The day-long run on the owner's backend is the owner's to start.
