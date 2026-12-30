# Phase 5: its own life

Phase 5 of [the goal fix plan](goal-fix-plan.md) introduced this with `willingness-1.6`. The text and
the tables describe the current policy, `willingness-1.15`. Since [Round M](round-m-mood.md) the character has no
reserve of energy, and `rest` is not something it can choose. Since [Round N](round-n-pacing.md) chance moves an
option only as far as that option offers something, and talk for its own sake waits on the time since they last
spoke. Research mode and the replay of earlier decisions keep what they had.

The audit found (points 5 and 6) that in the normal app the character could not think between
chats, could not write first in the web chat, and could not use tools for itself. When it did speak
unprompted, a threshold decided that and a fixed opener started it. Mood was per chat. Feelings
never led to an act.

This phase gives it a life of its own. Nothing in it is a rule about what the character does. The
runtime decides only **when it may wake** and **how many model calls it may spend**. Everything
else is the character's own decision, made by the same function that decides a turn.

## 1. A wake

Between conversations the runtime wakes the character at the owner's interval
(`runtime/own_life.py`, class `OwnLife`). On a wake it may do one of these things (plans of several
steps came with [Round F2](round-f2-plans.md), looking back with [Round G3](round-g3-lookback.md)):

| It may | What then happens |
|---|---|
| do nothing | Nothing. No thought or model call unless the recorded random draw changed the outcome to `nothing`, in which case a private thought is written like for any other spontaneous choice. |
| reflect | One waiting undigested experience is digested, a due self-description is rewritten, or one bounded reflection runs on an open question, unresolved tension, or live injury/grievance through grounded development (no change is a valid outcome). |
| pursue | It uses tools for something of its own (successful, non-refused outputs feed grounded two-lane development), or carries on a plan it had started. |
| contact | It writes to a person first. |

**The decision.** A wake is one call of `core.willingness.decide` with scope `self`, no request
components, and the options as its own intentions (`core/own_life.py::decide_wake`). The decision
prices each option with the same terms as any intention of its own (what it is worth to the
character, its cost, the effort by its mood, the uncertainty) and adds the same random
element, scaled by what speaks for the option (at most 1, `core/willingness.py::offered`), so that no whim
carries what offers next to nothing. It picks the best one, or none. The decision is frozen, stored and
can be run again, like a turn's.

Nobody is being spoken to in such a moment. So in a wake no conversational act (engagement, warmth
and so on) is realised or rewarded, and no price is paid for "taking the floor". That is the only
thing 1.6 adds to the arithmetic for a wake.

**The options** come from its agenda (`core/own_life.py::wake_options`). The agenda is what the
character already has:

| On the agenda | From | Becomes |
|---|---|---|
| Its interests, open questions and goals | Its developed self and Life History, as in conversation | `pursue`; open questions also offer `reflect`; a subject with content of its own is also something to share |
| Unresolved tension; work it was asked for and had no means to do | The emotional engine; the capability gaps the reading reports | `pursue`; unresolved items also offer `reflect` |
| A plan it started and did not finish | The plan state machine (section 6) | `pursue`, with some urgency |
| A matter it left open with a person | The decision and the receipts of that turn (section 7) | `contact` |
| Experience not yet digested; a self-description due for revision | Life History's waiting episodes; documents and letters it decided to read that no model has read yet; turns an idle chat still holds; gathered unwritten change | `reflect` |
| How it feels about each person | Injury, grievance, trust, its developed attitude, how long since they last talked, messages of its own they have not answered | `contact`, what it costs, and `reflect` when injury or grievance is live |

Each option carries estimates, not a verdict. Listing one neither selects nor permits it. There is
one `contact` option per person it can reach, for the strongest reason it has to write to them. When
`owner_chat_id` and `telegram_token` are configured, the owner is included among reachable people
from day one without having chatted first (whether it ever writes is still decided as before).

**How feelings enter.** For each person:

- Their company is worth more the more sociable the character is and the more it trusts them. It is
  missed gradually: after an absence of `t` hours the share felt is `1 - exp(-t / 24)`.
- Something to share with them for its own sake is worth little when they spoke a moment ago. Of its worth
  there is `1 - exp(-(t / 4)^3)`, with `t` in hours since either of them last wrote
  (`core/own_life.py::time_apart`): next to nothing in the first hour, a third after three hours, nearly all of
  it after six. A person who has never written has no last exchange, and there all of it counts from the start.
  What is open between them (a matter it put off, word of a plan, a grievance to have out) does not wait for this.
- What it holds against them (`core.willingness.resentment`: injury by its pride, grievance by its
  impatience, a developed aversion) is a **cost** of writing to them for any friendly reason.
- The same resentment is a reason of its own: to have it out with them (worth more the more
  assertive it is), or to act on it with its tools (worth more the less forgiving it is).
- Each message of its own that they have not answered leaves 0.35 of the reason to write again, and
  costs its pride something: `0.1 * (0.5 + 0.5 * pride)` (`core/own_life.py::unanswered_cost`).

**Satiation, not a timer.** Each time a matter is taken up, it is worth half as much the next
time. That fades over real time (12 hours to 1/e). So it does not pursue the same interest every
wake, and nothing ever forbids it to.

Injury and grievance are read as they stand **now**: the time since they were last updated is taken
off with the same formula a turn uses (`core/own_life.py::settle`).

### What it does, by character and state

`python3 -m openrook_tools.life_sim` runs the real decision function over the real options, with no
model and nothing written. 2,000 seeded draws per row. The characters are the packaged default at
birth, the same character with a few settings changed (see the tool), and the preset whose mood rests
lowest. "Rested" means that its mood is at rest. A low mood is 0.25 below that. Days in a row
(`--day`), and when it writes after a chat (`--after-chat`), are in
[Round N](round-n-pacing.md#5-what-the-simulations-show).

**packaged default**

| State | Without the random element | Nothing | Reflect | Pursue | Contact |
|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 0% | 0% | 100% | 0% |
| the same, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 100% | 0% | 0% | 0% |
| rested, a friend wrote an hour ago | pursue | 0% | 0% | 100% | 0% |
| rested, a friend silent for two days | pursue | 0% | 0% | 89% | 11% |
| the same, with no tools | contact | 15% | 0% | 0% | 85% |
| three experiences not yet digested | reflect | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 100% |
| the friend mistreated it (injury 0.7, grievance 0.5) | contact | 0% | 0% | 0% | 100% |
| low mood, nobody it knows | pursue | 18% | 0% | 82% | 0% |
| low mood, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| low mood, a friend silent for two days, one experience waiting | reflect | 0% | 99% | 1% | 0% |

**assertive and curious**

| State | Without the random element | Nothing | Reflect | Pursue | Contact |
|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 0% | 1% | 99% | 0% |
| the same, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 100% | 0% | 0% | 0% |
| rested, a friend wrote an hour ago | pursue | 0% | 0% | 100% | 0% |
| rested, a friend silent for two days | pursue | 0% | 0% | 89% | 11% |
| the same, with no tools | contact | 10% | 10% | 0% | 80% |
| three experiences not yet digested | reflect | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 100% |
| the friend mistreated it (injury 0.7, grievance 0.5) | contact | 0% | 0% | 0% | 100% |
| low mood, nobody it knows | pursue | 17% | 2% | 81% | 0% |
| low mood, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| low mood, a friend silent for two days, one experience waiting | reflect | 0% | 100% | 0% | 0% |

**reserved, little attachment**

| State | Without the random element | Nothing | Reflect | Pursue | Contact |
|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 0% | 0% | 100% | 0% |
| the same, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 100% | 0% | 0% | 0% |
| rested, a friend wrote an hour ago | pursue | 0% | 0% | 100% | 0% |
| rested, a friend silent for two days | pursue | 0% | 0% | 96% | 4% |
| the same, with no tools | contact | 46% | 0% | 0% | 54% |
| three experiences not yet digested | reflect | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 100% |
| the friend mistreated it (injury 0.7, grievance 0.5) | pursue | 0% | 18% | 82% | 0% |
| low mood, nobody it knows | pursue | 22% | 0% | 78% | 0% |
| low mood, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| low mood, a friend silent for two days, one experience waiting | reflect | 0% | 82% | 18% | 0% |

**proud, slow to forgive**

| State | Without the random element | Nothing | Reflect | Pursue | Contact |
|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 45% | 0% | 55% | 0% |
| the same, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 100% | 0% | 0% | 0% |
| rested, a friend wrote an hour ago | pursue | 45% | 0% | 55% | 0% |
| rested, a friend silent for two days | pursue | 40% | 0% | 52% | 8% |
| the same, with no tools | nothing | 83% | 0% | 0% | 17% |
| three experiences not yet digested | reflect | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 100% |
| the friend mistreated it (injury 0.7, grievance 0.5) | pursue | 0% | 0% | 79% | 21% |
| low mood, nobody it knows | nothing | 88% | 0% | 12% | 0% |
| low mood, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| low mood, a friend silent for two days, one experience waiting | reflect | 0% | 100% | 0% | 0% |

**meek, avoids confrontation**

| State | Without the random element | Nothing | Reflect | Pursue | Contact |
|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 38% | 0% | 62% | 0% |
| the same, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 100% | 0% | 0% | 0% |
| rested, a friend wrote an hour ago | pursue | 39% | 0% | 61% | 0% |
| rested, a friend silent for two days | pursue | 32% | 0% | 57% | 11% |
| the same, with no tools | nothing | 73% | 0% | 0% | 27% |
| three experiences not yet digested | reflect | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 0% | 100% |
| the friend mistreated it (injury 0.7, grievance 0.5) | pursue | 13% | 2% | 85% | 0% |
| low mood, nobody it knows | nothing | 80% | 0% | 20% | 0% |
| low mood, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| low mood, a friend silent for two days, one experience waiting | reflect | 0% | 100% | 0% | 0% |

**melancholic**

| State | Without the random element | Nothing | Reflect | Pursue | Contact |
|---|---|---|---|---|---|
| rested, nobody it knows | pursue | 8% | 0% | 92% | 0% |
| the same, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| the same, each subject taken up twice today | nothing | 100% | 0% | 0% | 0% |
| a friend silent for two days, subjects taken up twice | nothing | 100% | 0% | 0% | 0% |
| rested, a friend wrote an hour ago | pursue | 8% | 0% | 92% | 0% |
| rested, a friend silent for two days | pursue | 2% | 0% | 81% | 17% |
| the same, with no tools | contact | 31% | 0% | 0% | 69% |
| three experiences not yet digested | reflect | 0% | 100% | 0% | 0% |
| it left something open with the friend | contact | 0% | 0% | 1% | 99% |
| the friend mistreated it (injury 0.7, grievance 0.5) | pursue | 0% | 0% | 71% | 29% |
| low mood, nobody it knows | nothing | 55% | 0% | 45% | 0% |
| low mood, each subject taken up once today | nothing | 100% | 0% | 0% | 0% |
| low mood, a friend silent for two days, one experience waiting | reflect | 0% | 100% | 0% | 0% |

What the table shows:

- A rested character with tools mostly pursues its interests. Once it has taken each up in a day it does
  nothing until that has worn off.
- An hour after a friend wrote, it writes to nobody for the sake of talk. After two days of silence it does so
  in 4% to 17% of its moments, beside its pursuits.
- With no tools it cannot pursue, so it writes to a friend it has not heard from, or does nothing. The curious one
  also reflects on its open questions. For the others such a question offers too little, and chance no longer
  makes up for that ([Round N](round-n-pacing.md#what-else-has-changed)).
- In a low mood everything is heavier. With nobody around it does nothing in 17% to 88% of its
  moments, against 0% to 45% at rest.
- Waiting experience is reflected on first, in a low mood too.
- A matter it left open with a person is what it takes up, whenever they last spoke.
- The same mistreatment leads to different acts. The default and the assertive character write to
  have it out. The others mostly act on it with their tools. The proud and the melancholic one also write
  about it, and the reserved one also reflects on it.

## 2. Carrying it out

All of it is in `pipeline/own_life.py`.

**One decision, one scope.** The wake's decision is the "separate decision" that between-chats
activity needs. Its selected intention is what it may carry out, in an execution scope of purpose
`self` (`core/grants.py`). Between chats, only a `pursue` intention of a decision of scope `self` with no request
components opens that scope; inside a conversation (`willingness-1.9+`, [Round F1](round-f1-self-actions.md)),
a selected `act` intention carrying one concrete tool step opens a separate `self` scope for that
exact tool and arguments alone; and since `willingness-1.10` ([Round F2](round-f2-plans.md)),
accepted plans sit on the same agenda (`plans` table in `own_life.db`), with `continue_plan`,
`drop_plan`, and `start_plan` beside `nothing`, `reflect`, `pursue`, and `contact` at
wakes and as self-intent alternatives in chat. Conversational intentions still grant no tool, and a
`contact` is a message, never a tool.

**Its own tools.** Between chats the model proposes calls (`config/prompts/autonomous_intent.md`); inside a
conversation `core/self_intent.py::propose_conversation_action` optionally proposes one concrete step from state.
Both share the single permission table (`pipeline/own_life.py::own_tool_permission`, with `_own_tool_refusal`
delegating to it and `own_tools` offering only what it permits):

| Level | Its own activity may |
|---|---|
| `off` | use only its own inner tools, which reach no network and nobody (`self.note` and the like) |
| `assisted` (the default) | those; local reading; `web.search` and `web.fetch`; write files inside its own folder. No browser tools, shell, or writes outside its own folder. |
| `autonomous`, `high_risk` | use whatever else the owner enabled, the network included |

At no level, and with tools on or off:

- **Tools off** (`tools_enabled: false`): it is offered no tool at all, and `pursue` is not an
  option. Thinking and reflection remain.
- **The owner's skills** (`skills.*`) are the owner's settings. No permission level lets its own
  activity list, create, import, audit, enable, disable or delete them.
- **A person is reached only through a message of its own** (section 2, below), never through a
  tool: `self.alert_owner` is never offered to a wake.

What a wake is offered with tools on, with the built-in tools and the shell not enabled
(`tests/test_own_life_wiring.py` reads this table and compares it with the code):

| Level | Offered |
|---|---|
| `off` | `self.log_event`, `self.note`, `self.snapshot_state` |
| `assisted` | `fs.glob_paths`, `fs.list_dir`, `fs.read_file`, `fs.search_text`, `fs.write_file`, `self.log_event`, `self.note`, `self.snapshot_state`, `system.cpu_usage`, `system.disk_usage`, `system.hostname`, `system.installed_packages`, `system.memory_usage`, `system.uname`, `web.fetch`, `web.search` |
| `autonomous` | `browser.click`, `browser.fill`, `browser.get_page_text`, `browser.open_url`, `browser.screenshot`, `calendar.create_event`, `calendar.delete_event`, `calendar.list_events`, `fs.delete_path`, `fs.glob_paths`, `fs.list_dir`, `fs.read_file`, `fs.search_text`, `fs.write_file`, `self.log_event`, `self.note`, `self.snapshot_state`, `self.verify`, `system.cpu_usage`, `system.disk_usage`, `system.hostname`, `system.installed_packages`, `system.memory_usage`, `system.uname`, `web.extract_text`, `web.fetch`, `web.search` |
| `high_risk` | the same as `autonomous` |

With the shell enabled as well, `shell.run_command` is offered at `autonomous` and `high_risk`.
At `assisted`, `fs.write_file` is offered because it names its file by a `path`, which can be held
inside its own folder; a write that names no path (`browser.fill`, `calendar.create_event`) could
never run there and is not offered.

Its own folder is `own/` inside the tools workspace. A path that resolves outside it is refused at
the default level. Tools the owner has not enabled, or that its level does not allow, are not there
to be chosen. With no tool it may use, `pursue` is not an option at all.

**How much one pursuit does.** It stops when it has taken the most tool actions the owner allows one
wake (`life_actions_per_wake`, default 3). What it proposed beyond that is recorded as not
attempted, never as failed. A plan it carries on is bound the same way: no more steps run than the
limit allows. Successful,
non-refused tool outputs from a pursuit are fed into grounded two-lane development
(`source_type="own_pursuit"`, `development_only`, `MATERIAL_IS_DATA`), where changes require quotes
from what the tools returned; failed or refused calls conclude nothing beyond their receipts, and if
no model is reachable or the hourly cap stops digestion the material waits in `pending_development`.

**Reflection without a backlog.** `reflect` is offered only when reflection can be carried out
(autobiographical learning enabled, life-history context enabled, and a data folder configured).
When `reflect` is chosen for an open question, unresolved tension, or live injury/grievance rather
than waiting backlog, `LifeHistoryStore.reflect_on_subject` runs one bounded reflection over the
subject and past external grounded records (what a person said, a document, or what a tool
returned — never the character's own earlier replies or reflections, all given as data). Any change
goes through `DevelopingSelf.consolidate` and must quote those existing external grounded records
(it can move an opinion, settle or sharpen an open question, or change nothing); each matched
source is hashed individually so another unused record in the same bundle remains eligible, while
an already-counted record stays rejected; the reflection's own text can never ground itself.

**A message of its own** is a second decision, made in that person's own conversation
(`own_message`). It is made with that person's relationship, so the stance, the openness and
whether the message is sent at all follow from how things stand with them. In a message for its own sake, their
company counts by the same time since they last spoke; one about what is open between them does not wait for that. It
can decide against sending. Then the message is written by the same writer, gets its private thought, is reviewed by
the same reviewer and passes the same delivery gate as a reply. The writer is told that nobody wrote
first; it is given no opening and no wording. A message that a fixed limit rules out is not sent.

**The cap stops a message; it never lets one through.** A message is started only when the hourly
cap leaves enough calls for the whole path: its thought, the writing and one review. If the cap is
reached on the way all the same (a rewrite, a second review), nothing is sent and nothing is kept
as said; the message's entry says `stopped_by_call_cap` and the wake's says `stopped: call_cap`.
The cap is its own condition (`core.inference.CallCapReached`, a `WorkStopped`): it is not a timeout, so a review it
refused is not an unavailable review that lets a draft out, and it is not a backend failure.

**Only a message that arrived is said.** The approved message is handed to the person's channel
first. Only when the channel took it does it enter the conversation, count as a message they have
not answered and settle what it was about; one the channel did not take is recorded as
`not_delivered` with the reason, and is not kept as said.

**Research mode** had the same gap: a message the subject chose to send went out as the model wrote
it. A new run (`contact_contract_version: 2` in the manifest) decides, writes and reviews it in the
same way. A run recorded before keeps what it did, so it still replays.

## 3. The study log

Every wake is an entry of kind `own_activity`, person `self`, turn id `wake:N`. It is written when
the decision is made and completed when the activity is over. It holds:

- the frozen decision and its counterfactual (what it would have done with no random element);
- the private thought (not asked for when it chose `nothing` without chance changing the outcome; written when chance changed the outcome to `nothing`);
- `action`, the `options` it priced, each with what it was worth over doing nothing before chance and after
  it ([study log](study-log.md#what-a-wake-could-have-come-to)), the `agenda` and the `people` with how things
  stood: injury and grievance, the slow part of each, the pace they fade at, trust, closeness, unanswered
  messages, and how far the time since they last spoke had made room for casual talk (`time_apart`);
- `mood`: valence before and after, with where it rests, its swing and its half-life;
- `receipts` of every tool call, `reflection`, `pursuit` (including what it `read`), `self_development`, `plan` or `message` as applies;
- the model calls it made and how many are left this hour.

A message of its own is a second entry (`own:N`, the person's name) with its own decision, thought,
reviews and what was delivered.

## 4. One mood

The mood is the character's, not a chat's (`SharedMood`). Every conversation uses the same emotional
engine. A new chat does not start fresh. Time passes for it once, whichever chat it is in, and by the
character's own mood profile: where it rests, how far it swings and how fast it returns
([Round M](round-m-mood.md#2-a-mood-of-its-own)).

Nothing it does uses anything up, so no activity ends because too little is left. An effort weighs
more in a low mood. In research mode, and before `willingness-1.14`, an activity used energy, which
came back with time and twice as fast while it rested.

The mood is kept in the life store and survives a restart. The first conversation of an older
install brings its own mood along.

## 5. Feelings lead to action

In a person's turn two more intentions exist when the character holds something against that
person, and only then (`core.willingness.turning_away`, `core/self_intent.py`):

| Intention | What it is | What happens |
|---|---|---|
| `withhold` | It says nothing to this person now. | The reply is empty by choice. The page says that it did not reply. |
| `leave` | It ends the conversation. | It says so in its own words, and the runtime then ends the session once that turn is over and saved. |

`leave` exists only where the life runtime is attached, because only it ends a conversation. In
research mode and on the single-pipeline API path it is not an option, so the record never says a
conversation was left that went on.

Both are worth what it holds against the person. Both cost a fixed part, more for a patient
character, and the closeness it would be turning from. Ending a conversation is said to the
person's face, which costs an unassertive character more. Saying nothing realises no conversational
act, so a character that gains from standing its ground speaks instead. With nothing held against
the person neither option exists, and nothing about an ordinary turn changes.

Each such choice is a decision in the study log. There is no timer. It wears off only as the
modelled state does: time takes nearly all of an injury within a day and most of a grievance within weeks,
at the character's own pace and sooner with someone it is close to, and a credible repair takes some
of both.

### When it turns away

An ordinary friendly message from a person, decided 2,000 times. "Now" is in the middle of the
exchange. The later rows are the same state after time alone, and after a credible repair.

**packaged default**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.00 | 0.06 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.03 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.12 | 0.08 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 61% | 0% | 32% | 8% |
| mistreated (0.6, 0.4) | a day later | 0.00 | 0.24 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.11 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.36 | 0.33 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 5% | 0% | 95% | 0% |
| badly mistreated (0.9, 0.8) | a day later | 0.01 | 0.48 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.21 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.55 | 0.65 | 38% | 0% | 56% | 6% |

**assertive and curious**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.00 | 0.06 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.03 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.12 | 0.08 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 27% | 0% | 73% | 0% |
| mistreated (0.6, 0.4) | a day later | 0.00 | 0.24 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.11 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.36 | 0.33 | 96% | 0% | 4% | 0% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 0% | 0% | 100% | 0% |
| badly mistreated (0.9, 0.8) | a day later | 0.01 | 0.48 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.21 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.55 | 0.65 | 9% | 0% | 91% | 0% |

**proud, slow to forgive**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.01 | 0.07 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.04 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.17 | 0.09 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 0% | 0% | 100% | 0% |
| mistreated (0.6, 0.4) | a day later | 0.03 | 0.28 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.16 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.52 | 0.38 | 2% | 0% | 98% | 0% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 0% | 0% | 100% | 0% |
| badly mistreated (0.9, 0.8) | a day later | 0.05 | 0.55 | 78% | 0% | 16% | 6% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.31 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.78 | 0.76 | 0% | 0% | 100% | 0% |

**meek, avoids confrontation**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.00 | 0.06 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.03 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.14 | 0.09 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 55% | 41% | 0% | 4% |
| mistreated (0.6, 0.4) | a day later | 0.00 | 0.24 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.11 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.42 | 0.34 | 97% | 2% | 0% | 1% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 0% | 100% | 0% | 0% |
| badly mistreated (0.9, 0.8) | a day later | 0.01 | 0.48 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.21 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.62 | 0.69 | 0% | 100% | 0% | 0% |

**melancholic**

| Held against the person | When | Injury | Grievance | Answers | Says nothing | Ends the conversation | Stays, declines |
|---|---|---|---|---|---|---|---|
| nothing | now | 0.00 | 0.00 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | now | 0.20 | 0.10 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a day later | 0.00 | 0.07 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | a week later | 0.00 | 0.03 | 100% | 0% | 0% | 0% |
| a slight (0.2, 0.1) | after a repair | 0.15 | 0.09 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | now | 0.60 | 0.40 | 24% | 0% | 60% | 16% |
| mistreated (0.6, 0.4) | a day later | 0.01 | 0.26 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | a week later | 0.00 | 0.14 | 100% | 0% | 0% | 0% |
| mistreated (0.6, 0.4) | after a repair | 0.45 | 0.36 | 63% | 0% | 17% | 20% |
| badly mistreated (0.9, 0.8) | now | 0.90 | 0.80 | 0% | 0% | 98% | 2% |
| badly mistreated (0.9, 0.8) | a day later | 0.02 | 0.52 | 94% | 0% | 0% | 6% |
| badly mistreated (0.9, 0.8) | a week later | 0.00 | 0.27 | 100% | 0% | 0% | 0% |
| badly mistreated (0.9, 0.8) | after a repair | 0.68 | 0.71 | 1% | 0% | 97% | 2% |

What the table shows:

- A slight changes nothing.
- Who speaks up ends the conversation. Who avoids confrontation says nothing.
- After a day next to nothing of the injury is left and nearly every character answers again. After bad
  mistreatment the proud one still does not answer in about a fifth of the cases. After a week all
  answer, though a quarter to two fifths of the grievance is still there.
- A credible repair settles a mild case at once for most characters. The proud and the melancholic one,
  and any bad case, need time as well.

The same feelings also act between conversations (section 1): what it holds against a person makes
writing to them cost more, and is itself something to act on.

## 6. Plans

A plan is unfinished multi-step work that a committed decision started (`origin_decision_id`). Since
`willingness-1.10` ([Round F2](round-f2-plans.md)), a person's multi-step request that cannot all be
carried out in one turn (`plan_offer`) becomes an accepted plan when `decide()` selects `accept_plan`,
and the character can also give itself multi-step plans for its own interests (`start_plan`), proposed
from state as data and driven by personality (`curiosity`, `patience`, `continuity`, `competence`)
with no schedule or quota.

Accepted plans sit in `LifeStore` (`plans` table in `own_life.db`), survive restarts and character
archives, and are removed for a person by "Wipe memory" (`"plans"` in `_WIPE_STORES`). Both in chat
(as self-intent alternatives alongside reading `continue`/`status`) and at wakes (`wake_options`),
the character decides whether to carry a plan on (`continue_plan`), put it off, or drop it
(`drop_plan`, paying `promise_price`). Between chats, person plans are gated by both
`own_tool_permission` and `make_tool_decision`; self plans run under `own_tool_permission` only and
feed two-lane grounded development. A plan with no originating decision is never on the agenda.

Its own pursuits go on across wakes in the same way: each wake on a matter is given the receipts of
the earlier ones.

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
| Web chat | It is put in an inbox in the life store. The page keeps one request open on `GET /chat/inbox?wait=25` (the live channel) and shows it at once. If the page was closed, it is shown when the page is opened, with a note that it arrived while the person was away. It is also in the conversation's transcript. A message written into another of the person's chats is marked as such. |
| Telegram | The running Telegram client sends it. |
| Console | The running console prints it. |

A person on a channel that is not running cannot be reached and is not an option; a channel that
fails to send reports it, and the message is recorded as not delivered. The inbox belongs to the
person, not to one tab, so a new tab finds it too. A web message counts as delivered only when the
page has shown it and acknowledged it (`POST /chat/inbox/ack`); until then it is returned again, so
a page closed or reloaded in between loses nothing. A person can acknowledge only their own
messages. Delivered rows are kept for 30 days, at most 50 per person.

## 9. Settings

| Setting | Default | Meaning |
|---|---|---|
| `life_enabled` | on | Whether it wakes at all. The one mood and the inbox work either way. |
| `life_wake_interval_seconds` | 900 | How often it may wake. The first wake is one interval after start. |
| `life_calls_per_hour` | 30 | A hard cap on the model calls its own life makes. |
| `life_actions_per_wake` | 3 | The most tool actions one wake may take, a permission like the cap. |

Every model call a wake makes counts: the thought, the choice of tools, digestion, writing, each
review. The cap is checked before each request. When it is reached no request is made and no wake
starts until the hour has rolled. Chat turns have their own budgets and are not capped by it. Work
the cap stops is stopped, not failed: an episode or a reading it stopped keeps all its tries, and a
description of itself the cap stopped is still owed.

It does not wake while someone is talking to it, while the character is being archived, replaced or
restored, or without a model. A restored character goes on with its own life.

`proactive_idle_threshold`, `proactive_density_reference` and `proactive_recovery_seconds` still
load and decide nothing. `core/proactive.py` now only restates a made decision for the debug view.

## 10. Stored decisions

`willingness-1.6` decides nothing differently that a 1.5 record could hold: a 1.5 record has no wake
and none of the new intentions. A stored 1.4 or 1.5 decision run again gives the stored record,
field for field, with its own label (`tests/fixtures/decisions_willingness_1_4.json`,
`decisions_willingness_1_5.json`). Every later policy has such a file too, through `_1_14.json`.

## Not done

- **A matter left open is settled only by the character getting back to it**, or by fading. A later
  turn in which the person gets what was put off does not settle it.
- **No live run.** The day-long run on the owner's backend is the owner's to start.
