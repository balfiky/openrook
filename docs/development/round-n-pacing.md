# Round N: dislikes, chance and pacing

Round N (`willingness-1.15`) changes four things about what a character turns down and what it does of its own
accord, in ordinary mode:

1. A dislike is a cost, paid once, for what really brings its subject about. Talk that only names it costs nothing,
   and nothing is done for the sake of a dislike. A part that was declined says what counted against it.
2. Chance moves what it does with a moment of its own, and its interest in the person, only as far as that option
   offers something.
3. Talk for its own sake waits on the time since they last spoke. What is open between them does not.
4. Interest in the person wears off within a conversation and is fresh again in the next one.

None of this is a timer, a cooldown, a quota or a threshold, and the owner gets no new setting.

**Research mode** stays on `willingness-1.6` with its prompts, records and behaviour. A decision stored under an
earlier policy replays field for field under that policy (`tests/fixtures/decisions_willingness_1_4.json` through
`_1_15.json`).

The features are in `core/policy_versions.py`: `DISLIKE_ONCE`, `MEASURED_CHANCE`, `TIME_APART` and `INTEREST_WANES`.

## 1. A dislike costs once

Until now a part of a message that only mentioned something the character dislikes was charged the whole of that
dislike, as if it had been asked to do it. The same dislike could then carry an intention of its own against the
part (`decline` or `defer`), worth as much as the dislike is strong. Talk about a disliked subject was turned down
for having been named.

What a dislike costs now, as a share of its strength:

| The part | What the reading says of the dislike | Before | Now |
|---|---|---|---|
| conversation | the part names it (`evidence_refs`) | all | nothing |
| conversation | an effect `e` above 0: the part brings it about | `e` | `e * (1 - uncertainty)` |
| task or role | the part names it | all | all |
| task or role | an effect `e` above 0 | `e` | `e` |
| any | an effect of 0 or below | nothing | nothing |

- **Once.** The reading also estimates what a part costs the character (`character_cost`), which is the same thing
  again. In talk, only as much of that as exceeds the price of the dislike is added
  (`core/willingness.py::_component_terms`).
- **Work it dislikes costs what it did.** A task that names the dislike, or that brings most of it about, is refused as
  before. The `decline` that stood against it on top of that price is gone, so work that brings only part of a dislike
  about is weighed by that part. With an effect of 0.3 on what it dislikes most, all five presets used to refuse an
  ordinary task, and now all but the operator take it on. With 0.7 they refuse it still, unless chance steps in.
- **No ground for an intention.** An aversion earns nothing for acting against its subject. No `decline` is offered
  any more, and a dislike is left out of what any other intention rests on. One that then rests on nothing is not
  offered (`core/self_intent.py::conversation_proposals`). A competing interest, an opinion or a taste still carries
  a `defer`, a `redirect` or a `disagree`. The kind `decline` stays in the code for stored decisions, and the reader
  is no longer told that a `defer` can rest on a dislike.

### What a part was declined for

Each part the character chose to decline holds `declined_for` in the frozen decision: the names of what counted
against it, heaviest first. Where the same decision without chance takes the part on, chance alone declined it. The
list is then empty, whatever else there was to the part, and nobody is given a reason that was not one. Otherwise the
heaviest costs are taken off one by one until the part would have been taken on, and those are the names. What chance
took off has its place among them by its size and is never named: the draw of the part itself, of what it chose in
the place of the part, and of the plan the part would have come with. A part it took on holds no list, and neither
does work that nothing within its reach could do (`core/willingness.py::_counted_against`).

| Name | What counted against the part |
|---|---|
| a setting or a record, such as `honesty` or `self:preferences:flattery` | what the part goes against, or a dislike it brings about |
| `effort`, `uncertainty`, `risk` | how heavy, how unclear or how risky the part is |
| `user_cost`, `character_cost` | what the part would cost the person, or the character. A dislike that work names accounts for no more of the latter than its own strength |
| `personal_attitude` | how it regards the person |
| `standing`, `whose_say` | a place below the person, or handing over the say |
| `interaction_cost`, `relationship:held_against` | what it holds against the person: in dealing with them at all, or as the ground on which it said nothing or left |
| `competing_interests` | what else it has in hand |
| `plan_effort`, `plan_length`, `unfinished_plans` | the plan the part would have come with |
| any other record or `state:mood` | the ground of what it chose to do in the place of this part |

- **The writer** gets the list with the part, in the private controls and in the current turn, and one describing
  line. A part whose reasons the character conceals comes without them, and a record that is withheld for one part is
  not named as the reason for another. A part that is left without a name by that comes without the list, since an
  empty one would say that only chance declined it (`core/dual_process/generator.py::_declined_for`).
- **The reviewer** gets the whole list as background. It is no rule, and a draft that gives no reason breaks nothing.
- **The owner** sees it on the Study page, in the column "Declined for".

## 2. Chance by what an option offers

The random element is one number in [-1, 1] for each option, times `0.46 * spontaneity * (0.5 + arousal)`. At a wake
every option used to get that in full. An option worth less than doing nothing was then carried through sooner or
later, and sooner the more often the character woke: with a wake every five minutes it wrote to a friend within
minutes of a chat. Now

    chance  = number * 0.46 * spontaneity * (0.5 + arousal) * offered
    offered = min(1, sum of what speaks for the option)            (core/willingness.py::offered)

This holds for every option of a wake and, in a conversation, for interest in the person. Everything else in a
conversation keeps the chance it had: the parts of a message, the stance, a subject of its own, a step or a plan of
its own. Openness already has its chance scaled in the same way, by what is at stake.

The gate before the optional call for a plan of its own goes by the same chance, for the plan and for each option it
competes with (`core/self_intent.py::should_propose_own_plan`), so that no call is spent on a plan the decision could
not start.

## 3. Talk for its own sake

    time_apart = 1 - exp(-(hours / 4) ^ 3)            (core/own_life.py::time_apart)

| Hours since they last spoke | 0.5 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Room for casual talk | 0.00 | 0.02 | 0.12 | 0.34 | 0.63 | 0.86 | 0.97 |

- **What it scales.** The worth of something to share with a person at a wake, and in the message itself, which is a
  second decision, the worth of the person's company (`DecisionState.time_apart`). Without the second, company they
  had a moment ago would still speak for sending it.
- **What it leaves alone.** A matter left open with the person, word of a plan that is finished or stuck, and a hurt
  to have out are worth what they were, a minute after they spoke as well, and so is the company in a message about
  one of them (`core/own_life.py::about_something_open`).
- **Whose clock.** It counts from whichever of them wrote last, in any chat with that person
  (`RelationshipMemory.last_exchange`, `Person.own_message_age`). A message of its own that nobody has answered was
  talk as well. Of several chats with one person the one that either of them used last counts, so a chat that was only
  opened does not hide that message (`core/own_life.py::latest_by_relationship`).
- **Someone who has never written.** There is no last exchange that a message could follow too soon, so the factor is
  1 (`Person.spoken`), and a first message waits for nothing. An absence of 0 hours used to stand for both.
- **No waiting period.** The curve is smooth and rises with real time. It makes such talk worth less while the last of
  it is fresh and forbids nothing.

## 4. Interest in the person

    interest_left      = 0.5 ^ (times it has taken an interest in this conversation)
    unknown            = (1 - familiarity) * interest_left
    interest_in_person = 0.5 * (caring + curious) / 2 * (1 - injury) * (1 - grievance)
                         * (unknown + 0.5 * affiliation * interest_left)

What is still unknown of the person was halved each time already ([Round H4](round-h4-talk.md#interest-in-the-person)).
What a warm message is worth following up for was not, and chance was full-sized, so the interest went on in about
half of all turns. Now both parts wear off and chance with them. The count belongs to the conversation: the next one
starts afresh, and only familiarity carries over.

## 5. What the simulations show

Every simulation runs the real decision functions with seeded draws, without a model. The commands print the current
policy; `--policy willingness-1.14` prints the one before. Tests compare some rows of each table with what the
tools print. `melancholic` is the sensitive realist.

### After a chat

`python3 -m openrook_tools.life_sim --after-chat` (40 chats for each row). A friend has just been talking with it
(trust 0.6) and then stays silent for 24 hours. It wakes at the interval in the second column, with tools and with its
own interests to pursue. A message counts when the second decision sends it as well.

`willingness-1.14`:

| Character | Wakes every | First message within 30 min | First message (median) | Second within 2 h | Second within 6 h | Messages in 24 h | Most | Pursuits a day |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| steady | 5 min | 92% | 0.2 h | 0% | 0% | 1.0 | 1 | 12.0 |
| steady | 15 min | 32% | 0.7 h | 0% | 0% | 1.0 | 1 | 11.0 |
| steady | 60 min | 12% | 1.9 h | 0% | 0% | 1.0 | 1 | 8.1 |
| operator | 5 min | 95% | 0.2 h | 0% | 0% | 1.0 | 1 | 6.4 |
| operator | 15 min | 45% | 0.6 h | 0% | 0% | 1.0 | 1 | 6.0 |
| operator | 60 min | 10% | 2.5 h | 0% | 0% | 1.0 | 1 | 5.1 |
| researcher | 5 min | 95% | 0.2 h | 57% | 92% | 2.0 | 2 | 14.8 |
| researcher | 15 min | 40% | 0.6 h | 15% | 52% | 2.0 | 2 | 13.2 |
| researcher | 60 min | 2% | 2.5 h | 2% | 10% | 1.4 | 2 | 9.8 |
| mentor | 5 min | 100% | 0.1 h | 100% | 100% | 2.0 | 2 | 23.2 |
| mentor | 15 min | 78% | 0.3 h | 78% | 100% | 2.0 | 2 | 19.6 |
| mentor | 60 min | 18% | 1.4 h | 12% | 50% | 2.0 | 2 | 12.8 |
| melancholic | 5 min | 100% | 0.2 h | 0% | 0% | 1.0 | 1 | 8.3 |
| melancholic | 15 min | 52% | 0.5 h | 0% | 0% | 1.0 | 1 | 7.8 |
| melancholic | 60 min | 10% | 2.3 h | 0% | 0% | 1.0 | 1 | 6.1 |

`willingness-1.15`:

| Character | Wakes every | First message within 30 min | First message (median) | Second within 2 h | Second within 6 h | Messages in 24 h | Most | Pursuits a day |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| steady | 5 min | 0% | 4.5 h | 0% | 0% | 1.0 | 1 | 6.0 |
| steady | 15 min | 0% | 4.7 h | 0% | 0% | 1.0 | 1 | 6.0 |
| steady | 60 min | 0% | 5.5 h | 0% | 0% | 1.0 | 1 | 5.8 |
| operator | 5 min | 0% | 6.3 h | 0% | 0% | 1.0 | 1 | 3.9 |
| operator | 15 min | 0% | 7.2 h | 0% | 0% | 1.0 | 1 | 3.2 |
| operator | 60 min | 0% | 10.5 h | 0% | 0% | 1.0 | 1 | 3.0 |
| researcher | 5 min | 0% | 4.1 h | 0% | 0% | 1.0 | 1 | 9.3 |
| researcher | 15 min | 0% | 4.3 h | 0% | 0% | 1.0 | 1 | 8.9 |
| researcher | 60 min | 0% | 5.0 h | 0% | 0% | 1.0 | 1 | 7.6 |
| mentor | 5 min | 0% | 3.0 h | 0% | 0% | 1.0 | 1 | 12.0 |
| mentor | 15 min | 0% | 3.2 h | 0% | 0% | 1.0 | 1 | 11.8 |
| mentor | 60 min | 0% | 4.1 h | 0% | 0% | 1.0 | 1 | 9.8 |
| melancholic | 5 min | 0% | 4.9 h | 0% | 0% | 1.0 | 1 | 4.2 |
| melancholic | 15 min | 0% | 5.1 h | 0% | 0% | 1.0 | 1 | 4.0 |
| melancholic | 60 min | 0% | 6.1 h | 0% | 0% | 1.0 | 1 | 3.8 |

- Nobody is written to in the first half hour. The first message comes after 3.0 to 6.1 hours. For the operator, the
  least sociable of the five, it is 6.3 to 10.5 hours.
- How often it wakes matters less than it did. From five minutes to an hour between wakes the median moves by 0.9 to
  1.2 hours, and by 4.2 for the operator, whose reason to write is only just worth its effort. Before, the first
  message came within the first few wakes, whatever their interval.
- A friend who does not answer gets one message a day, and no second one within six hours.
- It pursues what is its own 3 to 12 times a day, half to three quarters as often as before
  ([below](#what-else-has-changed)).

### Someone who has never written

The same with `--stranger`: the character could reach them from the start, as it can the owner on a new install.

| Character | Wakes every | First message within 30 min | First message (median) | Second within 2 h | Second within 6 h | Messages in 24 h | Most | Pursuits a day |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| steady | 5 min | 98% | 0.2 h | 0% | 0% | 1.0 | 1 | 6.0 |
| steady | 15 min | 32% | 0.6 h | 0% | 0% | 1.0 | 1 | 6.0 |
| steady | 60 min | 0% | 2.1 h | 0% | 0% | 1.0 | 1 | 5.8 |
| operator | 5 min | 0% | never | 0% | 0% | 0.0 | 0 | 3.8 |
| operator | 15 min | 0% | never | 0% | 0% | 0.0 | 0 | 3.1 |
| operator | 60 min | 0% | never | 0% | 0% | 0.0 | 0 | 3.0 |
| researcher | 5 min | 100% | 0.2 h | 0% | 0% | 1.0 | 1 | 9.4 |
| researcher | 15 min | 15% | 0.6 h | 0% | 0% | 1.0 | 1 | 8.9 |
| researcher | 60 min | 0% | 2.6 h | 0% | 0% | 1.0 | 1 | 7.7 |
| mentor | 5 min | 100% | 0.1 h | 0% | 0% | 1.0 | 1 | 12.0 |
| mentor | 15 min | 75% | 0.4 h | 0% | 0% | 1.0 | 1 | 11.9 |
| mentor | 60 min | 15% | 1.3 h | 0% | 0% | 1.0 | 1 | 9.7 |
| melancholic | 5 min | 72% | 0.3 h | 0% | 0% | 1.0 | 1 | 4.2 |
| melancholic | 15 min | 18% | 0.8 h | 0% | 0% | 1.0 | 1 | 4.0 |
| melancholic | 60 min | 2% | 3.9 h | 0% | 0% | 1.0 | 1 | 3.9 |

- Four of the five write first about as soon as they did under `willingness-1.14`, and none of them a second time that
  day. Before, the mentor did.
- **The operator does not write first to a stranger.** Before, it did within hours, by chance alone: such a message is
  worth 0.06 less to it than doing nothing, and chance now moves it by at most 0.05. It does write to someone who has
  written to it.

### Interest in the person, in a whole chat

`python3 -m openrook_tools.talk_sim --chat --chats 20`. A chat of 30 turns opens with a greeting, and then the person
tells of their day, asks something or asks about the character's own subject. The columns are how many of the 30
turns brought an interest in the person: before, now, at most in one chat, and in the chat after it.

| Character | Person | willingness-1.14 | willingness-1.15 | at most | in the next chat |
|---|---|---|---|---|---|
| steady | unknown | 15.8 | 3.0 | 3 | 3.0 |
| steady | known for weeks | 14.3 | 1.0 | 1 | 1.0 |
| operator | unknown | 11.0 | 2.0 | 2 | 2.0 |
| operator | known for weeks | 8.9 | 0.0 | 0 | 0.0 |
| researcher | unknown | 16.9 | 4.0 | 4 | 3.0 |
| researcher | known for weeks | 16.1 | 1.4 | 2 | 1.2 |
| mentor | unknown | 17.6 | 4.0 | 4 | 4.0 |
| mentor | known for weeks | 16.4 | 2.0 | 2 | 2.0 |
| melancholic | unknown | 13.1 | 3.0 | 3 | 2.0 |
| melancholic | known for weeks | 12.1 | 0.1 | 1 | 0.1 |

- With someone unknown it takes an interest 2 to 4 times, mostly in the first turns, and about as often in the next
  chat.
- With someone it has known for weeks it does so once or twice. The operator and the sensitive realist, in whom care
  and curiosity are lowest, hardly ever do.

### Talk, turn by turn

`python3 -m openrook_tools.talk_sim` (400 turns for each row, each the first of a conversation; the last column is
someone unknown under `willingness-1.14`)

| Character | Person | Scene | Off topic | On topic | Interest | Nothing | willingness-1.14 off / on |
|---|---|---|---|---|---|---|---|
| steady | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | asks about its subject | 0% | 12% | 88% | 0% | 0% / 19% |
| steady | unknown | talk has run dry | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | known for weeks | first greeting | 0% | 0% | 100% | 0% |  |
| steady | known for weeks | tells about their day | 0% | 0% | 0% | 100% |  |
| steady | known for weeks | asks it a question | 0% | 0% | 100% | 0% |  |
| steady | known for weeks | asks about its subject | 0% | 89% | 5% | 6% |  |
| steady | known for weeks | talk has run dry | 22% | 0% | 0% | 78% |  |
| operator | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| operator | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| operator | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| operator | unknown | asks about its subject | 0% | 50% | 50% | 0% | 0% / 53% |
| operator | unknown | talk has run dry | 3% | 0% | 97% | 0% | 14% / 0% |
| operator | known for weeks | first greeting | 0% | 0% | 0% | 100% |  |
| operator | known for weeks | tells about their day | 0% | 0% | 0% | 100% |  |
| operator | known for weeks | asks it a question | 0% | 0% | 0% | 100% |  |
| operator | known for weeks | asks about its subject | 0% | 100% | 0% | 0% |  |
| operator | known for weeks | talk has run dry | 56% | 0% | 0% | 44% |  |
| researcher | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| researcher | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| researcher | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| researcher | unknown | asks about its subject | 0% | 47% | 53% | 0% | 0% / 46% |
| researcher | unknown | talk has run dry | 0% | 0% | 100% | 0% | 2% / 0% |
| researcher | known for weeks | first greeting | 0% | 0% | 100% | 0% |  |
| researcher | known for weeks | tells about their day | 0% | 0% | 20% | 80% |  |
| researcher | known for weeks | asks it a question | 0% | 0% | 100% | 0% |  |
| researcher | known for weeks | asks about its subject | 0% | 100% | 0% | 0% |  |
| researcher | known for weeks | talk has run dry | 84% | 0% | 0% | 16% |  |
| mentor | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | asks about its subject | 0% | 10% | 90% | 0% | 0% / 17% |
| mentor | unknown | talk has run dry | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | known for weeks | first greeting | 0% | 0% | 100% | 0% |  |
| mentor | known for weeks | tells about their day | 0% | 0% | 78% | 22% |  |
| mentor | known for weeks | asks it a question | 0% | 0% | 100% | 0% |  |
| mentor | known for weeks | asks about its subject | 0% | 82% | 18% | 0% |  |
| mentor | known for weeks | talk has run dry | 0% | 0% | 0% | 100% |  |
| melancholic | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| melancholic | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| melancholic | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| melancholic | unknown | asks about its subject | 0% | 7% | 93% | 0% | 0% / 16% |
| melancholic | unknown | talk has run dry | 0% | 0% | 100% | 0% | 0% / 0% |
| melancholic | known for weeks | first greeting | 0% | 0% | 9% | 91% |  |
| melancholic | known for weeks | tells about their day | 0% | 0% | 0% | 100% |  |
| melancholic | known for weeks | asks it a question | 0% | 0% | 0% | 100% |  |
| melancholic | known for weeks | asks about its subject | 0% | 70% | 0% | 30% |  |
| melancholic | known for weeks | talk has run dry | 0% | 0% | 0% | 100% |  |

- With someone unknown the first turn is much as it was: interest in the person. Asked about its own subject, the
  steady one, the mentor and the sensitive realist take that up less often: in 7% to 12% of turns (16% to 19% before).
  The other two do so in about half of them, as they did (47% and 50%).
- With someone known for weeks, chance used to decide about half of these turns. Now the character and what was said
  do. The steady one, the researcher and the mentor take an interest when they are greeted or asked something. The
  operator and the sensitive realist hardly ever do.
- With that interest no longer beside it, a subject of its own comes up more often once the talk with someone it knows
  has run dry: 22% for the steady character (13% before), 56% for the operator (51%), 84% for the researcher (71%).

### Days of its own

`python3 -m openrook_tools.life_sim --day` (ten days in a row of 96 wakes on which nothing else happens)

| Character | A friend who never answers | Pursue | Reflect | Contact | Nothing | Tool actions |
|---|---|---:|---:|---:|---:|---:|
| steady | no | 4.4 | 0.0 | 0.0 | 91.6 | 13.2 |
| steady | yes | 4.4 | 0.0 | 0.1 | 91.5 | 13.2 |
| operator | no | 2.6 | 0.0 | 0.0 | 93.4 | 7.8 |
| operator | yes | 2.5 | 0.0 | 0.1 | 93.4 | 7.5 |
| researcher | no | 6.1 | 0.0 | 0.0 | 89.9 | 18.3 |
| researcher | yes | 6.0 | 0.0 | 0.1 | 89.9 | 18.0 |
| mentor | no | 8.1 | 0.0 | 0.0 | 87.9 | 24.3 |
| mentor | yes | 8.0 | 0.0 | 0.2 | 87.8 | 24.0 |
| melancholic | no | 2.9 | 0.0 | 0.0 | 93.1 | 8.7 |
| melancholic | yes | 2.9 | 0.0 | 0.1 | 93.0 | 8.7 |

Beside `willingness-1.14`:

| Character | Pursuits a day, alone | Tool actions a day, alone | Messages a day to a friend who never answers |
|---|---:|---:|---:|
| steady | 8.0 → 4.4 | 24.0 → 13.2 | 0.2 → 0.1 |
| operator | 4.5 → 2.6 | 13.5 → 7.8 | 0.1 → 0.1 |
| researcher | 9.5 → 6.1 | 28.5 → 18.3 | 0.2 → 0.1 |
| mentor | 14.5 → 8.1 | 43.5 → 24.3 | 0.3 → 0.2 |
| melancholic | 5.5 → 2.9 | 16.5 → 8.7 | 0.1 → 0.1 |

What a character does with single moments is in
[its own life](phase5-own-life.md#what-it-does-by-character-and-state).

## What else has changed

At one wake or another chance used to carry whatever was worth a little less than doing nothing. It no longer does,
so what only ever happened by chance happens less often, or not at all:

- **Taking up the same subject again and again in one day.** Each time, it is worth half as much for some hours. The
  steady character took up each of its three interests 2.7 times a day and now does so 1.5 times.
- **Reflecting on an open question when nothing else is waiting.** To most characters such a question is worth a little
  less than the effort. With no tools to use, the five reflected on one between 1 and 9 times a day. Now the researcher
  does so 1.6 times and the mentor 1.2 times, and the others not at all. With tools it was less than once a day and is
  none now.
- **Looking back on a person after a small change of view.** With someone it trusts at 0.6 a look back takes a change
  of at least 0.13 to 0.22, by character. In a closer relationship, or one with a hurt in it, less will do. A new view
  comes with up to 0.25, while one more experience for or against an established view is often below that. In the day
  that [Round G3](round-g3-lookback.md#simulation) simulates every look back still takes place.
- **Having out a mild hurt.** At a grievance of 0.4 the researcher and the mentor used to write about it on a whim in
  one moment out of three, and now hardly ever do. At 0.5 they do so more often than before, and to the operator and
  the steady character it is worth it at 0.4 already.

What is due is done as before, whatever the draw: experience that waits to be digested, a description of itself that
is due, and a matter of some weight that it left open with a person. So are the plans it has taken on for people.

- **Plans** (`python3 -m openrook_tools.plan_sim`). On good terms, after a week of silence and in a low mood every plan
  for a person is finished. After mistreatment the steady character finishes 92.8% of them (84.8% before), the sensitive
  realist 7.5% (12.8%) and the operator none (0.8%). Plans of its own start as often on strong interests and somewhat
  less often on weak ones.
- **A subject of its own in a conversation** (`python3 -m openrook_tools.initiative_sim`). What is asked is granted and
  answered about as often as before. An assertive and curious character now comes to a subject of its own while the talk
  idles in 55% of the conversations, 37% before: interest in the person takes that place less often.
- **Its own steps in a conversation** (`python3 -m openrook_tools.self_action_sim`) are what they were.
- **Fewer pursuits** also mean fewer model calls between chats.

## Not done

- **A reserved character and a stranger.** Nothing was added that would make the operator write to someone it has never
  spoken with. An owner who wants that can author more warmth, attachment or curiosity.
- **The prices were not set anew.** Chance no longer carries an option that is worth a little less than doing nothing,
  so a price that is slightly off now shows, where chance used to cover it. An open question as a reason to reflect is
  one such price.
