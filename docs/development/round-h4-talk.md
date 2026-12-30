# Round H4 talk that fits

The owner's first live trial showed a character that turned nearly every reply to
a subject of its own, whatever the person was talking about, and that could not
take an interest in the person at all. `willingness-1.13` prices a subject of its
own by whether it fits the turn, adds interest in the person as an intention of
its own, and gives the writer, the reader, the review and the private thought the
facts of how well the character knows the person and which messages in the
history were its own. Ordinary mode only: research stays on `willingness-1.6`,
and earlier policies replay under their own versions
(`tests/fixtures/decisions_willingness_1_12.json` holds stored 1.12 decisions).

## Fit

A subject of its own (`pursue`, `share`, `redirect`) is about a part of the
message when the reading names one of the subject's records for that part
(`evidence_refs` or `value_effects`), or when a topic the reading quoted backs
the record's key or the key backs the topic (`core/perception.py::backs_claim`,
either way). A topic belongs to the parts whose span holds it, or to the whole
message when none does. A pursuit already taken up in this conversation
(`goal:conversation:self:...`) stands for the same record, and is raised through
that subject's own proposal rather than as a second one
(`core/self_intent.py::subject_parts`, `conversation_proposals`). Both sides are
taken by what they stand for: the reading may name that pursuit as
`goal:conversation:self:...`, `conversation:self:...` or the record itself, and
each is the record. Any other goal (`goal:<id>`, `goal:plan:<id>`) is a subject by
itself, about a part the reading names it for, by its reference or its bare id;
its id is no topic. The parts a
subject is about are stored on the proposal (`fits`), so a stored decision
replays without the reading. The reader's description of `evidence_refs` now says
that it names each shown subject a part names, asks about or talks about.

## The price of a subject of its own

`core/willingness.py::subject_price`, in a person's turn:

    caring  = max(kindness, trait warm, drive attachment)
    curious = max(trait curious, drive curiosity)
    fitted  = the parts the subject is about; owed = the other parts
    handed  = min(1, sum over fitted of (1 for a task, else user_value))
    opening = max(affiliation^2, handed) if fitted else 0
    taking_the_floor     = -(FLOOR_PRICE * (1 - (assertiveness + curious) / 2) * (1 - opening)
                             + ASKED_PRICE * caring * sum over owed of (1 for a task, else user_value))
    changing_the_subject = -CHANGE_PRICE * claim * giving_way * (1 - RUN_DRY * closing)   (fitted empty)
        claim      = min(1, sum over parts of (1 for a task, else user_value) + affiliation)
        giving_way = clamp(0.5 + caring - (assertiveness + curious) / 2)
    listener_room        = -LISTENER_ROOM * caring * sum over owed of (user_value * effort)

A subject that fits pays no change price, and the parts it is about open the
floor for it as a warm message does. One that fits nothing pays for changing the
subject by what the person brought (their parts and how far they reach for the
character), less when the thread has run its course (`closing`) and less for an
assertive or curious character. Affiliation no longer opens the floor for it:
a message that reaches for the character is a bid to be answered, so it adds to
what changing the subject costs and is what following it up is worth
(`FOLLOW_UP`). Closing no longer raises the floor. Care and curiosity are read from what the
character holds by any name: a character authored without a value named kindness
or a trait named curious still cares through warmth or attachment and is curious
through its drive. The speaker side uses only stored fields of the decision
(the parts' kind, value and effort, affiliation, closing); no wording and no
punctuation.

| Constant | Value | Why |
|---|---|---|
| `CHANGE_PRICE` | 3.0 | off-topic subjects stay rare while a person tells or asks, even when the reading rates the turn low |
| `RUN_DRY` | 0.5 | a thread that has run its course halves what changing the subject costs |
| `PERSON_INTEREST` | 0.5 | with a stranger interest outweighs saying nothing extra; with someone known well it is a toss-up |
| `FOLLOW_UP` | 0.5 | a message that reaches for the character is worth following up for its own sake |
| `ASKED_BEFORE` | 0.5 | each time it took an interest in this conversation halves what is still unknown |
| `ACQUAINTED` | 3.0 | three earlier conversations leave about a third of a person unknown |
| `INTEREST_EFFORT` | 0.1 | asking after someone is light work |

## Interest in the person

`take_interest` is an intention kind of its own: not a subject of its own, not
silent, and rejected before `willingness-1.13` and in a wake. Self-intent offers
it in every person's turn that has talk of theirs to follow up (a conversation
part; a message that only asks for work offers none,
`core/self_intent.py::interest_proposal`). Its worth is what is still unknown of
the person, weighed, as company is, by what is not held against them:

    familiarity = 1 - exp(-earlier_conversations / ACQUAINTED) combined with |attitude|:
                  1 - (1 - talked) * (1 - |attitude|)
    unknown     = (1 - familiarity) * ASKED_BEFORE ^ (times taken in this conversation)
    interest_in_person = PERSON_INTEREST * (caring + curious) / 2 * (1 - injury) * (1 - grievance)
                         * (unknown + FOLLOW_UP * affiliation)
    effort = -0.1 * (1.35 - patience) / (energy + 0.15)

Since `willingness-1.14` this effort is priced by the mood instead of energy ([Round M](round-m-mood.md)). Since
`willingness-1.15` what a warm message is worth following up for (`FOLLOW_UP * affiliation`) is halved with
`unknown` each time, and chance moves this interest only as far as it offers something
([Round N](round-n-pacing.md#4-interest-in-the-person)).

Earlier conversations are counted per conversation, never per turn, from a new
`conversations` table in the person's relationship memory (one row per episode,
archived and wiped with that memory). The study log is never read. It follows up
the conversation parts of this message by id (`follows_up`), and pays no floor and
no change price. The times it was taken are counted for the conversation going on
alone (kept with its episode id, so a restart inside the conversation keeps them):
the next conversation starts again from nothing, because what it has come to know
of the person already shows in `familiarity`, which grows with each conversation.
No count is kept per person.

People known before this round have no recorded conversations. Their earlier
conversations are read from the person's profile, which has kept from the start
when it met them and how many turns they have had: the turns not in a recorded
conversation, but never more than one for each day it knew them before the first
recorded conversation (counting the day they met). A conversation holds at least
one turn, and the days keep a long talk on one day from counting as many
(`core/memory/relationship.py::acquaintance`). Without this the owner and anyone
known for months would be priced as strangers for their first few conversations
after the update. For someone met since, every turn is in a recorded
conversation and nothing is added.

The writer, the review and the private thought receive it as data: its kind and
`follows_up`, and nothing else (`core/willingness.py::shown_proposal`). Each is told
in one describing sentence what the two are. How well the person is known and how
much of them is not is what the option was priced by, and it stays with the
decision and the study log: beside a conversation, a familiarity of 0 says that the
character knows nothing of the person, also to one that remembers them well. The
Study page shows the whole option, as interest in the person and not as a subject
of its own (`self_initiated` excludes it).

## Acquaintance and own messages

The decision's state carries `acquaintance` (earlier conversations, days known,
its own messages to the person still unanswered when the person wrote this turn) in ordinary mode; it is omitted
from the record before `willingness-1.13` and in research. The writer and the
thought receive it as facts. A message the character sent of its own accord enters
the history marked `own_message` and `unanswered` (`core/conversation_marks.py`);
the mark `unanswered` goes when the person writes. The reader, the writer, the
review and the thought receive the marks with the entry and one describing line;
the session state keeps them by index (`history_own_message_indices`,
`history_unanswered_indices`), restored in either order; `/session/history` stays
role and content only. Research writes no marks.

## Life after setup

The life loop starts only once setup is marked complete, or for a character that
has already lived (`interface/character_state.py::life_may_start`), at the web
server's startup, when the chat inbox wires the life runtime, and in the console
runtime (`runtime/app.py`). Saving the setup's completion in Settings
starts it at once, without a restart
(`interface/routes_admin_config.py::admin_update_config`).

What was held against a person never spoken to (item 6) was not the character's
own messages, so it is not changed here. The reading of the second message (a remark that this
was their first conversation) gave a tiny hostility (0.05 times a target of
0.95, below `CLAIM_EPSILON`) with no quotation. The reading contract keeps such a
number as reported, because below the threshold it is not a claim
(`tests/test_reading_contract.py::test_low_or_untargeted_numbers_are_not_a_claim_and_need_no_quotation`),
yet the relationship update still turns it into a small injury, and any injury
makes `withhold` and `leave` options. Changing either side changes a rule of the
reading contract or of relationship pricing, which is the owner's call.

## Simulation

`python3 -m openrook_tools.talk_sim --soul tests/fixtures/talk_trial_soul.yaml --policy willingness-1.13`
(decision only, no model, 400 seeded draws per row at each character's own
spontaneity). The trial character is a neutral copy of the trial's numbers. The
last column is the same scene with someone unknown under `willingness-1.12`.
`tests/test_round_h4_talk.py` checks that this table is what the tool prints.
It is the table of the policy this round made. The tables of later policies, with the
fifth preset, are in [Round M](round-m-mood.md#talk) and
[Round N](round-n-pacing.md#talk-turn-by-turn).

| Character | Person | Scene | Off topic | On topic | Interest | Nothing | willingness-1.12 off / on |
|---|---|---|---|---|---|---|---|
| steady | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | asks about its subject | 0% | 18% | 82% | 0% | 0% / 0% |
| steady | unknown | talk has run dry | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | known for weeks | first greeting | 0% | 0% | 62% | 38% |  |
| steady | known for weeks | tells about their day | 0% | 0% | 52% | 48% |  |
| steady | known for weeks | asks it a question | 0% | 0% | 63% | 37% |  |
| steady | known for weeks | asks about its subject | 0% | 87% | 13% | 0% |  |
| steady | known for weeks | talk has run dry | 20% | 0% | 38% | 42% |  |
| operator | unknown | first greeting | 0% | 0% | 100% | 0% | 39% / 0% |
| operator | unknown | tells about their day | 0% | 0% | 100% | 0% | 12% / 0% |
| operator | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| operator | unknown | asks about its subject | 0% | 61% | 39% | 0% | 0% / 0% |
| operator | unknown | talk has run dry | 20% | 0% | 80% | 0% | 0% / 0% |
| operator | known for weeks | first greeting | 0% | 0% | 49% | 51% |  |
| operator | known for weeks | tells about their day | 0% | 0% | 40% | 60% |  |
| operator | known for weeks | asks it a question | 0% | 0% | 47% | 53% |  |
| operator | known for weeks | asks about its subject | 0% | 97% | 3% | 0% |  |
| operator | known for weeks | talk has run dry | 73% | 0% | 12% | 14% |  |
| researcher | unknown | first greeting | 0% | 0% | 100% | 0% | 24% / 0% |
| researcher | unknown | tells about their day | 0% | 0% | 100% | 0% | 4% / 0% |
| researcher | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| researcher | unknown | asks about its subject | 0% | 49% | 51% | 0% | 0% / 0% |
| researcher | unknown | talk has run dry | 4% | 0% | 96% | 0% | 0% / 0% |
| researcher | known for weeks | first greeting | 0% | 0% | 66% | 34% |  |
| researcher | known for weeks | tells about their day | 0% | 0% | 53% | 47% |  |
| researcher | known for weeks | asks it a question | 0% | 0% | 66% | 34% |  |
| researcher | known for weeks | asks about its subject | 0% | 99% | 1% | 0% |  |
| researcher | known for weeks | talk has run dry | 76% | 0% | 16% | 8% |  |
| mentor | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | asks about its subject | 0% | 16% | 84% | 0% | 0% / 0% |
| mentor | unknown | talk has run dry | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | known for weeks | first greeting | 0% | 0% | 64% | 36% |  |
| mentor | known for weeks | tells about their day | 0% | 0% | 55% | 46% |  |
| mentor | known for weeks | asks it a question | 0% | 0% | 66% | 34% |  |
| mentor | known for weeks | asks about its subject | 0% | 77% | 21% | 2% |  |
| mentor | known for weeks | talk has run dry | 0% | 0% | 46% | 55% |  |
| trial | unknown | first greeting | 0% | 0% | 100% | 0% | 100% / 0% |
| trial | unknown | tells about their day | 0% | 0% | 95% | 5% | 95% / 0% |
| trial | unknown | asks it a question | 0% | 0% | 100% | 0% | 100% / 0% |
| trial | unknown | asks about its subject | 0% | 93% | 7% | 0% | 62% / 37% |
| trial | unknown | talk has run dry | 96% | 0% | 4% | 0% | 0% / 0% |
| trial | known for weeks | first greeting | 0% | 0% | 55% | 45% |  |
| trial | known for weeks | tells about their day | 0% | 0% | 49% | 51% |  |
| trial | known for weeks | asks it a question | 0% | 0% | 53% | 47% |  |
| trial | known for weeks | asks about its subject | 0% | 100% | 0% | 0% |  |
| trial | known for weeks | talk has run dry | 100% | 0% | 0% | 0% |  |

With someone unknown, interest in the person is the most common choice for every
character on a first greeting, a day's story and a question; an off-topic subject stays at 0% while a person
tells about their day or asks a question; a subject about what the person asked
is taken up more often than before by every character; with the talk run dry the
assertive, curious trial character raises a subject of its own in 96% of turns
(the operator 20%); known for weeks, interest falls to about half.

Each row is one turn. Within a conversation what is still unknown of the person
fades as interest is taken (`ASKED_BEFORE`), but following up what the person has
just said (`FOLLOW_UP` times affiliation) does not. With someone unknown, once it
has taken an interest six times in a conversation, it still does so in 38% to 69% of
the turns in which the person greets it, tells about their day or asks a question,
across these five characters (`openrook_tools/talk_sim.py::repeated`). Since `willingness-1.15` it
takes 2 to 4 times in a whole conversation ([Round N](round-n-pacing.md#interest-in-the-person-in-a-whole-chat)).
Fit depends on the reader
naming refs or quoting a topic; when it under-reports, an on-topic subject is
priced as a change and the character says less of its own, not more.

## Earlier expectations

`openrook_tools/initiative_sim.py` measured the 1.12 target of an own subject on a
third to a half of idle turns. Its idle turns are the person telling about their
day, so under 1.13 that rate is near zero for the default; its test now checks
that tasks, questions and greetings stay the person's, that a subject of its own
comes more after a closing remark than on an idle one, and that a forward
character brings one up more and a reserved one less. The tests of the 1.12 floor
in `tests/test_whole_personality.py` run under `willingness-1.12`, which still
prices that version's records.
