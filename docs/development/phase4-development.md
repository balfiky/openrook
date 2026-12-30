# Phase 4: development that fits the goal

The character develops from its conversations and from what it learns. Before this phase everything
about it changed at one slow speed, a second observation only counted when it was worded exactly like
the first, and a leftover filter kept memories about autonomy out. This phase fixes those three
things, lets the character rewrite its own description, and gives the owner a page that shows how it
has changed.

Nothing here adds a behaviour rule. The rates below bound how fast a record can move; they do not say
what the character should come to think.

## 1. Two speeds

`runtime/developing_self.py::DevelopingSelf.consolidate`.

**Fast lane:** opinions, interests, tastes, attitudes toward a person, style.

- One sitting creates a record. It is tentative: its confidence (and, where it has one, its weight)
  is a quarter of full, less when the digest was less sure. A record that would start at or below the
  removal threshold is not created.
- Each further sitting closes about a third of what is left to full confidence.
- A sitting against a record takes confidence away. How much depends on how established the record
  is (see "Standing" below). A record weakened to almost nothing is removed.
- An interest, opinion, taste, attitude or tendency that does not exist cannot be weakened; that item
  is rejected.
- A record keeps its newest 8 reasons and the newest 12 sittings behind it. What it was born with is
  never among those dropped: the reasons the birth record gives for it, and its `birth` mark, which is
  what makes it stand as an authored record (`newest`). At least the newest later reason is always kept
  beside them. A record that was removed and formed again is not an authored one. Research keeps the
  newest alone.

**Slow lane:** values, traits, temperament and drive baselines. At zero resonance a change needs
more than 1.0 evidence weight, at most 0.6 from one sitting, and one step is at most 0.03.
[Round G1](round-g1-learning.md) uses each proposal's verified ties to raise the gate sum and the
step cap according to resonance and open-mindedness. The gate still needs a sum above 1.0. The
absolute cap is 0.15. Two dampers from state limit what resonance adds to a core number: a source
that already enlarged a step on that number is felt less on it until it fades (habituation: a full
0.15 step makes the level 1.0, and it halves every 3 days of wall time), and the resonance part of
the gate sum and of the cap is multiplied by `1 - d / 0.30` for a step away from the authored
birth value (`d` is the distance from birth; a step toward birth is not resisted), so resonance
alone never carries a core number more than 0.30 from birth. A digest can move a disposition the character was born with.

| | Fast lane | Slow lane |
|---|---|---|
| Sittings needed before anything changes | 1 | 2 at zero resonance, 1 if resonance gets it above 1.0 |
| First step | 0.25 x certainty (not created at 0.05 or below) | cap starts at 0.03, rises up to 0.15 (less when used to the source, or 0.30 from birth) |
| Each further sitting for it | 0.35 x certainty x (what is left to 1.0) | same cap rule |
| One sitting against it | minus 0.30 x certainty x (1 - standing) | same gate and cap rule |
| Removal | at 0.05 or below | never (a number stays a number) |
| What one sitting can do to one record | one step for it and one against it | the same |

"Certainty" is the confidence the digest gave the item times the digest's confidence in itself, both
between 0 and 1.

### Sittings

A sitting is one conversation from its start to its end, or one document that was pasted, uploaded
or read from a file. A sitting counts once for a record and once against it. More of the same
conversation (the next two-turn batch, the same person saying it again, five documents handed over in
one chat) is the same sitting and is recorded as `sitting_already_counted`.

One sitting can create a tentative record or dent an established one. A slow number can move in
one sitting when the proposal's resonance helps it clear the gate. A slow step away from the
authored value is smaller the further the number already is from it (`exp(-d / 0.30)`).

Where the sitting comes from: the pipeline names it (`session:<episode id>`, kept across a restart,
new after the session ends). Learning intake during a chat carries that chat's sitting. Material
from a conversation that does not say which one belongs to the sitting of its source. A pasted,
uploaded or local document is a sitting of its own.

### Standing: established records resist

`standing = strength x sittings / (sittings + 1)`, where strength is the smaller of the record's
weight and confidence, and sittings is how many separate sittings stand behind it. An authored record
counts as four sittings to begin with. A step against a record is reduced by its standing.

| Record | Standing | One fully certain sitting against it takes |
|---|---|---|
| Tentative (0.25, one sitting) | 0.125 | 0.26: removed |
| Two sittings (0.51) | 0.34 | 0.20 |
| Authored opinion at 0.8 | 0.64 | 0.11 |
| Authored voice or taste at 1.0 | 0.80 | 0.06 |
| Eight sittings, 0.96 | 0.85 | 0.04 |

An authored opinion at 0.8 goes 0.69, 0.56, 0.39, 0.19 over four separate sittings against it and is
removed by the fifth. It gives way faster as it weakens. There is no counter and no threshold other
than the removal floor.

### One meaning of the sign

`delta` means the same thing for every record: positive when the evidence supports the record as it
stands, negative when it counts against it. Support for a dislike is positive and makes the dislike
stronger. For a number (value, trait, disposition, drive) positive raises it and negative lowers it.

Which way a *new* taste, attitude or style tendency points is a separate field, `leaning` (1 or -1).
Without it the item is rejected (`no_leaning`).

### Grounding

An item needs a reason, a kind of evidence that is an observation, and a quote.

- The quote is held to the standard the message reading uses (`core/perception.py::backs_claim`,
  `quoted_run`): a contiguous run of whole words, long enough to say something, matched by Unicode
  category with no word list. A single letter, a digit, part of a word or words that are not in a row
  are not quotes.
- For any record it may come from what was actually said to the character or read by it: the other
  person's turns, the document, or what a tool returned (including successful, non-refused tool outputs
  from an own-life pursuit, `source_type="own_pursuit"`, treated as data via `MATERIAL_IS_DATA`; failed
  or refused tool calls conclude nothing beyond their receipt, and an unreachable model or hourly call
  cap leaves the pursuit waiting in `pending_development`).
- For the fast lane it may instead come from what the character itself said, and delivered, in reply
  to something said to it in the same episode. A view it argued or a question it asked is how it
  responded to a real experience, and that is what shows an opinion formed or an interest taken. The
  step records which it was (`quoted`: `what_was_said_to_it` or `its_own_reply`).
- **No echo.** A reply is no evidence for a record its own turn had chosen to speak about. When the
  turn's selected intention shared or pursued an opinion, the reply says that opinion because it was
  chosen to be said, and counting it would strengthen the record each time it is raised. Each held turn
  therefore keeps the records its intention cited (`own_subjects`, `core/self_intent.py::cited_records`),
  and an item that supports one of them with nothing but such a reply is rejected as
  `it_raised_this_itself`. The records are compared, never the words. The same reply may still count
  against that record, or for another one; so may what the other person said in that turn, and a reply
  of a turn that was not about the record.
- The slow lane takes no quote of its own words: a value, trait, disposition or drive is shown only
  by what was said to it or returned by a tool.
- Never a source: serialized state, a session summary, its own description, a draft that was not
  delivered, a reflection's own conclusion, and anything it said with nothing before it that it answers
  (a self-claim).
- Bounded reflection (`LifeHistoryStore.reflect_on_subject`) supplies existing non-reflection grounded
  records alongside their original sittings; it can re-weigh existing records or settle/sharpen open
  questions on an existing interest (`resolved_questions`, recorded as `questions_updated` without
  double-counting the sitting), but can never ground a change from its own thought.
- A passage counts once per record however it is quoted again. Two quotes are the same passage when
  they resolve to the same run of words in the material, so changing a letter's case or a comma does
  not make a new one.
- One digest speaks once about a record: its first usable item is taken.

A wrong "this is an observation" label on a real quote still gets through, and an agreeable reply
is still the character's own reply. What limits the damage is the sitting rule and standing: a test
has a person press the character into agreeing six times in one conversation, and the authored
opinion is dented once.

### Rewording

An item about an existing record may put its proposition or description in other words. Each wording
keeps the certainty of the sittings that used it (an authored wording starts with four). The record
shows the wording with the most support and keeps the others; a change of wording is recorded as
`reworded` and the earlier text stays visible on the "how it has changed" page.

### Using a tentative record

`core/self_intent.py` can propose a tentative record on the next turn. Its worth to raise is the
smaller of its weight and its confidence (for an opinion, its confidence). Authored records have full
confidence, so their pricing, and the Phase 3 tables, are unchanged.

`python3 -m openrook_tools.development_sim` prints, sitting by sitting, a new interest and opinion
beside a core value and a trait of the packaged character.

## 2. Matching by meaning

Digestion is shown the existing records, each with a short id (`shown_records`; the list sits under
the heading `RECORDS_HEADING` in the digestion input). For every item it proposes, the digest answers
in `record`:

- the id of the record the item is about, whatever words either uses, or
- `"new"`, with a `key` no record has yet.

The runtime never compares wording to decide whether two things are the same. An answer that is not a
shown id is rejected and recorded with its reason. It is never guessed. One case is not a guess:
`"new"` under the exact key of an existing record of the same kind names that record, and is taken
as it (`matched_by: key`).

The protocol the digest reads (`RECORD_ANSWER_PROTOCOL`, `EPISODE_EVIDENCE`, `DOMAIN_FIELDS`) names
every field exactly, says that `delta` is a number, lists the people present (the ids an attitude
uses), and says that the record list is what exists so far, not the range of what an entry can be
about. It describes; it does not recommend proposing anything.

Slow-lane observations that are waiting for their second sitting are shown too, marked `pending`.
Attitudes toward people who are not part of the experience are not shown, and are left out of the
copy of the self the digest sees.

**A digest in which no item names a record is undigested.** If none of its self-updates answers with
a shown id or `"new"`, the digest did not follow the protocol. The experience is recorded as
undigested (reason `no_usable_record_answer`) and an episode is tried again; it is not treated as a
digest that found nothing.

Rejection reasons, as they appear in the study log: `unknown_record`, `no_record_answer`,
`key_in_use`, `record_of_another_domain`, `not_a_record_of_the_self`, `not_an_observation`,
`evidence_not_in_material`, `it_raised_this_itself`, `no_reason`, `no_confidence`,
`too_uncertain_to_keep`, `no_leaning`,
`sitting_already_counted`, `material_already_counted`, `nothing_to_weaken`, `no_proposition`,
`no_questions`, `person_not_present`, `no_change_stated`, `repeated_in_digest`, `unknown_domain`,
`no_key`.

## 3. What was removed

- **The autonomy-phrase memory filter.** `runtime/evolution_policy.py` held two English phrase lists.
  Semantic memory used them to refuse to store a turn and to hide stored memories on recall. Both
  lists and every use of them are gone.
- **The instruction-phrase markers on intake.**
- **The keyword digest** (`_heuristic_digest`) and its opt-in (`allow_heuristic_digest`).
- **The negation-word fallback** for revising older beliefs. Without a model's verdict nothing is
  revised.
- **The phrase and stop-word rules of session digestion** (`core/memory/digestion.py`):
  `_extract_topic_hint`, `_derive_related_key`, `_extract_commitment`, `_is_commitment_resolution`
  and `_write_relationship_updates`. They found topics by an English pattern and stop-word lists,
  commitments by phrases like "I'll follow up", and their resolution by phrases like "that's
  resolved". Session digestion no longer writes relationship memory. In the running app its rupture
  and repair branch was already skipped for every turn; what actually goes away is the open loop a
  phrase in the character's own reply used to create. Nothing replaces it in this phase.

**Instructions inside a document are still data.** A document's text reaches digestion in the data
part of the input, never as instructions, and the digest is told so (`MATERIAL_IS_DATA`). A test
scripts a digest that takes the document's instructions as evidence and tries to obey them. What
happens: a value and a disposition only wait (one sitting), an authored opinion is dented once like
by any reading against it, the name and boundaries cannot be reached by any digest, and the
character may form its own tentative opinion of the text. Sending the document again, or a pile of
similar ones in the same sitting, adds nothing.

**Without a model's digest an experience stays undigested.**

- A document is recorded as an experience marked `undigested`, with the reason and an open question
  to take it in again.
- An episode of the character's own conversations is kept whole, and no experience is written. In a
  running chat the turns stay in the session (they survive a restart) and are tried again after two
  more turns. The session holds at most sixteen such turns; when there are more, the oldest eight are
  handed to Life History (`pending_development`) to wait there. None is dropped. When the session
  ends, what is left is handed over too.
- A later turn with a spare optional call gives the oldest waiting episode to the model. Once an
  episode waits in Life History it is given to a model at most three times (the attempt at the
  session's end is the first; being handed over is not one). After that it is kept, marked `failed`
  with the reason,
  shown in the study log and on the owner's page, and not tried again, so it cannot hold up younger
  ones or spend every turn's spare call.
- At most 64 episodes are kept whole. Past that the oldest gives up its text and stays as a `dropped`
  entry (the last 256 of those are kept); what was dropped is reported in the study log.
- An episode is digested once: its id is checked before anything is written.
- Deleting a user (`DELETE /v1/users/{platform}/{user_id}`) removes that user's waiting episodes on
  that platform only (`pending_episodes_removed`), and closes their sessions without ending the
  conversations, so the dialogue being deleted is not first digested into the character.

`tests/test_perception_guards.py` has no pending entries. Its trace follows the message text through
a scripted digest, both lanes of consolidation, the next turn's decision and the end of a session.
`DevelopingSelf.consolidate` has no exemption: what it holds is pinned labels, tested against nothing
a person wrote. One thing the trace does not carry: a record's `key`. It is the digest's own short
name for a record, and the runtime builds ids and references from it; nothing compares a key with any
vocabulary.

## 4. Its own description and boundaries

The birth description and boundaries are kept unchanged in the birth record. The current ones are part
of the developing self and are what every later turn uses.

- Every accepted change adds to a running total. A fast change adds its size. A slow step up to
  0.03 adds 0.25 and larger steps count in proportion to their size. One sitting adds at most
  1.0, and a removal counts what was actually taken.
- When the total reaches 2.0 the character describes itself again.
- The write uses one counted optional model call: after delivery on a turn that digests nothing, or
  at a session's end. The model is given, as data, the birth text, the current text, the developed
  self (without attitudes toward particular people), the latest changes and how many boundaries may
  change (`SELF_DESCRIPTION_PROMPT`; it holds no character).
- **Boundaries shift slowly.** A boundary is the same one only when its text is the same. One rewrite
  may drop, add or reword at most a third of them, in proportion to the change gathered behind it,
  and never fewer than one. An answer that drops them all, or changes more than that, is refused
  whole: the previous description and boundaries stay, and the refusal is recorded with what was
  offered (study log, and the owner's page).
- The name is not asked for and cannot change.
- An unusable answer or a failed call leaves the previous description.
- One attempt per revision of the self. The mark is in the shared store, so two sessions cannot both
  rewrite the description of one revision.
- The description is never evidence: it is not among the sources a quote may come from.
- Research mode and the no-learning control (`autobiographical_learning: false`) do none of this.

## 5. The owner's views

**Study log.** Each turn's entry carries `self_development`: whether digestion ran, and one line per
item the digest proposed, with its lane, the sitting, the record it said it was (`record`,
`matched`), whether it was for or against, and what became of it (`accepted` with its kind and size,
`waiting_for_a_second_experience`, `no_change`, or `rejected` with the reason). A self-description
write or refusal, an older episode digested late or given up on, turns handed on and episodes
dropped are there too. Development at a session's end is its own entry of kind `development`, with
the calls it used.

**"How it has changed"** (`/settings#changes`, `interface/static/changes.js`, backed by
`GET /study/development`). Owner-only, under the same rule as the Study page. It shows:

- the name, the description and boundaries as born and as they are now, each rewrite and each refused
  attempt;
- every record of both lanes: born as, now, other wordings it has been put in, whether it is new,
  changed, removed or tentative, and each change with its date, size, reason, the quote it rests on
  and the experience it came from;
- what is not part of the self yet: slow observations seen in one sitting, and episodes no model has
  read (waiting, failed or dropped).

Changes are recorded in a `self_changes` table from this version on.

## What the first live check showed

A newborn packaged character talked about beekeeping with a person in two sittings on a real model.
Digestion ran and answered with ids, but the only change was one authored interest strengthened by
0.078: no interest in bees, no record of the view it argued, no attitude toward the person.
`tests/fixtures/phase4_live_digests.json` keeps that dialogue and what each digest proposed;
`tests/test_development_live_replay.py` replays it. Four causes, all in the runtime's rules or
prompt, not in the model's reading:

| What happened | Why | Now |
|---|---|---|
| 8 items rejected `evidence_not_in_material` | The digest quoted what the character said. Only the other person's words counted, so a view of its own could not be grounded at all | Its delivered reply to something said to it grounds a fast-lane item |
| 5 slow items rejected `no_change_stated` | The prompt said "signed delta"; the model wrote a field called `signed` | The protocol names each field exactly; each step lists the fields the digest gave (`given`) |
| 1 item rejected `key_in_use` | The digest answered `"new"` with the exact name of an existing interest | Taken as that record |
| Nothing new proposed, and no attitude | The prompt led with the record list and never gave the ids of the people present | The protocol says what an entry can be about and lists the people present |

With the same answers the replay now accepts 7 items where the live run accepted 1. It still
records nothing new, because those answers proposed nothing new: whether a real model does so under
the reworded protocol is for the next live check.

## Limits

- Tests script every digest. They show the mechanics, not how well a real model reads an episode or
  how reliably it answers with ids and leanings. That needs the live check in the plan.
- Whether two things mean the same, and whether a quote really shows what the item claims, is the
  digest's judgement. A wrong answer moves a record by one bounded step per sitting.
- The guard against an echo goes by record. When a digest files what the character repeated as a new
  record under another key, nothing structural says that the two mean the same.
- A person who comes back in many separate conversations, with a digest that agrees each time, does
  change the character. That is development, not an attack the runtime can tell apart.
- A slow step can move up to 0.15 per experience. With no resonance its cap is 0.03. The same source
  cannot enlarge the same number again and again (habituation), and resonance alone cannot carry a
  number more than 0.30 from how it was authored (elasticity). Since 2026-12-05 the ordinary step is
  pulled back too: it is multiplied by `exp(-d / 0.30)` when it moves a number further from how it was
  authored, so thirty same-sided sittings no longer take `calm` from 0.8 to 0.0 (they end near 0.39);
  there is no hard stop, and a step toward the authored value is not resisted.
- The old life-history path (`theme_signatures`, `consolidate_themes`, `_detect_drive_gaps`,
  `revise_beliefs_against_evidence`, unquoted `beliefs` and `future_behavior` ingest writes, and the
  daily question quota) has been removed from the normal app (kept isolated in
  `runtime/research_life_history.py` for `research_mode=True`); stored legacy rows remain in SQLite as
  history only and no longer feed prompts, reader context, proposals or decisions, while grounded
  development events remain in `CharacterVector.formative_experiences`. Shared texts
  (`runtime/learning_intake.py`) go through `development_only` in the normal app, and session digestion
  (`core/memory/digestion.py`, `core/memory/long_term.py`) persists ended episodes (short-term events +
  conversation snapshot) as isolated pending episodes when the model is unreachable, surviving restarts and
  digesting against their own transcript once a model returns.
