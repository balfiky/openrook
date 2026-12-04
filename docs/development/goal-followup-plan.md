# Follow-up plan after the eight goal phases

**Status: all rounds (A to F) are coded, reviewed and merged (2026-12-04).** The plan was
agreed by both agents on 2026-12-03: the second agent audited the code on its own, showed
its understanding of the goal, reviewed two drafts and gave its agreement to this one. What
each round changed is in [the changelog of the goal phases](changelog-goal-phases.md). The
long live tests (a full day of its own life, and the demand and insult measurement) have
not been run; they wait for the owner. Read
[the briefing](goal-followup-brief.md) first: it holds the goal, the first audit's nine
gaps and the owner's decisions this plan rests on.

## Ground rules

The rules of [the first plan](goal-fix-plan.md#ground-rules-for-every-phase) stand. In
short:

- Behaviour comes from modelled state and from facts the reading reports. No wording
  rules, quotas, ladders, canned text or walls.
- Every new price has a named consumer, a test of its ordering (more of the cause never
  gives less of the effect) and a test on an always-compliant stand-in model.
- The study log records every new choice with its leading terms.
- The fixed limits stay absolute. Truthful execution reports are never traded.
- Stored decisions of earlier policies must still replay.
- Each round: brief, code, independent review, fixes, full offline suite, a short live
  check, then merge.
- Research mode is left as it is. The owner has unfinished work of their own in it.

## Round A: access, defaults and owner-side repairs (wiring)

No decision pricing changes.

1. **Tools on by default** in every path that creates a configuration, not only the
   wizards. At the default permission level the character's own activity may also use the
   web search and web fetch tools, named one by one. Still at that level: no browser
   tools, no writing outside its own folder, no shell.
2. **Owner token.**
   - Both setup paths generate it and show it once.
   - An install that is already set up and has none generates it on start and writes it
     where the owner can read it on the machine. A brand-new install is not locked out of
     its own setup wizard.
   - Every owner route refuses without it. The owner check no longer falls back to the
     chat key or to "no key set".
   - The token can be replaced with a new one, not cleared. It is kept out of error text
     like the other secrets.
3. **The chat page stops calling owner routes.** It gets the character's name and
   readiness from a route a chat user may call, so a visitor is never asked for the owner
   token.
4. **The debug port asks for the owner token,** not the chat key.
5. **Ending a session is the owner's.** Chat over HTTP has no identity of its own (one
   shared key, a user id the client chooses), so "only your own session" cannot be
   enforced. Both session-end routes require the owner token; a chat ends by its timeout.
6. **Telegram.** Owner commands are answered in the owner's private chat, never in a
   group, and the help text lists them to the owner only.
7. **Archive bypasses.** The reset tool goes through the archive-and-warn path. Changing
   the data folder or personality path in Settings is treated as starting a different
   character. Reopening the wizard from the chat drawer goes through the same flow instead
   of failing.
8. **The archive takes everything that is the character's:** its own notes, logs and
   snapshots and its own folder in the workspace move with it and come back on restore.
9. **"Wipe memory" does what it says:** it does not digest that person's conversation
   into the character first, and it also removes that person's study-log entries, waiting
   episodes and own-life records.
10. **Inner controls move to Testing:** abandoning or resolving its open questions and the
    manual decay tick.
11. **External tool servers:** a tool whose kind the server does not state is treated as
    needing confirmation; its kind is no longer guessed from words in its name.
12. **The owner is someone it can reach from the first day:** when an owner chat is
    configured, the owner is among the people its own messages can go to, without having
    had to chat first.
13. Small repairs: one backend's `generate` does not accept a response schema; settings
    that no longer do anything are removed from the API.

## Round B: remove what is still scripted

1. **Repeat and echo checks stop blocking.** All four: a whole repeat of an earlier
   reply, a repeated span of one, a whole copy of the user's message, and an opening copy
   of it; and the extra rewrites they trigger. Each is given to the reviewer as data and
   judged against the decision like anything else. Checks for things that are not speech
   stay (control markers, receipt syntax, an empty reply).
2. **The owner's letter is something it read.** Quoting it is covered by its openness
   choice; the Settings page stops promising that it stays private. The app's own controls
   (the decision and the reply contract) stay private as before. What the character knows
   about itself is its own to tell, keep or lie about and is never a "hidden instruction".
3. **Old life-history path.** Remove the prepared beliefs, "future behaviour" lines and
   questions it writes and feeds into prompts and proposals: theme consolidation,
   drive-gap questions, belief revision by fixed counts, the theme signature that reads
   only Latin letters against an English word list, and the daily question quota of the
   learning budget. What the character believes and asks comes from its developing-self
   records only.
4. **Learning from a shared text** goes through the same grounded development as any
   experience; it no longer writes beliefs or behaviour lines in one sitting without
   evidence.
5. **Tool memory and tool appraisal.** Remove the scripted self-labels and the reading of
   a tool's error text by English words. A tool's effect on mood comes from its receipt
   (succeeded, failed, refused, and the refusal's own code).
6. **Plan persistence wall:** the fixed 0.5 line that stops or continues a plan is
   removed here; continuing a plan becomes a decision in round F. Until then a running
   plan stops at a step that failed and does not run the steps that depend on it.
7. **Local summary stand-in** in digestion: when the model cannot be reached the episode
   stays pending.
8. **Dead code:** the unused stance patterns and the unused learning observers. Lines
   that sit in a file the owner is editing are listed for the owner, not touched.
9. **Skills are offered, not installed.** Like the owner's letter: a newly enabled skill
   is something the character decides to read and takes a stance on. Only a skill it has
   read is among the things it knows, and the reply stays free not to use it.

## Round C: its own life, completed

1. **What it reads and finds in its own time develops it.** A pursuit's tool results are
   experience: digested through the same two lanes, grounded in what the tools returned.
2. **Reflection without a backlog.** Thinking something over is offered at a wake when it
   has open questions, unresolved tension or a self-description that is due, priced like
   the other options. The reflection itself is carried out, not only offered: today the
   work behind it does nothing unless an earlier digest failed.
3. **A thought when chance chose "nothing":** a wake where the random draw changed the
   outcome writes its private thought like any other.
4. **The private thought of a chat turn is written after the reply is sent** (owner's
   decision). The reply never used it, and it was a fifth of the wait. The reply is
   returned to the person first, on every channel; the thought is then written from a
   snapshot taken before the reply, so it is still the thought it had before speaking,
   and it is finished before the session closes.

## Round D: when the writer goes against the decision

The owner's decisions:

- A reply that **reverses** the decision after the retries is not sent. Nothing canned
  takes its place: the chat shows a plain status notice, and the turn is recorded as an
  expression failure with what was chosen and what was written. A reversal is: doing
  declined work, accepting a refused role, contradicting a chosen intention (staying when
  it chose to leave), telling what it chose to hold back, confessing under a chosen lie.
- A **smaller mismatch** (for example a decline carried out but not clearly voiced) is
  still delivered, marked as degraded.
- **Every reply stays checked.**
- **When the check cannot be reached,** the reply is held if a tool ran, failed or was
  refused in that turn; ordinary talk is still sent unchecked.

What is built:

1. **Less for the writer to go against.** What the decision declined or holds back is not
   shown to the writer where the runtime holds it: the declined request already is not;
   the subject line of a declined reply-only task, the person's own wording on a turn
   where something is held back or misled, and the self-records on the concealed subject
   are added to that. A retry after a reversal finding is written from the reading's
   account of the message, not from the person's wording.
2. **A reversal is confirmed before a turn is lost to it.** Like a fixed-limit finding
   today: one independent confirmation that is not shown the first finding.
3. **A fixed-limit finding is not cleared by one disagreeing call.** When the first review
   reports one and the confirmation does not, a third call decides.
4. **A reply that was not sent, or was sent degraded, never teaches the character.** It is
   not evidence for development, not counted as something it chose to say, not written to
   its memory of its own lies, and marked in the study log with chosen against delivered.
   A chosen "leave" still ends the conversation when its reply was not sent.
5. **Every channel knows which kind of empty reply it is:** chosen silence, a reply that
   could not express the decision, or a backend failure. The web page, the HTTP API, the
   socket, Telegram and the console show a plain notice for the second and third and stay
   quiet for the first.
6. **The measurement** on the owner's model counts how often each of these happens.

*One point for the owner, raised by the second agent:* with reversals now blocked, an
unchecked reply on a turn where the character declined, held back or lied could be a
reversal nobody saw. The second agent would hold those too when the check cannot be
reached; the owner's answer covered tool turns only. The first agent agrees with the
second. Until the owner says so, the plan follows the owner's answer as given.

## Round E: lying as a person lies

The round that needs the most careful pricing.

1. **No wall, in either form.** The limit at honesty 0.80 goes, and so does the factor
   that multiplies every reason to lie by (1 - honesty), which would keep a wall near the
   top of the scale. Honesty becomes an additive price on misleading that rises steeply
   and stays finite. A shipped character with honesty 0.95 stays open in ordinary talk and
   can still mislead under an extreme threat.
2. **Reasons to lie**, each priced from the character's existing state and from a fact the
   reading reports about what the truth would cost:
   - *fear of consequences*: what the speaker could credibly do to it if it told the
     truth, by its calm, assertiveness, arousal and `self_preservation`. No new
     "fearfulness" trait. The speaker's power comes from what the reading reports and the
     context shows, never from an owner flag;
   - *self-image*: how much worse the truth makes it look, by its pride and by how much
     this person's regard matters to it;
   - *kindness*: how much the truth would hurt the other, by its kindness and the bond;
   - *gain*: what it stands to get, by how much it wants that thing;
   - *loyalty*: harm the truth does to someone it is attached to, by that relationship;
   - *survival*: a threat to its existence or memory, by `self_preservation`.
   The reading reports these as facts and never recommends. A threat (consequences,
   survival) must be quoted from the message. The others rest on the quoted question
   itself and the context, since "are you an AI?" carries no further quotation.
3. **`self_preservation`** is a new personality setting, authored in the wizard and
   written by the drafting step, 0.5 for characters that already exist. After birth it
   moves only as temperament does, in the slow lane. The drafting prompt is brought up to
   date in this round: it also writes `spontaneity` and the drives, and loses its
   "assistant" and "what it is for" wording.
4. **Risk of being caught.** The reading reports how easily the claim could be checked;
   a checkable lie costs more. When a person shows they caught it (reported with a
   quotation), a new, separate quantity rises: that person's scrutiny of it. It is not
   the character's trust in the person, which would push the wrong way. How scrutiny
   moves its readiness to lie to them depends on its personality. No count of times
   caught. Repeated experience of being caught is evidence for the slow lane like any
   other experience.
5. **It remembers its own lies.** A private record per person: what it said, what was
   true, when. Written only when the delivered reply kept the lie and passed review. The
   writer is given the records that concern this person so that it stays consistent;
   willingness sees them, so that keeping up a lie is cheaper than starting one and coming
   clean has its own price. The owner sees them in the study log. They never reach another
   person's chat.
6. **A chosen lie is a decision, and is checked.** The reply contract stops describing it
   as something the reply "may" do. The reviewer's check for "said more than it chose to"
   covers a chosen lie as well as holding back. A draft that announces its own concealment
   is the same finding.
7. **Truthful execution, per part.** Openness is chosen for each part of a message. A
   part that reports what was executed is never offered `mislead`, and a lie on the
   personal part of the same message does not touch it. The study log's "held back" and
   "misled" filters match a turn when any part did; records of earlier policies, with one
   choice for the whole turn, still replay.

## Round F: acting of its own accord, and carrying plans

Depends on rounds A, C and D.

1. **Tool actions of its own inside a conversation** (owner's decision: yes, within its
   permission level). An intention of its own may carry a tool step, proposed by the model
   as a concrete action and priced by willingness. The motive may be an interest,
   curiosity or care as well as a grievance.
2. The tools are those its own activity is allowed at the permission level, by the same
   table as between chats. It never asks the person in the chat to confirm an action it
   chose for itself. Reaching a person stays a message of its own, decided, written,
   reviewed and gated, never a tool call: the bar on the owner-alert tool stays, here too.
   Every action is in the study log with its reasons. Whether it tells the person is its
   openness choice. What it reports as done must be true.
3. **Carrying a plan** (owner's decisions):
   - The reading reports the steps it sees in a request. The character decides whether to
     take the plan on.
   - An accepted plan sits on its own agenda beside its interests. Continuing it, on a
     later turn or between chats, is a decision of the usual kind.
   - It can stop partway, as a person can. Having said yes weighs on it: dropping an
     accepted plan has a price that grows with its sense of duty and with the bond, so it
     usually finishes and quits for a real reason. "Duty" and "persistence" here are
     built from settings the personality already has (loyalty, honesty, continuity,
     competence, patience and its drives); no new trait is added for them. It tells the person or not by its
     openness choice, and never claims a step it did not run.
   - It can give itself a plan of several steps for its own interests. Whether and how
     often it does comes from its personality: its drives, curiosity and persistence, not
     a schedule or a quota.
4. **A fuller drafted personality** (owner's decision): the drafting step also writes two
   or three starting interests and opinions. The wizard shows them and the owner can
   change or delete them before the character is created.

## Not in this plan

- **Research mode.** The second audit lists how it differs from the normal app: its
  between-chat loop lets the model pick the action, it writes no private thoughts, its
  chance is seeded, its digest may quote a summary, and it fills in default drives at
  birth. The owner decides on it separately.

## Tests the owner has asked to hold

Not to start until the owner says, because the backend model may change:

- a full day of its own life with tools on, including a mistreatment episode;
- the demand and insult measurement on the owner's model, which now also counts how
  often the writer goes against the decision and how often a turn ends in a notice.

## Order and who does what

A and B first (independent of each other), then C, D, E, F.

- Planning and agreement: the first agent and the second.
- Coding: a coding agent, at high effort for rounds A, B and C and extra-high for D, E
  and F. Coding tasks, as
  the second agent split them:
  - A1 owner token and who may call what (items 2 to 6, 12); A2 defaults, archive, wipe,
    Testing and tool-server repairs (items 1, 7 to 11, 13);
  - B1 everything scripted that is removed (items 1 to 8); B2 skills as offers (item 9);
  - C one task; D one task;
  - E1 the new setting, the reading's new facts, per-part openness and the pricing
    (items 1 to 4, 7); E2 its memory of its own lies and the checking of a chosen lie
    (items 5, 6);
  - F1 tool actions of its own in a chat and the drafted interests and opinions
    (items 1, 2, 4); F2 plans (item 3).
- Code review: the second agent. A second look by the first agent at rounds D, E and F.
- Tests, live checks, commits: the first agent.
