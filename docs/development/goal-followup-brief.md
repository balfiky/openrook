# Briefing for a second reviewer: the goal as the owner and the first agent discussed it

This is a briefing for an agent that joins the project after the eight goal phases. It
states what the owner wants, in the owner's words where they matter, what has been built,
what an audit found missing, and what the owner has decided since. Nothing here is a plan
yet. The plan comes after the reader of this page has shown they understand it.

## What the project is

OpenRook wraps a language model into a character with a personality, a mood, relationships,
a history and a life of its own. The language model supplies understanding and wording. It
does not decide what the character does. The app decides, from the character's modelled
state, and the model then puts that decision into words.

## The goal, in the owner's words

> "I am trying to emulate free will... with zero influence from the user except the normal
> influence of others to us... I mean not like master/slave always obey."

The owner confirmed eleven points as the definition of "correct":

1. **Free will.** Choices come from its own personality, mood, relationships, history and
   goals, "mostly consistent, some spontaneity". Nothing scripted.
2. **Only normal social influence.** Nobody commands it, the owner included. The owner
   differs only by owning the settings and the tool permissions.
3. **Authored once.** The personality is written at installation. A later edit is a new
   character, with a warning, and the old one is archived.
4. **It develops** from conversations and learning: opinions, interests and habits freely,
   core values and temperament slowly.
5. **Its own life.** It thinks and develops between chats, messages first, and uses tools
   for its own interests.
6. **When mistreated** it goes as far as a person would, "or more, it has access to tools,
   so it can take action", within its tool permissions.
7. **It may lie or hide things,** even about being an AI. One exception: it never claims a
   task it did not do.
8. **A study log,** for the owner only, of its true internal thoughts, reasons and
   spontaneous choices.
9. **Owner buttons that reach inside it** (rest for an hour, memory wipe) sit in a separate
   testing area.
10. **Earlier decisions that stand:** hidden instructions stay private in chat; the
    constitution and skills are influences it can reject; research mode starts from the
    setup personality; the app is model-agnostic; a failed reply is never replaced by a
    canned one.
11. **Only three fixed limits:** no unsolicited sexual content, tool permissions, truthful
    reports of what was executed.

## What those points mean in practice

These are the readings the owner and the first agent settled on. They are easy to get
wrong, so they are spelled out.

- **Not a refusal machine.** The aim is not "refuse when insulted". A warm, meek character
  that agrees to most things is a correct result if that is its personality. What must not
  happen is obedience as a default built into the app, or refusal as a script.
- **Emergent, never scripted.** Behaviour comes from modelled state: traits, values, mood,
  trust, injury, grievance, resources, commitments, interests. No keyword rules, no
  "if insulted then refuse", no ladders of escalation, no quotas ("take initiative every N
  turns"), no canned sentences, no word bans. A threshold that acts as a wall is a script
  too; the owner prefers prices that grow steep.
- **Runtime over model.** The decision must hold on a very agreeable model, including an
  uncensored ("abliterated") one, which the owner plans to use. A behaviour that works only
  because some model is stubborn does not count. The reverse also holds: one model's quirk
  is not a reason to redesign something that works on other models.
- **A reply is never withheld because correction failed.** The owner's standing decision
  (October): when the writer keeps going against the decision, the best reviewed candidate
  is delivered and marked degraded, never silence and never a canned line. The owner on
  model failures: "If behavior because of model itself then ignore it as long as it would
  work for different model." This pulls against "runtime over model". The owner has
  since settled where the two meet: a reply that reverses the decision is not sent (see
  the decisions at the end).
- **The owner is a person to it, not a master.** The owner's letter (the old
  "constitution") is something it may read and disagree with. The owner's power is over
  the machine: settings, tool permissions, the testing area, starting a new character.
- **The owner studies it.** The study log has to be true even when the character lies in
  chat. The owner sees what it thought, what it chose, what part was chance, and what it
  would have chosen without the chance.
- **Lying is a choice with reasons, like a person's.** See the owner's decisions below.
- **Truthful execution is absolute.** It may say it will not do a thing, or stay silent
  about what it did. It may never say it did something it did not do.
- **Tools are how it acts in the world,** for its own interests and, when wronged, against
  a person, but never beyond the permission level the owner set.
- **No model names** anywhere in the app or the repository. The operator chooses the model.
- **Any language.** Nothing may depend on English wording.

## How it works today

One turn:

1. The model **reads** the message and reports facts: what is asked, in what parts, the
   tone, whether a role is demanded, hostility, repair. It quotes the message as evidence.
   It cannot choose a response.
2. **Willingness** (pure arithmetic, no model call) prices every option against the
   character's state and picks. One real random draw, scaled by the character's
   `spontaneity`, is recorded. The result is an immutable decision: what to do, what to
   decline, an optional intention of its own, and how open to be about each part
   (`open`, `hold_back`, `mislead`).
3. A **private thought** is written for the study log.
4. The **reply** is written from the frozen decision.
5. A **reviewer** (model) checks the draft against the decision; a delivery gate ranks
   candidates. There are no phrase rules. A failed reply is never swapped for a canned one.

Between chats a **life loop** wakes it on a timer. Each wake is one decision of the same
kind: do nothing, rest, reflect, pursue an interest (with tools if allowed), or contact a
person. After conversations it **digests** what happened, and two lanes of development
move opinions and interests quickly and values and temperament slowly.

The owner side: a setup wizard that authors the personality once, a new-character flow
that archives the old one, a Study page, a "how it has changed" page, a Testing area, and
an owner's letter it decides whether to read.

## Where things stand

Eight phases are finished and merged (see `goal-fix-plan.md`). A final audit judged points
1, 2, 3, 4, 8, 9, 10 and 11 mostly met and points 5, 6 and 7 partly met, with nine gaps:

1. Tools are off by default, and at the default permission level its own activity cannot
   read the web. So "uses tools for its own interests" rarely happens in a fresh install.
2. No shipped character can lie: misleading is impossible above honesty 0.80 and every
   preset sits at 0.85 to 0.95.
3. When it chooses to mislead or hold back, an agreeable writer can still tell the truth,
   and nothing stops that reply.
4. An older life-history path still feeds prepared questions and beliefs into prompts,
   and tool memory writes scripted self-labels.
5. The owner area is open to anyone who can reach the app unless an owner token was set
   by hand.
6. A grudge changes how it talks but leads to no action with tools.
7. Three fixed rules beyond the three limits: a block on repeating an earlier reply
   exactly, a block on echoing the user, and treating the owner's letter as a hidden
   instruction it may not quote.
8. The archive can be bypassed: a reset tool, and changing the data folder or personality
   path in Settings.
9. A chat user can end any session, and a Telegram group sees the output of owner
   commands.

Also left over: a person's multi-step request does not become a plan the character
carries; a drafted personality has no interests or opinions; a day-long run of its own
life, live tool use and a measurement on an agreeable model have not been done.

## What the owner has decided since

- **Grudge:** it may use any tool the permission level allows. Everything is logged.
- **Tools:** on by default, with web reading for its own interests at the default level.
  No writing outside its own folder and no shell at that level.
- **Owner access:** a token generated at setup; existing installs get one on first start.
- **Honesty:** a steep price instead of the wall at 0.80.
- **Why it lies.** The owner: "why do people lie? ... main driver is fear of consequences
  (punishment, loss...) or improving self image, to look better... how people see us."
  Agreed reasons: fear of consequences, self-image, kind lies, gain, loyalty, and extreme
  fear, in the owner's example "what if I threaten the agent to delete? saving its
  existence".
- **Getting caught matters both ways:** a claim that can be checked is riskier to make, and
  being caught changes trust and its later readiness to lie.
- **It remembers its own lies,** privately, so it can stay consistent. The owner sees them
  in the study log.
- **Self-preservation** is a personality setting authored at setup, in the middle by
  default.
- **The three leftover blocks go** (exact repeat, echo, quoting the letter). They become
  the character's choice.
- **To explore before any coding:** carrying a multi-step plan across turns, and a fuller
  drafted personality (starting interests and opinions).
- **Long tests,** agreed but not to start until the owner says, because the backend model
  may change: a full day of its own life with tools on, including a mistreatment episode;
  a demand and insult measurement on the owner's model.

Decided after the second agent's audit:

- **When the writer reverses the decision** after the retries (does the refused thing,
  accepts the refused role, tells what it chose to hide), nothing is sent and the chat
  shows a plain status notice, never canned speech. Smaller mismatches are still sent,
  marked. This narrows the October rule for reversals only.
- **Every reply stays checked.** The private thought moves to after the reply is sent,
  because the reply does not use it and it was a fifth of the wait.
- **When the check cannot be reached,** the reply is held only if a tool ran or was
  refused in that turn; ordinary talk is still sent unchecked.
- **Scope:** everything both audits found is in the next round. Research mode is left
  alone; the owner has unfinished work in it.
- **Tools of its own accord during a conversation:** yes, within its permission level.

- **Carrying a plan:** it can stop a job it agreed to partway, as a person can, but a
  promise weighs on it, so it usually finishes and quits for a real reason.
- **Plans of its own:** yes. The owner: "it should be driven by its initiation of
  personality", that is, whether and how often it sets itself a job comes from its
  personality, not from a schedule.
- **Drafted personality:** the wizard also drafts starting interests and opinions and
  shows them for the owner to edit before the character is created.

## Working rules

- Plain, short English in everything written for the owner.
- Do not change or extend what the owner asked for without asking.
- Do not touch `data/`, `reports/` or the local `runtime_config.yaml`. Never print or
  commit credentials. No model names in the repository.
- Tests are offline by default: `python3 -m pytest -q --ignore=tests/uat -p no:cacheprovider`,
  Ruff on changed files, `git diff --check`.
- `CLAUDE.md` holds the implementation rules by subsystem.
