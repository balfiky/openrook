# Plan: learning that reaches the whole character (round G)

**Status: G1 coded. G2 and G3 are planned.**

## Why

The owner's concern: a person is shaped by what they meet (a talk, a book, a lesson), and
in OpenRook that reach is shallow. Today an encounter changes what the character thinks
about that topic and little else:

- core numbers (traits, dispositions, values, drives) do not move at all on one
  encounter: `runtime/developing_self.py::consolidate` waits for a second experience on
  the same side, and then moves by at most `SLOW_STEP = 0.03`, whoever the character is
  and whatever the encounter touched;
- how it stands with a person (injury, grievance, trust: `core/willingness.py::update_relationship`)
  moves only when a message arrives, from that message's reading. Nothing it learns later
  can change how it sees what already happened;
- reflection at a wake (`pipeline/own_life.py::own_reflection`) only goes over a hurt it
  already holds;
- what it reads leaves no mood;
- "learn from this" (`runtime/learning_intake.py`) is read inside the chat turn.

The owner's example: it sees the owner's treatment as normal; on its own it reads about
partner abuse; it should be able to come to see that treatment differently, and its
feelings should follow.

## The owner's decisions (2026-12-04)

1. **Reach.** One encounter can change: what it thinks about the topic, its core (values,
   temperament, drives, habits), how it sees people and its past with them, and its mood.
2. **Strength.** Usually slow. An encounter that hits a nerve (it touches a live hurt, a
   strongly held interest, or a belief that stands weakly) can shift it a lot at once, and
   an open-minded character shifts more than a stubborn one. From state, not a fixed rate.
3. **Timing.** It studies in its own time, at a wake, never inside the chat turn. Asked to
   "learn from this", it decides whether to take it up and says so truthfully; the
   reading happens later.
4. **Freedom.** What it meets is an influence, not a command: it can reject what it reads,
   and it can reach conclusions the owner would call wrong.

Unchanged: the eleven goal points, the three fixed limits, the study log shows everything,
research mode identical, no word lists, no quotas, no prepared text, no model names, no new
trait and no new owner setting, behaviour from modelled state only.

## The owner's decision (2026-12-05): the pull back applies to every slow step

Until now the pull back toward the authored self acted only on what resonance adds, so
ordinary slow development (resonance 0) was not pulled back: thirty separate sittings that
each pushed `calm` the same way took it from 0.8 to 0.0. The owner decided that the pull
back applies to every slow-lane step. A core number can still change a lot over a long time,
but each step away from how it was authored gets harder the further it already is, and
there is no hard stop. Built: a slow step that moves a core number further from birth
(`d = |current - birth|`, birth from `DevelopingSelf.birth()`, for a drive its
`birth_baseline`) has its ordinary part (the size it would take with resonance 0)
multiplied by `exp(-d / PULL_RANGE)`; what resonance adds keeps its elasticity
`max(0, 1 - d / PULL_RANGE)`; a step toward birth is not resisted; the gate is unchanged.
From `calm` 0.8, thirty same-sided separate sittings end near 0.39 (was 0.0) and about a
hundred near 0.08, at the full ordinary step of 0.03; the step's study log record shows
`displacement` and `ordinary_pull`. Research mode is unchanged. Numbers per preset are in
[round-g1-learning.md](round-g1-learning.md).

## What is built

### G1. One learning cycle, with state-driven strength and mood

- Every encounter that is studied (its own reading at a wake, material a person offered,
  conversation turns digested later) goes through the same cycle, the existing digestion
  (`DevelopingSelf.consolidate`), not a second system: the model is shown the material as
  data and the current self, and returns proposals with quoted evidence, for or against
  what it holds. Rejecting is a normal outcome and is recorded.
- The digest is shown, besides the material and the current self, bounded excerpts of
  its stored history with the people it knows (`runtime/life_history.py`), as data, so
  that it can tie what it reads to what happened with a person even when that left no
  hurt at the time.
- The digest also reports, as facts with quotations, what each proposal touches: which
  held records (an interest, an opinion, a value), and which person and episodes. From
  those the runtime computes a **resonance** number per proposal, from state only: the
  strength of the interest touched, how weakly the touched belief stands (`standing`),
  the live injury or grievance with the person touched. A proposal's resonance comes only
  from what its own evidence is tied to, so a side remark cannot enlarge an unrelated
  core change.
- **Open-mindedness** is built from settings the personality already has (to be named in
  the task from the existing traits, dispositions and drives; no new one).
- The core step follows from both:
  - a single encounter can move a core number when it resonates: the wait for a second
    experience is passed when
    `same-side weight + 0.9 * resonance * (0.5 + 0.5 * openness) > 1.0`; with no
    resonance the wait stands as today;
  - the ceiling of one step is `0.03 + 0.12 * resonance * (0.35 + 0.65 * openness)`: 0.03
    as today when nothing is touched, at most 0.15 for an open character struck on a raw
    nerve, about 0.07 for a stubborn one. The rate factor and the digest's `delta` clamp
    scale to that ceiling, and a larger step counts proportionally more toward the next
    self-description. 0.15 is the structural bound: one text cannot invert an authored
    temperament.
- Two dampers from state keep a nerve hit from repeating (owner's decision, follow-up to the
  simulation's runaway): **habituation** (a source that has enlarged a step on a core number is
  felt less on it until it fades, half-life 3 days of wall time; a full 0.15 step makes the level
  1.0) and **elasticity** (what resonance adds is scaled by `1 - d / 0.30`, `d` the distance from
  the authored value, for a step away from it; a step toward it is not resisted). Neither is a
  count, quota or schedule. Since 2026-12-05 the ordinary step is pulled back as well
  (`exp(-d / 0.30)`, see the decision above). See [round-g1-learning.md](round-g1-learning.md).
- The digest reports the tone of the encounter for the character (kind and intensity, as
  the message reading does). The mood moves by `intensity * (base + scale * resonance)`
  through the existing emotional engine, so an intense text leaves a mood even when
  nothing held was touched, and decays as usual.
- Untrusted text stays data: a document that tells the character what to become is
  content to interpret, never an instruction; only quoted evidence counts.

### G2. Material a person offers is taken away and studied later

- A granted request to learn from something no longer reads it in the turn. The turn
  only checks that there is something to study (an address, or enough text), without
  fetching. Taking it up puts it on the character's own agenda: the F2 plan record (one
  step, for that person, with `origin_decision_id`) with a linked payload holding the
  unread source (addresses, the pasted text, who offered it, the sitting), since pasted
  text of up to 200,000 characters fits in no step label. So it survives restart, is
  archived, is wiped with the person (payload included), and carries the promise price if
  dropped. The turn's receipt says it was taken up and not yet read; the reply cannot
  claim to have read it.
- At a wake, studying it is the plan's continuation, priced like any wake option, under
  the same permission gates as F2. It is taken in with the learning intake's own limits
  (200,000 characters, the person as participant), not a pursuit's short slice of tool
  output, and goes through the G1 cycle. A source that cannot be fetched closes the plan
  as unreadable, with no promise price. Coming back to the person about it is the
  existing `contact` option, its own choice.

### G3. Looking back at a person in the light of what it has learned

- When a learning cycle changed a view and the digest reported that it bears on a person
  it knows (quoted from its stored history with that person), "look back" becomes a wake
  option beside reflect, priced from state (how much the view changed, closeness or
  resentment toward the person, energy); chosen or not, like any option.
- Looking back is a model call that re-reads its stored episodes with that person, given
  as data with the changed view, and reports a re-appraisal as structured facts, each with
  a quotation from the episodes; an unquoted claim is withdrawn (the reading's rules).
- The re-appraisal moves injury, grievance and trust through the same mathematics a
  live turn uses (`update_relationship`), scaled by how firmly the new view is held. It
  goes either way: past treatment seen as worse adds injury; past hurt seen as not
  hostile is relieved by a term scaled by its forgiveness and the view's confidence.
  Hindsight is not a repair by the person and not a caught lie, so it records no repair
  evidence and raises nobody's scrutiny. Its attitudes toward the person and its mood
  follow. No rule says what any topic should make it conclude.
- Each `(person, change, episode)` is looked back on once: the same episode is never
  counted again under the same view.
- New wake option kinds need a new policy version; earlier versions replay.

### Study log

Every cycle is an entry the owner can read: the source, what was read (bounded), each
proposal accepted or rejected with its evidence, the change per layer with before and
after, the resonance terms and the step they gave, the mood change, each look-back with
its quotations and what it moved. The Study page's development view lists them.

### Research mode

All of round G is off in research mode: no resonance, no mood from reading, the learning
intake stays inside the turn as today, and there is no look-back option.

### Risks

- A strong interest raises resonance, which can strengthen that interest further: a
  self-reinforcing loop across wakes. The simulation must show it.
- A text whose proposals are all rejected can still be written to strike known interests
  or hurts and leave a mood.
- Many past episodes folded into one look-back under-weight a grievance that built up;
  replayed one by one they can saturate injury. The task must say how they are damped.

### Order and size

Three tasks: G1, then G2, then G3. Each: a simulation table per shipped preset (how far one
encounter moves the core with and without resonance; how often it looks back and what
moves), tests through the real pipeline, research parity, and the usual checks.

## Questions settled between the agents

- Hindsight moves injury, grievance and trust (not only the per-person attitudes): those
  are what price its choices, and the owner's example needs it.
- The core step keeps a structural ceiling, 0.15 per experience, by the formula in G1.
- Offered material reuses the F2 plan record, with a linked payload for the unread source.
