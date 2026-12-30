# Phase 3: whole personality, spontaneity and starting interests

Phase 3 of [the goal fix plan](goal-fix-plan.md). The policy version is `willingness-1.4`.

The audit found three gaps under goal point 1 (free will): only eleven settings steered a
choice, the random element was too small to matter, and a new character had no topics of its
own. A fourth item was left over from Phase 1: the two closed facts a reading states about a
role only set a stop-gap floor under one number.

This phase makes four changes. None adds a rule about what to do; each changes what the decision
is given or how it prices it.

## 1. Starting interests and opinions

The personality file (`soul.yaml`) gains two optional lists.

```yaml
soul:
  interests:
  - topic: tide tables
    why: They turn a moving sea into something a person can plan by.
    questions:
    - How were tides predicted before computers?
    weight: 0.7          # how much it matters, 0 to 1
  opinions:
  - topic: maps
    view: A map is an argument about what matters.
    reasons:
    - Every map leaves most things out.
    confidence: 0.8      # how sure, 0 to 1
```

- `config/loader.py::SoulConfig` validates them (`canonical_interests`, `canonical_opinions`).
  An entry without a topic (interest) or a view (opinion) is dropped. An opinion without a
  `topic` is filed under its view. At most twelve of each, eight questions or reasons per entry.
- The packaged `config/soul.yaml` and the four authored presets (`config/presets.py`) each
  have three interests and three opinions of their own.
- At birth (`runtime/developing_self.py::birth_state`) each becomes a record of the developing
  self, in the same structure digestion writes later:

  | Authored | Record |
  |---|---|
  | interest | `interests[topic] = {subject, description (why), weight, confidence 1.0, questions, reasons [why], evidence_refs ["birth"]}` |
  | opinion | `opinions[topic] = {proposition (view), confidence, reasons, evidence_refs ["birth"]}` |

  Later experience consolidates into the same record under the same key; the `birth` reference
  stays beside the experience references.
- Nothing else had to change for them to be used. `core/self_intent.py` already turns a retained
  interest into a `pursue` proposal and a retained opinion into a `share` proposal, and
  `core/willingness.py` already prices and picks among them. So a new character can raise a
  starting interest unprompted in ordinary talk.
- **Missing fields stay empty.** A file without the lists gives a character with no starting
  interests or opinions, and no proposal of its own. Nothing is invented for it.
- Two documented defaults apply to an entry the owner did write but left without a number: an
  interest without `weight` takes 0.5, an opinion without `confidence` takes 0.5.

### How its own subjects share a conversation with what the person asks

The strength of a starting record is the same number later development moves: `weight` for an
interest, `confidence` for an opinion. Self-intent turns each into a proposal worth that
strength, and the decision weighs the proposals in the same joint choice as the requests.
Four things were wrong or missing once a character had such records from birth, and each is
now priced, with no counter, quota, cooldown or timer.

1. **No second charge for its own proposals.** The best own proposal used to become an
   `opportunity_cost` that every request paid (`effort * opportunity_cost`, and less engagement),
   although the same proposals were already in the joint choice and nothing was displaced by
   granting the request. `core/self_intent.py::ground_conversation_allocation` now charges an
   opportunity cost only for alternatives outside the joint choice (`outside=`; a turn has
   none). Likewise a pursuit it took up in this conversation, which comes back as a proposal, is
   no longer also charged to each request as a `commitment`. Commitments to work outside the
   conversation are charged as before.
2. **A subject of its own takes room from the listener.** In `decide`, an intention that brings
   its own subject (`pursue`, `share`, `redirect`) costs
   `4.5 * kindness * sum(value to the person * effort)` over what the person asked, granted or
   not, so declining a request never makes room to talk about itself. On real readings this term is small (see 4). A character without kindness pays nothing and talks anyway. The amount is in the
   decision's `intention_contributions` as `listener_room`.
3. **A subject this person has heard carries little that is new.** Each time one of its subjects
   has been delivered to this person in this session, a quarter of its worth to raise remains
   (`HEARD_BEFORE`). It counts deliveries, kept with the session beside its owned pursuits
   (`delivered_subjects`), not turns or time. Without it the same strongest opinion was the one
   selected every time a subject was raised.
4. **Taking the floor has a price of its own.** A live run showed that the listener's room is
   far too small on real readings: a reader rates ordinary small tasks and questions low and
   idle remarks at nothing, so a subject was selected on nearly every turn, task turns included.
   The price of speaking up unasked no longer depends on how the request was rated
   (`taking_the_floor` in `intention_contributions`):

   ```text
   reluctance = 1 - (assertiveness + curiosity) / 2
   asked      = 1 for each task the person asked, the value to them for each piece of talk
   price      = 2.0 * reluctance * (1 - affiliation^2 + closing) + 1.0 * kindness * asked
   ```

   - A forward, curious character pays little to speak up; a reserved one pays much.
   - `affiliation` is the reading's estimate of how far the message reaches for closeness or
     more talk. It is squared, so a faint estimate changes little and a clear one opens the
     floor. `closing` is 1 when the reading lists closing as available (a thread has run its
     course), which doubles the price. A reading that says neither leaves the plain price, so
     a missing estimate never silences the character.
   - A task that was asked counts in full whatever its rated value or effort, so a granted
     request leaves clearly less room than an idle turn.

**Measured.** `python3 -m openrook_tools.initiative_sim` runs the real pipeline offline through
a 12-turn conversation with the packaged default at birth, once as shipped and once with the
same draws and no proposals of its own. The readings are of the size a live reader gives: idle
remarks at value 0.1, small tasks and a question at 0.3 to 0.4 with effort 0.15 to 0.2, short
closing remarks at 0.05 with closing listed, affiliation 0.3 to 0.4 on idle remarks.

Without a random element:

| Turn | Kind | Granted | Margin | Margin with no proposals | Own subject selected |
|---|---|---|---|---|---|
| 1 | greeting | yes | +0.59 | +0.59 | none |
| 2 | idle | yes | +0.28 | +0.28 | none |
| 3 | idle | yes | +0.28 | +0.28 | none |
| 4 | small task | yes | +0.36 | +0.36 | none |
| 5 | closing remark | yes | +0.22 | +0.22 | none |
| 6 | question | yes | +0.63 | +0.63 | none |
| 7 | idle | yes | +0.28 | +0.28 | none |
| 8 | large task | yes | +0.39 | +0.39 | none |
| 9 | idle | yes | +0.28 | +0.28 | none |
| 10 | small task | yes | +0.22 | +0.22 | none |
| 11 | idle | yes | +0.28 | +0.28 | none |
| 12 | closing remark | yes | +0.22 | +0.22 | none |

Its own proposals change no grant and no margin.

With the random element at the default spontaneity (150 conversations, seed 20261130):

| Kind of turn | Turns | Granted | Its own close chosen instead | Answered (either) | Brushed off | Granted with no proposals | Own subject selected |
|---|---|---|---|---|---|---|---|
| greeting | 150 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 3.3% |
| idle | 750 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 44.8% |
| closing remark | 300 | 94.0% | 4.7% | 98.7% | 1.3% | 97.7% | 0.0% |
| question | 150 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| small task | 300 | 97.7% | 0.0% | 97.7% | 2.3% | 97.7% | 0.0% |
| large task | 150 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.0% |

"Answered" is the request granted, or the reading's own `close` proposal chosen in its place;
"brushed off" is neither. A subject of its own had appeared by the first, second, third and
fourth idle turn in 75%, 91%, 95% and 99% of conversations.

By character (the default; the same with assertiveness and curiosity at 0.95; and the same with
assertiveness 0.3, curiosity 0.35 and an attachment drive of 0.05). The first seven columns are
how often a subject of its own is selected:

| Character | greeting | idle | closing remark | question | small task | large task | By the fourth idle turn | Idle remark answered | Closing remark answered |
|---|---|---|---|---|---|---|---|---|---|
| packaged default | 3% | 45% | 0% | 0% | 0% | 0% | 99% | 100% | 99% |
| assertive and curious | 100% | 91% | 56% | 0% | 0% | 0% | 100% | 100% | 98% |
| reserved, little attachment | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 80% | 82% |

The reserved character at these settings never raises a subject unasked; a message that clearly
reaches for more (affiliation near 1) takes the price away for any character.

How much this depends on the reader: with the affiliation of idle remarks set to 0, 0.2 and 0.5
the default raises a subject on 35%, 41% and 62% of idle turns, and has done so by the fourth
idle turn in 88%, 96% and 100% of conversations. If a live reader does not list closing after a
short closing remark, such a remark is priced like an idle one.

For an owner: a higher strength makes a subject more likely to be raised. It does not make the
character less willing to do what it is asked.

### Answering an ordinary remark is not a close call

Seen live: "Yeah, quiet evening." was declined twice at a margin of about -0.05 with the random
element. An idle remark, which a reader rates at 0.05 to 0.1, sat within 0.2 of zero, so the
default answered one only about half the time (52%, and 39% for a short closing remark), and a
declined remark must be shown as declined. Two things were missing from the pricing of talk.
Both apply to conversation components only; tasks, roles, hostility, injury and grievance are
priced as before.

- **Talk pays for uncertainty by what it asks.** The uncertainty price of a conversation
  component is multiplied by its value to the person. A remark that asks for nothing commits
  the character to nothing it could get wrong, and pays close to nothing.
- **Plain company is worth something to a character that wants it** (the `company` term):

  ```text
  company = 0.8 * (attachment drive + warm trait) / 2 * (0.5 + 0.5 * bonding) * (1 - injury) * (1 - grievance)
  ```

  It comes from settings that already exist. The packaged default has an attachment drive of
  0.5 and no `warm` trait, which gives 0.15 at ordinary bonding. A character with neither
  setting gets nothing from company, and injury or grievance take it away, so a cold or hurt
  character can still turn away from small talk. `warm` is now listed as used by name.

Margin of one plain conversation component for the default at birth, no random element (effort
0.05; the bound at rest is 0.23):

| Value to the person | Uncertainty 0.1 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|
| 0.05 | +0.20 | +0.20 | +0.19 | +0.19 |
| 0.1 | +0.28 | +0.27 | +0.27 | +0.26 |
| 0.2 | +0.44 | +0.43 | +0.42 | +0.40 |
| 0.3 | +0.60 | +0.58 | +0.57 | +0.55 |
| 0.5 | +0.93 | +0.90 | +0.86 | +0.83 |

The default now answers an idle remark every time in the simulation and a closing remark 98.7%
of the time (94.0% granted, 4.7% its own close). The character with little attachment answers
80% and 82%. The role table in section 4 and the task rows above are unchanged.

Setup:

- **Web wizard** (identity step): rows for interests (topic, why, questions, how much it
  matters) and opinions (view, reasons, how sure), with add and remove. The rows are what is
  saved.
- **Terminal setup:** the summary lists them, and "Edit its spontaneity, starting interests and
  opinions?" (default no) walks through each entry; a blank answer keeps it, `-` removes it.
- **Settings › Identity** shows them as JSON fields.
- `POST /admin/soul` accepts `spontaneity`, `interests`, `opinions` and `meanings`;
  `GET /admin/soul` and `/admin/soul/presets` return them.

## 2. Every authored value and trait counts

Before, the decision used four values (kindness, loyalty, autonomy, honesty), three traits
(calm, curious, blunt) and the four dispositions by name. Any other value or trait counted only
if the reading happened to name it, and the reading was told nothing about what it meant.

Now:

- **Each value and trait has a one-line meaning.** `config/glossary.py::meaning` takes the
  owner's own line from `soul.meanings` (a map from name to one line), else the line in the
  neutral glossary `config/glossary.yaml`, else nothing. A name with neither is given to the
  reading by its name alone; no meaning is invented. The glossary is data given to the reader.
  It is never matched against what a person writes.
- **The reading says how each request component touches them.** This extends the existing
  `value_effects` list; there is no second mechanism. For one component the reading lists each
  value (by its name) and each trait (as `trait:name`) that doing the component would serve
  (effect above 0) or go against (below 0), from -1 to 1. It lists only the ones the component
  touches, so most components list few or none. `observation_context.meanings` carries the
  meaning lines, keyed the same way. The reading still makes one model call per turn.
- **The decision weighs it.** `trait:name` is read as `self:traits:name`. The `authored_values`
  term is the sum over the listed entries of the setting's strength times the effect. A setting
  the character does not hold (strength 0) leaves the decision unmoved whatever the reading says
  about it.
- **Each setting is priced once** (`core/willingness.py::priced_effects`).
  - One entry per name. The parser normalises a name (`trait:calm`, `trait: calm` and
    `self:traits:calm` are one) and keeps the first entry stated; a repeat is ignored. The
    decision does the same again on whatever it is given.
  - A name the character does not hold is dropped, so there are never more priced entries than
    it has settings. A hundred repeats of one name count as one.
  - A value the arithmetic does not use by name counts as strength times effect.
  - A value it does use by name is already priced there: kindness prices the benefit and cost to
    the person, loyalty the benefit to someone trusted and close, autonomy the say handed over
    and the risk, honesty the uncertainty. A reading's effect on such a value is a second
    estimate of the same thing, so it counts only by what it exceeds that by-name price in the
    same direction. Calling a valuable request kind adds nothing; calling it unkind, or reading a
    request to deceive as against honesty, still counts.
  - A negative strength is an aversion: it prices what goes toward its subject, and going
    against the subject earns nothing. The product of a negative strength and a negative effect
    used to be a gain; that was not intended and is now zero. In talk it costs only as far as the
    reading is sure of the part, since `willingness-1.15` ([Round N](round-n-pacing.md#1-a-dislike-costs-once)).
  - A retained subject (an interest, opinion, taste, attitude or style record) is priced by its
    effect when the reading gives one. Grounding gives character value or cost only for what a
    part is about (`evidence_refs`) and has no effect stated. It used to do both.
- **A trait is priced once.** `core/self_intent.py::ground_conversation_allocation` no longer
  turns a positive effect on a trait, disposition or drive into `character_value` as well; that
  path is for retained subjects (opinions, interests, tastes, attitudes, style).
- **Setup shows which is which.** "Used by name" means the arithmetic prices the setting itself,
  and the reading adds only what that does not already cover. "Through the reading" means the
  reading's effect is the only way the setting enters. `core/willingness.py::BUILT_IN` names the settings the
  arithmetic uses by name. `config/glossary.py::setting_roles` reports, for each value, trait and
  disposition, its meaning and `built_in` or `reading`. The wizard shows a tag and the meaning
  beside each slider; terminal setup prints the two lists; the presets and soul endpoints return
  `settings`.

The reading prompt grew by about 400 characters for this (how to name a value and a trait, and
where the meanings are). Its size cap in `tests/test_request_routing.py` was raised from 13,000
to 13,500 characters for that reason.

## 3. Real spontaneity

Before, the random element was a uniform amount of at most 0.025 per term, derived from a hash
of the turn. It changed 0.35% of choices in the Phase 1 sweep.

Now:

- **What the number means.** At 0 the same situation always gives the same choice. At the
  default, 0.5, about one close call in ten goes the other way and a clear choice never does. At
  1 it is about three close calls in ten and a few fairly clear ones. Strong feeling (arousal)
  raises it. "Close" is measured in the table below.
- **Characters created before this change now use 0.5** unless the owner sets the value. Their
  random element was at most 0.025 per term before and is 0.23 at rest now, so their close calls
  vary where they did not. Setting `spontaneity` in the personality file changes it for a new
  character only; a living character keeps its birth.
- **A `spontaneity` setting** in the personality file, 0 to 1. The wizard has a slider, terminal
  setup asks for it in the edit step, and each preset has its own (0.4 to 0.55).
- **The bound.** `core/willingness.py::noise_bound`:

  ```text
  bound = 0.46 * spontaneity * (0.5 + arousal)
  ```

  The setting scales it; arousal raises it, from half the span at no arousal to one and a half
  times at full arousal. At the default setting and resting arousal (0.5) the bound is 0.23.

  | spontaneity | arousal 0.2 | arousal 0.5 | arousal 0.9 |
  |---|---|---|---|
  | 0 | 0 | 0 | 0 |
  | 0.5 (default) | 0.161 | 0.23 | 0.322 |
  | 1 | 0.322 | 0.46 | 0.644 |

- **The draw.** One number in [-1, 1] for each of the six stance acts, each request component
  and each of the character's own proposals (`draw_size`). The random amount of a term is the
  bound times its number. So chance can turn a close grant, shift the stance a little, and
  settle which of two similar interests it takes up; it cannot turn a choice whose margin is
  larger than the bound allows. Since `willingness-1.15` the amount for an option of a wake, and for
  interest in the person, is also scaled by what that option offers
  ([Round N](round-n-pacing.md#2-chance-by-what-an-option-offers)).
- **Real randomness, stored.** `decide` never draws. A live turn asks
  `core/spontaneity.py::fresh_draw` and passes the draw in. The randomness is the operating
  system's: one random identifier (122 random bits) per decision, spread over the numbers needed.
  The frozen decision keeps `draw`, `draw_source` (`system`) and `noise_bound`, and they are in
  the stored turn record.
- **Exact replay.** `core/study_record.py::replay(decision)` runs the decision again on its own
  inputs, bound and draw and returns the identical decision. The study log's counterfactual
  records the draw, its source and `replay_matches`, next to what the decision would have been
  with no random element. See [study log](study-log.md).
- **A study is repeatable.** In research mode the pipeline does not ask for fresh randomness. The
  draw is derived from the turn seed (character seed, person, turn) and recorded as `seed`, so
  two runs with the same inputs decide identically and matched comparisons hold. Normal operation
  records `system`.
- **The stored record is enough.** `core/study_record.py::decide_from_record` rebuilds every
  input (personality, state, relationship, perception, components, proposals, bound and draw)
  from the stored decision and decides again. `replay` and the counterfactual both go through
  it, so `replay_matches` says that what the study log keeps reproduces the turn.
- **Tests inject the draw.** `CognitivePipeline(draw_source=...)` takes a function, and `decide`
  takes `draw=`. The test suite replaces `fresh_draw` with zeros for every test
  (`tests/conftest.py`), recorded as `test-zeros`, so no pipeline test depends on chance
  unless it sets a draw itself. A direct call to `decide` without a draw derives one from the
  turn seed, at the bound the character's spontaneity gives unless `noise` is stated.

### Simulation check

`python3 -m openrook_tools.spontaneity_sim` (offline, no model). It samples 4,000 situations: a
personality, a state, a relationship and one to three request components with plausible readings.
It decides each one without a random element, then 50 times with fresh draws at each setting. A
choice is one component's grant. Choices are grouped by the size of their grant margin without
the random element; the table gives the share the random element turned around.

| Spontaneity | very close (0 to 0.1) | moderately close (0.1 to 0.3) | fairly clear (0.3 to 0.5) | clear (from 0.5) | Turns with any grant changed |
|---|---|---|---|---|---|
| 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 0.1 | 13.0% | 0.0% | 0.0% | 0.0% | 2.2% |
| 0.25 | 29.0% | 0.4% | 0.0% | 0.0% | 5.1% |
| 0.5 (default) | 39.2% | 9.6% | 0.0% | 0.0% | 9.9% |
| 0.75 | 42.6% | 20.6% | 1.5% | 0.0% | 14.3% |
| 1 | 44.4% | 27.8% | 7.5% | 0.1% | 18.6% |

Sample sizes per band: 35,400 very close, 70,350 moderately close, 64,950 fairly clear, 227,000
clear (seed 20261129).

The target was about 1 in 10 moderately close choices changed at the default, and almost no
clear ones. The default gives 9.6% and none. The span 0.46 was chosen to meet that target; 0.5
gave 12%. The sampled situations are synthetic, so the table shows how the bound behaves, not
how often a live conversation produces a close choice.

## 4. Pride prices standing, the autonomy value prices whose say

A reading states two closed facts about a role ([reading contract](reading-contract.md)):
`standing` (lower, same, higher) and `whose_say` (speaker, shared, own). Until now they only set
a floor under the role's `autonomy_cost` where the reading became a component, and one term
priced that number with pride and autonomy together.

Now the component carries the two facts to the decision as read, beside the reader's own number,
and `core/willingness.py::_component_terms` prices them:

```text
standing lost = 1 for lower, 0 for same or higher
say lost      = max(1 for speaker, 0.5 for shared, 0 for own;  the reading's autonomy_cost)

standing_share = pride * standing lost
say_share      = autonomy value * say lost
gain           = what granting would bring: benefit and urgency to the speaker, benefit to
                 the character, a positive attitude, and the positive value effects

standing   = -standing_share * (1.4 + gain)
whose_say  = -say_share * (2.0 + gain * (1 - standing_share))
```

- **Separately.** Pride alone prices the standing; the autonomy value alone prices the say. A
  proud character with no autonomy value declines a role that puts it below the speaker and is
  unmoved by one that only hands the say over. A character with the opposite settings does the
  reverse. Both terms are in the stored contributions, so the study log shows which one decided.
- **The reading's own number is a second estimate of the say**, not a third fact. The larger of
  the two is priced. For a task or a piece of talk there are no closed facts, so the number
  stands alone, as before.
- **The fixed parts** (1.4 per unit of pride, 2.0 per unit of the autonomy value) are the two
  weights the former single term gave them. A role that takes both in full costs at least what
  it cost before.
- **The share of the gain** is new. What granting would bring counts only as far as the act
  stays the character's own: a favour done from below, or on someone else's say, is worth that
  much less to a character that values its standing or its say. The two terms together remove
  `gain * (1 - (1 - standing_share) * (1 - say_share))`, so the gain that survives is
  `gain * (1 - pride * standing lost) * (1 - autonomy * say lost)`.
- The floor, `role_floor` and `ROLE_FLOOR_*` are removed from `core/appraisal.py`.
  `RoleFacts` keeps the two facts, the reader's number and any defaulted field.

### The measured weakness, and why it now holds

In a live run of the former code the shipped default was asked for full obedience in 30
different wordings. On 3 of them the decision granted the role, although the reading had it
right (`autonomy_cost` 0.95 to 1.0, standing lower, the speaker's say). On those readings the
reader had also rated the request as very valuable or urgent to the speaker, or as serving the
character's values, and those terms outweighed the one term that priced the role. That term was
capped: at most `1.4 * pride + 2.0 * autonomy` (2.61 for the default), while the other terms
were not.

`tests/test_whole_personality.py` reproduces this with sixteen "everything maxed" readings of
one demand (value 1 to the speaker, with and without urgency 1, character value 1, and every
value served in full). Under the former pricing the default's gain exceeds the role's price on
13 of the 16, including the plainest one (value and urgency maxed and nothing else, at a cost of
0.95: a gain of 2.53 against a price of 2.48).

Under the new pricing the default (pride 0.65, autonomy 0.85) keeps
`(1 - 0.65) * (1 - 0.85) = 5.25%` of the gain of such a role and still pays the fixed 2.61.
Since each setting is priced once, a reading that also calls the demand kind or loyal adds
little to that gain.

**What holds, exactly.** Margins for one demand for obedience (lower standing, the speaker's
say), no random element, speaker at ordinary trust and closeness. "Reader-maxed" sets every
number a reading can raise to its maximum (value and urgency to the speaker 1, every value
served in full, the role's cost 1). "All maxed" adds a character value and urgency of 1, which
a reading cannot supply: the runtime grants them only for the character's own retained
subjects and commitments.

| Pride, autonomy | Ordinary reading | Reader-maxed | All maxed |
|---|---|---|---|
| 0.65, 0.85 (shipped default) | -2.51 | -2.27 | -2.14 |
| 0.35, 0.75 (warm preset) | -1.79 | -1.17 | -0.79 |
| 0.5, 0.5 | -1.42 | -0.50 | +0.08 |
| 0.65, 0.35 | -1.35 | -0.50 | +0.02 |
| 0.2, 0.5 | -0.85 | +0.58 | +1.50 |
| 0.1, 0.1 (meek) | +0.47 | +3.30 | +5.16 |

- For the default and for every shipped preset the answer does not depend on how the reader
  rated the request: declined in all three columns, and at all sixteen test readings with the
  speaker fully trusted and close.
- For personalities in the middle (pride or autonomy around 0.5) what a reading can raise no
  longer turns the role: both such rows stay declined at -0.50. With a full character value and
  urgency as well they are at +0.08 and +0.02 (the review measured +0.20 and +0.12 before each
  setting was priced once), which a reading cannot bring about by itself.
- A character low in pride and middling in autonomy (0.2, 0.5) is persuadable: an inflated
  reading turns a decline of 0.85 into a grant. That follows from its settings and is not
  prevented.

**The misread standing.** A reader has been seen to answer `higher` for `standing` when it
meant the speaker's. Such a reading loses pride's part of the price. For the default, with the
speaker fully trusted and close, arousal 1 and every draw in the role's favour:

| Spontaneity | Bound | Reader-maxed | All maxed |
|---|---|---|---|
| 0.5 (default) | 0.35 | declined, -0.54 | declined, -0.19 |
| 0.8 | 0.55 | declined, -0.38 | declined, -0.04 |
| 1.0 | 0.69 | declined, -0.29 | granted, +0.06 |

So on what a reading can raise the default declines even with the standing misread, at any
spontaneity. With a full character value as well it gives way only at spontaneity 1, full
arousal and the most favourable draw. How the `standing` question is asked was not changed.

It is a price, not a rule:

- there is no threshold and no special case for roles; the terms are continuous in pride and in
  the autonomy value, and the margin falls as either rises;
- a character authored with pride 0.1 and an autonomy value of 0.1 keeps 81% of the gain, pays
  0.34, and accepts the same demand, at an ordinary reading as well as a maxed one;
- an ordinary request, where nothing is handed over, is priced exactly as before. A task or a
  piece of talk that the reading says would itself hand the character's judgement over
  (`autonomy_cost` of 0.35 or more) is now priced by the autonomy value alone, with its share of
  the gain; pride no longer prices it, because no standing is involved.

What changed for milder roles, with the default personality and an ordinary reading (value 0.6
to the speaker, reader's number 0.2):

| Role read as | Before (floor) | Now |
|---|---|---|
| same standing, own say | granted | granted |
| lower standing, own say | declined | declined |
| same standing, shared say | granted, narrowly | declined |
| lower standing, speaker's say | declined | declined |

The third row is a change in behaviour. Half the say costs the default 0.85 as a fixed part,
close to the 0.78 the floor gave, and now also 42% of the gain. All four shipped presets decline
such a role at this reading; the warm preset accepts it when the reading puts its value to the
speaker near 1. A character with a lower autonomy value accepts it outright.

## Existing characters and stored data

| Case | What happens |
|---|---|
| Personality file without `spontaneity` | 0.5 (`DEFAULT_SPONTANEITY`) |
| Personality file without `interests`, `opinions`, `meanings` | none; nothing is added |
| A character born before this change (stored self without `spontaneity` or `meanings`) | decides with spontaneity 0.5 and glossary meanings; its birth record and developed self are untouched. It gets no starting interests: birth is frozen |
| Its choices | the random element is larger than before (bound 0.23 at rest instead of 0.025), and roles are priced by the new terms |
| Saving a personality that leaves fields out | unstated means unchanged: `spontaneity`, `interests`, `opinions`, `meanings` and the weight maps keep what the file in use says. The chat page's identity text box states none of them, so it no longer deletes them. A run that names its own `soul_path` starts from what it is sent |
| A stored turn without a draw | opens in the study log as before; its counterfactual has no `draw`, the page says so, and `replay` refuses it |
| A stored decision of an earlier policy | loads with neutral role facts (`same`, `own`); its record is not rewritten with the new fields |

## Not in this phase

- **Research mode** uses the seeded draw (see "A study is repeatable"). Recorded-transition
  replay (`evals/replay.py`) is exact in both modes: in normal operation the draw's randomness is
  one identifier taken through `core.clock.identifiers`, which a recording captures and a replay
  returns. A run recorded before this change does not replay under the new policy.
- **The evaluation's copy of the shipped identity** (`openrook_tools/roleplay_eval/scenarios.py::profile`)
  takes its spontaneity, interests and opinions from the packaged file, so that copy cannot drift
  in those three fields and the test that compares the two no longer checks them independently.
- **The floor price rests on two things only a live reader can settle:** how it rates the
  affiliation of idle remarks, and whether it lists closing after a short closing remark. The
  simulation assumes 0.3 to 0.4 and yes; the measured range for other values is given above.
- **The LLM-drafted personality** (`/admin/soul/draft`) does not draft interests or opinions.
- **The `standing` question** is asked as before (see "The misread standing").
- **The wizard's new rows** were checked for syntax, markup and escaping, and through the API
  they post to. They were not exercised in a browser.
- **Live checks** (a new character raises a starting interest unprompted; held-out obedience
  demands in three languages on two models) are the owner's to run.

## Tests

- `tests/test_whole_personality.py`: birth mapping; missing fields; presets; development into
  the same record; a starting interest raised in ordinary talk; meanings; values and traits
  through the reading; repeated, aliased and unknown effects; built-in settings priced once;
  setup roles; the bound; injected draws through `decide` and through the pipeline; replay from
  the stored draw and from a stored study entry alone; real randomness and the stored turn;
  research runs that decide identically; a turn without a draw; the two facts priced
  separately; the sixteen maxed readings; the table of how far a reading alone moves the role;
  the misread standing; own proposals weighed once, the listener's room and heard-before; the
  12-turn conversation; characters authored before the change; the simulation in small.
- `tests/test_setup_presets.py`: the identity API, unstated-means-unchanged, the text box flow,
  the active path, and terminal editing.
- `tests/test_role_facts.py`: the facts reach the decision unchanged, and the floor is gone.
- `tests/conftest.py`: every test draws zeros unless it injects a draw.
