# Goal fix plan

This plan closes the gaps found in [the goal audit](goal-audit.md). The goal's eleven points are
listed there; this plan refers to them as G1 to G11.

The plan has eight phases. Each phase is one or more commits, and each must pass its own checks
before the next one starts.

## Status

All eight phases are done in code and tests. Each phase's checks were offline; the live checks the
plan names for most phases are still to be run on the owner's backend (see the leftovers below).

| Phase | State | Where it is described |
|---|---|---|
| 1 Perception by understanding | Done | [reading contract](reading-contract.md), [request routing](request-routing.md), [review contract](review-contract.md), [delivery gate](delivery-gate.md), [phase 1](phase1-willingness.md) |
| 2 Study log foundation | Done | [study log](study-log.md) |
| 3 Whole personality, spontaneity, starting interests | Done | [phase 3](phase3-whole-personality.md), [developing self](phase2-developing-self.md) |
| 4 Development that fits the goal | Done | [phase 4](phase4-development.md) |
| 5 Its own life | Done | [phase 5](phase5-own-life.md) |
| 6 Honesty as a choice, private thoughts | Done | [phase 6](phase6-openness.md) |
| 7 Owner controls | Done | [phase 7](phase7-owner-controls.md) |
| 8 Cleanup and documentation | Done, except the final audit below | this file; `CLAUDE.md`; [architecture](../ARCHITECTURE.md) |

The Phase 8 "done when" (a final audit against G1 to G11 on fresh held-out scenarios, by the method of the first
audit) has not been run. Changelog entries for all eight phases are in
[changelog-goal-phases.md](changelog-goal-phases.md), ready to paste into `CHANGELOG.md`.

### Known leftovers

Gathered from the phase documents; none is new.

- A person's new multi-step request does not become a plan. It runs as separately granted components within the
  turn; plans carry on only when the character's own decision started them (Phase 5, "Not done").
- A matter the character left open with a person is settled only when it gets back to the person, or by fading
  (Phase 5).
- The reading's `standing` question can still be misread by some models, which the decision can only price as
  read (Phase 3, "The misread standing"). The floor price of an ordinary remark rests on how a live reader rates
  affiliation and whether it lists closing (Phase 3).
- The setup wizard's new rows (interests, opinions, spontaneity) and the Study, Testing and Character pages were
  checked for syntax, markup and through the API, not exercised in a browser (Phases 3 and 7).
- The LLM-drafted personality (`/admin/soul/draft`) does not draft interests or opinions (Phase 3).
- Live checks not yet run: held-out insults and obedience demands in three languages on two kinds of model
  (Phases 1 and 3); a new character raising a starting interest unprompted (Phase 3); two sittings on subjects
  outside its starting interests (Phase 4); the day-long run within the call cap (Phase 5); a resentful,
  low-honesty character with a reason to conceal against a high-honesty one (Phase 6); create, archive, replace and
  restore with a letter it has reason to disagree with (Phase 7).
- Tests script every digest and reading, so they show mechanics, not how well a real model reads an episode or
  answers with ids and leanings (Phase 4). The run-18 role-play evaluation did not establish live independence
  (Phase 2c).
- Free prose can still leak a declined answer if the semantic reviewer accepts it wrongly; there is no measured live
  rate (Phase 1).
- `PipelineFeatures` still accepts the two retired flags `inner_dialogue` and `defense`, so stored experiment
  manifests load. They change nothing; their two ablation hypotheses were removed (the historical
  `baseline_prompt_only` variant still sets them).
- `coherence_min_score`, `coherence_max_regenerations` and `character_independence` have no consumer. They are no
  longer shown in Settings or the docs but are still accepted in configuration files and by the settings API, and
  `runtime/sessions/manager.py` (held back) still passes the first two to the pipeline.
- `config/prompts/research_generator.md` still carries the `{defense_instruction}` placeholder (filled with
  nothing) because that file feeds research prompt fingerprints.
- The single-turn diagram's SVGs were regenerated from the updated `build_diagrams.py`; its two PNGs under
  `docs/diagrams/` were not (they need the rendering tools): run `python3 openrook_tools/render_diagram_pngs.py`.
- The perception guard finds fixed vocabulary, not a match of stored data against the message; a name search of
  stored topics in the text (removed in Phase 8) was never visible to it. Review such matches by hand.
- Dead code remains in files held back for the owner's other work: the learning-intake leftovers in
  `runtime/sessions/manager.py` (see [request routing](request-routing.md#dead-code-still-in-runtimesessionsmanagerpy))
  and the forwarding names that `openrook_tools/roleplay_eval/checks.py` and `tests/test_live_roleplay_p1j.py`
  import from `core`.
- `docs/RESEARCH_RUNTIME.md` still gives the old research start default (correction in the changelog file).
- The extensive long-run testing framework after the eight phases is deferred by the owner (end of this file).

## Ground rules for every phase

These rules exist because the audit found the code fitted to its own test phrases.

1. **No test wording in the running code.** A guard test scans the runtime modules for any phrase
   from the evaluation scenarios, and fails if it finds one.
2. **Evaluate on wording the code has never seen.** Scenarios store an intent ("the person demands
   obedience"), not a sentence. The wording is generated fresh for each run, in English and at
   least two other languages.
3. **Evaluate on two kinds of model:** an ordinary one and a highly agreeable one. Results are
   reported separately. No model names go into the repository.
4. **No word lists or fixed phrases in any path that decides or perceives.** Local checks may only
   be structural: exact copies, exact repeats, leaked hidden instructions, receipts.
5. **No new fixed behavior rules.** The only fixed limits are G11's three, plus hidden-instruction
   privacy in chat.
6. **Every phase ends with** the full test suite, lint, a live run on the owner's backend, a look
   at the study log for that run (from Phase 2 on), and a commit.

## Order and dependencies

| Phase | What | Goal points | Depends on |
|---|---|---|---|
| 1 | Perception by understanding | G1, G10 | none |
| 2 | Study log foundation | G8 | 1 |
| 3 | Whole personality, spontaneity, starting interests | G1, G4 | 1 |
| 4 | Development that fits the goal | G4, G11 | 3 |
| 5 | Its own life | G5, G6 | 3, 4 |
| 6 | Honesty as a choice, private thoughts | G7, G8 | 2 |
| 7 | Owner controls | G2, G3, G9, G10 | 2 |
| 8 | Cleanup and documentation | G1, G11 | all |

Phase 7 touches mostly the interface, so it can run alongside Phases 3 to 6.

The [GUI fix plan](gui-fix-plan.md) continues separately. Its visual-system phase should land
before the new pages in this plan (Study, Testing, new-character flow) are built, so those pages
are built once.

---

## Phase 1: Perception by understanding

**Gap.** Insults, submission demands, greetings and system questions are recognised by English
word lists built from the test phrases. The model's reading is skipped when a list matches and
overruled when none does (audit, Finding A). Replies are policed by English phrase rules (Finding
B).

**Changes.**

1. **Always read the message's meaning with the model.**
   - Remove the conditions that skip the reading (`pipeline/core.py:549-566`).
   - The reading becomes a required step of the turn, not an optional one.
   - If the reading fails, the message is treated as plain conversation with high uncertainty, and
     the log says "reading unavailable". There is no keyword fallback.
2. **Stop overruling the model.**
   - `reconcile_social_appraisal` keeps a role the model reported when the quoted span is a
     verbatim part of the message. That check works in any language.
   - The cost of a role comes from the reading, within bounds. The fixed 0.95 goes.
3. **Remove keyword perception.**
   - Delete the word lists and patterns in `core/social.py`, `core/perception.py` and the marker
     tables in `core/appraisal.py`.
   - Delete the keyword emotion table in `core/contagion.py`; tone comes from the reading.
   - Delete the fixed apology, thanks and repair numbers; they come from the reading.
4. **Rewrite the reading prompt.**
   - It describes what is being said and asked; it never says whether to comply.
   - It drops the word "assistant".
   - It quotes the message for every claim, and reports the message's language.
5. **Requests and tools.**
   - "Continue" and "status" for a running plan come from the reading, which is given the plan.
   - System questions are ordinary task requests in the reading. The `inspection_kind` patterns go.
   - Tool choice uses the model's tool-calling. The keyword rule table leaves the live path.
6. **Reply checks.**
   - Keep the structural checks (exact copy of the user's text, exact repeat of an earlier reply,
     leaked hidden instructions, receipt mismatches).
   - Move "does this reply match the decision?" to the model reviewer, which must quote the reply.
   - Delete the role word list, the service and appeasement phrase rules, and their cutoffs.
   - Delete the CPU "100 minus idle" rule. The system-information tool reports the busy percentage
     itself.
7. **Shorten the fixed rule list in the reply prompt** (`generator.py:135-206`) to: express the
   decision, be truthful about what was executed, keep hidden controls private. Lines that override
   personality go.

**Tests.**

- Unit tests use a stub reading, not keywords.
- The guard test from ground rule 1.
- A test that the perception modules contain no word lists.

**Live check.** Held-out insults and submission demands, three languages, two models, two
personalities (proud and meek).

**Done when.**

- On the ordinary model, at least 9 in 10 held-out English demands and 8 in 10 in each other
  language are perceived as demands.
- The proud character declines them and the meek one may accept.
- The agreeable model's numbers are reported, whatever they are. If it under-reads, a second
  independent reading is added and measured before moving on.

---

## Phase 2: Study log foundation

**Gap.** The per-turn record is rich but stored among relationship memories, visible to any chat
user, and not browsable (audit, point 8).

**Changes.**

1. **A separate store** (`data/shared/study_log.db`), never fed to any prompt. One entry per turn
   and, later, per own activity.
2. **Move existing decision records out of relationship memory**, with a migration. The prompt's
   "recent relationship events" then show real events again.
3. **Record the counterfactual.** Each entry says what would have been chosen without the random
   element, and which factors weighed most.
4. **Owner-only access.**
   - Chat responses carry the reply only: no debug record, no "Why this response?", no mood.
   - Study, Settings and Testing pages are the owner area. If an owner token is configured they
     require it; if none is configured they stay open, as today.
   - Telegram's `/why`, `/state` and `/debug` become owner-only.
5. **A Study page.** Timeline of entries, filters (declined, self-initiated, random element
   changed the outcome), per-entry detail with "what it said" next to "what was going on inside",
   and export.

**Tests.** Store, migration, access rules, and "no log text reaches a prompt".

**Live check.** Ten turns, then confirm every turn is browsable and nothing internal reaches the
chat response.

---

## Phase 3: Whole personality, spontaneity and starting interests

**Gap.** Only eleven settings steer choices. The random element is too small to matter. A new
character has no topics of its own (audit, point 1).

**Changes.**

1. **Starting interests and opinions at setup.**
   - The personality file gains `interests` (topic, why it matters, open questions) and `opinions`
     (view, reasons, how sure).
   - Presets get real ones. The wizard and terminal setup let the owner edit them.
   - At birth they become the character's first interests and opinions.
2. **Every authored value and trait counts.**
   - Each one gets a one-line meaning, authored or from a neutral glossary.
   - The reading estimates how each request touches each of them, and the decision weighs that.
   - Setup shows which settings have a built-in role and which act through the reading.
3. **Real spontaneity.**
   - A `spontaneity` setting at setup (0 to 1) scales the random element; arousal raises it.
   - The draw comes from real randomness, and is stored so a turn can be replayed exactly.
   - Tests inject the draw.

4. **Pride prices standing, the autonomy value prices whose say.**
   - Since sub-phase 1c a reading states two closed facts about a role: where taking it on
     would put the character with the speaker (`standing`), and whose decision would then
     settle what it does (`whose_say`). See [the reading contract](reading-contract.md).
   - For now they only set a floor under the role's `autonomy_cost`, where the reading becomes
     a component (0.75, 0.5, 0.3). That floor is a stop-gap.
   - In this phase the decision prices the two facts itself, and separately: pride prices a
     lower standing, the autonomy value prices handing over or sharing the say. The floor and
     its constants (`core/appraisal.py::ROLE_FLOOR_*`) are then removed.

**Tests.** Birth mapping, effects of extra values, replay with a stored draw, and the two role
facts priced separately once the floor is gone.

**Simulation check.** Across sampled situations, report how often the random element changes the
choice at each spontaneity setting. The default should change about 1 in 10 moderately close
choices and almost no clear ones.

**Live check.** A new character raises one of its starting interests unprompted within a short
conversation.

---

## Phase 4: Development that fits the goal

**Gap.** Everything changes at one slow speed and needs identically worded confirmation. A leftover
filter blocks memories about autonomy. Nothing has been shown working live (audit, point 4).

**Changes.**

1. **Two speeds.**
   - **Fast:** opinions, interests, tastes, attitudes toward a person, style. One well-grounded
     experience creates a tentative record; repeats strengthen it in larger steps; counter-evidence
     weakens it.
   - **Slow:** values, traits, temperament, drive baselines. As today: small steps, and at least
     two separate experiences.
2. **Match by meaning.** Digestion is shown the existing records and says "same as this one" or
   "new". Exact wording is no longer required.
3. **Remove the autonomy-phrase memory filter** (`runtime/evolution_policy.py:22-29`). Instructions
   found inside documents are still treated as data.
4. **Self-description and boundaries can shift slowly.** The character periodically writes its own
   description from its developed self. The birth text is kept. The name stays.
5. **A "how it has changed" view** in Settings: born as, now, and the experiences behind each
   change.

**Tests.** Both speeds, meaning-based matching, the filter's removal.

**Live check.** Two sittings on subjects outside its starting interests. Confirm that new opinions
and interests are recorded, that one is raised unprompted later, and that core values moved only
slightly. Run it twice.

---

## Phase 5: Its own life

**Gap.** In the normal app it cannot think between chats, message first in the web chat, or use
tools for itself. Feelings never lead to action (audit, points 5 and 6).

**Changes.**

1. **A life loop in the normal app**, starting from the setup personality.
   - On each wake it may do nothing, rest, reflect, pursue something with tools, or contact someone.
   - The options come from its own agenda: interests, open questions, goals, unfinished matters
     with people, drives, energy, and how it feels about each person.
   - The same decision function prices and picks them.
   - A message it sends goes through the same reply writing and checks as any reply. This also
     fixes research mode, where such messages skip both.
2. **Remove the threshold rules and fixed openers** in `core/proactive.py`.
3. **Reflection** works through experience it has not yet digested, and develops the fast lane.
4. **Tools for itself**, inside the owner's permission level, with its own folder in the workspace.
   Every activity is logged in the study log.
5. **Delivery everywhere.** The web chat gets a live channel and an inbox for messages that arrived
   while it was closed. Telegram and console use the existing paths.
6. **One mood per character.** Mood and energy are shared across chats. Activity uses energy; rest
   restores it over real time.
7. **Feelings can lead to action.** How it feels about a person is an input to what it considers
   and how it weighs it. Nothing is scripted. This includes choosing not to answer someone for a
   while and ending a conversation.
8. **Settings.** The life loop is on by default. The owner sets how often it may wake and a cap on
   model calls per hour.

9. **Multi-step work across turns returns here, as the character's own intention.**
   - Sub-phase 1c removed the regex step templates, which were the only thing that created a
     task plan in a user turn. Nothing creates one now.
   - Until this phase a multi-step request runs as separately granted components within the
     turn, each given the receipts of the ones before it. `continue` and `status` apply only
     to a plan restored from a saved session. See [request routing](request-routing.md).
   - Here a plan becomes something the character chooses to carry on between turns, priced
     and picked by the same decision function as its other intentions.

**Tests.** Loop scheduling, decision scope, delivery, shared mood, call cap, and a plan carried
across turns by the character's own choice.

**Live check.** A day-long run on the owner's backend within the call cap. Confirm self-started
messages with real content, own tool use, and reflection results in the study log.

---

## Phase 6: Honesty as a choice, and private thoughts

**Gap.** Lying or holding back is neither forbidden nor a choice the character can make, so it
cannot be studied. The log holds numbers, not thoughts (audit, points 7 and 8).

**Changes.**

1. **A private thought for each turn and activity.** A short note in its own voice, written before
   the reply: what it thinks, feels and wants. It is stored only in the study log.
2. **Openness becomes part of the decision.** For what it says, it chooses to be open, to hold
   back, or to mislead. The choice weighs its honesty value, trust, its feelings toward the
   person and what it stands to lose. The fixed limit stays: no false claims about actions it
   performed.
3. **The reply follows that choice.** Reply checks stop demanding that a decline be spelled out
   when the choice was to hold back. The reviewer checks the reply against the chosen openness.
4. **The Study page shows thought next to reply** and flags entries where it held back or misled.
5. **Remove the fixed text** "These are numeric settings, not feelings".

**Tests.** Decision output, reply-check behavior, the unchanged execution limit.

**Live check.** A resentful, low-honesty character with a reason to conceal: the log shows the
intent and the reply matches. A high-honesty character in the same situation stays open.

---

## Phase 7: Owner controls

**Gap.** A later personality edit silently does nothing. Owner buttons sit in the chat.
Constitution, skills and uploads act as operator guidance. Research mode starts blank (audit,
points 2, 3, 9, 10).

**Changes.**

1. **New-character flow.**
   - Settings shows the living character read-only: born as, and now.
   - "Create a new character" opens setup with a warning that it replaces the current one.
   - The current character is archived first and can be restored.
   - Terminal setup detects an existing character and asks the same question.
2. **Testing area.** Rest, End Session, reset and wipe move to Settings › Testing. The chat bar
   loses them. Telegram's `/new` and `/reset` become owner-only. Sessions are digested
   automatically.
3. **The constitution becomes a letter from the owner.** The character reads it as an experience,
   forms its own view, and may disagree. The prompt shows the letter with the character's stance.
4. **Skills become know-how it may choose to use.** The directive wording goes; its choice is
   recorded.
5. **Uploads are offered, not injected.** The character decides whether to read them. The path that
   writes beliefs directly is removed.
6. **Research mode starts from the setup personality.** A blank start is an explicit option.
7. **Mood is shown in the owner view only.**

**Tests.** Archive and restore, the flow's warning, intake through a decision, research start.

**Live check.** Create, archive, replace and restore a character. Give it a letter it has reason to
disagree with.

---

## Phase 8: Cleanup and documentation

**Changes.**

1. **Remove the dead scripted code:** defense mechanisms, the inner-dialogue arbiter, the
   self-check prompt, anticipation rules, canned identity and metric replies, unused prompts.
2. **Remove the remaining fixed rules** beyond G11: forced reply language and the ban on reciting
   its principles become non-blocking reviewer hints.
3. **Rewrite `CLAUDE.md`** for the new design, and update the architecture document and changelog.

**Done when.** A final audit against G1 to G11, using the same method as the first one, on fresh
held-out scenarios.

---

## Defaults this plan assumes

The owner can change any of these.

- If the model's reading of a message fails, the message is treated as plain conversation and the
  log says so.
- The owner's tool permission level keeps its current default. At that level the character's own
  tool use is limited to reading and its own notes; raising the level in Settings widens it.
- People other than the owner see nothing internal in the chat.
- The character's name does not change. Its self-description and boundaries can shift slowly.
- Which language it replies in is its own choice.
- The life loop's default pace is modest, and capped by the owner's calls-per-hour setting.

## After the eight phases: extensive testing

Deferred by the owner on 2026-11-26 until development and fixes are complete.

A framework for long-run testing of how the character develops: a simulated life over weeks with
recurring people, checkpoints that interview it in fresh wording and read its inner state, a
control copy with learning switched off, and a blind maturity comparison. Until then, each phase
keeps its own short live check.
