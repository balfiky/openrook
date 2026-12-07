# Round H3. No lost or doubled work

Status: built.

## Why

Findings 3 and 4 of the architecture review (main at 5e46e78):

1. **The same plan could be carried on twice.** A wake carried a plan of its own on with no lock
   (`runtime/own_life.py::OwnLife._wake`), and every chat turn counts the plans of its own as
   relevant (`pipeline/core.py::CognitivePipeline._load_open_plans`) and can carry one on. Each path
   worked on the copy it read when it started, and `LifeStore.save_plan` wrote whatever it was given
   (last save wins). A message arriving mid-wake, or two people talking to it at once, could run one
   tool step twice and lose the other path's record of it.
2. **The one mood was changed without its lock.** Three copies of `_apply_emotional_deltas`
   (`core/task_planning.py`, `core/dual_process/tool_loop.py`, and the native orchestrator through the
   tool loop's copy) wrote `engine.state` directly, against the rule in `core/emotional_engine.py`.
   Wakes and other people's turns change the one engine from worker threads at the same time, so an
   update could be lost.

## What changed

Nothing else changes: the decision and its pricing, which steps a plan has and how it stops at a
failed step, research mode, and every stored record and its format (two columns are added to the
`plans` table). A path that is not racing another does exactly what it did.

### One holder at a time per plan

`<data_dir>/shared/own_life.db` gains two columns on `plans`, added on open to an older database:
`holder` (empty: nobody) and `version` (existing rows start at 1). `PlanRecord` carries the version it
was read at (`0`: never stored), and a `holder` only while the path that took it holds it; a reader
never gets the holder.

- **Taking** (`LifeStore.take_plan(plan_id, holder)`): one transaction (`BEGIN IMMEDIATE`, read, update)
  that takes the plan when nobody holds it or its holder is void, and returns the plan as stored now.
  It refuses, with a reason, a plan someone else holds (`PLAN_HELD`), a plan that is no longer open
  (`PLAN_CLOSED`: finished or dropped elsewhere), and a plan that was stored and is gone (`PLAN_GONE`).
  A plan that was never stored (an in-memory plan of one conversation) is not shared, and the path
  carries its own copy on as before. A store that cannot be reached refuses too: nothing runs.
- **Who holds it**: a holder is `<run id>:<random>`. The run id (`runtime/own_life.py::RUN_ID`) is chosen
  when the process starts, and a holder counts only while it is in this process's set of live holders.
  So a holder left behind by a process that stopped or crashed names another run and holds nothing, and
  a holder this run has let go holds nothing even if clearing it in the store failed. No timer or
  timeout releases a plan. One process per data folder is assumed, as everywhere else.
- **Letting go** (`LifeStore.release_plan`): in a `finally`, as soon as the step is saved.
- **Saving** (`LifeStore.save_plan`, which now returns whether it wrote): one transaction that reads the
  stored row first. A record never stored is inserted and refused when its id is taken. A stored plan
  is written by its holder; anyone else writes only while nobody holds it and from a copy at the stored
  version. A stale copy is refused and logged, never written over, and a plan removed meanwhile (memory
  wipe) is not put back. Every write moves the version on.
- **Events appended meanwhile**: `append_plan_event` (the "deferred" events of turns and wakes that chose
  something else) is now one transaction from read to write and moves the version on. A holder's save
  keeps the events others appended while it held the plan (they go between what it read and what it
  added), so neither side is lost.

Every path that runs or changes a step of a stored plan takes it first through
`CognitivePipeline._holding_plan`, which turns the path's copy into the plan as stored now, in place
(so the wake's agenda and the turn's open plans see what was carried on, as before), and lets go when
the block ends:

| Path | Where |
| --- | --- |
| A wake carries a plan on (its own, or a person's in their conversation) | `pipeline/own_life.py::carry_plan` |
| A wake studies offered material | `pipeline/own_life.py::_study_learning_plan` |
| A wake drops a plan | `pipeline/own_life.py::drop_plan_wake` |
| A turn continues a plan (chosen `continue_plan`) | `pipeline/core.py::_execute_chat_continue_plan` |
| A turn drops a plan (chosen `drop_plan`) | `pipeline/core.py::_execute_chat_drop_plan` |
| A granted task the reading tied to the running plan (`continuation_of`) | `pipeline/core.py::_stage_deliberation` |

A plan started in a turn or a wake (`accept_plan`, `start_plan`, a learning grant) is not in the store
until its first save, so no other path can see or run it; that first save is an insert, refused if
the id exists.

For a granted continuation the session's own copy of a person's plan is run, as before, unless the
stored plan has gone further (`_carry_held_plan`); then the stored one is taken up.

**A path that cannot take the plan runs nothing of it this time**, charges no energy, records no
satiation, and says why in what it already records:

- a wake: the wake entry's `plan` is `{"status": "not_taken", "reason": ...}`; a person is not written
  to about a drop that did not happen;
- a turn: a plan event `{"kind": "not_taken", "plan_id", "goal", "part", "reason", ...}` in the turn
  record's `plan_events`, and the writer is told as data that no step of the plan ran (or, under
  `hold_back`, not to disclose it). No new study-log kind.

**Locks.** Taking never waits for a holder. The plan is held only across the step it guards: a wake
lets go once the step is saved and before it learns from the output (`_develop_from_pursuit`); a
study of offered material is the plan's one step (fetch and digest), so it is held until the result is
saved. No per-user lock or the wake lock is held longer than before.

### One mood

`EmotionalEngine.apply_deltas(deltas)` adds each delta to the state attribute it names, clamped to
[0, 1], skipping names the state does not have, under `engine.lock`, with no model call. The
arithmetic and its order are those of the three former copies, so every input gives exactly the old
numbers. `core/task_planning.py::_apply_emotional_deltas` and
`core/dual_process/tool_loop.py::_apply_emotional_deltas` (also used by the native and LangGraph
orchestrators) now only call it.

## Tests

`tests/test_round_h3_races.py`:

- a wake held mid-step while a turn arrives: the turn runs nothing and records `not_taken`; afterwards
  the turn's stale copy runs the next step, each step runs once, and the stored plan keeps the wake's
  and the turn's receipts and events; the same race started together six times never doubles a step;
- six paths and three event writers on one plan: every step once, every step event and every appended
  event kept;
- a stale save, a never-stored record with a taken id, and a non-holder save while held are refused and
  write nothing; a plan removed while held is not put back;
- a holder from an earlier run (and one this run let go whose clearing failed) does not block the plan;
- a real wake that cannot take its plan records `not_taken` in its entry, fetches nothing, and studies
  the material at the next wake;
- an older `plans` table without the columns opens, migrates and saves;
- `apply_deltas` and every former call site give exactly the former numbers on 400+ inputs, and nine
  threads applying deltas at once (thread switching forced) end exactly where the sequential run ends.

One existing expectation changed: `tests/test_round_f2_plans.py` dropped a plan from a copy read
before a retry had completed it. That save overwrote the completion (the lost update this round
removes); it is now refused with `PLAN_CLOSED`, and the test puts the stalled plan back before dropping it.
`tests/test_agentic_tools_phase7.py`'s test engine is now a real `EmotionalEngine`.
