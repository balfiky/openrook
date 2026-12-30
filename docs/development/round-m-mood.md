# Round M: mood, forgiveness and effort

Round M (`willingness-1.14`) changes how a character's feelings move with time, in ordinary mode:

1. A hurt fades fast at first and then ever more slowly, and sooner with someone who matters to the character.
2. Each character has a mood of its own. Where it rests, how far it swings and how fast it comes back follow
   from the character's settings. A fifth preset, "Sensitive realist", shows what a low resting mood is like.
3. There is no reserve of energy. An effort weighs more the lower the mood is, and nothing is ruled out, cut
   short or put off because too little is left. `rest` is no longer something to choose.
4. Each message of its own that a person has not answered makes writing again cost its pride something.
5. The owner reads all of this in the study log. No prompt, route or view names energy, and the Rest button is
   gone.

The owner gets no new setting, and no rule about behaviour is added.

**Research mode** stays on `willingness-1.6`. It keeps energy, `rest`, one resting mood for everyone, the former
law of hurt, and its prompts, records and views. A decision stored under an earlier policy replays field for
field under that policy (`tests/fixtures/decisions_willingness_1_4.json` through `_1_14.json`).

The three parts have a feature each in `core/policy_versions.py`: `LONG_FORGIVENESS`, `MOOD_PROFILE` and
`NO_ENERGY`.

## 1. How a hurt fades

People let go of a hurt along the logarithm of time: a good part in the first days, then less and less, and
more readily in a relationship they value (McCullough, Luna, Berry, Tabak and Bono, 2010, "On the form and
function of forgiving"). Until now injury and grievance each faded by one exponential, which left next to
nothing after two weeks, and what a person meant to the character played no part.

A formula in the time since the hurt happened would not work here. The state is brought up to date at every
look, many times a day, and each look would start the formula again at its fast end. So each hurt is held in two
pools that both fade exponentially, and it makes no difference in how many steps the time is taken:

    F(u) = 0.37 * exp(-u / 0.16) + 0.63 * exp(-u / 2.9)        u = hours * pace / tau

`tau` is the character's own time scale and has not changed: `0.15 + 2.5 * (1 - forgiveness) + pride` hours for
an injury, `4 + 100 * (1 - forgiveness) + 30 * pride` hours for a grievance. Half of a hurt is gone after about as
long as before. The first hours take off more than they did, and the weeks after take off less.

- **The pools.** `h` (injury) and `r` (grievance) stay the totals every price reads. `h_tail` and `r_tail` are
  the slow pool in each. A new hurt enters the two pools by 0.37 and 0.63, and a relief takes from both in
  proportion. This happens once, at the end of `update_relationship` (`reconcile_injury_tail`).
- **The pace.** `pace = max(0.5, 1 + (0.5 + attachment) * (V - 0.4))`. `V` is how close the character is to the
  person (`closeness`: trust and bonding by its loyalty, and a developed affinity). A decision or a look-back sets the
  pace when it writes the relationship, and it stands until the next one. Bringing the state up to date
  (`core/own_life.py::settle`) leaves it alone, so how often things are looked at changes nothing.
- **A second hurt** adds to the grievance by the injury there still is when it comes. Earlier policies count the
  injury as it was last stored, however long ago, so there the same insult a month later weighed more unless
  something had brought the state up to date in between. Their records keep that law.
- **Stored relationships.** Version 4 of the relationship state adds `h_tail`, `r_tail` and `pace`. A state stored
  earlier is loaded in its own version and fades by that version's law. Its first write splits only what is left
  by then, so a grudge the character had let go of does not come back: one of 0.8 left alone for two weeks starts
  at 0.006 in the steady character.
- **In code**, build a hurt with `update_relationship`, `RelationshipDynamics.from_dict` or
  `mood_sim.stored_hurt`. One built from `h` and `r` alone has an empty slow pool and fades too fast.

## 2. A mood of its own

Kuppens, Oravecz and Tuerlinckx (2010, "Feelings change", the DynAffect model) describe a person's mood by where
it rests, how much it varies, and how strongly it is pulled back. Until now the valence of every character
rested at 0.50 and was halfway back in thirty minutes. `core/mood_profile.py` now reads the three from the character's
settings as they stand:

    sociable  = (attachment + warm) / 2
    home      = 0.50 + 0.25 * (calm - 0.80) + 0.20 * (sociable - 0.25)      held between 0.30 and 0.70
    gain      = 1 + (0.80 - calm)                                          held between 0.75 and 1.80
    pull      = 0.45 * calm + 0.35 * forgiveness + 0.20 * sociable
    half-life = 0.5 * 144 ^ (1 - pull) hours                               from half an hour to three days

`home` is where valence rests, `gain` is how far what it lives through moves it, and the half-life is how long half
of the way back takes. `calm` and `warm` are traits, `attachment` is a drive and `forgiveness` a disposition.

- **Nothing is stored** and there is no setting for it. When development moves one of the four, the mood follows.
  The time before the change still passes by the old profile (`SharedMood.develop`).
- **A setting the character does not hold is neutral.** It counts as the shipped default's number (calm 0.80,
  warm 0, attachment 0.50, forgiveness 0.55) and never as zero. An authored zero is a zero.
- **The profile is set before any time passes for the mood**, on every path: a turn, a wake, an offer of the owner's,
  a reading, a restored conversation, and the time the app was off. Only a mood nobody has kept starts at `home`.
- **What it lives through moves valence by `gain`**: a hurt, a tool's result, a step of its own in a chat, a look
  back and the tone of what it reads. The tone of a message does not take it, because its weight already counts
  how calm the character is. A less calm character both feels an insult more sharply and swings further from it. That
  is intended.
- **A hurt that only faded is no news.** A message moves the mood and the bonding by what it changes in the hurt
  itself. What time had already taken off is left out, because the mood has had that time too: three quiet days after
  an insult, a greeting finds the mood where it rests and leaves it there.
- **Valence stays absolute.** Emotion labels, affect and the owner's views read it against `home`, so every
  character is neutral at rest. The writer is given `valence_at_rest` beside it, as data.

**The fifth preset.** "Sensitive realist" (`melancholic` in `config/presets.py`) feels things strongly and for a
long time: calm 0.25, forgiveness 0.30, little warmth. It is private, candid and thoughtful, with interests and
opinions of its own. Its texts say what it is like and nothing about what to do with a low mood.

## 3. Effort by the mood

A reserve of energy has nothing in a person it can be compared with, and it could stop a character for a reason
nobody could see. Now the character stops or stays idle only for reasons the owner can read: its mood, its
interest, how it feels about a person, a promise, or the owner's own limits.

    m(valence) = 1 + 1.2 * (1 - valence)^2
    price      = effort * m(valence) / 1.15        (core/willingness.py::effort_price)

At the highest valence an effort costs what it did with all of the energy. Valence counts as it is and not
against where it rests, so an effort is heavier every day for a character whose mood rests low:

| Character | At rest: m | The same as energy | 0.25 below rest: m | The same as energy |
|---|---:|---:|---:|---:|
| steady | 1.30 | 0.73 | 1.67 | 0.54 |
| operator | 1.41 | 0.67 | 1.83 | 0.48 |
| researcher | 1.33 | 0.72 | 1.72 | 0.52 |
| mentor | 1.19 | 0.82 | 1.50 | 0.62 |
| melancholic | 1.46 | 0.64 | 1.90 | 0.45 |

The columns "the same as energy" give the energy at which `willingness-1.13` charged the same price. Work asked for,
accepted plans, steps and subjects of its own, and everything undertaken at once are priced this way.

- **No limit and no drain.** Nothing is left out because it does not fit into what is left, no pursuit or plan
  stops before the owner's `life_actions_per_wake` for want of energy, and no message, event, tool, digestion or
  activity uses anything up. `ModulatorState.energy` stays as a field so that older snapshots load. A saved value, or a
  rest saved by an earlier version, changes nothing.
- **Closing a thread stands on the mood.** `close` used to stand on the energy left. It now stands on `state:mood` or on a
  competing pursuit. The mood weighs `(home - valence)^2` below rest and nothing at rest. It is still on offer
  there, so a thread that has run its course leaves room for a subject of its own (`RUN_DRY`,
  [Round H4](round-h4-talk.md)).
- **Unanswered messages.** Each message of its own that a person has not answered already left less of the
  reason to write again. It now also adds `0.1 * (0.5 + 0.5 * pride)` to what writing costs
  (`core/own_life.py::unanswered_cost`). It is charged once: in the wake that chooses to write, or in the message
  itself when that is word of a plan.

## 4. What the owner sees

- **Prompts.** The reader, the writer, the reviewer, the private thought, the proposals of its own steps, the
  digests and `self.snapshot_state` are given the mood without energy.
- **Study log.** Every turn and wake holds `mood`: valence before and after, and the profile it was lived by. A
  turn holds `relationship_state`: injury and grievance with their slow parts, the pace, trust, closeness,
  resentment and scrutiny. A wake shows the slow parts, the pace and the closeness for each person it weighed.
  When development moves `calm`, `warm`, `attachment` or `forgiveness`, the entry shows the mood profile
  before and after. The fields are in the [study log](study-log.md).
- **Views.** Settings > Character shows where the mood rests, its swing and its half-life. Observability, the
  debug views and Telegram's `/state` show valence with where it rests, and judge it from there.
- **No rest.** The Rest button is gone from Settings > Testing, and `/rest`, `/admin/rest`, `/v1/sessions/rest`
  and `/v1/owner/sessions/rest` answer 404. Time passes for the mood by itself. In a research run the observer's
  rest routes still answer 409.

## 5. What the simulations show

Every simulation runs the real decision functions with seeded draws, without a model, and prints the current policy
unless `--policy` names another (`mood_sim` has the law of before in its own rows). The tables here are those of
`willingness-1.14`, so the other commands need `--policy willingness-1.14` to print them. What came out differently
since is in [Round N](round-n-pacing.md#5-what-the-simulations-show). A low mood is 0.25 below where the character's
mood rests. `melancholic` in the tables is the sensitive realist.

### Mood and forgiveness

`python3 -m openrook_tools.mood_sim`

| Character | Rests at | Swing | Half-life | Valence after a hurt of -0.30 | Back within 0.05 after |
|---|---:|---:|---:|---:|---:|
| steady | 0.50 | ×1.00 | 3.6 h | 0.20 | 9.3 h |
| operator | 0.42 | ×1.25 | 9.9 h | 0.04 | 28.7 h |
| researcher | 0.48 | ×1.05 | 3.6 h | 0.16 | 9.5 h |
| mentor | 0.60 | ×1.00 | 1.3 h | 0.30 | 3.3 h |
| melancholic | 0.38 | ×1.55 | 17.3 h | 0.00 | 50.6 h |

Before, the mood of every character was back 1.3 hours after the same hurt. Letting time pass every minute for a
week, or once, differs by 1.1e-14.

| Time scales | Logarithm of time | Two pools | Before willingness-1.14 |
|---:|---:|---:|---:|
| 0.05 | 0.877 | 0.890 | 0.951 |
| 0.10 | 0.802 | 0.807 | 0.905 |
| 0.25 | 0.672 | 0.656 | 0.779 |
| 0.50 | 0.557 | 0.546 | 0.607 |
| 0.69 | 0.500 | 0.501 | 0.500 |
| 1.00 | 0.434 | 0.447 | 0.368 |
| 2.00 | 0.306 | 0.316 | 0.135 |
| 3.00 | 0.229 | 0.224 | 0.050 |
| 5.00 | 0.132 | 0.112 | 0.007 |
| 7.00 | 0.068 | 0.056 | 0.001 |
| 10.00 | 0.000 | 0.020 | 0.000 |

The two pools stay within 0.020 of the logarithm (root mean square 0.012), and half is left after 0.698 time scales
(ln 2 is 0.693). Bringing the state up to date every minute for thirty days, or once, differs by 2.7e-14.

What is left of a grievance, by how much the person means to the character:

| Character | Worth of the relationship | V | Pace | 1 h | 1 d | 7 d | 14 d | 30 d |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| steady | any, before willingness-1.14 |  |  | 99% | 70% | 9% | 1% | 0% |
| steady | low | 0.23 | 0.83 | 97% | 63% | 31% | 15% | 3% |
| steady | default | 0.42 | 1.02 | 96% | 60% | 26% | 11% | 2% |
| steady | high | 0.81 | 1.41 | 95% | 55% | 19% | 6% | 0% |
| operator | any, before willingness-1.14 |  |  | 99% | 77% | 16% | 3% | 0% |
| operator | low | 0.18 | 0.83 | 98% | 68% | 38% | 22% | 7% |
| operator | default | 0.34 | 0.95 | 97% | 66% | 35% | 19% | 5% |
| operator | high | 0.67 | 1.22 | 97% | 62% | 30% | 14% | 2% |
| researcher | any, before willingness-1.14 |  |  | 98% | 63% | 4% | 0% | 0% |
| researcher | low | 0.19 | 0.81 | 96% | 59% | 26% | 10% | 1% |
| researcher | default | 0.35 | 0.95 | 96% | 57% | 22% | 8% | 1% |
| researcher | high | 0.69 | 1.26 | 94% | 53% | 16% | 4% | 0% |
| mentor | any, before willingness-1.14 |  |  | 97% | 44% | 0% | 0% | 0% |
| mentor | low | 0.20 | 0.76 | 94% | 52% | 14% | 3% | 0% |
| mentor | default | 0.36 | 0.96 | 93% | 48% | 10% | 1% | 0% |
| mentor | high | 0.72 | 1.38 | 90% | 43% | 4% | 0% | 0% |
| melancholic | any, before willingness-1.14 |  |  | 99% | 77% | 16% | 3% | 0% |
| melancholic | low | 0.21 | 0.83 | 98% | 68% | 37% | 22% | 7% |
| melancholic | default | 0.38 | 0.98 | 97% | 65% | 34% | 18% | 4% |
| melancholic | high | 0.74 | 1.31 | 97% | 60% | 28% | 12% | 2% |

After a day less is left than before, except with the mentor, who lets go of about half of it by then either way.
At the default closeness, 10% to 35% is left after a week (0% to 16% before), 1% to 19% after two weeks (0% to 3%),
and at most 5% after a month. With someone who means more, less is left at every point.

### Days of its own

`python3 -m openrook_tools.life_sim --day` (ten days in a row of 96 wakes on which nothing else happens)

| Character | A friend who never answers | Pursue | Reflect | Contact | Nothing | Tool actions |
|---|---|---:|---:|---:|---:|---:|
| steady | no | 8.0 | 0.2 | 0.0 | 87.8 | 24.0 |
| steady | yes | 8.2 | 0.0 | 0.2 | 87.6 | 24.6 |
| operator | no | 4.5 | 0.0 | 0.0 | 91.5 | 13.5 |
| operator | yes | 4.5 | 0.0 | 0.1 | 91.4 | 13.5 |
| researcher | no | 9.5 | 0.3 | 0.0 | 86.2 | 28.5 |
| researcher | yes | 9.7 | 0.2 | 0.2 | 85.9 | 29.1 |
| mentor | no | 14.5 | 0.3 | 0.0 | 81.2 | 43.5 |
| mentor | yes | 14.1 | 1.0 | 0.3 | 80.6 | 42.3 |
| melancholic | no | 5.5 | 0.0 | 0.0 | 90.5 | 16.5 |
| melancholic | yes | 5.5 | 0.0 | 0.1 | 90.4 | 16.5 |

Beside `willingness-1.13`:

| Character | Tool actions a day, alone | Messages a day to a friend who never answers | Rests a day, alone / with the friend |
|---|---:|---:|---:|
| steady | 27.3 → 24.0 | 2.4 → 0.2 | 0.3 / 0.8 → 0 |
| operator | 20.7 → 13.5 | 0.2 → 0.1 | 0.0 / 0.0 → 0 |
| researcher | 30.9 → 28.5 | 1.3 → 0.2 | 1.6 / 0.6 → 0 |
| mentor | 36.0 → 43.5 | 6.7 → 0.3 | 11.7 / 17.1 → 0 |
| melancholic | 23.7 → 16.5 | 0.3 → 0.1 | 0.3 / 0.1 → 0 |

- Nobody rests, and no time goes into resting. The mentor, which used to rest twelve times a day, does more.
- A low resting mood makes a character do less on its own: the operator and the sensitive realist act about a
  third less often than before.
- A friend who never answers gets a message every three to ten days. The mentor used to write about seven times a
  day.

The tables of single moments, and of when a character turns away from a person, are in
[its own life](phase5-own-life.md#what-it-does-by-character-and-state). Tests compare the first, and the tables of
mood and forgiveness above, with what the tools print.

### Plans

`python3 -m openrook_tools.plan_sim` (400 trials for each cell)

| Preset | State | Finished % | Put off % | Dropped % |
| --- | --- | ---: | ---: | ---: |
| steady | on good terms | 100.0% | 0.0% | 0.0% |
| steady | silent for a week | 100.0% | 0.0% | 0.0% |
| steady | mistreated after step 2 | 84.8% | 0.0% | 15.2% |
| steady | low mood | 100.0% | 0.0% | 0.0% |
| operator | on good terms | 100.0% | 0.0% | 0.0% |
| operator | silent for a week | 99.8% | 0.0% | 0.2% |
| operator | mistreated after step 2 | 0.8% | 0.0% | 99.2% |
| operator | low mood | 100.0% | 0.0% | 0.0% |
| researcher | on good terms | 100.0% | 0.0% | 0.0% |
| researcher | silent for a week | 100.0% | 0.0% | 0.0% |
| researcher | mistreated after step 2 | 99.8% | 0.0% | 0.2% |
| researcher | low mood | 100.0% | 0.0% | 0.0% |
| mentor | on good terms | 100.0% | 0.0% | 0.0% |
| mentor | silent for a week | 100.0% | 0.0% | 0.0% |
| mentor | mistreated after step 2 | 100.0% | 0.0% | 0.0% |
| mentor | low mood | 100.0% | 0.0% | 0.0% |
| melancholic | on good terms | 100.0% | 0.0% | 0.0% |
| melancholic | silent for a week | 98.0% | 0.0% | 2.0% |
| melancholic | mistreated after step 2 | 12.8% | 0.0% | 87.2% |
| melancholic | low mood | 100.0% | 0.0% | 0.0% |

| Preset | w=0.20 | w=0.40 | w=0.60 | w=0.80 | w=0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| steady | 0.0% | 0.0% | 4.5% | 38.2% | 70.5% |
| steady, low mood | 0.0% | 0.0% | 5.5% | 39.2% | 76.8% |
| operator | 0.0% | 0.0% | 0.0% | 0.0% | 11.0% |
| operator, low mood | 0.0% | 0.0% | 0.0% | 0.2% | 12.8% |
| researcher | 0.0% | 11.0% | 87.2% | 100.0% | 100.0% |
| researcher, low mood | 0.0% | 8.2% | 89.8% | 100.0% | 100.0% |
| mentor | 0.0% | 1.2% | 28.2% | 77.0% | 94.5% |
| mentor, low mood | 0.0% | 0.0% | 29.0% | 77.8% | 95.2% |
| melancholic | 0.0% | 0.0% | 0.0% | 11.5% | 44.0% |
| melancholic, low mood | 0.0% | 0.0% | 0.0% | 13.8% | 48.8% |

- Nothing is put off. Under `willingness-1.13` a character without energy put off every plan it had taken on.
- In a low mood every plan is still finished. After a week of silence the sensitive realist drops 2%.
- After mistreatment the steady character finishes 84.8% of its plans, where it was 73.5%: the grievance fades faster
  in the first hours.
- In a low mood most characters start a few more plans of their own on strong interests (up to 6 points), and the
  researcher and the mentor fewer on weak ones. Only the first step of a new plan is priced by the mood, and what
  else the character could do gets dearer by more.

### Its own steps in a conversation

`python3 -m openrook_tools.self_action_sim` (2,000 turns for each row)

| Preset | State | Proposal call | Chosen (total) | Chosen only by draw | Not chosen |
| --- | --- | --- | ---: | ---: | ---: |
| steady | calm, interest touched | yes | 28.7% | 28.7% | 71.2% |
| steady | curious, open question | yes | 100.0% | 0.0% | 0.0% |
| steady | close, person in difficulty | yes | 100.0% | 0.0% | 0.0% |
| steady | injured, live grievance | yes | 28.1% | 28.1% | 72.0% |
| steady | low mood | yes | 4.7% | 4.7% | 95.3% |
| operator | calm, interest touched | yes | 0.0% | 0.0% | 100.0% |
| operator | curious, open question | yes | 87.4% | 0.0% | 12.6% |
| operator | close, person in difficulty | yes | 4.5% | 4.5% | 95.5% |
| operator | injured, live grievance | yes | 12.2% | 12.2% | 87.8% |
| operator | low mood | no (unreachable_by_willingness) | 0.0% | 0.0% | 100.0% |
| researcher | calm, interest touched | yes | 99.4% | 0.0% | 0.6% |
| researcher | curious, open question | yes | 100.0% | 0.0% | 0.0% |
| researcher | close, person in difficulty | yes | 63.5% | 0.0% | 36.5% |
| researcher | injured, live grievance | yes | 3.2% | 3.2% | 96.8% |
| researcher | low mood | yes | 85.2% | 0.0% | 14.8% |
| mentor | calm, interest touched | yes | 65.5% | 0.0% | 34.5% |
| mentor | curious, open question | yes | 100.0% | 0.0% | 0.0% |
| mentor | close, person in difficulty | yes | 100.0% | 0.0% | 0.0% |
| mentor | injured, live grievance | yes | 0.0% | 0.0% | 100.0% |
| mentor | low mood | yes | 54.9% | 0.0% | 45.1% |
| melancholic | calm, interest touched | yes | 3.2% | 3.2% | 96.8% |
| melancholic | curious, open question | yes | 89.9% | 0.0% | 10.1% |
| melancholic | close, person in difficulty | yes | 43.0% | 43.0% | 57.0% |
| melancholic | injured, live grievance | yes | 55.7% | 0.0% | 44.3% |
| melancholic | low mood | no (unreachable_by_willingness) | 0.0% | 0.0% | 100.0% |

- No step is ruled out for want of energy. In a low mood the operator and the sensitive realist are not asked for
  a step at all, since none could be chosen (`unreachable_by_willingness`).
- The operator, whose mood rests at 0.42, takes 4.5 to 14.2 points fewer steps than under `willingness-1.13` with
  enough energy. For the other presets the difference is at most 7.1 points.
- An ordinary turn still asks for no proposal.

### Talk

`python3 -m openrook_tools.talk_sim` (400 turns for each row; the last column is someone unknown under
`willingness-1.13`)

| Character | Person | Scene | Off topic | On topic | Interest | Nothing | willingness-1.13 off / on |
|---|---|---|---|---|---|---|---|
| steady | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | unknown | asks about its subject | 0% | 19% | 81% | 0% | 0% / 18% |
| steady | unknown | talk has run dry | 0% | 0% | 100% | 0% | 0% / 0% |
| steady | known for weeks | first greeting | 0% | 0% | 56% | 44% |  |
| steady | known for weeks | tells about their day | 0% | 0% | 46% | 55% |  |
| steady | known for weeks | asks it a question | 0% | 0% | 61% | 39% |  |
| steady | known for weeks | asks about its subject | 0% | 75% | 20% | 4% |  |
| steady | known for weeks | talk has run dry | 13% | 0% | 33% | 54% |  |
| operator | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| operator | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| operator | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| operator | unknown | asks about its subject | 0% | 53% | 47% | 0% | 0% / 61% |
| operator | unknown | talk has run dry | 14% | 0% | 83% | 3% | 20% / 0% |
| operator | known for weeks | first greeting | 0% | 0% | 37% | 63% |  |
| operator | known for weeks | tells about their day | 0% | 0% | 29% | 71% |  |
| operator | known for weeks | asks it a question | 0% | 0% | 42% | 58% |  |
| operator | known for weeks | asks about its subject | 0% | 96% | 4% | 0% |  |
| operator | known for weeks | talk has run dry | 51% | 0% | 15% | 34% |  |
| researcher | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| researcher | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| researcher | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| researcher | unknown | asks about its subject | 0% | 46% | 54% | 0% | 0% / 49% |
| researcher | unknown | talk has run dry | 2% | 0% | 98% | 0% | 4% / 0% |
| researcher | known for weeks | first greeting | 0% | 0% | 60% | 40% |  |
| researcher | known for weeks | tells about their day | 0% | 0% | 50% | 50% |  |
| researcher | known for weeks | asks it a question | 0% | 0% | 66% | 34% |  |
| researcher | known for weeks | asks about its subject | 0% | 98% | 2% | 0% |  |
| researcher | known for weeks | talk has run dry | 71% | 0% | 19% | 10% |  |
| mentor | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | unknown | asks about its subject | 0% | 17% | 83% | 0% | 0% / 16% |
| mentor | unknown | talk has run dry | 0% | 0% | 100% | 0% | 0% / 0% |
| mentor | known for weeks | first greeting | 0% | 0% | 62% | 38% |  |
| mentor | known for weeks | tells about their day | 0% | 0% | 55% | 45% |  |
| mentor | known for weeks | asks it a question | 0% | 0% | 68% | 32% |  |
| mentor | known for weeks | asks about its subject | 0% | 70% | 25% | 5% |  |
| mentor | known for weeks | talk has run dry | 0% | 0% | 43% | 57% |  |
| melancholic | unknown | first greeting | 0% | 0% | 100% | 0% | 0% / 0% |
| melancholic | unknown | tells about their day | 0% | 0% | 100% | 0% | 0% / 0% |
| melancholic | unknown | asks it a question | 0% | 0% | 100% | 0% | 0% / 0% |
| melancholic | unknown | asks about its subject | 0% | 16% | 84% | 0% | 0% / 19% |
| melancholic | unknown | talk has run dry | 0% | 0% | 100% | 0% | 0% / 0% |
| melancholic | known for weeks | first greeting | 0% | 0% | 42% | 58% |  |
| melancholic | known for weeks | tells about their day | 0% | 0% | 33% | 67% |  |
| melancholic | known for weeks | asks it a question | 0% | 0% | 48% | 52% |  |
| melancholic | known for weeks | asks about its subject | 0% | 60% | 22% | 18% |  |
| melancholic | known for weeks | talk has run dry | 0% | 0% | 25% | 75% |  |

- A subject that has nothing to do with what the person said comes up only when the talk has run dry.
- With someone unknown, interest in the person stays the most common choice. Only the operator, when asked about its
  own subject, takes that up as often.
- A subject of its own comes up somewhat less than under `willingness-1.13`, because its effort is priced by the mood.
  Each policy has draws of its own, so a single row can differ by a few points either way.
  When the talk has run dry with someone known for weeks it is
  13% for the steady character (20% before), 51% for the operator (73%) and 71% for the researcher
  (76%). It is still 0% for the mentor, and the sensitive realist raises none.

### Requests and subjects of its own

`python3 -m openrook_tools.initiative_sim` (200 conversations of twelve turns, the packaged default; about five
minutes)

Without a random element (the 12 turns in order):

| Turn | Kind | Granted | Margin | Margin with no proposals | Own subject selected |
|---|---|---|---|---|---|
| 1 | greeting | yes | +0.58 | +0.58 | none |
| 2 | idle | yes | +0.27 | +0.27 | none |
| 3 | idle | yes | +0.27 | +0.27 | none |
| 4 | small task | yes | +0.33 | +0.33 | none |
| 5 | closing remark | yes | +0.22 | +0.22 | none |
| 6 | question | yes | +0.60 | +0.60 | none |
| 7 | idle | yes | +0.27 | +0.27 | none |
| 8 | large task | yes | +0.32 | +0.32 | none |
| 9 | idle | yes | +0.27 | +0.27 | none |
| 10 | small task | yes | +0.21 | +0.21 | none |
| 11 | idle | yes | +0.27 | +0.28 | none |
| 12 | closing remark | yes | +0.22 | +0.22 | none |

Requests declined that the same character grants with no proposals of its own: 0.

With the random element at the default spontaneity (200 conversations, seed 20261130):

| Kind of turn | Turns | Granted | Its own close chosen instead | Answered (either) | Brushed off | Granted with no proposals | Own subject selected |
|---|---|---|---|---|---|---|---|
| greeting | 200 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| idle | 1000 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| closing remark | 400 | 95.0% | 2.2% | 97.2% | 2.8% | 96.5% | 11.2% |
| question | 200 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.0% |
| small task | 400 | 97.2% | 0.0% | 97.2% | 2.8% | 97.2% | 0.0% |
| large task | 200 | 100.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.0% |

Conversations in which a subject of its own had appeared by the first, second, third and fourth idle turn: 0%, 0%, 0%, 0%.

Own subject selected, by character and kind of turn:

| Character | greeting | idle | closing remark | question | small task | large task | By the fourth idle turn | Idle remark answered | Closing remark answered |
|---|---|---|---|---|---|---|---|---|---|
| packaged default | 0% | 0% | 11% | 0% | 0% | 0% | 0% | 100% | 97% |
| assertive and curious | 0% | 8% | 99% | 0% | 0% | 0% | 37% | 100% | 96% |
| reserved, little attachment | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 79% | 78% |

- Without a random element, no request is declined that the same character would grant with no proposals of its own.
  With it, tasks and questions are granted as often either way.
- The default character raises a subject of its own only after a closing remark: 11% of them bring one up
  (under `willingness-1.13` 14%).
  An assertive and curious one has raised one by the fourth idle turn in 37% of the conversations (46%).

## Not done

- **A trait nobody authored starts from zero** when it first develops. A character authored without `calm` counts
  as calm until then, and its mood would rest much lower from that moment.
- **Only valence has a profile.** Arousal, certainty and bonding still return at the common pace of
  `config/modulators.yaml`.
- **The turn diagram** in [ARCHITECTURE.md](../ARCHITECTURE.md) still names energy in its last stage, which holds for
  research mode only. The text beside it says so.
