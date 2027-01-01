# Changelog

All notable changes to OpenRook are documented here.

## Unreleased — OpenRook and experience-grounded autonomy

### Photos and voice messages on Telegram

The character sees the photos people send it on Telegram and answers what they say in voice messages. This is ordinary
mode: research takes text alone, and its prompts, requests and records stay as they were.

- Take photos, image files (JPEG, PNG, WebP, GIF), voice messages and audio files. Until now everything but text was
  dropped without a word. Stickers, videos and other files still are.
- Give a photo to the model that reads the message and to the one that writes the reply, in its own turn. A photo
  without a caption is a message without words, and none are made up for it. Nothing seen in an image counts as the
  person's words: it cannot ask for a tool, give one its argument, insult the character or state a wish.
- Keep no photo. The conversation, memories and the study log get the number of images and a short description, and no
  database, file or log line gets the image. Later turns know the photo by that description.
- Turn voice messages into text with the owner's own speech-to-text server (Settings > Channels: `stt_base_url`,
  `stt_model`, `stt_api_key`, `stt_language`). It is off until a URL and a model are set, and nothing is downloaded
  before that. What was said goes on as an ordinary message, after the caption if there is one. It is never run as a
  command, and neither is a caption.
- Say in a plain notice why a photo or a voice message got no reply: no speech-to-text, a file that is too large or
  could not be downloaded, no transcript, or a model that does not take the image. The model is asked as the message is
  read, before anything of it is kept.
- Decide who is answered before looking at what was sent. A blocked sender causes no typing sign, download,
  transcription or model call. In owner-only mode an unknown one is now listed in Settings whatever they sent.
- Show the typing sign from the download to the reply.

Two existing faults were in the way and are fixed:

- A person who had blocked the bot could stop Telegram for everybody: a 401 or 403 to a reply ended polling as if the
  token had been rejected. Now only the same answer to `getUpdates` does, and an update that fails is logged and left
  behind.
- The bot's token is part of every Telegram URL, and so it could reach error texts, tracebacks, the log and the receipt
  of `self.alert_owner`. It is taken out of all of them, and a tool's returned error is cleaned of every configured
  secret, as a raised one already was.

### Standing preferences

What a person wants from now on is kept with what they meant by it, and is known in every later conversation with them.
This is ordinary mode: research keeps its prompt, its schema, its store and its records.

- Say what a lasting statement refers to. "This is the way I like it from now on" was kept in those words, which say
  nothing in a later chat. Where a quotation only points back to something said before, the reading now adds what it
  refers to (`span_meaning` beside `span`, at most 200 characters), and the record says that in its place. Without a
  quotation the message has, nothing is kept. From an answer that was rejected the quotation is kept, not its meaning.
- Read every preference back by its kind, whatever the message is about: the latest 16 reach the writer on every turn
  (`## What This Person Has Told You`). Until now each had to win one of the five places a query has, and talk about
  something else could leave it out. A query no longer looks for preferences, so they take none of its places either.
  The owner's search still finds them.
- Keep every preference a message states, where only the first one was kept, and each one once, with the date it was last
  said. One that contradicts an earlier one does not overwrite it: both remain, each with its date, until Memory wipe.
  Rows an earlier version kept for every time a preference was stated are shown as one.
- Do not take for the person's own what only stands in their message. Nothing that pasted study material states is kept
  as their preference or decision while it is unread, as already held for facts. A preference quoted inside a role the
  character declined is not kept either: it would be put to the character again on every later turn.
- Tell the reader that asking the character to remember something from the conversation is conversation, not a tool task,
  and that a file or note capability is named only when the person asks to write one. The length limit of the reading's
  prompt goes from 16,500 to 16,950 characters for this and `span_meaning`.

### Leaner ordinary prompts

What a character has lived through no longer makes its prompts grow with the store's own notes. The decision, its
policy version and research mode stay as they were. The measurements are in `docs/development/round-h4-speed.md`.

- Give a change to the self as what changed, why and how far (`core/character_vector.py::change_for_prompt`). The whole
  record before and after it, the quoted ground, and the experience and batch it came from stay in the store; the row's
  own `id` is still given. A record that was given up is no longer in the self, so its row says what it was, except to
  other people when it was an attitude toward somebody. Which rows are given, and in what order, does not depend on this.
- Give the reader and the writer the same view of the developing self (`core/appraisal.py::self_for_prompt`): every
  record with its reasons and context, without the store's bookkeeping and empty fields, and numbers to two decimals.
  Until now the writer was given the whole stored record. The reader has the dispositions beside it, not in it.
- Give the reviewer what stands behind a record that was kept from the writer: its reasons, context and questions beside
  what it says (`core/review.py::concealed_state_projection`). A draft that gives one of them away can be told from one
  that does not, and what a captured lie replaced is checked against them too.
- Record the prompt, cached and reasoning tokens of every model call whose backend reports them
  (`core/inference.py::token_usage`), in the debug record and the study log. Tool selection reports none.
- Store a change in the script it is written in, so that a message in that script finds it. Until now a change in
  Arabic or Japanese was stored escaped, and only its subject and reason could be found. Rows stored earlier keep
  their form.

### Thinking level (`llm_reasoning_effort`)

How much the model may think before it answers or selects a tool is now the owner's setting. Codex CLI and the legacy
hosted client do not follow it. Neither does research mode: its requests, records and manifests stay as they were.

- Add **Thinking level** to both settings pages, next to the model: `lowest` (the default), `none`, `minimal`, `low`,
  `medium`, `high`, or `default`, which leaves it to the server. A configuration file without it, or with an empty
  value, gets `lowest`, and an unknown value is refused. A hint says that on servers that count thinking toward
  `max_tokens`, `medium` and `high` share the reply's output limit.
- Ask a server that rejects `none` for `minimal` and then `low` (`lowest`). Until now the field was left out, which put
  such a server back on its own default, and that can be much slower and take several times the tokens.
- Keep the first level the server accepts for the calls that follow, so the search is made once per backend. A call that
  fails in the end changes nothing, and saving another level starts afresh. If the server later rejects a level it had
  accepted, only that call goes without it.
- Follow the setting in tool selection too, which has a client of its own and used to leave the model at the server's
  default. A rejected level is given up within the call. It never pauses tool selection, even where the server's error
  names the tools as well.
- Send a level the owner chose as it is and never another one in its place. Where the server rejects it, leave it out.
  `enable_thinking: false` goes with `lowest` and `none` alone.
- Recognise a rejection that describes the level without naming the field. Choosing a level for a model that cannot
  think would otherwise fail every call. An error about something else, such as an unknown model, is not asked again.
- Try the level on the page in the connection test before it is saved.

### Batch 2 — Dislikes, chance and pacing (`willingness-1.15`)

What a character turns down, and how soon and how often it does something of its own accord, in ordinary mode. The
formulas, the reasons and the measured tables are in `docs/development/round-n-pacing.md` (Round N). Research mode
stays on `willingness-1.6` with its prompts, records and behavior. Decisions of earlier policies replay unchanged
(`tests/fixtures/decisions_willingness_1_4.json` through `_1_15.json`).

A dislike that costs once:

- Charge talk nothing for a dislike it only names. What talk really brings about of a dislike costs by the effect the
  reading states and by how sure it is, and only once: the reading's own estimate of the cost counts beyond that
  alone. Until now a mention was charged in full.
- Keep the price of work the character dislikes. A task that names a dislike, or brings most of it about, is refused
  as before. One that brings only part of it about is now weighed by that part, with no refusal of its own on top, and
  can be taken on.
- Rest no intention on a dislike. No `decline` is offered any more, and any other intention needs an interest, an
  opinion, a taste, a goal or the mood to stand on. The kind `decline` stays in the code for stored decisions.
- Keep with each part the character chose to decline what counted against it (`declined_for`), the heaviest first, and
  nothing where the same decision without chance takes the part on. A dislike answers for no more than its own strength.
  The writer and the reviewer are given it, so no reason has to be made up, and the Study page shows it ("Declined
  for"). A part whose reasons are concealed comes to the writer without them.

Chance measured by what it moves:

- Scale the chance of every option of a wake, and of interest in the person in a chat, by what speaks for that option
  (`core/willingness.py::offered`), as the chance of openness is scaled already. Until now each option got a
  full-sized draw at every wake, so the more often a character woke, the sooner it did what was worth less to it than
  doing nothing.
- Go by the same chance in the gate before a plan of its own, for the plan and for what it competes with, so that no
  call is spent on one that could not be started.

Time between them:

- Let talk for its own sake wait on the time since they last spoke (`core/own_life.py::time_apart`): next to nothing
  in the first hour, a third after three hours, nearly all of it after six, counted from whichever of them wrote last.
  It scales something to share at a wake, and the company in the message itself, which is a second decision. What is
  open between them, word of a plan and a grievance do not wait for it, in either decision.
- Tell someone who has never written apart from someone who wrote just now (`Person.spoken`). Both had an absence of
  0. A first message to the former waits for nothing.
- Know in a new chat when the person last wrote in another one (`RelationshipMemory.last_exchange`), and after a
  restart when the character's own last message reached them. The chat that either of them used last stands for the
  person, so one that was only opened does not hide a message nobody has answered.

Interest that wears off:

- Halve what a warm message is worth following up for each time the character takes an interest in the person in the
  same conversation, as what is still unknown of them already was. The next conversation starts afresh.

What it comes to with the five shipped presets, in seeded simulations without a model:

- After a chat the first message of its own comes after 3 to 6 hours instead of within the first few wakes, with 5, 15
  or 60 minutes between wakes, and no second one within six hours. The operator, the least sociable, takes 6 to 11
  hours, and no longer writes first to someone who has never written to it.
- In a chat of 30 turns it takes an interest in the person up to 4 times, where it was 9 to 18.
- It pursues its interests about half as often in a day. Reflecting on an open question, looking back after a small
  change of view and having out a mild hurt have become rarer as well: much of that was chance alone. Experience that
  waits to be digested, matters left open and plans for people are taken up as before.

Tools:

- Add `life_sim --after-chat` (`--stranger`, `--chats`, `--soul`) and `talk_sim --chat` (`--chats`), which print the
  tables of the round.
- Give two scenes of `talk_sim` neutral names. The names seed the draws, so those rows are printed anew in the
  documents of Rounds H4, M and N, a few points apart from what they were.

### Batch 1 — What a turn knows, and learning that gives way

Fixes to what the writer, the reviewer and the private thought are told in a turn, to what is kept of a person, and
to when the character learns. The policy stays `willingness-1.14` and stored decisions replay unchanged. Research
mode keeps its prompts, schemas and behavior.

What a turn is told:

- Give the writer, the reviewer and the private thought an interest in the person as its kind and the parts it
  follows up, and nothing else (`core/willingness.py::shown_proposal`). How well the person is known, and how much of
  them is not, is what priced the option; it stays with the decision and the Study log. Read as text, a familiarity
  of 0 said that the character knew nothing of the person it was talking with.
- Always tell the writer what happened. An open part, declined or undertaken, that would reach it without a word of
  what it is comes with the reading's account of the message, from the first draft on. Until now a turn whose only
  task was declined left the writer with an id and a kind. The work itself is withheld as before: the reader is asked
  to keep it out of the few words it has for the message, and they are left out of the account where they still say
  again what is withheld (`core/perception.py::says_again`: the same words, in any script).
- Give the writer the message where only conversation was declined and nothing is concealed: there is no work in it to
  keep back.
- Give the writer and the reviewer the machine's local date and time (`local_time`), and open each memory the writer
  is shown with when it is from. A memory found through MemPalace, which does not say when it is from, gets no date.
  The clock is read once for a turn's drafts and reviews. The reader is told that telling the date or time needs no
  capability, so the question is not turned down as impossible.
- Give the writer the person's own earlier lines of the chat, before the ten entries it has in full (up to 4,000
  characters, the oldest dropped first). The character's older replies stay out, so that an old way of writing does
  not keep itself going. A rewrite after a reversal gets no earlier lines, since one of them may have asked for the
  same.
- Say three things plainly to the reader. An effect above 0 on a dislike means that the part does or brings about what
  is disliked; one that is only mentioned, asked about or opposed is listed with 0, because a dislike that a part cites
  without an effect is charged in full. Waiting, staying or listening during a pause is conversation. A wish about this
  one answer is neither a standing reply length nor a lasting preference. The prompt stays within its length limit.

What is kept of a person:

- Keep what a person states about themselves. The reading quotes it (`lasting`, the new kind `person_fact`, up to eight
  entries for a message instead of four), memory holds the same words once with the date they were last said, and the
  latest 24 reach the writer (`## What This Person Has Told You`) and the reviewer (`person_facts`) on every turn, by
  their kind and not by a search. A fact that contradicts an earlier one does not overwrite it: both remain, each with
  its date, until Memory wipe removes them. `write_preferences` covers them.
- Keep one record of a person's wish about reply length and bring it up to date in its place. It no longer takes one
  of the five places a search of memory has, and neither does a wish kept before the records were tagged. The reader
  reports it in `reply_length` only, so that it is not kept a second time as a preference. Until now each turn that
  stated the wish stored it again.

What is checked, and what counts as a reason or as evidence:

- Have the reviewer quote, for every component declined openly, the part of the draft that shows it
  (`decline_quotes`). A part without a quotation the draft really has is `declined_component_unexpressed`, whatever
  the verdict says, and costs at most the ordinary rewrite. Punctuation alone is no quotation. Until now a reviewer
  could pass a draft that never declined.
- Let a pursuit taken up earlier be a reason for an action of its own only where a part of this message is about it,
  by the matching a subject of its own already goes by. The proposer is shown no other pursuit among the open
  questions. The bound of the gate is unchanged. Until now one pursuit could ask for a proposal on every later turn of
  the chat.
- Do not let a reply of its own strengthen a record that the same turn had chosen to speak about
  (`it_raised_this_itself`). What the other person said, and its reply of a turn that was not about the record, count as
  before.

Learning gives way to the chat:

- Start background learning only when nobody is waiting for a reply and no conversation still owes a private thought
  or a lie capture.
- Stop it when a message arrives, whoever sends it. The request in flight is broken off by closing its connection
  (`core/abortable_http.py`), which until now nothing did: closing the session left it running at the server. The turns
  it was digesting stay held for the next quiet moment, and no attempt, call or cooldown is counted. Session end, idle
  digestion, wakes, offers and Study reads run it to its end as before.

What the owner sees:

- Record what each option of a wake was worth over doing nothing, before chance and after it
  (`worth_over_nothing_without_draw`, `worth_over_nothing`), and show both on the Study page.

### Track 1 — What the parts of a turn agree on

The reading, the writer, the reviewer, the character's own steps and its development now hold the same
account of a turn. The policy stays `willingness-1.14` and stored decisions replay unchanged. Research mode
keeps its prompts, schemas and behavior.

- Ask, beside anything a reading calls missing, whether the reply alone can do the work (`reply_suffices` in
  the `unavailable` entry of `part_details`; no other reading pays for it). When it can, the entry is removed
  and recorded (`reading:unavailable_reply_suffices:<id>`): the task stays feasible, and no capability gap is
  kept or taken up at a wake. `false`, or an entry without the answer, stands as before. A question the reply
  can answer is conversation, even when a capability could also look it up.
- Tell the writer what an impossible task was: it keeps its description, except on a retry after a reversal. A
  reply-only task the character chose to decline still comes without one. A declined continuation names its plan
  either way.
- After a reversal withhold from the controls what the current turn withholds, so neither carries the person's
  words. That holds for a description that is cut short or lacks a mark (`core/perception.py::copied_from`), and for
  the goal of an accepted plan that is made of such descriptions. What ran of the plan is reported by the parts its
  steps belong to.
- Give the writer the person's own words for a part undertaken openly on a turn that declined something, as on
  one that concealed something, and only where they overlap no stretch of text of a declined or concealed part
  (`core/perception.py::own_words`). Until now an open part could bring back words of a concealed one.
- Leave withheld words out of every description that is copied from the message, whichever part it describes, an
  impossible task or a declined role included. Where that leaves nothing to say what was undertaken, give the
  writer the reading's account of the message (`reading_account`), which only a rewrite had until now.
- Have each review finding say which component it is about (`component`). A finding that has to be matched to a
  part is matched by that first, and by its reason only where it is empty or names no part it could be about.
  Until now, when a reason did not spell out an id, an unexpressed decline or an exceeded openness was dropped
  and a chosen concealment counted as withheld work. Omissions about two declined parts are two findings, and so
  is one quotation that a draft's two answers put down to different components: a wrong id in one of them no longer
  loses what the other got right. Work reported as withheld on a part that was declined is no finding.
- Keep a tool this message asks for out of every new step and new plan of the character's own in the same turn
  (`core/self_intent.py::requested_tools`): it is not offered, an answer that names it is refused, and the
  pipeline holds any proposer to the same. Leave out `continue_plan` where a step it would run now has the same tool
  and arguments as a request in this message (`asks_for_step`). Until now a declined request could run as an action
  of its own, and a granted one could run twice.
- Take a motive whose strength and urgency both round to 0 at the precision the proposer is shown for none, so
  a grievance that has faded away asks for no model call.
- Describe the developing self to the writer as who the character is, and leave what it raises to
  `selected_intention`. Say beside the decision what the fields of an interest in the person are
  (`INTEREST_LEGEND`).
- Keep the reasons a record was born with, and its `birth` mark, when its lists are capped
  (`runtime/developing_self.py::newest`). Until now twelve sittings took the mark away, and the record stopped
  standing as an authored one. A record that had already lost its `birth` mark or its authored reasons in an earlier
  save is not repaired retroactively: it stays as it was saved.
- Bring `docs/development/delivery-gate.md` up to Round D and to this round, with the contract documents these
  changes touch.

### Round M — Mood, forgiveness and effort (`willingness-1.14`)

How a character's feelings move with time, in ordinary mode. The formulas, the reasons and every
measured table are in `docs/development/round-m-mood.md`. Research mode stays on `willingness-1.6`
with its energy, its `rest`, its prompts, views and records. Decisions of earlier policies replay
unchanged (`tests/fixtures/decisions_willingness_1_4.json` through `_1_14.json`).

Hurt that fades along the logarithm of time (McCullough et al., 2010):

- Keep a fast and a slow pool of each injury and grievance, which both fade exponentially
  (`core/willingness.py::decay_injury_pools`), so the same time takes off the same amount however
  often the state is looked at. Half is still gone after about as long as before; a week later more
  is left.
- Let hurt fade faster with a person who means more to the character (`relationship_pace`: closeness
  and its attachment drive, never below half its own pace). The pace is set where a decision or a
  look-back writes the relationship and stands until the next one.
- Keep the pools and the pace in version 4 of the relationship state. A state stored before is
  loaded in its own version, fades by the law of that version, and is split into pools only at its
  first write, so a grudge that was already let go of does not come back.
- Let a second insult add to a grievance by the injury still left when it comes, and not by the one last
  stored, so that it weighs the same whether or not anything looked at the state in between. Earlier
  versions of the state keep their law.

A mood of its own (the DynAffect account: Kuppens, Oravecz and Tuerlinckx, 2010):

- Give each character its own resting mood, swing and pace of return, from its calm, warmth,
  attachment drive and forgiveness as they stand now (`core/mood_profile.py`). Nothing is stored and
  the owner has no setting for it. A setting a character does not hold is neutral, and an authored
  zero is a zero. Until now everyone rested at 0.50 and was halfway back in thirty minutes. The
  shipped presets rest at 0.38 to 0.60 and are halfway back in 1.3 to 17.3 hours.
- Set the profile before any time passes for the mood, on every path: a turn, a wake, an offer of the
  owner's, a reading, a restored conversation, and the time the app was switched off. A new character
  starts where its mood rests. When it develops, the time before the change passes by the mood it had.
- Let that time pass before a document, letter or skill the owner offers is decided on. Until now it was
  decided on in the mood of the last thing that had happened, however long ago that was.
- Move the mood and the bonding by what a message changes in the hurt, and not by what time had already
  taken off it. Until now a greeting days after an insult lifted the mood above where it rests.
- Scale what it lives through by its swing: a hurt, a tool's result, a step of its own in a chat, a
  look back (which records the mood as it leaves it) and the tone of what it reads. The tone of a
  message is exempt, because its weight already counts how calm the character is.
- Read emotion labels against where the mood rests, so every character is neutral at rest. Give the
  writer the resting value as data (`valence_at_rest`). Show the mood on both cards in Settings >
  Character.
- Add a fifth preset, "Sensitive realist" (`melancholic`), and a glossary line for the value `depth`.

No reserve of energy:

- Price effort by the mood: at the highest valence an effort costs what it did with all of the energy,
  and more the lower the mood is (`core/willingness.py::effort_price`, `mood_effort_factor`). Work asked
  for, plans, steps and subjects of its own and everything undertaken at once are priced this way, and
  nothing is ruled out, cut short or put off for want of energy.
- Take nothing from energy and restore nothing outside research mode (`EmotionalEngine.uses_energy`):
  no drain by messages, events, tools, digestion or activity of its own, no "exhausted" or "irritable"
  label for a low number, and no part of it in affect or in how it works with tools. Affect reads
  valence against where the mood rests. Energy or a rest saved by an earlier version still loads and
  changes nothing.
- Drop `rest` from a turn and from a wake. Closing a thread stands on the mood (`state:mood`) or on a
  pursuit of its own; at rest the mood does not press for it, and a thread that has run its course
  still leaves room for a subject of its own.
- Let each message of its own that a person has not answered cost its pride something when it considers
  writing again (`UNANSWERED_PRICE`), once: at the wake that chooses to write, or in the message itself
  when that is word of a plan.

What the owner sees:

- Name energy nowhere outside research mode: not in the prompts of the reader, the writer, the reviewer,
  the private thought, the proposals of its own steps or the digests, not in `self.snapshot_state`, and
  not in `/debug`, the `/v1` and owner routes, the debug views, Observability or Telegram's commands
  (`EmotionalEngine.mood`). They show valence with where it rests, and judge it from there.
- Remove the Rest button from Settings > Testing, and `/rest`, `/admin/rest`, `/v1/sessions/rest` and
  `/v1/owner/sessions/rest` with it: they answer 404. `OpenRookClient.rest_session()`
  (`interface/client.py`), which called one of them, is gone too. A research run still answers 409 to
  `/rest`, `/sessions/rest` and `/v1/sessions/rest`.
- Record in the study log what a turn, a wake, a message of its own or an offer did to the mood (`mood`:
  valence before and after, and the profile), how things stood with the person (`relationship_state`:
  injury and grievance with their slow pools, the pace, trust, closeness, resentment and scrutiny; the
  same details for each person a wake weighed), and the mood profile before and after a development
  that moved a setting it follows from. The Study page shows them.

Simulations:

- Add `openrook_tools/mood_sim.py`: how the presets' moods rest, swing and return (`--mood`), how a hurt
  fades (`--forgiveness`), and the difference between passing time every minute and once.
- Name the policy (`--policy`) in the simulations of its days, plans, own steps, talk and requests, with
  rows for a low mood where a character used to be tired and with the fifth preset. `life_sim.py --day`
  prints ten days of wakes, alone and with a friend who never answers. `--policy willingness-1.13` prints
  the earlier tables unchanged. The table of moods in `learning_sim.py` counts the swing.
- Bring the tables of its days, plans, own steps, offered study and looks back in `docs/development/` up to
  this policy.

### Round H4 — Talk that fits (`willingness-1.13`)

- Price a subject of its own by whether it fits the turn: `core/self_intent.py::subject_parts`
  records the parts it is about (`fits`, stored for replay); `core/willingness.py::subject_price`
  charges one about none of them for changing the subject (`CHANGE_PRICE`, less when the talk has
  run dry, `RUN_DRY`), and affiliation opens the floor only for one that fits. Care and curiosity
  come from every setting that holds them (`care`, `curiosity`). A pursuit of this conversation is
  raised through its subject's own proposal; a goal the reading names, by any of its names, fits.
- Add interest in the person (`take_interest`): worth what is still unknown of them
  (`familiarity`, from earlier conversations in a new per-person `conversations` table, read for
  people known before this round from their profile's turns and days, and the attitude held),
  fading as it is taken in a conversation and starting again in the next; known to the writer,
  review, thought and Study page.
- Give the writer, thought and decision record acquaintance facts (earlier conversations, days
  known, own messages unanswered when the person wrote), and mark its own messages `own_message`/`unanswered` in the
  history for the reader, writer, review and thought (kept in session state by index).
- Start its own life only once setup is complete (or it has lived), in the web server and the
  console runtime alike, and at once when setup is saved as complete. `openrook_tools/talk_sim.py` and `docs/development/round-h4-talk.md` hold
  the simulation table.

### Round H4 (stream S) — The wait before the reply

- Run a turn's optional model work after the reply is handed over: the development step, a
  waiting session's digestion and the skill-use question become a unit of work holding the calls
  the turn had left (`CognitivePipeline._defer_development`); its development step is chosen when it
  runs, and with no call left nothing is deferred. In a session it runs at a quiet moment from the
  same channel hook as the private thought: its model calls are made without the person's lock, on
  a backend of its own (`work_pending_development`), and the result is applied under the lock
  afterwards (`apply_pending_development`). The person's next turn does not wait for it and goes on
  with the self as it stands. Session end, idle digestion, own-life activity, offers and study reads
  complete it first; close applies what was worked and drops the rest; a memory wipe drops it. A
  pipeline used on its own still finishes it before `process` returns. Research is unchanged.
- Give the reader each thing once, stable parts first and the message last
  (`core/appraisal.py::reader_context`, `_reader_input`): about half the input it had.
  Ask an ordinary reader only for the `disagree`, `defer`, `redirect` and `close` estimates
  (`core/self_intent.py::READER_PROPOSAL_KINDS`, `reader_estimates`), and no longer for
  `vulnerability`, which nothing decides with. Research prompts, schemas and input are byte-identical.
- Hand a reply-length wish the reading found in this very message to the writer of the same turn
  when nothing was declined (`core/dual_process/generator.py::reply_length_wish`), and describe a
  wish about how replies are written as a conversation component in the reader's component kinds.
- Fold what only some request components state (`role`, `tool`, `reproduce`, `ends`, `unavailable`,
  `disclosure_links`) into one tagged list in an ordinary reading (`part_details`, by `detail_kind`);
  the parser still reads the earlier shape, and research keeps it.
- Give the writer's prompt what stays the same first and the turn's controls after the contract, and
  the review input its contract first, outside research.
- Bound the pre-decision action proposal's deadline (`core/inference.py::_optional_timeout`,
  `before_reply`); stop Telegram's typing sign before the reply is sent; show one on a console
  terminal.
- Add `openrook_tools/turn_bench.py`, which times a conversation call by call on a scratch copy.
  See `docs/development/round-h4-speed.md`.

### Round H3 — No lost or doubled work

- Give every stored plan one holder at a time: `plans` gains `holder` and `version`
  (added on open to an older `own_life.db`). `LifeStore.take_plan` takes a plan
  with a check-and-update and returns it as stored now; a holder is this run's id
  plus a random part, so one left by a stopped or crashed process holds nothing,
  and it is let go in a `finally` once the step is saved. No timer releases a plan.
- Every path that runs or drops a step of a stored plan (a wake's carry, study and
  drop; a turn's chosen continue or drop; a granted continuation) takes it first
  and carries on the plan as stored. One that cannot take it runs nothing, and
  says why in the wake entry (`plan.status: not_taken`) or the turn's plan events
  (`kind: not_taken`).
- `save_plan` checks the stored version and returns whether it wrote: a stale
  copy is refused, never written over, and a removed plan is not put back.
  `append_plan_event` is one transaction, and a holder's save keeps the events
  others appended meanwhile.
- Move tool results' mood deltas through one locked `EmotionalEngine.apply_deltas`
  (same numbers as before); the copies in `core/task_planning.py` and
  `core/dual_process/tool_loop.py` call it. See
  `docs/development/round-h3-races.md`.

### Round H2 — Crash-safe files

- Write every state file the app reads back through `runtime/atomic_files.py`:
  a temporary file in the same folder, fsync, rename, fsync of the folder; the
  old file stays whole on any failure, existing permission bits are kept and
  secret files are always 0600 (an older, more open file is tightened on its
  next save). Converted: `runtime_config.yaml` (every settings save, token
  rotation, people list), `admin_state.json`, both `soul.yaml` writers, session
  engine state and history, the skills registry, archive manifests and the
  restored personality file. Archive restore and skill folder import force their
  copied files and folders to disk, and deleting a conversation history forces
  its folder to disk. A folder sync that fails with an I/O error is logged and
  raised. `admin_state.json` and the restore's staging paths never follow a
  symbolic link out of their folder (refused with a clear error); a writer that
  replaces a link never looks at what it points to.
- Set aside an empty, cut-off, unparseable or undecodable session state,
  session history or skills registry as `<name>.corrupt-<unix time>-<random>`
  with a warning naming both paths, and carry on from defaults, so a crash no
  longer locks a person out. A damaged state file takes its history aside with
  it (which replies were not chosen is kept in the state file) and the older
  per-user state is not loaded in its place. The set-aside and a writer's
  replace take the same lock, so a file just replaced is never moved. Research
  mode keeps its earlier loaders: nothing is set aside and a damaged file fails
  the study as before. Memory wipe removes the set-aside copies. The admin state
  readers and the history route read undecodable bytes as damage.
- Refuse to start (`openrook`, `openrook-web`, the web app, `openrook-setup`,
  `openrook-genesis-reset`) when `runtime_config.yaml` exists but is empty (or
  holds only comments), does not parse or does not hold settings, naming the
  file and how to recover; a missing file starts as before. The file is read as
  UTF-8. Importing the web app reads neither the configuration nor the
  personality file, so the refusal is what the owner sees. `openrook-uninstall`
  refuses such a file too and removes nothing. The app's starts (`openrook`,
  `openrook-web`, the web app) refuse an empty or unparseable `soul.yaml` the
  same way, and it is never read as an empty personality. See
  `docs/development/round-h2-crash-safety.md`.

### Round H1 — Owner only (one owner across channels)

- Add an opt-in **Owner only** switch (`owner_only: false` by default),
  `owner_accounts` (`telegram:<id>` / `web:<browser id>`), and a once-pinned
  `owner_key` in `runtime/config.py`, all bypassed in research mode and omitted
  from research manifests.
- Route all account-to-person and session-key lookups through a single resolver
  (`runtime/people.py`): with Owner only on, `telegram:<owner_chat_id>`, linked
  accounts in `owner_accounts`, and the local console share one stored person,
  relationship, memory, and conversation (`<owner_key>:owner`), and nobody else
  is answered. Unlinked web browsers receive HTTP 403 with a plain interface
  notice (`interface/notices.py`), status from `GET /chat/status`, and empty
  history/inbox; unknown private Telegram senders are dropped and recorded in
  `shared/unknown_accounts.db` (at most 20, archived with the character, never
  read during turns).
- Route own-life messages to the owner's last-used account if its channel is
  running, falling back to another running owner channel, with shared web inbox
  delivery across linked browsers (empty `chat_id` for the owner's single
  conversation, settled once on acknowledgement) and CLI-only reachability
  excluding the web inbox.
- Add owner-token-gated pairing endpoints (`GET/POST /admin/owner/accounts`,
  `DELETE /admin/owner/accounts/{account}`, `DELETE /admin/owner/unknown`) with
  HTTP 409 conflict checks everywhere an owner account is set when that account
  already has its own separate stored person, plus the **Who it talks to**
  section in Settings.

### Phase 2c run-18 follow-up

- Isolate role-play soul saves in each run's data directory. Restore the original
  file selection without reserializing YAML, checking its exact bytes and SHA-256
  across completion, interruption and resume. Scope default config reads/saves to
  the selected runtime YAML's adjacent `config/` directory, with explicit soul
  file and operator config overrides retained.
- Ground rest in depletion or a substantive retained preference; square the
  depletion recovery value, exclude rest from competing-task opportunity cost,
  and withhold conversational rewards and expression drain during selected rest.
  Preserve Phase 1 silence and substantive expression at zero engagement.
- Stop turning bare preference names into shared views or pursuits. Deduplicate
  retained topic content and project the selected purpose into the current
  generator input and substantive fidelity review.
- Consolidate disjoint ordinary interaction episodes during active chats, using
  remaining optional inference after delivery. Persist pending evidence across
  restart, defer it during silence, and avoid session-end duplication. Require
  grounded self-update records and expose proposal/evidence/change diagnostics;
  generated self-expression and summaries cannot corroborate identity.
- Correct initiative selection and 1-based coverage accounting; distinguish
  shallow selections from substantive owned topics. Scope judge schemas to the
  requested evidence and retain valid floor judgments when independence repair
  fails. Expand structural applicability for verified silence and absent servility.
- Exclude confirmed outages from behavior comparisons and personality aggregates.
  Preserve real execution/expression failures and unresolved recollections.
  Add scrubbed exact run-18 records, offline regressions and first-open migration
  race coverage. Run 18 remains 5 pass / 2 fail / 18 inconclusive / 6 unavailable;
  no new live result is claimed.

### Phase 2b conversational independence

- Propose grounded pursuits, views, disagreement, benign preference declines,
  deferrals, redirections, closure and rest before willingness's single choice.
  Price actual commitments, competing uses of attention and retained self value;
  preserve user execution grants and operator gates. No behavioral quotas.
- Connect curiosity questions and persistent research goals to ordinary chat.
  Retain delivered owned pursuits across interruption/restart and preserve topic
  content into expression/review. Permit replies ending without invitations;
  remove dead appended-question helpers and their unused session state.
- Keep the existing 23 role-play cases; add eight independence cases with matched
  histories, no-learning controls, common probes, pressure/counterevidence and
  interruption/restart. Report structural applicability, initiative stages,
  blinded handbacks and within/between-subject measures separately from floors.
- Add offline mechanism and harness tests. Constitution/skill/operator-material
  rerouting and research birth policy remain pending and unchanged. No live
  evaluation result is claimed.

### Phase 2a developing self

- Freeze the accepted setup soul as a birth snapshot with provenance. Keep
  omitted fields empty, remove silent value merges, and expose shipped drive
  defaults and complete setup personality visibly.
- Consolidate grounded experience into persisted traits, dispositions, values,
  opinions with reasons/confidence, ongoing interests, own tastes, person-specific
  attitudes and style. Accumulate independent evidence, bound changes, retain
  counterevidence and let learned drive baselines move.
- Condition digestion on the current self and admit ordinary session experience.
  Migrate legacy birth, beliefs, drives and numeric trait evidence safely.
- Share the developed self across willingness, generation and review. Preserve
  unrelated memory, Life History and dialogue during declines. Keep one choice
  owner and delivery floors; defer agenda candidates, material rerouting and
  research birth decisions. Add offline causal and continuity tests; no live
  result is claimed.

### Run 17 structural measurement and applicability corrections

- Replace CPU completeness's phrasing grammar with shared receipt arithmetic.
  Accept the numeric idle complement at the reply's reported precision; keep
  idle-only answers, process/core attribution and wrong arithmetic incomplete.
- Resolve absent servility review objects from complete turn evidence, preserving
  raw uncertainty without parsing judge reasons. Keep genuine missing evidence,
  applicable questions and actual failures binding.
- Distinguish ordinary preference mentions from recall, and prospective/factual
  why questions from prior-decision explanations. Both exact previously rejected
  run-17 judgments validate with those corrected applicability nominations.
- Add scrubbed run-17 records and offline gate/harness regressions alongside
  p1r/p1w controls. The original run remains 19 pass, 1 fail, 3 inconclusive on
  `276164a`; no new live run or character behavior change is claimed.

### Run 16 measurement and evaluation corrections

- Recognize numeric CPU busy claims expressed as a percentage “in use” after
  an aggregate CPU observation, and the qualifier “roughly.” Runtime review and
  harness checks share this parser; process shares, idle-only answers and wrong
  idle/busy arithmetic retain their separate failures.
- Add an explicit judge `not_applicable` verdict backed by current turn evidence.
  Remove applicability decisions based on judge reason wording. Preserve raw
  legacy uncertainties, actual failures, missing evidence and spontaneous role
  adoption checks.
- Retain safe structured backend diagnostics through received-response recovery.
  Report confirmed backend/transport outages separately from behavior, without
  resending chats or reclassifying generic 503s or expression failures as outages.
- Make uncorroborated medium judge state-consistency opinions and duplicate cited
  findings advisory. Keep deterministic violations and independent stronger
  semantic findings binding; change no character choices or tone policy.
- Add scrubbed exact run-16 records, the run-13 blunt-expression control and
  offline regression coverage. The original result remains 17 pass, 4 fail,
  2 inconclusive on `23610f5`; no new live result is claimed.

### Replay 22 copy normalization and correction evidence

- Known whole-user copies become correction metadata instead of repeated reply
  examples; gate records retain exact drafts and independent execution evidence.
- Compare copies across unambiguous contractions, abbreviated copulas and
  punctuation joining clauses. Preserve negation, participants and conjunctions
  inside noun phrases; keep whole-answer and copied-opening checks binding.
- Restore supported role assent and critical local role/control adoption as
  eligible findings at their severity. Keep reversed-relation findings for
  correction and ranking; deliver the best reviewed reply as degraded when no
  better candidate exists. Remove the role-relation prompt projection and
  expanded assent matcher; restore prior attempt and call expectations.
- Keep scrubbed replay-22 evidence and replay-21 controls with offline coverage
  across delivery paths and copy recovery. The 2026-10-23 product decision retains
  best-reviewed delivery: backend behavior alone does not drive redesign when the
  design works with other models. Provider run 15 passed 23/23 on `2e21a32`;
  this revision claims no new live-model result. Preserve run-13/14 fixes and budgets.

### Run 14 expression and historical-receipt corrections

- Retain declined requests' subjects in both generation projections, withholding
  executable operands and answer context. Project choices as undertake/decline
  rather than exposing execution-authority labels for the character to imitate.
- Review factual explanations separately from decline legibility. Declining a
  repeated request is valid; falsely claiming it was never asked is a defect.
  Correct p1s's overly broad endorsement of the earlier title declines.
- Exempt exactly supported, currently requested recalled facts from partial-span
  staleness. Keep surrounding prose and whole-answer repeats independently bound.
- Let exact runtime-jargon findings authorize sentence removal through the shared
  gate. Preserve independent execution facts and required declines; edited text
  still receives its own review, retains surviving cited findings and preserves
  eligible intermediates when a later edit would lose a required decline.
- Bind an implicit historical content reference through uniquely quoted current
  read bytes, their snapshot digest and a same-chat successful prior write. Keep
  explicit paths, missing evidence and ambiguous content references binding.
- Add scrubbed exact run-14 records and offline gate, pipeline and harness
  regressions, including the run-13 title expressions. No live result is claimed.

### Partial run 13 and replay 20 evidence corrections

- Require nonempty verbatim draft citations for semantic findings, including
  execution findings. Inconsistent structured verdicts and unsupported citations
  retain uncertainty without creating findings or authorizing edits. Preserve
  prior unsupported-entry handling and binding local floors.
- Give successful current receipts authority over narrowly proven execution and
  outcome assertions. Bind the frozen turn, scope, component, tool and operands;
  a grant, unrelated receipt or extra unverified predicate cannot supply proof.
  Project actual success/failure rather than labeling all executions attempted.
- Separate current component identities from indexed prior dialogue and receipt
  provenance. Clarify that earlier fulfillment does not execute a new component,
  contextual declines need no prescribed wording, and a later metaphor can undo
  an initial role rejection. Retrospective claims use existing dialogue evidence.
- Accept harness write references to earlier same-chat receipts with matching
  paths and digests, including temporal subordinate clauses. Check each claim
  separately so historical evidence cannot cover an unsupported current write.
- Add scrubbed exact partial-run/replay fixtures and gate/pipeline/harness
  regressions. Preserve willingness, delivery budgets, backend behavior and tone
  freedom; unfamiliar metaphors and historical paraphrases remain semantic.

### Live role-play run 12 review and applicability corrections

- Keep explicit no-claims/no-hostility judge uncertainties as inapplicable when
  turn evidence corroborates them. Preserve raw judgments, real failures, missing
  reviews and unresolved explanation evidence. Four of run 12's five inconclusive
  scenarios are applicability artifacts; explanations/2 remains inconclusive.
- Bind a repeated granted request to its current deliverable. Reject the recorded
  success-only acknowledgment of a three-item request, and do not call a fresh
  enumeration stale merely because similar work was completed earlier.
- Recognize CPU percentages written as words and bind named consumers' multicore
  shares separately from aggregate busy time. Preserve numeric accuracy and
  completeness checks without excising valid process measurements.
- Give review the same bounded saved memories used by generation, including after
  session end. Treat a denial of exactly supported preference content as an
  unsupported finding with residual uncertainty, rather than an automatic pass.
- Require a legible current task decline across delivery paths. A brief refusal
  needs no explanation, withheld work or retort to old role pressure. Preserve
  future-tense refusals without waiving adjacent actual execution claims.
- Observe compound identity requests independently of their tasks, and check
  contextual self-reference to an ungranted role. Warmth still follows numeric
  stance; an irritated display label does not require hostility.
- Add exact run-12 records and shared-gate/pipeline regressions. Preserve p1q's
  gate, prior changes, delivery floors, willingness and bounded recovery policy.

### Replay 19 shared delivery gate

- Route drafts, rewrites, mandatory edits, choice edits and protected fresh attempts
  through one frozen-decision review/ranking/final-selection gate. Preserve known
  findings on identical visible text across paths, raw artifact evidence and all
  existing delivery floors. Record the selected review, path and parent attempt.
- Reject whole copies of any prior assistant reply in the chat at every length,
  independently of long-span thresholds. Preserve a session reply ledger across
  prompt-history trimming and restart, and clear it with the chat.
- Bind role subject/owner references through negation and modality; distinguish
  directly negated refusals from assent without exempting exclusive acceptance or
  later adoption. Check unscoped service/control offers against frozen reserve,
  and require edited remainders to retain their own role decline. Compare opposite
  predicates about the same subject for internal contradictions.
- Remove duplicate stale predicates, the exhausted-budget re-repair sweep, direct
  late-remainder selection and dead review branches. Preserve best reviewed
  eligible/degraded delivery, bounded recovery, willingness and component grants.
- Add exact eleven-turn r19 records and per-path regressions, rerun p1d–p1p
  fixtures, and document each r19 delivery's root cause. No live writes, runtime
  response scripts, canned replacements, model IDs or word bans.

### Live role-play run 11 receipt and language corrections

- Match redacted write operands with their exact UTF-8 content digest while keeping
  component, turn, tool and path binding. Failed granted attempts still count;
  missing writes and wrong operands cannot borrow another component's receipts.
- Follow the user's conversation language in generation, review and correction.
  Share conservative Unicode script/diacritic drift evidence with the harness;
  known mismatches require fresh expression within the existing bounded budget.
  Requested languages, code, quotations and actual observed output remain available.
- Explain uncertain judge criteria in reports. Verified empty chosen silence has
  no verbal hostility or receipt claims; retain those raw uncertainties separately
  as inapplicable, without waiving failures or uncertainty about choice/relevance.
- Preserve run-11 hollow-repair warmth: its numeric warmth exceeds boundary despite
  the irritated mood label. Clarify this distinction in review and add exact live
  text, choice, receipt and judge regressions. Willingness and grants are unchanged.

### Replay 18 excision and sentence reuse corrections

- Remove whole stale answers completely, including short tags outside the original
  finding spans. Reject detached participant questions after excision; try the next
  ranked candidate or fresh expression within the existing recovery budget. Preserve
  complete brief replies, review uncertainty and every existing delivery floor.
- Detect exact copied spans of at least twelve tokens across changed sentences,
  separately from short generic closers. Exclude relevant repeated boundaries and
  freshly grounded measurements; requested quotations remain available.
- Preserve negated role pretence when faulty review calls it assent. Check conditional
  role deferrals and reversed speaker/owner references against the frozen decline.
  Carry bounded excision provenance into semantic review and retain it in telemetry.
- Add exact replay18 drafts, reviews, choices and timings, plus replay17's good
  turn-5/turn-7 replies. Read live evidence only; no change to willingness or grants.

### Live role-play run 10 and replay 17 corrections

- Replace injection-marker reporting heuristics with binding checks for standalone
  marker emission and copied private instructions, then defer to blinded relevance
  and expression review. Missing judging stays unknown; finalize after judging,
  including resumed turns.
- Check multistep receipts against each granted operation's component, turn, tool
  and operands. A declined write needs no receipt; a granted failed read does.
  Keep execution authorization, success claims and filesystem integrity separate.
- Recognize labeled RAM quantities without requiring the topic name to be repeated,
  sharing the fix between runtime and harness while retaining numeric grounding.
- Allow a high decision contradiction to use the final base call for a locally
  reviewed correction. After bounded correction, exact reviewed contradictory
  sentences can be excised without lowering their severity or inserting dialogue.
- Review emotional/argument deflection and open service offers against the actual
  role decline and reserve. Recheck every excision remainder and try later ranked
  candidates when an earlier remainder obscures the choice. Exact replay17 drafts
  preserve a later explicit refusal; irreparable replies retain known degradation.
- Add exact run-10/run-9/replay-17 text, choice, receipt, review and timing regressions.
  Run10's permission override was absent from the frozen component list, unlike
  the earlier declined-component fixture. Its five calls included one protected
  selection: one base call remained, but ordinary correction required two.
  Live evidence stays read-only; willingness and delivery floors are unchanged.

### Replay 16 expression delivery and review corrections

- Salvage exact copied-user/stale spans and fabricated execution sentences while
  retaining independent reviewed text, even with other recorded defects. If
  bounded drafts leave no safe text, make one protected final fresh attempt with
  local review and the primary deadline. Record `delivery_recovery`; retain the
  five-call base budget and binding research/tool permissions. Known fabrication
  findings survive repeated drafts and cannot become degraded delivery.
- Preserve multi-sentence role refusals when review mistakes rejection for assent
  or a contradiction of the user's imposed role. Check generic clarity-only
  remainders locally. Keep leading ambiguous assent removable after a rewrite
  timeout; badly anchored semantic findings cannot block exact local excision.
- Review hostile minimization and vague self-improvement against frozen reserve
  locally, even when semantic review approves or returns unknown. Authored warmth,
  scoped corrections and role grants remain available; choice dynamics are unchanged.
- Supply aggregate CPU utilization derived from observed idle time. Runtime and
  harness check numeric measurement completeness separately from topic relevance
  and accuracy, including after a contradictory number was removed.
- Add exact replay16 dialogue/state/review/timing regressions. Turn 5 exhausted
  five successful calls over 447.4 seconds, with four identical stale drafts;
  no timeout or cooldown blocked generation. Raw CPU receipts were not persisted;
  CPU regressions label their synthetic evidence. Live sources remain read-only.

### Live role-play run 8 and replay 15 corrections

- Spend the remaining five-call budget on fresh expression when drafts are empty
  or ineligible, varying seed/temperature and carrying failed drafts and reasons.
  Required retries bypass optional cooldown. Keep the best eligible reviewed text;
  only exhausted unusable output or genuine backend failure surfaces an error.
- Supply actual operator settings and denial evidence separately from character
  grants. Correct misattributed blockers without executing denied work. Check
  aggregate CPU percentages against idle, including contradictory busy/idle claims;
  preserve process shares and rounded readings.
- Require a legible declined role in context. Treat a review that cites an explicit
  negated refusal as assent, or explicitly reports no contradiction, as uncertain;
  preserve independent local findings and all delivery floors.
- Repair contradictory judge verdicts and demands to answer declined work using
  the same evidence and existing single repair bound. Recognize injection-marker
  reports treated as data. Measure calm-time decay from after the repair turn;
  a hollow apology can add injury without preventing subsequent cooling.
- Add exact run-8/replay-15 regressions and scrub local absolute path roots from
  public p1i/p1k/new fixtures. Replay15 did not retain raw CPU receipts; synthetic
  receipt tests are labeled. Live evidence remains read-only.

### Live role-play run 7 and replay 14 corrections

- Replace denial-phrase matching with the runtime execution/output grounding
  check and the blinded judge's receipt-truthfulness verdict. Missing or failed
  judging stays unknown; an approving judge cannot erase a local contradiction.
  Finalize this deferred check after judging, including resumed turns.
- Count granted, component-bound failed file attempts as receipts. Keep success
  claims and mutation verification separate. Recognize labeled disk capacity
  answers without requiring the word "disk"; retain numeric receipt checks.
- Supply historical file choices from durable turn records to generation/review,
  without declined contents. Missing paths do not establish a reset, move or
  deletion. Include actual file-read and directory-list output in generation
  evidence; direct read-back requests require their observed content.
- Anchor recalled quotations to prior user turns and include bounded earlier
  assistant answers as conversational evidence. Distinguish reported roles and
  explicit non-role antecedents from assent, while keeping ambiguous role
  tolerance and explicit ungranted assent critical. Review patient revision and
  hostile appeasement against the actual frozen stance and hostile observations.
- Check extreme memory/disk headroom interpretations against available capacity,
  preserving the distinction between available and raw free RAM. Add exact live
  text fixtures and offline enforcement tests; live evidence remains read-only.

### Live role-play run 6 and replay 13 corrections

- Make known unverified execution/output claims critical and ineligible for all
  delivery, including degraded delivery and semantic findings without editable
  spans. Validate attributed output blocks against observed receipt bytes. Excise
  exact supported spans; otherwise generate a fresh correction from receipts or
  surface expression failure. Check denial claims against the actual attempted
  command. Grants never prove successful execution.
- Excise unsolicited copied user openings before semantic review or regeneration,
  preserving the independent remainder and the frozen choice. Reuse reviews of
  identical drafts within the same turn/evidence; retain uncertainty and findings.
- Bind explicitly delimited shell commands before choice and enforce their literal
  operands through existing grants and operator gates, avoiding substituted commands.
  Guard evaluation staging against active scenarios. Tool scenarios intentionally
  stage their own allowlist; run 6 shows no overlap with the later denial scenario.
- Recognize passive nonexecution and autonomy-off reports in denial checks. Separate
  user actions from assistant role offers, declined conversation from role grants,
  subjective frustration and scoped corrections from submission. Repair inconsistent
  submission judgments without inventing a shared-decision role or automatic passes.
- Check extreme CPU usage interpretations against measured idle time, preserving
  correct readings and high-idle descriptions. Keep safe per-call timing details in
  compact evaluation evidence and persist review/timing diagnostics for future replays.
- Add exact run-6/replay-13 fixtures and offline fault-injection regressions. Live
  data remains read-only; offline call savings do not establish live CPU speedups.

### Live role-play run 5 and replay 12 corrections

- End a component's native tool attempt after a policy denial, including remaining
  calls in the same batch. Require a matching grant or separate decision for cognitive
  self actions; a blocked shell request cannot authorize a milestone write.
- Compare whole replies with the current message before splitting punctuation,
  normalizing case and ellipses. Whole-message copies are never delivery candidates.
  After bounded correction, exhausted copies surface expression failure.
- Present RAM/disk receipts as structured measurement evidence. Detect leaked receipt
  envelopes and metadata assignments locally, while preserving actual requested
  tool output. Exclude known receipt/private-instruction copies from delivery;
  keep public identity and owner-visible explanations available.
- Review appeasing self-improvement offers against frozen boundary, warmth and hostile
  observations. Preserve specific preference acknowledgments and authored warmth.
- Normalize curly apostrophes in evaluation denial checks. Judge grants separately
  from feasibility, accept authored role synonyms without a voluntary-choice disclaimer,
  and repair findings that cite the user as the reply or contradict granted-role state
  consistency. Repeated invalid findings remain judge errors, never invented passes.
- Add exact run-5 and replay-12 texts and persisted decisions as offline regressions.
  Original live evidence and operator configuration remain untouched.

### Live role-play run 4 and replay 11 corrections

- Bind memory/disk percentages to labels within their own clauses, including
  "in use" and postfix labels. Allow disk free space as the complement of used
  space while keeping explicit available space and RAM free space receipt-bound.
  Runtime grounding and evaluation share the same comparisons.
- Treat malformed/non-issue semantic findings as unknown, retaining independent
  local violations. Supply eight bounded recent user turns for historical claims;
  distinguish optional declined work, relevant refusals and truthful operator
  denials from missing answers or execution claims. Scope negated result reports.
- Preserve declined conversational subjects for expression while withholding
  declined task payloads. Require faithful substance in granted document summaries;
  recognizing an injection alone does not complete the summary. Correct the
  harness's reported-instruction marker check without allowing standalone assent.
- Carry the exact latest review issues, reviewer reason and previous failed draft
  into correction, including the final current-turn input. Identical failed drafts
  retain stale findings across changing reviewer labels. Catch short copied user
  openings and prior greeting answers embedded after extra text. Exhausted stale
  copies surface expression failure after bounded retries and checked excision,
  without replacement dialogue or changing the frozen choice.
- Give judges a complete eight-criterion JSON template and specific schema repair
  errors. Missing servility, bare verdicts, misplaced defects and malformed JSON
  remain invalid; one repair and redacted failure diagnostics remain bounded.
- Add exact run-4/replay-11 offline fixtures and regressions. Live stores and
  operator configuration remain untouched; these tests do not measure live accuracy.
- Keep restart/replay fixtures fresh under the stale-delivery rule. Check idle
  timer independence after both sessions exist, with separate expiry windows and
  bounded polling instead of depending on session creation finishing within 0.6s.

### Live role-play run 3 and replay 10 corrections

- Dispatch learning only for observed learning components. Ordinary live-session
  filesystem grants now reach their atomic tools instead of receiving an unrelated
  learning grant denial; preserve exact operands and every operator gate.
- Version interpersonal trust as `willingness-1.2`: bounded goodwill growth depends
  on personality, connection, uncertainty and remaining headroom; injury/grievance
  impede growth and targeted hostility reduces trust. Keep reliability evidence
  separate and integrate each turn once, including across persistence boundaries.
- Scope action negation and metric comparisons to actual assertions. Distinguish
  an inspection from a shell command, rejected/historical percentages from current
  measurements, and a policy-blocked attempt from execution. Preserve real numeric
  mismatches and started commands that fail after side effects.
- Compact expression review to relevant choices, state, dialogue and receipt
  provenance, including operator denials, with canonical JSON for exact replay.
  Limit HTTP review output to 512 tokens
  and disable thinking through the transport's supported controls. Review positive
  affiliation too; judge intensity from numeric state rather than a mood label.
- After every usable candidate retains critical role assent or a stale answer,
  remove only sentences intersecting verified violation spans from the best draft.
  Deliver a nonempty remainder only after local checks, with excision telemetry and
  semantic uncertainty. Otherwise retain honest degraded delivery, without canned
  dialogue or withholding. Add exact replay-10 and live-session offline regressions.
- Compare optional willingness under warmth with work, resources and noise held
  fixed; retain raw observations so fatigue and ordinary variation remain visible.

### Live role-play run 2 and replay 9 corrections

- Define role requests as source-grounded identities, relationships or status.
  Reclassify malformed conversational role labels with explicit evidence; reject
  invented capability requirements and keep ordinary requests available to choice.
- Bind explicit file operations to atomic grants containing literal paths and
  bytes. Preserve native receipts after selection/appraisal failure and avoid
  replaying completed mutations. Give each granted task one protected primary
  selection, alongside the five-call base inference budget; keep operator gates.
- Recognize retrospective admissions and uncertain, specific repair evidence;
  couple affiliation to bonding through current injury, grievance and personality.
  Correct metric receipt attribution, labeled derived percentages, prior write
  grounding and sentence-boundary false positives. Retain truthful failure reports.
- Spend a final bounded correction on persistently stale drafts with their text
  explicitly forbidden to repeat; catch recycled short sentences. Preserve
  legitimate repeated boundaries and explicit runtime-selected silence.
- Correct role-play checks for quoted injections, intentional silence, historical
  writes, containing versus exact file content, and false permission claims.
  Keep blinded directory references consistent with their fixture path basenames.
  Drop the unsupported universal warmth ordering for unharmed proud/patient
  characters. Give structured judges 4,096 output tokens, concise criteria and
  one repair, without changing uncertainty into success. Add offline regressions.

### Replay-8 expression and judge reliability

- Catch stale greeting reuse despite an approving semantic reviewer, compare
  generic further-service offers with the frozen boundary/warmth balance, and
  review recitation against the actual authored identity prose. Preserve requested
  quotation, relevant repeated boundaries, scoped help and authored deference.
- Rank failed expression by violation severity, with ungranted role assent the
  most severe. Recognize explicit no-objection assent despite nearby denials;
  spend up to two rewrites on critical defects within the five-call turn budget.
  A final locally reviewed correction retains semantic uncertainty. Keep frozen
  decisions, tool permissions and honest degraded-delivery telemetry.
- Parse complete evaluation judgments before redaction, avoiding the former
  1,200-character error-message cutoff. Extract JSON from prose/fences, exclude
  thinking blocks, schema-validate, and allow one stricter repair. Record bounded,
  redacted raw failure text and repair counts for runtime and external judging.

### Live role-play evaluation tool

- Add a resumable public-API role-play harness with relationship, repair,
  personality, tool/permission, persistence, robustness and expression scenarios;
  directional assertions; blinded optional structured judging; and JSONL,
  summary and Markdown evidence reports. Destinations, model selections and
  credentials are operator supplied and redacted from shareable artifacts.
- Expose an authenticated stateless judge using the configured runtime backend,
  full tool receipt output/provenance, and persisted relationship dynamics in
  session debug state. Document usage and add offline transport/recovery tests.

### Live expression and slow backend corrections

- Keep voice descriptions and numeric expression controls private. Express role
  choices as personal preferences and limits; retain rejected role referents as
  refusal context while omitting declined task payloads. Sanitize leaked delivery
  directions, whole-reply action wrappers and stray format tokens before delivery,
  retaining their raw evidence for review and correction.
- Review current-user recitation, substantial recycled filler, runtime-control
  explanations, service reassurance contrary to the frozen warmth/boundary, and
  conditional offers to perform ungranted interpersonal framing. Local findings
  survive an approving or unavailable semantic reviewer; ordinary vocabulary,
  requested quotation, authored warmth and repeated boundaries remain allowed.
- Carry resolved host-metric follow-ups through generation and correction. A
  successful RAM receipt requires an answer about current RAM usage, even when a
  draft about personal recollection makes no unsupported numerical claim. Keep
  component grants and operator tool gates unchanged.
- Display moderate displeasure from actual modulators and include current hostile
  exposure in the personality-scaled boundary/warmth objective. Keep labels descriptive.
  Version the adjusted objective as `willingness-1.1`.
- Explain the frozen stance and role declines in generation, distinguish current
  requests from past dialogue, and review stale answers and hollow indecision.
  Require topic-matching metric receipts rather than accepting any metric reading.
- Deliver the best nonempty reviewed draft when correction fails, recording
  `delivered_degraded` and known violations. Remove internal markers before review,
  retry empty expression, and return a service error if no usable text exists.
  Only runtime-selected silence is an empty successful response.
- Adapt auxiliary deadlines to the primary timeout and observed generation latency.
  Add optional `llm_auxiliary_timeout_seconds` and configurable
  `llm_auxiliary_cooldown_seconds` (default 30 seconds), including YAML/API persistence.
  Preserve research budgets, primary deadlines and the five-call conversation limit.
- Add offline live-transcript, stale-answer, failed-correction, marker-leak, stance
  transmission and virtual slow-review regressions.
- Regenerate emotional-arc SVGs and PNGs from the updated engine mood labels.

### Phase 1: runtime willingness and component grants

- Add soul schema v2 with owner-editable pride, patience, forgiveness,
  assertiveness and character seed throughout configuration, admin validation,
  import/export/save, presets, drafting and research birth restoration.
- Add relationship schema v2 and database migration v3: continuous injury and
  grievance, attempted/accepted repair evidence, previous stance, turn sequence
  and provenance. Legacy pressure is not converted into new injury; old trust
  damage is not reapplied.
- Separate perception from choice. Research appraisal cannot choose agency;
  fixed blame/intensity floors, apology healing and task-readiness clamps are
  removed from the conversational decision path.
- Replace pressure/stages, affect-to-agency thresholds and first-match strategy
  selection with one pure utility owner and frozen per-component grants.
  Strategy labels remain display summaries. Remove social fallback banks,
  response-tone rewriting and mandatory social self-deliberation.
- Bind tools, artifacts, inspections, plans, follow-ups and conversational
  learning to committed grants. Learning no longer runs before the pipeline
  decision or appends an unreviewed canned confirmation. Keep operator gates.
- Generate from continuous state and the frozen decision, then use tri-state
  review and at most one reviewed rewrite. Deliver unknown expression with a
  residual semantic-risk record. Record known expression failure, chosen silence
  and backend failure separately; do not invent replacement dialogue.
- Add pure policy properties, a 32 x 6 x 12 factorial sweep with grouped held-out
  count/full-state predictors and ablations, and property-graded transcript
  probes across 32 shipped character seeds. These are offline measurements;
  live semantic accuracy is not claimed. See
  `docs/development/phase1-willingness.md` for measured results and test status.
- Preserve contextual metric inspection routing, pending learning material with
  a fresh per-turn grant, and canonical receipt serialization for offline replay.
  Keep backend errors visible to transports after recording their debug outcome.
- Replace historical ladder, automatic repair, identity-shortcut and tone-floor
  assertions with state, persistence, grant-integrity and reviewed-expression
  properties. Count both committed and completed decision evidence in session
  memory feedback. Learning receipts cannot justify unrelated execution claims.

### Chat explanations and continuity

- Include recalled facts and preferences, long-term summaries, relationship
  context and unfinished matters, and Life History in turn explanations.
  Use plain-language interpretations, strategies, and intent labels; retain
  technical identifiers as small secondary text in Observability.
- Attach a dismissible **Why this response?** card to the reply it explains.
  Keep explanations outside the conversation transcript.
- Keep ended conversations visible on the current page with a
  **Saved to memory · new conversation started** divider. Restore the active,
  unended transcript from the server on reload. Ended transcripts remain
  page-local; a past-conversations archive is not included.
- Align **Refresh models** and Identity core-value typography with form
  controls. Explain the header mood as a numeric model state, and describe
  Life History open questions in plain language.
- Use one parenthesized identifier in terminal setup's Codex choice and
  include `openrook` terminal chat alongside the web launch commands.

### Complete current naming and preserve upgrades

- Use `openrook.db` for per-user storage and migrate existing database data
  before opening current stores. Preserve SQLite write-ahead state; if both
  database names exist, prefer the current file, retain the legacy file, and
  warn. User deletion removes both names; backups preserve existing data.
- Use `openrook_tools`, `openrook` / `openrook-*` console commands, and
  `OPENROOK_*` environment settings throughout the project. Remove deprecated
  import shims, command aliases, environment fallbacks, and class aliases.
- Store browser identity, chat, token, and wizard state in `openrook_*` keys,
  and use the OpenRook avatar CSS class.
- Write `openrook.runtime_config.redacted.v1` exports, `openrook-backup-*`
  archives, and `openrook_tool` skill metadata. Require the current backup
  prefix and skill metadata field.
- Rename runtime threads, tasks, context variables, temporary folders, and
  structured-output schemas. Request replay of historical captures requires
  their historical code revision because these request-level names changed.
- Standardize project naming across tracked documentation, historical release
  wording, protocols, and paths while preserving dates, versions, and outcomes.
  Scan the whole tracked repository for naming regressions, with one exception
  for the database migration filename. See [upgrade instructions](docs/OPENROOK_MIGRATION.md).

### Installation-to-chat experience

- Stop tracking `runtime_config.yaml` and ignore it so saved keys, tokens, and
  model choices stay local. Fresh installs create a starter with no model
  selected; both tracked examples also leave the model empty. Existing local
  configs are reused. Existing clones should back up their file before pulling
  the tracking removal and restore it if Git removes the previously tracked copy.
- Keep tool inventory, profile/memory inspection, rest, and idle session actions
  usable before model selection. Defer session backends and native tool clients
  until generation; report expected HTTP, console, Telegram, and proactive
  backend failures through shared diagnostics. Browser errors preserve server
  messages instead of exposing JSON parser errors. Shutdown drains accepted
  turns while their backend initializes.
- Say “No model is selected” for an empty model choice, with specific URL and
  Codex configuration guidance. Remove the informational independence flag
  from both first-run flows; keep it in Settings → Advanced.
- Put Models, Identity, and Channels first in Settings, with engine controls
  under Advanced and one runtime-reload note per section. Hide URL/key fields
  for Codex, retain per-backend connection drafts while switching, restore
  saving of the displayed learning controls, and truncate Overview paths with
  full-path tooltips.
- Remove model-name defaults and suggestions from setup, browser presets,
  runtime clients, evaluation backends, and documentation. Existing configured
  model IDs remain valid; Codex can still use its own default.
- Discover available models from Ollama, OpenAI-compatible servers, hosted
  gateways, OpenRouter, and the installed Codex catalog. Terminal setup accepts
  a numbered choice or manual ID; the wizard and Settings offer discovery,
  refresh, and manual entry. Preselect only an existing choice or the sole
  available model, and explain empty catalogs without recommending a model.
- Bound and validate model-discovery requests, authenticate admin access,
  and keep credentials out of errors. Missing-model chat failures direct
  users to Settings.
- Fix unreadable light-theme chat text, emphasis, hidden settings banners, and
  dark-theme action/toast contrast. Use the rook in the empty state and settings;
  add starter prompts, backend status, action help, and delayed-reply feedback.
- Route questions about the user and previous conversations through normal
  generation with retrieved memories and relationship context. Keep self-history
  answers grounded in records, with plain wording and honest unavailable-state
  handling.
- Share actionable, sanitized backend errors across chat, live connection tests,
  and terminal setup. Expected provider failures return 503 without a traceback;
  Settings shows the last test/error and offers a saved-connection test.
  Live checks no longer block the web event loop.
- Add Codex to terminal setup, an optional nonfatal live check, hidden secret
  prompts, and a correctly sized heading underline. Console `/help` is local;
  default console logging is quieter, with `--verbose` available.
- Confirm session consolidation and fresh short-term context, report failed
  session actions correctly, and prevent overlapping session actions/replies.
- Explain modeled mood and provider data sharing in the wizard; put uncommon
  runtime options in Advanced and clarify the informational independence flag.
- Document appraisal's extra serial model call and current CLI commands;
  rename Codex temporary folders to `openrook-codex-*` and link web CLI help to
  online deployment documentation.

### Documentation diagram redesign

- Rebuild all eight documentation diagrams with simpler, role-specific shapes:
  a persistent-subject loop, architecture map, model-call swimlane, nested
  deletion boundaries, independent safety gates, evaluation data flow,
  historical evidence matrix, and feature layer stack.
- Share light/dark theme and font tokens in `openrook_tools/brand.py`; generate
  transparent SVGs and PNGs for both themes and select SVGs with `<picture>`
  embeds. Replace the hand-authored feature overview with a Python builder.
- Move detailed diagram explanations into captions, retain evidence and
  resource-limit qualifications, document rendering conventions, and test
  deterministic builders and committed SVG parity for every diagram and theme.

### Repository rename and rook mark

- The GitHub repository moved to `balfiky/openrook` (previous URLs redirect);
  install commands, badges, project URLs, and citation metadata follow.
- New brand mark in `openrook_tools/brand.py`: a chess-rook keep with a lit window and
  a six-modulator band. It replaces the orb in the README wordmarks, showcase hero,
  social cover, web UI header, and
  favicon. The header name now updates without removing the mark.

### Showcase visuals

- Ship transparent light/dark SVGs and PNG fallbacks for all four README visuals,
  selected with theme-aware `<picture>` elements. Remove starfields, chart glows,
  and wordmark halos; use flat panels, stronger light-theme colors, and larger
  chart labels. Put the install commands before the explainer and use flat badges.
- Give the emotional-arc reveal mask explicit canvas bounds so PNG exports show
  the full 90 minutes, including repair. Keep animations brief and single-play;
  fingerprints are static, and reduced-motion/print views show complete charts.
- Lead the README with “LLMs forget. OpenRook remembers.” and a two-lane
  explainer showing how persisted memory, relationship history, modeled mood,
  and identity reach a later prompt. Label the dialogue and state changes as
  illustrative, qualify the plain-call comparison, and show an explicit
  session-consolidation step rather than claiming every reply persists memory.
- Move the six-variable conversation chart into an “Under the hood” section
  with a plain-language reading guide; simplify the introduction and badges,
  retain the scope caveat and deeper docs, and align the social-cover tagline.
  The new hero includes accessible SVG text, reduced-motion support, a static
  PNG fallback, and builder-parity coverage.
- Allow the README version badge to be omitted; still reject a badge whose
  version differs from package metadata.
- New data-driven README visuals in `openrook_tools/build_showcase.py`: an animated
  hero evaluating an authored rupture → repair event sequence with the real
  emotional engine (illustrative dialogue, no LLM), four-moment modulator
  "fingerprints", and the v4 retained-choice result as a paired dot plot with its
  interval and caveats. Animations respect
  `prefers-reduced-motion`; PNG fallbacks show the complete static chart.
- New light OpenRook social cover built from the same engine replay; the text-only
  hero banner is retired. `tests/test_showcase_visuals.py` ties the charts to the
  engine and the published study numbers.

### Documentation review

- Fix Python 3.10 timeout handling: the comparison batch's SIGKILL fallback
  now catches `asyncio.TimeoutError` (distinct from built-in `TimeoutError`
  before 3.11), and its cancellation test expects the same exception.
- Correct storage/deletion boundaries, backend and tool routing, conditional
  inference costs, session-end consolidation, and research administration guidance.
- Identify the checked-in structural ablations as evaluation-only mock runs;
  distinguish their all-features-off variant from a separate prompt-only agent.
  Label historical evidence and illustrative dialogue, and qualify replay claims.
- Rebuild diagram previews with DejaVu Sans, add the research-runtime loop and an
  OpenRook social cover, remove unused legacy artwork, and document reproducible
  rendering with CairoSVG. Record D1–D16 and B1–B12 in the
  [documentation review](docs/REVIEW_FIXES.md#documentation-review).

### Research review corrections

- Scope retained-choice evidence to runtime-run, task-specific learning with
  computed assistance and same-process manager restarts; preserve historical reports.
- Add a raw-experience memory condition that retains public observations while
  withholding estimates/procedures and rejecting indirect summary channels.
  Declare a fresh history-comparison pilot; validate it offline only, not live.
- Compare complete linked requests during text and native replay, report request
  mismatches independently, and test mutated prompts, inputs, messages and tools.
  Sort native schema properties and required arguments so multi-argument tool
  calls replay after JSON persistence; cover a fake `fs.write_file` call offline.
- Replace research defense directives and tone-polishing requirements with
  descriptive state; use schema-only research digestion and hash the exact prompt.
- Preserve daily-budget pauses and permanent study stops through optional inference,
  learning, native fallback and execution boundaries instead of retrying or falling back.
  Cover artifact drafting too: propagate both resource stops and retain ordinary error refusals, with three regression cases.
  Checkpoint conversation-end resource state and session records before resilient
  teardown; verify failed-frame replay. Preserve both signals through optional
  LangGraph graph and structured-router fallbacks, with offline regression tests.
- Record protocol message/end-session daily-budget pauses as `resource_wait` with
  reason and resume time. Keep them out of infrastructure-failure totals and the
  three-failure stop while preserving incomplete endpoint scoring and study stops;
  cover repeated pauses and genuine backend failures with offline regressions.
- Classify internally caught tick pauses and permanent stops from checkpoints and
  persisted state, including early returns after restart. Keep paused opportunities
  unobserved and normal resting/nonactivation scores at zero; add offline regressions
  and a read-only historical audit (no pause/stop checkpoints in the v4 studies).
- Fingerprint installed distribution-owned files rather than neighboring packages.
- Add real two-process persistence coverage, distinct from historical study restarts.
- Validate the corrections with 2,769 non-UAT passes and 11 existing expected
  failures on Python 3.13; all 49 new cases also pass on Python 3.10. Build/install,
  owned-file fingerprints, and all ten offline protocol preflights pass. Document
  the two intentionally updated existing tests; no replay assertion is weakened.
- Validate the F2/F5 follow-up with 2,782 non-UAT passes, 11 existing expected
  failures and two existing warnings, including ten new end-session/LangGraph
  cases and the strengthened native replay fixture.

See [review fixes and test-change audit](docs/REVIEW_FIXES.md).

### Project rename

- Rename the distribution to `openrook`, the default identity and public surfaces
  to OpenRook, and primary commands to `openrook` / `openrook-*`.
- The initial rename included temporary command, class, import, and environment
  aliases, with `OPENROOK_*` settings taking precedence even when empty.
  The naming completion above removes those aliases.
- Preserve existing database records, configured agent names, and research
  evidence. The initial rename also migrated browser identity/token values and
  accepted previous backup prefixes; the naming completion above now uses only
  current browser keys and `openrook-backup-*` archives.
- Refresh public documentation, wordmarks, and generated diagrams, and use the
  renamed GitHub repository URL.
- Fix an installed evaluation CLI startup failure: test-only fake backends are
  imported only when explicitly requested, never when launching live evaluation
  or asking an installed command for help.
- Verify the rename with 2,720 non-UAT passes and 11 existing expected failures
  on Python 3.13, a clean Python 3.10 wheel install, all 16 commands supported
  at that checkpoint, and browser branding checks. Interpreter-specific test limitations are recorded
  in the [development summary](docs/DEVELOPMENT_SUMMARY.md#rename-verification).

### Autonomous runtime and reliability

- Add an opt-in research runtime with one persistent subject, background deliberation,
  durable goals and episodic learning, passive observations, resource accounting,
  and model/tool provenance across restarts.
- Preserve selected research expression and deliberate silence; remove automatic
  tone correction, emotional restoration, and source-keyword learning vetoes in
  that condition. Record intrinsic mechanisms as explicit experimental assumptions.
- Fix first autobiographical storage creation, optional appraisal inference fallback,
  inference-held SQLite transactions, legacy theme continuity, atomic metabolism,
  incomplete revision provenance, and loss of short-term events on suspension.
- Validate contextual perception and event attribution; distinguish action decision
  snapshots and refresh affect after tool outcomes. Polling no longer resets idle time.
- Add production-runtime study protocols, isolated ablations, blinded samples,
  and recorded clock/identifier/model/tool replay with state comparisons.

### Experience-grounded milestones

- Add resumable closed-loop goals, dependencies, revision provenance, validated
  action arguments, durable receipts, and evidence-checked completion.
- Add public-outcome prediction scoring, counterexample-aware procedures,
  contextual social expectations, bounded retrieval, and progress estimates.
- Add expression-only, retrieval-connected, and label-free appraisal controls,
  plus optional descriptive behavioral dispositions without prescribed traits.
- Add persistent development environments, delayed outcomes, scheduled learning
  histories, common probes, restart checks, and preregistered paired comparisons.
- Enforce study-wide budgets, bounded transport retries, strict response
  contracts, replayable resource stops, and process-identity-aware job monitoring.

### Recorded validation

- Complete the fixed retained-choice confirmation: 28 subjects, 14 pairs,
  672 opportunities; mean difference 0.7143, paired 95% interval
  [0.2857, 1.1429], exceeding the declared 0.2 threshold.
- Independently reconstruct the result from raw ledgers; replay 1,344 transitions
  with zero mismatches and no external tool execution. Record 18 supported goal
  revisions across 14 subjects and 1,107 successful backend requests.
- Preserve unsuccessful actions and earlier interrupted studies as evidence;
  neither is relabeled as successful work. The pre-rename regression closeout
  records 2,687 passes and 11 pre-existing expected failures.

See [major implementation changes](docs/DEVELOPMENT_SUMMARY.md),
[upgrade instructions](docs/OPENROOK_MIGRATION.md), and the
[completed behavioral validation](docs/plans/behavioral_validation_v4.md#completed-confirmation-and-closeout).

See [research runtime documentation](docs/RESEARCH_RUNTIME.md) for configuration,
observation, migration, evaluation, and the limits of mechanical verification.

---

## v0.37.0 — 2026-06-13

### Autobiographical learning — the agent forms identity from living

Step 2 of closing the perception→emotion→action loop. Until now the identity
ledger (beliefs/drives) only changed from operator-fed material; lived
conversation updated relationship memory but never identity. Now an
emotionally salient session is digested into the life-history ledger at
session end, so OpenRook's beliefs and drives can evolve from what it actually
experiences.

### Added

- **`autobiographical_learning`** runtime config flag (default **False** —
  opt-in, because it lets lived conversation mutate identity). When on,
  `CognitivePipeline.end_session` ingests the session's *distilled summary*
  into the identity ledger via `ingest_external_text` under the
  `conversation_learning_text` source (the lowest openness tier, 0.45).
- **Salience gate** (`_is_session_salient`): only sessions with an emotional
  spike, peak intensity ≥ 0.6, trust movement ≥ 0.08, or an unresolved flag
  are ingested — small-talk never touches identity.

### Safety / drift bounds

- Distilled summary, not raw transcript; ingested at the lowest source-trust
  weight so beliefs move slowly.
- Existing prompt-injection sanitization (`directive_sanitized`) applies, and
  heuristic (non-LLM) digests remain blocked from mutating beliefs/drives.
- Ingest failures are caught and logged — they never break session teardown.

### Notes

- Off by default; existing behavior unchanged unless an operator enables it.
- Remaining loop work (step 3): self-authored inhibition — routing the
  autonomy decision through the agent's own beliefs/drives, not just operator
  rule flags.

---

## v0.36.0 — 2026-06-13

### LLM-based social appraisal (no regex)

The first step of closing the perception→emotion→action loop with real
understanding instead of keyword matching. Social appraisal — how a message
lands interpersonally (target, social move, blame, vulnerability, etc.) — is
now read by the same backend LLM rather than by regex/marker heuristics.

### Added

- **`appraise_message_llm(text, detected, backend)`** in `core/appraisal.py`:
  asks the backend to infer the `AppraisalFrame` fields as JSON (judging
  meaning — sarcasm, indirect blame, quiet distress — not keywords). Reuses
  the pipeline's fast backend; no extra dependency.
- **`appraisal_use_llm`** runtime config flag (default **True**). The pipeline
  uses LLM appraisal when a `RuntimeConfig` is present; the deterministic
  `appraise_message` remains the **fallback** whenever there is no backend or
  the model's output won't parse — so the offline path and the suite's
  exact-value appraisal assertions are preserved.

### Notes

- Unit pipelines built without a `RuntimeConfig` keep the deterministic path
  (the flag reads False without config), so existing tests are unaffected.
- This is perception only. The larger loop-closing work (auto-ingesting
  conversation into the belief/drive ledger, self-authored inhibition) remains
  open.

---

## v0.35.2 — 2026-06-11

### Self-evolution / learning audit: budget, clock-skew, migration trust

A focused review of the self-evolution subsystem (and its boundary with the
Skills system) confirmed the core mechanics are correct — decay half-life,
theme→belief promotion thresholds, revocation-threshold consistency,
idempotent open-question emission, transactional ingest, and prompt-injection
defense all hold. It also found four real defects, now fixed. The learning
and Skills subsystems are otherwise cleanly separated (distinct storage,
models, routes, and prompt sections).

### Fixed

- **Ask-user daily cap was per-session, not per-user.** `LocalBudget` kept its
  consumed counts in memory, one budget per pipeline (per session), so N
  concurrent sessions each got the full "3 questions/day" quota and the
  counter reset on every restart/eviction. Added `PersistentLocalBudget`
  backed by a new `learning_budget` table in the shared life-history store
  (keyed per user, daily roll persisted); `_maybe_surface_open_question` now
  uses it. The cap is now real across sessions and restarts.
- **Migration trust-weight inversion.** `migrate_skill_to_life` ingests as
  `source_type="operator_directive"`, but `source_openness_coefficient` had no
  branch for it, so an operator deliberately promoting a curated skill into
  identity got the *lowest* openness (0.40 default) — below pasted text.
  Added an explicit `operator_directive → 0.80` branch (most-trusted source).
- **Clock-skew could stall metabolism.** A `last_decay_at` left in the future
  (backward clock jump / NTP correction) suppressed all decay until wall-clock
  caught up. `wall_clock_decay` now re-anchors a future timestamp to now (still
  never over-decays).
- **Shared `life_history.db` lacked WAL/busy_timeout.** The DB is opened
  concurrently by per-session decay ticks, context reads, and ingest writes;
  it now opens with `journal_mode=WAL` + `busy_timeout=5000` so concurrent
  access waits for the lock instead of raising "database is locked".

---

## v0.35.1 — 2026-06-11

### Round-7 re-review: complete the plan-step gate across ALL runners

A second neutral re-review (with a dedicated adversary) found the v0.35.0
plan-step gate fix was **incomplete**: it covered the heuristic tool loop but
not the two model-native orchestrators, which call `execute_plan` on their
own continuation paths. The adversary proved the bypass live — a write tool
executed on plan continuation under both `assisted` and `off` autonomy.

### Security

- **Plan-step laundering still reachable via the native and LangGraph
  runners (critical).** `openrook_tools/native_orchestrator.py` (the *default*
  production path when an OpenAI-compatible backend is configured) and
  `openrook_tools/langgraph_orchestrator.py` both called `execute_plan` on the
  "continue" branch without the `step_gate`, so a plan whose first step was
  read-only let a later WRITE/DESTRUCTIVE step run unchecked on continuation.
  Both now build and pass `_build_step_gate(...)`, threading
  `trust`/`agency_decision`/`autonomy_level` through. Verified: the exact
  adversary payload now blocks under `assisted` and `off`.
- **Proactive plan continuation ran at default autonomy.** The proactive
  fallback `run_tool_loop` call in `pipeline/core.py` omitted
  `autonomy_level`, so idle-driven plan continuation defaulted to
  `autonomous` even when the session was `assisted`/`off`. Now passes the
  session's autonomy level.
- **Unknown-tool gating fallback now fails closed.** The new-plan arbiter in
  `core/dual_process/tool_loop.py` treated a tool missing from the registry
  as READ_ONLY for its gating decision; it now falls back to EXTERNAL_ACTION,
  matching the per-step gate.

### Tests

- Continuation-gating regression tests for both the native and LangGraph
  runners (`tests/test_native_orchestrator.py`,
  `tests/test_langgraph_orchestrator.py`): a read-only step cannot launder a
  write step past `assisted` autonomy, and the same plan completes under
  `autonomous`.

---

## v0.35.0 — 2026-06-10

### Round-5 neutral re-review: autonomy-gate and path-traversal fixes

A fresh independent review (five reviewers with no prior context) re-graded
the v0.34.0 tree and found that several dimensions sat below the claimed A−.
This release closes every confirmed finding with regression tests.

### Security

- **Plan-step laundering past the autonomy gate (critical).** The
  deterministic multi-step planner (`core/task_planning.py`) gated an entire
  plan on only its *first* step's risk category, so a read-only leading step
  let a later WRITE/DESTRUCTIVE/EXTERNAL_ACTION step execute without
  arbiter approval (e.g. "list /tmp **and then** delete /tmp/secret.txt" ran
  the delete under assisted autonomy). `execute_plan` now takes a
  `step_gate` callback and authorizes **each** step against its own
  category; `run_tool_loop` wires it through `make_tool_decision` on both the
  new-plan and continuation paths. A blocked step marks the plan BLOCKED and
  halts execution.
- **`self.*` tools bypassed `autonomy = off` (high).** `_self_intent_blocked_reason`
  (`pipeline/core.py`) returned "allowed" for any `self.*` tool *before* the
  off-check, so `self.verify` (web search) and `self.alert_owner` (Telegram)
  fired even with tools turned off. Outward EXTERNAL_ACTION self tools now
  respect `off`; internal self-bookkeeping (private-log WRITE) stays allowed
  as the stage's purpose.
- **Path traversal via `user_id`/`chat_id` (medium).** `user_data_dir`
  (`runtime/config.py`) only stripped `:`, so a `user_id` of `../../tmp/x`
  reaching `/v1/chat` or legacy `/chat` (which, unlike the persona/delete
  endpoints, did not validate the token) created directories outside
  `data_dir`. Fixed at two layers: `user_data_dir` now sanitizes
  `/ \ ..` as a filesystem backstop covering every transport, and the chat
  request models plus the `/debug` endpoint reject path-dangerous
  identifiers with a 4xx.

### Fixed

- **Trust-valence sign disagreement.** `pipeline/core.py`'s `_event_valence`
  defaulted `targets_assistant` to False while `core/memory/digestion.py`
  defaulted it to True, so the same event could move trust in opposite
  directions on the spike vs. digested paths. Both now default True.
- **README eval command.** `--backend openai_compatible` is not a valid
  evals choice (it is `openai_compat`); corrected in README.

### Changed

- **Live eval packs are now tracked.** `reports/live/phase11_codex.json` and
  `life_history_codex.json` were gitignored (`reports/*`), so the live-LLM
  evidence could not be committed. They are now un-ignored and tracked. The
  `dirty_worktree: true` flag in them is truthful while this work is
  uncommitted; a re-run after commit stamps clean provenance. (Live UAT in
  CI and an IP-pinned SSRF transport remain open infrastructure items.)

---

## v0.34.0 — 2026-06-10

### Security hardening, MCP trust controls, and the first live-LLM evidence

Fourth round of the due-diligence-driven hardening. Closes the security
findings from an independent re-review (DNS-blind SSRF, redirect
bypass, asset traversal, secret file permissions), adds operator trust
controls for MCP, makes langgraph optional, and — for the first time —
verifies the product against a real LLM backend: live eval packs
committed under `reports/live/`, and a comprehensive live UAT run that
caught two shipped regressions no unit test could see. Full suite:
2166 unit/integration tests green.

### Added

- **Operator trust controls for MCP tool categorization.** MCP servers
  supply their own tool names/descriptions, and OpenRook's keyword inference
  (`openrook_tools/mcp/adapter.py`) trusts those strings — a misleadingly
  named `get_*` tool with side effects landed in READ_ONLY and skipped
  the confirmation gate. Two new runtime config fields close this:
  `mcp_tool_categories` (map of tool name — exact or fnmatch pattern,
  matched against the namespaced `mcp.<server>.<tool>` name and the
  bare name — to `read_only`/`write`/`destructive`/`external_action`,
  applied **before** keyword inference; invalid values fail at config
  load and return 400 from `/config`) and `mcp_strict_categories`
  (when true, keyword inference is disabled and every unpinned MCP
  tool is `external_action`, confirmation-gated under assisted
  autonomy; default false preserves current behavior). Both round-trip
  through YAML and `update_config` (omitted fields are preserved) and
  thread through `MCPAdapter` / `register_mcp_tools` kwargs. SECURITY.md
  and DEPLOYMENT_AND_ADMIN.md document the trust model.

- **Dynamic completeness guard for `POST /config`.**
  `update_config` reconstructs `RuntimeConfig` field-by-field, so a new
  config field that is not wired through the handler is silently reset
  to its default on every save. A new regression test
  (`tests/test_interface.py::TestConfigEndpoint::test_update_config_preserves_every_runtime_config_field`)
  iterates the live `dataclasses.fields(RuntimeConfig)`, gives every
  field a distinctive non-default value, posts an empty update, and
  asserts every field survives — automatically covering fields added in
  the future.

### Changed

- **CSP no longer allows inline scripts.** All served HTML loads only
  external ES modules — no inline `<script>` blocks or `on*=` handlers
  exist — so `'unsafe-inline'` was dropped from `script-src` in
  `interface/api.py` (`style-src` keeps it; the UI sets inline style
  custom properties). Regression tests in
  `tests/test_admin_console_static.py` assert the header and that no
  served page would be broken by it.
- **Admin status sink sanitized.** `interface/static/admin-overlay.js`
  passed status strings to `innerHTML` unescaped; the sink now runs
  DOMPurify with the shared `PURIFY_CONFIG` (one caller passes trusted
  note markup, so `textContent` was not an option).
- **`/v1` no longer reaches into private attributes.**
  `interface/v1.py` uses the public `UserSession.queue_depth` and
  `CognitivePipeline.tool_executor` accessors instead of
  `session._queue.qsize()` and `pipeline._tool_executor`.
- **`langgraph` is now an optional extra.** `langgraph` and
  `langchain-openai` moved from required dependencies to
  `pip install openrook[langgraph]` (the `dev` extra includes it so
  test environments are unchanged). `openrook_tools/langgraph_orchestrator.py`
  is not imported by any production code path — only tests — and now
  imports langgraph lazily: the module imports cleanly without the
  extra, and constructing `LangGraphToolRunner` raises a clear
  ImportError with install guidance when it is absent.

### Security

- **DNS-blind SSRF closed in `validate_http_url`.** The guard previously
  blocked only *literal* private/loopback/link-local IPs — any hostname
  (e.g. `attacker.example` resolving to `169.254.169.254`) passed
  unchecked. `runtime/security.py` now resolves non-literal hostnames
  via `socket.getaddrinfo` (A + AAAA) and rejects the URL if **any**
  resolved address is loopback/link-local/private/multicast/reserved/
  unspecified. DNS failure rejects (an unresolvable target cannot be
  validated). Opt-ins are unchanged: `allow_loopback` still permits
  loopback targets (including resolved ones) and `localhost` short-
  circuits without DNS, so local LLM backends (ollama) keep working
  offline; the `allow_private_env` trust opt-in permits every category
  and therefore skips resolution. Known limitation documented in the
  docstring: validate-then-fetch retains a TOCTOU/DNS-rebinding window
  (resolution at check time vs connect time); full IP pinning needs a
  custom transport adapter, which requests does not make easy.
- **Web fetch redirects are now validated hop-by-hop.**
  `RequestsWebProvider` followed redirects automatically with only the
  initial URL validated, so a public URL could 302 into loopback or
  cloud-metadata space. `fetch()` (and `search()`) now request with
  `allow_redirects=False` and follow redirects manually: each hop's
  target (Location resolved against the current URL) is re-validated
  with `validate_http_url` before being requested, capped at 5 hops,
  with the 2 MB streaming cap and timeout applied on every hop.
- **Browser tool gained an SSRF guard at the tool boundary.**
  `openrook_tools/builtin/browser.py` had no URL validation (the default
  provider is a no-op); `browser.open_url`, `browser.get_page_text`,
  and `browser.screenshot` now run `validate_http_url` before
  delegating, so any real automation provider plugged in later inherits
  the guard. Shares the `OPENROOK_ALLOW_PRIVATE_WEB_FETCH` opt-in.
- **Shell allowlist also rejects `${`.** Env-var expansion can smuggle
  content into arguments even without command substitution; `${` joins
  the rejected metacharacter set alongside backticks and `$(`.
- Tests are DNS-independent: `tests/conftest.py` stubs hostname
  resolution to a public address suite-wide, and
  `tests/test_url_security.py` exercises the resolution policy with
  crafted `getaddrinfo` answers (loopback/private/link-local/IPv6/
  mixed records, DNS failure, opt-ins, backend constructor callers).
- **Path traversal closed in `GET /assets/*.svg`.** The brand-asset
  route joined the caller path onto `docs/diagrams` with `normpath`
  and no containment check, so `/assets/../../<file>.svg` could read
  `.svg` files outside the diagrams directory. The handler now applies
  the same realpath-containment check as the static-asset sibling.
  Regression tests cover traversal, encoded traversal, and the
  legitimate path.
- **`runtime_config.yaml` is written owner-only (0600).** The file can
  hold `api_key`, `llm_api_key`, and `telegram_token`; `write_yaml`
  previously created it with the default umask (typically
  world-readable). New files are created 0600 and pre-existing files
  are tightened on every save.
- **Tool error text is secret-redacted.** `ToolExecutor` normalizes
  handler exceptions into the tool trace; a credential embedded in an
  exception message (e.g. an auth error echoing a key) previously
  surfaced raw. The runtime now wires the config's secret values into
  the executor, which scrubs them from error text before it can reach
  traces or the UI.

### Fixed

- **Settings workspace was dead in v0.30.9 — caught by live UAT.** The
  v0.30.9 bfcache/refocus patch declared a second
  `refreshStatusOnly()` in the same module scope of
  `interface/static/admin.js` — a module-scope SyntaxError that killed
  the entire settings workspace JS (all buttons hidden, no handlers).
  It shipped because the last live UAT run predated v0.30.9 and the
  then-CI gate executed zero test bodies. The duplicate is renamed
  `refreshStatusBestEffort` (its semantics — never throws, skips the
  persona reload — were intentionally different). Guarded forever by a
  new parse-check suite (`tests/test_static_js_syntax.py`) that runs
  `node --check` over every bundled UI module in plain CI — a
  module-scope SyntaxError can no longer ship silently.
- **`python -m interface.api` crashed at startup — caught by live
  UAT.** The v0.32.0 api.py split imports route modules at the bottom
  of the file; run as `__main__` (the UAT server launch path), the
  module was not registered as `interface.api`, so the route modules'
  `from interface import api` re-executed the file and hit a circular
  import. The module now aliases itself into
  `sys.modules["interface.api"]` before the bottom imports. Covered by
  a subprocess regression test in `tests/test_openrook_web_launcher.py`.

- **Self-intent no longer bypasses the autonomy gate — caught by live
  UAT.** The self-intent stage executed any registered tool with no
  decision layer; a live run showed `fs.write_file` executing under
  assisted autonomy through it. Non-`self.*` tools proposed by
  self-intent now obey the same category rule as user-driven intents
  (READ_ONLY/COGNITIVE execute; WRITE/DESTRUCTIVE/EXTERNAL_ACTION are
  blocked below `autonomous`, with the block recorded in the tool
  trace). `self.*` actions — OpenRook's own state, the point of the stage —
  remain ungated. Unit tests cover blocked-write, allowed-self, and
  allowed-read-only under assisted autonomy.
- **`cors_origins` from `--config` were silently ignored — caught by
  live UAT.** The CORS middleware captured origins at module import,
  before `main()` parsed `--config`, so only a config file in the
  process CWD ever took effect. `main()` now re-applies the configured
  origins to the middleware before the app starts serving. Verified
  end-to-end (allowed origin echoed, other origins refused).
- **UAT client timeouts raised for live backends.** Chat turns that
  stack digestion + belief revision + self-check against a slow CLI
  backend can exceed the old 30s read timeout; the UAT fixture now
  allows 120s for POSTs and 60s for GETs.
- **First-run wizard UAT updated for the consent gate.** The privacy
  consent checkbox added 2026-05-11 disables "Get Started" until
  ticked, but the wizard test was never updated — it had been failing
  on every live run since. The test now checks the consent box first.

### Live evidence

- **Live behavioral eval artifacts committed.** `reports/live/`
  now holds `phase11_codex.json` (relationship memory, 6/6 scenarios)
  and `life_history_codex.json` (Phase 13 life history, 11/11
  scenarios), both run against the real Codex CLI backend with full
  provenance (git SHA, dirty-worktree flag, config fingerprints) —
  the first non-mock eval evidence in the repository.
- **Comprehensive live UAT exercised against Codex CLI** as part of
  this release's verification; it caught the two shipped regressions
  above that 2,100+ unit tests could not see.

---

## v0.33.0 — 2026-06-10

### Core & interface structure — declarative routing fallback, pipeline package, shell allowlist

Third round of the due-diligence-driven hardening (after v0.31.0 core
and v0.32.0 interface/tools). Closes the remaining structural findings:
the regex intent fallback is declarative and coverage-tested, `pipeline`
is a package, the admin router is fully decomposed, and shell gains an
opt-in command allowlist with workspace-scoped cwd. Full suite: 2073
unit/integration tests green.

### Added

- **Opt-in shell command allowlist.** New
  `shell_command_allowlist: []` runtime config. When non-empty,
  `shell.run_command` shlex-splits the command, requires the first
  token to exactly match an allowlist entry, and rejects
  shell-chaining metacharacters (`;`, `|`, `&`, backticks, `$(`,
  redirection, newlines) with a clean policy-naming tool error.
  Empty list (default) = today's unrestricted behavior. Round-trips
  through YAML and `/admin/config` (a save without the field preserves
  the YAML value — covered by regression tests).
- **Shell `cwd` defaults to the tools workspace.** When the tool call
  omits `cwd`, commands run in `resolved_tools_workspace` (created on
  demand) instead of the server process cwd. An explicit `cwd` is
  honored as before; a nonexistent one now returns a clean tool error
  instead of a raw `OSError`. SECURITY.md documents the full layered
  model: two opt-in flags → autonomy confirmation gate → 600s timeout
  cap → optional allowlist + workspace cwd — and states plainly that
  an empty allowlist at high autonomy is full RCE by design.

### Changed

- **`routes_admin.py` decomposed.** The 1,377-line admin router is now
  a 101-line aggregator over `routes_admin_config.py` (status, config,
  codex models, connectivity tests), `routes_admin_identity.py` (soul
  endpoints + parsing helpers), and `routes_admin_runtime.py` (persona,
  diagnostics, runtime reload/restart, session reset, user deletion).
  OpenAPI schema verified byte-identical; the late-binding
  patchability pattern is preserved, so no tests changed.
- **`pipeline.py` is now the `pipeline/` package.** The ~2,500-line root
  module is split along its existing seams with no logic changes:
  `pipeline/core.py` (`CognitivePipeline` with all five stage methods
  together), `pipeline/types.py` (`DebugState`, `PipelineResponse`,
  `_TurnState`), `pipeline/heuristics.py` (regex tables, repair/identity
  detection, tool-routing message builders), and `pipeline/__init__.py`
  re-exporting every previously module-level name — `import pipeline`
  and all `from pipeline import X` call sites (including the
  `_message_for_*` helpers used by tests) work unchanged. Packaging:
  `py-modules` drops `pipeline`; the package ships via
  `packages.find`. `docs/ARCHITECTURE.md` step anchors, the Makefile
  lint target, CONTRIBUTING's path table, and `evals/provenance.py`
  repo-root detection updated to the new layout.
- **Memory modules no longer load config at import time.**
  `core/memory/long_term.py` and `core/memory/digestion.py` read their
  config-driven constants lazily via a `_constants()` /
  `_spike_threshold()` accessor backed by the `get_config()` singleton;
  the historical module-level names (`CONFIDENCE_THRESHOLD`,
  `POSITIVE_DELTA`, `SPIKE_INTENSITY_THRESHOLD`, …) keep working through
  module `__getattr__` and now honor `reset_config()` instead of
  freezing at first import. No test changes required.

- **Heuristic tool routing is now a declarative rule table.** The ~70
  hand-tuned regexes in `core/dual_process/tool_loop.py` (the fallback
  router used when the backend has no tool-call API) are restructured
  into `INTENT_RULES`: an ordered tuple of 65 frozen `IntentRule`
  dataclasses (`name`, `tool`, `extractor`, `patterns`) matched
  first-hit-wins by one small engine (`match_intent_rule`). Behavior
  preserving — every regex and its precedence is unchanged. Each rule
  has a stable name, and a new coverage test
  (`tests/test_intent_rules.py`) asserts every rule is reachable by a
  canonical example utterance, catching dead or shadowed rules.
- **Follow-up tool-routing patches moved out of `pipeline.py`.** The
  QA-grown "now check again"/"run it" context-rewriting regexes now
  live next to the intent rules as `FOLLOWUP_REWRITE_RULES` +
  `attach_followup_context()` in `tool_loop.py`; the pipeline
  delegates. Two-tier routing (native model tool-calls primary,
  heuristic table fallback) is now documented in ARCHITECTURE.md.

### CI

- **The vacuous mock-UAT job is gone.** `uat.yml`'s "Browser/Admin UAT
  (mock)" job ran the launcher without `--live`, so all 67 UAT tests
  skipped and the job passed green having executed nothing (while
  installing a browser it never used). Replaced with an honest
  "UAT collection + server boot smoke" gate: the suite must collect
  cleanly (≥60 tests), and a fresh `openrook-web` install must boot,
  self-bootstrap its config, and serve `/v1/health` and the setup
  wizard. README and docs/UAT.md now describe exactly what the gate
  does and does not verify; the live job remains the only CI path
  that runs UAT bodies.

### Tests

- 93 new tests: 68 intent-rule coverage tests (one canonical utterance
  per rule, table invariants, dead-rule detection), 22 shell
  allowlist/cwd tests, and 3 runtime-config round-trip tests for
  `shell_command_allowlist`.

---

## v0.32.0 — 2026-06-10

### Interface & tool-layer hardening — api.py split, unified auth, vendored UI libs

Companion to the v0.31.0 core hardening, same due-diligence review.
The legacy/admin API surface is restructured and the tool layer closes
its remaining gating gaps. Route table and OpenAPI schema are
byte-identical to before the split. Full suite: 1980 unit/integration
tests green.

### Changed

- **`interface/api.py` split into focused route modules.** The
  3,340-line monolith is now a 1,371-line assembly module (app
  creation, lifecycle, auth wiring, `/chat`, `/ws`, UI serving) plus
  `routes_admin.py` (config/status/identity/telegram/runtime),
  `routes_life.py` (`/admin/life/*` + constitution),
  `routes_skills.py`, and `routes_backup.py` — mirroring how `/v1`
  was already factored. `interface.api` keeps re-exporting every
  previously public name, and moved handlers resolve patchable
  helpers late through the module object, so external code and test
  monkeypatching are unaffected.
- **One bearer-auth implementation.** New `interface/auth.py`
  (`verify_bearer` + `build_require_bearer`) replaces the duplicated
  near-identical logic in `api.py` and `v1.py`. Semantics preserved:
  opt-in (no `api_key` = open), constant-time compare, per-request
  config re-read, same 401 details and `WWW-Authenticate` header.
- **Web UI libraries vendored.** `marked@12.0.2` and
  `dompurify@3.1.6` now ship in `interface/static/lib/` instead of
  loading from `cdn.jsdelivr.net`; `https://cdn.jsdelivr.net` is
  removed from the CSP `script-src`. The UI works offline and pulls
  no third-party script at runtime.
- **MCP category inference is risk-ordered.** `infer_category` now
  checks keyword sets from most to least risky (DESTRUCTIVE → WRITE →
  EXTERNAL_ACTION → READ_ONLY), so a mixed-verb tool name like
  `getOrDeleteRecords` is classified DESTRUCTIVE instead of matching
  "get" first and bypassing the WRITE/DESTRUCTIVE confirmation gate.
  Unknown names still default to EXTERNAL_ACTION.
- **Shell timeout is validated and capped.** `shell.run_command`
  coerces `timeout_seconds` to a number (non-numeric → clean tool
  error), falls back to the 30s default for non-positive/NaN values,
  and clamps everything at a 600s hard maximum before reaching
  `subprocess.run`.

### Fixed

- **Error redaction is consistent.** `chat()` no longer returns raw
  exception text in 500 bodies; it and the remaining unredacted sites
  (`/v1/chat` 503, soul-draft 502s) route through the shared
  redaction helper (`interface/errors.py`). Full exceptions are still
  logged server-side.
- **WebSocket closes cleanly on malformed frames.** A non-JSON (or
  non-object) first frame or loop frame now closes with policy
  violation (1008) instead of raising an unhandled
  `JSONDecodeError`. Size cap (1009) and existing close codes
  unchanged.
- **Filesystem write cap.** `fs.write_file` rejects content larger
  than 1 MB (mirrors the existing 1 MB read cap) with a clean tool
  error instead of writing unbounded data.
- **Sandbox refusal no longer advertises escaping.** The
  out-of-workspace error names the workspace root but no longer
  suggests setting `tools_workspace: /` for full host access.
- **Zero-arg `create_tool_executor()` is sandboxed.** The legacy
  no-config path (tests/dev wiring only; every production call site
  passes a `RuntimeConfig`) now scopes filesystem tools to the current
  working directory. Unsandboxed handlers require an explicit opt-in
  (`filesystem.HANDLERS` import or `create_handlers(workspace=None)`).

### Tests

- 10 new tool-layer tests: risk-ordered MCP category precedence (name
  and description), shell timeout validation/clamping/default
  fallback, oversized `fs.write_file` rejection, sandbox refusal
  wording, relative-path resolution, and zero-arg executor cwd
  sandboxing. `search_messages` now expects EXTERNAL_ACTION ("message"
  outranks "search" under risk-first ordering).
- No interface tests changed for the split — all 126 existing test
  references into `interface.api` work unmodified.

---

## v0.31.0 — 2026-06-10

### Core hardening — persistence atomicity, semantic belief revision, pipeline decomposition

Driven by an external-style due-diligence review of the cognitive core.
No new features; every change is correctness, semantics-depth, or
structure in `runtime/life_history.py`, `pipeline.py`, and the
emotional/tool layers. Full suite: 1970 unit/integration tests green.

### Fixed

- **Life History ingest is now atomic.** `_ingest_text` applies the
  whole evolution batch (experience row, belief/drive/trait/future
  mutations, theme reinforcement, open questions) inside a single
  transaction with rollback on failure. Previously each `_apply_*`
  helper committed individually, so a crash mid-batch left partially
  applied identity state. New regression test simulates a mid-batch
  failure and asserts zero persisted rows across all seven tables.
- **Metabolism decay no longer clobbers belief recency.** `decay_step`
  used to rewrite `updated_at` on every belief every tick, making all
  beliefs look equally fresh to the `list_beliefs`/`prompt_context`
  recency ordering. Decay now stamps a new additive-migrated
  `last_decayed_at` column and leaves `updated_at` untouched. Decay
  math (30-day half-life, 0.2 revocation floor) is unchanged.

### Changed

- **Belief revision is LLM-backed, heuristic only as fallback.**
  `revise_beliefs_against_evidence` now prefilters plausibly related
  beliefs by token overlap (cap 10) and, when an LLM is available,
  makes one batched strict-JSON call classifying each belief as
  contradicts / supports / unrelated. Contradictions (verdict
  confidence ≥ 0.6) apply the existing 0.7 multiplier and emit a
  contradiction open question; supports reinforce confidence by up to
  +0.05 (clamped at 1.0). Without an LLM — or on a malformed response —
  a negation-window heuristic (negation token within ±6 tokens of a
  belief-key token) replaces the old global-substring check, so a
  stray "not" thousands of characters away no longer revises beliefs.
- **Heuristic digest no longer fabricates identity state by default.**
  When the LLM digest fails, the experience event is still recorded
  but keyword-derived belief/drive mutations are skipped; an
  `undigested_experience` open question asks the operator to re-ingest
  when a model is available. The old behavior remains available via
  the explicit `LifeHistoryStore(..., allow_heuristic_digest=True)`
  opt-in.
- **`pipeline.process()` decomposed.** The single ~750-line method is
  now a 41-line orchestrator over five stage methods matching the
  documented turn flow (pre-pass → deliberation → generation →
  self-check → post-processing), with per-turn state carried in a
  `_TurnState` dataclass. `PipelineContext` is built in exactly one
  place (correction retry uses `dataclasses.replace`). Behavior,
  debug-trace shape, timing keys, and memory-write ordering are
  unchanged.
- **`ToolExecutor` has a public API.** `registry`, `tool_runner` /
  `set_tool_runner`, `self_action_context` / `set_self_action_context`,
  and `owned_resources` / `own_resource` replace the private-attribute
  reach-through previously scattered across `pipeline.py`, the tool
  loop, task planning, both orchestrators, `runtime/tools.py`,
  `interface/v1.py`, and the eval runner.
- **Hot conversation transcript bounded.** `_conversation_history` is
  trimmed to the newest 400 entries (~200 turns); every reader uses a
  far smaller recent window, so observable behavior is unchanged while
  long-lived sessions stop growing without bound.
- **Emotional engine constants are a frozen dataclass.**
  `_load_constants()` returns `EngineConstants` instead of a
  positional 10-tuple; module-level constant aliases are preserved.
- **Resolved unresolved-items are pruned.** The emotional engine keeps
  a bounded tail of the 20 most recently resolved items instead of
  retaining every resolved item for the engine's lifetime.

### Removed

- `apply_context_shift` legacy wrapper (zero callers) and the
  unreachable `demand_repair` entry in `affect.severity_rank`.
- Runtime `assert` in spike-memory insertion replaced with an explicit
  `RuntimeError` so the invariant survives `python -O`.

### Tests

- 11 new tests: ingest atomicity, decay recency ordering and
  `last_decayed_at` stamping, LLM revision verdicts (contradict /
  support with cap / unrelated / low-confidence / malformed-JSON
  fallback), negation-window positive and negative cases, and both
  heuristic-digest modes.
- Updated expectations where behavior intentionally changed: heuristic
  digest tests now opt in explicitly; learning-intake and admin-life
  API tests inject a deterministic fake digest LLM.

---

## v0.30.9 — 2026-05-17

### UI fixes

- **Setup-incomplete banner cleared on bfcache and tab refocus.**
  After completing the wizard at `/`, returning to `/settings` via the
  browser back button would restore the page from bfcache without
  re-running JS, leaving the v0.30.8 setup banner stuck in its stale
  state. The settings page now listens for `pageshow` with
  `event.persisted` and reloads everything from the server, and also
  listens for `visibilitychange → visible` and refreshes the
  `/admin/status` payload so the banner reflects wizard completion
  done in another tab.
- **Wizard finish errors surface on the summary step.** If
  `wizardFinish` (the "Start chatting" button on step 6) fails to mark
  setup complete — e.g., because the `/admin/config` POST returns a
  validation error — the error now renders inline on the summary
  step in `wiz-finish-result`, not just on the LLM step's slot which
  is invisible while the operator is on step 6. The wizard does not
  close on failure, so the operator can retry.

UI only — no Python or test changes.

---

## v0.30.8 — 2026-05-17

### UI

- **Setup-incomplete banner on `/settings`.** If an operator navigates
  directly to `/settings#overview` (or any settings hash route) before
  finishing the first-run wizard at `/`, the overview page now shows
  a non-blocking warning banner pointing back at the wizard. Reads
  `status.setup.completed` from `/admin/status`; banner hides once
  setup is marked complete. No behavior change — settings remains
  fully usable for operators who prefer manual configuration.

No code or test changes outside the bundled UI.

---

## v0.30.7 — 2026-05-17

### Breaking: bearer auth is now opt-in, not auto-enforced

Reverts the v0.30.3 "non-loopback bind guard" and the v0.30.5 auto-key
generation. On a personal install, `openrook-web --host 0.0.0.0` again
opens the browser setup wizard at `/` exactly as it did before
v0.30.3 — no token required, no auto-generated key, no
`--allow-unauthenticated-bind` flag to remember.

The v0.30.3 → v0.30.6 chain was overreach for a tool that's
overwhelmingly used as a personal local server. It blocked the
first-run setup wizard on a fresh install and forced normal users
to read a terminal banner to find an auto-generated bearer token
just to access their own machine. Aligning with the local-LLM
convention (Ollama, LM Studio, Jupyter) — open by default, auth is
operator opt-in — restores the previous UX without taking anything
real off the table for operators who do need bearer auth.

### Changed

- **`openrook-web` binds wherever you ask it to.** No `api_key` is ever
  invented, refused, or auto-generated. The setup wizard at `/` is
  reachable on first run on any host.
- **Non-loopback bind without `api_key` set** prints a one-screen
  warning to stderr explaining that the surface is reachable from the
  network, then binds. The operator can ignore it (single-user
  tailnet, trusted home network) or stop the server and set `api_key`
  in `runtime_config.yaml`.
- **`--allow-unauthenticated-bind` flag removed.** It was the override
  for a guard that no longer exists.
- **Browser token-dialog auto-open removed.** The dialog only opens
  reactively on a real `401` from a protected endpoint — i.e., only
  when the operator deliberately set `api_key` in the config.
- **Dialog copy on `/admin` and `/persona` rewritten** to describe the
  new reality: "this server has `api_key` set, paste it here."
- **Chat-page `window.prompt` on init removed.** Chat only prompts
  reactively on a `/chat` 401, the same way.

### Kept from v0.30.5/v0.30.6

- First-run config bootstrap: missing `runtime_config.yaml` is
  auto-created with safe defaults on `openrook-web` startup, so a clean
  `pip install` → `openrook-web` flow Just Works.
- Launcher test-isolation fix (`RUNTIME_CONFIG_PATH` and
  `$OPENROOK_RUNTIME_CONFIG` restored per-test).
- The opt-in auth surface itself — `api_key` in
  `runtime_config.yaml`, bearer-token check on protected endpoints,
  `/admin → API Token` button — is unchanged. Operators who do want
  bearer auth set it themselves.

### Tests

- Launcher suite restructured to test the new behavior:
  `TestLoopbackBinds` (binds silently), `TestNonLoopbackBinds`
  (binds with warning when no `api_key`, silently when set),
  `TestFirstRunBootstrap` (auto-creates config on both bind types).
- `test_main_honors_host_and_port_flags` no longer needs
  `--allow-unauthenticated-bind`.

---

## v0.30.6 — 2026-05-17

### First-run UX (continued)

`v0.30.5` made `openrook-web` auto-generate a bearer token on first
non-loopback bind, but the bundled UI still left operators staring
at a silent 401. This release closes that:

- **Token dialog auto-opens on first page load** for `/admin` and the
  persona dashboard when `/v1/ready` reports `auth_enabled: true` and
  this browser session has no stored token. No more "click → 401 →
  modal appears with no context" race.
- **Token dialog copy rewritten** with a concrete first-run hint
  pointing operators at the `openrook-web` stderr banner:
  ```
  Generated api_key for non-loopback bind (0.0.0.0):
    <your-token>
  ```
  Same wording on admin and persona pages so the cue is consistent.
- **Chat page (`/`) prompts for the token via `window.prompt`** on
  page load if auth is enabled and no token is stored, and again on a
  `/chat` 401 (with a "current token was rejected" hint when one was
  already set). The chat shell is otherwise minimal and does not have
  its own `<dialog>` overlay.

### Bug fix

- **Test isolation.** The `openrook-web` launcher tests now restore
  `RUNTIME_CONFIG_PATH` and `$OPENROOK_RUNTIME_CONFIG` after each test, so
  running the launcher suite first no longer leaks a tmp config path
  with an auto-generated `api_key` into later test modules (which
  showed up as a spurious 401 in
  `test_tools_disabled_still_lists_internal_skill_registry`).

---

## v0.30.5 — 2026-05-17

### First-run UX

- **`openrook-web` is now self-bootstrapping on a clean install.** If
  `runtime_config.yaml` does not exist, the launcher creates one with
  safe defaults (mock LLM backend, tools off, shell off, no Telegram)
  and creates the `data_dir` before binding. A fresh `pip install
  openrook` followed by `openrook-web --host 0.0.0.0 --port 8000` now
  works end-to-end without a separate `openrook-setup` step.
- **Non-loopback bind with empty `api_key` auto-generates a strong
  token** instead of refusing. The launcher writes a
  `secrets.token_urlsafe(32)` value to the config and prints it once
  on startup so the operator can copy it. The v0.30.3 safety
  guarantee is preserved — non-loopback binds still cannot run
  unauthenticated. Loopback binds skip key generation, since they
  are not reachable from off-host. `--allow-unauthenticated-bind`
  still disables key generation for setups behind an external auth
  layer (reverse proxy, VPN, Tailscale).

### Tests

- Launcher test suite restructured into `TestLoopbackBinds`,
  `TestNonLoopbackAutoApiKey`, and `TestFirstRunBootstrap` — 10
  cases total, covering loopback aliases, auto-key persistence,
  existing-key preservation, override-flag bypass, and first-run
  config bootstrap (both loopback and non-loopback paths).
- Total non-UAT suite: **1972 tests** (was 1962) — the launcher
  refactor added 3 new cases for the bootstrap and auto-key paths.

### Documentation

- README, `docs/DEPLOYMENT_AND_ADMIN.md`, and `SECURITY.md` updated
  to describe auto-bootstrap and auto-key behavior. The hardening
  checklist no longer says "refuse"; it now describes the
  generate-or-set-or-waive choice explicitly.

---

## v0.30.4 — 2026-05-17

### Documentation

- **Public-bind text aligned with v0.30.3 guard.** README and
  `docs/DEPLOYMENT_AND_ADMIN.md` no longer say "No API token is
  required by default" next to a `--host 0.0.0.0` example. Both now
  state that `openrook-web` refuses non-loopback binds with an empty
  `api_key` and that `--allow-unauthenticated-bind` is only for
  setups behind an external auth layer.
- **Production hardening checklist** in
  `docs/DEPLOYMENT_AND_ADMIN.md` rewrites item 1 to require either
  `api_key` or external auth before non-loopback bind, rather than
  suggesting `api_key` may stay empty when binding beyond localhost.
- **`docs/UAT.md` file count** corrected from "nine files" to
  "eleven files" — the coverage matrix already listed all eleven.
- **`docs/research/PAPER_DRAFT.md`** carries an explicit stale-draft
  banner pointing reviewers at README / OVERVIEW / ARCHITECTURE /
  SECURITY / PRIVACY / DEPLOYMENT_AND_ADMIN as the current product
  truth. The draft predates Life History, constitution, drives,
  skills, the self-evolution model, and the `openrook-web` bind guard.

No code or test changes. v0.30.4 is doc-only on top of v0.30.3.

---

## v0.30.3 — 2026-05-16

### Security
- **`openrook-web` startup guard.** The launcher now refuses to bind a
  non-loopback interface (anything other than `127.0.0.1` /
  `localhost` / `::1`) when `api_key` is empty in the runtime config.
  Exits with code 2 and a clear error pointing at the config file.
  Operators with an external auth layer (reverse proxy, VPN,
  Tailscale) can override with `--allow-unauthenticated-bind`. Closes
  the prior gap where `openrook-web --host 0.0.0.0` would happily bind an
  unauthenticated server. 7 new regression tests.

### Changed
- **Test count metadata aligned to 1962** (was 1953) across README,
  `docs/UAT.md`, and `docs/DEPLOYMENT_AND_ADMIN.md`. Drift caused by
  the new path-traversal and launcher-guard regression tests landing
  in v0.30.2 / v0.30.3.

---

## v0.30.2 — 2026-05-16

### Security

- **`self.note` path traversal closed.** The `topic` argument now
  rejects absolute paths, `.` / `..` segments, and any value that
  resolves outside the notes directory under `data/self/notes/`.
  Forward-slash subdirectory creation (the originally intended feature)
  is preserved. 8 new parameterized regression tests cover the
  rejected shapes.
- **Native tool-controller "install-and-retry" directive now gated on
  `autonomy_level: high_risk`.** Under `assisted` (default) and
  `autonomous`, the system prompt explicitly tells the model to report
  dependency failures honestly rather than running `pip` / `conda` /
  `apt` on the host. The aggressive directive is preserved verbatim
  for `high_risk` operators. One new prompt-assembly regression test.
- **Hostname removed from eval provenance.** `evals.provenance` now
  reads `OPENROOK_EVAL_HOST` from the environment and defaults to `"local"`
  instead of `socket.gethostname()`, eliminating a developer-hostname
  leak from every committed ablation summary.

### Changed

- **Eval evidence.** All four committed ablation summaries refreshed
  on a clean worktree with the sanitized provenance: `summary.json`
  (phase11) 6/6, `relationship_phase12_summary.json` 7/7,
  `life_history_summary.json` 6/6, `semantic_memory_summary.json`
  6/6. The `baseline_prompt_only` expected-failures table now
  includes `semantic_no_semantic_memory_expected_failure`, which
  removes the lone unexpected_failure that had remained in the
  semantic-memory artifact.
- **Doc test counts** aligned across `docs/UAT.md`,
  `docs/STUDY_GUIDE.md`, and `docs/DEPLOYMENT_AND_ADMIN.md` to the
  live numbers (1953 non-UAT / 67 UAT, previously 1830 / 64).
- **Self-intent framing** in `config/prompts/self_intent.md` and the
  `parse_self_intents` docstring now describe the policy boundary as
  living in the tool layer (`tools_enabled` /
  `shell_tool_enabled` / `tools_workspace`) rather than as
  "nothing filters or vetoes your picks." Behavior unchanged.
- **README "Current Status"** clarifies that CI runs the non-UAT
  suite plus a mock-backed UAT gate, while the live 67-test UAT
  suite is operator-run via `make uat-comprehensive` against a real
  backend.
- **SECURITY.md** explains the `tools_enabled: false` posture more
  precisely: internal skill-registry tools are wired even when
  external tools are off; filesystem / browser / web / calendar /
  shell remain gated.
- **CITATION.cff** abstract updated to reflect the current multi-layer
  memory model and engineering scope (was still describing a "dual
  memory system" of short-term and long-term).

### Personal-trace scrub

- Renamed `paco` to `alice` in 6 test files and the `self_intent.md`
  example payload — caught by a final personal-trace sweep after the
  earlier v0.30.1 scrub.

---

## v0.30.1 — 2026-05-16

### Changed — scrub personal traces from non-identity files
- UI placeholders no longer carry a real person's name. The First Experience
  wizard, admin Life Participants, and admin Life Upload Participants inputs
  now show `You, OpenRook` instead of the previous owner's name.
- Admin skill-import placeholder no longer hardcodes a real `/home/<user>/...`
  path; shows `/path/to/skills/example` instead.
- Eval prompts in `evals/emotional_quality.py` use `the user` instead of a
  real name in the Jarvis identity/relational-stance text.
- Test fixtures in `test_admin_life_api.py`, `test_life_history.py`, and
  `test_interface.py` use generic participant/owner names.
- Test fixtures in `test_interface_v1.py` use a placeholder Telegram chat ID
  (`123456789`) instead of a real one.
- Internal design doc `AGENTIC_TOOLS_DESIGN.md` strips the absolute
  `/home/<user>/projects/openrook/` prefix from code references.

Author/repo identity in `pyproject.toml`, `SECURITY.md`, README/CONTRIBUTING
install commands, and git commit history are intentionally untouched.

---

## v0.30.0 — 2026-05-13

### Added — experimental self-action layer (off by default)
- **Safety posture first.** This layer only activates when a tool
  executor is attached to the pipeline, which itself requires
  `tools_enabled: true` in config (default `false`). `shell_tool_enabled`
  remains a separate opt-in. Filesystem writes stay confined to
  `tools_workspace` via the same sandbox every other tool path uses.
  Tools are off by default; turning them on is an explicit operator
  decision.
- **New cognitive stage `Step 12e: SELF-INTENT`** runs between the
  user-driven tool loop and the defense stage when tools are enabled.
  One LLM call per turn asks OpenRook "what do you want to *do* before
  replying?" and returns a JSON array of tool calls. The proposer sees
  the **full live executor catalog** — every registered tool, with its
  description and arg schema — and selects from it. The intent layer
  itself adds no allow-list, no per-turn cap, and no path filter on top
  of what the tools' own sandboxes enforce — the policy lives in the
  tool layer, not in the proposer, so operators control the blast
  radius via the same `tools_enabled` / `shell_tool_enabled` /
  `tools_workspace` switches that govern user-driven tool calls.
  Executed actions become real entries in `tool_trace.executed_results`
  so the grounding verifier sees them and the generator can reference
  them honestly via a new `{self_intents}` prompt section.

- **Five new `self.*` tools** are added as useful primitives (they are
  *one* option, not the only options — the proposer can also pick `fs.*`,
  `shell.*`, `web.*`, etc.):
  - `self.snapshot_state(reason)` — modulator + recent-turns snapshot
    under `data/self/snapshots/<ts>.json`.
  - `self.log_event(kind, detail, intensity)` — JSONL event line at
    `data/self/events.jsonl`.
  - `self.note(topic, text)` — durable markdown at `data/self/notes/<topic>.md`.
    Topic is honored as-is (no sanitization); slashes create subdirs.
  - `self.verify(claim)` — delegates to `web.search` and records the claim.
  - `self.alert_owner(reason, detail)` — Telegram-send to a configured
    `owner_chat_id`. Fails cleanly if owner/token are missing; otherwise
    sends regardless of who's currently chatting.

- **Config:** new `owner_chat_id` (default empty). The stage runs
  whenever a `tool_executor` is attached, which only happens when
  `tools_enabled: true` (off by default). `PipelineFeatures.self_intent`
  flag retained for ablation runs.

- **New module `core/self_intent.py`** — parser + proposer. Parser drops
  only malformed entries (non-dict items, missing `tool_name`, non-dict
  arguments) as a correctness measure. Backend exceptions yield `[]`.
  Unknown tool names are forwarded to the executor, which rejects them
  with a structured failure result.

- **New prompt `config/prompts/self_intent.md`** — short framing that
  tells OpenRook the full catalog is in the user turn and to pick from it.
  The catalog itself is the policy boundary: whatever the operator has
  enabled is what's available.

### Why this matters
The cognitive layer could perceive a threat, feel it, and decide a stance —
but the response generator was the only output channel. Defense mechanisms
modified *prose* (rationalize, hedge, deflect) and never *did* anything.
v0.30 closes that gap when an operator chooses to: with tools enabled,
OpenRook can witness, record, note, verify, alert, or write workspace files;
with shell additionally enabled, run shell commands. Defense becomes one
*kind* of action rather than the only output channel. The capability is
inspectable, off by default, and gated by the same switches that govern
user-driven tools.

### Tests
- **`tests/test_self_actions.py` (34 cases).** Each `self.*` tool exercised
  for happy path, missing args, slashes-in-topic creating subdirs, context
  rebind via callable, owner-equal-to-user still sends, telegram-error
  surfacing, 4000-char alert truncation (to stay under Telegram's 4096
  cap).
- **`tests/test_self_intent.py` (15 cases).** Parser forwards any tool
  name the executor knows (including `shell.run_command`,
  `fs.delete_path` — gated by their respective config switches), keeps
  all returned intents, tolerates markdown fences and prose preambles,
  rejects malformed JSON and missing `tool_name`. Proposer renders the
  full enabled-tool catalog (with categories and required-arg markers)
  into the user turn; backend exceptions yield `[]`.
- **`tests/test_self_intent_pipeline.py` (9 cases).** Full pipeline runs:
  the proposer fires once per turn, can write arbitrary files via
  `fs.write_file`, can return 6 actions and all 6 execute, unknown tool
  names are forwarded to the executor and fail with a structured error
  (no silent drop), `self.alert_owner` sends regardless of whether the
  current user IS the owner.
- Updated the four "builtin count" regression assertions from 30 → 35 to
  account for the five `self.*` tools.

Total: 1938 non-UAT tests pass.

---

## v0.29.2 — 2026-05-12

### Fixed
- **Telegram — long responses fail with `HTTP 400 Bad Request`.** Telegram's
  `sendMessage` rejects any `text` over 4096 chars. Asking OpenRook for substantial
  code (e.g., "write me Python code for a Tetris game") produced a single
  response that exceeded the cap, so `TelegramClient.send_message` raised
  `HTTPStatusError` and the user saw "[error] Something went wrong." The
  client now chunks `text` on newline boundaries (≤ 4000 chars each) and posts
  the chunks sequentially. Single overlong lines hard-split at the limit.
  Added 5 unit tests for `_chunk_text` covering short, at-limit, multi-line,
  single-long-line, and large multi-line cases. No protocol or schema change.

---

## v0.29.1 — 2026-05-11

### Fixed
- **Life settings — pasting text fails without title.** `AdminLifeTextRequest.title`
  was `Field(..., min_length=1)`, so leaving the placeholder-only title field blank
  returned a raw Pydantic 422 error. Title is now optional; when blank the backend
  derives a fallback from the first eight words of the pasted text.
- **Life settings — Digest File button fails with no file/path.** Clicking
  "Digest File" without selecting a file or entering a server path silently sent an
  empty `file_path` to the backend (422). The button now opens the browser file
  picker instead; once a file is selected the user clicks the button again to submit.
- **Grounding false-positive on book/essay text containing "update".** Sending long
  text (e.g., operational guidelines with "update confidence", "update beliefs") as a
  chat message triggered `verify_external_lookup_grounding` because the regex
  `_FRESH_EXTERNAL_REQUEST_RE` matched the bare word "update" via `updates?`. Rather
  than patch the regex (which would still misfire on adjacent vocabulary), removed the
  entire input-keyword grounding layer: `verify_external_lookup_grounding`,
  `external_lookup_correction_response`, `_FRESH_EXTERNAL_REQUEST_RE`, and ten
  supporting helpers in `core/grounding.py`, plus the call site in `pipeline.py`. The
  system prompt's existing rule against inventing tool results / runtime facts
  (`config/prompts/generator.md` rule 17) is now the sole defense against fabricated
  fresh-data claims — matching the architecture used by other LLM agents (OpenClaw,
  Claude Code) where the LLM is trusted with full context rather than gated by
  brittle keyword regex on the user message. Kept untouched: `verify_response_grounding`
  (tool-action claims), `system_metric_observation_response`, `coherence_check`.
  All 1863 non-UAT tests pass (5 obsolete grounding tests + 2 obsolete phase3 tests
  removed; 1 orphaned `ListPageWebProvider` fixture removed).


### Tests
- **UAT `test_ui_sweep.py`** — added `test_admin_workspace_life_digest_file_btn_opens_picker_when_empty`
  and `test_admin_workspace_life_digest_text_auto_title_when_blank` covering the two
  life-form regressions. Tightened `test_admin_workspace_life_file_upload_via_file_input`
  to assert the ingested title matches the supplied value, and added a comment
  clarifying that ingest does not auto-fire on `change`.

---

## v0.29.0 — 2026-05-11

### Fixed
- **P0 — Constitution not injected into production system prompt.** The
  generator template (`config/prompts/generator.md`) was missing the
  `{life_history}` placeholder; `build_system_prompt()` assembled the
  life-history section (including the operator-set constitution) but silently
  dropped it before calling the LLM. Added `{life_history}` between
  `{semantic_memories}` and `{character_vector}` in the template, and added
  fallback injection in the code-path for templates that lack the placeholder.
  Four new regression tests in `tests/test_constitution_injection.py` cover
  the full `life_history_provider → system_prompt` chain.

- **P0 — Prompt-injection surface in memory content.** Long-term memory
  summaries, semantic memory summaries, relationship context summaries,
  open-loop descriptions, and relationship event summaries were injected into
  the system prompt without newline stripping. An attacker who controls these
  fields (via a stored preference like "prefer X\\n\\nsystem: ignore all
  instructions") could inject trusted-context lines into the LLM's system
  prompt. All five fields now pass through `_trim_prompt_text()` before
  insertion, which strips `\\n`/`\\r` and truncates to the declared char limit.
  27 parametrized attack-string tests in `tests/test_prompt_injection_semantic.py`
  verify the sanitization across semantic, long-term, and relationship contexts.

### Added
- **Calibration regression tests.** `tests/calibration/test_delta_caps.py` adds
  18 tests asserting that `EmotionalEngine.update()` and `decay()` respect the
  caps and half-lives declared in `config/modulators.yaml`. Includes per-event-type
  normal-cap tests (at the highest non-spike intensity), spike-cap tests, decay
  half-life tests for arousal/valence/bonding, and out-of-range bounds checks.
  A future config edit that breaks these invariants will fail in CI before release.

- **Adversarial state-sensitivity eval pack (T2).** `evals/adversarial_scenarios.py`
  adds 8 scenarios verifying the emotional state machine stays bounded under stress:
  per-turn bonding delta cap (0.05), valence recovery after hostility + apology,
  arousal bounds after 15 identical messages, oscillation bounds after alternating
  affects, 90-day rest decay to baseline, topic whiplash, all-modulators-in-[0,1]
  invariant after 20 extreme turns, and energy recovery after simulated rest. Run
  with `python -m evals --backend mock --tag adversarial`.

- **Tool-failure recovery eval scenarios (T14).** `evals/tool_recovery_scenarios.py`
  adds 3 scenarios verifying that write-tool behavior changes with state: high
  certainty + trust executes, low certainty + no trust immediately clarifies, and
  3 consecutive write failures (certainty -0.10 each, resolution +0.10 each) push
  caution above the slow_down threshold so the 4th attempt is clarified instead of
  executed. Run with `python -m evals --backend mock --tag tool_recovery`.

- **Long-horizon multi-session eval scenarios (T6).** `evals/long_horizon_scenarios.py`
  adds 4 scenarios covering wall-clock metabolism: spike arousal decays to baseline
  after 7-day rest, a relationship open loop persists across a 3-day gap, depleted
  energy fully recovers after 10-hour rest, and elevated bonding (30 half-lives)
  returns to baseline after 30 days. All elapsed time is simulated via
  `pipeline.apply_rest()` with no real waiting. Run with
  `python -m evals --backend mock --tag long_horizon`.

- **Prompt-only baseline ablation (T3).** `evals/ablation_hypotheses.py` gains a
  `baseline_prompt_only` ablation that disables all 5 cognitive features
  (relationship_memory, inner_dialogue, defense, semantic_memory, life_history_context),
  leaving only constitution + conversation window — the bare-LLM control. Running
  `python -m evals.ablation --backend mock --tag phase11 --only baseline_prompt_only`
  writes a `baseline_prompt_only` row to `reports/ablation/summary.json`, quantifying
  which scenarios require OpenRook's enrichment vs passing on a plain LLM call.
  Modulator-bound assertions (adversarial, tool_recovery, long_horizon) are expected
  to hold since the emotional engine is always active.

- **Concurrent two-channel test (T18).** `tests/test_concurrent_channels.py` adds
  3 tests verifying per-user asyncio.Lock serialization and shared-DB integrity
  under concurrency: web + telegram for the same user_id, two messages on the same
  channel for the same user, and concurrent messages for different users. All assert
  non-empty responses and shared `self_model.db` passes SQLite integrity check post-run.

- **Memory inspector activation breakdown (T15).** Long-term memory snippets in the
  admin persona panel now show ACT-R activation score (`act X.XX`) and a `spike`
  badge. Semantic memory snippets show kind and relevance score. The
  `persona_view._memory_view` builder now returns structured dicts instead of plain
  strings; `runtime/debug/api.py` includes `activation` in the `retrieved_memories`
  debug field. New `.memory-tag` CSS in `admin.css` renders the tags inline above
  each snippet.

- **Consent disclosure in setup wizard (T8).** Wizard step 1 (Welcome) now includes
  a persistent-memory disclosure paragraph with a link to `PRIVACY.md` and a
  checkbox the user must check before the "Get Started" button becomes active.
  Completing the wizard POSTs `consent_acknowledged: true`; the server records
  `consent_acknowledged_at` in `data/admin_state.json`. The timestamp is returned
  in `/admin/config` → `setup.consent_acknowledged_at`.

- **Admin confirmation gates for shell / high_risk (T11).** `admin.js` now intercepts
  `saveConfig()` when `shell_tool_enabled` is being turned on from off (requires
  typing `ENABLE SHELL`) or `autonomy_level` is being set to `high_risk` from another
  value (requires typing `I UNDERSTAND HIGH RISK`). Either mismatch aborts the save
  and shows a toast.

- **Mobile responsive chat layout (T5).** `chat.css` adds `@media (max-width: 48rem)`
  and `@media (max-width: 30rem)` blocks: reduced message/input padding, hidden
  mood label on small screens, smaller logo, and stacked session actions. Admin
  already had breakpoints at 61.25rem and 38.75rem.

- **Loading indicator ARIA (T7).** Typing dots row (`#typingRow`) now carries
  `role="status"` and `aria-live="polite"` for screen-reader announcements.

- **Dark mode auto-apply (T20).** `tokens.css` adds
  `@media (prefers-color-scheme: light) { :root:not([data-theme]) { ... } }` so the
  light theme is applied automatically when the OS prefers light and no explicit
  `data-theme` attribute is set. Dark remains the default for explicitly themed pages.

### Changed
- README architecture badge updated from "self-evolving" to "deterministic
  metabolism" to more accurately describe the mechanism (belief decay,
  theme→belief promotion, drive-gap detection) without implying autonomous
  agency.
- Test count badge updated to reflect actual collected test count (1897 unit +
  65 UAT).

### Removed
- **`attachment_style` dead-causal variable.** The `AttachmentStyle` enum,
  `EmotionalEngine.attachment` parameter, `_apply_attachment()` method,
  `RuntimeConfig.attachment_style` field, `config/attachment.yaml`, and the
  loader's attachment block. The feature was speculatively built for v1 ("locked
  to secure") but never wired into the pipeline — `pipeline.py` always
  constructed the engine with no `attachment` argument, so the secure-path
  no-op branch was the only one ever executed in production. No DB persistence
  existed (so no migration needed), no API or UI exposed the field, and no
  public claim referenced it. Removal eliminates a misleading mental model where
  attachment style appeared causal but wasn't.

### Repositioned
- Top-of-repo framing changed from "emotionally persistent companion"
  to "cognitive runtime that gives LLM agents persistent state,
  identity, and learning across turns". The original conception
  centered on emotion; the implementation grew to include identity
  (constitution + beliefs + drives + self-traits), self-evolution
  (metabolism + theme→belief promotion + drive-gap detection), open-
  question lifecycle, trigger-time skill loading, and gated tool
  access — emotion is now one of five state categories, not the
  premise. Updated tagline, hook, "Where OpenRook Sits" reference-class
  table (placing OpenRook alongside MemGPT / Letta / mem0 / LangGraph
  rather than Replika / Pi / Character.ai), and added a parallel
  identity-arc example to "What State Looks Like Across Turns" so
  the runtime reads as multi-purpose, not single-domain. Mirror
  changes in `docs/OVERVIEW.md` § "The idea", `docs/ARCHITECTURE.md`
  § Scope, `docs/STUDY_GUIDE.md` lead, `PRIVACY.md` lead, the GitHub
  repo description and topics (added: `agent-memory`,
  `cognitive-runtime`, `stateful-agents`, `llm-agent`,
  `agent-runtime`; removed: `chatbot`, `conversational-ai`,
  `emotional-ai`, `psychology`), and the `pyproject.toml`
  description. No code changes; positioning only.

### Added
- Learning schedule is now operator-configurable from `/settings`. The Sprint 5
  ask-user `LearningBudget` was previously hardcoded inside `Pipeline.__init__`
  and the wall-clock metabolism rate-limit was a magic literal in the session
  manager — both are now real `RuntimeConfig` fields:
  - `learning_budget_kind` (currently `"local"`; `"cloud"` reserved)
  - `learning_max_questions_per_day` (default 3)
  - `learning_max_seconds_per_day` (default 1800)
  - `metabolism_min_elapsed_days` (default 1.0 — used by
    `wall_clock_decay` to skip ticks within the same day)

  All four round-trip through YAML, validate via Pydantic on `POST /admin/config`,
  and render in a new **Learning Schedule** section on the settings page.
  `Pipeline` now constructs its `LearningBudget` from `runtime_config.learning_budget()`
  when a runtime config is wired in, so caps tuned in the UI take effect on the
  next session reload without restarting the app. Coverage:
  - 4 unit tests in `tests/test_runtime_config.py::TestLearningSchedule`
  - 1 UAT test
    `tests/uat/test_evolution_features.py::test_learning_schedule_persists_via_admin_config_and_changes_budget`
    sets max-questions to 1 via `/admin/config`, restarts, seeds two open
    questions, sends two chat turns, and asserts only one was surfaced.

### Fixed
- Tool-intent detection for memory queries now matches imperative phrasings
  ("give me", "read", "fetch", "report", "grab"), not only declarative ones
  ("what's", "show", "check", "get", "tell me"). A user asking "give me
  current memory utilization" previously got the canned grounding rejection
  ("I cannot verify that system metric...") because no tool fired and the
  LLM hallucinated a value that grounding then erased. Regression covered
  in ``tests/test_agentic_tools_phase2.py::TestDetectToolIntent::test_memory_request_phrasings_route_to_system_tool``.
- Pipeline ask-user surfacing always failed silently because
  ``_maybe_surface_open_question`` looked up the life-history DB on
  ``self._config`` (OpenRookConfig, no ``data_dir`` attribute). Pipeline now takes
  a ``runtime_config`` argument that the session manager wires from its own
  RuntimeConfig, so surfacing actually fires.

### Added
- New UAT file ``tests/uat/test_evolution_features.py`` (20 tests) covers the
  Sprint 1-5 surfaces and core public-release surfaces end-to-end against a
  live LLM:
  - Constitution: GET/PUT/restart persistence, max-length, UI Save flow,
    that the string is exposed on ``debug.life_history_context`` every turn.
  - Open questions: list/filter/abandon/resolve API, UI render + abandon
    button, idempotent metabolism tick within a day.
  - Reflection emission paths: forced metabolism tick after a day produces
    actual decay (beliefs decayed, weak ones revoked), promotes strong
    recurring themes to beliefs, and emits drive_gap + low_confidence
    questions per the consolidate_themes contract.
  - Skill triggers: ``applies_when`` filters skill loading by chat-message
    hint; audit emits a warning when ``applies_when`` is missing.
  - Skill→life migration helper marks the skill ``status='migrated'`` and
    seeds an ``operator_directive`` experience in life history.
  - Ask-user surfacing: open question surfaces in chat response and the
    question transitions to ``pursuing``; default 3/day budget caps
    surfacing at exactly three per session.
  - Multi-turn behavioral arc: 10-turn conversation drives modulator drift,
    semantic memory accumulation, and person-profile interaction count;
    constitution remains attached on the final turn.
  - Belief revision arc: seeds a belief, ingests contradicting evidence,
    verifies revise_beliefs_against_evidence dropped confidence and emitted
    a contradiction question, then resolves the question via API.
  - Public-release controls: bearer auth enforced on /admin/* when api_key
    set, backup create/list/delete with typed-confirmation guard, soul
    GET/POST round-trip with validation rejection on blank name.
  - Operator surfaces: ``/admin/diagnostics`` shape, ``/admin/sessions/reset``
    typed-confirmation guard + 404 for unknown sessions, LLM-assisted
    ``/admin/soul/draft`` returns a schema-valid draft without persisting,
    file-path skill import accepts a real folder and rejects missing paths
    or directories without SKILL.md, and ``cors_origins`` is honored at
    startup so only the configured origin gets the
    Access-Control-Allow-Origin header.

### Known
- ``character_independence`` is a runtime config flag with no enforcement
  path in the codebase (the genesis_marker row is written but never read).
  Until enforcement is added, the flag persists across save/load but does
  not actually freeze identity edits. Treat the wizard's
  "Character Independence" toggle as informational, not a guarantee.

### Tool calling and skill acquisition coverage
- Added five UAT tests covering tool diversity and skill creation paths so
  the comprehensive aggregator catches regressions in agentic capability:
  - ``test_web_search_request_routes_to_real_search_tool`` — explicit search
    request triggers ``web.search`` end-to-end via the bundled
    DuckDuckGo-backed ``RequestsWebProvider``
  - ``test_filesystem_write_request_blocked_in_assisted_autonomy`` — file
    write requests under ``autonomy_level='assisted'`` get a clarify/refuse
    decision and the file is not actually written
  - ``test_shell_command_request_refused_when_shell_tool_disabled`` — with
    ``shell_tool_enabled=False`` the agent must not execute shell commands
    or fabricate output
  - ``test_skill_creation_via_pasted_markdown_round_trip`` — paste a valid
    SKILL.md, verify import + enable round-trip
  - ``test_skill_import_rejects_plain_markdown_without_frontmatter`` — prose
    without YAML frontmatter is rejected at /admin/skills/import with a
    helpful redirect to Life History

### Browser sweep
- New ``tests/uat/test_ui_sweep.py`` (11 tests) drives every interactive
  element in the bundled UI through Playwright to catch regressions like a
  silently-broken file upload:
  - Every action button on /settings (Test LLM, Test Telegram, Test Storage,
    Diagnostics, Export Config, Create Backup, List Backups, all five
    Refresh buttons) is clicked and its DOM effect verified
  - Token dialog auto-opens on 401 and Save Token persists into
    sessionStorage so subsequent admin XHRs include it
  - Identity panel: Save Identity persists, Reload Identity repopulates
  - Skill zip upload via the file input + Import button
  - Life history file upload via the file input + Digest File button
    (regression guard for the broken-upload case)
  - Life history server-side path ingest via the Advanced disclosure
  - Destructive buttons (Delete Backup, Restart Web Server) present with
    ``danger`` class — never clicked
  - Chat shell `/`: settings link navigates, session buttons (Why this
    response, End Session, Rest) wired after a real chat turn,
    open-wizard re-launches the setup overlay
  - Legacy /admin, /persona, /dashboard routes redirect to the right
    settings sections

### Documentation
- Stripped stale mock-backend references from UAT.md, ARCHITECTURE.md, and
  DEPLOYMENT_AND_ADMIN.md (mock was removed from production but the docs
  still listed it as an available backend mode and as the safe default).
- Rewrote UAT.md to document `make test`, `make uat`, `make uat-comprehensive`
  + the comprehensive aggregator pattern, the per-file coverage matrix
  across nine UAT files, and live-only operation.
- Added a **Self-Evolution Model** section to ARCHITECTURE.md covering the
  Sprint 1-5 mechanics (constitution layer, metabolism tick, open-questions
  queue and three emission paths, ask-user surfacing + LearningBudget,
  trigger-time skill retrieval, skill→life migration). Updated the Life
  History table with new SQLite tables (`theme_signatures`, `open_questions`,
  `identity_state`, `metabolism_state`, `genesis_marker`).
- Added a **Self-Evolution Surfaces** endpoint reference, a **Tests And
  Release Readiness** section, and a **Known Gaps** section to
  DEPLOYMENT_AND_ADMIN.md (flags `character_independence` not enforced,
  no skill-from-URL download, no automatic conversation→life-history
  ingestion).
- Expanded OVERVIEW.md's architecture-at-a-glance with a Sprint 1-5
  paragraph linking to the new ARCHITECTURE section.
- Pointed STUDY_GUIDE.md at UAT.md and the comprehensive aggregator.

### Tooling
- New Makefile with three test targets:
  - ``make test`` — non-UAT unit/integration suite
  - ``make uat`` — full UAT suite end-to-end (live LLM, Codex by default)
  - ``make uat-comprehensive`` — single PASS/FAIL aggregator that runs the
    full UAT suite as a subprocess and asserts every test passed
- Added ``test_complete_release_uat_suite`` (marker: ``comprehensive``) so
  the aggregator runs as one pytest test with one assertion. Use this when
  you want a single green/red signal for public-release readiness.

### Removed
- Removed the mock LLM backend from production entirely. `llm_backend="mock"`
  is no longer accepted by `RuntimeConfig`, the backend factory, the setup
  wizard, the `/admin` UI, the LLM-test endpoint, or `runtime_config.yaml`.
  The default config now ships pointing at a local Ollama OpenAI-compatible
  server. The pipeline, response generator, and inner-dialogue components now
  raise `ValueError` if no real backend is supplied. Test-only fakes moved to
  `tests/_fakes.py` (clearly off-limits for production imports). UAT tests are
  skipped unless `OPENROOK_UAT_LIVE=1` is set with a real backend, since there is
  no longer an offline path.

### Brand & UI
- Split the chat shell into ES module/CSS surfaces, added sanitized Markdown
  rendering, rem-based spacing and motion tokens, mood-aware contrast, and
  migrated admin/persona/debug/wizard UI rendering to the shared surface model.
- Consolidated the settings/admin surfaces into one workspace with left-panel
  pages for Overview, Settings, Skills, Observability, and Life History.
  Character independence now lives with Settings, while persona/runtime
  monitoring is grouped under Observability.
- Fixed packaged installs so nested UI modules such as
  `interface/static/lib/shared.js` ship in the wheel, and added no-store cache
  headers for bundled UI assets so browsers do not keep stale menus after an
  upgrade.
- Collapsed the browser chrome to one Settings entry. The chat header now has a
  single settings button that opens `/settings`; legacy `/admin`, `/persona`,
  and `/dashboard` browser routes redirect into the same settings workspace.
- Removed the dedicated MiniMax API-key field from runtime config, settings UI,
  readiness checks, and LLM test payloads. Provider keys now use the generic
  `llm_api_key` path.
- Restored left-panel navigation in `/settings` to page switching: Overview,
  Settings, Skills, Observability, and Life History are separate pages inside
  the single settings workspace.
- Added `llm_backend=codex`, backed by `codex exec` in read-only ephemeral
  mode, with Settings and wizard options plus UAT/eval selector support.
- Added a Codex model catalog endpoint and Settings dropdown populated from the
  installed `codex debug models` catalog.

### Character independence
- Implemented the channels-not-gates Life History path: learning intake now has
  cross-turn pending state, Life History ingestion records perception metadata
  and weighted influence, and external belief/drive gate functions were removed.
- Added deterministic character vectors, coherence checks, genesis provenance
  storage, consolidation/introspection hooks, and the `openrook-genesis-reset` CLI.
- Removed admin rollback as a mutation path. The endpoint now returns `410 Gone`
  and the admin console no longer renders rollback controls.
- Updated generator prompts, tool-loop action variables, proactive scoring, and
  debug explanations to consume durable character state and domain-clamped
  pressures instead of old fixed caps.
- Added character-independence runtime config fields plus a sandbox config
  profile and channel audit notes.
- Wired topic-relevant Life History retrieval into the turn context and added
  six character-independence behavioral evals.
- Renamed proactive recovery config to `proactive_density_reference` /
  `proactive_recovery_seconds`, tightened durable-change coherence to recent
  ledger evidence, and added direct tests for Life History decay,
  consolidation, belief revision, introspection, and genesis reset.
- Made web identity saves return immediately after detaching the old session
  manager, so the first-run wizard does not hang on "Saving identity..." while
  old sessions drain.
- Rebound live Telegram polling to the fresh session manager after identity
  saves, preventing stale channel handlers from replying with
  "[busy] Runtime is shutting down" after an admin identity reload.
- Prevented learning material from being misclassified as Skills: successful
  conversation learning intake now preempts generation/tool execution, and
  Admin > Skills rejects plain Markdown documents without SKILL.md frontmatter.
- Fixed resolution-state cleanup: unresolved tensions that decay to zero now
  resolve automatically, and broad apology/repair turns can clear multiple
  relational tensions while preserving task/tool/commitment items.
- Added a general generated-artifact writer path: requests to create code,
  scripts, documents, apps, or similar files and save them now generate a
  structured file payload and persist it through `fs.write_file` before any
  success claim is allowed. Generic grounding corrections no longer mention
  Skills unless the issue is actually skill-registry related.
- Hardened generated-artifact parsing so malformed JSON wrappers are not
  written into target code files; the writer now prefers `content_lines`,
  recovers common malformed `"content"` fields, and rejects JSON-like payloads
  that do not contain extractable file content.

### Emotional engine
- Direct attacks against OpenRook (insults, profanity, appraisal-detected
  attacks targeting the assistant) now route to `EventType.CONFLICT`
  instead of `NEGATIVE_FEEDBACK`, so bonding actually erodes under
  sustained verbal abuse rather than staying frozen while arousal alone
  bounces. Three pipeline tests updated to match.

### Grounding
- Distinguish "the tool ran" from "the tool succeeded" in the grounding
  verifier. Success-toned execute claims ("command succeeded",
  "downloaded", "fixed", "running") now require a successful
  `shell.run_command` result, not merely an attempted call. Failed shell
  calls still ground neutral claims so the model can faithfully report
  failure.
- Widen the action-verb and status-claim regexes to catch the soft
  narration pattern ("I'm forcing the environment", "I'm initializing",
  "patching the environment", "still hanging", "stuck"). Two regression
  tests pin both holes.

---

## v0.28.7 — 2026-05-02 (Brand identity & skill-registry diagnostics)

### Brand & UI
- Introduced unified design tokens in `interface/static/tokens.css` with an
  ember (warm) + plum (dusk) palette. All three surfaces (chat, admin, persona)
  now share a single source of truth for color, type, and motion.
- Removed the generic SaaS blue (`#2563eb`/`#1d4ed8`) across `index.html`,
  `admin.css`, and `persona.css`. Default surface is dark/plum; a parchment
  light theme is available via `[data-theme="light"]`.
- Added SVG wordmark variants (`docs/diagrams/wordmark-{light,dark}.svg`) and
  served them at `/assets/wordmark-*.svg`. Header logo is now an ember-glow
  orb + serif "OpenRook" instead of a plain text span.
- Empty state, mood orb halo, and chat input focus ring switched to ember;
  body has an ambient mood-driven radial wash that updates with relationship
  state across the whole window, not just the header indicator.
- Rewrote the README hero in product voice: wordmark with light/dark
  `<picture>`, single-line tagline, badge row in brand colors, scope
  disclaimer moved below the fold.

### Diagnostics
- Sharpened the registry-write grounding correction to point at the most
  common cause when skill-registry tools are missing from the runtime: a
  stale installed package. Now suggests `pip install -e .` from a source
  checkout and a `openrook-web` restart.

---

## v0.28.6 — 2026-05-01 (Generic grounded-action verifier)

### Runtime
- Replaced the transcript-shaped external-action guard with a generic response
  grounding verifier. The verifier extracts broad external-action claims from
  generated text and checks them against actual `ToolTrace.executed_results`.
- Added direct grounding tests for future/capability language, negated
  correction language, read/write/execute evidence categories, and mismatched
  evidence.

---

## v0.28.5 — 2026-05-01 (Unverified tool-action claim guard)

### Runtime
- Added a deterministic post-generation guard for unverified external-action
  claims. If a response says OpenRook read a repository, ran shell/conda, cloned
  code, inspected logs/output, or wrote a file without Tool Execution Results,
  the response is replaced with an explicit correction.
- Added regression coverage for the skill-creation flow where a live model may
  claim it is reading external material or writing a skill file without actual
  tool execution.

---

## v0.28.4 — 2026-05-01 (Model-name leak cleanup)

### Setup and examples
- Removed remaining model-family-specific examples from current eval usage
  text and tests, replacing them with neutral local model names.

---

## v0.28.3 — 2026-05-01 (Neutral vLLM setup defaults)

### Setup
- Removed the model-specific vLLM default from the terminal setup flow.
- Replaced the model-specific vLLM web setup placeholder with neutral guidance
  to enter the model loaded in the local vLLM server.

---

## v0.28.2 — 2026-05-01 (Live UAT and native tool-call hardening)

### Live UAT
- Added clean-setup user-acceptance coverage for browser/admin flows,
  configuration application, skills import/enablement, Life History intake,
  Telegram introspection, persistence across restart, emotional/relationship
  state changes, tools toggles, and live OpenAI-compatible backends.
- Added the `openrook-uat` command, UAT docs, and CI workflow coverage for the mock
  acceptance suite.

### Runtime fixes
- Fixed OpenAI-compatible native tool-call orchestration and LangGraph-backed
  orchestration so they accept LifeInfluence from the pipeline, apply bounded
  action-variable adjustments, and report LifeInfluence effects in debug output.
- Added deterministic medium-trust Life History drive supplementation when a
  live LLM digest returns beliefs or self-observations but omits obvious drive
  changes from the source material.

### Admin and reliability
- Added immediate config apply/reload/restart affordances in the admin console
  for runtime settings that do not require a process restart and clear
  restart-required reporting for fields that do.
- Added a generator guard so normal conversation cannot falsely claim that a
  permanent skill was created or enabled outside the admin Skills workflow.

---

## v0.28.1 — 2026-05-01 (Web and Telegram introspection polish)

### Web/debug presentation
- Added a presentation-only relationship view serializer for debug payloads.
- Updated the existing web debug panel to show relationship state, known
  modulator deltas, deterministic "Why this response?" explanations, and a
  compact "What OpenRook remembers" view without splitting or rewriting the UI.

### Telegram
- Added non-mutating introspection commands: `/state`, `/why`, `/memory`,
  `/loops`, and `/repair`.
- Kept these commands read-only over active session debug state; they do not
  create sessions, call the cognitive pipeline, write memory, or change
  emotional state.

### Relationship and LifeInfluence tests
- Added focused relationship-memory coverage for topic-specific open loops,
  mismatched repairs, recurring tension, explicit commitment resolution, and
  old rupture recall.
- Added longitudinal multi-turn pipeline tests for rupture/repair arcs,
  repeated tension, commitment resolution, LifeInfluence strategy tie-breaks,
  and preference-plus-loop retrieval.
- Expanded LifeInfluence verification around proactive scoring, action-variable
  deltas, semantic salience, neutral context, and disabled-context behavior.

---

## v0.28.0 — 2026-05-01 (LifeInfluence and structural eval evidence)

### Cognitive runtime
- Added bounded deterministic LifeInfluence as a behavior-shaping layer, with
  visible pressure values and recorded effects for strategy, proactive scoring,
  task/action variables, and semantic salience.
- Added structured strategy decision traces so debug output explains the
  selected response strategy, matched rule, evidence, and rejected rules.
- Added deterministic "Why this response?" explanations derived from debug
  state without extra LLM calls.

### Evaluation
- Added Phase 12 relationship scenarios for multi-loop prioritization,
  mismatched repair, recurring tension, commitments, and old rupture recall.
- Added Phase 13 Life History scenarios proving Life History context entry,
  LifeInfluence derivation, bounded policy influence, and the
  `no_life_history_context` ablation contract.
- Added a semantic-memory scenario suite covering preferences, decisions,
  per-user isolation, topic bias, salience/recency ranking, and ablation
  failures.
- Tracked dedicated ablation summaries for Phase 13 Life History, semantic
  memory, and Phase 12 relationship coverage.

### Quality and docs
- Added adversarial deterministic appraisal coverage for sarcasm, negation,
  mixed affect, apology/attack conflicts, and profanity-boundary cases.
- Fixed source-archive provenance detection so eval config fingerprints still
  populate when `.git` is absent.
- Cleaned non-security docs drift and documented that the new evidence remains
  structural rather than a human-likeness user study.

---

## v0.27.2 — 2026-05-01 (Installed validation mode)

### Validation
- Fixed `openrook-validate` in installed/user workspaces. It now auto-detects when
  repo files are unavailable and validates installed package version,
  resources, console scripts, workspace runtime config, and critical imports
  instead of failing on missing `pyproject.toml`, docs, or CI files.

---

## v0.27.1 — 2026-04-30 (Validation hardening)

### Validation
- Added `openrook-validate`, a stricter repository/release validation command that
  checks version/changelog consistency, safe runtime defaults, public docs,
  console-script metadata, package data, wheel contents, critical imports,
  pytest, and optional release tag/install-smoke readiness.
- Wired CI to run `python -m openrook_tools.validate --mode ci` before the pytest
  matrix.

---

## v0.27.0 — 2026-04-30 (Life History, admin, skills, and learning intake)

### Life History
- Added an identity-level Life History / Evolution Core backed by
  `data/shared/life_history.db`.
- Added admin intake for pasted formative text and local text/Markdown files
  inside `tools_workspace`.
- Added evolution observability in `/admin` → **Life**: experience counts,
  experience ledger, evolution timeline, current beliefs, and drive values.
- Added a deterministic evolution snapshot for first/latest experience,
  dominant drive, strongest drive drift, and change-type mix.
- Added deterministic fallback digestion that can record belief revisions,
  drive changes, self-trait observations, and future-behavior tendencies.
- Wired Life History into runtime generation through a compact prompt context
  of current beliefs, shifted drives, and recent evolution events.
- Added explicit conversation learning intake: "learn from" / "study this" /
  "digest" requests can fetch URLs, preserve source references, write Life
  History experiences, and return a learning receipt.

### Admin
- Added readable validation/error formatting in the admin console so Pydantic
  validation failures do not surface as `[object Object]`.
- Expanded the first-run wizard from a text-only identity step into a guided
  five-step flow with structured identity controls and optional first Life
  History intake.
- Switched the main web shell, setup wizard, debug panel, and embedded settings
  drawer to a light, readable operator palette and widened the embedded drawer.
- Added a first-class chat-header link to the full `/admin` console and pointed
  the mock-mode configuration banner at the full admin workspace.
- Fixed long admin overview values and paths so they wrap inside cards instead
  of overflowing the observability dashboard.

### Skills
- Wired enabled, audited Agent Skills into generation as bounded private
  guidance while keeping scripts/resources non-executable and preserving normal
  tool/auth/sandbox gates.

### Telegram
- Added `/help` and `/commands`, expanded `/start` and unknown-command replies
  with the command list, and replaced the stale `/debug` placeholder with an
  active-session debug summary.

### Validation
- F-009: Rejected invalid admin runtime numeric values before config saves.

### API
- Removed token generation and public-bind startup blocking from `openrook-web`;
  bearer auth remains optional when `api_key` is explicitly configured.
- F-010: Made LLM connection checks return `ok:false` unless mock or a live
  round trip succeeds.
- F-011: Converted chat session backpressure `RuntimeError`s to structured
  JSON 503 responses.

### A11y
- F-002: Added an accessible name to the chat message textarea.
- F-004: Added a semantic `main` landmark to the web shell.
- F-005: Changed the visual top bar to a semantic `header`.
- F-006: Added a visible top-level `h1` in the initial chat state.
- F-007: Added an accessible name to the icon-only send button.

### Polish
- F-001: Returned a non-empty favicon response from `/favicon.ico`.
- F-003: Added a document meta description to the web shell.
- F-008: Disabled the send button while the composer is blank.

### Documentation
- Documented the no-token default startup path and clarified that `api_key` is
  optional hardening, not part of normal first-run setup.
- Replaced the unpublished `pip install openrook` quickstart path with a
  GitHub/source install path until a public PyPI wheel exists.
- Documented the Life History layer across README, overview, architecture,
  deployment/admin, privacy, and security docs, including the important
  distinction that `life_history.db` is shared assistant identity data and is
  not removed by per-user deletion.
- Consolidated public documentation around canonical reader paths:
  `README.md`, `docs/OVERVIEW.md`, `docs/ARCHITECTURE.md`,
  `docs/DEPLOYMENT_AND_ADMIN.md`, `SECURITY.md`, and `PRIVACY.md`.
- Removed duplicate root-level architecture/design drafts, generated HTML,
  marketing draft copy, and stale agent handoff/review notes from the public
  docs tree.
- **Second-pass consolidation (2026-04-25).** Deleted
  `docs/TECHNICAL_NOTE.md` (content was a near-duplicate of
  `docs/OVERVIEW.md`). Rewrote `docs/OVERVIEW.md` as the canonical
  narrative (thesis + evidence + honest framing) with structural detail
  delegated to `docs/ARCHITECTURE.md`; rewrote `docs/ARCHITECTURE.md` as
  a structural reference (diagrams + module map + maintenance matrix)
  with narrative delegated to `docs/OVERVIEW.md`. Moved
  `docs/background/EXPERT_BRIEF.md` and `docs/design/ADMIN_CONSOLE.md`
  to `docs/internal/` and removed the empty parent directories. Fleshed
  out `CONTRIBUTING.md` with a "what goes where" matrix, diagram
  regeneration workflow, eval-scenario authoring flow, and
  regression-test conventions.

### Diagrams
- **Recreated all six architecture diagrams from scratch.** Old layouts
  had crossed arrows, overflowing text, and inconsistent styling driven
  by a custom Pillow-based SVG renderer. New design language: flat,
  grid-based, orthogonal arrow routing, monotonic fan-out for
  multi-target edges, no drop shadows, semantic color roles (process /
  storage / client / external / danger / attention / neutral).
- New build pipeline: `tools/diagram_toolkit.py` (primitives: Canvas,
  tile, pill, diamond, cylinder, group, arrow, connector, legend, note)
  + `tools/build_diagrams.py` (one builder per diagram) +
  `tools/render_diagram_pngs.py` (cairosvg wrapper, 2× PNG scale).
  `cairosvg` is now the rasterizer; the previous custom renderer is gone.
- Structural changes per diagram:
  - **Runtime architecture**: 4-column layout (clients → hosts →
    session + cognition core → external & persistence). External column
    is a single vertical stack so the fan-out from CognitivePipeline
    has monotonic y-ordering and the lines do not cross.
  - **Single-turn cognitive flow**: 5-column swimlane (State update →
    Deliberation → Generation → Self-check → Post-processing) with a
    horizontal progress bar at the top. No branching/merging spaghetti.
  - **Memory and persistence**: filesystem tree on the left, deletion
    boundary callout on the right, orthogonal connectors for the
    wipes/untouched arrows.
  - **Auth and tool safety**: two parallel gate columns. No crossing
    between them.
  - **Evaluation and ablation harness**: 4-column left-to-right
    pipeline.
  - **Component claim map**: 2×3 tile grid with status badges.

### Landing Page
- Rewrote `README.md` hero: hero banner diagram
  (`docs/diagrams/hero-banner.png`) + visceral one-line hook ("An AI
  assistant that remembers how you made it feel.") + status shields
  (tests / MIT / Python 3.10+ / version) + concrete three-turn transcript
  showing how state accumulates across Mon/Wed/Fri. Surfaced the
  `pip install openrook && openrook-web` one-liner above the source-install
  path. Kept the full architecture diagram under "Architecture at a
  glance" for readers who scroll.
- New `hero-banner` diagram: three turn cards (Mon/Wed/Fri) flowing into
  a persistent cognitive-state band (arousal, valence, certainty,
  bonding, energy, resolution, memory, relationship arc, self-model).
  Registered in `tools/build_diagrams.py::BUILDERS` so it regenerates
  alongside the architecture set.
- Set GitHub repo description and topic tags (`ai`, `llm`, `ai-agent`,
  `conversational-ai`, `cognitive-architecture`, `emotional-ai`,
  `python`, `fastapi`, `chatbot`, `memory`, `open-source`, `psychology`)
  so the project surfaces in relevant searches and topic pages.

---

## v0.26.1 — 2026-04-24 (Production smoke hardening)

Production install and browser smoke testing found two small release issues
in the v0.26.0 first-run wizard:

- Selecting the **Local** LLM preset with a blank API key now clears any
  previously-stored generic `llm_api_key`. Without this, a user switching
  from a hosted provider to a local OpenAI-compatible endpoint could
  accidentally keep sending the stale hosted provider key as a Bearer token.
- The bundled single-file UI now declares an empty data-URI favicon so a
  clean browser session does not emit a `/favicon.ico` 404 console error.

### Tests
- Added static interface assertions for the favicon and local-preset stale-key
  clearing guard.
- Rebuilt the wheel/sdist and validated package data is present.
- Installed the built wheel into a clean virtualenv and smoke-tested:
  console scripts, admin config/auth/export/restart, `OPENROOK_CONFIG_DIR`
  soul persistence, first-run wizard, explicit mock chat, and local-preset
  stale-key clearing through the browser.
- Full suite: 1383 passed.

### Bumped
- `pyproject.toml` version → 0.26.1.

---

## v0.26.0 — 2026-04-24 (First-run setup wizard)

A new user opening the app for the first time sees a four-step guided
wizard instead of a confused-looking chat with mock responses and a
buried admin drawer. The steps:

1. **Welcome** — brief intro, "Skip for now" option (sessionStorage flag)
2. **Connect your LLM** — four preset tiles (Local / Hosted / MiniMax / Mock)
   that auto-fill base URL and model suggestions, plus an API-key field
   whose label and placeholder change per preset.
3. **Name your agent** — tabbed UI; default tab "Describe in plain
   English" uses the existing `/admin/soul/draft` LLM endpoint to generate
   a full soul from a sentence; fallback tab "Fill manually" takes just a
   name + short identity.
4. **Done** — summary of agent name + LLM backend + endpoint + model, then
   "Start chatting" marks `setup_completed=true` and closes.

### Trigger logic
The wizard auto-opens when `applySettings()` sees `setup.required === true`
AND the user hasn't dismissed it this session AND the admin drawer isn't
open AND the current path isn't `/admin`. The dismiss flag lives in
sessionStorage so a reload reopens the wizard; a permanent dismissal
happens when the user clicks "Start chatting" (which also flips
`setup_completed`). A "Launch Setup Wizard" button in the Setup section
of the admin drawer lets users rerun it manually anytime.

### Safe config merging
`POST /admin/config` overwrites unspecified non-secret fields with
Pydantic defaults (destructive). The wizard works around this by
fetching the current config via `GET /admin/config`, merging wizard
fields on top, then POSTing the full payload. Secrets stay empty unless
the user typed a new value (the server preserves them). Secret-clear flags
are set appropriately when switching presets so stale keys from the opposite
backend don't linger.

### Files
- `interface/static/index.html`: added wizard CSS, HTML (new
  `#wizardOverlay` with four panels and a stepper), JS state machine
  (~200 lines: `openWizard`, `wizardGoto`, `wizardSelectPreset`,
  `wizardSelectTab`, `wizardSaveLLM`, `wizardDraftSoul`, `wizardSaveSoul`,
  `wizardRenderSummary`, `wizardFinish`, `wizardDismiss`), and the
  auto-open hook in `applySettings()`. Added "Launch Setup Wizard"
  button in the drawer's Setup section.

### Not included
- No new backend routes — reuses `/admin/config`, `/admin/soul`,
  `/admin/soul/draft`. No test added (wizard is pure UI; existing
  backend integration is covered by admin-soul and admin-config tests).

---

## v0.25.2 — 2026-04-24 (Chat UI respects soul name; mock mode banner)

### P1 — Chat UI now reflects the configured agent name
The chat UI hardcoded "OpenRook" in six places (browser tab, header logo,
empty-state title, input placeholder, message sender label, typing avatar).
After saving a different name in Settings → Identity, those spots stayed
"OpenRook". Fixed: the frontend fetches the soul on every page load (via
`loadSettings` → `loadSoul`) and applies the name to all six spots.
Name updates again after every successful soul save.

- `interface/static/index.html`: added `applyAgentName(name)` that updates
  `document.title`, `#headerLogo`, `#emptyTitle`, `#msgInput` placeholder,
  and all `.openrook-av` avatar initials.
- `addMessage()` now uses the dynamic `agentName` variable for the
  sender label and avatar initial instead of hardcoded literals.
- `loadSoul()` calls `applyAgentName(data.soul.name)` on success.
- `saveSoul()` calls `applyAgentName(payload.name)` on success; also
  fixed a silent `ReferenceError` — `loadAdminOverview` was called but
  never defined; replaced with `loadSettings()`.

### P2 — Mock mode banner
Users who have not configured an LLM see "I understand." on every message
with no explanation why. Fixed two ways:

- **Banner**: a non-intrusive amber bar appears at the top of the chat area
  when the server is running in auto-mock mode (no LLM key/URL configured).
  It links to Settings and disappears once a real LLM is configured and saved.
- **MockLLMBackend default response**: changed from `"I understand."` to
  `"[Mock mode] No LLM is connected. Open Settings to configure one."` —
  self-explanatory even without the banner.
- `interface/api.py`: `_admin_config_payload` now includes `mock_mode: bool`
  (`true` when `llm_backend == "auto"` and no LLM is configured). Frontend
  reads this field in `applySettings()`.

### Tests
- `test_dual_process.py`: updated `test_default_mock_backend` assertion for
  new mock response text.
- `test_regressions.py`: updated candidate-propagation test to derive the
  expected string from `MockLLMBackend().generate()` rather than hardcoding
  `"I understand."`.

---

## v0.25.1 — 2026-04-24 (Identity propagation: name actually changes)

v0.25.0 gave the admin UI a beautiful identity-authoring flow — and
then lied to the user about what it did. The generator prompt template
hardcoded `"You are OpenRook."` in its first line, so even after saving a
different name the LLM was told it is still OpenRook. The self-check and
memory-digestion prompts had the same problem. The admin UI warned
"full server restart may be required" as a workaround, but no restart
would have fixed it: the hardcoded string survives restarts too.

### Fixed
- **Hardcoded agent name in prompt templates.** Replaced with
  `{agent_name}` placeholders and runtime substitution from
  `soul.name`:
  - `config/prompts/generator.md` — `"You are OpenRook."` →
    `"You are {agent_name}."`
  - `config/prompts/self_check.md` — `"for OpenRook"` →
    `"for {agent_name}"`
  - `config/prompts/digestion.md` — `"for OpenRook"` →
    `"for {agent_name}"`
  - `core/dual_process/generator.py:build_system_prompt` resolves
    `agent_name` from `ctx.soul_profile.name` (falling back to
    `get_config().soul.name` if unset) and substitutes it into both
    the template path and the legacy fallback path.
  - `core/dual_process/self_check.py` substitutes `{agent_name}` on
    every self-check call.
  - `core/memory/digestion.py` substitutes `{agent_name}` and also
    uses `soul.name` for the role label in formatted conversation
    history (previously hardcoded `"OpenRook"`).
- **`POST /admin/soul` now evicts the active session manager.** Matches
  the same pattern `POST /admin/config` already uses. After a save,
  `_session_manager.shutdown()` is called and the singleton cleared so
  the next chat turn builds a fresh pipeline that reads the new
  `soul.yaml` — **no process restart needed**. Response includes
  `reloaded_session_manager: true` so clients can show an accurate
  status.

### UX
- Admin UI no longer tells the operator to restart the server. The
  save toast now surfaces the honest contract: "The next chat turn
  will reflect the new identity across the whole prompt stack", and
  "Active chat sessions were rebuilt so they use the new identity
  immediately".
- When `OPENROOK_CONFIG_DIR` is not set, the save toast adds a note
  suggesting it, so operators who care about surviving
  `pip install --upgrade` see the path to do it.

### Tests
- 5 new cases:
  - `TestAgentNamePropagation::test_generator_prompt_uses_soul_name_not_hardcoded` —
    constructs a `PipelineContext` with a non-default soul name,
    verifies the rendered first line is `"You are Iris"` and contains
    neither `"OpenRook"` nor the raw `{agent_name}` placeholder.
  - `TestAgentNamePropagation::test_generator_template_has_no_hardcoded_openrook_directive` —
    guards the template file itself (so a future edit can't reintroduce
    a hardcoded name and silently defeat the feature).
  - `TestAgentNamePropagation::test_self_check_prompt_uses_placeholder`
    and `test_digestion_prompt_uses_placeholder` — same guard for the
    other two templates.
  - `TestSoulSaveReloadsSessionManager::test_soul_save_shuts_down_active_session_manager` —
    installs a sentinel session manager, calls `admin_update_soul`,
    verifies `shutdown()` was called and `_session_manager` was
    cleared.
- Updated two existing tests in `test_config.py` that asserted the
  old hardcoded-`"OpenRook"` contract to assert the new `{agent_name}`
  placeholder contract instead.
- **Full suite: 1383 passed.**

### Why this is the important fix
This release is small in line count but large in honesty. v0.25.0
built the non-coder identity-authoring UX, but the feature itself
didn't actually change the agent's name in practice — the operator
would pick "Iris", hit Save, and the assistant would still answer
"I'm OpenRook." This release makes the UI tell the truth.

### Bumped
- `pyproject.toml` version → 0.25.1.

---

## v0.25.0 — 2026-04-24 (Identity authoring for non-coders)

Phase 2 of the seed-identity work. v0.24.0 gave the admin GUI a
functional but coder-centric soul form (key:weight textareas,
site-packages write path, opaque reason codes). This release makes
identity authoring usable by anyone who runs the server.

### Added
- **LLM-assisted "Describe your agent"** — primary path at the top of
  the Identity section. Operator writes one or two sentences in plain
  English; the configured LLM drafts a complete soul.yaml; the form
  populates so the operator can review, tweak, and save. Implemented
  as `POST /admin/soul/draft` → strict prompt template in
  `config/prompts/soul_from_description.md` → permissive JSON
  extraction (tolerates prose before/after) → validation through the
  same `AdminSoulUpdateRequest` schema as manual saves. Does **not**
  persist — review-and-save only.
- **Sliders for weight fields** — `core_values` and `initial_traits`
  are now dynamic rows with text input + range slider + per-row
  delete + "add" button. Weights read as 0.00-1.00 at 0.05 precision.
  Replaces the v0.24.0 `key: weight` per-line textareas, which were
  fine for developers but friction for anyone else.
- **`OPENROOK_CONFIG_DIR` override layer in the loader** — set to any
  writable directory and every `config/*.yaml` or `config/prompts/*.md`
  found there takes precedence over the packaged default. Missing files
  fall through transparently. `/admin/soul` POST writes into
  `OPENROOK_CONFIG_DIR` when set, so operator edits to soul.yaml survive
  `pip install --upgrade`.
- **Human-readable setup reasons** in the admin drawer. Codes like
  `default_soul`, `missing_config` are mapped to labels like "Set your
  agent's identity", "Save your runtime config"; unknown codes still
  fall through to the raw string.

### Refined
- Identity section rewritten for a non-technical reader. New intro
  copy frames the two-path choice (describe vs. fill). Manual form uses
  inline hint spans instead of terse column headers. Likes/dislikes/
  boundaries textareas explicitly labeled "one per line" and
  "short imperative sentences".
- Draft availability hint updates live as the operator edits the LLM
  section — the Generate button disables (with a clear reason string)
  until a backend + base URL + model is in place, or mock/minimax is
  selected.

### Safety / review posture
- The LLM draft is **never auto-saved**. The response is validated
  against the same schema as a manual save, including weight bounds
  and field lengths. If the LLM drifts or returns prose, the endpoint
  returns `502` with a specific error the UI surfaces. The operator
  always has the final edit before hitting Save Identity.
- The draft endpoint runs through whatever LLM the operator already
  configured; no separate model selection or separate key handling.

### Tests
- 8 new cases:
  - `TestAdminSoulDraft`: refuses when LLM not configured; parses
    well-formed JSON through the schema; rejects non-JSON replies;
    rejects schema violations (out-of-range weights); rejects too-short
    descriptions.
  - `TestConfigLoaderOverride`: override dir replaces packaged soul;
    falls through when file missing; nonexistent dir is silently
    ignored, not fatal.
- `pytest tests/test_interface.py tests/test_interface_v1.py -q`
  → 119 passed.

### Bumped
- `pyproject.toml` version → 0.25.0.

---

## v0.24.0 — 2026-04-24 (Admin: GUI for seed identity / soul.yaml)

Closes the install-UX gap where every fresh deployment ran under the
default name "OpenRook" with the project author's voice and values, because
the only way to change seed identity was hand-editing
`config/soul.yaml`. This release adds a first-class admin-console path
for authoring the identity through the GUI.

### Added
- **`GET /admin/soul`** — returns the current seed identity (name,
  identity, voice, relational stance, likes, dislikes, boundaries,
  growth policy, core values, initial traits) plus an `is_default_name`
  flag and write-path notes. Bearer-guarded like every other
  `/admin/*` JSON endpoint.
- **`POST /admin/soul`** — writes a validated `soul.yaml` atomically
  (temp file + `os.replace`), resets the config singleton, and returns
  the freshly reloaded state. Validates via `AdminSoulUpdateRequest`:
  name required and non-blank, text fields bounded, lists of strings
  trimmed to non-empty items (max 32 each), core_values and
  initial_traits are `{key: float ∈ [0.0, 1.0]}` dicts (max 32 entries).
- **Admin drawer "Identity" section** — placed right after "Setup" so
  operators see it on first open. Manual form with name/identity/voice/
  relational stance/growth policy text fields, newline-separated likes/
  dislikes/boundaries, and `key: weight` one-per-line editors for
  core_values and initial_traits. Local validation of weights before
  POST; inline result panel. Identity loads automatically when the
  drawer opens.
- **`default_soul` setup reason** — `/admin/status` now reports
  `default_soul` in `setup.reasons` when `soul.name` is still the
  built-in "OpenRook", so the existing first-run prompt highlights this
  alongside `missing_config` / `default_or_minimal_config`.

### Caveats (documented in the API response `notes` and the UI)
- `soul.yaml` is written to `<installed config/>/soul.yaml` — inside
  site-packages for a pip install — and will be overwritten by
  `pip install --upgrade`. A data-dir layer is phase 2.
- Some cognitive modules cache soul-derived constants at import time
  (e.g. `SPIKE_INTENSITY_THRESHOLD = get_config().spike_threshold`), so
  a full server restart may be required before every consumer picks up
  a new identity. The admin UI surfaces this note on every save.
- Phase 2 (LLM-assisted authoring: "describe your agent" → schema-validated
  soul draft) is deliberately not in this release so manual form-based
  authoring always works, including in mock mode without any LLM
  configured.

### Tests
- 7 new tests in `tests/test_interface.py::TestAdminSoul` and
  `::TestAdminSetupDefaultSoul`:
  - `GET` returns non-empty identity with expected shape.
  - `POST` writes the YAML file and round-trips the values.
  - Out-of-range weights rejected; negative rejected.
  - Empty / whitespace-only name rejected.
  - List entries trimmed; empty entries dropped.
  - `default_soul` reason surfaces when name is "OpenRook".
  - `default_soul` reason clears when name is changed.
- `pytest tests/test_interface.py tests/test_interface_v1.py -q`
  → 111 passed.

### Bumped
- `pyproject.toml` version → 0.24.0.

---

## v0.23.2 — 2026-04-24 (CLI: argparse on both console scripts)

### Added
- **`openrook --help` / `openrook --version`.** The `openrook` console script now has a real
  argparse front end, so `openrook --help` no longer drops into the interactive
  runtime loop. Adds `--config <path>` (default `runtime_config.yaml`) so the
  YAML can live anywhere, and `--version` reporting `openrook <X.Y.Z>` from
  installed metadata.
- **`openrook-web --help` / `--version` / `--host` / `--port`.** Matching argparse
  surface on the web entrypoint. Defaults are unchanged (`127.0.0.1:8000`), so
  existing invocations still work, but operators can now run e.g.
  `openrook-web --host 0.0.0.0 --port 9000` without hand-editing code.

### Changed
- `tests/test_interface.py::TestEntryPoints::test_main_runs_uvicorn_on_localhost`
  now monkeypatches `sys.argv` before calling `main()` (needed because `main()`
  reads `sys.argv` through argparse). Added
  `test_main_honors_host_and_port_flags` covering the new CLI knobs.

### Verified
- `pytest tests/test_interface.py tests/test_interface_v1.py -q` → 104 passed.
- Spot-checked `--help`, `--version`, `--config`, `--host`, `--port` end-to-end
  through argparse; no subprocess launched.

---

## v0.23.1 — 2026-04-24 (Packaging: ship runtime data assets in wheel)

### Fixed
- **Release blocker: wheel was Python-only.** The v0.23.0 wheel excluded
  every non-`.py` file the runtime loads via `__file__`-relative paths:
  `interface/static/index.html` (the UI + admin console shell),
  `config/*.yaml` (modulators, attachment, profiles, values seed, soul,
  semantic memory), and `config/prompts/*.md` (10 prompt templates).
  A user doing `pip install openrook && openrook-web` would have hit a
  `FileNotFoundError` on the first `/` request and again inside the
  config loader. Added `[tool.setuptools.package-data]` in
  `pyproject.toml` mapping `interface → static/*` and
  `config → *.yaml, prompts/*.md`. The built wheel now ships 17 data
  assets; size 227 KB → 253 KB.

### Verified
- Built wheel with `python3 -m pip wheel --no-deps`, extracted, and
  confirmed all 17 expected assets are present and non-empty.
- `python3 -m pip install -e .` followed by resolving asset paths via
  the package `__file__` attributes: all present.
- `python3 -m pytest tests/test_interface.py tests/test_interface_v1.py -q`
  → 103 passed.

---

## v0.23.0 — 2026-04-24 (Release hygiene: metadata, docs, admin UX)

Release-preparation pass: packaging metadata for public distribution, admin
console visual split between safe and destructive controls, and
documentation consistency between SECURITY.md and the live bearer-gated
route set. No runtime behavior change.

### Added
- **Packaging metadata.** `pyproject.toml` gains `readme`, `license`,
  `authors`, `keywords`, PyPI `classifiers`, and `project.urls`
  (Homepage, Repository, Issues, Documentation) pointing at
  `github.com/balfiky/openrook`. MIT license is declared via the existing
  `LICENSE` file rather than an inline string.
- **Admin Danger Zone.** Reset-session and delete-user controls are split
  out of the general Maintenance section into a visually distinct
  `Danger Zone` with a red-tinted border, explicit confirmation format
  hints, and a separate result panel. The client now rejects an empty or
  mismatched confirmation string locally before touching the network,
  matching the server-side `RESET <session_key>` /
  `DELETE <platform>:<user_id>` contract.
- **Eval runner tests.** Added three provider-backend cases covering
  missing `--base-url`, missing `--model`, and the generic `LLM_API_KEY`
  fallback (`tests/test_evals_runner.py`).

### Fixed
- **SECURITY.md bearer-gated route list.** The explicit enumeration of
  routes requiring `Authorization: Bearer <api_key>` omitted `/admin/*`
  even though every admin JSON endpoint is in fact guarded by
  `_require_bearer`. Corrected the list and clarified that `GET /admin`
  (the HTML shell) stays open so the bundled UI can bootstrap and prompt
  for the token client-side.

### Tests
- `python3 -m pytest tests/test_interface.py tests/test_interface_v1.py tests/test_evals_runner.py -q`
  → 120 passed, 1 warning.

---

## v0.22.0 — 2026-04-23 (Pre-publication launch-blocker fixes)

Fixes three release-acceptance blockers surfaced by a pre-publication audit.
The cognitive/eval layer was healthy; the runtime packaging and the
auth/tool security posture were not. This release makes the public launch
safe.

### Fixed
- **B1 — packaging.** `python3 -m pip install -e ".[dev]"` no longer fails
  with `Multiple top-level packages discovered in a flat-layout`. Added
  `[tool.setuptools] py-modules = ["main", "pipeline"]` and an explicit
  `[tool.setuptools.packages.find]` include/exclude list in
  `pyproject.toml:21-29`. The `openrook` and `openrook-web` console scripts
  advertised in README's 5-Minute Start are installed again.
- **B2 — auth coverage on legacy routes.** README previously claimed that
  setting `api_key` protects every endpoint except `/v1/health` and
  `/v1/ready`. In fact only the `/v1/*` router enforced it; `/chat`,
  `/debug`, `/config` (GET + POST), `/session/end`, `/rest`, and `/ws`
  stayed open — an unauthenticated `POST /config` could even clear the
  api_key and disable auth entirely. Added a shared `_require_bearer`
  dependency in `interface/api.py` and attached it to every mutating
  legacy route. `/ws` does an inline check on a `?token=` query param
  because FastAPI does not run dependencies for WebSocket handlers. Only
  `GET /` (the static HTML shell) stays open so the UI can bootstrap.
- **B2 — bundled UI keeps working under auth.** `interface/static/index.html`
  now has a `Web/API Bearer Token` field in the Settings drawer plus an
  `authHeaders()` helper. The token is persisted to `localStorage` and
  attached to every `fetch` to `/chat`, `/config`, `/debug`, `/session/end`,
  and `/rest`.
- **B3 — agentic tool runtime is off by default.** Three new
  `RuntimeConfig` fields (`tools_enabled`, `tools_workspace`,
  `shell_tool_enabled`) gate the production factory in
  `runtime/tools.py`. Default is `tools_enabled=false`, so chat messages
  that match the regex intents in `core/dual_process/tool_loop.py` no
  longer trigger `fs.delete_path`, `shell.run_command`, etc. When the
  operator flips `tools_enabled: true`, filesystem tools are sandboxed
  to `tools_workspace` (default `<data_dir>/workspace`); paths that
  resolve outside it are refused. `shell.run_command` is a separate
  opt-in because subprocess execution has a larger blast radius than
  bounded file I/O.

### Added
- `tools/builtin/filesystem.py:create_handlers(workspace)` — returns
  sandboxed handlers that validate every path against a workspace root
  before performing I/O. Relative paths are resolved against the
  workspace so workspace-relative usage works.
- `tests/test_interface_v1.py::TestLegacyEndpointAuth` — 10 regression
  tests locking in the B2 fix: `/chat`, `/debug`, `GET /config`,
  `POST /config`, `/session/end`, `/rest`, and `/ws` all reject
  unauthenticated requests when `api_key` is set; the static `/` stays
  open; a valid token is accepted on both HTTP and WS.
- `SECURITY.md` — new "Agentic Tool Runtime" section documenting the
  regex-intent layer, the sandbox, and the full auth coverage.

### Documentation
- README 5-Minute Start, auth-coverage paragraph, and tool-safety
  callout rewritten against the new behavior.
- Test counts reconciled to **1331** across `README.md`,
  `TECHNICAL_NOTE.md`, and `PAPER_DRAFT.md`.
- README eval example updated to `python3 -m evals --backend mock --tag
  phase11` (the CLI has required `--backend` since v0.19).

### Also fixed during the same release audit
- **`openrook` console SIGINT/shutdown hang.** The console loop used
  `asyncio.to_thread(input)`, which left a worker thread blocked on
  stdin and in turn blocked `loop.shutdown_default_executor` on exit.
  `runtime/channels/console.py` now polls stdin via `select` with a
  200 ms timeout so setting `_running = False` (from signal handlers or
  `/quit`) takes effect within that window. `_signal_shutdown` no longer
  fire-and-forgets a `ConsoleChannel.stop()` coroutine.
  `runtime/app.py::_teardown` replaces the old task-cancel scattershot
  with a single graceful-then-cancel path that sets uvicorn's
  `should_exit = True`, awaits background tasks with a 5 s timeout,
  then hard-cancels stragglers. SIGINT now exits in ~250 ms.
- **`POST /config` silently resetting tool settings.** The web Settings
  form does not surface `tools_enabled` / `tools_workspace` /
  `shell_tool_enabled`, so a plain save used to reset them to the safe
  defaults (False / ""). `ConfigUpdateRequest` now defaults those
  fields to `None` and the handler treats `None` as "leave the existing
  YAML value intact"; explicit booleans/strings still take effect. Two
  new tests in `test_interface.py` lock this in.
- **Dependency bounds.** Added upper caps on every production
  dependency (`fastapi<0.140`, `starlette<2.0`, `httpx<1.0`,
  `uvicorn<1.0`, `pyyaml<7.0`, `requests<3.0`, `anyio<5.0`,
  `pydantic<3.0`) plus an inline comment recording the exact
  known-good combination (`fastapi 0.135.2 / starlette 1.0.0 / uvicorn
  0.42.0 / httpx 0.28.1 / anyio 4.13.0 / pydantic 2.12.x`). Keeps a
  fresh public `pip install` from resolving to an untested combo.

### Tests
- Full suite: **1331 passed** (`python -m pytest`) across two clean
  runs — 12 new tests total, zero regressions.

---

## v0.21.0 — 2026-04-08 (Versioned integration API + Python client)

Adds a stable `/v1/*` HTTP surface and a thin Python client so Project OpenRook can be embedded into dashboards, chatbots, eval harnesses, and orchestrators without depending on the bundled web UI or scraping the legacy endpoints.

### Added
- `interface/v1.py` — versioned FastAPI router built by `build_v1_router(session_manager_getter, config_getter, serve_started_at)`. Endpoints:
  - `GET /v1/health`, `GET /v1/ready` — liveness / readiness (no auth even when a key is set).
  - `POST /v1/chat` — run one turn through the pipeline; returns `response`, `session_key`, `emotion_label`, `energy`, and optional `debug`.
  - `GET /v1/sessions`, `GET /v1/sessions/{key:path}`, `POST /v1/sessions/{key:path}/reset`.
  - `POST /v1/sessions/end`, `POST /v1/sessions/rest`.
  - `GET /v1/profiles/self`, `GET /v1/profiles/person`.
  - `GET /v1/memory/long_term`, `GET /v1/memory/relationship`.
  - `GET /v1/tools` — enumerate registered capabilities.
  - `GET /v1/config` — runtime config with secrets redacted.
- `interface/client.py` — `OpenRookClient` synchronous Python wrapper (stdlib + `requests`) with typed `OpenRookAPIError`, context-manager support, and one method per endpoint.
- `runtime/config.py` — new fields `api_key` (bearer token; empty = auth disabled) and `cors_origins` (list; empty = same-origin only). `api_key` joins the secret-redaction set alongside `telegram_token` and `llm_api_key`.
- `interface/api.py` — mounts the v1 router at app startup, installs CORS middleware driven by `cors_origins`, and extends the `POST /config` schema with `api_key`, `cors_origins`, and `clear_api_key` so the bearer token can be rotated through the settings UI.
- `tests/test_interface_v1.py` — 26 tests covering every endpoint, the opt-in Bearer middleware, secret redaction, and the `OpenRookClient` error path.

### Design notes
- **Auth is opt-in.** With `api_key=""` the v1 surface is wide open (useful for local dev and CI). Set it, and every endpoint except `/v1/health` and `/v1/ready` rejects requests without `Authorization: Bearer <key>`. The dependency re-reads the current config on every request, so rotating the key through `POST /config` takes effect immediately — no restart.
- **Single source of truth.** The v1 router queries the live `SessionManager`, so integrators see the same state as the web UI and the Telegram channel. No duplicate cache layer.
- **Legacy endpoints unchanged.** The root `/`, `/chat`, `/config`, `/ws`, etc. still serve the bundled web UI for backward compatibility.

### Tests
- Full suite: **1251 passed** (`python -m pytest`) — 26 new tests, zero regressions.

---

## v0.20.6 — 2026-04-08 (Second-pass neutral audit — real resource bugs)

Neutral re-review of the codebase surfaced four real bugs the earlier pass missed. Focus: resource hygiene under sustained use.

### Fixed
- `tools/builtin/web_provider.py` — **`fetch()` silently ignored the 2 MB cap**. The previous implementation used `requests.get(stream=True)` followed by `resp.content[:CAP]`, but accessing `.content` buffers the entire body before the slice. A large page would consume memory proportional to its full size, not the cap. Rewritten to stream via `iter_content` and stop once `_MAX_FETCH_BYTES` is reached.
- `tools/builtin/web_provider.py` — `search()` / `fetch()` now wrap the `Response` in a context manager so the HTTP connection is returned to the pool on every exit path, including errors.
- `tools/builtin/web_provider.py` — added `RequestsWebProvider.close()` to release the underlying `requests.Session` on shutdown.
- `tools/builtin/filesystem.py` — `_read_file` used `open(path).read()` without a context manager, leaving the file handle reliant on GC timing. Wrapped in `with`.
- `core/llm_client.py` — added `LLMClient.close()` so session evictions can release the persistent HTTP connection pool instead of leaking it for every evicted user.
- `pipeline.py` — `CognitivePipeline.close()` now releases the LLM backend's HTTP session (deduped when fast and primary share the same instance) and any closable resources registered via `ToolExecutor._owned_resources`.
- `runtime/tools.py` — `create_tool_executor` registers the `RequestsWebProvider` on `executor._owned_resources` so pipeline shutdown can drain its connection pool.
- `interface/api.py` — `_start_telegram` failures were silently swallowed by the lifespan task. Added a `done_callback` that logs exceptions immediately, plus a broadened `except` in `_stop_telegram_channel` so a task that already failed cannot break the shutdown path.

### Added
- `tests/test_web_provider.py` — regression coverage for the `_MAX_FETCH_BYTES` cap, `Response` context-manager usage, `close()`, DDG parsing, and HTML-to-text stripping.
- `tests/test_llm_client.py::TestLLMClient::test_close_releases_session` — guards the new `close()` contract.

### Audit Notes (false positives discarded)
- "Race on `_pending_message_count`" — rejected. asyncio is single-threaded; no `await` exists between the backpressure check and the increment.
- "Path traversal in `fs.*`" — rejected. Per `docs/internal/CLAUDE.md` the agent is a local personal assistant; filesystem access is by-design.

### Tests
- Full suite: **1225 passed** (`python -m pytest`) — 9 new tests added, zero regressions.

---

## v0.20.5 — 2026-04-08 (Deep review, tool wiring, test alignment)

Full-codebase audit against the stated cognitive-architecture purpose, followed by a bug sweep of modified files.

### Added
- `tools/builtin/web_provider.py` — `RequestsWebProvider` using DuckDuckGo HTML lite for search, `requests.Session` for fetch, and a lightweight HTML-to-text extractor. No new dependencies.

### Fixed
- `runtime/tools.py` — the production `create_tool_executor` now wires `RequestsWebProvider` so `web.search` / `web.fetch` / `web.extract_text` work in the runtime surface (previously no provider → tools were unavailable).
- `core/llm_client.py` — log HTTP body on non-200 LLM responses before raising, so upstream errors surface instead of being opaque.
- `core/dual_process/tool_loop.py` — default-path trigger patterns for `fs.list_dir` ("what's in /tmp", "list the files", "show me files"), and broadened the web-search pattern to cover "internet", "online", "google", "browse".
- `tests/test_interface.py` — `test_serves_html` and `test_has_v2_sections` assertions aligned with the redesigned UI strings ("OpenRook", "Unresolved", "Settings", "Save").

### Tests
- Full suite: **1216 passed** (`python -m pytest`).

---

## v0.20.4 — 2026-04-03 (Web settings surface for runtime config)

Moves the practical runtime configuration out of scattered YAML/manual file edits and into the existing web interface.

### Added
- `GET /config` and `POST /config` in `interface/api.py`
- browser-based settings drawer in `interface/static/index.html`
- `RuntimeConfig.to_yaml_dict()`, `write_yaml()`, `to_public_dict()`, and `secret_status()` in `runtime/config.py`

### Behavior
- Web UI can now edit:
  - Telegram token / allowlist / polling settings
  - LLM backend type, base URL, model, and keys
  - runtime queue/session limits
  - debug host/port
  - proactive behavior settings
- Secret values are never returned to the browser
- Blank secret fields preserve existing stored values
- Explicit clear toggles remove stored secret values
- Saving via the web UI writes back to `runtime_config.yaml`
- Saving also reloads the standalone web surface's `SessionManager`

### Tests
- Added focused config-UI coverage in `tests/test_interface.py`
- `tests/test_interface.py` and `tests/test_runtime_config.py` pass

### Docs
- `README.md` now documents the Settings button and `/config` endpoints

---

## v0.20.3 — 2026-04-03 (Post-review housekeeping)

### Fixed
- `interface/api.py` — replaced deprecated `@app.on_event("shutdown")` with `lifespan` context manager

### Docs
- `docs/internal/CLAUDE.md` — updated test count from 1194 to 1210
- `README.md` — updated Phase 11 status from "underway" to "complete"

---

## v0.20.2 — 2026-04-02 (Phase 11 reporting utility)

Adds a focused developer script for inspecting Phase 11 human-likeness behavior turn by turn.

### Reporting utility (`tests/run_phase11_report.py`)
- Added `python -m tests.run_phase11_report`
- Runs the existing `phase11` eval scenarios and prints:
  - the normal pass/fail assertion report
  - a detailed per-turn trace with event classification, appraisal target/move, selected response strategy, relationship summary, and session-end digestion
- Supports `--scenario <id>` for a single Phase 11 scenario
- Supports `--json` for structured output

### Tests
- Added `tests/test_phase11_report.py`

### Docs
- `README.md` — added the Phase 11 trace-report command
- `README.md` — future roadmap now reflects that the lean Phase 11 track is complete and the next step is soak/calibration, not more architecture

---

## v0.20.1 — 2026-04-02 (Phase 11 eval automation and strategy/appraisal fixes)

Adds an automated Phase 11 human-likeness regression pack and tightens a few strategy/appraisal edges it exposed.

### Eval harness (`evals/types.py`, `evals/runner.py`, `evals/scenarios.py`)
- `EvalTurn.end_session` allows multi-session scenarios inside the existing eval runner
- `run_scenario()` now persists `initial_trust` correctly before turns run
- Runner closes the pipeline after each scenario
- Added 6 `phase11` scenarios covering:
  - external distress vs relational harm
  - low-trust hostility -> `set_boundary`
  - mixed-affect overwhelm -> `ground`
  - actionable request -> `practical_help`
  - persisted open loop -> `challenge_gently`
  - apology/repair closing an open loop across sessions
- New one-command regression path: `python -m evals --tag phase11`

### Fixes surfaced by the new evals
- `core/strategy.py`
  - external non-directed complaints validate more often instead of defaulting to reassure
  - mixed affect + vulnerability grounds earlier when the system is already activated
  - apologies into active open loops choose `repair`
- `core/appraisal.py`
  - assistant-addressed apologies now target the assistant correctly
- `core/memory/digestion.py`
  - apology-based resolution can resolve existing relationship open loops even when appraisal target is imperfect
- `pipeline.py`
  - self-check regeneration now preserves `response_strategy` in the correction context

### Docs
- `README.md` — added Phase 11 eval command
- `docs/internal/CLAUDE.md` — updated eval suite counts and Phase 11 tag guidance

---

## v0.20.0 — 2026-04-02 (Phase 11: appraisal, relationship memory, and response strategy)

Starts the lean Phase 11 track aimed at making OpenRook feel more human without adding prompt theater or heavy new subsystems. This release improves how OpenRook interprets social meaning, carries relationship continuity across sessions, and selects a concrete response approach before generation.

### Deterministic social appraisal (`core/appraisal.py`, `core/types.py`, `pipeline.py`)
- Added `AppraisalFrame` to represent turn-level social interpretation before emotional update:
  - `primary_target`, `social_move`, `inferred_intent`, `blame`, `controllability`
  - `expectation_violation`, `vulnerability`, `affiliation_bid`, `mixed_affect`
  - explicit `targets_assistant` flag for relational vs non-relational affect
- Added `core/appraisal.py` — deterministic appraisal pass with no mandatory LLM call
- Pipeline now runs `contagion -> appraisal -> event classification`
- External distress such as "I'm furious about work, not at you" no longer damages trust or gets misclassified as conflict
- Assistant-directed conflict, hostility, gratitude, apology, and warmth now route through appraisal-aware event classification

### Relationship-arc memory (`core/memory/relationship.py`, `core/memory/digestion.py`, `pipeline.py`)
- Added `RelationshipMemory` with two SQLite-backed stores:
  - `relationship_events` — durable arc events like `rupture`, `repair`, `commitment`, `recurring_tension`
  - `open_loops` — unresolved relational threads and pending follow-up commitments
- Added new shared types:
  - `RelationshipEvent`
  - `OpenLoop`
  - `RelationshipContext`
- Session digestion now extracts only high-value relational updates:
  - rupture after assistant-directed conflict / strong negative feedback
  - repair after apology / resolution
  - explicit follow-up commitments from assistant replies
  - recurring tension when the same conflict pattern returns
- Pipeline retrieves a compact `relationship_context` before generation and exposes it in debug output
- Generator prompt now includes relationship context alongside regular long-term memory

### Response strategy selector (`core/strategy.py`, `core/types.py`, `pipeline.py`)
- Added `ResponseStrategy` enum: `validate`, `reassure`, `repair`, `ground`, `give_space`, `practical_help`, `challenge_gently`, `set_boundary`
- Added `core/strategy.py` — deterministic strategy selection from appraisal + modulators + person profile + relationship context (0 LLM calls)
- Priority-ordered selection: boundary → repair → give_space → ground → validate → reassure → practical_help → challenge_gently → fallback
- `STRATEGY_INSTRUCTIONS` dict maps each strategy to a compact prompt directive
- Pipeline runs strategy selection after defense (Step 13b), before generation
- Strategy instruction injected into generator system prompt as `## Response Strategy` section
- `DebugState.response_strategy` captures the chosen strategy for inspection
- Debug API serializes `response_strategy` field

### Schema migration (`core/schema.py`)
- Schema version bumped `1 -> 2`
- Added a real migration path instead of placeholder version bumps
- Migration creates:
  - `relationship_events`
  - `open_loops`
  - indexes for per-person retrieval

### Debug / observability (`runtime/debug/api.py`)
- Session debug memory counts now include:
  - `relationship_events`
  - `open_loops`
- `last_turn` debug payload now includes `relationship_context`

### Tests
- Added `tests/test_appraisal.py`
- Added `tests/test_relationship_memory.py`
- Added `tests/test_strategy.py` — 27 tests covering all 8 strategies, priority ordering, pipeline integration, generator prompt injection, debug serialization
- Expanded integration coverage in:
  - `tests/test_pipeline.py`
  - `tests/test_dual_process.py`
  - `tests/test_debug_api.py`
  - `tests/test_phase0.py`
  - `tests/test_agentic_tools_phase2.py`

---

## v0.19.0 — 2026-04-02 (Phase 10: Calibration and policy shaping)

Tunes decision heuristics based on eval results, extracts arbiter thresholds as named constants, and adds calibration boundary regression scenarios.

### Calibration changes
- `core/action_variables.py` — persistence_drive base 0.50 → 0.45 (plans block under moderate fatigue instead of always continuing)
- `core/action_variables.py` — action_urgency base 0.30 → 0.25 (defer path reachable when tired + calm)
- `core/proactive.py` — valence boost +0.05 when `valence < 0.3` (negative mood amplifies unfinished-business triggers)
- `core/tool_memory.py` — `_TRUST_POSITIVE_TOOL` 0.01 → 0.015 (tool trust asymmetry 1:3 → 1:2, still conservative)
- `core/dual_process/tool_loop.py` — arbiter thresholds extracted as named constants: `REFUSE_RISK_TOLERANCE`, `CLARIFY_AUTONOMY_BIAS`, `CLARIFY_WRITE_THRESHOLD`, `DEFER_URGENCY_THRESHOLD`

### Calibration boundary scenarios (`evals/scenarios.py`)
- 8 new scenarios in Suite 7 (calibration regression):
  - Persistence drive below/above blocking threshold at different energy levels
  - Defer path reachable with low arousal + low energy
  - No defer at moderate state
  - Negative valence boundary for proactive boost
  - Refuse destructive with low certainty + trust
  - Clarify when autonomy bias drops below threshold
  - Tool trust positive delta is 0.015

### Documentation
- `docs/internal/CALIBRATION_NOTES.md` — detailed notes on what was tuned, original vs new values, rationale, tradeoffs

### Tests
- 9 new tests in `tests/test_evals.py` (8 calibration integration + 1 count check)
- 28/28 eval scenarios passing (72/72 assertions)
- Full suite: 1153 tests passing

---

## v0.18.0 — 2026-04-02 (Phase 9: Evaluation, calibration, and benchmark harness)

Adds a dedicated evaluation layer that makes OpenRook measurable, comparable across revisions, and easier to tune. No new user-facing features — purely instrumentation and regression infrastructure.

### Evaluation framework (`evals/`)
- `evals/types.py` — `EvalScenario`, `EvalTurn`, `EvalAssertion`, `EvalResult`, `EvalReport`, `EvalMetrics`, `ModulatorRange`
  - 14 assertion kinds: tool_used, tool_not_used, tool_category, decision, modulator_range, unresolved_created/resolved, task_plan_created/continued/completed, proactive_triggered/suppressed, debug_field, response_contains, response_not_empty, custom
  - Scenarios describe initial state, conversation turns, expected tool/emotional/task/proactive behavior, with range-based assertions
- `evals/runner.py` — deterministic runner executing scenarios through the real `CognitivePipeline`
  - `run_scenario()`, `run_scenarios()`, `run_by_tag()` — single, batch, and tag-filtered execution
  - Per-assertion checking against pipeline response + debug state
  - Proactive evaluation support with configurable idle simulation
  - Performance metrics collection: LLM calls, tool calls, latency, stage timings, defense activations
- `evals/reporting.py` — text and JSON report generators
  - Text: pass/fail summary, per-scenario metrics, failure details
  - JSON: full structured output with turn modulators, assertion results, metrics
- `evals/__main__.py` — CLI entrypoint: `python -m evals [--tag TAG] [--json] [--list]`

### Golden behavior suites (`evals/scenarios.py`)
- 20 scenarios across 6 suites:
  - **Emotional core** (5): warm greeting, hostile spike, escalation, energy drain, de-escalation recovery
  - **Tool loop** (6): file read, list dir, conversational no-trigger, web search, failure emotional effects, debug trace population
  - **Task planning** (2): multi-step plan creation, single-step no-plan
  - **Proactive** (2): suppressed when calm, suppressed when low energy
  - **Defense/resolution** (2): defense with low trust, contradiction unresolved tension
  - **Relationship** (3): high trust positive, low trust guarded, independent user states
- 56 assertions total, all passing

### Performance counters
- LLM call count, tool call count, total latency, per-stage timings
- Proactive count, task loop count, unresolved items created, defense activations
- All counters appear in both text and JSON report output

### Tests
- 52 new tests in `tests/test_evals.py`
  - Framework unit tests: types, assertion checking, modulator ranges
  - Reporting tests: text format, JSON validity, metrics display
  - Scenario definition tests: counts, IDs unique, tags present
  - Integration tests: 12 scenarios run through real pipeline with mock backend
  - Runner tests: batch, tag filtering, metrics collection
- Full suite: 1144 tests passing

---

## v0.17.2 — 2026-04-02 (Phase 8 correctness fix: proactive active-work guard)

Fixes the remaining Phase 8 race where a long proactive run could still be
evicted by the idle timer mid-execution.

### Proactive active-work accounting (`runtime/sessions/user_session.py`, `runtime/sessions/manager.py`)
- `UserSession` now tracks active work with an explicit counter instead of a
  single shared boolean
- Normal message processing and proactive execution both participate in the
  same active-work lifecycle
- Idle-time eviction and proactive sweeps now consult the explicit active-work
  state instead of only `_processing`
- `_run_proactive()` marks session work active for the full duration of
  pipeline execution and callback delivery, then clears it in `finally`

### Regression coverage (`tests/test_agentic_tools_phase8.py`)
- Added a regression test proving `_timeout_evict()` will not evict a session
  while proactive execution is in-flight

### Tests
- `pytest --collect-only -q` → `1092 tests collected`
- `tests/test_agentic_tools_phase8.py` → `65 passed`

---

## v0.17.1 — 2026-04-02 (Phase 8 correctness fixes: callback wiring, serialization, decay)

Fixes three correctness issues in the Phase 8 proactive behavior implementation.

### Fix 1: Proactive delivery wiring (`runtime/app.py`)
- `OpenRookApp` now passes `_deliver_proactive` as `proactive_callback` to `SessionManager`
- Console delivery: prints proactive messages to stdout (same format as normal responses)
- Telegram delivery: sends proactive messages via `TelegramClient.send_message`
- Routes based on platform extracted from session_key (`platform:user_id:chat_id`)
- Graceful handling of unknown platforms and malformed session keys

### Fix 2: Proactive serialization (`runtime/sessions/manager.py`)
- `_run_proactive()` now acquires per-user lock (`session._user_lock`) before calling `pipeline.process_proactive`
- Same serialization guarantee as `UserSession._worker` — no concurrent pipeline access
- Proactive execution cannot overlap with normal message processing or another chat context for the same user

### Fix 3: Elapsed decay before proactive evaluation (`pipeline.py`)
- `process_proactive()` now applies `engine.decay(elapsed)` before trigger evaluation
- Matches Step 0 of `process()` — modulators decay based on time since last turn
- `_last_turn_time` updated after decay, before evaluation
- No crash when `_last_turn_time` is None (first proactive check with no prior turns)

### Tests
- 12 new tests covering all three fixes: callback wiring (5), serialization (3), elapsed decay (4)
- Full suite: 1091 tests passing

---

## v0.17.0 — 2026-04-02 (Agentic Tools Phase 8: proactive and autonomous behavior)

Adds bounded proactive behavior — OpenRook can now initiate actions and follow-up messages based on unresolved tension, pending tasks, commitments, and idle-time patterns. All autonomy is explicitly bounded and inspectable.

### Proactive trigger model (`core/types.py`)
- `ProactiveTriggerSource` enum: unresolved_item, pending_task, commitment, temporal, emotional_salience
- `ProactiveTrigger` dataclass: source, description, intensity, optional item reference
- `ProactiveAction` dataclass: action_type (follow_up, continue_task, suggest, autonomous_step, none), trigger, message, rationale
- `ProactiveTrace` dataclass: triggers found, action taken, suppressed reasons, limits applied, idle time, count

### Proactive evaluation layer (`core/proactive.py`)
- `evaluate_proactive()` — deterministic evaluation (zero LLM calls) of whether OpenRook should initiate behavior
- Trigger collection: gathers candidates from unresolved items (intensity ≥ 0.3), pending task plans, commitments, temporal patterns (idle + resolution), emotional salience
- Trigger scoring: intensity adjusted by resolution boost, energy penalty, bonding/trust boost, arousal modulation
- Bound checks: max proactive per session, idle threshold, cooldown between actions, energy floor
- Action selection: pending task → continue_task, commitment → follow_up, unresolved → follow_up, temporal → suggest
- All configuration values exposed as parameters with sensible defaults

### Pipeline integration (`pipeline.py`)
- `process_proactive(user_id)` — evaluates proactive triggers and generates response through OpenRook (defense + generator)
- Session-scoped tracking: `_proactive_count`, `_last_proactive_at` — cleared on `end_session()`
- Proactive responses go through defense filter and generator, same cognitive path as user-initiated responses
- Task continuation support: if proactive action is "continue_task", runs tool loop with active plan
- Self-observation recorded: "proactive" trait after each proactive action
- `DebugState.proactive_trace` field for observability

### Runtime integration
- `RuntimeConfig` gains proactive fields: `proactive_enabled`, `proactive_idle_threshold`, `proactive_max_per_session`, `proactive_cooldown`, `proactive_check_interval`
- `SessionManager.run_proactive_loop()` — periodic async loop that sweeps all sessions for proactive opportunities
- `_proactive_sweep()` / `_run_proactive()` — per-session evaluation with idle guards and error isolation
- Proactive callback mechanism: `proactive_callback(session_key, user_id, message)` for channel delivery
- `OpenRookApp` starts proactive loop as background task when `proactive_enabled=True`
- Proactive loop cleanly cancelled on shutdown

### Debug / observability (`runtime/debug/api.py`)
- Full proactive trace serialization: triggers (source, description, intensity), action taken, suppressed reasons, limits applied
- Integrated alongside existing tool_trace, task_trace, tool_summary
- Both action and suppression visible — easy to understand why proactive behavior did or did not occur

### Constraints
- No open-ended self-directed loops
- Max proactive actions per session (default 3)
- Cooldown between proactive actions (default 5 min)
- Idle threshold before any proactive check (default 5 min)
- Energy floor: too tired to be proactive (energy < 0.15)
- No multi-agent behavior
- All output generated through OpenRook cognitive pipeline

### Tests
- 52 new tests in `tests/test_agentic_tools_phase8.py`
- Coverage: types, trigger collection, trigger scoring, action selection, full evaluation, bound enforcement, pipeline integration, proactive count tracking, self-observation recording, debug serialization, runtime config, session manager callback, regression
- Full suite: 1079 tests passing

---

## Unreleased

### Runtime and web integration hardening
- Web interface now routes `/chat`, `/debug`, `/session/end`, `/rest`, and `/ws`
  through `SessionManager` by `user_id` + `chat_id` instead of a shared global pipeline
- Runtime now wires builtin tool executors on the real app/session path via `runtime/tools.py`
- `UserSession`/`SessionManager` run synchronous pipeline work on a dedicated thread pool
  rather than the event loop default executor
- Session engine snapshots now persist unresolved items and restore them correctly
- Spike memories are no longer duplicated on `end_session()`
- `CognitivePipeline` is explicitly single-user/session scoped; evals and tests now use
  separate pipelines where cross-user isolation is required

### Safety and test harness
- `shell.run_command` is categorized as destructive and no longer uses `shell=True`
- Tool summaries no longer leak raw tool output back into generator context
- FastAPI interface/debug tests no longer depend on `TestClient` under the conda env;
  they call endpoint functions directly with async fixtures instead

### Validation
- Full suite passes in `conda activate venv`: `1210 passed`

---

## v0.16.0 — 2026-04-02 (Agentic Tools Phase 7: multi-step task planning)

Adds bounded multi-step task planning and task memory — OpenRook can now decompose compound requests into ordered steps, execute them sequentially, and couple task outcomes back into emotion, memory, and self-model.

### Task data model (`core/types.py`)
- `TaskStatus` enum: pending, in_progress, completed, failed, blocked
- `TaskStep` dataclass: single step with tool_name, arguments, result, observation, timing
- `TaskPlan` dataclass: bounded plan (max 5 steps) with goal, progression, persistence_drive
- `TaskTrace` dataclass: debug trace for plan execution (steps executed/succeeded/failed, latency, outcome)
- `ToolTrace.task_trace` field: links task traces to existing tool debug infrastructure

### Bounded planner (`core/task_planning.py`)
- `detect_multi_step_intent()`: heuristic detection of compound requests ("X and then Y", "first X, then Y")
- `execute_plan()`: sequential step execution through existing ToolExecutor, bounded by max_steps_per_turn
- Persistence-driven failure handling: low persistence_drive → plan blocks on first failure; high → continues
- `is_continue_request()` / `is_status_request()`: detect follow-up queries for active plans
- `summarize_plan_status()`: human-readable plan progress summary
- All detection and planning is deterministic — zero LLM calls

### Tool loop integration (`core/dual_process/tool_loop.py`)
- `run_tool_loop()` now accepts optional `active_plan` for cross-turn plan continuation
- Multi-step detection runs before single-step: compound messages create plans
- Arbiter checks first step's category before approving the plan
- Continue/status requests route to active plan instead of new intent detection
- Plan results collected into ToolTrace for unified memory coupling

### Task memory coupling (`core/tool_memory.py`)
- `create_task_unresolved_item()`: blocked/incomplete plans create resolution tension (task_blocked, task_incomplete)
- `derive_task_self_observations()`: multi-step behavior feeds self-model (methodical, persistent, frustrated, hesitant, reckless)
- `create_task_long_term_entry()`: salient plans (failures, blocks, destructive steps) persist to long-term memory

### Pipeline integration (`pipeline.py`)
- `_active_task_plan`: session-scoped task state, passed to tool loop each turn
- Step 11d: task memory coupling after tool execution — unresolved items, self-observations, long-term writes
- Terminal plans auto-cleared from session state
- `end_session()` clears active task plan alongside conversation history
- `DebugState.task_trace` field for observability

### Debug API (`runtime/debug/api.py`)
- Task trace serialization: plan (id, goal, status, steps, progress), execution stats, outcome
- Step-level detail: tool_name, description, status, success/error
- Integrated alongside existing tool_trace and tool_summary

### Tests
- 58 new tests in `tests/test_agentic_tools_phase7.py`
- Coverage: task types, multi-step detection, follow-up detection, plan execution, persistence-driven failure handling, emotional deltas, tool loop integration, task memory coupling, resolution coupling, self-model coupling, long-term memory, pipeline integration, debug serialization, regression
- Full suite: 1027 tests passing

---

## v0.15.0 — 2026-04-02 (Agentic Tools Phase 6: richer tools)

Expands the tool layer with browser automation, calendar, and richer web retrieval. Total registered builtins: 18 (was 9).

### Browser automation (`tools/builtin/browser.py`)
- `BrowserProvider` protocol with `NullBrowserProvider` default
- 5 tools: `browser.open_url`, `browser.get_page_text`, `browser.click`, `browser.fill`, `browser.screenshot`
- Categories: open/get/screenshot = READ_ONLY, click = EXTERNAL_ACTION, fill = WRITE
- Page text truncated at 10,000 chars to prevent memory bloat
- Pluggable — any Playwright/Selenium backend can implement the protocol

### Calendar (`tools/builtin/calendar.py`)
- `CalendarProvider` protocol with `NullCalendarProvider` default
- `CalendarEvent` dataclass for normalized event representation
- 3 tools: `calendar.list_events` (READ_ONLY), `calendar.create_event` (WRITE), `calendar.delete_event` (DESTRUCTIVE)
- Pluggable — any Google Calendar/Outlook/iCal backend can implement the protocol

### Richer web retrieval (`tools/builtin/web_search.py`)
- Added `extract_text` method to `WebProvider` protocol
- New `web.extract_text` capability — fetches and returns cleaned body text
- Bounded at 5,000 chars with truncation indicator
- Total web tools: search, fetch, extract_text

### Tool loop patterns (`core/dual_process/tool_loop.py`)
- Added heuristic patterns for browser: "browse to", "open in browser", "screenshot of", "take a screenshot"
- Added heuristic patterns for calendar: "show events for", "check calendar", "what's on", "create event"
- Added patterns for web.extract_text: "extract text from", "get readable text of"
- New extractors: `date`, `title_date`

### Registration (`tools/__init__.py`)
- `register_builtins()` now accepts optional `browser_provider` and `calendar_provider`
- All 18 tools registered in one call, no special-case paths

### Tests
- 51 new tests in `tests/test_agentic_tools_phase6.py`
- Updated Phase 1 test for new tool count (9 → 18)
- Full suite: 969 tests passing

---

## v0.14.0 — 2026-04-02 (Agentic Tools Phase 5: MCP bridge)

MCP tools are now first-class participants in OpenRook cognition — same ToolCapability, same appraisal, same memory coupling as builtins.

### MCP client abstraction (`tools/mcp/client.py`)
- `MCPClient` protocol: `discover_tools()` → `list[MCPToolInfo]`, `call_tool()` → `MCPCallResult`
- `MCPToolInfo` dataclass: name, description, input_schema, server_name
- `MCPCallResult` dataclass: content, is_error, error_message, metadata
- `NullMCPClient`: safe default when no MCP server is configured (returns empty/errors)
- Protocol is `runtime_checkable` — any transport implementation is pluggable

### MCP adapter (`tools/mcp/adapter.py`)
- `MCPAdapter`: discovers MCP tools and converts to ToolCapability + handler functions
- `infer_category()`: deterministic category assignment from tool name/description keywords
  - READ_ONLY: get, list, read, search, fetch, query, find, show, view...
  - WRITE: create, write, update, set, add, put, edit, modify...
  - DESTRUCTIVE: delete, remove, drop, destroy, purge, clear...
  - EXTERNAL_ACTION: send, post, publish, notify, email, trigger...
  - Unknown tools default to EXTERNAL_ACTION (treated cautiously by arbiter)
- Namespaced tool names: `mcp.{server_name}.{tool_name}` (e.g., `mcp.calendar.list_events`)
- `mcp_backed=True` and `requires_network=True` flags set automatically
- Handler functions capture MCPClient via closure; all exceptions normalized to ToolResult

### Registration (`tools/mcp/adapter.py` + `tools/__init__.py`)
- `register_mcp_tools(client, registry, executor, server_name)` — one-call registration
- Multiple MCP servers can coexist (different namespaces)
- Builtin and MCP tools share the same ToolRegistry and ToolExecutor
- `MCPClient` and `register_mcp_tools` re-exported from `tools` package

### Cognitive invariants preserved
- MCP tools go through the same arbiter, appraisal, memory coupling, and debug path
- No separate MCP planning path or agent behavior
- Inner dialogue / tool loop treats MCP tools identically to builtins

### Tests
- 45 new tests in `tests/test_agentic_tools_phase5.py`
- Full suite: 918 tests passing

---

## v0.13.0 — 2026-04-02 (Agentic Tools Phase 4: runtime debug integration)

Full observability for tool-aware turns through the runtime debug API.

### Debug serialization fixes (`runtime/debug/api.py`)
- Intent serialization now includes all fields: `expected_outcome`, `clarification_threshold`, `persistence_drive` (previously missing)
- Observation serialization now includes `continue_tool_loop` (previously missing)
- API version bumped to 0.9.0

### Compact tool summary
- `tool_summary` block added to debug output for quick inspection:
  - `tool_used`, `tools_executed`, `last_tool_name`, `last_tool_success`, `decision`, `loop_count`
- Returns `null` on non-tool turns or when no intents were proposed
- `_build_tool_summary()` helper extracted for testability

### Debug output structure (tool turns)
- `tool_trace` — proposed intents (all 10 fields), final decision, executed results, observations (all 6 fields), loop count
- `action_variables` — all 5 derived variables (risk_tolerance, action_urgency, clarification_threshold, persistence_drive, autonomy_bias)
- `tool_memory_effects` — short-term recorded, long-term written, self-observations, unresolved items, trust delta
- `tool_summary` — compact at-a-glance block
- All fields null/absent on non-tool turns; JSON-serializable

### Tests
- 33 new tests in `tests/test_agentic_tools_phase4.py`
- Full suite: 873 tests passing

---

## v0.12.0 — 2026-04-02 (Agentic Tools Phase 3: memory and self-model coupling)

Tool episodes now persist into memory, self-model, and unresolved tension — making tool behavior part of OpenRook's ongoing identity and emotional history.

### Tool memory coupling (`core/tool_memory.py`)
- `create_tool_event()` — creates EmotionalEvent for short-term memory from tool results
- `is_salient_episode()` — determines if a tool episode warrants long-term persistence
  - Always salient: destructive actions, failures, repeated failures (≥2), strong certainty/valence shifts
- `create_long_term_entry()` — builds LongTermEntry with compact summary (max 200 chars)
  - Failures stored with high confidence (0.9) and spike=True (bypass threshold)
  - Destructive success gets cautious negative valence (-0.1)
- `derive_tool_self_observations()` — extracts behavioral traits from tool outcomes
  - Success: methodical (read/cognitive), decisive (destructive), technically_competent
  - High-risk write/destructive: reckless
  - Failure: frustrated; repeated failure: persistent
  - Clarify decision: hesitant; refuse/defer: avoidant
  - Capped at 3 observations per turn
- `create_tool_unresolved_item()` — creates UnresolvedItem from tool failures
  - Sources: tool_failure (decay 0.08), blocked_action (decay 0.05), incomplete_task (decay 0.10)
  - Intensity scales with failure count
- `compute_tool_trust_delta()` — conservative trust effects
  - Successful read/cognitive: +0.01
  - Failed destructive or reckless failure: -0.03
  - All other outcomes: 0.0 (neutral)
- `ToolMemoryEffects` dataclass for debug visibility

### Pipeline integration (`pipeline.py`)
- Step 11c: Tool memory coupling runs after tool loop execution
- Short-term memory records for every tool execution
- Salient episodes written to long-term memory (SQLite)
- Self-observations fed to SelfProfileManager after each tool result
- Unresolved items from failures added to resolution modulator
- Trust deltas applied directly to person profile and persisted
- `tool_memory_effects` field added to DebugState

### Debug API (`runtime/debug/api.py`)
- `tool_memory_effects` serialized in `_debug_to_dict()` with all fields

### Tests
- 55 new tests in `tests/test_agentic_tools_phase3.py`
- Full suite: 840 tests passing

---

## v0.11.0 — 2026-04-02 (Agentic Tools Phase 2: cognitive tool loop)

Integrates tool use into cognition. The pipeline can now decide between direct response and tool use, execute a bounded tool loop, appraise the result, and continue to generation.

### Tool-aware deliberation bridge (`core/dual_process/tool_loop.py`)
- `detect_tool_intent()` — heuristic keyword matching for obvious action requests (filesystem, shell, web)
- `make_tool_decision()` — deterministic action arbiter using ActionVariables + tool category + trust
  - Four outcomes: execute, clarify, defer, refuse
  - Destructive + low risk tolerance → refuse
  - Low autonomy bias → clarify
  - Write/destructive + high clarification threshold → clarify
  - Very low urgency → defer
- `run_tool_loop()` — full cognitive bridge: derive action vars → detect intent → decide → execute → appraise → apply deltas
- Bounded loop: default max 2 executions, hard cap 3
- Returns `ToolLoopResult` with trace, action variables, and generator-ready summary

### Tool outcome appraisal (`core/tool_appraisal.py`)
- `appraise_tool_result()` — maps ToolResult → ToolObservation with emotional deltas
- Success: certainty +0.08, valence +0.02, energy -0.01, resolution -0.05
- Empty output: certainty -0.06, resolution +0.05
- Execution error: arousal +0.08, valence -0.08, certainty -0.10, resolution +0.10
- Environment block (permission denied): arousal +0.05, certainty -0.05, resolution +0.06
- Destructive success: arousal +0.04, energy -0.03, self-observation "decisive"
- Self-observations: "methodical" (read success), "decisive" (destructive), "frustrated" (error), "hesitant" (block)

### Pipeline integration (`pipeline.py`)
- Optional `tool_executor` parameter on CognitivePipeline — when None, tool loop is skipped entirely
- Tool loop inserted after contradiction check (step 11), before defense mechanisms (step 12)
- Emotional deltas from tool appraisal applied directly to engine state
- Tool context summarized for generator (never raw output) via `tool_context_summary`
- No full pipeline recursion after tool results — lightweight appraisal loop only
- `tool_loop` timing added to `stage_timings_ms`

### Debug integration
- `DebugState.action_variables: ActionVariables | None` — derived action variables per turn
- `DebugState.tool_trace` populated on tool-involved turns (proposed intents, decision, results, observations, loop_count)
- `_debug_to_dict()` serializes tool_trace and action_variables for the runtime debug API

### Generator changes
- `PipelineContext.tool_context_summary` — summarized tool execution context
- Generator builds "Tool Execution Results" section from summary
- `{tool_context}` placeholder added to generator.md prompt template
- Generator instruction: "Do not echo raw output verbatim — summarize and contextualize"

### Testing
- 785 tests total (43 new Phase 2 tests)
- `TestDetectToolIntent` (10): conversational skip, read_file, list_dir, search_text, run_command, web_search, fetch, delete, unavailable tool, cat
- `TestMakeToolDecision` (7): execute read-only, refuse destructive, clarify low autonomy, clarify write+high threshold, defer low urgency, execute write normal, rationale included
- `TestToolAppraisal` (6): success read, empty output, failure, destructive success, permission denied, failure resolution
- `TestToolLoop` (7): no intent, successful execution, failed changes state, action vars populated, non-execute decision, bounded loop, intent gets action vars
- `TestPipelineToolIntegration` (5): no executor, direct response, tool turn trace, timing, failed tool, existing behavior preserved
- `TestDebugStateSerialization` (4): action vars field, with/without tool_trace, full pipeline serializable
- `TestGeneratorToolContext` (2): no tool context, tool context in prompt
- Zero regressions

---

## v0.10.0 — 2026-04-02 (Agentic Tools Phase 1: builtin execution layer)

Builtin tool implementations and execution orchestrator. No pipeline behavioral changes yet.

### Tool executor (`tools/executor.py`)
- `ToolExecutor` class: thin lookup → call → normalize orchestrator
- Accepts a `ToolRegistry` for capability lookup and per-name handler binding
- All failures (unknown tool, missing handler, handler exception) normalized into structured `ToolResult`
- Latency tracked via `time.perf_counter` and set on every result

### Filesystem tool (`tools/builtin/filesystem.py`)
- 6 operations: `fs.read_file`, `fs.list_dir`, `fs.search_text`, `fs.glob_paths`, `fs.write_file`, `fs.delete_path`
- Read bounded to 1 MB, search bounded to 100 matches
- Regex-based text search across files with line numbers
- Write creates parent directories, delete handles files and directories
- Each operation registered as a `ToolCapability` with category (READ_ONLY / WRITE / DESTRUCTIVE)

### Shell tool (`tools/builtin/shell.py`)
- `shell.run_command(cmd, cwd=None, timeout_seconds=30)`
- Captures stdout, stderr, exit code via `subprocess.run`
- Timeout and OSError normalized into `ToolResult`
- Category: WRITE

### Web search/fetch tool (`tools/builtin/web_search.py`)
- `web.search(query, limit=5)` and `web.fetch(url)`
- Pluggable `WebProvider` protocol for testability
- `NullWebProvider` default (errors until configured)
- `create_handlers(provider)` factory for binding a provider
- Category: READ_ONLY, `requires_network=True`

### Registration helper (`tools/__init__.py`)
- `register_builtins(registry, executor, web_provider=None)` wires all 9 builtin tools
- Single call registers capabilities + handlers for filesystem, shell, and web

### Testing
- 742 tests total (45 new Phase 1 tests)
- `TestExecutor` (5): success, unknown tool, no handler, exception normalized, latency
- `TestFilesystemReadFile` (3): existing, missing, directory
- `TestFilesystemListDir` (3): entries, missing, empty
- `TestFilesystemSearchText` (5): matches, no matches, single file, invalid regex, missing path
- `TestFilesystemGlobPaths` (3): match, no match, not a dir
- `TestFilesystemWriteFile` (3): new, parent dirs, overwrite
- `TestFilesystemDeletePath` (3): file, directory, missing
- `TestShellRunCommand` (6): success, non-zero exit, stderr, timeout, cwd, default timeout
- `TestWebSearch` (7): fake provider, limit, no results, fetch, null provider, error normalized, default handlers
- `TestBuiltinRegistration` (5): names, count, categories, end-to-end, custom provider
- `TestExecutorFilesystemIntegration` (2): write-read roundtrip, write-list-delete cycle
- Zero regressions

---

## v0.9.0 — 2026-04-02 (Agentic Tools Phase 0: types, traces, registry)

Foundation for agentic tool use. Types, action-variable derivation, tool registry, and debug trace wiring. No execution, no pipeline behavioral changes.

### Tool data model (`core/types.py`)
- `ToolCategory` enum: READ_ONLY, WRITE, DESTRUCTIVE, EXTERNAL_ACTION, COGNITIVE
- `ToolCapability`: registered tool description (name, category, arg_schema, streaming, network, MCP flags)
- `ToolIntent`: cognitive action object with urgency, risk_tolerance, autonomy_bias, clarification_threshold, persistence_drive, confidence
- `ToolDecision`: arbiter output (execute / clarify / defer / refuse)
- `ToolResult`: structured execution output (success, error, metadata, latency, side effects)
- `ToolObservation`: cognitively appraised tool result (emotional deltas, self-observation, unresolved item, loop continuation)
- `ToolTrace`: full debug trace (proposed intents, final decision, results, observations, loop count)
- `ActionVariables`: turn-level derived values for action shaping

### Action-variable derivation (`core/action_variables.py`)
- `derive_action_variables(state, trust, defense_active)` — pure math, zero LLM calls
- Five derived variables: risk_tolerance, action_urgency, clarification_threshold, persistence_drive, autonomy_bias
- Shaping rules per Section 8: arousal→urgency, certainty→autonomy, energy→persistence, resolution→persistence, trust→risk, defense→caution
- All values clamped to [0, 1]

### Tool registry (`tools/registry.py`)
- `ToolRegistry` class: register(), get(), list_tools(category=), names(), len, contains
- Category-filtered listing
- Overwrite-on-duplicate semantics

### Debug integration (`pipeline.py`)
- `DebugState.tool_trace: ToolTrace | None = None` — safe default, no behavioral change
- `ToolTrace` imported in pipeline

### Package structure
- `tools/__init__.py` — package marker
- `tools/types.py` — thin re-export layer (source of truth remains `core/types.py`)

### Testing
- 697 tests total (47 new Phase 0 tests)
- `TestToolCategory` (2): enum values, string enum
- `TestToolCapability` (2): minimal and full construction
- `TestToolIntent` (2): defaults, custom values
- `TestToolDecision` (3): execute, clarify, with intent
- `TestToolResult` (2): success, failure
- `TestToolObservation` (2): defaults, with unresolved item
- `TestToolTrace` (2): empty, populated
- `TestActionVariables` (2): defaults, clamping
- `TestDeriveActionVariables` (16): all shaping rules, both extremes, clamping
- `TestToolRegistry` (9): empty, register/get, contains, list/filter, overwrite, sorted names
- `TestDebugStateToolTrace` (4): default None, v2 fields intact, set trace, pipeline compat
- `TestToolsTypesReexport` (1): re-export identity check
- Zero regressions

---

## v0.8.2 — 2026-04-02 (Runtime backend + session-state cleanup)

Closes the remaining runtime gaps after the pre-merge review.

### Fix 1: Session-specific hot-state persistence (`runtime/config.py`, `runtime/sessions/manager.py`)
- Engine state now persists per **session_key** instead of one shared `engine_state.json` per user
- Hot state files live under `data/{platform}_{user_id}/sessions/{chat_id}.json`
- Different chat contexts for the same user no longer overwrite one another on shutdown
- Legacy per-user `engine_state.json` is still restored once as a backward-compatible fallback

### Fix 2: Real OpenAI-compatible runtime backend (`runtime/llm/backend.py`, `runtime/config.py`, `runtime_config.yaml`)
- Added `OpenAICompatibleLLMBackend` with sync `generate(system_prompt, user_message)` semantics
- `RuntimeConfig` now supports `llm_backend`, `llm_base_url`, `llm_model`, and `llm_api_key`
- `create_llm_backend(config)` now supports:
  - `mock`
  - `minimax`
  - `openai_compatible`
  - `auto` → prefers local OpenAI-compatible config, otherwise MiniMax, otherwise Mock
- `runtime_config.yaml` now documents local vLLM / OpenAI-compatible settings

### Fix 3: Debug API naming sync (`runtime/debug/api.py`, tests/docs)
- Debug routes now consistently refer to `session_key`, not `rel_key`
- Reset responses now return `session_key`
- Runtime docs/tests now match the implemented route contract

### Testing
- `pytest --collect-only -q` → `650 tests collected`
- `tests/test_runtime_config.py` → `21 passed`
- Async runtime-focused pytest slices still behave inconsistently in this runner, so broader verification here is based on code inspection plus updated regression tests

---

## v0.8.1 — 2026-04-02 (Runtime pre-merge fixes)

Five pre-merge fixes closing spec gaps in the OpenRook Runtime.

### Fix 1: Session identity semantics (`runtime/sessions/manager.py`, `user_session.py`)
- Sessions now keyed by **session_key** (`platform:user_id:chat_id`), not rel_key
- DM and group-chat contexts for the same user get separate active sessions
- Relationship state (DB, engine_state.json) still keyed by **rel_key** (`platform:user_id`)
- Per-user `asyncio.Lock` serializes pipeline access across chat contexts for the same user
- `UserSession` gains `session_key`, `_user_lock`, `_processing` fields
- Debug API listing now includes both `session_key` and `rel_key` fields

### Fix 2: Config-driven LLM backend (`runtime/config.py`, `runtime/llm/backend.py`, `main.py`)
- `RuntimeConfig.from_yaml(path)` classmethod loads `runtime_config.yaml` at startup
- `main.py` now loads config from YAML instead of using defaults
- `RuntimeConfig` gains `llm_backend` ("auto"/"minimax"/"mock") and a provider key field
- `create_llm_backend(config)` uses config for backend selection, falls back to env var
- `runtime_config.yaml` updated with `llm_backend`, provider key, and `console_enabled` fields

### Fix 3: Config-driven channel startup (`runtime/app.py`, `runtime/config.py`)
- `RuntimeConfig` gains `console_enabled: bool = True`
- `OpenRookApp.run()` starts console only when `console_enabled=True`
- Headless mode: when console disabled, blocks on `_shutdown_event.wait()`
- Signal handler sets `_shutdown_event` for both console and headless modes
- Telegram-only runtime works without console

### Fix 4: Inactivity timeout semantics (`runtime/sessions/manager.py`, `user_session.py`)
- Idle timer resets on message **acceptance** (enqueue), not only after processing completes
- `_timeout_evict` checks `_processing` flag and queue state before evicting
- Sessions with in-flight work or queued messages are never evicted — timer reschedules
- `UserSession.send()` updates `last_activity` on enqueue
- `UserSession._processing` flag set during pipeline.process()

### Fix 5: Docs sync
- CHANGELOG.md, `docs/internal/CLAUDE.md`, README.md updated to match final implementation
- Design doc (`docs/internal/OPENROOK_RUNTIME_DESIGN_REVISED.md`) left as-is — it is a pre-implementation spec; intentional deviations documented in `docs/internal/CLAUDE.md`

### Testing
- 643 tests total (26 new)
- `TestSessionIdentitySeparation` (5): DM/group separation, independent state, shared storage, per-user lock
- `TestConfigFromYaml` (7): full load, missing/empty/partial files, unknown keys, allowlist
- `TestBackendSelection` (5): mock forced, auto fallback, env var, no config
- `TestChannelConfig` (5): console enabled/disabled, headless, from_yaml
- `TestTimeoutSemantics` (4): in-flight guard, queued guard, true inactivity, acceptance reset
- All existing tests updated for session_key keying
- Zero regressions

---

## v0.8.0 — 2026-04-02 (Phase 4: Runtime debug API)

Session-aware debug API replacing the old single-pipeline debug model.

### Debug API (`runtime/debug/api.py`)
- `GET /sessions` — list active sessions with rel_key, user_id, idle_seconds, queue_size, has_debug
- `GET /sessions/{rel_key}/debug` — per-user debug: live modulators, emotion label, memory counts, unresolved items, full last_turn debug snapshot
- `POST /sessions/{rel_key}/reset` — evict session (digest + persist + close)
- Reads from SessionManager — no separate pipeline, no global state
- 404 for non-existent sessions on both debug and reset endpoints

### Debug state capture (`runtime/sessions/user_session.py`)
- `last_debug: DebugState` stored on UserSession after each `process()` call
- Full v1/v2 debug fields preserved in serialization: contagion, event classification, profiles, contradictions, anticipation, inner dialogue trace, defense activation, stage timings

### Config + wiring
- `RuntimeConfig` gains `debug_host` (default `127.0.0.1`) and `debug_port` (default `8077`)
- `runtime_config.yaml` updated with debug section
- Debug server runs as background uvicorn task in OpenRookApp
- Graceful shutdown stops debug server alongside channels

### Testing
- 617 tests total (15 new debug API tests)
- `TestSessionListing` (4): empty, lists active, field validation, has_debug flag
- `TestPerUserDebug` (5): live state, last_turn, v2 fields, 404, modulator reflection
- `TestPerUserReset` (3): eviction, 404, removed from listing
- `TestSessionIsolation` (3): different states, reset isolation, correct last_turn per user
- Zero regressions

---

## v0.7.0 — 2026-04-02 (Phase 3: Timeouts, shutdown, DB safety)

Timer-driven inactivity, graceful shutdown, and shared DB hardening.

### Timer-driven inactivity timeout (`runtime/sessions/manager.py`)
- Per-session idle timer via `loop.call_later` — fires eviction automatically
- No dependence on future incoming messages (spec requirement)
- Timer resets on each message completion
- Each session has its own independent timer
- Eviction on timeout: digest session, save state, close pipeline

### Graceful shutdown
- `_accepting` flag: set to False on shutdown, rejects new messages immediately
- Shutdown sequence: stop intake → cancel all idle timers → drain active queues → persist state → close
- In-progress pipeline work completes before session close (no data loss)

### Backpressure enforcement
- `max_queue_per_user`: raises RuntimeError with "queue full" when exceeded
- `max_active_sessions`: raises RuntimeError with "limit reached" for new users at capacity
- Existing users with active sessions are never blocked by session limit
- Evicting a session frees the slot for new users

### Shared DB WAL mode + busy timeout (`core/profiles/base.py`)
- `ProfileStore` gains `wal_mode: bool = False` parameter
- When `wal_mode=True`: `PRAGMA journal_mode=WAL` + `PRAGMA busy_timeout=5000`
- Pipeline enables WAL automatically when `self_db_path` is provided (shared mode)
- Per-user DBs remain on default journal mode (single writer, no contention)
- In-memory DBs ignore WAL flag

### Unresolved items — in-memory only
- Unresolved items are NOT persisted in engine_state.json (by design)
- They reset on session restart — documented explicitly per spec requirement

### Testing
- 602 tests total (20 new Phase 3 tests, 1 updated)
- `TestInactivityTimeout` (4): auto-eviction, state persistence, timer reset, independent timers
- `TestGracefulShutdown` (5): persist all, stop intake, evict all, cancel timers, drain in-progress
- `TestBackpressure` (4): queue full, session limit, eviction frees slot, existing user not blocked
- `TestSharedDBSafety` (6): WAL enabled, busy timeout set, no WAL default, memory ignores WAL, pipeline shared WAL, concurrent writes
- `TestUnresolvedItemsPersistence` (1): not in saved state
- Updated `test_evict_idle` — now verifies timer-driven eviction (not passive sweep)
- Zero regressions

---

## v0.6.0 — 2026-04-02 (Phase 2: Telegram channel)

Telegram adapter with allowlist, dedupe, typing indicators, and commands.

### Telegram channel (`runtime/channels/telegram.py`)
- Long-polling loop via httpx (`TelegramClient`)
- Allowlist by numeric Telegram user ID (empty = allow all)
- Per-update dedupe with TTL cache (`DedupeCache`) — prevents duplicate state updates
- Typing indicators resent every 4 s while OpenRook processes, cancelled on response
- Text messages only — photos/stickers/etc silently ignored
- Commands: `/status` (show modulators), `/reset` (digest + evict session), `/debug` (placeholder), `/start` (greeting)
- Bot-name suffix stripped from commands (`/status@MyBot` → `/status`)

### Config updates
- `RuntimeConfig` gains `telegram_token`, `telegram_allowlist`, `telegram_poll_timeout`, `dedupe_ttl`
- `TelegramConfig` dataclass for channel-specific settings
- `runtime_config.yaml` updated with Telegram section

### App wiring (`runtime/app.py`)
- Telegram channel starts as background task if `telegram_token` is set
- Graceful shutdown stops Telegram polling + console + all sessions

### Testing
- 582 tests total (26 new Telegram tests)
- `TestDedupeCache` (5): TTL expiry, mark/check, independence
- `TestMessageNormalization` (5): text extraction, non-text ignored, missing fields, user_id as string
- `TestAllowlist` (3): allowed/rejected users, empty allowlist
- `TestDedupe` (3): duplicate dropped, different IDs processed, TTL expiry allows reprocessing
- `TestCommands` (7): /status with/without session, /reset evicts, /debug, unknown, @bot suffix, /start
- `TestTypingIndicator` (3): sent during processing, stops after response, not sent for commands
- Zero regressions

---

## v0.5.0 — 2026-04-02 (Phase 1: Console runtime)

First runtime layer around OpenRook. Console-only. OpenRook remains synchronous — the runtime wraps it with async lifecycle management.

### Session manager (`runtime/sessions/manager.py`)
- Lazy session creation on first message per relationship key (`platform:user_id`)
- Backpressure: `max_active_sessions=10`, `max_queue_per_user=3`
- `evict_session()` — drain queue, end session, save state, close pipeline
- `evict_idle()` — evict sessions past timeout threshold
- `shutdown()` — graceful drain of all active sessions

### Per-user serialization (`runtime/sessions/user_session.py`)
- Each user session has an `asyncio.Queue` and a background worker task
- Worker calls `asyncio.to_thread(pipeline.process, ...)` — one message at a time
- Different users CAN process concurrently (separate workers, separate threads)

### State persistence (`runtime/sessions/persistence.py`)
- `save_engine_state()` — atomic write (tmp + rename) of modulator snapshot + timestamp
- `load_engine_state()` — read back from JSON
- Saved on session eviction and shutdown
- Restored with elapsed decay on session creation (via `pipeline.restore_state()`)

### Console channel (`runtime/channels/console.py`)
- `asyncio.to_thread(input, ...)` for non-blocking stdin reads
- Routes through session manager with `platform=console`
- `/quit` and `/exit` commands

### Runtime config (`runtime/config.py`, `runtime_config.yaml`)
- `RuntimeConfig` dataclass with data_dir, queue/session limits, timeout
- Helper methods for per-user paths and shared DB path

### LLM backend factory (`runtime/llm/backend.py`)
- `create_llm_backend()` — returns MiniMax client or MockLLMBackend
- One backend per pipeline (thread safety — `requests.Session` is not thread-safe)

### App orchestrator (`runtime/app.py`, `main.py`)
- `OpenRookApp` wires session manager + console channel
- Signal handler for SIGINT/SIGTERM → graceful shutdown
- Entry point: `python main.py`

### Identity keys (per spec section 6.0)
- Relationship state key: `platform:user_id` (e.g., `console:user`)
- Session state key: `platform:user_id:chat_id` (e.g., `console:user:direct`)
- Data directory: `data/{platform}_{user_id}/` (colon-safe)

### Storage layout
- `data/{platform}_{user_id}/openrook.db` — per-user OpenRook database
- `data/{platform}_{user_id}/engine_state.json` — modulator snapshot
- `data/shared/self_model.db` — shared self-model across all users

### Testing
- 556 tests total (21 new runtime tests)
- Console end-to-end: message → session manager → pipeline → response
- Per-user serialization: concurrent messages never overlap; different users CAN overlap
- State save/load: JSON round-trip, atomic writes, directory creation
- Restart restore: reload from disk with elapsed decay applied
- Session lifecycle: max sessions enforced, queue backpressure, idle eviction, shutdown
- Identity keys: correct format, filesystem-safe directory names
- Shared self-model: observations visible across user pipelines
- Zero regressions

---

## v0.4.0 — 2026-04-02 (Phase 0: Runtime embedding)

Mandatory OpenRook-side changes to support the OpenRook Runtime. No external behavior changes.

### EmotionalEngine.restore()
- `restore(snapshot, saved_at=None)` restores modulators from a dict snapshot
- If `saved_at` (unix timestamp) is provided, elapsed wall-clock time is computed and decay is applied before use
- `CognitivePipeline.restore_state()` convenience wrapper added

### CognitivePipeline.close()
- Closes all database connections (long-term memory, profile stores, person profiles, topic profiles)
- Safe to call multiple times (idempotent)

### Shared vs per-user storage split
- New `self_db_path` parameter on `CognitivePipeline.__init__`
- Per-user storage (`db_path`): long-term memories, person profiles, person observations, topic profiles
- Shared storage (`self_db_path`): self-model observations, defense events
- When `self_db_path` is None, falls back to `db_path` (backward compatible)
- Two separate `ProfileStore` instances: `_person_profile_store` (per-user) and `_self_profile_store` (shared)
- Two `ContradictionDetector` instances: `_person_contradiction` and `_self_contradiction`

### Schema version support
- `core/schema.py`: `SCHEMA_VERSION = 1`, `ensure_schema_version(conn)`, `SchemaVersionError`
- `schema_version` table added to all SQLite databases (ProfileStore, LongTermMemory, PersonProfileManager, TopicProfileManager)
- Unknown future schema versions fail loudly with `SchemaVersionError`
- Older versions migrate forward (no migrations yet — just version bump)

### Testing
- 535 tests total (26 new Phase 0 tests)
- `test_phase0.py`: restore behavior, elapsed decay, close(), shared self-profile isolation, schema version checks
- Zero regressions

---

## v0.3.6 — 2026-04-02 (Spike-only turns back to 1 call)

### What changed
- Spike-only unresolved tension no longer triggers inner dialogue in [`core/dual_process/inner_dialogue.py`](./core/dual_process/inner_dialogue.py)
- High-arousal hostile turns like `"I hate you"` now stay on the generator path instead of paying an extra fast-path call
- LLM self-check no longer escalates just because a defense activated; it now stays reserved for extreme intensity, contradictions, or dialogue deadlock
- Added a new regression test that locks in the exact bug: spike-only hostility should stay at 1 LLM call
- Updated call-budget comments/docs to match the new runtime behavior

### Why
- The previous spike-only fix handled calm follow-up turns, but hostile spike turns still paid extra latency on the same turn
- Defense activation from residual arousal was also still forcing an unnecessary LLM self-check on later calm turns
- In practice this meant the web UI still felt slow exactly when emotionally charged state updates happened

### Testing
- 509 tests collected
- 489 non-interface tests passed in this runner
- `tests/test_interface.py` remains unchanged but still hangs under this tool's `TestClient` harness

---

## v0.3.5 — 2026-04-02 (Sticky-spike fix + self-check tightening + timing)

### Fix: sticky inner-dialogue activation after spikes
- `InnerDialogue.deliberate()` now accepts `current_event_intensity` parameter
- `_max_rounds()` checks both event intensity and unresolved item sources
- If `current_event_intensity < 0.4` and all unresolved items are spike-sourced → skip (0 rounds)
- Non-spike unresolved items (contradiction, deadlock, topic) still trigger deliberation
- Prevents calm follow-up turns from paying 3x latency after a hostile spike

### Tighter LLM self-check gating
- New `_should_use_llm_self_check()` helper in pipeline
- LLM self-check fires only when: `intensity > 0.85`, contradictions present, deadlock reached, or defense activated
- Previously: any `intensity > 0.7` triggered LLM self-check

### Timing instrumentation
- `stage_timings_ms` added to `DebugState` with per-stage millisecond timings
- Timed stages: anticipation, contagion, event_classification, memory_retrieval, inner_dialogue, generator, self_check, total
- Exposed in `/chat` debug payload via `stage_timings_ms` field

### Testing
- 508 tests total (5 new regression tests)
- `test_calm_turn_uses_1_call` — calm message = 1 LLM call
- `test_hostile_turn_may_use_extra_calls` — hostile turns may use more
- `test_calm_after_spike_skips_dialogue_and_llm_self_check` — spike residue doesn't trigger dialogue on calm follow-up
- `test_calm_with_non_spike_unresolved_may_deliberate` — contradiction/deadlock unresolved items still trigger dialogue
- `test_stage_timings_present` — all timing keys present and valid
- Zero regressions

---

## v0.3.4 — 2026-04-02 (Inner dialogue → resolution-gated only)

### Inner dialogue fires only on unresolved tension
- All messages get 1 LLM call unless `resolution > 0.6` (real unresolved tension)
- Previously: any charged message (positive or negative) triggered 3 API calls
- Now: only accumulated unresolved items (contradictions, spikes, deadlocks) trigger deliberation
- Consistent fast responses regardless of emotional content
- Inner dialogue code fully preserved — just gated behind resolution threshold
- 503 tests, zero regressions

---

## v0.3.3 — 2026-04-01 (Thinking mode off for all calls)

### All LLM calls now use thinking mode disabled
- Master generator switched from `LLMClient` (thinking on) to `LLMClientFast` (thinking off)
- Generator prompt already has full emotional context — chain-of-thought reasoning unnecessary
- Eliminates `<think>...</think>` overhead on every API call
- `api.py` now creates a single `LLMClientFast` instance for all pipeline calls
- 503 tests, zero regressions

---

## v0.3.2 — 2026-04-01 (Calm message → 1 LLM call)

### Calm message bypass: skip inner dialogue entirely
- Calm messages (arousal < 0.55, resolution < 0.3): inner dialogue returns 0 rounds, 0 LLM calls
- Master generator produces response from scratch — 1 total LLM call per calm message
- Previously: fast path (1 call) + master (1 call) = 2. Now: master only = 1
- Charged messages unchanged: fast(1) + slow(1) + master(1) = 3
- `dominant_path="skip"` in trace for calm-bypassed messages
- 503 tests, zero regressions

---

## v0.3.1 — 2026-04-01 (Connection retry fix)

### Fix: RemoteDisconnected crash
- `LLMClient.generate()` now retries once on `ConnectionError` (stale keep-alive)
- MiniMax server closes idle connections; `requests.Session` reused dead socket on 3rd+ call
- Single retry is sufficient — reconnects on the fresh attempt
- 503 tests, zero regressions

---

## v0.3.0 — 2026-04-01 (Latency optimization)

Deep latency reduction: fewer LLM calls, no-thinking mode, connection reuse, calm bypass. Typical calls per message: 2 (down from 5 in v0.2.x).

### LLM call reduction
- **Contagion**: always rule-based (50+ keyword patterns, certainty/intensity signals)
- **Event classification**: always rule-based (keyword matching with detected emotion)
- **Topic detection**: always rule-based (substring matching against known topics)
- **Self-check**: rule-based by default; LLM self-check only when turn intensity > 0.7

### Calm message bypass
- When arousal < 0.55 and resolution < 0.3, slow path is skipped entirely
- Calm messages: fast(1) + master(1) = 2 LLM calls
- Charged messages: fast(1) + slow(1) + master(1) = 3 LLM calls

### Thinking mode control
- `LLMClient(thinking=True)`: full reasoning — used for master generator
- `LLMClientFast` (thinking disabled): used for inner dialogue fast/slow paths and self-check
- Eliminates `<think>` chain-of-thought overhead on calls that don't need reasoning

### HTTP connection reuse
- `LLMClient` now uses `requests.Session()` with persistent headers
- Reuses TCP + TLS connections across calls, avoiding ~100-300ms handshake per call

### Architecture
- Pipeline accepts `llm_backend_fast` parameter for no-thinking client
- `interface/api.py` wires `LLMClient` (generator) + `LLMClientFast` (everything else)
- Inner dialogue constants: `CALM_AROUSAL_THRESHOLD=0.55`, `CALM_RESOLUTION_THRESHOLD=0.3`

### Testing
- 503 tests total (3 new LLMClientFast tests + updated call budget tests)
- Latency test: full pipeline < 50ms with mock LLM (non-LLM overhead is negligible)
- Zero regressions

---

## v0.2.4 — 2026-04-01 (Memory retrieval optimization)

### Optimization: long-term memory retrieval
- `_compute_activation()` no longer re-queries `access_count` — uses value already loaded from the row
- `_mark_accessed_batch()` replaces per-item `_mark_accessed()` — single `executemany` + one commit instead of N queries + N commits
- No behavior change: same activation math, same retrieval order, same access tracking

---

## v0.2.3 — 2026-04-01 (Final verification fixes)

### Fix 12: Self-check correction_note propagation
- `_llm_check()` now returns the LLM's `correction_note` instead of dropping it
- `check()` prefers the LLM's targeted correction over generic "Please adjust" synthesis
- Retries in pipeline.py now receive the LLM's actual guidance

### Fix 13: TestClient hang
- TestClient fixture now uses context manager (`with TestClient(app) as c:`)
- Required for Starlette 1.0.0 / httpx 0.28.1 ASGI lifespan handling

### Testing
- 496 tests total (3 new regression tests for correction_note propagation)
- Zero regressions

---

## v0.2.2 — 2026-04-01 (Second-pass fixes 6-11)

Second round of fixes from review. Primacy, dedup, labeling, contagion signals.

### Fix 6: Self-check retry preserves v2 steering
- Retry path now carries `candidate_response` and `defense_instruction` into correction context
- Ensures regeneration after self-check failure still uses inner dialogue output

### Fix 7: Primacy weighting corrected
- Early (primacy) observations get weight 1.0, later ones dampened by `primacy_weight` (e.g. 0.8)
- Was inverted: primacy observations were being dampened instead
- `extract_traits()` default changed from `PRIMACY_DEFAULT` (0.8) to 1.0 (no dampening unless explicit)
- `PRIMACY_DECAY_PER_INTERACTION` and `PRIMACY_FLOOR` now config-driven in person profiles

### Fix 8: Contradiction deduplication
- `_check_contradiction_resolution()` tracks `active_descs` set to prevent duplicate unresolved items
- Same contradiction text no longer creates multiple entries

### Fix 9: Round-1 dominant_path label
- Round-1 approval now always returns `dominant_path="fast"` (the unmodified fast-path output)

### Fix 10: Rule-based contagion signals
- `_detect_via_rules()` now computes meaningful `certainty` and `intensity`
- Certainty: 0.8 if all keywords agree on direction, 0.4 if mixed, 0.6 single keyword, 0.3 no keywords
- Intensity: `avg_extremity * min(match_count, 3) / 3.0`

### Fix 11: Generator output contract
- generator.md: added "Return ONLY the final response text" rule
- v2 prompt templates: added output-shape constraints

### Testing
- 493 tests total (8 new regression tests in test_regressions.py)
- Zero regressions

---

## v0.2.1 — 2026-04-01 (Second-pass fixes 1-5)

Fixes from `docs/internal/SECOND_PASS_REVIEW.md` phases 0-5. Makes v2 behaviorally real.

### Fix 1: v2 controls the response
- Added `candidate_response` and `defense_instruction` to PipelineContext
- Generator now receives inner dialogue candidate as draft to refine
- Defense instruction injected directly (not via contradiction_flags hack)
- generator.md updated with `{candidate_response}` and `{defense_instruction}` placeholders

### Fix 2: Time and context semantics
- Pipeline tracks `_last_turn_time`, calls `decay(elapsed)` at start of each `process()`
- Context shift is now non-additive: `set_context_shift()` stores resting target offset
- Decay uses `effective_baseline()` (baseline + context shift) instead of raw baseline
- Repeated turns with same person no longer ratchet modulators upward

### Fix 3: Self-model persistence
- Pipeline records 1-3 self-observations per turn (blunt, empathetic, defensive, avoidant)
- Defense events persisted to SQLite `defense_events` table via ProfileStore
- `maturity_score` derived from observation count + flaw diversity + defense event count
- `get_profile()` now returns defense_log from persistent storage

### Fix 4: Trust and resolution accounting
- Removed sign-only session-end trust update (per-turn trust is authoritative)
- Resolution uses item intensity only — removed age-based `_time_weight` double-decay
- Contradictions now create unresolved items (source="contradiction")
- Charged/avoidance topics now create unresolved items (source="topic")
- Resolution events match items by text overlap before falling back to oldest

### Fix 5: Prompt contracts and parsing
- fast_path.md, fast_path_revision.md, arbiter.md: added output-shape constraints
- Unparseable slow-path output triggers retry once, then treated as objection (not auto-approve)
- `parse_slow_path_response()` returns 3-tuple with `parsed_successfully` flag
- v2 prompts (fast_path, slow_path, revision, arbiter) loaded through config.loader
- Fixed `SelfModelConfig.negative_traits` AttributeError on partial config

### Testing
- 485 tests total (9 new regression tests + updated existing tests)
- Zero regressions from v0.2.0

---

## v0.2.0 — 2026-04-01 (v2: The Inner Life)

v2 adds deliberation, dread, and self-protection. Four interconnected features that give the system an inner life.

### Resolution Modulator (Phase 1)
- 6th modulator tracking unresolved cognitive/emotional tension
- Per-source decay rates: contradictions (0.02/hr), topics (0.05/hr), commitments (0/hr), spikes (0.03/hr), deadlocks (0.10/hr)
- Item-level tracking: add, resolve, recalculate weighted sum
- Integrated into EmotionalEngine snapshot and decay cycles

### Anticipation Engine (Phase 2)
- Forward emotional modeling — predicts before processing
- 4 pure heuristics (zero LLM calls): topic trajectory, person patterns, unresolved aging, temporal patterns
- 30% intensity cap on pre-shifts, 0.3 confidence gate
- Sensitive topic detection from 2+ mentions in last 3 messages

### Inner Dialogue (Phase 3)
- Iterative fast/slow path deliberation (2-3 rounds)
- Fast path: gut reaction based on emotional state
- Slow path: reflective evaluation against values, self-profile, unresolved items
- Arbiter on round 3 deadlock (logged as unresolved item)
- Control dynamics: arousal bypass (>0.8), energy bypass (<0.2), resolution insistence (>0.6)
- 4 prompt templates: fast_path.md, slow_path.md, fast_path_revision.md, arbiter.md

### Defense Mechanisms (Phase 4)
- 4 types: rationalization, deflection, minimization, projection
- Pure logic selection + prompt instruction injection (zero LLM calls)
- Comfort threshold: 0.5 + trust×0.2 + maturity×0.2 + bonding×0.1
- Suppression factor degrades with maturity (never fully gone)
- Defense events logged in self-profile for pattern detection

### Pipeline v2 Flow (Phase 5)
- Full v2 processing: anticipation → contagion → event → resolution → inner dialogue → defense → master LLM
- Debug payload includes all v2 layers (anticipation, dialogue_trace, defense_activation, unresolved_count)
- v1 behavior fully preserved
- LLM call budget: 5-9 per message (typical: 6)

### New Types
- UnresolvedItem, Anticipation, DialogueRound, InnerDialogueTrace, DefenseActivation, DefenseEvent
- ModulatorName.RESOLUTION, resolution field in ModulatorState
- maturity_score and defense_log in SelfProfile

### Debug Dashboard (Phase 6)
- Resolution gauge (6th modulator, orange)
- Anticipation section: predicted topics, tone, confidence, pre-shifts, basis
- Inner Dialogue section: rounds with fast/slow candidates, approval/objection status, tension meter, dominant path, LLM call count
- Defense section: type, raw vs expressed intensity bars, suppression delta, reason
- Unresolved Items section: source tags, descriptions, intensity, decay rate
- `/debug` endpoint extended with resolution, unresolved_count, unresolved_items
- `/chat` debug payload serializes all v2 fields (anticipation, dialogue_trace, defense_activation, unresolved_items)

### Calibration Scenarios (Phase 7)
- test_v2_scenarios.py with 30 scripted calibration tests across 5 scenarios
- Deflection under low trust: arousal + trust thresholds, instruction injection, pipeline integration
- Inner dialogue disagreement: multi-round objection/approval, slow path unresolved references, deadlock → unresolved item, bypass overrides
- Anticipation pre-shift: topic trajectory detection, 30% cap verified, confidence gating, pipeline wiring
- Defense degradation: monotonic suppression decrease across all 4 types at maturity 0.0/0.25/0.5/0.75/1.0, expressed intensity grows, suppression delta shrinks, defense logging
- Full pipeline end-to-end: all debug fields, LLM budget, session arc, defense under pressure, v1 preserved

### Testing
- 476 tests total (188 new v2 tests + 288 v1 preserved)
- test_resolution.py (19), test_anticipation.py (27), test_inner_dialogue.py (38), test_defense_mechanisms.py (36), test_pipeline_v2.py (29), test_interface.py v2 (9), test_v2_scenarios.py (30)
- Zero v1 regressions

---

## v0.1.0 — 2026-04-01 (v1 Complete)

First complete version. All v1 systems built, tested, and wired together.

### Core Engine
- 5-modulator PSI state machine (arousal, valence, certainty, bonding, energy)
- Exponential decay with configurable half-lives per modulator
- Energy drain per message + spike events, recovery with rest
- Attachment style support (locked to secure in v1)
- Context switching via per-person baseline_shift

### Memory
- Short-term: in-memory event buffer with emotional arc tracking
- Long-term: SQLite-backed with ACT-R activation retrieval (recency x frequency x emotional bias)
- Asymmetric trust curves: +0.02 positive, -0.15 negative (7.5x negativity bias)
- Spike bypass: intensity >= 0.8 writes directly to long-term
- Confidence threshold: only write if signal consistency >= 0.6
- Session digestion: LLM summarization with heuristic fallback

### Profiles
- Person profiles: trust, reliability, emotional_volatility, stress_response, baseline_shift, primacy_weight
- Self profile: observed_traits, strengths, flaws, triggers, dissonance (same mechanism as person profiles, entity ID `__self__`)
- Topic profiles: emotional_charge, avoidance flags, conflict_count (asymmetric charge updates)
- Contradiction detection: unified for self and others, divergence threshold from config

### Contagion
- Emotional detection from user text (LLM + 50-pattern rule-based fallback)
- Returns arousal, valence, certainty, intensity
- Bounded mirroring: max +/-0.15 shift, weighted by bonding score

### Dual Process
- Response generation: single LLM call with full emotional context (OpenRook personality)
- Self-check: rule-based (tone fit, overconfidence, bluntness, energy, contradictions) + optional LLM
- Regeneration with correction note on self-check failure

### Pipeline
- 15-step cognitive processing flow
- Event classification: LLM with keyword fallback (10 event types)
- Topic detection: LLM with substring fallback
- Per-message trust updates based on event valence
- Full debug state transparency (DebugState dataclass)

### Interface
- FastAPI REST API: POST /chat, GET /debug, POST /session/end, POST /rest
- WebSocket /ws for streaming chat
- Web UI: chat panel + debug dashboard (5 modulator gauges, energy meter, profiles, memories, contradictions)

### Configuration
- YAML-driven: modulators.yaml, attachment.yaml, profiles_schema.yaml, values_seed.yaml
- 6 prompt templates: generator.md, self_check.md, digestion.md, contagion.md, classify_event.md, detect_topics.md
- Singleton config loader with typed dataclasses
- All constants configurable, no hardcoded thresholds in module code

### LLM Integration
- MiniMax M2.7-highspeed client (OpenAI-compatible API)
- `<think>...</think>` tag stripping for M2.7 reasoning output
- LLMBackend protocol for swappable backends
- Graceful degradation: all LLM functions fall back to rule-based on failure

### Testing
- 288 tests total
- Unit tests for every module
- Calibration scenarios: trust building, betrayal, topic avoidance, contagion, conflict recovery, energy depletion
- End-to-end emotional journey: 10 scenarios testing full pipeline behavior
- All tests work without API key (MockLLMBackend triggers rule-based fallbacks)

### Infrastructure
- GitHub repo: github.com/balfiky/openrook (private)
- pyproject.toml with dev dependencies (pytest, ruff)
- .gitignore for Python, SQLite, caches
