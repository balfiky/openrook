// Settings > Character: the living character, read-only, and the way to a new one.
// A personality is authored once. Replacing it archives the current character whole first.
import { $, el, notice, ownerRequest, guarded, when } from "/admin/assets/owner-tools.js";

const state = { loaded: false, character: null };

function lines(title, mapping) {
  const entries = Object.entries(mapping || {});
  if (!entries.length) return null;
  const block = el("div", "character-block");
  block.append(el("h5", "", title));
  block.append(el("div", "study-text", entries
    .map(([name, value]) => name + ": " + (typeof value === "number" ? value.toFixed(2) : String(value)))
    .join("\n")));
  return block;
}

function records(title, list, describe) {
  if (!list || !list.length) return null;
  const block = el("div", "character-block");
  block.append(el("h5", "", title));
  block.append(el("div", "study-text", list.map(describe).join("\n")));
  return block;
}

// Where its mood rests, how far it swings, and how long half of the way back takes. Read-only: it follows from the settings.
function mood(profile) {
  if (!profile) return null;
  return lines("Mood", {
    "rests at": profile.home,
    swing: "\u00d7" + profile.gain.toFixed(2),
    "halfway back in": profile.half_life_hours.toFixed(1) + " h",
  });
}

function addAll(parent, nodes) {
  for (const node of nodes) if (node) parent.append(node);
}

function bornAs(soul, profile) {
  const card = el("div", "panel inset character-card");
  card.append(el("h4", "", "Born as"));
  card.append(el("p", "muted", "The personality it was created with. This does not change."));
  card.append(el("div", "character-name", soul.name || "(unnamed)"));
  if (soul.identity) card.append(el("p", "", soul.identity));
  if (soul.voice) card.append(el("p", "muted", "Voice: " + soul.voice));
  if (soul.relational_stance) card.append(el("p", "muted", "Toward people: " + soul.relational_stance));
  const bornDispositions = Object.assign(
    {},
    soul.dispositions || {},
    {
      self_preservation: soul.self_preservation === undefined ? 0.5 : soul.self_preservation,
      spontaneity: soul.spontaneity === undefined ? 0.5 : soul.spontaneity,
    }
  );
  addAll(card, [
    lines("Values", soul.core_values),
    lines("Traits", soul.initial_traits),
    lines("Dispositions", bornDispositions),
    lines("Drives", soul.drives),
    mood(profile),
    records("Starting interests", soul.interests, (item) =>
      item.topic
      + (typeof item.weight === "number" ? " (" + item.weight.toFixed(2) + ")" : "")
      + (item.why ? " - " + item.why : "")
      + (item.questions && item.questions.length ? " [Questions: " + item.questions.join("; ") + "]" : "")
    ),
    records("Starting opinions", soul.opinions, (item) =>
      item.topic + ": " + item.view
      + (typeof item.confidence === "number" ? " (" + item.confidence.toFixed(2) + ")" : "")
      + (item.reasons && item.reasons.length ? " [Reasons: " + item.reasons.join("; ") + "]" : "")
    ),
  ]);
  if (soul.likes && soul.likes.length) card.append(el("p", "muted", "Likes: " + soul.likes.join(", ")));
  if (soul.dislikes && soul.dislikes.length) card.append(el("p", "muted", "Dislikes: " + soul.dislikes.join(", ")));
  if (soul.boundaries && soul.boundaries.length) card.append(el("p", "muted", "Boundaries: " + soul.boundaries.join(" ")));
  return card;
}

function nowCard(now, profile) {
  const card = el("div", "panel inset character-card");
  card.append(el("h4", "", "Now"));
  if (!now) {
    card.append(el("p", "empty-copy", "Nothing to show yet. It has not lived here, so it is still as it was born."));
    return card;
  }
  card.append(el("p", "muted", "What it has become through experience (revision " + (now.revision ?? 0) + "). It develops by itself; this page cannot edit it."));
  const nowDispositions = Object.assign(
    {},
    now.dispositions || {},
    {
      self_preservation: now.self_preservation === undefined ? 0.5 : now.self_preservation,
      spontaneity: now.spontaneity === undefined ? 0.5 : now.spontaneity,
    }
  );
  addAll(card, [
    lines("Values", now.values),
    lines("Traits", now.traits),
    lines("Dispositions", nowDispositions),
    lines("Drives", now.drives),
    mood(profile),
    records("Opinions", now.opinions, (item) => item.name + ": " + item.proposition
      + (typeof item.confidence === "number" ? " (" + item.confidence.toFixed(2) + ")" : "")),
    records("Interests", now.interests, (item) => item.name + (item.description ? " - " + item.description : "")),
    lines("Style", now.style),
  ]);
  return card;
}

function render() {
  const data = state.character;
  const panel = $("characterPanel");
  panel.replaceChildren();
  if (!data) return;
  const head = el("div", "character-head");
  head.append(el("strong", "", data.living ? data.name : "No character has lived here yet"));
  head.append(el("span", "muted", data.living
    ? (data.lived ? " is the living character. " : " is born but has not been talked with yet. ")
      + "Its personality was authored once, at installation."
    : " The personality is set up once; after that, a different one means a new character."));
  panel.append(head);
  const pair = el("div", "character-pair");
  pair.append(bornAs(data.born_as || {}, data.born_mood), nowCard(data.now, data.now_mood));
  panel.append(pair);
  $("newCharacterBtn").textContent = data.living ? "Create a new character" : "Set up the character";
}

function archiveRow(item) {
  const row = el("div", "life-row character-archive");
  const text = el("div", "character-archive-text");
  text.append(el("strong", "", item.name || "(unnamed)"));
  text.append(el("div", "muted", when(item.created_at) + " - " + (item.reason || "")));
  text.append(el("div", "muted", item.complete
    ? "Archived: " + (item.entries || []).join(", ") + (item.restored_at && item.restored_at.length ? " - restored " + item.restored_at.length + " time(s)" : "")
    : "Not finished; it cannot be restored."));
  row.append(text);
  const button = el("button", "secondary", "Restore");
  button.type = "button";
  button.disabled = !item.complete;
  button.addEventListener("click", guarded(() => restore(item)));
  row.append(button);
  return row;
}

async function loadArchives() {
  const data = await ownerRequest("/admin/character/archives");
  const list = $("archiveList");
  list.replaceChildren();
  if (!data.archives.length) {
    list.append(el("p", "empty-copy", "No archived characters. Nothing has been replaced yet."));
    return;
  }
  for (const item of data.archives) list.append(archiveRow(item));
}

async function load() {
  state.character = await ownerRequest("/admin/character");
  state.loaded = true;
  render();
  await loadArchives();
}

async function restore(item) {
  const current = state.character && state.character.living
    ? "The character living now is archived first, so nothing is lost. "
    : "";
  if (!window.confirm("Restore " + (item.name || item.id) + "? " + current
    + "Stop any other OpenRook process that uses this data folder first.")) return;
  const result = await ownerRequest("/admin/character/archives/" + encodeURIComponent(item.id) + "/restore", {
    method: "POST", body: JSON.stringify({ confirmation: "RESTORE" }),
  });
  notice("Restored " + (result.restored.name || result.restored.id) + "."
    + (result.archived_previous ? " The one before is archived as " + result.archived_previous.id + "." : ""));
  await load();
}

function startNewCharacter() {
  const warning = (state.character && state.character.warning) || "This replaces the current character.";
  // Born by looking at Settings but never talked with: nothing to lose, so no warning (it is archived anyway).
  const lived = !!(state.character && state.character.lived);
  if (lived && !window.confirm(warning + "\n\nContinue to setup?")) return;
  window.location.href = "/?new_character=1";
}

$("newCharacterBtn").addEventListener("click", startNewCharacter);
$("reloadCharacterBtn").addEventListener("click", guarded(load));
const ensure = () => { if (!state.loaded) guarded(load)(); };
for (const trigger of document.querySelectorAll("[data-page='settings']")) trigger.addEventListener("click", ensure);
window.addEventListener("hashchange", () => { if (["#settings", "#identity"].includes(location.hash)) ensure(); });
if (["", "#overview", "#settings", "#identity"].includes(location.hash)) ensure();
