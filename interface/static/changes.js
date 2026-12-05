// "How it has changed" page of the Settings workspace: born as, now, and the experiences behind
// each change. Everything shown is model or user text, so it is written with textContent.
import { readJsonResponse } from "/assets/lib/http.js";
import { learningCycle, lookBack } from "/assets/learning-cycle.js";

const state = { view: null, loaded: false };
const $ = (id) => document.getElementById(id);

function token() {
  try {
    return sessionStorage.getItem("openrook_owner_token") || "";
  } catch { return ""; }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function when(seconds) {
  return typeof seconds === "number" ? new Date(seconds * 1000).toLocaleString() : "";
}

function signed(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "";
  return (value >= 0 ? "+" : "") + value.toFixed(3);
}

// One record's value in words: a number for the slow lane, the record's own text and strength for the fast one.
function valueText(value) {
  if (value === null || value === undefined) return "(nothing)";
  if (typeof value === "number") return value.toFixed(3);
  if (typeof value !== "object") return String(value);
  const parts = [];
  const text = value.proposition || value.description || value.subject || "";
  if (text) parts.push(text);
  if (Array.isArray(value.questions) && value.questions.length) parts.push("Questions: " + value.questions.join(" | "));
  if (value.context) parts.push("Context: " + value.context);
  const current = value.proposition || value.description || "";
  const others = (value.wordings || []).filter((w) => w.text && w.text !== current);
  if (others.length) parts.push("Also put as: " + others.map((w) => w.text + " (support " + Number(w.support).toFixed(2) + ")").join(" | "));
  const numbers = [];
  if (typeof value.weight === "number") numbers.push("weight " + value.weight.toFixed(3));
  if (typeof value.confidence === "number") numbers.push("confidence " + value.confidence.toFixed(3));
  if (numbers.length) parts.push(numbers.join(", "));
  return parts.join("\n") || JSON.stringify(value);
}

function changeRow(change) {
  const row = el("div", "changes-step");
  const head = el("div", "life-row-head");
  head.append(el("strong", "", change.kind + " " + signed(change.size)),
    el("span", "", when(change.at)));
  row.append(head);
  const source = change.experience_id === null || change.experience_id === undefined
    ? "" : "Experience " + change.experience_id + (change.experience_title ? ": " + change.experience_title : "")
      + (change.experience_at ? " (" + when(change.experience_at) + ")" : "");
  if (source) row.append(el("div", "muted", source));
  if (change.reason) row.append(el("div", "study-text", change.reason));
  if (change.evidence) row.append(el("blockquote", "changes-evidence", change.evidence));
  return row;
}

function recordRow(record) {
  const row = el("div", "life-row compact");
  const head = el("div", "life-row-head");
  head.append(el("strong", "", record.domain + ": " + record.key), el("span", "", record.id));
  row.append(head);
  const chips = el("div", "chip-row");
  chips.append(el("span", "chip", record.status));
  if (record.tentative) chips.append(el("span", "chip", "tentative: one experience"));
  row.append(chips);
  const table = el("table", "study-table");
  for (const [label, value] of [["Born as", record.born], ["Now", record.now]]) {
    const line = el("tr");
    line.append(el("th", "", label), el("td", "study-text", valueText(value)));
    table.append(line);
  }
  row.append(table);
  if (record.changes.length) {
    const details = el("details");
    details.append(el("summary", "", record.changes.length + (record.changes.length === 1 ? " change" : " changes")));
    for (const change of record.changes) details.append(changeRow(change));
    row.append(details);
  }
  return row;
}

function renderDescription(view) {
  const box = $("changesDescription");
  box.replaceChildren();
  if (!view.available) {
    box.append(el("p", "empty-copy", "No character has started yet, so nothing has changed."));
    return;
  }
  const description = view.description;
  box.append(el("h3", "", view.name || "(no name)"),
    el("p", "muted", "The name never changes. Its description and boundaries are its own to rewrite as it develops; the birth text is kept."));
  const table = el("table", "study-table");
  for (const [label, side] of [["Born as", description.born], ["Now", description.now]]) {
    const line = el("tr");
    const cell = el("td", "study-text", side.identity || "(no description)");
    if ((side.boundaries || []).length) cell.append(el("div", "muted", "Boundaries: " + side.boundaries.join(" | ")));
    line.append(el("th", "", label), cell);
    table.append(line);
  }
  box.append(table);
  const writes = description.writes || [];
  if (writes.length) {
    const details = el("details");
    details.append(el("summary", "", writes.length + (writes.length === 1 ? " rewrite or attempt" : " rewrites and attempts")));
    for (const write of writes) {
      const row = el("div", "changes-step");
      if (write.kind === "refused") {
        row.append(el("strong", "", when(write.at) + " - not used: " + String(write.reason || "").replaceAll("_", " ")),
          el("div", "muted", "What it offered:"),
          el("div", "study-text", ((write.after && write.after.boundaries) || []).join(" | ") || "(no boundaries)"));
      } else {
        row.append(el("strong", "", when(write.at)),
          el("div", "muted", "After " + (write.size || 0).toFixed(2) + " of gathered change. Before:"),
          el("div", "study-text", (write.before && write.before.identity) || "(no description)"));
      }
      details.append(row);
    }
    box.append(details);
  }
  box.append(el("p", "muted", "Change gathered since it last described itself: "
    + Number(description.gathered_change || 0).toFixed(2) + " (it writes again at "
    + Number(description.describes_at || 0).toFixed(2) + ")."));
}

function render() {
  const view = state.view;
  renderDescription(view);
  const onlyChanged = $("changesOnlyChanged").checked;
  const lists = { fast: $("changesFast"), slow: $("changesSlow") };
  lists.fast.replaceChildren();
  lists.slow.replaceChildren();
  let shown = 0;
  for (const record of view.records || []) {
    if (onlyChanged && record.status === "unchanged") continue;
    lists[record.lane].append(recordRow(record));
    shown += 1;
  }
  for (const list of Object.values(lists)) {
    if (!list.children.length) list.append(el("p", "empty-copy", onlyChanged ? "Nothing here has changed since birth." : "Nothing here."));
  }
  $("changesCount").textContent = shown + " of " + (view.records || []).length + " records";
  const waiting = $("changesWaiting");
  waiting.replaceChildren();
  for (const item of view.waiting || []) {
    const row = el("div", "life-row compact");
    row.append(el("strong", "", item.domain + ": " + item.key + (item.direction < 0 ? " (down)" : " (up)")),
      el("div", "muted", "The evidence and resonance fell short of the gate."),
      el("div", "study-text", item.reason || ""));
    waiting.append(row);
  }
  for (const episode of view.pending_episodes || []) {
    const row = el("div", "life-row compact");
    const state = episode.status === "failed" ? "Given up on after " + episode.attempts + " attempts (" + String(episode.reason || "").replaceAll("_", " ") + "). Kept, not tried again."
      : episode.status === "dropped" ? "Its text was let go to make room; only this entry is left."
      : "Not read by a model yet (" + episode.attempts + (episode.attempts === 1 ? " attempt" : " attempts") + ").";
    row.append(el("strong", "", episode.title || episode.occurrence_id),
      el("div", "muted", state + " Since " + when(episode.created_at) + "."));
    waiting.append(row);
  }
  if (!waiting.children.length) waiting.append(el("p", "empty-copy", "Nothing is waiting."));
  const cycles = $("changesCycles");
  cycles.replaceChildren();
  cycles.closest(".panel").hidden = !view.cycles?.length;
  for (const cycle of view.cycles || []) {
    const details = el("details", "life-row compact");
    details.append(el("summary", "", [cycle.source.title, when(cycle.at)].filter(Boolean).join(" · ")),
      el("p", "muted", [cycle.source.type, cycle.source.ref, cycle.status].join(" · ").replaceAll("_", " ")),
      learningCycle(cycle, el));
    cycles.append(details);
  }
  const lookBacks = $("changesLookBacks");
  lookBacks.replaceChildren();
  lookBacks.closest(".panel").hidden = !view.look_backs?.length;
  for (const result of view.look_backs || []) {
    const details = el("details", "life-row compact");
    details.append(el("summary", "", [result.person, result.change.key, when(result.looked_back_at)].join(" · ")),
      lookBack(result, el));
    lookBacks.append(details);
  }
}

async function load() {
  const headers = token() ? { Authorization: "Bearer " + token() } : {};
  try {
    const res = await fetch("/study/development", { headers });
    if (res.status === 401) {
      $("tokenBtn")?.click();
      throw new Error("Unauthorized. Set the owner token for this browser session.");
    }
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "HTTP " + res.status);
    state.view = data;
    state.loaded = true;
    render();
  } catch (error) {
    state.loaded = false;
    $("changesDescription").replaceChildren(el("p", "empty-copy", "Could not load how it has changed. " + (error.message || error)));
  }
}

function ensureLoaded() {
  if (!state.loaded) load();
}

$("changesRefreshBtn").addEventListener("click", load);
$("changesOnlyChanged").addEventListener("change", () => { if (state.view) render(); });
for (const trigger of document.querySelectorAll("[data-page='changes']")) trigger.addEventListener("click", ensureLoaded);
window.addEventListener("hashchange", () => { if (location.hash === "#changes") ensureLoaded(); });
if (location.hash === "#changes") ensureLoaded();
