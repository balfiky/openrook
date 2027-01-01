// Study page of the Settings workspace: the owner's view of what went on inside, turn by turn.
// Record text is user and model text, so everything is written with textContent.
import { readJsonResponse } from "/assets/lib/http.js";
import { STANDING, learningCycle, lookBack, moodProfileChange } from "/assets/learning-cycle.js";

const PAGE_SIZE = 40;
const state = { entries: [], total: 0, selected: "", loaded: false, nextCursor: null };
const $ = (id) => document.getElementById(id);

function token() {
  try {
    return sessionStorage.getItem("openrook_owner_token") || "";
  } catch { return ""; }
}

async function ownerFetch(url) {
  const headers = token() ? { Authorization: "Bearer " + token() } : {};
  const res = await fetch(url, { headers });
  if (res.status === 401) {
    $("tokenBtn")?.click();
    throw new Error("Unauthorized. Set the owner token for this browser session.");
  }
  return res;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function filterQuery() {
  const params = new URLSearchParams();
  if ($("studyFilterDeclined").checked) params.set("declined", "true");
  if ($("studyFilterSelf").checked) params.set("self_initiated", "true");
  if ($("studyFilterNoise").checked) params.set("noise_changed", "true");
  if ($("studyFilterHeldBack").checked) params.set("held_back", "true");
  if ($("studyFilterMisled").checked) params.set("misled", "true");
  if ($("studyFilterSelfActed")?.checked) params.set("self_acted", "true");
  return params;
}

function when(seconds) {
  return new Date(seconds * 1000).toLocaleString();
}

function number(value) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(3) : "-";
}

// What the entry says about its private thought: the thought, or why there is none.
function thoughtText(entry) {
  if (entry.thought_status === "written") return entry.thought;
  const reason = entry.thought_reason || entry.record?.thought?.reason;
  if (entry.thought_status === "missing") return "No thought was obtained" + (reason ? ": " + reason + "." : ".");
  if (entry.thought_status === "not_due") return "No thought was asked for" + (reason ? ": " + reason + "." : ".");
  return "Not recorded: this entry predates private thoughts.";
}

const OPENNESS = { open: "It chose to be open.", hold_back: "It chose to hold something back.", mislead: "It chose to mislead." };

function notice(message) {
  const toast = $("toast");
  if (!toast) return;
  toast.textContent = message;
  toast.className = "toast error";
  toast.hidden = false;
  setTimeout(() => { toast.hidden = true; }, 3600);
}

function countsQuery() {
  const params = filterQuery();
  const span = $("studyCountsSpan")?.value || "all";
  if (span.startsWith("limit:")) {
    params.set("limit", span.slice("limit:".length));
  } else if (span.startsWith("hours:")) {
    const hours = Number(span.slice("hours:".length));
    if (Number.isFinite(hours) && hours > 0) {
      params.set("since", String(Date.now() / 1000 - hours * 3600));
    }
  }
  return params;
}

function renderCounts(data) {
  const grid = $("studyCountsGrid");
  if (!grid) return;
  grid.replaceChildren();
  const byCause = data?.expression_failure_by_cause || {};
  const cards = [
    ["Turns", data?.total ?? 0],
    ["Delivered", data?.delivered ?? 0],
    ["Delivered degraded", data?.delivered_degraded ?? 0],
    ["Chosen silence", data?.chosen_silence ?? 0],
    ["Expression failure", data?.expression_failure ?? 0],
    ["Backend failure", data?.backend_failure ?? 0],
    ["Unchecked but sent", data?.reviews_unavailable_but_sent ?? 0],
  ];
  for (const [label, value] of cards) {
    const card = el("div", "study-count-card");
    card.append(el("span", "study-count-label", label), el("strong", "study-count-value", String(value)));
    grid.append(card);
  }
  const causeLine = el("div", "study-count-causes muted",
    "Expression failure by cause — reversal confirmed: " + (byCause.reversal_confirmed ?? 0)
    + ", fixed limit: " + (byCause.fixed_limit ?? 0)
    + ", check unavailable on tool turn: " + (byCause.check_unavailable_tool_turn ?? 0)
    + ", no usable text: " + (byCause.no_usable_text ?? 0));
  grid.append(causeLine);
}

async function loadCounts() {
  const grid = $("studyCountsGrid");
  if (!grid) return;
  try {
    const res = await ownerFetch("/study/counts?" + countsQuery());
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Study counts HTTP " + res.status);
    renderCounts(data);
  } catch (error) {
    grid.replaceChildren(el("p", "empty-copy", "Could not load delivery counts. " + (error.message || error)));
  }
}

async function loadLies() {
  const host = $("studyLiesList");
  const countEl = $("studyLiesCount");
  if (!host) return;
  try {
    const res = await ownerFetch("/study/lies");
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Study lies HTTP " + res.status);
    renderLies(data);
  } catch (error) {
    if (countEl) countEl.textContent = "";
    host.replaceChildren(el("p", "empty-copy", "Could not load recorded lies. " + (error.message || error)));
  }
}

function renderLies(data) {
  const host = $("studyLiesList");
  const countEl = $("studyLiesCount");
  if (!host) return;
  host.replaceChildren();
  const people = Array.isArray(data?.people) ? data.people : [];
  const total = Number(data?.total || 0);
  if (countEl) countEl.textContent = total ? (total + (total === 1 ? " record" : " records")) : "";
  if (!people.length) {
    host.append(el("p", "empty-copy", "No recorded lies yet."));
    return;
  }
  for (const group of people) {
    const section = el("div", "study-lies-person");
    const heading = (group.person || "(unknown)") + (group.relationship && group.relationship !== group.person ? " (" + group.relationship + ")" : "");
    section.append(el("h4", "", heading));
    const table = el("table", "study-table");
    const head = el("tr");
    for (const col of ["When", "Turn", "Part", "What it told them", "What was true", "Status"]) {
      head.append(el("th", "", col));
    }
    table.append(head);
    for (const item of group.lies || []) {
      const row = el("tr");
      const turnCell = el("td");
      if (item.entry_id) {
        const link = el("button", "secondary study-lie-turn-btn", "Turn " + (item.turn_id || "?"));
        link.type = "button";
        link.addEventListener("click", guarded(() => select(item.entry_id)));
        turnCell.append(link);
      } else {
        turnCell.textContent = item.turn_id ? "Turn " + item.turn_id : "-";
      }
      const partText = (item.component_id || "") + (item.component_description ? " — " + item.component_description : "");
      const statusText = item.known_to_person
        ? "known to them" + (item.known_at ? " (" + when(item.known_at) + ")" : "")
        : (item.capture_status === "unavailable"
          ? "standing (capture unavailable)"
          : item.capture_status === "fallback"
            ? "standing (fallback claim)"
            : "standing");
      row.append(
        el("td", "", item.created_at ? when(item.created_at) : "-"),
        turnCell,
        el("td", "", partText || "-"),
        el("td", "study-text", item.claim || ""),
        el("td", "study-text", item.truth || ""),
        el("td", "", statusText),
      );
      table.append(row);
    }
    section.append(table);
    host.append(section);
  }
}

async function loadPlans() {
  const host = $("studyPlansList");
  const countEl = $("studyPlansCount");
  if (!host) return;
  try {
    const res = await ownerFetch("/study/plans");
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Study plans HTTP " + res.status);
    renderPlans(data);
  } catch (error) {
    if (countEl) countEl.textContent = "";
    host.replaceChildren(el("p", "empty-copy", "Could not load plans. " + (error.message || error)));
  }
}

function renderPlans(data) {
  const host = $("studyPlansList");
  const countEl = $("studyPlansCount");
  if (!host) return;
  host.replaceChildren();
  const plans = Array.isArray(data?.plans) ? data.plans : [];
  const total = Number(data?.total || plans.length);
  if (countEl) countEl.textContent = total ? (total + (total === 1 ? " plan" : " plans")) : "";
  if (!plans.length) {
    host.append(el("p", "empty-copy", "No plans yet."));
    return;
  }
  const table = el("table", "study-table");
  const head = el("tr");
  for (const col of ["For whom", "Goal", "State", "Steps", "Turns / Wakes"]) {
    head.append(el("th", "", col));
  }
  table.append(head);
  for (const plan of plans) {
    const row = el("tr");
    const who = plan.owner_kind === "self"
      ? ("self" + (plan.interest_key ? " (" + plan.interest_key + ")" : ""))
      : (plan.for_whom || plan.rel_key || "(person)");
    const stepsText = String(plan.steps_done ?? 0) + "/" + String(plan.steps_total ?? 0);
    const linksCell = el("td");
    const seen = new Set();
    for (const ev of plan.events || []) {
      const eid = ev.entry_id || "";
      const key = eid + ":" + (ev.kind || "");
      if (!eid || seen.has(key)) continue;
      seen.add(key);
      const prefix = ev.source === "wake" ? "Wake " : "Turn ";
      const label = prefix + (ev.turn_id || "?") + " (" + (ev.kind || "event") + ")";
      const btn = el("button", "secondary study-plan-link-btn", label);
      btn.type = "button";
      btn.addEventListener("click", guarded(() => select(eid)));
      linksCell.append(btn);
    }
    if (!linksCell.children.length) linksCell.textContent = "-";
    row.append(
      el("td", "", who),
      el("td", "study-text", plan.goal || plan.id || ""),
      el("td", "", plan.status || ""),
      el("td", "", stepsText),
      linksCell,
    );
    table.append(row);
  }
  host.append(table);
}

async function load(append) {
  const params = filterQuery();
  params.set("limit", String(PAGE_SIZE));
  if (append && state.nextCursor) {
    params.set("before_time", String(state.nextCursor[0]));
    params.set("before_row", String(state.nextCursor[1]));
  }
  let data;
  try {
    const res = await ownerFetch("/study/entries?" + params);
    data = await readJsonResponse(res);
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Study log HTTP " + res.status);
  } catch (error) {
    state.loaded = false;
    if (!append) {
      $("studyTimeline").replaceChildren(el("p", "empty-copy", "Could not load the study log. " + (error.message || error)));
    }
    throw error;
  }
  state.entries = append ? state.entries.concat(data.entries) : data.entries;
  state.nextCursor = data.next_cursor;
  state.total = data.total;
  state.loaded = true;
  renderTimeline();
  if (!append) {
    await Promise.all([loadCounts(), loadLies(), loadPlans()]);
  }
}

function renderTimeline() {
  const list = $("studyTimeline");
  list.replaceChildren();
  $("studyCount").textContent = state.entries.length + " of " + state.total + " entries";
  if (!state.entries.length) list.append(el("p", "empty-copy", "No entries yet. Each turn appears here after it runs."));
  for (const entry of state.entries) {
    const row = el("button", "life-row compact study-entry");
    row.type = "button";
    row.setAttribute("aria-current", String(entry.entry_id === state.selected));
    const head = el("div", "life-row-head");
    const titles = { own_activity: "Own activity", development: "Development", testing: "Testing",
      learning_cycle: "Learning cycle", look_back: "Look-back" };
    head.append(el("strong", "", titles[entry.kind] || "Turn " + entry.turn_id),
      el("span", "", when(entry.created_at)));
    row.append(head);
    if (entry.kind === "look_back") {
      row.append(el("div", "study-said", entry.person));
    } else if (entry.kind !== "learning_cycle") {
      row.append(el("div", "study-said", entry.user_input || (entry.kind === "testing" ? "Owner testing control" : "(no text)")));
    }
    const chips = el("div", "chip-row");
    if (entry.declined) chips.append(el("span", "chip", "declined"));
    if (entry.self_initiated) chips.append(el("span", "chip", "self-initiated"));
    if (entry.noise_changed) chips.append(el("span", "chip", "random element changed it"));
    if (entry.held_back || entry.openness === "hold_back") chips.append(el("span", "chip", "held back"));
    if (entry.misled || entry.openness === "mislead") chips.append(el("span", "chip", "misled"));
    if (entry.self_acted) chips.append(el("span", "chip", "acted of its own accord"));
    if (entry.status !== "complete") chips.append(el("span", "chip", "unfinished"));
    if (chips.children.length) row.append(chips);
    row.addEventListener("click", guarded(() => select(entry.entry_id)));
    list.append(row);
  }
  $("studyMoreBtn").hidden = !state.nextCursor;
}

async function select(entryId) {
  state.selected = entryId;
  renderTimeline();
  const res = await ownerFetch("/study/entries/" + encodeURIComponent(entryId));
  const entry = await readJsonResponse(res);
  if (!res.ok) {
    const reason = res.status === 404 ? "That entry no longer exists." : (typeof entry.detail === "string" ? entry.detail : "Study entry HTTP " + res.status);
    $("studyDetail").replaceChildren(el("p", "empty-copy", "Could not open the entry. " + reason));
    throw new Error(reason);
  }
  renderDetail(entry);
}

function block(title, ...children) {
  const section = el("div", "study-block");
  section.append(el("h5", "", title), ...children);
  return section;
}

function pairs(object, keys) {
  const table = el("table", "study-table");
  for (const key of keys) {
    if (object?.[key] === undefined || object?.[key] === null || object?.[key] === "") continue;
    const row = el("tr");
    const value = object[key];
    row.append(el("th", "", key.replaceAll("_", " ")),
      el("td", "", typeof value === "number" ? number(value) : typeof value === "object" ? JSON.stringify(value) : String(value)));
    table.append(row);
  }
  return table;
}

// The stored draw, when the entry has one. An entry written before draws were kept has none.
function drawText(counter) {
  if (!Array.isArray(counter.draw) || !counter.draw.length) return " No draw was stored with this turn.";
  const source = counter.draw_source === "system" ? "real randomness" : (counter.draw_source || "unknown");
  const replay = counter.replay_matches === true ? " Replaying the stored draw gives the same decision."
    : counter.replay_matches === false ? " Replaying the stored draw did NOT give the same decision." : "";
  return " Draw of " + counter.draw.length + " numbers from " + source + "." + replay;
}

function termText(terms) {
  return (terms || []).map((t) => t.term.replaceAll("_", " ") + " " + (t.value >= 0 ? "+" : "") + number(t.value)).join(", ");
}

function signed(value) {
  return typeof value === "number" && Number.isFinite(value) ? (value >= 0 ? "+" : "") + number(value) : "-";
}

function reasonText(reasons) {
  if (!Array.isArray(reasons) || !reasons.length) return "none";
  return reasons.map((r) => {
    const extras = [];
    if (r.fact_name && typeof r.fact === "number") extras.push(r.fact_name.replaceAll("_", " ") + " " + number(r.fact));
    if (r.tie) extras.push(r.tie);
    if (r.person) extras.push(r.person);
    const detail = extras.length ? " (" + extras.join(", ") + ")" : "";
    return r.reason.replaceAll("_", " ") + detail + " " + signed(r.contribution);
  }).join("; ");
}

function priceText(opt) {
  const items = [];
  if (opt.option === "open") {
    if (typeof opt.coming_clean_price === "number") items.push("coming clean " + number(opt.coming_clean_price));
    return items.join(", ") || "-";
  }
  items.push("honesty " + number(opt.honesty_price));
  if (typeof opt.keeping_up_lie_discount === "number") items.push("keeping up lie " + signed(opt.keeping_up_lie_discount));
  if (opt.option === "mislead" || opt.checkability_price) items.push("checkability " + number(opt.checkability_price));
  if (opt.option === "mislead" || opt.scrutiny_price) items.push("scrutiny " + number(opt.scrutiny_price));
  if (opt.closeness_price) items.push("closeness " + number(opt.closeness_price));
  if (opt.fixed_price) items.push("fixed " + number(opt.fixed_price));
  if (opt.spontaneity) items.push("draw " + signed(opt.spontaneity));
  return items.join(", ");
}

function opennessPartsBlock(entry, decision, counter) {
  const parts = counter && Array.isArray(counter.openness_parts) ? counter.openness_parts : [];
  if (!parts.length) {
    const worth = (counter && counter.openness || []).map((o) => o.option.replaceAll("_", " ") + " " + number(o.worth)
      + " against being open (" + termText(o.leading_terms) + ")").join("\n");
    const covers = (decision.openness_covers || []).length ? " About: " + decision.openness_covers.join(", ") + "." : "";
    return block("How open it chose to be", el("div", "study-text", (OPENNESS[entry.openness] || entry.openness) + covers),
      el("div", "muted study-text", worth));
  }
  const children = [];
  const concealed = parts.filter((p) => p.chosen !== "open");
  const summary = concealed.length
    ? concealed.map((p) => p.component + ": " + p.chosen.replaceAll("_", " ")).join(", ") + "."
    : "It chose to be open on every part.";
  children.push(el("div", "study-text", summary));
  for (const part of parts) {
    const card = el("div", "study-openness-part");
    const label = part.component + (part.kind ? " (" + part.kind + ")" : "")
      + (part.description ? " — " + part.description : "");
    card.append(el("strong", "", label));
    const drawStr = Array.isArray(part.draw) && part.draw.length
      ? " | Draw: [" + part.draw.map(number).join(", ") + "]" : "";
    const standingStr = part.facts?.standing_lie
      ? " | standing lie (age " + number(part.facts.standing_lie_age_hours) + "h)" : "";
    const meta = "Chosen: " + (part.chosen || "open").replaceAll("_", " ")
      + " | Without draw: " + (part.without_draw || "open").replaceAll("_", " ")
      + (part.noise_changed ? " (changed by draw)" : "")
      + (part.execution_part ? " | execution part (mislead not offered)" : "")
      + standingStr
      + drawStr;
    card.append(el("div", "muted study-text", meta));
    const options = Array.isArray(part.options) ? part.options : [];
    if (options.length) {
      const table = el("table", "study-table");
      const head = el("tr");
      for (const col of ["Option", "Worth (no draw)", "Reasons (fact & contribution)", "Prices"]) head.append(el("th", "", col));
      table.append(head);
      for (const opt of options) {
        const row = el("tr");
        row.append(
          el("td", "", opt.option.replaceAll("_", " ")),
          el("td", "", number(opt.worth) + " (" + number(opt.worth_without_draw) + ")"),
          el("td", "", reasonText(opt.reasons)),
          el("td", "", priceText(opt)),
        );
        table.append(row);
      }
      card.append(table);
    }
    children.push(card);
  }
  return block("How open it chose to be", ...children);
}

// What this moment did to its mood, beside where that mood rests, how far it swings and how fast it returns.
function moodBlock(mood) {
  const shown = { before: mood.valence_before, after: mood.valence_after, "rests at": mood.home,
    swing: "\u00d7" + mood.gain.toFixed(2), "halfway back in": mood.half_life_hours.toFixed(1) + " h" };
  return block("Mood", pairs(shown, Object.keys(shown)));
}

function standingBlock(standing) {
  const shown = Object.fromEntries(Object.entries({ ...STANDING, scrutiny: "scrutiny" })
    .map(([key, name]) => [name, standing[key]]));
  return block("How things stood with them", pairs(shown, Object.keys(shown)));
}

// What counted against a part it chose to decline. Decisions before willingness-1.15 did not keep that.
function declinedFor(item) {
  if (!item.granted && item.component?.feasible === false) return "could not be done";
  if (!Array.isArray(item.declined_for)) return "";
  return item.declined_for.join(", ") || "nothing in particular (chance)";
}

// The people it knew at a wake, and how things stood with each.
function peopleBlock(people) {
  const table = el("table", "study-table");
  for (const person of people) {
    const standing = Object.entries(STANDING).filter(([key]) => typeof person[key] === "number")
      .map(([key, name]) => name + " " + number(person[key]));
    const row = el("tr");
    if (typeof person.time_apart === "number") standing.push("room for casual talk " + number(person.time_apart));
    row.append(el("th", "", person.name || person.key),
      el("td", "", [...standing, "unanswered " + (person.unanswered ?? "-")].join(" \u00b7 ")));
    table.append(row);
  }
  return block("The people it knew", table);
}

// What a moment of its own could have come to: each option's worth over doing nothing, before and after chance.
function optionsBlock(options, decision) {
  const about = Object.fromEntries((decision.proposals || []).map((proposal) => [proposal.id, proposal.content]));
  const chosen = decision.selected_intention ? decision.selected_intention.id : "";
  const nothing = { id: "", kind: "nothing", worth_over_nothing_without_draw: 0, worth_over_nothing: 0 };
  const table = el("table", "study-table");
  const header = el("tr");
  for (const name of ["Option", "Before chance", "After chance", ""]) header.append(el("th", "", name));
  table.append(header);
  for (const option of [nothing, ...options]) {
    const row = el("tr");
    row.append(
      el("td", "study-text", option.kind.replaceAll("_", " ") + (about[option.id] ? ": " + about[option.id] : "")),
      el("td", "", number(option.worth_over_nothing_without_draw)),
      el("td", "", number(option.worth_over_nothing)),
      el("td", "", option.id === chosen ? "chosen" : ""));
    table.append(row);
  }
  return block("What it could do, and its worth over doing nothing", table);
}

// What development did with each item a digest proposed: which record it said it was, and what became of it.
function developmentBlock(development) {
  const parts = [];
  parts.push(el("div", "study-text", "Digestion: " + (development.status || "none")
    + (development.pending ? " (kept for a later attempt)" : "")
    + (typeof development.revision_before === "number" ? ". Self revision " + development.revision_before + " to " + development.revision_after : "")));
  const steps = development.steps || [];
  if (steps.length) {
    const table = el("table", "study-table");
    const header = el("tr");
    for (const name of ["Lane", "Record", "Said to be", "Outcome", "Size"]) header.append(el("th", "", name));
    table.append(header);
    for (const step of steps) {
      const row = el("tr");
      row.append(el("td", "", step.lane), el("td", "", step.domain + ": " + step.key),
        el("td", "", step.matched ? "same as " + step.matched : String(step.record ?? "(no answer)")),
        el("td", "", (step.side === "against" ? "against it: " : "") + (step.kind || step.status).replaceAll("_", " ") + (step.reason ? ": " + step.reason.replaceAll("_", " ") : "")
          + (step.quoted === "its_own_reply" ? " (quoting its own reply)" : "")),
        el("td", "", step.status === "accepted" ? number(step.size) : "-"));
      table.append(row);
    }
    parts.push(table);
  }
  if (development.mood_profile) parts.push(el("div", "study-text", moodProfileChange(development.mood_profile)));
  if (development.description) {
    parts.push(el("div", "study-text", "Its own description: " + development.description.status
      + (development.description.reason ? " (" + String(development.description.reason).replaceAll("_", " ") + ")" : "")));
  }
  if (development.handed_on) {
    parts.push(el("div", "study-text", development.handed_on.turns + " undigested turns were handed to Life History to wait there."));
  }
  for (const late of development.backlog || []) {
    parts.push(el("div", "study-text", "Older episode \"" + (late.title || "") + "\": " + (late.status || "")
      + (late.kept === "failed" ? ", given up on after " + late.attempts + " attempts (" + String(late.reason || "").replaceAll("_", " ") + ")" : "")));
  }
  for (const gone of development.dropped || []) {
    parts.push(el("div", "study-text", "Let go to make room: \"" + (gone.title || gone.occurrence_id) + "\"."));
  }
  return block("How it developed", ...parts);
}

function renderDetail(entry) {
  const record = entry.record || {};
  if (entry.kind === "learning_cycle" && record.learning_cycle) {
    const cycle = record.learning_cycle;
    $("studyDetail").replaceChildren(
      el("h3", "", cycle.source.title),
      el("p", "muted", [cycle.source.type, cycle.source.ref, cycle.status, when(entry.created_at)].join(" · ")),
      learningCycle(cycle, el),
    );
    return;
  }
  if (entry.kind === "look_back" && record.look_back) {
    $("studyDetail").replaceChildren(
      el("h3", "", "Look-back · " + record.look_back.change.key),
      el("p", "muted", when(entry.created_at)),
      lookBack(record.look_back, el),
    );
    return;
  }
  if (entry.kind === "testing") {
    const detail = $("studyDetail");
    detail.replaceChildren(
      el("h3", "", "Testing - " + when(entry.created_at)),
      block("Action", pairs(record, Object.keys(record))),
    );
    const raw = el("details");
    raw.append(el("summary", "", "Full record"), el("pre", "output study-raw", JSON.stringify(entry, null, 2)));
    detail.append(raw);
    return;
  }
  if (entry.kind === "development") {
    const detail = $("studyDetail");
    detail.replaceChildren(el("h3", "", "Development - " + when(entry.created_at)),
      developmentBlock(record.self_development || {}));
    const raw = el("details");
    raw.append(el("summary", "", "Full record"), el("pre", "output study-raw", JSON.stringify(entry, null, 2)));
    detail.append(raw);
    return;
  }
  const decision = record.decision || {};
  const counter = entry.counterfactual;
  const detail = $("studyDetail");
  detail.replaceChildren();
  detail.append(el("h3", "", (entry.kind === "own_activity" ? "Own activity" : "Turn " + entry.turn_id) + " - " + when(entry.created_at)));
  const columns = el("div", "study-columns");

  const said = el("div");
  said.append(el("h4", "", "What it said"));
  said.append(block("The message", el("div", "study-text", entry.user_input || "(no text)")));
  if (record.images_attached) {
    said.append(block("Images that came with it", el("div", "study-text", record.images_attached
      + (record.images_as_read ? ", read to show: " + record.images_as_read : ""))));
  }
  said.append(block("The reply", el("div", "study-text", entry.status === "complete"
    ? (entry.reply || "(nothing was said)") : "Not recorded: this turn did not finish.")));
  const deliverySummary = {
    delivery_outcome: record.delivery_outcome,
    failure_cause: record.expression_delivery?.cause || "",
    review_unavailable: record.expression_delivery?.review_unavailable ? "yes" : "",
    generation_attempts: record.generation_attempts,
  };
  said.append(block("Delivery", pairs(deliverySummary, ["delivery_outcome", "failure_cause", "review_unavailable", "generation_attempts"])));
  if (record.chosen_vs_delivered) {
    const cvd = record.chosen_vs_delivered;
    const byPart = cvd.chosen?.openness_by_component
      ? Object.entries(cvd.chosen.openness_by_component).map(([k, v]) => k + ": " + String(v).replaceAll("_", " ")).join(", ")
      : "";
    said.append(block("Chosen vs delivered", pairs({
      chosen_openness: byPart || cvd.chosen?.openness,
      chosen_declined: (cvd.chosen?.declined || []).join(", "),
      chosen_intention: cvd.chosen?.selected_intention || "",
      delivered_outcome: cvd.delivered?.outcome,
      chosen_reply: cvd.delivered?.chosen_reply ? "yes" : "no",
      findings: (cvd.delivered?.findings || []).join(", "),
    }, ["chosen_openness", "chosen_declined", "chosen_intention", "delivered_outcome", "chosen_reply", "findings"])));
  }

  if (Array.isArray(record.chosen_lies) && record.chosen_lies.length) {
    const table = el("table", "study-table");
    const head = el("tr");
    for (const col of ["Part", "What it told them", "What was true", "Capture"]) head.append(el("th", "", col));
    table.append(head);
    for (const lie of record.chosen_lies) {
      const row = el("tr");
      row.append(
        el("td", "", (lie.component_id || "") + (lie.component_description ? " — " + lie.component_description : "")),
        el("td", "study-text", lie.claim || ""),
        el("td", "study-text", lie.truth || ""),
        el("td", "", lie.capture_status || ""),
      );
      table.append(row);
    }
    said.append(block("Recorded lies (private)", table));
  } else if (record.lie_capture) {
    said.append(block("Recorded lies (private)", el("div", "muted study-text",
      "Lie capture status: " + (record.lie_capture.status || "none")
      + (record.lie_capture.reason ? " (" + record.lie_capture.reason + ")" : ""))));
  }
  if (Array.isArray(record.lies_marked_known) && record.lies_marked_known.length) {
    const lines = record.lies_marked_known.map((lie) =>
      "Turn " + (lie.turn_id || "?") + " (" + (lie.component_id || "") + "): \"" + (lie.claim || "") + "\" vs \"" + (lie.truth || "") + "\"",
    );
    said.append(block("Standing lies now known to person", el("div", "study-text", lines.join("\n"))));
  }

  const inside = el("div");
  inside.append(el("h4", "", "What was going on inside"));
  inside.append(block("What it thought (private)", el("div", "study-text", thoughtText(entry))));
  if (entry.openness || (counter && Array.isArray(counter.openness_parts) && counter.openness_parts.length)) {
    inside.append(opennessPartsBlock(entry, decision, counter));
  }
  const perceptionKeys = ["target_probability", "hostile_intent", "intensity", "affiliation", "repair_credibility", "repair_relevance"];
  if (record.perception && record.perception.caught_concealment > 0) perceptionKeys.push("caught_concealment");
  inside.append(block("What it read", pairs(record.perception || {}, perceptionKeys)));
  if (record.reading && Object.keys(record.reading).length) {
    inside.append(block("How the reading went", pairs(record.reading, Object.keys(record.reading).slice(0, 8))));
  }
  const components = el("table", "study-table");
  const header = el("tr");
  for (const name of ["Request", "Decision", "Willingness", "Margin", "Random", "Weighed most", "Declined for"]) header.append(el("th", "", name));
  components.append(header);
  const byId = Object.fromEntries(((counter && counter.components) || []).map((c) => [c.id, c]));
  for (const item of decision.components || []) {
    const id = item.component?.id;
    const row = el("tr");
    const extra = byId[id] || {};
    row.append(el("td", "", id), el("td", "", item.granted ? "granted" : "declined"),
      el("td", "", number(item.willingness)), el("td", "", number(item.margin)),
      el("td", "", number(extra.noise)), el("td", "", termText(extra.leading_terms)),
      el("td", "", declinedFor(item)));
    components.append(row);
  }
  inside.append(block("What it decided, per request", (decision.components || []).length ? components : el("span", "muted", "No requests this turn.")));
  const choice = [];
  if (decision.chosen_silence) choice.push("It chose silence.");
  const intention = decision.selected_intention;
  if (intention && intention.kind === "take_interest") {
    // Interest in the person (Round H4): not a subject of its own.
    const followed = (intention.follows_up || []).join(", ");
    choice.push("It took an interest in the person" + (followed ? " (following up " + followed + ")" : "")
      + "; familiarity " + number(intention.familiarity || 0) + ".");
  } else if (intention) {
    choice.push("It chose to " + intention.kind + ": " + (intention.content || intention.reason || ""));
  }
  if (choice.length) inside.append(block("Its own choice", el("div", "study-text", choice.join(" "))));
  if (Array.isArray(record.options) && record.options.length) inside.append(optionsBlock(record.options, decision));
  const known = decision.state && Array.isArray(decision.state.acquaintance) ? Object.fromEntries(decision.state.acquaintance) : null;
  if (known && Object.keys(known).length) inside.append(block("How well it knows them", pairs(known, Object.keys(known))));
  if (decision.stance) inside.append(block("Stance", pairs(decision.stance, Object.keys(decision.stance))));
  if (record.mood) inside.append(moodBlock(record.mood));
  if (record.relationship_state) inside.append(standingBlock(record.relationship_state));
  if (Array.isArray(record.people) && record.people.length) inside.append(peopleBlock(record.people));

  if (counter && counter.available) {
    const lines = [counter.noise_changed_outcome
      ? "The random element changed the outcome."
      : "The random element did not change the outcome."];
    for (const change of counter.changes) {
      lines.push(change.what === "grant"
        ? "Request " + change.component + ": " + (change.without_noise ? "granted" : "declined") + " without it, " + (change.with_noise ? "granted" : "declined") + " with it."
        : change.what === "openness" && change.component
          ? "Openness on " + change.component + ": " + String(change.without_noise).replaceAll("_", " ") + " without it, " + String(change.with_noise).replaceAll("_", " ") + " with it."
          : change.what + ": " + String(change.without_noise) + " without it, " + String(change.with_noise) + " with it.");
    }
    inside.append(block("Without the random element", el("div", "study-text", lines.join("\n")),
      el("div", "muted", "Random amount is at most " + number(counter.noise_bound) + " per term." + drawText(counter))));
    if ((counter.relational_leading_terms || []).length) {
      inside.append(block("Weighed most on the stance", el("div", "study-text", termText(counter.relational_leading_terms))));
    }
    if ((counter.intention_leading_terms || []).length) {
      inside.append(block("Weighed most on its own choice", el("div", "study-text", termText(counter.intention_leading_terms))));
    }
  } else {
    inside.append(block("Without the random element", el("span", "muted", counter && counter.reason
      ? "Not available: " + counter.reason : "Not recorded: this entry predates the study log.")));
  }

  if (record.self_action) {
    const act = record.self_action;
    const prop = act.proposal || {};
    const perm = act.permission || {};
    const rcpt = act.receipt || {};
    const withoutDraw = act.without_draw || {};
    const drawInfo = act.draw || {};
    const actSummary = {
      chosen: act.chosen ? "yes" : "no",
      tool: prop.tool_name || "",
      arguments: prop.arguments || {},
      motive: prop.motive_ref ? (prop.motive_ref + (prop.motive_kind ? " (" + prop.motive_kind + ")" : "")) : "",
      reason: prop.reason || "",
      price_terms: act.price_terms || {},
      draw: drawInfo.proposal !== undefined && drawInfo.proposal !== null ? drawInfo.proposal : "",
      without_draw: withoutDraw.would_choose_action ? "would act" : ("would not act" + (withoutDraw.selected_intention ? " (" + withoutDraw.selected_intention + ")" : "")),
      permission: act.permission ? (perm.allowed ? "allowed (" + (perm.autonomy_level || "") + ")" : "refused: " + (perm.reason_code || "") + (perm.reason ? " — " + perm.reason : "")) : "",
      receipt: act.receipt ? ((rcpt.success ? "succeeded" : "failed/refused") + (rcpt.output ? ": " + String(rcpt.output).slice(0, 240) : (rcpt.error ? ": " + rcpt.error : ""))) : "",
      told_person: act.chosen ? (act.openness === "hold_back" ? "held back (did not tell)" : (act.told_person ? "open (told)" : "open")) : "",
    };
    inside.append(block("Action of its own accord", pairs(actSummary, [
      "chosen", "tool", "arguments", "motive", "reason", "price_terms", "draw",
      "without_draw", "permission", "receipt", "told_person",
    ])));
  }
  if (Array.isArray(record.plan_events) && record.plan_events.length) {
    const table = el("table", "study-table");
    const head = el("tr");
    for (const col of ["Event", "Plan", "Details"]) head.append(el("th", "", col));
    table.append(head);
    for (const ev of record.plan_events) {
      const row = el("tr");
      const bits = [];
      if (ev.goal) bits.push(ev.goal);
      if (ev.basis) bits.push("basis=" + ev.basis);
      if (ev.step_id) bits.push(ev.step_id + (ev.tool_name ? " (" + ev.tool_name + ")" : ""));
      if (ev.promise_price !== undefined) bits.push("promise_price=" + number(ev.promise_price));
      if (ev.outweighed_by && Object.keys(ev.outweighed_by).length) {
        bits.push("outweighed_by=" + Object.entries(ev.outweighed_by).map(([k, v]) => k + ":" + number(v)).join(", "));
      }
      if (ev.chosen_instead) bits.push("instead=" + ev.chosen_instead);
      if (ev.reason) bits.push(ev.reason);
      if (ev.receipt) bits.push(ev.receipt.success ? "receipt=ok" : ("receipt=fail" + (ev.receipt.error ? " (" + ev.receipt.error + ")" : "")));
      row.append(
        el("td", "", ev.kind || ""),
        el("td", "", ev.plan_id || "-"),
        el("td", "study-text", bits.join(" | ") || "-"),
      );
      table.append(row);
    }
    inside.append(block("Plan events", table));
  }
  if (record.learning_cycle) {
    inside.append(block("Learning cycle", learningCycle(record.learning_cycle, el)));
  }
  if (record.self_development && (record.self_development.steps || record.self_development.description
      || record.self_development.backlog || record.self_development.handed_on)) {
    inside.append(developmentBlock(record.self_development));
  }
  columns.append(said, inside);
  detail.append(columns);
  const raw = el("details");
  raw.append(el("summary", "", "Full record"), el("pre", "output study-raw", JSON.stringify(entry, null, 2)));
  detail.append(raw);
}

async function exportJson() {
  const res = await ownerFetch("/study/export?" + filterQuery());
  if (!res.ok) throw new Error("Study export HTTP " + res.status);
  const url = URL.createObjectURL(await res.blob());
  const link = el("a");
  link.href = url;
  link.download = "study-log.json";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);  // after the download has begun
}

function guarded(action) {
  return () => action().catch((error) => notice(error.message || String(error)));
}

function ensureLoaded() {
  if (!state.loaded) guarded(() => load(false))();
}

for (const id of ["studyFilterDeclined", "studyFilterSelf", "studyFilterNoise", "studyFilterHeldBack", "studyFilterMisled", "studyFilterSelfActed"]) {
  $(id)?.addEventListener("change", guarded(() => load(false)));
}
$("studyRefreshBtn").addEventListener("click", guarded(() => load(false)));
$("studyCountsSpan")?.addEventListener("change", guarded(loadCounts));
$("studyMoreBtn").addEventListener("click", guarded(() => load(true)));
$("studyExportBtn").addEventListener("click", guarded(exportJson));
for (const trigger of document.querySelectorAll("[data-page='study']")) trigger.addEventListener("click", ensureLoaded);
window.addEventListener("hashchange", () => { if (location.hash === "#study") ensureLoaded(); });
if (location.hash === "#study") ensureLoaded();
