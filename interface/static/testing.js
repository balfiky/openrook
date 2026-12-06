// Settings > Testing: the controls that reach inside the character. They are the owner's, for testing,
// and are not in the chat. A conversation that goes quiet is digested by itself; these only let the owner
// do it, or rest the character, on purpose.
import { $, el, notice, ownerRequest, guarded } from "/admin/assets/owner-tools.js";

const state = { sessions: [], selected: "", questions: [], questionCounts: {} };

function parts(key) {
  const item = state.sessions.find((entry) => entry.session_key === key);
  if (item && item.platform === "owner") {
    return { session_key: key };
  }
  const [platform = "web", userId = "default", ...rest] = String(key || "").split(":");
  return { platform, user_id: userId, chat_id: rest.join(":") || "default" };
}

function show(title, data) {
  const out = $("testingOutput");
  out.hidden = false;
  out.textContent = title + "\n" + JSON.stringify(data, null, 2);
}

function selected() {
  const key = $("testingSession").value;
  if (!key) throw new Error("Choose an active session first. Send a message in the chat to start one.");
  return key;
}

function renderSessions() {
  const select = $("testingSession");
  const keep = select.value || state.selected;
  select.replaceChildren();
  if (!state.sessions.length) {
    select.append(el("option", "", "No active session"));
    select.firstChild.value = "";
  }
  for (const item of state.sessions) {
    const label = (item.platform === "owner" ? "owner · " : "") + item.session_key;
    const option = el("option", "", label + " - " + (item.emotion_label || "") + ", energy "
      + (typeof item.energy === "number" ? item.energy.toFixed(2) : "?"));
    option.value = item.session_key;
    select.append(option);
  }
  if (keep && state.sessions.some((item) => item.session_key === keep)) select.value = keep;
  const none = !state.sessions.length;
  for (const id of ["testingRestBtn", "testingEndBtn", "testingResetBtn"]) $(id).disabled = none;
  $("testingSessionCount").textContent = state.sessions.length + " active";
}

function renderQuestions() {
  const countsEl = $("testingOpenQuestionsCounts");
  if (countsEl) {
    const c = state.questionCounts || {};
    countsEl.textContent = `open ${Number(c.open || 0)} · pursuing ${Number(c.pursuing || 0)} · resolved ${Number(c.resolved || 0)} · abandoned ${Number(c.abandoned || 0)}`;
  }
  const list = $("testingOpenQuestions");
  if (!list) return;
  list.replaceChildren();
  if (!state.questions.length) {
    list.append(el("p", "empty-copy", "No open questions waiting right now."));
    return;
  }
  for (const q of state.questions) {
    const id = Number(q.id || 0);
    const row = el("article", "life-row compact");
    const head = el("div", "life-row-head");
    const sourceLabel = String(q.source_kind || "open_question").replaceAll("_", " ");
    const meta = `priority ${Number(q.priority || 0).toFixed(2)}`
      + (q.target_drive ? ` · drive=${q.target_drive}` : "")
      + (q.status ? ` · ${q.status}` : "");
    head.append(el("strong", "", sourceLabel), el("span", "", meta));
    const text = el("div", "life-change", String(q.prompt_text || ""));
    const actions = el("div", "button-row end");
    const resolveBtn = el("button", "secondary", "Resolve");
    resolveBtn.type = "button";
    resolveBtn.dataset.resolveOq = String(id);
    resolveBtn.addEventListener("click", guarded(() => resolveQuestion(id)));
    const abandonBtn = el("button", "secondary", "Abandon");
    abandonBtn.type = "button";
    abandonBtn.dataset.abandonOq = String(id);
    abandonBtn.addEventListener("click", guarded(() => abandonQuestion(id)));
    actions.append(resolveBtn, abandonBtn);
    row.append(head, text, actions);
    list.append(row);
  }
}

async function refreshQuestions() {
  const [openData, pursuingData] = await Promise.all([
    ownerRequest("/admin/life/open-questions?status=open"),
    ownerRequest("/admin/life/open-questions?status=pursuing"),
  ]);
  state.questions = [...(openData.questions || []), ...(pursuingData.questions || [])];
  state.questionCounts = openData.counts || {};
  renderQuestions();
}

async function refresh() {
  const [sessionsData] = await Promise.all([
    ownerRequest("/v1/sessions"),
    refreshQuestions().catch(() => {
      state.questions = [];
      state.questionCounts = {};
      renderQuestions();
    }),
  ]);
  state.sessions = sessionsData.sessions || [];
  renderSessions();
}

async function rest() {
  const body = { ...parts(selected()), hours: 1 };
  show("Rest, one simulated hour", await ownerRequest("/v1/owner/sessions/rest", { method: "POST", body: JSON.stringify(body) }));
  await refresh();
}

async function endSession() {
  const body = parts(selected());
  show("End session (digested)", await ownerRequest("/v1/owner/sessions/end", { method: "POST", body: JSON.stringify(body) }));
  await refresh();
}

async function resetSession() {
  const key = selected();
  const expected = "RESET " + key;
  const typed = window.prompt("This digests and closes the session. Type exactly: " + expected);
  if (typed === null) return;
  if (typed !== expected) throw new Error("The confirmation did not match.");
  show("Reset session", await ownerRequest("/admin/sessions/reset", {
    method: "POST", body: JSON.stringify({ session_key: key, confirmation: typed }),
  }));
  await refresh();
}

async function wipe() {
  const platform = $("testingWipePlatform").value.trim();
  const userId = $("testingWipeUser").value.trim();
  if (!platform || !userId) throw new Error("Enter the platform and the user id whose memory to wipe.");
  const expected = "DELETE " + platform + ":" + userId;
  const typed = window.prompt(
    "This permanently removes that person's folder, sessions, relationship memory, study-log entries, "
    + "waiting episodes and own-life records without digesting their open conversation. "
    + "What the character already became from earlier digested conversations is not undone. "
    + "Type exactly: " + expected
  );
  if (typed === null) return;
  if (typed !== expected) throw new Error("The confirmation did not match.");
  show("Memory wipe", await ownerRequest("/admin/users/delete", {
    method: "POST", body: JSON.stringify({ platform, user_id: userId, confirmation: typed }),
  }));
  await refresh();
  notice("That person's data was deleted.");
}

async function abandonQuestion(id) {
  show("Abandon open question #" + id, await ownerRequest(`/admin/testing/open-questions/${id}/abandon`, { method: "POST" }));
  await refreshQuestions();
}

async function resolveQuestion(id) {
  show("Resolve open question #" + id, await ownerRequest(`/admin/testing/open-questions/${id}/resolve`, { method: "POST" }));
  await refreshQuestions();
}

async function runMetabolismTick() {
  show("Metabolism decay tick", await ownerRequest("/admin/testing/metabolism/tick", { method: "POST" }));
  await refreshQuestions();
}

$("testingRefreshBtn").addEventListener("click", guarded(refresh));
$("testingRestBtn").addEventListener("click", guarded(rest));
$("testingEndBtn").addEventListener("click", guarded(endSession));
$("testingResetBtn").addEventListener("click", guarded(resetSession));
$("testingWipeBtn").addEventListener("click", guarded(wipe));
$("testingMetabolismTickBtn")?.addEventListener("click", guarded(runMetabolismTick));
const ensure = () => guarded(refresh)();
for (const trigger of document.querySelectorAll("[data-page='testing']")) trigger.addEventListener("click", ensure);
window.addEventListener("hashchange", () => { if (location.hash === "#testing") ensure(); });
if (location.hash === "#testing") ensure();
