// Settings > Testing: the controls that reach inside the character. They are the owner's, for testing,
// and are not in the chat. A conversation that goes quiet is digested by itself; these only let the owner
// do it, or rest the character, on purpose.
import { $, el, notice, ownerRequest, guarded } from "/admin/assets/owner-tools.js";

const state = { sessions: [], selected: "" };

function parts(key) {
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
    const option = el("option", "", item.session_key + " - " + (item.emotion_label || "") + ", energy "
      + (typeof item.energy === "number" ? item.energy.toFixed(2) : "?"));
    option.value = item.session_key;
    select.append(option);
  }
  if (keep && state.sessions.some((item) => item.session_key === keep)) select.value = keep;
  const none = !state.sessions.length;
  for (const id of ["testingRestBtn", "testingEndBtn", "testingResetBtn"]) $(id).disabled = none;
  $("testingSessionCount").textContent = state.sessions.length + " active";
}

async function refresh() {
  const data = await ownerRequest("/v1/sessions");
  state.sessions = data.sessions || [];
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
  const typed = window.prompt("This permanently deletes that person's memory and sessions. The character's own life is kept. Type exactly: " + expected);
  if (typed === null) return;
  if (typed !== expected) throw new Error("The confirmation did not match.");
  show("Memory wipe", await ownerRequest("/admin/users/delete", {
    method: "POST", body: JSON.stringify({ platform, user_id: userId, confirmation: typed }),
  }));
  await refresh();
  notice("That person's data was deleted.");
}

$("testingRefreshBtn").addEventListener("click", guarded(refresh));
$("testingRestBtn").addEventListener("click", guarded(rest));
$("testingEndBtn").addEventListener("click", guarded(endSession));
$("testingResetBtn").addEventListener("click", guarded(resetSession));
$("testingWipeBtn").addEventListener("click", guarded(wipe));
const ensure = () => guarded(refresh)();
for (const trigger of document.querySelectorAll("[data-page='testing']")) trigger.addEventListener("click", ensure);
window.addEventListener("hashchange", () => { if (location.hash === "#testing") ensure(); });
if (location.hash === "#testing") ensure();
