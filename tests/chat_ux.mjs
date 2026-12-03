// Run the real chat module against a small DOM and controllable network/clock.
// Markdown rendering itself is covered elsewhere; connection feedback must use
// text nodes even when the backend's error contains HTML.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const staticRoot = new URL("../interface/static/", import.meta.url);
const escapeHtml = value => String(value).replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

class Element {
  constructor(tagName = "div") {
    this.tagName = tagName;
    this.children = [];
    this.attributes = {};
    this.dataset = {};
    this.value = "";
    this.disabled = false;
    this.hidden = false;
    this.focused = false;
    this.text = "";
    this.html = null;
    this.htmlWrites = 0;
    this.isConnected = true;
    this.listeners = {};
    const properties = new Map();
    this.style = {
      setProperty: (key, value) => properties.set(key, value),
      getPropertyValue: key => properties.get(key) ?? "",
    };
    const classes = new Set();
    this.classList = {
      add: value => classes.add(value),
      remove: value => classes.delete(value),
      contains: value => classes.has(value),
      toggle: (value, enabled) => enabled ? classes.add(value) : classes.delete(value),
    };
  }
  set textContent(value) {
    this.text = String(value);
    this.html = null;
    this.children = [];
  }
  get textContent() {
    return this.text + this.children.map(child => child.textContent).join("");
  }
  set innerHTML(value) {
    this.html = String(value);
    this.text = "";
    this.children = [];
    this.htmlWrites++;
  }
  get innerHTML() { return this.html ?? escapeHtml(this.text); }
  appendChild(child) { this.children.push(child); return child; }
  append(...children) { children.forEach(child => this.appendChild(child)); }
  querySelector(selector) {
    this.matches ||= new Map();
    if (!this.matches.has(selector)) {
      const child = new Element();
      child.className = selector.slice(1);
      this.matches.set(selector, child);
      this.appendChild(child);
    }
    return this.matches.get(selector);
  }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; }
  addEventListener(name, handler) { this.listeners[name] = handler; }
  dispatchEvent(event) { return this.listeners[event.type]?.(event); }
  replaceChildren() { this.children = []; this.value = ""; }
  before(element) { this.row = element; }
  after(element) { this.hint = element; }
  closest() { return this; }
  remove() { this.removed = true; }
  focus() { this.focused = true; }
}

const storage = () => {
  const values = new Map();
  return {
    getItem: key => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: key => values.delete(key),
  };
};
const response = (data, status = 200) => ({
  ok: status >= 200 && status < 300, status, text: async () => JSON.stringify(data),
});
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
};

function setup() {
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) {
      const el = new Element();
      el.id = id;
      elements.set(id, el);
    }
    return elements.get(id);
  };
  const calls = [];
  const bootCalls = [];
  const timers = new Map();
  let now = 0;
  let timerId = 0;
  let respond = async () => response({});
  let initialSettings = true;
  let initialHistory = true;
  const settingsRequest = deferred();
  const sessionStore = storage();
  const document = {
    getElementById: id => id === "chatBackendStatus" && element("emptyState").removed ? null : element(id),
    createElement: tag => new Element(tag),
    querySelectorAll: selector => {
      if (selector === ".message-row.assistant .msg-name") {
        return element("messages").children
          .filter(child => child.className === "message-row assistant")
          .map(child => child.querySelector(".msg-name"));
      }
      return [];
    },
    addEventListener() {},
    documentElement: new Element("html"),
  };
  const context = vm.createContext({
    document, console, URLSearchParams, Event,
    localStorage: storage(), sessionStorage: sessionStore,
    crypto: { randomUUID: () => "test-id" },
    window: { prompt: () => null, confirm: () => false, history: { replaceState() {} }, location: { pathname: "/", search: "" } },
    location: { pathname: "/", search: "" },
    MutationObserver: class { observe() {} },
    requestAnimationFrame: callback => callback(),
    setTimeout(callback, delay) {
      timers.set(++timerId, { callback, at: now + delay });
      return timerId;
    },
    clearTimeout: id => timers.delete(id),
    fetch(url, options) {
      if (url.startsWith("/session/history?") && initialHistory) {
        initialHistory = false;
        bootCalls.push(url);
        return Promise.resolve(response({ history: [] }));
      }
      // Initial chat status hydration is outside these action tests. Keep it
      // pending, so it cannot race the state transitions under test.
      if (url === "/chat/status" && initialSettings) {
        initialSettings = false;
        bootCalls.push(url);
        return settingsRequest.promise;
      }
      calls.push({ url, options });
      return respond(url, options);
    },
    marked: { setOptions() {}, parse: text => escapeHtml(text) },
    DOMPurify: { sanitize: text => text },
    AdminOverlayState: {}, DebugState: {}, PersonaPanelState: {}, WizardState: {},
  });
  for (const name of ["lib/http.js", "lib/shared.js", "lib/llm-status.js", "lib/llm-model-picker.js", "chat.js"]) {
    const source = readFileSync(new URL(name, staticRoot), "utf8")
      .replace(/^import .+;\r?\n/gm, "").replace(/^export /gm, "");
    vm.runInContext(source, context, { filename: name });
  }
  vm.runInContext(`
    globalThis.subject = {
      sendMessage, connectionSummary, renderConnectionResult,
      addMessage, restoreConversation, historyReady, settingsReady, applyAgentName,
      backendLabel, healthLabel, authHeaders, setApiToken, setOwnerToken,
      wizardSelectPreset, wizardSaveLLM, wizardSaveRuntimeChannels, wizardRenderSummary,
      wizardFinish, wizardSaveSoul, openWizardFromDrawer, wizardDismiss, modelPickerFor,
      stubSettingsHydration() { applySettings = () => {}; },
      selectBackend(name) { currentBackend = name; },
      seedReply() { addMessage("Previous reply", "assistant"); },
      seedSoulPresets(presets) { wizardSoulPresets = presets; },
    };
  `, context);
  return {
    ...context.subject, element, calls, bootCalls, timers, sessionStorage: sessionStore,
    wizardState: context.WizardState, root: document.documentElement,
    respondWith(handler) { respond = handler; },
    promptWith(value) { context.window.prompt = () => value; },
    confirmWith(fn) { context.window.confirm = typeof fn === "function" ? fn : () => !!fn; },
    resolveStatus(data) { settingsRequest.resolve(response(data)); },
    failSettings(error) { settingsRequest.reject(error); },
    advance(milliseconds) {
      now += milliseconds;
      for (const [id, timer] of timers) {
        if (timer.at <= now) {
          timers.delete(id);
          timer.callback();
        }
      }
    },
    notice() {
      return element("messages").children.findLast(child => child.className === "session-notice");
    },
  };
}

const scenario = process.argv[2];
const app = setup();
await app.historyReady;

if (scenario === "history_auth_restore") {
  app.respondWith(() => response({ detail: "Sign in required" }, 401));
  assert.equal(await app.restoreConversation(), false);
  app.promptWith("history-token");
  app.element("msgInput").value = "Continue";
  app.respondWith((url, options) => {
    if (url.startsWith("/session/history?")) {
      if (!options.headers.Authorization) return response({ detail: "Sign in required" }, 401);
      assert.equal(options.headers.Authorization, "Bearer history-token");
      return response({ history: [
        { role: "user", content: "Earlier message" },
        { role: "assistant", content: "Earlier reply" },
      ] });
    }
    assert.equal(url, "/chat");
    assert.equal(options.headers.Authorization, "Bearer history-token");
    const visibleRows = app.element("messages").children.filter(child => !child.removed);
    assert.match(visibleRows[0].innerHTML, /Earlier message/);
    assert.match(visibleRows[1].innerHTML, /Earlier reply/);
    assert.match(visibleRows[2].innerHTML, /Continue/);
    return response({ response: "New reply" });
  });
  await app.sendMessage();
  assert.equal(app.calls.filter(call => call.url === "/chat").length, 1);
  assert.equal(app.element("messages").children.filter(child => !child.removed).length, 4);
} else if (scenario === "history_settings_race") {
  app.respondWith(() => response({ history: [{ role: "assistant", content: "Earlier reply" }] }));
  await app.restoreConversation();
  assert.equal(app.element("emptyState").removed, true);
  app.failSettings(new Error("Settings unavailable"));
  await app.settingsReady;
  app.applyAgentName("Changed Name");
  const reply = app.element("messages").children[0];
  assert.equal(reply.querySelector(".msg-name").textContent, "Changed Name");
} else if (["history_restore", "history_restore_failure"].includes(scenario)) {
  app.element("msgInput").value = "Keep draft";
  const pending = deferred();
  app.respondWith(() => pending.promise);
  const restored = app.restoreConversation();
  assert.equal(app.element("sendBtn").disabled, true);
  await app.sendMessage();
  assert.equal(app.calls.length, 1, "History must load before a new turn or session action");
  assert.match(app.calls[0].url, /^\/session\/history\?user_id=test-id&chat_id=test-id$/);
  pending.resolve(scenario === "history_restore_failure"
    ? response({ detail: "Unavailable" }, 503)
    : response({ history: [
      { role: "user", content: "I prefer bullet points <script>" },
      { role: "assistant", content: "I will remember." },
      { role: "system", content: "Never display this" },
    ] }));
  await restored;
  assert.equal(app.element("sendBtn").disabled, false);
  assert.equal(app.element("msgInput").value, "Keep draft");
  if (scenario === "history_restore") {
    const rows = app.element("messages").children;
    assert.equal(rows.length, 2);
    assert.equal(rows[0].className, "message-row user");
    assert.match(rows[0].innerHTML, /bullet points &lt;script&gt;/);
    assert.equal(rows[1].className, "message-row assistant");
    assert.match(rows[1].innerHTML, /I will remember/);
    assert.equal(app.element("emptyState").removed, true);
  } else {
    assert.match(app.notice().textContent, /Could not restore earlier messages/);
  }
} else if (scenario === "chat_pending") {
  app.element("msgInput").value = "First message";
  const pending = deferred();
  app.respondWith(url => url.startsWith("/debug") ? response({}) : pending.promise);
  const finished = app.sendMessage();
  assert.equal(app.calls.length, 1);
  assert.equal(app.element("sendBtn").disabled, true);
  app.element("msgInput").value = "Keep this draft";
  await app.sendMessage();
  assert.equal(app.calls.length, 1, "No overlapping chat request is allowed");
  assert.equal(app.element("msgInput").value, "Keep this draft");
  pending.resolve(response({
    response: "Hello", memories_written: 1, energy_before: 0.4, energy_after: 0.8,
  }));
  await finished;
  assert.equal(app.element("sendBtn").disabled, false);
  await app.sendMessage();
  assert.equal(app.calls.filter(call => call.url === "/chat").length, 2, "A subsequent message must still work");
} else if (["slow_reply", "fast_reply", "backend_failure", "network_failure", "plaintext_failure"].includes(scenario)) {
  app.selectBackend("Codex CLI");
  app.element("msgInput").value = "Hello";
  const pending = deferred();
  app.respondWith(() => pending.promise);
  const finished = app.sendMessage();
  assert.equal(app.element("typingRow").classList.contains("visible"), true);
  assert.equal(app.element("typingLabel").textContent, "Thinking…");
  app.advance(7999);
  assert.equal(app.element("typingLabel").textContent, "Thinking…");
  if (scenario !== "fast_reply") {
    app.advance(1);
    assert.match(app.element("typingLabel").textContent, /Still thinking — Codex CLI/);
  }
  if (scenario === "network_failure") {
    pending.reject(new Error("Network unavailable"));
  } else if (scenario === "plaintext_failure") {
    pending.resolve({ok: false, status: 500, text: async () => "Internal Server Error"});
  } else if (scenario === "backend_failure") {
    pending.resolve(response({ llm_error: {
      message: "Codex is not logged in.", action: "Run codex login.",
    } }, 503));
  } else {
    pending.resolve(response({ response: "Hello back" }));
  }
  await finished;
  assert.equal(app.element("typingRow").classList.contains("visible"), false);
  assert.equal(app.timers.size, 0, "The slow-response timer must be cleared on every outcome");
  const label = app.element("typingLabel").textContent;
  app.advance(60000);
  assert.equal(app.element("typingLabel").textContent, label);
  assert.equal(app.element("msgInput").focused, true);
  if (scenario.endsWith("failure")) {
    assert.match(app.notice().textContent, /Could not get a reply/);
    assert.match(app.notice().textContent, scenario === "backend_failure"
      ? /Codex is not logged in\. Run codex login\./
      : scenario === "plaintext_failure" ? /Internal Server Error/ : /Network unavailable/);
    assert.doesNotMatch(app.notice().textContent, /Unexpected token|JSON/);
    assert.equal(app.notice().children[0].href, "/settings#settings");
  } else {
    assert.match(app.element("messages").children.at(-1).innerHTML, /Hello back/);
  }
} else if (scenario === "connection_result") {
  const output = new Element();
  const unsafe = '<img src=x onerror="throw new Error(1)">';
  app.renderConnectionResult(output, {
    ok: false, diagnostic: { message: unsafe, action: "Run codex login.", detail: unsafe },
  });
  assert.equal(output.hidden, false);
  assert.equal(output.htmlWrites, 0);
  assert.match(output.textContent, /Run codex login/);
  assert.equal(output.children.length, 1);
  const disclosure = output.children[0];
  assert.equal(disclosure.tagName, "details");
  assert.equal(disclosure.children[0].tagName, "summary");
  assert.equal(disclosure.children[0].textContent, "Technical details");
  assert.equal(disclosure.children[1].tagName, "pre");
  assert.equal(disclosure.children[1].textContent, unsafe);
  assert.equal(disclosure.children[1].htmlWrites, 0);
  assert.equal(disclosure.children[1].children.length, 0);
  app.renderConnectionResult(output, { ok: true, live: true });
  assert.match(output.textContent, /Connection working/);
  assert.equal(output.children.length, 0, "A later success must clear stale error details");
} else if (scenario === "connection_summary") {
  assert.match(app.connectionSummary({ ok: true, live: true }), /sample reply received/);
  assert.match(app.connectionSummary({ ok: true, live: false }), /not tested/);
  assert.equal(app.connectionSummary({ error: "Unavailable" }), "Unavailable");
  assert.equal(app.connectionSummary({ detail: "Authentication required" }), "Authentication required");
  assert.equal(app.connectionSummary({ detail: [{ msg: "Set a model" }] }), "Set a model");
  assert.equal(app.connectionSummary({ detail: { message: "Authentication required" } }), "Authentication required");
  assert.match(app.connectionSummary({ detail: { unexpected: true } }), /Settings/);
  assert.match(app.connectionSummary({ warnings: [{ message: "Set a model" }] }), /Set a model/);
  assert.match(app.connectionSummary({}), /Settings/);
  assert.equal(app.backendLabel({ llm_backend: "codex" }), "Codex CLI");
  assert.equal(app.backendLabel({
    llm_backend: "openai_compatible", llm_base_url: "http://localhost:11434/v1",
  }), "Ollama");
  assert.equal(app.backendLabel({
    llm_backend: "provider", llm_base_url: "https://openrouter.ai/api/v1",
  }), "OpenRouter");
  assert.match(app.healthLabel({ status: "error" }), /Last recorded error/);
  assert.match(app.healthLabel({}), /Not tested/);
} else if (scenario === "wizard_model_choice") {
  app.stubSettingsHydration();
  app.respondWith(async (url, options) => {
    if (url === "/admin/llm/models") {
      return response({ok: true, models: [
        {id: "installed-first"}, {id: "installed-second"},
      ]});
    }
    if (url === "/admin/config") return response({config: {}});
    throw new Error("Unexpected request: " + url);
  });
  app.wizardSelectPreset("local");
  await app.modelPickerFor("wiz").refresh();
  const input = app.element("wiz-llm_model");
  assert.equal(input.value, "", "Multiple models must not silently select the first");
  const select = input.row.children[0];
  select.value = "installed-second";
  select.dispatchEvent(new Event("change"));
  await app.wizardSaveLLM();
  let save = app.calls.findLast(call => call.url === "/admin/config" && call.options?.method === "POST");
  assert.equal(JSON.parse(save.options.body).llm_model, "installed-second");
  app.wizardRenderSummary();
  assert.match(app.element("wiz-summary").innerHTML, /installed-second/);
  input.value = "manual-choice";
  await app.wizardSaveLLM();
  save = app.calls.findLast(call => call.url === "/admin/config" && call.options?.method === "POST");
  assert.equal(JSON.parse(save.options.body).llm_model, "manual-choice");
} else if (scenario === "wizard_preserves_independence_setting") {
  app.stubSettingsHydration();
  for (const enabled of [false, true]) {
    app.respondWith(async () => response({config: {character_independence: enabled}}));
    await app.wizardSaveRuntimeChannels();
    const save = app.calls.findLast(call =>
      call.url === "/admin/config" && call.options?.method === "POST");
    assert.equal(JSON.parse(save.options.body).character_independence, enabled);
    app.wizardRenderSummary();
    assert.doesNotMatch(app.element("wiz-summary").innerHTML, /Independence/);
  }
} else if (scenario === "wizard_presets_no_model") {
  app.respondWith(async () => response({ok: true, models: []}));
  for (const preset of ["local", "vllm", "hosted", "openrouter", "codex"]) {
    app.element("wiz-llm_model").value = "previously-chosen";
    app.wizardSelectPreset(preset);
    assert.equal(app.element("wiz-llm_model").value, "", preset);
    assert.ok(!app.element("wiz-llm_model").placeholder.includes("previously-chosen"));
  }
} else if (scenario === "boot_calls_chat_status_not_admin") {
  assert.ok(app.bootCalls.includes("/chat/status"));
  assert.equal(app.calls.some(call => call.url.startsWith("/admin")), false);
  app.resolveStatus({ name: "Wren", ready: true, setup_required: false });
  await app.settingsReady;
  assert.equal(app.element("headerLogo").textContent, "Wren");
  assert.equal(app.element("chatBackendStatus").textContent, "Ready");
  assert.equal(app.calls.some(call => call.url.startsWith("/admin")), false);
} else if (scenario === "wizard_finish_stores_and_shows_owner_token") {
  app.respondWith(async (url, options) => {
    if (url === "/admin/config" && (!options || !options.method)) {
      return response({ config: { llm_backend: "openai_compatible" } });
    }
    if (url === "/admin/config" && options?.method === "POST") {
      const body = JSON.parse(options.body);
      assert.equal(body.setup_completed, true);
      return response({ config: body, generated_owner_token: "fresh-owner-secret" });
    }
    if (url === "/chat/status") {
      return response({ name: "OpenRook", ready: true, setup_required: false });
    }
    throw new Error("Unexpected request: " + url);
  });
  await app.wizardFinish();
  assert.equal(app.sessionStorage.getItem("openrook_owner_token"), "fresh-owner-secret");
  assert.equal(app.element("wiz-owner-token").textContent, "fresh-owner-secret");
  assert.equal(app.element("wiz-owner-token-box").hidden, false);
  assert.equal(app.element("wiz-back-6").hidden, true);
  // Second press closes the wizard and clears the displayed token from the DOM.
  await app.wizardFinish();
  assert.equal(app.element("wiz-owner-token").textContent, "");
  assert.equal(app.element("wiz-owner-token-box").hidden, true);
  assert.equal(app.wizardState.open, false);
} else if (scenario === "owner_route_never_falls_back_to_chat_token") {
  app.setApiToken("chat-only-token");
  app.setOwnerToken("");
  assert.equal(app.authHeaders({}, "/chat").Authorization, "Bearer chat-only-token");
  assert.equal(app.authHeaders({}, "/session/history?user_id=a").Authorization, "Bearer chat-only-token");
  assert.equal(app.authHeaders({}, "/admin/config").Authorization, undefined);
  assert.equal(app.authHeaders({}, "/study/entries").Authorization, undefined);
  assert.equal(app.authHeaders({}, "/v1/sessions").Authorization, undefined);
  assert.equal(app.authHeaders({}, "/session/end").Authorization, undefined);
  assert.equal(app.authHeaders({}, "/rest").Authorization, undefined);
  app.setOwnerToken("real-owner-token");
  assert.equal(app.authHeaders({}, "/admin/config").Authorization, "Bearer real-owner-token");
  assert.equal(app.authHeaders({}, "/session/end").Authorization, "Bearer real-owner-token");
  assert.equal(app.authHeaders({}, "/rest").Authorization, "Bearer real-owner-token");
  assert.equal(app.authHeaders({}, "/chat").Authorization, "Bearer chat-only-token");
  assert.equal(app.authHeaders({}, "/session/history?user_id=a").Authorization, "Bearer chat-only-token");
} else if (scenario === "drawer_open_wizard_on_lived_character_enters_replace_flow") {
  app.setOwnerToken("real-owner-token");
  const warning = "This replaces the current character. It is archived first and can be restored.";
  const confirms = [];
  app.confirmWith(msg => { confirms.push(msg); return false; });
  app.respondWith(async (url, options) => {
    if (url === "/admin/character") {
      return response({ lived: true, living: true, warning });
    }
    if (url === "/admin/soul/presets") {
      return response({ presets: [{ id: "steady", name: "Steady", soul: { name: "Steady", identity: "Calm.", voice: "Plain." } }] });
    }
    if (url === "/admin/character/replace" && options?.method === "POST") {
      const body = JSON.parse(options.body);
      assert.equal(body.confirmation, "REPLACE");
      return response({ soul: body, archived_previous: { id: "20261203T000000Z-old" } });
    }
    throw new Error("Unexpected request: " + url);
  });
  // Canceling the warning keeps the wizard closed.
  await app.openWizardFromDrawer();
  assert.equal(confirms.length, 1);
  assert.match(confirms[0], /replaces the current character/i);
  assert.equal(app.wizardState.open, undefined);
  assert.equal(app.calls.some(c => c.url === "/admin/soul"), false);

  // Confirming enters the new-character flow and posts to /admin/character/replace (never /admin/soul).
  app.confirmWith(msg => { confirms.push(msg); return true; });
  await app.openWizardFromDrawer();
  assert.equal(app.wizardState.open, true);
  assert.equal(app.wizardState.step, 4);
  assert.equal(app.element("wizNewCharacterWarning").hidden, false);
  app.seedSoulPresets([{ id: "steady", name: "Steady", soul: { name: "Steady", identity: "Calm.", voice: "Plain." } }]);
  app.element("wiz-soul-archetype").value = "steady";
  app.element("wiz-soul-name").value = "Moth";
  app.element("wiz-soul-identity").value = "A fresh character.";
  await app.wizardSaveSoul();
  const replaceCall = app.calls.find(c => c.url === "/admin/character/replace");
  assert.ok(replaceCall, "expected POST /admin/character/replace");
  assert.equal(JSON.parse(replaceCall.options.body).confirmation, "REPLACE");
  assert.equal(app.calls.some(c => c.url === "/admin/soul"), false);
  assert.match(app.element("wiz-soul-result").textContent, /archived as 20261203T000000Z-old/);
} else if (scenario === "empty_reply_chosen_silence") {
  app.applyAgentName("Wren");
  app.element("msgInput").value = "Hello?";
  app.respondWith(() => response({ response: "", empty_kind: "chosen_silence" }, 200));
  await app.sendMessage();
  const rows = app.element("messages").children.filter(child => !child.removed);
  assert.equal(rows.length, 1, "Only the user's message should appear on chosen silence");
  assert.equal(rows[0].className, "message-row user");
  assert.equal(app.notice(), undefined, "Chosen silence must show no notice and no error");
} else if (scenario === "empty_reply_expression_failure") {
  const notices = [];
  for (const name of ["Wren", "Rook"]) {
    app.applyAgentName(name);
    app.element("msgInput").value = "Tell me anyway";
    app.respondWith(() => response({
      detail: "No reply could be sent for this turn.",
      empty_kind: "expression_failure",
    }, 503));
    await app.sendMessage();
    const n = app.notice();
    assert.ok(n, "Expression failure must show a status notice");
    assert.equal(n.attributes.role, "status");
    assert.equal(n.dataset.emptyKind, "expression_failure");
    assert.equal(n.children.length, 0, "Expression failure notice has no settings link");
    notices.push(n.textContent);
  }
  assert.equal(notices[0], notices[1], "Notice text must be the same for every character");
  assert.doesNotMatch(notices[0], /Wren|Rook/);
  const assistantBubbles = app.element("messages").children.filter(c => c.className === "message-row assistant");
  assert.equal(assistantBubbles.length, 0, "Expression failure must produce no assistant chat bubble");
} else if (scenario === "empty_reply_backend_failure") {
  const notices = [];
  for (const name of ["Wren", "Rook"]) {
    app.applyAgentName(name);
    app.element("msgInput").value = "Hello";
    app.respondWith(() => response({
      detail: "The language model backend could not be reached.",
      empty_kind: "backend_failure",
    }, 503));
    await app.sendMessage();
    const n = app.notice();
    assert.ok(n, "Backend failure must show a status notice");
    assert.equal(n.attributes.role, "status");
    assert.equal(n.dataset.emptyKind, "backend_failure");
    assert.equal(n.children[0].href, "/settings#settings");
    notices.push(n.textContent);
  }
  assert.equal(notices[0], notices[1], "Backend failure notice must be the same for every character");
  assert.doesNotMatch(notices[0], /Wren|Rook/);
  const assistantBubbles = app.element("messages").children.filter(c => c.className === "message-row assistant");
  assert.equal(assistantBubbles.length, 0, "Backend failure must produce no assistant chat bubble");
} else {
  throw new Error(`Unknown scenario: ${scenario}`);
}
