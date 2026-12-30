// Run the real chat module against a small DOM and controllable network/clock.
// Markdown rendering itself is covered elsewhere; connection feedback must use
// text nodes even when the backend's error contains HTML.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const staticRoot = new URL("../interface/static/", import.meta.url);
const escapeHtml = value => String(value).replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

const unescapeHtml = value => String(value).replaceAll("&quot;", '"')
  .replaceAll("&gt;", ">").replaceAll("&lt;", "<").replaceAll("&amp;", "&");

class Element {
  constructor(tagName = "div") {
    this.tagName = tagName;
    this.children = [];
    this.parentElement = null;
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
    if (this._onHtml) this._onHtml(this.html);
  }
  get innerHTML() { return this.html ?? escapeHtml(this.text); }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  append(...children) { children.forEach(child => this.appendChild(child)); }
  _walk(pred, out = []) {
    for (const child of this.children) {
      if (pred(child)) out.push(child);
      child._walk(pred, out);
    }
    return out;
  }
  querySelectorAll(selector) {
    if (selector === "[data-key]") return this._walk(el => "key" in el.dataset);
    return [];
  }
  querySelector(selector) {
    if (selector === ".wiz-val-label") {
      return this._walk(el => (el.className || "").split(/\s+/).includes("wiz-val-label"))[0] || null;
    }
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
  closest(selector) {
    if (selector && selector.startsWith(".")) {
      const cls = selector.slice(1);
      let cur = this;
      while (cur) {
        if ((cur.className || "").split(/\s+/).includes(cls)) return cur;
        cur = cur.parentElement;
      }
      return null;
    }
    return this;
  }
  remove() {
    this.removed = true;
    if (this.parentElement) {
      this.parentElement.children = this.parentElement.children.filter(c => c !== this);
    }
  }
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
  const hydrateHtml = (host, html) => {
    const voidTags = new Set(["input"]);
    const stack = [host];
    const tokenRe = /<\/([a-zA-Z0-9-]+)>|<([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
    let match;
    while ((match = tokenRe.exec(html))) {
      if (match[1]) {
        if (stack.length > 1) stack.pop();
      } else if (match[2]) {
        const tag = match[2].toLowerCase();
        const attrs = match[3] || "";
        const node = new Element(tag);
        const attrRe = /([a-zA-Z0-9_-]+)="([^"]*)"/g;
        let a;
        while ((a = attrRe.exec(attrs))) {
          const [, k, v] = a;
          const val = unescapeHtml(v);
          node.attributes[k] = val;
          if (k === "id") { node.id = val; elements.set(val, node); }
          else if (k === "class") node.className = val;
          else if (k === "value") node.value = val;
          else if (k === "type") node.type = val;
          else if (k.startsWith("data-")) {
            const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
            node.dataset[camel] = val;
          }
        }
        stack[stack.length - 1].appendChild(node);
        if (!voidTags.has(tag)) stack.push(node);
      } else if (match[4]) {
        const cur = stack[stack.length - 1];
        if (cur.tagName === "textarea") cur.value += unescapeHtml(match[4]);
        else cur.text += unescapeHtml(match[4]);
      }
    }
  };
  const element = id => {
    if (!elements.has(id)) {
      const el = new Element();
      el.id = id;
      if (id.startsWith("wiz-soul-")) {
        el._onHtml = html => {
          for (const [key, val] of elements) {
            if (val !== el && key.startsWith(id + "-")) elements.delete(key);
          }
          if (id === "wiz-soul-sliders") {
            for (const key of [...elements.keys()]) {
              if (key.startsWith("wiz-val-")) elements.delete(key);
            }
          }
          hydrateHtml(el, html);
        };
      }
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
    querySelector: () => null,
    querySelectorAll: selector => {
      if (selector === ".message-row.assistant .msg-name") {
        return element("messages").children
          .filter(child => child.className === "message-row assistant")
          .map(child => child.querySelector(".msg-name"));
      }
      if (selector === '#wiz-soul-sliders input[type="range"]') {
        return element("wiz-soul-sliders")._walk(el => el.tagName === "input" && el.type === "range");
      }
      const groupMatch = selector.match(/^#wiz-soul-sliders input\[data-group="([^"]+)"\]$/);
      if (groupMatch) {
        return element("wiz-soul-sliders")._walk(el => el.tagName === "input" && el.dataset.group === groupMatch[1]);
      }
      const recMatch = selector.match(/^#(wiz-soul-(?:interests|opinions)) \.wizard-record$/);
      if (recMatch) {
        return element(recMatch[1])._walk(el => (el.className || "").split(/\s+/).includes("wizard-record"));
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
      wizardFinish, wizardSaveSoul, wizardDraftSoul, wizardApplyArchetype, openWizard,
      wizardAddRecord, wizardRemoveRecord,
      wizardReadRecords, wizardBuildSoulPayload, openWizardFromDrawer, wizardDismiss, modelPickerFor,
      applySettings, saveSettings, testLLM,
      stubSettingsHydration() { applySettings = () => {}; },
      selectBackend(name) { currentBackend = name; },
      seedReply() { addMessage("Previous reply", "assistant"); },
      seedSoulPresets(presets) { wizardSoulPresets = presets; wizardRenderArchetypeOptions(); },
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
} else if (scenario === "wizard_keeps_thinking_level") {
  app.stubSettingsHydration();
  app.respondWith(async () => response({config: {llm_reasoning_effort: "medium"}, ok: true, models: []}));
  app.wizardSelectPreset("local");
  for (const save of [app.wizardSaveLLM, app.wizardSaveRuntimeChannels]) {
    app.calls.length = 0;
    await save();
    const posted = app.calls.findLast(call => call.url === "/admin/config" && call.options?.method === "POST");
    assert.equal(JSON.parse(posted.options.body).llm_reasoning_effort, "medium");
  }
} else if (scenario === "thinking_level") {
  app.respondWith(async () => response({}));
  const level = app.element("cfg-llm_reasoning_effort");
  app.applySettings({config: {llm_reasoning_effort: "medium"}});
  assert.equal(level.value, "medium");
  // A server from before the setting does not report it.
  app.applySettings({config: {}});
  assert.equal(level.value, "lowest");
  level.value = "high";
  for (const [action, url] of [[app.testLLM, "/admin/test/llm"], [app.saveSettings, "/admin/config"]]) {
    await action();
    const posted = app.calls.findLast(call => call.url === url && call.options?.method === "POST");
    assert.equal(JSON.parse(posted.options.body).llm_reasoning_effort, "high", url);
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
  app.setOwnerToken("real-owner-token");
  assert.equal(app.authHeaders({}, "/admin/config").Authorization, "Bearer real-owner-token");
  assert.equal(app.authHeaders({}, "/session/end").Authorization, "Bearer real-owner-token");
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
} else if (scenario === "wizard_draft_edits_self_preservation_interests_and_opinions") {
  app.setOwnerToken("real-owner-token");
  const presetSoul = {
    schema_version: 2,
    character_seed: 0,
    name: "OpenRook",
    identity: "A steady companion with ordinary habits.",
    voice: "Calm and direct.",
    relational_stance: "Patient and practical.",
    growth_policy: "Drifts gradually.",
    likes: ["morning tea"],
    dislikes: ["noise"],
    boundaries: ["Keep promises."],
    core_values: { kindness: 0.8, justice: 0.7 },
    initial_traits: { direct: 0.6 },
    dispositions: { pride: 0.4, patience: 0.5, forgiveness: 0.6, assertiveness: 0.5 },
    self_preservation: 0.5,
    spontaneity: 0.5,
    drives: { curiosity: 0.5, competence: 0.5, autonomy: 0.5, continuity: 0.5, repair: 0.5, attachment: 0.5, caution: 0.5 },
    interests: [
      { topic: "weather", why: "Seasons shape the day.", questions: ["When does frost arrive?"], weight: 0.4 },
    ],
    opinions: [
      { topic: "punctuality", view: "Being on time shows respect.", reasons: ["Waiting wastes trust."], confidence: 0.5 },
    ],
  };
  const presetSettings = {
    core_values: {
      kindness: { meaning: "preset kindness meaning", role: "built_in" },
      justice: { meaning: "preset justice meaning", role: "reading" },
    },
    initial_traits: { direct: { meaning: "preset direct meaning", role: "reading" } },
    dispositions: { pride: { meaning: "preset pride meaning", role: "built_in" } },
    self_preservation: { self_preservation: { meaning: "how much its own continued existence and memory matter to it", role: "built_in" } },
    spontaneity: { spontaneity: { meaning: "preset spontaneity meaning", role: "built_in" } },
  };
  const drafted = {
    schema_version: 2,
    character_seed: 0,
    name: "Maren",
    identity: "An archivist who keeps careful track of ledgers.",
    voice: "Plain and measured.",
    relational_stance: "Treats people as equals.",
    growth_policy: "Values hold steady.",
    likes: ["old paper", "clear dates", "patient work"],
    dislikes: ["sloppiness", "flattery", "missing citations"],
    boundaries: ["Do not claim what a ledger does not show."],
    core_values: { honesty: 0.9, autonomy: 0.8, temperance: 0.6 },
    initial_traits: { calm: 0.8, thoughtful: 0.85 },
    dispositions: { pride: 0.6, patience: 0.85, forgiveness: 0.5, assertiveness: 0.65 },
    self_preservation: 0.7,
    spontaneity: 0.35,
    drives: { curiosity: 0.75, competence: 0.8, autonomy: 0.7, continuity: 0.85, repair: 0.45, attachment: 0.4, caution: 0.7 },
    interests: [
      { topic: "parish registers", why: "Gaps tell stories.", questions: ["Why were pages removed?"], weight: 0.7 },
      { topic: "iron gall ink", why: "Ink ages differently.", questions: ["Which recipe lasted?"], weight: 0.5 },
    ],
    opinions: [
      { topic: "undated notes", view: "An undated note is half a rumour.", reasons: ["Dates fix order."], confidence: 0.75 },
      { topic: "tidy summaries", view: "Tidy summaries hide messy facts.", reasons: ["Clerks smooth things out."], confidence: 0.6 },
    ],
  };
  const draftedSettings = {
    core_values: {
      honesty: { meaning: "drafted honesty meaning", role: "built_in" },
      autonomy: { meaning: "drafted autonomy meaning", role: "built_in" },
      temperance: { meaning: "drafted temperance meaning", role: "reading" },
    },
    initial_traits: {
      calm: { meaning: "drafted calm meaning", role: "built_in" },
      thoughtful: { meaning: "drafted thoughtful meaning", role: "reading" },
    },
    dispositions: { pride: { meaning: "drafted pride meaning", role: "built_in" } },
    self_preservation: { self_preservation: { meaning: "how much its own continued existence and memory matter to it", role: "built_in" } },
    spontaneity: { spontaneity: { meaning: "drafted spontaneity meaning", role: "built_in" } },
  };
  app.seedSoulPresets([{
    key: "steady",
    label: "Steady companion",
    description: "Plain.",
    soul: presetSoul,
    settings: presetSettings,
  }]);
  app.openWizard();
  app.element("wiz-soul-description").value = "An archivist who keeps careful track of old ledgers.";
  let draftReplyName = "Maren";
  app.respondWith(async (url, options) => {
    if (url === "/admin/soul/draft") {
      assert.equal(options.method, "POST");
      return response({
        ok: true,
        draft: { ...drafted, name: draftReplyName },
        settings: draftedSettings,
        notes: ["This is a draft, not a save.", "Drafted note check."],
      });
    }
    if (url === "/admin/soul") {
      return response({ soul: JSON.parse(options.body) });
    }
    throw new Error("Unexpected request: " + url);
  });

  // 1. A name the owner typed survives drafting and switching presets.
  app.element("wiz-soul-name").value = "Vesper";
  await app.wizardDraftSoul();
  assert.equal(app.calls.some(c => c.url === "/admin/soul"), false, "Drafting must not save");
  assert.equal(app.element("wiz-soul-name").value, "Vesper");
  assert.equal(app.element("wiz-soul-archetype").value, "__draft__");
  assert.match(app.element("wiz-soul-sliders").innerHTML, /drafted temperance meaning/);
  assert.match(app.element("wiz-soul-sliders").innerHTML, /through the reading/);
  assert.doesNotMatch(app.element("wiz-soul-sliders").innerHTML, /preset justice meaning/);
  app.wizardApplyArchetype("steady");
  assert.equal(app.element("wiz-soul-name").value, "Vesper");
  assert.equal(app.element("wiz-soul-draft-note").textContent, "");
  assert.equal(app.element("wiz-soul-identity").value, presetSoul.identity);

  // 2. Draft after preset with untouched default fills the drafted name and shows draft state.
  app.element("wiz-soul-name").value = "OpenRook";
  await app.wizardDraftSoul();
  assert.equal(app.element("wiz-soul-name").value, "Maren");
  assert.equal(app.element("wiz-soul-archetype").value, "__draft__");
  const archetypeOptions = app.element("wiz-soul-archetype").children.map(opt => opt.value);
  assert.deepEqual(archetypeOptions, ["__draft__", "steady"]);
  app.wizardRenderSummary();
  assert.match(app.element("wiz-summary").innerHTML, /Drafted from description/);
  assert.doesNotMatch(app.element("wiz-summary").innerHTML, /Steady companion/);

  // 3. Drafting again replaces a previously drafted name.
  draftReplyName = "Lyra";
  await app.wizardDraftSoul();
  assert.equal(app.element("wiz-soul-name").value, "Lyra");

  // 4. Choosing a preset after a draft replaces fields, sliders, interests, opinions, draft note, and drafted name.
  app.wizardApplyArchetype("steady");
  assert.equal(app.element("wiz-soul-archetype").value, "steady");
  assert.deepEqual(app.element("wiz-soul-archetype").children.map(opt => opt.value), ["steady"]);
  assert.equal(app.element("wiz-soul-name").value, "OpenRook");
  assert.equal(app.element("wiz-soul-identity").value, presetSoul.identity);
  assert.equal(app.element("wiz-soul-voice").value, presetSoul.voice);
  assert.equal(app.element("wiz-soul-stance").value, presetSoul.relational_stance);
  assert.equal(app.element("wiz-val-self_preservation-self_preservation").value, "50");
  assert.equal(app.element("wiz-val-spontaneity-spontaneity").value, "50");
  assert.equal(app.element("wiz-soul-interests-0-topic").value, "weather");
  assert.equal(app.element("wiz-soul-opinions-0-view").value, "Being on time shows respect.");
  assert.equal(app.element("wiz-soul-draft-note").textContent, "");
  assert.match(app.element("wiz-soul-sliders").innerHTML, /preset justice meaning/);
  assert.doesNotMatch(app.element("wiz-soul-sliders").innerHTML, /drafted temperance meaning/);
  app.wizardRenderSummary();
  assert.match(app.element("wiz-summary").innerHTML, /Steady companion/);

  // 5. Draft after preset again, then edit self_preservation, interests, and opinions, and save.
  draftReplyName = "Maren";
  await app.wizardDraftSoul();
  assert.equal(app.element("wiz-soul-name").value, "Maren");
  // self_preservation is rendered inside Temperament alongside dispositions.
  const slidersHtml = app.element("wiz-soul-sliders").innerHTML;
  assert.match(slidersHtml, /Temperament[\s\S]*wiz-val-self_preservation-self_preservation[\s\S]*Drives/);
  assert.equal(app.element("wiz-val-self_preservation-self_preservation").value, "70");
  assert.match(app.element("wiz-soul-draft-note").textContent, /Drafted note check/);

  // Edit self_preservation, edit first interest, remove second interest, add a new interest.
  app.element("wiz-val-self_preservation-self_preservation").value = "85";
  app.element("wiz-soul-interests-0-why").value = "Every gap has a motive.";
  const interestRows = app.element("wiz-soul-interests")._walk(el => (el.className || "").split(/\s+/).includes("wizard-record"));
  const removeInterestBtn = interestRows[1]._walk(el => el.dataset.action === "wizard-remove-record")[0];
  app.wizardRemoveRecord(removeInterestBtn);
  app.wizardAddRecord("interests");
  app.element("wiz-soul-interests-1-topic").value = "watermarks";
  app.element("wiz-soul-interests-1-why").value = "Marks date the sheet.";
  app.element("wiz-soul-interests-1-questions").value = "When did wire marks shift?";
  app.element("wiz-soul-interests-1-weight").value = "0.45";

  // Edit first opinion, remove second opinion, add a new opinion.
  app.element("wiz-soul-opinions-0-confidence").value = "0.85";
  const opinionRows = app.element("wiz-soul-opinions")._walk(el => (el.className || "").split(/\s+/).includes("wizard-record"));
  const removeOpinionBtn = opinionRows[1]._walk(el => el.dataset.action === "wizard-remove-record")[0];
  app.wizardRemoveRecord(removeOpinionBtn);
  app.wizardAddRecord("opinions");
  app.element("wiz-soul-opinions-1-view").value = "Margins hold the truth.";
  app.element("wiz-soul-opinions-1-reasons").value = "Corrections sit in the margin.";
  app.element("wiz-soul-opinions-1-confidence").value = "0.65";

  await app.wizardSaveSoul();
  const saveCall = app.calls.find(c => c.url === "/admin/soul");
  assert.ok(saveCall, "expected POST /admin/soul");
  const saved = JSON.parse(saveCall.options.body);
  assert.equal(saved.name, "Maren");
  assert.equal(saved.self_preservation, 0.85);
  assert.equal(saved.spontaneity, 0.35);
  assert.deepEqual(saved.drives, drafted.drives);
  assert.deepEqual(saved.interests, [
    { topic: "parish registers", why: "Every gap has a motive.", questions: ["Why were pages removed?"], weight: 0.7 },
    { why: "Marks date the sheet.", topic: "watermarks", questions: ["When did wire marks shift?"], weight: 0.45 },
  ].map(item => ({ topic: item.topic, why: item.why, questions: item.questions, weight: item.weight })));
  assert.deepEqual(saved.opinions, [
    { topic: "undated notes", view: "An undated note is half a rumour.", reasons: ["Dates fix order."], confidence: 0.85 },
    { view: "Margins hold the truth.", reasons: ["Corrections sit in the margin."], confidence: 0.65 },
  ]);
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
