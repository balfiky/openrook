import { readJsonResponse } from "/assets/lib/http.js";
import { createSurfaceState, renderMarkdown } from "/assets/lib/shared.js";
import { backendLabel, healthLabel, renderConnectionResult } from "/assets/lib/llm-status.js";
import { attachModelPicker } from "/assets/lib/llm-model-picker.js";
import { attachBackendFields } from "/assets/lib/llm-backend-fields.js";

const state = createSurfaceState({
    config: {},
    metadata: [],
    status: null,
    persona: null,
    previousPersona: null,
    tools: [],
    toolsLoaded: false,
    skills: [],
    skillsRoot: "",
    skillsLoaded: false,
    life: null,
    lifeLoaded: false,
    ownerAccounts: null,
    activePage: "overview",
}, {});

  const secretFields = new Set(["telegram_token", "llm_api_key", "stt_api_key", "api_key", "owner_token"]);
  const listFields = new Set(["telegram_allowlist", "cors_origins"]);
  const advancedConfigFields = new Set([
    "data_dir",
    "max_queue_per_user",
    "max_active_sessions",
    "session_timeout_seconds",
    "debug_host",
    "debug_port",
    "pending_intake_ttl_turns",
    "tools_workspace",
    "api_key",
    "owner_token",
    "cors_origins",
    "telegram_poll_timeout",
    "dedupe_ttl",
  ]);

  const fieldSections = {
    runtime: [
      ["data_dir", "Data Directory", "text", true],
      ["max_queue_per_user", "Max Queue Per User", "number"],
      ["max_active_sessions", "Max Active Sessions", "number"],
      ["session_timeout_seconds", "Session Timeout Seconds", "number"],
      ["debug_host", "Debug Host", "text"],
      ["debug_port", "Debug Port", "number"],
      ["life_enabled", "Has Its Own Life", "boolean"],
      ["life_wake_interval_seconds", "May Wake Every (Seconds)", "number"],
      ["life_calls_per_hour", "Own Model Calls Per Hour, At Most", "number"],
      ["life_actions_per_wake", "Own Tool Actions Per Wake, At Most", "number"],
    ],
    character: [
      ["pending_intake_ttl_turns", "Pending Intake TTL", "number"],
    ],
    learning: [
      ["metabolism_min_elapsed_days", "Metabolism Min Elapsed Days", "number"],
    ],
    models: [
      ["llm_backend", "LLM Backend", "select"],
      ["llm_base_url", "LLM Base URL", "text", true],
      ["llm_api_key", "LLM API Key", "secret"],
      ["llm_model", "LLM Model", "text", true],
      ["llm_reasoning_effort", "Thinking level", "select"],
      ["llm_request_timeout_seconds", "Request timeout (seconds)", "number"],
    ],
    tools: [
      ["tools_enabled", "Agentic Tools", "boolean"],
      ["shell_tool_enabled", "Shell Tool", "boolean"],
      ["autonomy_level", "Autonomy Level", "select"],
      ["tools_workspace", "Tools Workspace", "text", true],
    ],
    access: [
      ["api_key", "API Key", "secret"],
      ["owner_token", "Owner Token", "secret"],
      ["cors_origins", "CORS Origins", "list", true],
    ],
    channels: [
      ["console_enabled", "Console Enabled", "boolean"],
      ["telegram_token", "Telegram Token", "secret"],
      ["telegram_allowlist", "Telegram Allowlist", "list", true],
      ["telegram_poll_timeout", "Telegram Poll Timeout", "number"],
      ["dedupe_ttl", "Dedupe TTL", "number"],
      ["stt_base_url", "Speech-to-text Base URL", "text", true],
      ["stt_model", "Speech-to-text Model", "text"],
      ["stt_api_key", "Speech-to-text API Key", "secret"],
      ["stt_language", "Speech-to-text Language", "text"],
    ],
  };

  const requiredConfigFields = [
    "data_dir",
    "max_queue_per_user",
    "max_active_sessions",
    "session_timeout_seconds",
    "console_enabled",
    "telegram_allowlist",
    "telegram_poll_timeout",
    "dedupe_ttl",
    "stt_base_url",
    "stt_model",
    "stt_language",
    "llm_backend",
    "llm_base_url",
    "llm_model",
    "llm_reasoning_effort",
    "llm_request_timeout_seconds",
    "debug_host",
    "debug_port",
    "life_enabled",
    "life_wake_interval_seconds",
    "life_calls_per_hour",
    "life_actions_per_wake",
    "pending_intake_ttl_turns",
    "telegram_token",
    "llm_api_key",
    "stt_api_key",
    "api_key",
    "owner_token",
    "cors_origins",
    "tools_enabled",
    "autonomy_level",
    "tools_workspace",
    "shell_tool_enabled",
    "metabolism_min_elapsed_days",
  ];

  const optionLabels = {
    llm_reasoning_effort: {
      lowest: "Lowest supported (fastest)",
      none: "Off (none)",
      minimal: "Minimal",
      low: "Low",
      medium: "Medium",
      high: "High",
      default: "Server default",
    },
  };

  const fieldDescriptions = {
    llm_reasoning_effort: "How much the model thinks before it answers. More thinking is slower and uses more tokens. On servers that count thinking toward max_tokens, Medium and High share the reply's output limit, so a reply can be cut short. Codex CLI does not use this setting.",
    llm_request_timeout_seconds: "Default 600 seconds. Increase for slow local generation. Auxiliary calls use at most 8 seconds.",
    stt_base_url: "An OpenAI-compatible server that turns voice messages into text. Voice messages need a URL and a model here. Each recording is sent to this server.",
    stt_language: "A hint like en or ar. Leave it empty to let the server find the language.",
  };

  let modelBackendFields = null;

  const els = {
    pageTitle: document.getElementById("pageTitle"),
    statusPill: document.getElementById("statusPill"),
    saveBtn: document.getElementById("saveBtn"),
    tokenBtn: document.getElementById("tokenBtn"),
    refreshAllBtn: document.getElementById("refreshAllBtn"),
    tokenDialog: document.getElementById("tokenDialog"),
    apiTokenInput: document.getElementById("apiTokenInput"),
    saveTokenBtn: document.getElementById("saveTokenBtn"),
    toast: document.getElementById("toast"),
  };

  // The owner area requires the owner token and never falls back to the chat token.
  function getApiToken() {
    return sessionStorage.getItem("openrook_owner_token") || "";
  }

  function setApiToken(token) {
    if (token) sessionStorage.setItem("openrook_owner_token", token);
    else sessionStorage.removeItem("openrook_owner_token");
  }

  async function authedFetch(url, opts) {
    const next = Object.assign({}, opts || {});
    next.headers = Object.assign({}, next.headers || {});
    const token = getApiToken();
    if (token) next.headers.Authorization = "Bearer " + token;
    const res = await fetch(url, next);
    if (res.status === 401) {
      openTokenDialog();
      throw new Error("Unauthorized. Set the owner token for this browser session.");
    }
    return res;
  }

  function showToast(message, tone) {
    els.toast.textContent = message;
    els.toast.hidden = false;
    els.toast.className = "toast" + (tone ? " " + tone : "");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => { els.toast.hidden = true; }, 3600);
  }

  function pretty(data) {
    return JSON.stringify(data, null, 2);
  }

  function responseErrorMessage(data, fallback) {
    const detail = data && data.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => {
        if (typeof item === "string") return item;
        const loc = Array.isArray(item.loc) ? item.loc.join(".") : "";
        const msg = item.msg || JSON.stringify(item);
        return loc ? `${loc}: ${msg}` : msg;
      }).join("; ");
    }
    if (detail && typeof detail === "object") return JSON.stringify(detail);
    return fallback;
  }

  function setStatus(text, tone) {
    els.statusPill.textContent = text;
    els.statusPill.className = "status-pill" + (tone ? " " + tone : "");
  }

  function metaFor(name) {
    return state.metadata.find((item) => item.name === name) || {};
  }

  function renderAllForms() {
    renderConfigForm("runtimeForm", fieldSections.runtime);
    renderConfigForm("characterForm", fieldSections.character);
    renderConfigForm("learningForm", fieldSections.learning);
    renderConfigForm("modelsForm", fieldSections.models);
    renderConfigForm("toolsForm", fieldSections.tools);
    renderConfigForm("accessForm", fieldSections.access);
    renderConfigForm("channelsForm", fieldSections.channels);
  }

  function renderConfigForm(formId, fields) {
    const form = document.getElementById(formId);
    if (!form) return;
    const renderField = ([name, label, type, wide]) => {
      const fieldMeta = metaFor(name);
      const value = state.config[name];
      const restart = fieldMeta.restart_required ? "Requires server restart. " : "";
      const live = fieldMeta.live_reload ? "Applies live after save. " : "";
      const secret = secretFields.has(name) ? secretStatusText(fieldMeta.secret_status) : "";
      const description = fieldDescriptions[name] ? `${fieldDescriptions[name]} ` : "";
      const help = `${description}${restart}${live}${secret}`.trim();
      return `
        <div class="field-card ${wide ? "wide" : ""}">
          <label for="cfg-${name}">${escapeHtml(label)}</label>
          ${renderConfigInput(name, type, value, fieldMeta)}
          ${help ? `<div class="field-help">${escapeHtml(help)}</div>` : ""}
        </div>
      `;
    };
    const alreadyAdvanced = !!form.closest("#settings-advanced");
    const basic = fields.filter(([name]) => alreadyAdvanced || !advancedConfigFields.has(name));
    const advanced = alreadyAdvanced ? [] : fields.filter(([name]) => advancedConfigFields.has(name));
    const reload = fields.some(([name]) => metaFor(name).session_manager_reload);
    form.innerHTML = [
      reload ? '<p class="field-help section-reload-note">Reloads active runtime manager on save.</p>' : "",
      basic.map(renderField).join(""),
      advanced.length ? `
        <details class="advanced-settings wide">
          <summary>Advanced settings</summary>
          <div class="form-grid nested">${advanced.map(renderField).join("")}</div>
        </details>
      ` : "",
    ].join("");
    if (formId === "modelsForm") {
      modelBackendFields = attachBackendFields({
        backend: document.getElementById("cfg-llm_backend"),
        baseUrl: document.getElementById("cfg-llm_base_url"),
        apiKey: document.getElementById("cfg-llm_api_key"),
        clearApiKey: document.getElementById("clear-llm_api_key"),
      });
      settingsModelPicker()?.refresh();
    }
  }

  function renderConfigInput(name, type, value, fieldMeta) {
    if (type === "boolean") {
      return `
        <label class="checkbox-row">
          <input id="cfg-${name}" data-config-field="${name}" type="checkbox" ${value ? "checked" : ""}>
          <span>Enabled</span>
        </label>
      `;
    }
    if (type === "select") {
      const allowed = fieldMeta.allowed_values || selectDefaults(name);
      return `
        <select id="cfg-${name}" data-config-field="${name}">
          ${allowed.map((item) => `<option value="${escapeAttr(item)}" ${String(value) === item ? "selected" : ""}>${escapeHtml(optionLabels[name]?.[item] || labelize(item))}</option>`).join("")}
        </select>
      `;
    }
    if (type === "list") {
      const text = Array.isArray(value) ? value.join("\n") : "";
      return `<textarea id="cfg-${name}" data-config-field="${name}" spellcheck="false">${escapeHtml(text)}</textarea>`;
    }
    if (type === "secret") {
      const configured = fieldMeta.secret_status && fieldMeta.secret_status.configured;
      if (name === "owner_token") {
        return `
          <input id="cfg-${name}" data-config-field="${name}" type="password" autocomplete="off" placeholder="${configured ? "Configured - leave blank to keep" : "Enter a new owner token"}">
          <div class="button-row">
            <button class="secondary" id="rotateOwnerTokenBtn" type="button">Generate new owner token</button>
          </div>
          <pre class="output" id="ownerTokenOutput" role="status" hidden></pre>
        `;
      }
      return `
        <input id="cfg-${name}" data-config-field="${name}" type="password" autocomplete="off" placeholder="${configured ? "Configured - leave blank to keep" : "Unset"}">
        <label class="checkbox-row">
          <input id="clear-${name}" data-clear-secret="${name}" type="checkbox">
          <span>Clear stored value</span>
        </label>
      `;
    }
    const inputType = type === "number" ? "number" : "text";
    const constraints = name === "llm_request_timeout_seconds" ? ' min="1" step="any"' : "";
    return `<input id="cfg-${name}" data-config-field="${name}" type="${inputType}"${constraints} value="${escapeAttr(value ?? "")}">`;
  }

  function settingsModelPicker() {
    const field = (name) => document.getElementById('cfg-' + name)?.value || '';
    return attachModelPicker(document.getElementById('cfg-llm_model'), {
      fetchModels: authedFetch,
      getConfig: () => ({
        llm_backend: field('llm_backend'),
        llm_base_url: field('llm_base_url'),
        llm_api_key: field('llm_api_key'),
        clear_llm_api_key: !!document.getElementById('clear-llm_api_key')?.checked,
      }),
    });
  }

  function secretStatusText(status) {
    if (!status) return "";
    if (!status.configured) return "Currently unset.";
    if (status.source === "environment") return `Configured from ${status.env_var}.`;
    return "Stored in runtime_config.yaml.";
  }

  function selectDefaults(name) {
    if (name === "llm_backend") return ["auto", "provider", "openai_compatible", "codex"];
    if (name === "llm_reasoning_effort") return Object.keys(optionLabels.llm_reasoning_effort);
    if (name === "autonomy_level") return ["off", "assisted", "autonomous", "high_risk"];
    return [];
  }

  function labelize(value) {
    return String(value).replaceAll("_", " ");
  }

  function titleize(value) {
    return labelize(value).replace(/\b\w/g, (char) => char.toUpperCase());
  }

  function formatDate(timestamp) {
    const date = new Date(Number(timestamp) * 1000);
    if (Number.isNaN(date.getTime())) return "";
    return date.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function signed(value) {
    const number = Number(value || 0);
    return `${number >= 0 ? "+" : ""}${number.toFixed(2)}`;
  }

  function formatNumber(value, digits) {
    const number = safeNumber(value, 0);
    return number.toFixed(digits == null ? 2 : digits);
  }

  function safeNumber(value, fallback) {
    const number = Number(value);
    return Number.isFinite(number) ? number : fallback;
  }

  function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
  }

  function renderOverview() {
    const status = state.status || {};
    const tools = status.tools || {};
    const sessions = status.sessions || {};
    const setup = status.setup || {};
    const llmHealth = status.llm_health || {};
    const setupBanner = document.getElementById("setupIncompleteBanner");
    if (setupBanner) setupBanner.hidden = !!setup.completed;
    const cards = [
      ["LLM", status.llm_configured ? healthLabel(llmHealth) : "Not configured", [backendLabel({llm_backend: status.llm_backend, llm_base_url: llmHealth.base_url}), llmHealth.model, llmHealth.diagnosis?.message, llmHealth.diagnosis?.action].filter(Boolean).join(" · ")],
      ["Auth", status.auth_enabled ? "Enabled" : "Disabled", status.auth_enabled ? "Bearer token required" : "Open local surface"],
      ["Tools", tools.enabled ? (tools.shell_enabled ? "Shell enabled" : "Enabled") : "Skill registry only", tools.workspace || "No workspace"],
      ["Sessions", String(sessions.active || 0), `Max ${sessions.max_active || 0}`],
      ["Telegram", status.telegram_configured ? "Configured" : "Not configured", "Long polling in web host"],
      ["Setup", setup.completed ? "Complete" : "Incomplete", setup.state_path || ""],
      ["Identity", status.soul_name || "OpenRook", "Setup personality"],
      ["Config", "runtime_config.yaml", status.config_path || ""],
    ];
    document.getElementById("overviewCards").innerHTML = cards.map(([label, value, foot]) => `
      <article class="card">
        <div class="metric-label">${escapeHtml(label)}</div>
        <div class="metric-value">${escapeHtml(value)}</div>
        <div class="metric-foot${["Tools", "Setup", "Config"].includes(label) ? " metric-path" : ""}" title="${escapeAttr(foot || "")}">${escapeHtml(foot || "")}</div>
      </article>
    `).join("");
    if (els.tokenBtn) {
      els.tokenBtn.hidden = false;
    }
    renderOverviewPersona();
    renderPersonaAdminPage();
    renderWarnings(status.warnings || []);
    const hasErrors = (status.warnings || []).some((item) => item.severity === "error");
    const hasWarnings = (status.warnings || []).length > 0;
    setStatus(hasErrors ? "Needs attention" : (hasWarnings ? "Warnings" : "OK"), hasErrors ? "error" : (hasWarnings ? "warn" : "ok"));
  }

  function renderOverviewPersona() {
    const el = document.getElementById("overviewPersona");
    if (!el) return;
    const payload = state.persona || {};
    if (payload.error) {
      el.innerHTML = `<p class="empty-copy">Persona state is unavailable: ${escapeHtml(payload.error)}</p>`;
      return;
    }
    const sessions = Array.isArray(payload.sessions) ? payload.sessions.slice() : [];
    if (!sessions.length) {
      el.innerHTML = `
        <div class="persona-empty">
          <strong>No active persona session.</strong>
          <p class="empty-copy">Send a Web or Telegram message, then refresh Overview to see OpenRook's mental state, relationship context, memory, Life influence, and tool activity here.</p>
        </div>
      `;
      return;
    }
    sessions.sort((a, b) => safeNumber(b.last_activity, 0) - safeNumber(a.last_activity, 0));
    const session = sessions[0];
    const view = session.persona_view || {};
    const emotions = view.emotions || {};
    const relationship = view.relationship || {};
    const memory = view.memory || {};
    const life = view.life || {};
    const skillsTools = view.skills_tools || {};
    const explanation = view.explanation || {};
    const channels = Object.entries(payload.channel_counts || {})
      .map(([name, count]) => `${name} ${count}`)
      .join(" · ");
    const activePressures = activeEntries(life.active_pressures || {});
    const activeEffects = activeEntries(life.effects || {});
    const openLoops = (relationship.open_loops || []).slice(0, 3);
    const recentEvents = (relationship.recent_events || []).slice(0, 3);
    const modulators = emotions.modulators || {};
    const mentalHealth = emotions.mental_health || {};

    el.innerHTML = `
      <div class="persona-overview-grid">
        <section class="persona-overview-block persona-emotion-block">
          <div class="metric-label">Current Emotion</div>
          <div class="persona-emotion">${escapeHtml(emotions.simple_label || emotions.primary || "neutral")}</div>
          <div class="metric-foot">${escapeHtml([
            emotions.primary ? `best-fit ${emotions.primary}` : "",
            `intensity ${formatNumber(emotions.intensity)}`,
            `confidence ${formatNumber(emotions.confidence)}`,
          ].filter(Boolean).join(" · "))}</div>
          ${renderPersonaChips(emotions.drivers || ["balanced state"])}
        </section>
        <section class="persona-overview-block">
          <div class="metric-label">Mental Status</div>
          <div class="metric-foot">${escapeHtml(mentalHealth.label ? `health ${mentalHealth.label} (${mentalHealth.score}/100)` : "")}</div>
          ${renderModulatorBars(modulators, session)}
        </section>
        <section class="persona-overview-block">
          <div class="metric-label">Relationship</div>
          ${renderPersonaFacts([
            ["strategy", relationship.strategy_label || labelize(relationship.strategy) || "None"],
            ["reason", relationship.strategy_reason_label || "No strategy reason recorded"],
            ["trust", relationship.trust ? formatNumber(relationship.trust.value) : "0.00"],
            ["bonding", relationship.bonding ? formatNumber(relationship.bonding.value) : "0.00"],
            ["resolution", relationship.resolution ? formatNumber(relationship.resolution.value) : "0.00"],
            ["open loops", relationship.open_loop_count || 0],
          ])}
        </section>
        <section class="persona-overview-block">
          <div class="metric-label">Memory, Life, Skills</div>
          ${renderPersonaFacts([
            ["relationship memory", memory.relationship_context_used ? "used" : "not used"],
            ["long-term", memory.long_term_count || 0],
            ["semantic", memory.semantic_count || 0],
            ["life context", life.context_available ? "active" : "none"],
            ["skills", skillsTools.enabled_skill_count || 0],
            ["tools used", skillsTools.tools_used || 0],
          ])}
        </section>
      </div>
      <div class="persona-overview-lower">
        <section>
          <div class="mini-heading">Why This Response</div>
          <div class="markdown-copy">${renderMarkdown(explanation.interpretation || "No turn explanation is available.")}</div>
          <div class="markdown-copy muted">${renderMarkdown(explanation.strategy || "")}</div>
        </section>
        <section>
          <div class="mini-heading">Active Loops</div>
          ${renderPersonaItems(openLoops, "No active relationship loops.")}
        </section>
        <section>
          <div class="mini-heading">Recent Relationship Events</div>
          ${renderPersonaItems(recentEvents, "No recent relationship events.")}
        </section>
        <section>
          <div class="mini-heading">Life Influence</div>
          ${activePressures.length || activeEffects.length
            ? `${renderPersonaChips(activePressures.map(([key, value]) => `${labelize(key)} ${signed(value)}`))}
               ${renderPersonaChips(activeEffects.map(([key, value]) => `${labelize(key)} ${signed(value)}`))}`
            : `<p class="empty-copy">No active LifeInfluence pressure or effect in the latest turn.</p>`}
        </section>
      </div>
      <div class="persona-session-foot">
        <span>${escapeHtml(payload.count || sessions.length)} active session(s)</span>
        <span>${escapeHtml(channels || "no channel breakdown")}</span>
        <span>${escapeHtml(session.session_key || "latest session")}</span>
      </div>
    `;
  }

  function renderPersonaAdminPage() {
    const el = document.getElementById("personaAdminPage");
    if (!el) return;
    const payload = state.persona || {};
    if (payload.error) {
      el.innerHTML = `<div class="panel"><p class="empty-copy">Persona state is unavailable: ${escapeHtml(payload.error)}</p></div>`;
      return;
    }
    const sessions = Array.isArray(payload.sessions) ? payload.sessions.slice() : [];
    sessions.sort((a, b) => safeNumber(b.last_activity, 0) - safeNumber(a.last_activity, 0));
    if (!sessions.length) {
      el.innerHTML = `
        <div class="panel persona-empty">
          <strong>No active persona state yet.</strong>
          <p class="empty-copy">Use Web, Telegram, or another channel first. Admin reads active core sessions without creating or mutating one.</p>
        </div>
      `;
      return;
    }

    const session = sessions[0];
    const view = session.persona_view || {};
    const emotions = view.emotions || {};
    const perception = view.perception || {};
    const relationship = view.relationship || {};
    const memory = view.memory || {};
    const life = view.life || {};
    const skillsTools = view.skills_tools || {};
    const explanation = view.explanation || {};
    const activePressures = activeEntries(life.active_pressures || {});
    const activeEffects = activeEntries(life.effects || {});
    const mentalHealth = emotions.mental_health || {};

    el.innerHTML = `
      <div class="panel persona-admin-hero">
        <div>
          <div class="metric-label">Latest Active Session</div>
          <h3>${escapeHtml(session.platform || "channel")} · ${escapeHtml(session.user_id || "user")}</h3>
          <p class="muted">${escapeHtml(session.session_key || "")}</p>
        </div>
        <div>
          <div class="metric-label">Emotion</div>
          <div class="persona-emotion">${escapeHtml(emotions.simple_label || emotions.primary || "neutral")}</div>
          <p class="muted">${escapeHtml((emotions.secondary || []).length ? `secondary: ${(emotions.secondary || []).join(", ")}` : "no strong secondary emotion")}</p>
        </div>
        <div>
          <div class="metric-label">Strategy</div>
          <div class="metric-value">${escapeHtml(relationship.strategy_label || labelize(relationship.strategy) || "None")}</div>
          <p class="muted">${escapeHtml(relationship.strategy_reason_label || "No strategy reason recorded")}</p>
          ${renderDebugId([relationship.strategy, relationship.strategy_reason].filter(Boolean).join(" · "))}
        </div>
      </div>

      <div class="persona-admin-grid">
        <section class="panel persona-state-panel">
          <div class="panel-heading"><h3>Mental And Emotional State</h3>${mentalHealth.label ? `<span>${escapeHtml(mentalHealth.label)} ${escapeHtml(mentalHealth.score)}/100</span>` : ""}</div>
          ${renderModulatorBars(emotions.modulators || {}, session)}
          ${renderPersonaChips(emotions.drivers || ["balanced state"])}
        </section>

        <section class="panel">
          <div class="panel-heading"><h3>Perception</h3></div>
          ${renderPersonaFacts([
            ["target", perception.target_label || labelize(perception.target) || "Unknown", perception.target],
            ["social move", perception.social_move_label || labelize(perception.social_move) || "None", perception.social_move],
            ["intent", perception.intent_label || labelize(perception.intent) || "None", perception.intent],
            ["vulnerability", formatNumber(perception.vulnerability)],
            ["action need", formatNumber(perception.action_need)],
          ])}
          <div class="muted persona-summary-copy markdown-copy">${renderMarkdown(perception.summary || "")}</div>
        </section>

        <section class="panel">
          <div class="panel-heading"><h3>Relationship</h3></div>
          ${renderPersonaFacts([
            ["trust", relationship.trust ? formatNumber(relationship.trust.value) : "0.00"],
            ["bonding", relationship.bonding ? formatNumber(relationship.bonding.value) : "0.00"],
            ["resolution", relationship.resolution ? formatNumber(relationship.resolution.value) : "0.00"],
            ["open loops", relationship.open_loop_count || 0],
          ])}
          <div class="mini-heading">Open Loops</div>
          ${renderPersonaItems((relationship.open_loops || []).slice(0, 5), "No active relationship loops.")}
          <div class="mini-heading spaced">Recent Events</div>
          ${renderPersonaItems((relationship.recent_events || []).slice(0, 5), "No recent relationship events.")}
        </section>

        <section class="panel">
          <div class="panel-heading"><h3>Memory</h3></div>
          ${renderPersonaFacts([
            ["relationship context", memory.relationship_context_used ? "used" : "not used"],
            ["open loop count", memory.open_loop_count || 0],
            ["long-term memories", memory.long_term_count || 0],
            ["semantic memories", memory.semantic_count || 0],
          ])}
          <div class="mini-heading">Current Turn Recall</div>
          ${renderMemorySnippets(memory.long_term_summaries, memory.semantic_summaries)}
        </section>

        <section class="panel">
          <div class="panel-heading"><h3>Life Influence</h3></div>
          ${renderPersonaFacts([
            ["context", life.context_available ? "active" : "none"],
            ["beliefs", life.belief_count || 0],
            ["drives", life.drive_count || 0],
            ["recent evolution", life.recent_evolution_count || 0],
          ])}
          <div class="mini-heading">Pressures</div>
          ${activePressures.length ? renderPersonaChips(activePressures.map(([key, value]) => `${labelize(key)} ${signed(value)}`)) : `<p class="empty-copy">No active pressure.</p>`}
          <div class="mini-heading spaced">Effects</div>
          ${activeEffects.length ? renderPersonaChips(activeEffects.map(([key, value]) => `${labelize(key)} ${signed(value)}`)) : `<p class="empty-copy">No policy effect recorded.</p>`}
        </section>

        <section class="panel">
          <div class="panel-heading"><h3>Skills And Tools</h3></div>
          ${renderPersonaFacts([
            ["enabled skills", skillsTools.enabled_skill_count || 0],
            ["tools considered", skillsTools.tools_considered || 0],
            ["tools used", skillsTools.tools_used || 0],
          ])}
          <div class="muted persona-summary-copy markdown-copy">${renderMarkdown(skillsTools.summary || "No tools were considered.")}</div>
          ${renderPersonaChips((skillsTools.enabled_skills || []).map((skill) => skill.name || skill.id))}
        </section>
      </div>

      <div class="panel">
        <div class="panel-heading"><h3>Why This Response?</h3></div>
        <div class="persona-explain-grid">
          ${renderExplanationItem("Interpretation", explanation.interpretation)}
          ${renderExplanationItem("Strategy", explanation.strategy)}
          ${renderExplanationItem("State", explanation.state)}
          ${renderExplanationItem("Memory", explanation.memory)}
          ${renderExplanationItem("Life History", explanation.life_history)}
          ${renderExplanationItem("Tools", explanation.tools)}
          ${renderExplanationItem("Limits", explanation.limits)}
        </div>
      </div>
    `;
  }

  function activeEntries(source) {
    return Object.entries(source || {})
      .filter(([, value]) => Number.isFinite(Number(value)) && Math.abs(Number(value)) >= 0.0005)
      .slice(0, 6);
  }

  function renderDebugId(value) {
    return value ? `<small class="persona-debug-id">${escapeHtml(value)}</small>` : "";
  }

  function renderPersonaFacts(items) {
    return `<dl class="persona-facts">${items.map(([label, value, debugId]) => `
      <div>
        <dt>${escapeHtml(label)}</dt>
        <dd class="markdown-copy">${renderMarkdown(value)}${renderDebugId(debugId)}</dd>
      </div>
    `).join("")}</dl>`;
  }

  function renderPersonaChips(items) {
    const values = (items || []).filter(Boolean).slice(0, 6);
    if (!values.length) return "";
    return `<div class="persona-chip-row">${values.map((item) => `<span>${escapeHtml(item)}</span>`).join("")}</div>`;
  }

  function renderPersonaItems(items, emptyText) {
    if (!items.length) return `<p class="empty-copy">${escapeHtml(emptyText)}</p>`;
    return `<div class="persona-mini-list">${items.map((item) => `
      <article>
        <strong>${escapeHtml(item.topic || labelize(item.loop_kind || item.event_type || item.kind || "relationship"))}</strong>
        <div class="markdown-copy">${renderMarkdown(item.status ? labelize(item.status) : item.event_type ? labelize(item.event_type) : item.description || "active")}</div>
      </article>
    `).join("")}</div>`;
  }

  function renderModulatorBars(modulators, session) {
    return `<div class="persona-mod-bars">${Object.entries(modulators).map(([name, mod]) => {
      const value = clamp(safeNumber(mod.value, name === "resolution" ? 0 : 0.5), 0, 1);
      const home = typeof mod.rests_at === "number" ? `, rests at ${formatNumber(mod.rests_at)}` : "";
      const delta = mod.delta == null ? personaDelta(session, name, value) : mod.delta;
      return `
        <div class="persona-mod-row">
          <div>
            <strong>${escapeHtml(labelize(name))}</strong>
            <span>${escapeHtml((mod.meaning || "") + home)}</span>
          </div>
          <progress class="persona-mod-meter" value="${Math.round(value * 100)}" max="100" aria-hidden="true"></progress>
          <div class="persona-mod-value">${formatNumber(value)}${delta == null ? "" : ` <span class="${delta < 0 ? "negative" : "positive"}">${signed(delta)}</span>`}</div>
        </div>
      `;
    }).join("")}</div>`;
  }

  function personaDelta(session, name, currentValue) {
    const previous = previousPersonaSession(session);
    if (!previous) return null;
    const previousMods = (((previous.persona_view || {}).emotions || {}).modulators || {});
    if (!previousMods[name]) return null;
    return safeNumber(currentValue, 0) - safeNumber(previousMods[name].value, currentValue);
  }

  function previousPersonaSession(session) {
    const sessions = ((state.previousPersona || {}).sessions || []);
    return sessions.find((item) => item.session_key === session.session_key) || null;
  }

  function renderMemorySnippets(ltItems, semanticItems) {
    const ltEntries = (ltItems || []).filter(Boolean).slice(0, 4);
    const semEntries = (semanticItems || []).filter(Boolean).slice(0, 4);
    if (!ltEntries.length && !semEntries.length) {
      return `<p class="empty-copy">No long-term or semantic memories were retrieved for this turn.</p>`;
    }
    const renderLt = (m) => {
      const tags = [];
      if (m.spike) tags.push(`<span class="memory-tag spike" title="Spike memory — bypassed gradual accumulation">spike</span>`);
      if (typeof m.activation === "number") tags.push(`<span class="memory-tag activation" title="ACT-R activation score (base + valence bias + spike bonus)">act ${m.activation.toFixed(2)}</span>`);
      const tagHtml = tags.length ? `<div class="memory-tags">${tags.join("")}</div>` : "";
      return `<article class="memory-item">${tagHtml}<div class="markdown-copy">${renderMarkdown(m.summary || String(m))}</div></article>`;
    };
    const renderSem = (m) => {
      const tags = [`<span class="memory-tag semantic" title="Semantic memory score">${escapeHtml(m.kind || "semantic")} ${typeof m.score === "number" ? m.score.toFixed(2) : ""}</span>`];
      const tagHtml = `<div class="memory-tags">${tags.join("")}</div>`;
      return `<article class="memory-item">${tagHtml}<div class="markdown-copy">${renderMarkdown(m.summary || "")}</div></article>`;
    };
    return `<div class="persona-mini-list">
      ${ltEntries.map(renderLt).join("")}
      ${semEntries.map(renderSem).join("")}
    </div>`;
  }

  function renderExplanationItem(label, value) {
    return `
      <article>
        <strong>${escapeHtml(label)}</strong>
        <div class="markdown-copy">${renderMarkdown(value || "No data recorded.")}</div>
      </article>
    `;
  }

  async function loadTools() {
    const summary = document.getElementById("toolsSummary");
    const list = document.getElementById("toolsList");
    if (summary) summary.innerHTML = `<p class="empty-copy">Loading tools...</p>`;
    if (list) list.innerHTML = "";
    const res = await authedFetch("/v1/tools");
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(data.detail || "Tools HTTP " + res.status);
    state.tools = data.tools || [];
    state.toolsLoaded = true;
    renderToolInventory();
  }

  function renderToolInventory() {
    const summary = document.getElementById("toolsSummary");
    const list = document.getElementById("toolsList");
    const categoryFilter = document.getElementById("toolCategoryFilter");
    if (!summary || !list || !categoryFilter) return;

    const tools = state.tools || [];
    const categories = [...new Set(tools.map((tool) => tool.category || "unknown"))].sort();
    const currentCategory = categoryFilter.value;
    categoryFilter.innerHTML = `<option value="">All categories</option>` + categories.map((category) => (
      `<option value="${escapeAttr(category)}" ${currentCategory === category ? "selected" : ""}>${escapeHtml(labelize(category))}</option>`
    )).join("");

    const counts = countTools(tools);
    summary.innerHTML = [
      ["Total", tools.length],
      ["Read", counts.read_only || 0],
      ["Write", counts.write || 0],
      ["Destructive", counts.destructive || 0],
      ["External", counts.external_action || 0],
    ].map(([label, value]) => `
      <div class="tool-summary-card">
        <strong>${escapeHtml(value)}</strong>
        <span>${escapeHtml(label)}</span>
      </div>
    `).join("");

    const query = (document.getElementById("toolSearch").value || "").trim().toLowerCase();
    const filtered = tools.filter((tool) => {
      const categoryOk = !categoryFilter.value || tool.category === categoryFilter.value;
      const haystack = `${tool.name} ${tool.description} ${tool.category}`.toLowerCase();
      return categoryOk && (!query || haystack.includes(query));
    });

    if (!filtered.length) {
      list.innerHTML = `<div class="tool-row"><p class="empty-copy">${tools.length ? "No tools match the current filter." : "No tools are registered for the current runtime."}</p></div>`;
      return;
    }
    list.innerHTML = filtered.map(renderToolRow).join("");
  }

  const CATEGORY_CHIP_LABEL = {
    read_only: "Observes",
    cognitive: "Mutates registry",
    write: "Writes",
    destructive: "Destructive",
    external_action: "External action",
  };

  function renderToolRow(tool) {
    const argKeys = Object.keys(tool.arg_schema || {});
    const categoryLabel = CATEGORY_CHIP_LABEL[tool.category] || labelize(tool.category || "unknown");
    const chips = [
      { className: tool.category || "unknown", label: categoryLabel },
      tool.requires_network ? { className: "network", label: "network" } : null,
      tool.mcp_backed ? { className: "mcp", label: "mcp" } : null,
      tool.supports_streaming ? { className: "streaming", label: "streaming" } : null,
    ].filter(Boolean);
    return `
      <article class="tool-row">
        <div>
          <div class="tool-name">${escapeHtml(tool.name)}</div>
          <div class="chip-row">
            ${chips.map((chip) => `<span class="chip ${escapeAttr(chip.className)}">${escapeHtml(labelize(chip.label))}</span>`).join("")}
          </div>
        </div>
        <div class="tool-description">${escapeHtml(tool.description || "")}</div>
        <div class="tool-args">${escapeHtml(argKeys.length ? argKeys.join(", ") : "no arguments")}</div>
      </article>
    `;
  }

  function countTools(tools) {
    const counts = {};
    for (const tool of tools) {
      const category = tool.category || "unknown";
      counts[category] = (counts[category] || 0) + 1;
    }
    return counts;
  }

  function renderWarnings(warnings) {
    const list = document.getElementById("warningsList");
    if (!warnings.length) {
      list.innerHTML = `<p class="empty-copy">No active admin warnings.</p>`;
      return;
    }
    list.innerHTML = warnings.map((warning) => `
      <div class="warning-item ${escapeAttr(warning.severity || "info")}">
        <strong>${escapeHtml(warning.message || "Warning")}</strong>
        <div class="warning-code">${escapeHtml(warning.code || "")} · ${escapeHtml(warning.field || "")}</div>
      </div>
    `).join("");
  }

  async function loadSkills() {
    const list = document.getElementById("skillsList");
    if (list) list.innerHTML = `<p class="empty-copy">Loading skills...</p>`;
    const res = await authedFetch("/admin/skills");
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Skills HTTP " + res.status));
    state.skills = data.skills || [];
    state.skillsRoot = data.root || "";
    state.skillsLoaded = true;
    renderSkills();
  }

  async function importSkill() {
    const uploadInput = document.getElementById("skillUpload");
    const upload = uploadInput?.files?.[0] || null;
    const sourcePath = document.getElementById("skillSourcePath").value.trim();
    const skillMarkdown = document.getElementById("skillMarkdown").value.trim();
    const nameHint = document.getElementById("skillNameHint").value.trim();
    let res;
    if (upload) {
      const form = new FormData();
      form.append("file", upload);
      form.append("name_hint", nameHint);
      res = await authedFetch("/admin/skills/import/upload", {
        method: "POST",
        body: form,
      });
    } else {
      res = await authedFetch("/admin/skills/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_path: sourcePath || null,
          skill_markdown: skillMarkdown || null,
          name_hint: nameHint,
        }),
      });
    }
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Import failed"));
    if (uploadInput) uploadInput.value = "";
    document.getElementById("skillSourcePath").value = "";
    document.getElementById("skillMarkdown").value = "";
    document.getElementById("skillNameHint").value = "";
    showToast("Skill imported for review.");
    await loadSkills();
  }

  function renderSkills() {
    const list = document.getElementById("skillsList");
    const root = document.getElementById("skillsRoot");
    if (!list || !root) return;
    root.textContent = state.skillsRoot;
    if (!state.skills.length) {
      list.innerHTML = `<p class="empty-copy">No imported skills yet. Import a SKILL.md folder or paste a skill definition above.</p>`;
      return;
    }
    list.innerHTML = state.skills.map(renderSkillRow).join("");
  }

  function skillOfferLabel(offerState) {
    if (offerState === "read") return "Read";
    if (offerState === "declined") return "Declined";
    if (offerState === "read_pending") return "Read pending";
    if (offerState === "read_failed") return "Read failed";
    return "Not yet offered";
  }

  function skillOfferSummary(skill) {
    const offerState = skill.offer_state || (skill.read ? "read" : "not_offered");
    const times = (skill.offer && Number(skill.offer.times_offered)) || 0;
    if (offerState === "read") {
      return skill.stance
        ? `What the character made of it: ${skill.stance}`
        : "The character read this skill and recorded no view.";
    }
    if (offerState === "declined") {
      const count = times ? ` (offered ${times} time${times === 1 ? "" : "s"})` : "";
      return `The character declined to read this skill${count}. It is not in its prompt.`;
    }
    if (offerState === "read_pending") {
      return "The character chose to read this skill; waiting for a model to digest it. Not yet in its prompt.";
    }
    if (offerState === "read_failed") {
      return "The character chose to read this skill, but reading could not be completed. Not in its prompt.";
    }
    return skill.enabled
      ? "Not yet offered to the character, so it is not in its prompt. The character decides whether to read it."
      : "Not yet offered. Enable the skill to offer it to the character.";
  }

  function renderSkillRow(skill) {
    const audit = skill.compatibility || {};
    const errors = audit.errors || [];
    const warnings = audit.warnings || [];
    const requiredTools = audit.required_tools || [];
    const riskFlags = audit.risk_flags || [];
    const unsupported = audit.unsupported_features || [];
    const enabled = !!skill.enabled;
    const canEnable = !enabled && !errors.length;
    const offerState = skill.offer_state || (skill.read ? "read" : "not_offered");
    const offerBtn = enabled && offerState !== "read"
      ? `<button class="secondary" data-skill-action="offer" data-skill-id="${escapeAttr(skill.id)}">${offerState === "not_offered" ? "Offer" : "Offer again"}</button>`
      : "";
    return `
      <article class="skill-row">
        <div class="skill-row-header">
          <div>
            <div class="skill-title">${escapeHtml(skill.name || skill.id)}</div>
            <div class="skill-description markdown-copy">${renderMarkdown(skill.description || "No description")}</div>
          </div>
          <div class="skill-actions">
            <span class="status-chip ${escapeAttr(skill.status || "disabled")}">${escapeHtml(labelize(skill.status || "disabled"))}</span>
            <span class="status-chip skill-offer-${escapeAttr(offerState)}">${escapeHtml(skillOfferLabel(offerState))}</span>
            <button class="secondary" data-skill-action="audit" data-skill-id="${escapeAttr(skill.id)}">Audit</button>
            ${offerBtn}
            ${enabled
              ? `<button class="secondary" data-skill-action="disable" data-skill-id="${escapeAttr(skill.id)}">Disable</button>`
              : `<button class="primary" data-skill-action="enable" data-skill-id="${escapeAttr(skill.id)}" ${canEnable ? "" : "disabled"}>Enable</button>`}
            <button class="danger" data-skill-action="delete" data-skill-id="${escapeAttr(skill.id)}">Delete</button>
          </div>
        </div>
        <p class="skill-stance muted">${escapeHtml(skillOfferSummary(skill))}</p>
        <div class="skill-meta">${escapeHtml(skill.root || "")}</div>
        <div class="audit-grid">
          ${renderAuditBox("Required Tools", requiredTools)}
          ${renderAuditBox("Risk Flags", riskFlags)}
          ${renderAuditBox("Unsupported Hints", unsupported)}
          ${renderAuditBox("Errors", errors)}
          ${renderAuditBox("Warnings", warnings)}
          ${renderAuditBox("Files", skillFileSummary(audit.files || {}))}
        </div>
      </article>
    `;
  }

  function renderAuditBox(title, items) {
    const values = Array.isArray(items) ? items : [String(items || "none")];
    const content = values.length
      ? `<ul>${values.slice(0, 8).map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`
      : `<p class="empty-copy">None</p>`;
    return `<div class="audit-box"><strong>${escapeHtml(title)}</strong>${content}</div>`;
  }

  function skillFileSummary(files) {
    if (!files.total_count) return ["No files scanned"];
    return [
      `${files.total_count} total files`,
      `${files.script_count || 0} scripts`,
      `${files.resource_count || 0} resources`,
    ];
  }

  async function mutateSkill(skillId, action) {
    let url = `/admin/skills/${encodeURIComponent(skillId)}/${action}`;
    let method = "POST";
    if (action === "enable" || action === "offer") {
      url = withChatId(url);
    } else if (action === "delete") {
      if (!window.confirm(`Delete skill ${skillId}? This removes it from the registry and disk.`)) return;
      url = `/admin/skills/${encodeURIComponent(skillId)}`;
      method = "DELETE";
    }
    const res = await authedFetch(url, { method });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, `${action} failed`));
    if (action === "enable" || action === "offer") {
      const decided = (data.decision && data.decision.decided) || "";
      const prefix = action === "enable" ? "Skill enabled." : "Offered.";
      if (decided === "read") showToast(`${prefix} The character read it.`);
      else if (decided === "declined") showToast(`${prefix} The character declined to read it for now.`);
      else showToast(action === "enable" ? prefix : `${prefix} The character has not decided yet.`);
    } else {
      showToast(`Skill ${labelize(action)} complete.`);
    }
    await loadSkills();
  }

  async function loadLife() {
    const timeline = document.getElementById("lifeTimeline");
    if (timeline) timeline.innerHTML = `<p class="empty-copy">Loading life history...</p>`;
    const res = await authedFetch("/admin/life");
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Life HTTP " + res.status));
    state.life = data;
    state.lifeLoaded = true;
    renderLife();
  }

  async function ingestLifeText() {
    const title = document.getElementById("lifeTextTitle").value.trim();
    const sourceType = document.getElementById("lifeSourceType").value.trim() || "pasted_text";
    const text = document.getElementById("lifeText").value.trim();
    const participants = splitList(document.getElementById("lifeParticipants").value);
    const res = await authedFetch(withChatId("/admin/life/experiences/text"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, source_type: sourceType, text, participants }),
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Text digestion failed"));
    document.getElementById("lifeText").value = "";
    showToast(offerToast(data));
    await loadLife();
  }

  // The chat page keeps the browser's own chat id here; the same id finds the owner's relationship.
  function browserChatId() {
    try { return localStorage.getItem("openrook_user_id") || ""; } catch (_err) { return ""; }
  }
  function ensureBrowserChatId() {
    let id = browserChatId();
    if (!id) {
      id = (typeof crypto !== "undefined" && crypto.randomUUID)
        ? crypto.randomUUID()
        : "id-" + Math.random().toString(36).slice(2);
      try { localStorage.setItem("openrook_user_id", id); } catch (_err) { /* ignore storage errors */ }
    }
    return id;
  }
  function withChatId(url) {
    const id = browserChatId();
    return id ? url + (url.includes("?") ? "&" : "?") + "user_id=" + encodeURIComponent(id) : url;
  }

  function formatSeenTime(ts) {
    if (!ts) return "";
    try { return new Date(Number(ts) * 1000).toLocaleString(); } catch (_err) { return String(ts); }
  }

  async function loadOwnerAccounts() {
    const panel = document.getElementById("ownerOnlyPanel");
    if (!panel) return;
    const res = await authedFetch(withChatId("/admin/owner/accounts"));
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Owner accounts HTTP " + res.status));
    state.ownerAccounts = data;
    renderOwnerAccounts();
  }

  function renderOwnerAccounts() {
    const data = state.ownerAccounts;
    const toggle = document.getElementById("ownerOnlyToggle");
    const linkBtn = document.getElementById("linkThisBrowserBtn");
    const browserState = document.getElementById("ownerBrowserState");
    const accountsList = document.getElementById("ownerAccountsList");
    const unknownList = document.getElementById("unknownAccountsList");
    const clearBtn = document.getElementById("clearUnknownAccountsBtn");
    if (!data) return;

    if (toggle) toggle.checked = !!data.owner_only;
    const browser = data.browser || {};
    if (linkBtn) {
      linkBtn.disabled = !!browser.linked;
      linkBtn.textContent = browser.linked ? "This browser is linked" : "Link this browser";
    }
    if (browserState) {
      if (browser.linked) {
        browserState.textContent = `Linked (${browser.account}).`;
      } else if (browser.has_conflict) {
        browserState.textContent = `${browser.account} already has its own stored person. Wipe it in Testing first.`;
      } else if (browser.account) {
        browserState.textContent = `Not linked (${browser.account}).`;
      } else {
        browserState.textContent = "This browser has no chat id yet; linking will assign one.";
      }
    }

    if (accountsList) {
      const accounts = Array.isArray(data.accounts) ? data.accounts : [];
      if (!accounts.length) {
        accountsList.innerHTML = `<p class="empty-copy">No owner accounts linked yet.</p>`;
      } else {
        accountsList.innerHTML = accounts.map((item) => {
          const action = item.removable
            ? `<button class="secondary" type="button" data-owner-unlink="${escapeAttr(item.account)}">Unlink</button>`
            : `<span class="settings-mini">Set via owner_chat_id</span>`;
          return `
            <article class="life-row compact">
              <div class="life-row-head">
                <strong>${escapeHtml(item.account)}</strong>
                ${action}
              </div>
            </article>
          `;
        }).join("");
      }
    }

    if (unknownList) {
      const unknown = Array.isArray(data.unknown) ? data.unknown : [];
      if (clearBtn) clearBtn.disabled = !unknown.length;
      if (!unknown.length) {
        unknownList.innerHTML = `<p class="empty-copy">No unknown private Telegram accounts have written.</p>`;
      } else {
        unknownList.innerHTML = unknown.map((item) => {
          const title = item.display_name ? `${item.display_name} (${item.account})` : item.account;
          const seen = `first ${formatSeenTime(item.first_seen_at)} · last ${formatSeenTime(item.last_seen_at)}`;
          return `
            <article class="life-row compact">
              <div class="life-row-head">
                <div>
                  <strong>${escapeHtml(title)}</strong>
                  <div class="settings-mini">${escapeHtml(seen)}</div>
                </div>
                <button class="secondary" type="button" data-owner-claim="${escapeAttr(item.account)}">This is me</button>
              </div>
            </article>
          `;
        }).join("");
      }
    }
  }

  async function toggleOwnerOnly(enabled) {
    const toggle = document.getElementById("ownerOnlyToggle");
    if (toggle) toggle.disabled = true;
    try {
      const res = await authedFetch("/admin/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ owner_only: !!enabled }),
      });
      const data = await readJsonResponse(res);
      if (!res.ok) {
        if (toggle) toggle.checked = !enabled;
        throw new Error(responseErrorMessage(data, "Could not update Owner only"));
      }
      state.config = data.config || state.config;
      state.metadata = data.field_metadata || state.metadata;
      await loadOwnerAccounts();
      showToast(enabled ? "Owner only enabled." : "Owner only disabled.");
    } finally {
      if (toggle) toggle.disabled = false;
    }
  }

  async function addOwnerAccount(account) {
    const res = await authedFetch(withChatId("/admin/owner/accounts"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ account }),
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Could not link account"));
    state.ownerAccounts = data;
    state.config.owner_accounts = data.owner_accounts || [];
    state.config.owner_key = data.owner_key || state.config.owner_key;
    renderOwnerAccounts();
    showToast(data.already_linked ? `${account} is already linked.` : `Linked ${account}.`);
  }

  async function unlinkOwnerAccount(account) {
    const res = await authedFetch(withChatId(`/admin/owner/accounts/${encodeURIComponent(account)}`), {
      method: "DELETE",
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Could not unlink account"));
    state.ownerAccounts = data;
    state.config.owner_accounts = data.owner_accounts || [];
    renderOwnerAccounts();
    showToast(`Unlinked ${account}.`);
  }

  async function clearUnknownAccounts() {
    const res = await authedFetch("/admin/owner/unknown", { method: "DELETE" });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Could not clear unknown accounts"));
    if (state.ownerAccounts) state.ownerAccounts.unknown = [];
    renderOwnerAccounts();
    showToast("Cleared unknown Telegram accounts.");
  }

  function offerToast(data) {
    const decided = (data.decision && data.decision.decided) || "";
    if (decided === "read") return "Offered. The character read it.";
    if (decided === "declined") return "Offered. The character declined to read it; the document is kept.";
    return "Offered. The character has not decided yet; the document is kept.";
  }

  async function loadOffers() {
    const box = document.getElementById("lifeOffers");
    if (!box) return;
    const res = await authedFetch("/admin/life/offers");
    if (!res || !res.ok) return;
    const data = await readJsonResponse(res);
    box.textContent = "";
    const offers = data.offers || [];
    if (!offers.length) {
      box.textContent = "Nothing offered yet.";
      return;
    }
    for (const offer of offers) {
      const row = document.createElement("div");
      row.className = "life-row";
      const label = document.createElement("span");
      label.textContent = `${offer.title} (${offer.status}, offered ${offer.times_offered} time${offer.times_offered === 1 ? "" : "s"})`;
      row.appendChild(label);
      if (offer.status !== "read") {
        const button = document.createElement("button");
        button.className = "secondary";
        button.type = "button";
        button.textContent = "Offer again";
        button.addEventListener("click", async () => {
          const again = await authedFetch(withChatId(`/admin/life/offers/${offer.id}/offer`), { method: "POST" });
          const body = await readJsonResponse(again);
          if (!again.ok) return showToast(responseErrorMessage(body, "Could not offer"), "error");
          showToast(offerToast(body));
          await loadLife();
        });
        row.appendChild(button);
      }
      box.appendChild(row);
    }
  }

  async function ingestLifeFile() {
    const uploadInput = document.getElementById("lifeUploadFile");
    const upload = uploadInput?.files?.[0] || null;
    const filePath = document.getElementById("lifeFilePath").value.trim();
    const title = document.getElementById("lifeFileTitle").value.trim();
    const participantsText = document.getElementById("lifeUploadParticipants").value
      || document.getElementById("lifeParticipants").value;
    let res;
    if (upload) {
      const form = new FormData();
      form.append("file", upload);
      form.append("title", title);
      form.append("participants", participantsText);
      res = await authedFetch(withChatId("/admin/life/experiences/upload"), {
        method: "POST",
        body: form,
      });
    } else {
      const participants = splitList(participantsText);
      res = await authedFetch(withChatId("/admin/life/experiences/file"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file_path: filePath, title, participants }),
      });
    }
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "File digestion failed"));
    if (uploadInput) uploadInput.value = "";
    document.getElementById("lifeFilePath").value = "";
    showToast(offerToast(data));
    await loadLife();
  }

  function renderLife() {
    const data = state.life || {};
    const dbPath = document.getElementById("lifeDbPath");
    if (dbPath) dbPath.textContent = data.db_path || "";
    renderLifeSummary(data.counts || {});
    renderLifeSnapshot(data.snapshot || {});
    renderLifeTimeline(data.recent_evolution || []);
    renderLifeExperiences(data.recent_experiences || []);
    renderLifeBeliefs(data.beliefs || []);
    renderLifeDrives(data.drives || []);
    renderLifeOpenQuestions(
      data.open_questions || [],
      (data.counts && data.counts.open_questions) || {},
    );
    loadConstitution();
    loadOffers();
  }

  async function loadConstitution() {
    const textarea = document.getElementById("constitutionText");
    const updatedEl = document.getElementById("constitutionUpdated");
    if (!textarea) return;
    const res = await authedFetch("/admin/identity/constitution");
    if (!res || !res.ok) return;
    const data = await readJsonResponse(res);
    textarea.value = data.constitution || "";
    const stanceEl = document.getElementById("constitutionStance");
    if (stanceEl) {
      stanceEl.textContent = data.read
        ? (data.stance ? `What the character made of it: ${data.stance}` : "The character read it and recorded no view.")
        : (data.constitution ? "The character has not read this letter yet, so it is not in its prompt. It decides whether to." : "");
    }
    if (updatedEl) {
      const ts = Number(data.updated_at || 0);
      if (ts > 0) {
        updatedEl.textContent = `last updated ${new Date(ts * 1000).toISOString()}`;
      } else {
        updatedEl.textContent = "not yet set";
      }
    }
  }

  function renderLifeSummary(counts) {
    const el = document.getElementById("lifeSummary");
    if (!el) return;
    const items = [
      ["Experiences", counts.experiences || 0],
      ["Evolution Events", counts.evolution_events || 0],
      ["Beliefs", counts.beliefs || 0],
      ["Drives", counts.drives || 0],
    ];
    el.innerHTML = items.map(([label, value]) => `
      <article class="card">
        <span>${escapeHtml(label)}</span>
        <strong>${escapeHtml(value)}</strong>
      </article>
    `).join("");
  }

  function renderLifeSnapshot(snapshot) {
    const narrative = document.getElementById("lifeSnapshotNarrative");
    const cards = document.getElementById("lifeSnapshotCards");
    const domains = document.getElementById("lifeDomainMix");
    const drift = document.getElementById("lifeDriveDrift");
    if (!narrative || !cards || !domains || !drift) return;

    narrative.textContent = snapshot.readable_summary || "No character evolution has been recorded yet.";
    const latest = snapshot.latest_experience || {};
    const first = snapshot.first_experience || {};
    const dominantDrive = (snapshot.dominant_drives || [])[0] || {};
    const largestDrift = (snapshot.drive_drift || []).find((item) => Math.abs(Number(item.delta || 0)) >= 0.02) || {};
    const signalCards = [
      ["First Experience", first.source_title || "None", first.timestamp ? formatDate(first.timestamp) : ""],
      ["Latest Experience", latest.source_title || "None", latest.timestamp ? formatDate(latest.timestamp) : ""],
      ["Dominant Drive", dominantDrive.name ? titleize(dominantDrive.name) : "Unchanged", dominantDrive.value != null ? Number(dominantDrive.value).toFixed(2) : ""],
      ["Largest Drift", largestDrift.name ? titleize(largestDrift.name) : "None", largestDrift.delta != null ? signed(largestDrift.delta) : "near baseline"],
    ];
    cards.innerHTML = signalCards.map(([label, value, foot]) => `
      <article class="snapshot-card">
        <span>${escapeHtml(label)}</span>
        <strong>${escapeHtml(value)}</strong>
        ${foot ? `<div class="metric-foot">${escapeHtml(foot)}</div>` : ""}
      </article>
    `).join("");

    const domainCounts = snapshot.domain_counts || [];
    const maxDomain = Math.max(1, ...domainCounts.map((item) => Number(item.count || 0)));
    domains.innerHTML = domainCounts.length
      ? domainCounts.map((item) => {
          const count = Number(item.count || 0);
          return `
            <article class="domain-row">
              <span>${escapeHtml(titleize(item.domain || "change"))}</span>
              <strong>${escapeHtml(count)}</strong>
              <progress class="domain-bar" value="${Math.max(3, Math.round((count / maxDomain) * 100))}" max="100" aria-hidden="true"></progress>
            </article>
          `;
        }).join("")
      : `<p class="empty-copy">No evolution events yet.</p>`;

    const changedDrives = (snapshot.drive_drift || [])
      .filter((item) => Math.abs(Number(item.delta || 0)) >= 0.005)
      .slice(0, 7);
    drift.innerHTML = changedDrives.length
      ? changedDrives.map((item) => {
          const delta = Number(item.delta || 0);
          const width = Math.max(3, Math.min(100, Math.round(Math.abs(delta) * 200)));
          return `
            <article class="drift-row">
              <span>${escapeHtml(titleize(item.name || "drive"))}</span>
              <strong>${escapeHtml(signed(delta))}</strong>
              <progress class="drift-meter ${delta < 0 ? "negative" : ""}" value="${width}" max="100" aria-hidden="true"></progress>
              <div class="life-reason markdown-copy">${renderMarkdown(item.description || "")}</div>
            </article>
          `;
        }).join("")
      : `<p class="empty-copy">Drives remain near their seed baselines.</p>`;
  }

  function renderLifeTimeline(events) {
    const list = document.getElementById("lifeTimeline");
    if (!list) return;
    if (!events.length) {
      list.innerHTML = `<p class="empty-copy">No evolution events yet.</p>`;
      return;
    }
    list.innerHTML = events.map((event) => `
      <article class="life-row">
        <div class="life-row-head">
          <strong>${escapeHtml(labelize(event.domain || "change"))}</strong>
          <span>${escapeHtml(event.subject || "")}</span>
        </div>
        <div class="life-change markdown-copy">${renderMarkdown(event.after_state || "")}</div>
        <div class="life-reason markdown-copy">${renderMarkdown(event.reason || "")}</div>
        <div class="skill-meta">confidence ${Number(event.confidence || 0).toFixed(2)} · experience ${escapeHtml(event.experience_id ?? "")} · batch ${escapeHtml(event.batch_id || "")}</div>
      </article>
    `).join("");
  }

  function renderLifeExperiences(experiences) {
    const list = document.getElementById("lifeExperiences");
    if (!list) return;
    if (!experiences.length) {
      list.innerHTML = `<p class="empty-copy">No experiences recorded yet.</p>`;
      return;
    }
    list.innerHTML = experiences.map((experience) => `
      <article class="life-row">
        <div class="life-row-head">
          <strong>${escapeHtml(experience.source_title || "Experience")}</strong>
          <span>${escapeHtml(labelize(experience.source_type || ""))}</span>
        </div>
        <div class="life-change markdown-copy">${renderMarkdown(experience.content_summary || "")}</div>
        <div class="life-reason markdown-copy">${renderMarkdown(experience.emotional_impact || "")}</div>
        <div class="skill-meta">salience ${Number(experience.salience || 0).toFixed(2)} · confidence ${Number(experience.confidence || 0).toFixed(2)} · batch ${escapeHtml(experience.batch_id || "")}</div>
      </article>
    `).join("");
  }

  function renderLifeBeliefs(beliefs) {
    const list = document.getElementById("lifeBeliefs");
    if (!list) return;
    if (!beliefs.length) {
      list.innerHTML = `<p class="empty-copy">No worldview records yet.</p>`;
      return;
    }
    list.innerHTML = beliefs.slice(0, 12).map((belief) => `
      <article class="life-row compact">
        <div class="life-row-head">
          <strong>${escapeHtml(belief.key || "belief")}</strong>
          <span>${escapeHtml((belief.confidence || 0).toFixed ? belief.confidence.toFixed(2) : belief.confidence)}</span>
        </div>
        <div class="life-change markdown-copy">${renderMarkdown(belief.statement || "")}</div>
      </article>
    `).join("");
  }

  function renderLifeDrives(drives) {
    const list = document.getElementById("lifeDrives");
    if (!list) return;
    if (!drives.length) {
      list.innerHTML = `<p class="empty-copy">No drive state found.</p>`;
      return;
    }
    list.innerHTML = drives.map((drive) => {
      const value = Number(drive.value || 0);
      return `
        <article class="life-row compact">
          <div class="life-row-head">
            <strong>${escapeHtml(labelize(drive.name || "drive"))}</strong>
            <span>${value.toFixed(2)}</span>
          </div>
          <progress class="drive-meter" value="${Math.max(0, Math.min(100, value * 100))}" max="100" aria-hidden="true"></progress>
          <div class="life-reason markdown-copy">${renderMarkdown(drive.description || "")}</div>
        </article>
      `;
    }).join("");
  }

  function renderLifeOpenQuestions(questions, counts) {
    const list = document.getElementById("lifeOpenQuestions");
    const countsEl = document.getElementById("lifeOpenQuestionsCounts");
    if (countsEl) {
      const open = Number(counts.open || 0);
      const pursuing = Number(counts.pursuing || 0);
      const resolved = Number(counts.resolved || 0);
      const abandoned = Number(counts.abandoned || 0);
      countsEl.textContent =
        `open ${open} · pursuing ${pursuing} · resolved ${resolved} · abandoned ${abandoned}`;
    }
    if (!list) return;
    if (!questions.length) {
      list.innerHTML = `<p class="empty-copy">No open questions yet. Questions can appear as OpenRook reviews past conversations.</p>`;
      return;
    }
    list.innerHTML = questions.map((q) => {
      const priority = Number(q.priority || 0);
      const sourceKind = String(q.source_kind || "open_question");
      const targetDrive = q.target_drive ? ` · drive=${escapeHtml(String(q.target_drive))}` : "";
      return `
        <article class="life-row compact">
          <div class="life-row-head">
            <strong>${escapeHtml(labelize(sourceKind))}</strong>
            <span>priority ${priority.toFixed(2)}${targetDrive}</span>
          </div>
          <div class="life-change markdown-copy">${renderMarkdown(q.prompt_text || "")}</div>
        </article>
      `;
    }).join("");
  }

  async function loadAll() {
    setStatus("Loading");
    const [statusRes, configRes] = await Promise.all([
      authedFetch("/admin/status"),
      authedFetch("/admin/config"),
    ]);
    const statusPayload = await readJsonResponse(statusRes);
    if (!statusRes.ok) throw new Error(responseErrorMessage(statusPayload, "Status HTTP " + statusRes.status));
    const configPayload = await readJsonResponse(configRes);
    if (!configRes.ok) throw new Error(responseErrorMessage(configPayload, "Config HTTP " + configRes.status));
    state.status = statusPayload;
    state.config = configPayload.config || {};
    state.metadata = configPayload.field_metadata || [];

    await loadPersonaState();
    renderOverview();
    renderAllForms();
    state.toolsLoaded = false;
    state.skillsLoaded = false;
    state.lifeLoaded = false;
    await Promise.all([
      loadTools().catch((err) => {
        document.getElementById("toolsList").innerHTML = `<div class="tool-row"><p class="empty-copy">${escapeHtml(err.message || String(err))}</p></div>`;
        showToast(err.message || String(err), "error");
      }),
      loadSkills().catch((err) => {
        document.getElementById("skillsList").innerHTML = `<p class="empty-copy">${escapeHtml(err.message || String(err))}</p>`;
        showToast(err.message || String(err), "error");
      }),
      loadLife().catch((err) => {
        document.getElementById("lifeTimeline").innerHTML = `<p class="empty-copy">${escapeHtml(err.message || String(err))}</p>`;
        showToast(err.message || String(err), "error");
      }),
      loadOwnerAccounts().catch((err) => {
        const list = document.getElementById("ownerAccountsList");
        if (list) list.innerHTML = `<p class="empty-copy">${escapeHtml(err.message || String(err))}</p>`;
      }),
    ]);
  }

  async function loadPersonaState() {
    try {
      const res = await authedFetch("/admin/persona/state");
      const data = await readJsonResponse(res);
      if (!res.ok) throw new Error(responseErrorMessage(data, "Persona HTTP " + res.status));
      state.previousPersona = state.persona;
      state.persona = data;
    } catch (err) {
      state.previousPersona = state.persona;
      state.persona = {
        error: err.message || String(err),
        count: 0,
        channel_counts: {},
        sessions: [],
      };
    }
  }

  function collectConfigPayload() {
    const payload = {};
    for (const name of requiredConfigFields) {
      const el = document.querySelector(`[data-config-field="${CSS.escape(name)}"]`);
      if (!el) {
        payload[name] = state.config[name];
        continue;
      }
      if (secretFields.has(name)) {
        payload[name] = el.value;
        if (name !== "owner_token") {
          const clear = document.querySelector(`[data-clear-secret="${CSS.escape(name)}"]`);
          payload["clear_" + name] = !!(clear && clear.checked);
        }
      } else if (listFields.has(name)) {
        payload[name] = splitList(el.value);
      } else if (el.type === "checkbox") {
        payload[name] = el.checked;
      } else if (el.type === "number") {
        payload[name] = numberValue(el.value, state.config[name]);
      } else {
        payload[name] = el.value;
      }
    }
    return payload;
  }

  async function saveConfig() {
    const payload = collectConfigPayload();
    // Gate high-blast-radius toggles with explicit confirmation.
    const wasShellOff = !state.config.shell_tool_enabled;
    const wasNotHighRisk = state.config.autonomy_level !== "high_risk";
    if (wasShellOff && payload.shell_tool_enabled) {
      const reply = window.prompt("Shell tool can execute arbitrary commands on this machine.\nType ENABLE SHELL to confirm.");
      if (reply !== "ENABLE SHELL") { showToast("Shell tool not enabled — confirmation required.", "warn"); return; }
    }
    if (wasNotHighRisk && payload.autonomy_level === "high_risk") {
      const reply = window.prompt("High-risk autonomy allows destructive tool operations without confirmation.\nType I UNDERSTAND HIGH RISK to confirm.");
      if (reply !== "I UNDERSTAND HIGH RISK") { showToast("High-risk autonomy not enabled — confirmation required.", "warn"); return; }
    }
    els.saveBtn.disabled = true;
    try {
      const res = await authedFetch("/admin/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await readJsonResponse(res);
      if (!res.ok) throw new Error(data.detail || "HTTP " + res.status);
      if (payload.owner_token && payload.owner_token.trim()) {
        setApiToken(payload.owner_token.trim());
      }
      state.config = data.config || {};
      state.metadata = data.field_metadata || [];

      await refreshStatusOnly();
      renderAllForms();
      await loadOwnerAccounts().catch(() => {});
      state.toolsLoaded = false;
      await loadTools();
      const applyState = data.apply_state || {};
      const restartFields = applyState.restart_required_fields || [];
      if (restartFields.length) {
        showToast(`Configuration saved. Restart required for ${restartFields.join(", ")}.`, "warn");
      } else if (applyState.session_manager_reloaded) {
        showToast("Configuration saved and runtime reloaded.");
      } else {
        showToast(data.message || "Configuration saved.");
      }
    } finally {
      els.saveBtn.disabled = false;
    }
  }

  async function refreshStatusOnly() {
    const res = await authedFetch("/admin/status");
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Status HTTP " + res.status));
    state.status = data;
    await loadPersonaState();
    renderOverview();
  }

  async function runJsonAction(outputId, fn) {
    const out = document.getElementById(outputId);
    out.hidden = false;
    out.textContent = "Running...";
    try {
      const data = await fn();
      out.textContent = pretty(data);
    } catch (err) {
      out.textContent = String(err.message || err);
      showToast(out.textContent, "error");
    }
  }

  async function testLlm(savedConfig = false) {
    const button = document.getElementById(savedConfig ? "overviewTestLlmBtn" : "testLlmBtn");
    const output = document.getElementById(savedConfig ? "overviewLlmResult" : "llmTestOutput");
    button.disabled = true;
    output.hidden = false;
    output.textContent = "Testing connection — this can take a minute or more…";
    try {
      const payload = savedConfig ? null : collectConfigPayload();
      const res = await authedFetch("/admin/test/llm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload ? {
          llm_backend: payload.llm_backend,
          llm_base_url: payload.llm_base_url,
          llm_model: payload.llm_model,
          llm_reasoning_effort: payload.llm_reasoning_effort,
          llm_request_timeout_seconds: payload.llm_request_timeout_seconds,
          llm_api_key: payload.llm_api_key,
          live: true,
        } : { live: true }),
      });
      const data = await readJsonResponse(res);
      renderConnectionResult(output, data);
      await refreshStatusBestEffort();
    } catch (err) {
      output.textContent = "Connection check failed: " + err.message;
    } finally {
      button.disabled = false;
    }
  }

  async function testTelegram() {
    await runJsonAction("telegramTestOutput", async () => {
      const payload = collectConfigPayload();
      const res = await authedFetch("/admin/test/telegram", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          telegram_token: payload.telegram_token,
          telegram_allowlist: payload.telegram_allowlist,
        }),
      });
      return await readJsonResponse(res);
    });
  }

  async function reloadRuntime() {
    await runJsonAction("maintenanceOutput", async () => {
      const res = await authedFetch("/admin/runtime/reload", { method: "POST" });
      const data = await readJsonResponse(res);
      if (!res.ok) throw new Error(responseErrorMessage(data, "Runtime reload failed"));
      showToast("Saved config applied to runtime.");
      await refreshStatusOnly();
      return data;
    });
  }

  async function restartRuntime() {
    const confirmation = window.prompt("Type RESTART to restart the web server process.");
    if (confirmation === null) return;
    await runJsonAction("maintenanceOutput", async () => {
      const res = await authedFetch("/admin/runtime/restart", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirmation }),
      });
      const data = await readJsonResponse(res);
      if (!res.ok) throw new Error(responseErrorMessage(data, "Restart failed"));
      showToast("Web server restart scheduled.");
      return data;
    });
  }

  async function deleteBackup() {
    const filename = window.prompt("Backup filename to delete, for example openrook-backup-YYYYMMDDTHHMMSSZ.zip");
    if (!filename) return;
    const confirmation = window.prompt(`Type DELETE ${filename} to delete this backup.`);
    if (confirmation === null) return;
    await runJsonAction("maintenanceOutput", async () => {
      const res = await authedFetch("/admin/backups/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename, confirmation }),
      });
      const data = await readJsonResponse(res);
      if (!res.ok) throw new Error(responseErrorMessage(data, "Backup delete failed"));
      showToast("Backup deleted.");
      return data;
    });
  }

  function splitList(value) {
    return String(value || "")
      .split(/[\n,]/)
      .map((item) => item.trim())
      .filter(Boolean);
  }

  function parseMap(value) {
    const out = {};
    for (const line of String(value || "").split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const idx = trimmed.indexOf("=");
      if (idx < 0) continue;
      const key = trimmed.slice(0, idx).trim();
      const raw = trimmed.slice(idx + 1).trim();
      const parsed = Number(raw);
      if (key && !Number.isNaN(parsed)) out[key] = parsed;
    }
    return out;
  }

  function numberValue(value, fallback) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  }

  function openPage(page) {
    const settingsAliases = {
      runtime: "runtime",
      character: "character",
      models: "models",
      tools: "tools",
      identity: "identity",
      access: "access",
      channels: "channels",
      maintenance: "maintenance",
    };
    const settingsSection = settingsAliases[page] || "";
    if (settingsSection) page = "settings";
    if (page === "persona") page = "observability";
    if (!document.getElementById("page-" + page)) page = "overview";
    state.activePage = page;
    for (const el of document.querySelectorAll(".page")) {
      el.classList.toggle("active", el.id === "page-" + page);
    }
    for (const item of document.querySelectorAll(".nav-item")) {
      item.classList.toggle("active", item.dataset.page === page);
    }
    els.pageTitle.textContent = "OpenRook Settings";
    history.replaceState(null, "", "#" + page);
    if (page === "settings" && !state.toolsLoaded && Object.keys(state.config).length) {
      loadTools().catch((err) => {
        document.getElementById("toolsList").innerHTML = `<div class="tool-row"><p class="empty-copy">${escapeHtml(err.message || String(err))}</p></div>`;
        showToast(err.message || String(err), "error");
      });
    }
    if (page === "skills" && !state.skillsLoaded) {
      loadSkills().catch((err) => {
        document.getElementById("skillsList").innerHTML = `<p class="empty-copy">${escapeHtml(err.message || String(err))}</p>`;
        showToast(err.message || String(err), "error");
      });
    }
    if (page === "life" && !state.lifeLoaded) {
      loadLife().catch((err) => {
        document.getElementById("lifeTimeline").innerHTML = `<p class="empty-copy">${escapeHtml(err.message || String(err))}</p>`;
        showToast(err.message || String(err), "error");
      });
    }
    window.requestAnimationFrame(() => {
      if (settingsSection) openSettingsSection(settingsSection);
      else document.getElementById("page-" + page)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  function openSettingsSection(section) {
    const details = document.getElementById("settings-" + section);
    if (!details) return;
    for (let parent = details; parent; parent = parent.parentElement) {
      if (parent.tagName === "DETAILS") parent.open = true;
    }
    details.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function openPageFromHash() {
    openPage((location.hash || "#overview").slice(1) || "overview");
  }

  async function rotateOwnerToken() {
    if (!window.confirm("Generate a new owner token? The current owner token will stop working right away.")) return;
    const res = await authedFetch("/admin/owner-token/rotate", { method: "POST" });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(responseErrorMessage(data, "Could not generate a new owner token"));
    if (data.owner_token) {
      setApiToken(data.owner_token);
      const out = document.getElementById("ownerTokenOutput");
      if (out) {
        out.hidden = false;
        out.textContent = "New owner token (shown once; saved to " + (data.config_path || "runtime_config.yaml") + "):\n" + data.owner_token;
      }
      showToast("New owner token generated and saved for this session.");
    }
  }

  function openTokenDialog() {
    els.apiTokenInput.value = getApiToken();
    if (typeof els.tokenDialog.showModal === "function") {
      els.tokenDialog.showModal();
    } else {
      const token = window.prompt("Owner token", getApiToken());
      if (token !== null) setApiToken(token.trim());
    }
  }

  async function handleModelsFormChange(event) {
    const id = event.target?.id || '';
    if (!['cfg-llm_backend', 'cfg-llm_base_url', 'cfg-llm_api_key', 'clear-llm_api_key'].includes(id)) return;
    if (id === 'cfg-llm_backend') modelBackendFields?.update();
    const picker = settingsModelPicker();
    picker?.invalidate({clear: id === 'cfg-llm_backend' || id === 'cfg-llm_base_url'});
    picker?.refresh();
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function escapeAttr(value) {
    return escapeHtml(value);
  }

  function wireEvents() {
    for (const item of document.querySelectorAll(".nav-item")) {
      item.addEventListener("click", () => openPage(item.dataset.page));
    }
    for (const item of document.querySelectorAll("[data-action='open-page']")) {
      item.addEventListener("click", () => {
        openPage(item.dataset.page);
        if (item.dataset.settingsSection) openSettingsSection(item.dataset.settingsSection);
      });
    }
    els.saveBtn.addEventListener("click", () => saveConfig().catch((err) => showToast(err.message, "error")));
    els.refreshAllBtn.addEventListener("click", () => loadAll().then(() => showToast("Refreshed.")).catch((err) => showToast(err.message, "error")));
    els.tokenBtn.addEventListener("click", openTokenDialog);
    els.saveTokenBtn.addEventListener("click", () => {
      setApiToken(els.apiTokenInput.value.trim());
      // Re-run loadAll so the admin page populates with the new token
      // without requiring a manual refresh.
      loadAll().catch((err) => {
        setStatus("Error", "error");
        showToast(err.message || String(err), "error");
      });
    });
    document.getElementById("accessForm").addEventListener("click", (event) => {
      if (event.target?.id === "rotateOwnerTokenBtn") {
        rotateOwnerToken().catch((err) => showToast(err.message || String(err), "error"));
      }
    });
    document.getElementById("modelsForm").addEventListener("input", (event) => {
      if (['cfg-llm_base_url', 'cfg-llm_api_key'].includes(event.target?.id)) {
        settingsModelPicker()?.invalidate({clear: event.target.id === 'cfg-llm_base_url'});
      }
    });
    document.getElementById("modelsForm").addEventListener("change", (event) => {
      handleModelsFormChange(event).catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("testLlmBtn").addEventListener("click", () => testLlm());
    document.getElementById("overviewTestLlmBtn").addEventListener("click", () => testLlm(true));
    document.getElementById("testTelegramBtn").addEventListener("click", testTelegram);
    document.getElementById("ownerOnlyToggle")?.addEventListener("change", (event) => {
      toggleOwnerOnly(!!event.target.checked).catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("linkThisBrowserBtn")?.addEventListener("click", () => {
      const id = ensureBrowserChatId();
      addOwnerAccount(`web:${id}`).catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("refreshOwnerAccountsBtn")?.addEventListener("click", () => {
      loadOwnerAccounts().then(() => showToast("Refreshed owner accounts.")).catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("clearUnknownAccountsBtn")?.addEventListener("click", () => {
      clearUnknownAccounts().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("ownerAccountsList")?.addEventListener("click", (event) => {
      const btn = event.target.closest("[data-owner-unlink]");
      if (!btn) return;
      unlinkOwnerAccount(btn.dataset.ownerUnlink).catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("unknownAccountsList")?.addEventListener("click", (event) => {
      const btn = event.target.closest("[data-owner-claim]");
      if (!btn) return;
      addOwnerAccount(btn.dataset.ownerClaim).catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("refreshPersonaBtn").addEventListener("click", async () => {
      await loadPersonaState();
      renderPersonaAdminPage();
      renderOverviewPersona();
      showToast("Persona refreshed.");
    });
    document.getElementById("refreshToolsBtn").addEventListener("click", () => {
      state.toolsLoaded = false;
      loadTools().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("toolSearch").addEventListener("input", renderToolInventory);
    document.getElementById("toolCategoryFilter").addEventListener("change", renderToolInventory);
    document.getElementById("refreshSkillsBtn").addEventListener("click", () => {
      state.skillsLoaded = false;
      loadSkills().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("importSkillBtn").addEventListener("click", () => {
      importSkill().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("skillsList").addEventListener("click", (event) => {
      const target = event.target.closest("[data-skill-action]");
      if (!target) return;
      mutateSkill(target.dataset.skillId, target.dataset.skillAction)
        .catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("refreshLifeBtn").addEventListener("click", () => {
      state.lifeLoaded = false;
      loadLife().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("saveConstitutionBtn").addEventListener("click", async () => {
      const textarea = document.getElementById("constitutionText");
      if (!textarea) return;
      const res = await authedFetch("/admin/identity/constitution", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ constitution: textarea.value, user_id: browserChatId() }),
      });
      if (res && res.ok) {
        const saved = await readJsonResponse(res);
        const decided = (saved.decision && saved.decision.decided) || "";
        showToast(decided === "declined" ? "Letter saved. The character declined to read it for now." :
                  decided === "read" ? "Letter saved. The character read it." : "Letter saved.", "ok");
        await loadConstitution();
      } else {
        showToast("Failed to save letter", "error");
      }
    });
    document.getElementById("ingestLifeTextBtn").addEventListener("click", () => {
      ingestLifeText().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("ingestLifeFileBtn").addEventListener("click", () => {
      const uploadInput = document.getElementById("lifeUploadFile");
      const hasFile = uploadInput?.files?.length > 0;
      const hasPath = document.getElementById("lifeFilePath").value.trim().length > 0;
      if (!hasFile && !hasPath) {
        uploadInput?.click();
        return;
      }
      ingestLifeFile().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("testStorageBtn").addEventListener("click", () => runJsonAction("maintenanceOutput", async () => {
      const payload = collectConfigPayload();
      const res = await authedFetch("/admin/test/storage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data_dir: payload.data_dir, tools_workspace: payload.tools_workspace, create_missing: true }),
      });
      return await readJsonResponse(res);
    }));
    document.getElementById("diagnosticsBtn").addEventListener("click", () => runJsonAction("maintenanceOutput", async () => {
      const res = await authedFetch("/admin/diagnostics");
      return await readJsonResponse(res);
    }));
    document.getElementById("reloadRuntimeBtn").addEventListener("click", () => {
      reloadRuntime().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("restartRuntimeBtn").addEventListener("click", () => {
      restartRuntime().catch((err) => showToast(err.message || String(err), "error"));
    });
    document.getElementById("exportConfigBtn").addEventListener("click", () => runJsonAction("maintenanceOutput", async () => {
      const res = await authedFetch("/admin/export/config");
      return await readJsonResponse(res);
    }));
    document.getElementById("backupBtn").addEventListener("click", () => runJsonAction("maintenanceOutput", async () => {
      const res = await authedFetch("/admin/backup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_data: true }),
      });
      return await readJsonResponse(res);
    }));
    document.getElementById("listBackupsBtn").addEventListener("click", () => runJsonAction("maintenanceOutput", async () => {
      const res = await authedFetch("/admin/backups");
      return await readJsonResponse(res);
    }));
    document.getElementById("deleteBackupBtn").addEventListener("click", () => {
      deleteBackup().catch((err) => showToast(err.message || String(err), "error"));
    });
  }

  wireEvents();
  window.addEventListener("hashchange", openPageFromHash);
  openPageFromHash();

  function reloadFromServer() {
    return loadAll().catch((err) => {
      setStatus("Error", "error");
      showToast(err.message || String(err), "error");
    });
  }

  // Distinct from refreshStatusOnly() above: best-effort (never throws)
  // and skips the persona reload. Declaring a second refreshStatusOnly
  // here was a module-scope SyntaxError that killed the whole settings
  // workspace in v0.30.9.
  async function refreshStatusBestEffort() {
    try {
      const res = await authedFetch("/admin/status");
      if (!res.ok) return;
      state.status = await readJsonResponse(res);
      renderOverview();
    } catch (_) { /* best-effort */ }
  }

  // Refresh state when the page is restored from bfcache (e.g., user
  // hit "back" after completing the wizard at /). Without this, the
  // settings page can render stale state.setup.completed=false and
  // keep the setup banner visible even though setup is done.
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) reloadFromServer();
  });

  // Refresh just the status payload when the tab regains focus, so the
  // setup banner reflects whether the wizard was completed in another
  // tab. Cheap enough not to spam the server, since /admin/status only
  // reads admin_state.json + summary fields.
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") refreshStatusBestEffort();
  });

  reloadFromServer();
