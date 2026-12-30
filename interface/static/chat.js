import { readJsonResponse } from "/assets/lib/http.js";
import { createSurfaceState, renderMarkdown } from "/assets/lib/shared.js";
import { AdminOverlayState } from "/assets/admin-overlay.js";
import { WizardState } from "/assets/wizard.js";
import { backendLabel, healthLabel, connectionSummary, renderConnectionResult } from "/assets/lib/llm-status.js";
import { attachModelPicker } from "/assets/lib/llm-model-picker.js";

const messagesEl = document.getElementById('messages');
const inputEl = document.getElementById('msgInput');
const sendBtn = document.getElementById('sendBtn');
const typingRow = document.getElementById('typingRow');
const emptyState = document.getElementById('emptyState');
const settingsOverlay = document.getElementById('settingsOverlay');

const userId = getOrCreateId('openrook_user_id', localStorage);
const chatId = getOrCreateId('openrook_chat_id', sessionStorage);
let sending = false;
let restoringHistory = true;
let wizardReplacing = false; // set by Settings > Create a new character; saving then archives the living one
let historyNeedsAuth = false;
let historyNotice = null;
let ownerAccessNotice = null;
let currentBackend = 'The model';
let agentName = 'OpenRook';
const ChatState = createSurfaceState({ sending: false, messageCount: 0 }, {
  sending(value) {
    sending = value;
    updateSendButtonState();
  },
});

function updateSendButtonState() {
  sendBtn.disabled = sending || restoringHistory || !inputEl.value.trim();
}

function applyAgentName(name) {
  if (!name || !name.trim()) return;
  agentName = name.trim();
  const initial = agentName.charAt(0).toUpperCase();
  document.title = agentName;
  const logo = document.getElementById('headerLogo');
  if (logo) logo.textContent = agentName;
  const emptyTitle = document.getElementById('emptyTitle');
  if (emptyTitle) emptyTitle.textContent = agentName;
  document.getElementById('msgInput').placeholder = 'Message ' + agentName + '...';
  document.querySelectorAll('.agent-av').forEach(el => { el.textContent = initial; });
  document.querySelectorAll('.message-row.assistant .msg-name').forEach(el => { el.textContent = agentName; });
}

// ---- API-bearer token (client-side) --------------------------------------
// Stored only for this browser session. Must match RuntimeConfig.api_key on
// the server when set.
function getApiToken() { return sessionStorage.getItem('openrook_api_token') || ''; }
function setApiToken(tok) {
  if (tok) sessionStorage.setItem('openrook_api_token', tok);
  else sessionStorage.removeItem('openrook_api_token');
}
// Only explicit chat/public routes use the chat token; everything else (settings,
// setup, debug, study, session-management, and internal /v1 routes) requires the
// owner token and never falls back to the chat token.
const CHAT_ROUTES = new Set([
  '/chat',
  '/chat/status',
  '/chat/inbox',
  '/chat/inbox/ack',
  '/session/history',
  '/v1/health',
  '/v1/ready',
  '/v1/chat',
]);
function isOwnerUrl(url) {
  const path = String(url || '').split('?')[0].replace(/\/+$/, '') || '/';
  return !CHAT_ROUTES.has(path);
}
function getOwnerToken() { return sessionStorage.getItem('openrook_owner_token') || ''; }
function setOwnerToken(tok) {
  if (tok) sessionStorage.setItem('openrook_owner_token', tok);
  else sessionStorage.removeItem('openrook_owner_token');
}
function authHeaders(extra, url = '') {
  const h = extra ? Object.assign({}, extra) : {};
  const t = isOwnerUrl(url) ? getOwnerToken() : getApiToken();
  if (t) h['Authorization'] = 'Bearer ' + t;
  return h;
}
async function authedFetch(url, opts) {
  const o = Object.assign({}, opts || {});
  o.headers = authHeaders(o.headers || {}, url);
  let res = await fetch(url, o);
  if (res.status === 401 && isOwnerUrl(url)) {
    const tok = window.prompt('This area needs the owner token (owner_token in runtime_config.yaml).', '');
    if (tok && tok.trim()) {
      setOwnerToken(tok.trim());
      o.headers = authHeaders(opts && opts.headers || {}, url);
      res = await fetch(url, o);
    }
  }
  return res;
}

// Prompt the operator for a bearer token when /chat or another endpoint
// 401s. Only used reactively (not on page load), since the default OpenRook
// posture is open like Ollama/Jupyter — auth is only required when the
// operator deliberately sets `api_key` in runtime_config.yaml.
async function promptForBearerToken(reason) {
  const hint =
    (reason ? reason + '\n\n' : '') +
    'This OpenRook server has `api_key` set in runtime_config.yaml, so this ' +
    'endpoint requires a bearer token. Paste the token from your config ' +
    'here. You can also manage tokens via /admin → API Token.';
  const tok = window.prompt(hint, '');
  if (tok && tok.trim()) {
    setApiToken(tok.trim());
    return true;
  }
  return false;
}

// Auto-resize textarea
inputEl.addEventListener('input', () => {
  updateSendButtonState();
});
inputEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});
updateSendButtonState();
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeSettings(); });
document.addEventListener('click', handleModuleAction);
document.addEventListener('input', e => {
  if (e.target && e.target.id && e.target.id.startsWith('wiz-val-')) wizardUpdateSliderLabels();
  if (e.target && e.target.id === 'wiz-soul-name') {
    const val = gv('wiz-soul-name').trim();
    wizardOwnerTypedName = !!val && val !== 'OpenRook';
  }
  if (e.target?.id?.startsWith('wiz-soul-')) wizardUpdateSoulPreview();
  if (e.target && ['cfg-llm_base_url','cfg-llm_api_key','wiz-llm_base_url','wiz-llm_api_key'].includes(e.target.id)) {
    modelPickerFor(e.target.id.startsWith('wiz-') ? 'wiz' : 'cfg')?.invalidate({clear: e.target.id.endsWith('llm_base_url')});
  }
});
document.addEventListener('change', e => {
  if (e.target && e.target.id === 'wiz-soul-archetype') wizardApplyArchetype(e.target.value);
  if (e.target?.id?.startsWith('wiz-soul-')) wizardUpdateSoulPreview();
  if (e.target && ['cfg-llm_backend','cfg-llm_base_url','cfg-llm_model'].includes(e.target.id)) {
    try { updateSoulDraftAvailability(); } catch (_) {}
  }
  if (e.target && ['cfg-llm_backend','cfg-llm_base_url','cfg-llm_api_key','cfg-clear_llm_api_key','wiz-llm_base_url','wiz-llm_api_key'].includes(e.target.id)) {
    refreshDraftModels(e.target.id.startsWith('wiz-') ? 'wiz' : 'cfg', e.target.id.endsWith('llm_backend') || e.target.id.endsWith('llm_base_url'));
  }
  if (e.target && e.target.id === 'wiz-consent-checkbox') {
    const btn = document.getElementById('wiz-get-started-btn');
    if (btn) btn.disabled = !e.target.checked;
  }
});
async function loadChatStatus() {
  const res = await fetch('/chat/status', {
    headers: userId ? { 'X-OpenRook-User-Id': userId } : {},
  });
  const data = await readJsonResponse(res);
  if (!res.ok) throw new Error(connectionSummary(data));
  if (data.name) applyAgentName(data.name);
  const backendStatus = document.getElementById('chatBackendStatus');
  if (backendStatus) {
    backendStatus.textContent = data.setup_required
      ? 'Setup required'
      : (data.ready ? 'Ready' : 'Not ready — check Settings');
  }
  ownerAccessNotice?.remove();
  ownerAccessNotice = null;
  if (data.owner_only && data.linked === false && data.notice) {
    ownerAccessNotice = addNotice(data.notice, true, 'not_linked');
  }
  if (
    data.setup_required
    && !sessionStorage.getItem('openrook_wizard_dismissed')
    && !wizardOverlay.classList.contains('open')
    && !settingsOverlay.classList.contains('open')
    && (window.location || {}).pathname !== '/admin'
  ) {
    openWizard();
  }
}

settingsOverlay.addEventListener('click', closeSettingsIfBackdrop);
const settingsReady = loadChatStatus().catch(() => {
  const status = document.getElementById('chatBackendStatus');
  if (status) status.textContent = 'Model status unavailable — check Settings';
});
const historyReady = restoreConversation();
// What arrivals.js needs to show a message the character wrote of its own accord.
window.OpenRookChat = { userId, chatId, historyReady, authedFetch, addMessage, addNotice };

function handleModuleAction(event) {
  const preset = event.target.closest('.wizard-preset[data-preset]');
  if (preset) {
    event.preventDefault();
    wizardSelectPreset(preset.dataset.preset);
    return;
  }
  const target = event.target.closest('[data-action]');
  if (!target) return;
  event.preventDefault();
  const action = target.dataset.action;
  const step = target.dataset.step ? Number(target.dataset.step) : null;
  const actions = {
    'open-settings': () => { window.location.href = '/settings'; },
    'close-settings': closeSettings,
    'open-wizard': openWizardFromDrawer,
    'wizard-dismiss': wizardDismiss,
    'wizard-goto': () => wizardGoto(step),
    'wizard-test-llm': wizardTestLLM,
    'wizard-save-llm': wizardSaveLLM,
    'wizard-save-runtime': wizardSaveRuntimeChannels,
    'wizard-save-soul': wizardSaveSoul,
    'wizard-draft-soul': wizardDraftSoul,
    'wizard-add-interest': () => wizardAddRecord('interests'),
    'wizard-add-opinion': () => wizardAddRecord('opinions'),
    'wizard-remove-record': () => wizardRemoveRecord(target),
    'wizard-skip-life': wizardSkipLife,
    'wizard-save-life': wizardSaveLife,
    'wizard-finish': wizardFinish,
    'wizard-copy-token': wizardCopyOwnerToken,
    'test-storage': testStorage,
    'test-llm': testLLM,
    'test-telegram': testTelegram,
    'load-diagnostics': loadDiagnostics,
    'export-config': exportConfig,
    'create-backup': createBackup,
    'save-settings': saveSettings,
    'load-settings': () => loadSettings(),
    'send-message': sendMessage,
    'starter-prompt': () => {
      inputEl.value = target.dataset.prompt;
      updateSendButtonState();
      inputEl.focus();
    },
  };
  const fn = actions[action];
  if (fn) Promise.resolve(fn()).catch(err => setStatus('Error: ' + err.message, true));
}

const EMPTY_REPLY_NOTICES = {
  chosen_silence: '',
  expression_failure: 'No reply could be sent for this turn.',
  backend_failure: 'The language model backend could not be reached.',
};

async function sendMessage() {
  if (!inputEl.value.trim() || sending || restoringHistory) return;
  if (historyNeedsAuth && !await restoreConversation({ authenticate: true })) return;
  const text = inputEl.value.trim();
  if (!text) return;
  inputEl.value = '';
  ChatState.sending = true;

  if (emptyState) emptyState.remove();
  addMessage(text, 'user');
  typingRow.classList.add('visible');
  const typingLabel = document.getElementById('typingLabel');
  typingLabel.textContent = 'Thinking…';
  const slowReplyTimer = setTimeout(() => {
    typingLabel.textContent = 'Still thinking — ' + currentBackend + ' can take a minute or more.';
  }, 8000);
  scrollToBottom();

  try {
    let res = await authedFetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ message: text, user_id: userId, chat_id: chatId }),
    });
    if (res.status === 401) {
      const ok = await promptForBearerToken(
        getApiToken() ? 'The current API token was rejected.' : 'No API token is set for this browser.'
      );
      if (ok) {
        res = await authedFetch('/chat', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ message: text, user_id: userId, chat_id: chatId }),
        });
      }
    }
    const data = await readJsonResponse(res);
    if (!res.ok) {
      typingRow.classList.remove('visible');
      const kind = data && typeof data === 'object' ? data.empty_kind : '';
      if (kind === 'expression_failure') {
        addNotice(EMPTY_REPLY_NOTICES.expression_failure, false, 'expression_failure');
        return;
      }
      if (kind === 'backend_failure') {
        const detail = connectionSummary(data);
        addNotice('Could not get a reply. ' + (detail || EMPTY_REPLY_NOTICES.backend_failure), true, 'backend_failure');
        return;
      }
      if (res.status === 403 && kind === 'not_linked') {
        addNotice(
          (data && typeof data === 'object' && data.detail) || 'This browser is not linked to the owner.',
          true,
          'not_linked'
        );
        return;
      }
      throw new Error(connectionSummary(data));
    }
    typingRow.classList.remove('visible');
    // A chat reply is only the reply. What went on inside is the owner's Study page.
    // Chosen silence shows nothing (no message, no notice, no error).
    if (data.response) {
      addMessage(data.response, 'assistant');
    } else if (data.empty_kind && data.empty_kind !== 'chosen_silence') {
      const notice = EMPTY_REPLY_NOTICES[data.empty_kind] || EMPTY_REPLY_NOTICES.expression_failure;
      addNotice(notice, data.empty_kind === 'backend_failure', data.empty_kind);
    }
  } catch (err) {
    typingRow.classList.remove('visible');
    addNotice('Could not get a reply. ' + err.message, true);
  } finally {
    clearTimeout(slowReplyTimer);
    typingRow.classList.remove('visible');
    ChatState.sending = false;
    inputEl.focus();
  }
}

async function restoreConversation({ authenticate = false } = {}) {
  restoringHistory = true;
  updateSendButtonState();
  try {
    const url = '/session/history?' + new URLSearchParams({user_id: userId, chat_id: chatId});
    let res = await authedFetch(url);
    if (res.status === 401) {
      historyNeedsAuth = true;
      if (authenticate && await promptForBearerToken('Sign in to restore this conversation before sending.')) {
        res = await authedFetch(url);
      }
    }
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(connectionSummary(data));
    historyNeedsAuth = false;
    historyNotice?.remove();
    historyNotice = null;
    for (const item of data.history || []) {
      if (['user', 'assistant'].includes(item.role) && typeof item.content === 'string' && item.content) {
        if (emptyState) emptyState.remove();
        addMessage(item.content, item.role);
      }
    }
    return true;
  } catch (err) {
    historyNotice?.remove();
    historyNotice = addNotice('Could not restore earlier messages. ' + err.message, true);
    return false;
  } finally {
    restoringHistory = false;
    updateSendButtonState();
  }
}

function addMessage(text, role) {
  const row = document.createElement('div');
  row.className = 'message-row ' + role;
  const isUser = role === 'user';
  row.innerHTML =
    '<div class="message-inner">' +
      '<div class="msg-avatar ' + (isUser ? 'user-av' : 'agent-av') + '">' + (isUser ? 'Y' : esc(agentName.charAt(0).toUpperCase())) + '</div>' +
      '<div class="msg-content">' +
        '<div class="msg-header"><span class="msg-name">' + (isUser ? 'You' : esc(agentName)) + '</span></div>' +
        '<div class="msg-body">' + (isUser ? esc(text) : renderMarkdown(text)) + '</div>' +
      '</div>' +
    '</div>';
  row.addEventListener('animationend', () => row.classList.add('is-settled'), { once: true });
  messagesEl.appendChild(row);
  scrollToBottom();
  return row;
}

function scrollToBottom() {
  requestAnimationFrame(() => { messagesEl.scrollTop = messagesEl.scrollHeight; });
}

function addNotice(text, settingsLink = false, emptyKind = '') {
  if (emptyState) emptyState.remove();
  const row = document.createElement('div');
  row.className = 'session-notice';
  row.setAttribute('role', 'status');
  if (emptyKind) row.dataset.emptyKind = emptyKind;
  row.textContent = text;
  if (settingsLink) {
    const link = document.createElement('a');
    link.href = '/settings#settings';
    link.textContent = ' Open Settings';
    row.appendChild(link);
  }
  messagesEl.appendChild(row);
  scrollToBottom();
  return row;
}

// Ending a session is the owner's, in Settings > Testing. A quiet conversation is digested on its own.

function modelPickerFor(prefix) {
  return attachModelPicker(document.getElementById(prefix + '-llm_model'), {
    fetchModels: authedFetch,
    getConfig: () => ({
      llm_backend: prefix === 'wiz' ? (WIZARD_PRESET_CONFIG[wizardPreset]?.backend || '') : gv('cfg-llm_backend'),
      llm_base_url: gv(prefix + '-llm_base_url'),
      llm_api_key: gv(prefix + '-llm_api_key'),
      clear_llm_api_key: prefix === 'wiz' ? !gv('wiz-llm_api_key').trim() : !!document.getElementById('cfg-clear_llm_api_key')?.checked,
    }),
  });
}

function refreshDraftModels(prefix, clear = false) {
  const picker = modelPickerFor(prefix);
  picker?.invalidate({clear});
  return picker?.refresh();
}

// Settings
function openSettings() { AdminOverlayState.open = true; loadSettings().then(() => refreshDraftModels('cfg')).catch(e => setStatus('Failed: ' + e.message, true)); }
function closeSettings() { AdminOverlayState.open = false; }
function closeSettingsIfBackdrop(e) { if (e.target === settingsOverlay) closeSettings(); }

async function loadSettings(options = {}) {
  setStatus('Loading...');
  const res = await authedFetch('/admin/config');
  const data = await readJsonResponse(res);
  if (!res.ok) throw new Error(connectionSummary(data));
  applySettings(data);
  if (options.loadSoul !== false) loadSoul().catch(() => {});
}

async function saveSettings() {
  const p = {
    data_dir: gv('cfg-data_dir'), max_queue_per_user: gi('cfg-max_queue_per_user'), max_active_sessions: gi('cfg-max_active_sessions'),
    session_timeout_seconds: gf('cfg-session_timeout_seconds'), console_enabled: gb('cfg-console_enabled'),
    telegram_allowlist: gv('cfg-telegram_allowlist').split('\n').map(s=>s.trim()).filter(Boolean),
    telegram_poll_timeout: gi('cfg-telegram_poll_timeout'), dedupe_ttl: gf('cfg-dedupe_ttl'),
    llm_backend: gv('cfg-llm_backend'), llm_base_url: gv('cfg-llm_base_url'), llm_model: gv('cfg-llm_model'),
    llm_reasoning_effort: gv('cfg-llm_reasoning_effort'),
    llm_request_timeout_seconds: gf('cfg-llm_request_timeout_seconds'),
    debug_host: gv('cfg-debug_host'), debug_port: gi('cfg-debug_port'),
    cors_origins: lines('cfg-cors_origins'),
    tools_enabled: gb('cfg-tools_enabled'), autonomy_level: gv('cfg-autonomy_level'), tools_workspace: gv('cfg-tools_workspace'), shell_tool_enabled: gb('cfg-shell_tool_enabled'),
    life_enabled: gb('cfg-life_enabled'), life_wake_interval_seconds: gf('cfg-life_wake_minutes') * 60,
    life_calls_per_hour: gi('cfg-life_calls_per_hour'), life_actions_per_wake: gi('cfg-life_actions_per_wake'),
    pending_intake_ttl_turns: gi('cfg-pending_intake_ttl_turns'),
    telegram_token: gv('cfg-telegram_token'), llm_api_key: gv('cfg-llm_api_key'),
    api_key: gv('cfg-api_key'),
    setup_completed: document.getElementById('cfg-setup_completed').checked,
    clear_telegram_token: document.getElementById('cfg-clear_telegram_token').checked,
    clear_llm_api_key: document.getElementById('cfg-clear_llm_api_key').checked,
    clear_api_key: document.getElementById('cfg-clear_api_key').checked,
  };
  try {
    setStatus('Saving...');
    const res = await authedFetch('/admin/config', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(p) });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    // Sync the local copy of the bearer token to whatever the server now
    // expects, so subsequent fetches do not 401 after a key rotation.
    if (p.clear_api_key) setApiToken('');
    else if (p.api_key && p.api_key.trim()) setApiToken(p.api_key.trim());
    applySettings(data);
    setStatus((data.message || 'Saved.') + (data.reloaded_web_manager ? ' Session manager reloaded.' : ''), false, true);
  } catch (err) { setStatus('Error: ' + err.message, true); }
}

function applySettings(payload) {
  const c = payload.config || {};
  currentBackend = backendLabel(c);
  const backendStatus = document.getElementById('chatBackendStatus');
  if (backendStatus) {
    backendStatus.textContent = currentBackend + ' · ' + (c.llm_model || (c.llm_backend === 'codex' ? 'Codex default' : 'No model selected')) + ' · ' + healthLabel(payload.llm_health);
  }
  sv('cfg-data_dir', c.data_dir||'data'); sv('cfg-max_queue_per_user', c.max_queue_per_user??3);
  sv('cfg-max_active_sessions', c.max_active_sessions??10); sv('cfg-session_timeout_seconds', c.session_timeout_seconds??1800);
  sv('cfg-console_enabled', String(c.console_enabled)); sv('cfg-telegram_poll_timeout', c.telegram_poll_timeout??30);
  sv('cfg-dedupe_ttl', c.dedupe_ttl??60); sv('cfg-llm_backend', c.llm_backend||'auto');
  sv('cfg-llm_base_url', c.llm_base_url||'');
  sv('cfg-llm_model', c.llm_model || '');
  sv('cfg-llm_reasoning_effort', c.llm_reasoning_effort || 'lowest');
  sv('cfg-llm_request_timeout_seconds', c.llm_request_timeout_seconds ?? 600);
  sv('cfg-debug_host', c.debug_host||'127.0.0.1'); sv('cfg-debug_port', c.debug_port??8077);
  sv('cfg-cors_origins', (c.cors_origins||[]).join('\n'));
  sv('cfg-tools_enabled', String(!!c.tools_enabled)); sv('cfg-autonomy_level', c.autonomy_level||'assisted'); sv('cfg-tools_workspace', c.tools_workspace||''); sv('cfg-shell_tool_enabled', String(!!c.shell_tool_enabled));
  sv('cfg-life_enabled', String(c.life_enabled !== false)); sv('cfg-life_wake_minutes', Math.round((c.life_wake_interval_seconds ?? 900) / 6) / 10);
  sv('cfg-life_calls_per_hour', c.life_calls_per_hour ?? 30);
  sv('cfg-life_actions_per_wake', c.life_actions_per_wake ?? 3);
  sv('cfg-pending_intake_ttl_turns', c.pending_intake_ttl_turns??3);
  sv('cfg-telegram_allowlist', (c.telegram_allowlist||[]).join('\n'));
  sv('cfg-telegram_token',''); sv('cfg-llm_api_key',''); sv('cfg-api_key','');
  ['cfg-clear_telegram_token','cfg-clear_llm_api_key','cfg-clear_api_key'].forEach(id => document.getElementById(id).checked = false);
  const ss = payload.secret_status || {};
  const meta = {};
  for (const f of payload.field_metadata || []) meta[f.name] = f;
  ['telegram_token','llm_api_key','api_key'].forEach(k => {
    const el = document.getElementById('cfg-status-' + k);
    if (!el) return;
    const detail = meta[k]?.secret_status;
    if (detail) el.textContent = detail.configured ? 'Configured via ' + detail.source + '. Leave blank to keep.' : 'Not configured.';
    else el.textContent = ss[k] ? 'Configured. Leave blank to keep.' : 'Not configured.';
  });
  modelPickerFor('cfg')?.invalidate();
  renderAdminOverview(payload);
  renderAdminWarnings(payload.warnings || []);
  renderSetup(payload.setup || {});
  updateSoulDraftAvailability();
  // Auto-open the first-run wizard when setup is incomplete, the user hasn't
  // dismissed it this session, and the admin drawer isn't already open (the
  // /admin route or a manual "Settings" click means they know where to go).
  const setup = payload.setup || {};
  if (
    setup.required
    && !sessionStorage.getItem('openrook_wizard_dismissed')
    && !wizardOverlay.classList.contains('open')
    && !settingsOverlay.classList.contains('open')
    && (window.location || {}).pathname !== '/admin'
  ) {
    openWizard();
  }
  const notes = (payload.notes||[]).map(n => '<div class="settings-note">' + esc(n) + '</div>').join('');
  setStatusHtml('Config: ' + esc(payload.config_path || 'runtime_config.yaml') + notes);
}

async function testLLM() {
  await runAdminTest('llm', '/admin/test/llm', {
    llm_backend: gv('cfg-llm_backend'), llm_base_url: gv('cfg-llm_base_url'), llm_model: gv('cfg-llm_model'),
    llm_reasoning_effort: gv('cfg-llm_reasoning_effort'),
    llm_request_timeout_seconds: gf('cfg-llm_request_timeout_seconds'),
    llm_api_key: gv('cfg-llm_api_key'),
    clear_llm_api_key: document.getElementById('cfg-clear_llm_api_key').checked,
    live: true,
  });
}

async function testTelegram() {
  await runAdminTest('telegram', '/admin/test/telegram', {
    telegram_token: gv('cfg-telegram_token'),
    clear_telegram_token: document.getElementById('cfg-clear_telegram_token').checked,
    telegram_allowlist: lines('cfg-telegram_allowlist'),
  });
}

async function testStorage() {
  await runAdminTest('storage', '/admin/test/storage', {
    data_dir: gv('cfg-data_dir'),
    tools_workspace: gv('cfg-tools_workspace'),
    create_missing: true,
  });
}

async function loadDiagnostics() {
  await runAdminTest('maintenance', '/admin/diagnostics', null);
}

async function exportConfig() {
  const el = document.getElementById('test-maintenance');
  el.hidden = false;
  el.className = 'admin-test-result';
  el.textContent = 'Exporting config...';
  try {
    const res = await authedFetch('/admin/export/config');
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    downloadJson('openrook-runtime-config-redacted.json', data);
    el.className = 'admin-test-result ok';
    el.textContent = 'Redacted config export prepared. Secrets were not included.';
  } catch (err) {
    el.className = 'admin-test-result error';
    el.textContent = 'Error: ' + err.message;
  }
}

async function createBackup() {
  await runAdminTest('maintenance', '/admin/backup', { include_data: true });
}

function parseLines(text) {
  return (text || '').split(/\r?\n/).map(s => s.trim()).filter(Boolean);
}

function readSoulWeights(key) {
  const rows = document.querySelectorAll('#soul-' + key + '-rows .soul-weight-row');
  const out = {};
  rows.forEach(row => {
    const name = row.querySelector('input[type="text"]').value.trim();
    if (!name) return;
    const weight = Number(row.querySelector('input[type="range"]').value) / 100;
    out[name] = Math.round(weight * 100) / 100;
  });
  return out;
}

function clearSoulWeights(key) {
  document.getElementById('soul-' + key + '-rows').innerHTML = '';
}

function addSoulWeightRow(key, name, value) {
  const container = document.getElementById('soul-' + key + '-rows');
  const row = document.createElement('div');
  row.className = 'soul-weight-row';
  const safeName = (name || '').replace(/"/g, '&quot;');
  const pct = Math.round(((value ?? 0.5) * 100));
  row.innerHTML = '' +
    '<input type="text" placeholder="name" value="' + safeName + '" maxlength="64">' +
    '<input type="range" min="0" max="100" step="5" value="' + pct + '">' +
    '<div class="soul-weight-val">' + (pct / 100).toFixed(2) + '</div>' +
    '<button type="button" title="remove">×</button>';
  const [, range, valEl, removeBtn] = row.querySelectorAll('input, div.soul-weight-val, button');
  range.addEventListener('input', () => {
    valEl.textContent = (Number(range.value) / 100).toFixed(2);
  });
  removeBtn.addEventListener('click', () => row.remove());
  container.appendChild(row);
}

function populateSoulWeights(key, obj) {
  clearSoulWeights(key);
  const entries = Object.entries(obj || {});
  if (entries.length === 0) return;
  entries.forEach(([k, v]) => addSoulWeightRow(key, k, Number(v)));
}

async function loadSoul() {
  const el = document.getElementById('test-soul');
  if (el) { el.hidden = false; el.className = 'admin-test-result'; el.textContent = 'Loading identity...'; }
  try {
    const res = await authedFetch('/admin/soul');
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(connectionSummary(data));
    applySoulToForm(data.soul || {});
    if ((data.soul || {}).name) applyAgentName(data.soul.name);
    if (el) { el.hidden = true; el.textContent = ''; }
    updateSoulDraftAvailability();
  } catch (err) {
    if (el) {
      el.hidden = false;
      el.className = 'admin-test-result error';
      el.textContent = 'Could not load soul: ' + err.message;
    }
  }
}

function applySoulToForm(s) {
  const el = document.getElementById('soul-text');
  if (el) el.value = soulToText(s);
}

function soulToText(s) {
  const lines = [];
  lines.push('Name: ' + (s.name || ''));
  if (s.identity) lines.push('', s.identity);
  if (s.voice) lines.push('', 'Core tone: ' + s.voice);
  if (s.relational_stance) lines.push('', 'Relational stance: ' + s.relational_stance);
  if (s.growth_policy) lines.push('', 'Growth policy: ' + s.growth_policy);
  if (s.likes && s.likes.length) lines.push('', 'Likes: ' + s.likes.join(', '));
  if (s.dislikes && s.dislikes.length) lines.push('', 'Dislikes: ' + s.dislikes.join(', '));
  if (s.boundaries && s.boundaries.length) lines.push('', 'Boundaries: ' + s.boundaries.join(' '));
  return lines.join('\n').trim();
}

async function importSoulText(raw) {
  const res = await authedFetch('/admin/soul/import', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ raw }),
  });
  const data = await readJsonResponse(res);
  if (!res.ok) {
    throw new Error(typeof (data && data.detail) === 'string' ? data.detail : JSON.stringify(data && data.detail) || 'HTTP ' + res.status);
  }
  return data.draft || {};
}

function updateSoulDraftAvailability() {
  const btn = document.querySelector('.soul-draft-actions button');
  const hint = document.getElementById('soul-draft-hint');
  if (!btn || !hint) return;
  const backend = gv('cfg-llm_backend');
  const hasConfig = !!(gv('cfg-llm_base_url') && gv('cfg-llm_model')) ||
    backend === 'codex';
  btn.disabled = !hasConfig;
  if (hasConfig) {
    hint.textContent = 'Uses your current LLM backend (' + (backend || 'auto') + '). Review the draft before saving.';
  } else {
    hint.textContent = 'Configure the LLM section above (backend, base URL, model) to enable this.';
  }
}

async function runAdminTest(name, path, payload) {
  const el = document.getElementById('test-' + name);
  el.hidden = false;
  el.className = 'admin-test-result';
  el.textContent = 'Testing...';
  try {
    const opts = payload === null
      ? {}
      : { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload) };
    const res = await authedFetch(path, opts);
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    el.className = 'admin-test-result ' + (data.ok ? 'ok' : 'error');
    el.textContent = formatTestResult(data);
  } catch (err) {
    el.className = 'admin-test-result error';
    el.textContent = 'Error: ' + err.message;
  }
}

function formatTestResult(data) {
  const warnings = (data.warnings || []).map(w => w.severity.toUpperCase() + ': ' + w.message).join('\n');
  if (data.checked === 'storage') {
    const checks = (data.checks || []).map(c => c.name + ': ' + (c.ok ? 'ok' : 'failed') + ' · ' + c.path).join('\n');
    return (data.ok ? 'Storage ok' : 'Storage has issues') + (checks ? '\n' + checks : '') + (warnings ? '\n' + warnings : '');
  }
  if (data.checked === 'llm') {
    return connectionSummary(data);
  }
  if (data.checked === 'telegram') {
    return (data.ok ? 'Telegram config ok' : 'Telegram config has issues') + '\nAllowlist entries: ' + (data.allowlist_count || 0) + (warnings ? '\n' + warnings : '');
  }
  if (data.server && data.storage) {
    const storage = data.storage.data_dir;
    return 'Diagnostics ok'
      + '\nUptime: ' + Math.round(data.server.uptime_seconds || 0) + 's'
      + '\nPython: ' + data.server.python
      + '\nActive sessions: ' + data.runtime.active_sessions + '/' + data.runtime.max_active_sessions
      + '\nData dir: ' + storage.path + ' · ' + (storage.exists ? 'exists' : 'missing') + ' · files: ' + storage.file_count
      + (warnings ? '\n' + warnings : '');
  }
  if (data.path && data.size_bytes !== undefined) {
    return 'Backup created'
      + '\nPath: ' + data.path
      + '\nSize: ' + data.size_bytes + ' bytes'
      + '\nFiles: ' + data.file_count
      + '\nRedacted config: ' + (data.redacted_config ? 'yes' : 'no');
  }
  if (data.action === 'session_reset') {
    return 'Session reset'
      + '\nSession: ' + data.session_key
      + '\nStatus: ' + data.status;
  }
  if (data.action === 'user_delete') {
    return 'User data deleted'
      + '\nUser: ' + data.rel_key
      + '\nSessions evicted: ' + (data.sessions_evicted || []).length
      + '\nSession files removed: ' + data.session_files_removed
      + '\nShared self-model preserved: ' + (data.shared_self_model_db_preserved ? 'yes' : 'no');
  }
  return JSON.stringify(data, null, 2);
}

function renderAdminOverview(payload) {
  const c = payload.config || {};
  const warnings = payload.warnings || [];
  document.getElementById('adminBackend').textContent = c.llm_backend || 'auto';
  document.getElementById('adminAuth').textContent = (payload.secret_status || {}).api_key ? 'protected' : 'open';
  document.getElementById('adminTelegram').textContent = (payload.secret_status || {}).telegram_token ? 'configured' : 'off';
  document.getElementById('adminTools').textContent = c.tools_enabled ? ((c.shell_tool_enabled ? 'shell enabled' : 'enabled') + ' / ' + (c.autonomy_level || 'assisted')) : 'skill registry only';
  document.getElementById('adminOverview').title = warnings.length ? warnings.length + ' warning(s)' : 'No warnings';
}

function renderAdminWarnings(warnings) {
  const el = document.getElementById('adminWarnings');
  if (!warnings.length) {
    el.innerHTML = '<div class="admin-warning is-hidden"></div>';
    return;
  }
  el.innerHTML = warnings.map(w => '<div class="admin-warning ' + (w.severity === 'error' ? 'error' : '') + '">' + esc(w.message) + '<div class="code">' + esc(w.code) + '</div></div>').join('');
}

const SETUP_REASON_LABELS = {
  missing_config: 'Save your runtime config',
  default_or_minimal_config: 'Configure an LLM backend',
  default_soul: 'Set your agent’s identity',
  setup_not_completed: 'Mark setup complete when done',
};

function renderSetup(setup) {
  document.getElementById('cfg-setup_completed').checked = !!setup.completed;
  const reasons = (setup.reasons || []).map(code => SETUP_REASON_LABELS[code] || code);
  const el = document.getElementById('setupSummary');
  if (setup.completed) {
    el.textContent = 'Setup complete.';
    return;
  }
  if (reasons.length === 0) {
    el.textContent = 'Setup pending.';
    return;
  }
  el.innerHTML = 'Setup pending:<ul class="setup-reasons">' +
    reasons.map(r => '<li>' + esc(r) + '</li>').join('') +
    '</ul>';
}

// ---- Setup wizard --------------------------------------------------------
const wizardOverlay = document.getElementById('wizardOverlay');
const WIZARD_PRESET_CONFIG = {
  local:       { backend: 'openai_compatible', base_url: 'http://localhost:11434/v1',    label: 'Ollama / LM Studio',         key_label: 'API Key (usually blank for local)', key_placeholder: 'Often blank' },
  vllm:        { backend: 'openai_compatible', base_url: 'http://localhost:8002/v1',     label: 'vLLM',                  key_label: 'API Key (usually blank for vLLM)',   key_placeholder: 'Often blank' },
  hosted:      { backend: 'openai_compatible', base_url: 'https://api.openai.com/v1',    label: 'Hosted OpenAI-compatible gateway', key_label: 'API Key (blank if gateway needs none)', key_placeholder: 'Optional' },
  openrouter:  { backend: 'provider',          base_url: 'https://openrouter.ai/api/v1', label: 'OpenRouter',                 key_label: 'OpenRouter API Key (required)',     key_placeholder: 'sk-or-v1-...' },
  codex:       { backend: 'codex',             base_url: '',                             label: 'Codex CLI',          key_label: '',                                   key_placeholder: '', hide_base_url: true, hide_api_key: true },
};
let wizardStep = 1;
let wizardPreset = null;
let wizardSoulDraft = null;
let wizardActiveSoul = null;
let wizardConfigSnapshot = null;
let wizardLifeStatus = 'skipped';
let wizardFinished = false;
let wizardGeneratedOwnerToken = '';
let wizardSoulPresets = [];
let wizardPresetsLoad = null;
let wizardDraftActive = false;
let wizardDraftedName = null;
let wizardAutoSoulName = 'OpenRook';
let wizardOwnerTypedName = false;
const WIZARD_DRAFT_ARCHETYPE = '__draft__';
const WIZARD_DRAFT_LABEL = 'Drafted from description';
const WIZARD_SOUL_GROUPS = [
  ['core_values', 'Values'],
  ['initial_traits', 'Traits'],
  ['dispositions', 'Temperament'],
  ['drives', 'Drives'],
];
const WIZARD_SOUL_FIELDS = ['identity', 'voice', 'relational_stance', 'likes', 'dislikes', 'boundaries', 'growth_policy', 'meanings'];
// Starting interests and opinions: [field in the identity file, row heading, [key, label, kind]...].
// kind: line (one line), lines (one entry per line), unit (0 to 1).
const WIZARD_SOUL_RECORDS = {
  interests: ['Interest', [['topic', 'Topic', 'line'], ['why', 'Why it matters', 'line'],
    ['questions', 'Open questions, one per line', 'lines'], ['weight', 'How much it matters', 'unit']]],
  opinions: ['Opinion', [['view', 'View', 'line'], ['reasons', 'Reasons, one per line', 'lines'],
    ['confidence', 'How sure', 'unit']]],
};
const WIZARD_ROLE_LABELS = {
  built_in: ['used by name', 'The decision uses this setting by name in its own arithmetic. What the reading says a request does to it counts only beyond what that already prices.'],
  reading: ['through the reading', 'The reading of each request estimates how it touches this setting, and the decision weighs that by its strength.'],
};

function setWizardOpen(open) {
  WizardState.open = open;
  if (open) {
    const focusTarget = wizardOverlay.querySelector('button, textarea, input, select');
    if (focusTarget) focusTarget.focus();
    settingsOverlay.inert = true;
    settingsOverlay.setAttribute('aria-hidden', 'true');
  } else {
    settingsOverlay.inert = false;
    settingsOverlay.removeAttribute('aria-hidden');
  }
}

function openWizard() {
  closeSettings();
  wizardStep = 1;
  wizardPreset = null;
  wizardSoulDraft = null;
  wizardActiveSoul = null;
  wizardDraftActive = false;
  wizardDraftedName = null;
  wizardAutoSoulName = 'OpenRook';
  wizardOwnerTypedName = false;
  wizardLifeStatus = 'skipped';
  wizardFinished = false;
  wizardGeneratedOwnerToken = '';
  const tokenBox = document.getElementById('wiz-owner-token-box');
  if (tokenBox) tokenBox.hidden = true;
  const tokenCode = document.getElementById('wiz-owner-token');
  if (tokenCode) tokenCode.textContent = '';
  const backBtn6 = document.getElementById('wiz-back-6');
  if (backBtn6) backBtn6.hidden = false;
  // Reset form state so reopening feels fresh, but keep captured config snapshot.
  document.querySelectorAll('.wizard-preset').forEach(el => el.classList.remove('selected'));
  document.getElementById('wizLLMFields').hidden = true;
  [
    'wiz-llm_base_url','wiz-llm_model','wiz-llm_api_key',
    'wiz-api_key','wiz-telegram_token','wiz-telegram_allowlist','wiz-tools_workspace',
    'wiz-soul-description','wiz-life-title','wiz-life-participants','wiz-life-text','wiz-life-upload'
  ].forEach(id => { const e = document.getElementById(id); if (e) e.value = ''; });
  const draftNote = document.getElementById('wiz-soul-draft-note');
  if (draftNote) draftNote.textContent = '';
  sv('wiz-console_enabled', 'true');
  sv('wiz-telegram_poll_timeout', '30');
  sv('wiz-dedupe_ttl', '60');
  sv('wiz-tools_enabled', 'true');
  sv('wiz-autonomy_level', 'assisted');
  sv('wiz-shell_tool_enabled', 'false');
  const soulName = document.getElementById('wiz-soul-name');
  if (soulName) soulName.value = 'OpenRook';
  const lifeTitle = document.getElementById('wiz-life-title');
  if (lifeTitle) lifeTitle.value = 'Initial formative context';
  if (wizardSoulPresets.length) {
    wizardRenderArchetypeOptions();
    wizardApplyArchetype('steady');
  } else {
    wizardLoadPresets();
  }
  ['wiz-llm-result','wiz-runtime-result','wiz-soul-result','wiz-life-result'].forEach(id => { const e = document.getElementById(id); if (e) { e.hidden = true; e.textContent = ''; } });
  const warnBox = document.getElementById('wizNewCharacterWarning');
  if (warnBox) warnBox.hidden = !wizardReplacing;
  wizardGoto(1);
  setWizardOpen(true);
}

async function openWizardFromDrawer() {
  try {
    const res = await authedFetch('/admin/character');
    const data = await readJsonResponse(res);
    if (!res.ok) {
      setStatus('Could not open setup wizard: ' + ((data && data.detail) || ('HTTP ' + res.status)), true);
      return;
    }
    if (data && data.lived) {
      const warning = data.warning || newCharacterWarning();
      if (!window.confirm(warning + '\n\nContinue to setup?')) return;
      await startNewCharacter();
      return;
    }
    wizardReplacing = false;
    openWizard();
  } catch (err) {
    setStatus('Could not open setup wizard: ' + err.message, true);
  }
}

function wizardDismiss() {
  wizardReplacing = false;
  const warnBox = document.getElementById('wizNewCharacterWarning');
  if (warnBox) warnBox.hidden = true;
  sessionStorage.setItem('openrook_wizard_dismissed', '1');
  setWizardOpen(false);
}

function wizardGoto(n) {
  wizardStep = n;
  WizardState.step = n;
  if (n === 4) wizardLoadPresets();
  if (n === 6) wizardRenderSummary();
}

function wizardSelectPreset(preset) {
  wizardPreset = preset;
  WizardState.preset = preset;
  const cfg = WIZARD_PRESET_CONFIG[preset];
  const fields = document.getElementById('wizLLMFields');
  const testBtn = document.getElementById('wiz-test-llm-btn');
  if (!cfg) {
    fields.hidden = true;
    if (testBtn) testBtn.hidden = true;
    return;
  }
  fields.hidden = false;
  if (testBtn) testBtn.hidden = false;
  const baseInput = document.getElementById('wiz-llm_base_url');
  const keyInput = document.getElementById('wiz-llm_api_key');
  const modelInput = document.getElementById('wiz-llm_model');
  baseInput.closest('div').hidden = !!cfg.hide_base_url;
  keyInput.closest('div').hidden = !!cfg.hide_api_key;
  baseInput.value = cfg.base_url;
  modelInput.value = '';
  keyInput.value = '';
  keyInput.placeholder = cfg.key_placeholder;
  document.getElementById('wiz-llm_api_key_label').textContent = cfg.key_label;
  const picker = modelPickerFor('wiz');
  picker.invalidate({clear: true});
  // Remote providers may need a key before discovery. Local and Codex catalogs
  // can be read immediately; key/URL edits and Refresh models retry discovery.
  if (preset === 'local' || preset === 'vllm' || preset === 'codex') picker.refresh();
}

async function wizardTestLLM() {
  if (!wizardPreset) {
    wizardShowResult('wiz-llm-result', 'error', 'Select a preset first.');
    return;
  }
  const cfg = WIZARD_PRESET_CONFIG[wizardPreset];
  const testButton = document.getElementById('wiz-test-llm-btn');
  if (testButton.disabled) return;
  testButton.disabled = true;
  wizardShowResult('wiz-llm-result', '', 'Testing connection — this can take a minute or more…');
  try {
    const res = await authedFetch('/admin/test/llm', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        llm_backend: cfg.backend,
        llm_base_url: gv('wiz-llm_base_url'),
        llm_model: gv('wiz-llm_model'),
        llm_api_key: gv('wiz-llm_api_key'),
        clear_llm_api_key: false,
        live: true,
      }),
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail) || 'HTTP ' + res.status);
    wizardShowResult('wiz-llm-result', data.ok ? 'ok' : 'error', formatTestResult(data));
    renderConnectionResult(document.getElementById('wiz-llm-result'), data);
  } catch (err) {
    wizardShowResult('wiz-llm-result', 'error', 'Test failed: ' + err.message);
  } finally {
    testButton.disabled = false;
  }
}

function wizardShowResult(id, cls, msg) {
  const el = document.getElementById(id);
  el.hidden = false;
  el.className = 'admin-test-result' + (cls ? ' ' + cls : '');
  el.textContent = msg;
}

async function wizardSaveLLM() {
  if (!wizardPreset) {
    wizardShowResult('wiz-llm-result', 'error', 'Pick a preset first.');
    return;
  }
  wizardShowResult('wiz-llm-result', '', 'Saving configuration...');
  try {
    // Fetch current config so we can merge (POST /admin/config overwrites unspecified fields).
    const cur = await authedFetch('/admin/config');
    const curJson = await readJsonResponse(cur);
    if (!cur.ok) throw new Error(curJson.detail || 'HTTP ' + cur.status);
    wizardConfigSnapshot = curJson.config || {};
    const cfg = WIZARD_PRESET_CONFIG[wizardPreset];
    const apiKey = gv('wiz-llm_api_key').trim();
    const optionalKeyNoKey = ['local', 'vllm', 'hosted', 'codex'].includes(wizardPreset) && !apiKey;
    const clearGenericKey = optionalKeyNoKey;
    const payload = Object.assign({}, wizardConfigSnapshot, {
      llm_backend: cfg.backend,
      llm_base_url: gv('wiz-llm_base_url'),
      llm_model: gv('wiz-llm_model'),
      llm_api_key: apiKey,
      telegram_token: '',
      api_key: '',
      clear_telegram_token: false,
      clear_llm_api_key: clearGenericKey,
      clear_api_key: false,
    });
    const res = await authedFetch('/admin/config', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload),
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    applySettings(data);
    wizardPopulateRuntimeFields(data.config || {});
    wizardShowResult('wiz-llm-result', 'ok', 'Saved. Continuing to runtime...');
    setTimeout(() => wizardGoto(3), 400);
  } catch (err) {
    wizardShowResult('wiz-llm-result', 'error', 'Save failed: ' + err.message);
  }
}

function wizardPopulateRuntimeFields(config) {
  const c = config || {};
  sv('wiz-console_enabled', String(c.console_enabled !== false));
  sv('wiz-telegram_poll_timeout', String(c.telegram_poll_timeout ?? 30));
  sv('wiz-dedupe_ttl', String(c.dedupe_ttl ?? 60));
  sv('wiz-telegram_allowlist', (c.telegram_allowlist || []).join('\n'));
  sv('wiz-tools_enabled', String(c.setup_completed ? !!c.tools_enabled : true));
  sv('wiz-autonomy_level', c.autonomy_level && c.autonomy_level !== 'off' ? c.autonomy_level : (c.setup_completed ? (c.autonomy_level || 'assisted') : 'assisted'));
  sv('wiz-tools_workspace', c.tools_workspace || '');
  sv('wiz-shell_tool_enabled', String(!!c.shell_tool_enabled));
  sv('wiz-api_key', '');
  sv('wiz-telegram_token', '');
}

async function wizardSaveRuntimeChannels() {
  wizardShowResult('wiz-runtime-result', '', 'Saving runtime and channel settings...');
  try {
    const cur = await authedFetch('/admin/config');
    const curJson = await readJsonResponse(cur);
    if (!cur.ok) throw new Error(curJson.detail || 'HTTP ' + cur.status);
    const payload = Object.assign({}, curJson.config || {}, {
      console_enabled: gb('wiz-console_enabled'),
      telegram_token: gv('wiz-telegram_token'),
      telegram_allowlist: lines('wiz-telegram_allowlist'),
      telegram_poll_timeout: gi('wiz-telegram_poll_timeout') || 30,
      dedupe_ttl: gf('wiz-dedupe_ttl') || 60,
      api_key: gv('wiz-api_key'),
      tools_enabled: gb('wiz-tools_enabled'),
      autonomy_level: gv('wiz-autonomy_level') || 'assisted',
      tools_workspace: gv('wiz-tools_workspace'),
      shell_tool_enabled: gb('wiz-shell_tool_enabled'),
      llm_api_key: '',
      clear_telegram_token: false,
      clear_llm_api_key: false,
      clear_api_key: false,
    });
    const res = await authedFetch('/admin/config', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload),
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    applySettings(data);
    wizardShowResult('wiz-runtime-result', 'ok', 'Runtime and channel settings saved.');
    setTimeout(() => wizardGoto(4), 250);
  } catch (err) {
    wizardShowResult('wiz-runtime-result', 'error', 'Save failed: ' + err.message);
  }
}

function wizardRenderArchetypeOptions() {
  const select = document.getElementById('wiz-soul-archetype');
  if (!select) return;
  const draftOption = wizardDraftActive
    ? '<option value="' + WIZARD_DRAFT_ARCHETYPE + '">' + esc(WIZARD_DRAFT_LABEL) + '</option>'
    : '';
  select.innerHTML = draftOption + wizardSoulPresets.map(p =>
    '<option value="' + esc(p.key) + '">' + esc(p.label + ' — ' + p.description) + '</option>').join('');
}

async function wizardLoadPresets() {
  if (wizardSoulPresets.length) return;
  if (!wizardPresetsLoad) {
    wizardPresetsLoad = (async () => {
      try {
        const res = await authedFetch('/admin/soul/presets');
        const data = await readJsonResponse(res);
        if (!res.ok) throw new Error((data && data.detail) || 'HTTP ' + res.status);
        wizardSoulPresets = Array.isArray(data.presets) ? data.presets : [];
        wizardRenderArchetypeOptions();
        if (!wizardDraftActive) {
          wizardApplyArchetype(data.default || (wizardSoulPresets[0] && wizardSoulPresets[0].key) || '');
        }
      } catch (err) {
        wizardShowResult('wiz-soul-result', 'error', 'Could not load character presets: ' + err.message);
      } finally {
        wizardPresetsLoad = null;
      }
    })();
  }
  return wizardPresetsLoad;
}

function wizardCurrentPreset() {
  if (wizardDraftActive) return null;
  const key = gv('wiz-soul-archetype');
  return wizardSoulPresets.find(p => p.key === key) || wizardSoulPresets[0] || null;
}

function wizardShouldFillSoulName() {
  const current = gv('wiz-soul-name').trim();
  if (!current || current === 'OpenRook') return true;
  if (wizardDraftedName && current === wizardDraftedName) return true;
  if (!wizardOwnerTypedName && wizardAutoSoulName && current === wizardAutoSoulName) return true;
  return false;
}

function wizardApplyArchetype(archetype) {
  if (archetype === WIZARD_DRAFT_ARCHETYPE) return;
  wizardDraftActive = false;
  wizardRenderArchetypeOptions();
  const preset = wizardSoulPresets.find(p => p.key === archetype) || wizardSoulPresets[0];
  if (!preset) return;
  const archetypeEl = document.getElementById('wiz-soul-archetype');
  if (archetypeEl) archetypeEl.value = preset.key;
  const desc = document.getElementById('wiz-soul-archetype-desc');
  if (desc) desc.textContent = preset.description || '';
  const noteEl = document.getElementById('wiz-soul-draft-note');
  if (noteEl) noteEl.textContent = '';
  const resultEl = document.getElementById('wiz-soul-result');
  if (resultEl) { resultEl.hidden = true; resultEl.textContent = ''; }
  wizardRenderSoul(preset.soul || {}, preset.settings || {}, { fromDraft: false });
}

function wizardRenderSoul(soul, settings = {}, { fromDraft = false } = {}) {
  const source = soul || {};
  wizardActiveSoul = JSON.parse(JSON.stringify(source));
  if (wizardShouldFillSoulName()) {
    const nextName = source.name || 'OpenRook';
    sv('wiz-soul-name', nextName);
    wizardAutoSoulName = nextName;
    wizardDraftedName = fromDraft && source.name ? source.name : null;
    wizardOwnerTypedName = false;
  } else if (!fromDraft) {
    wizardDraftedName = null;
  }
  sv('wiz-soul-identity', source.identity || '');
  sv('wiz-soul-voice', source.voice || '');
  sv('wiz-soul-stance', source.relational_stance || '');
  const host = document.getElementById('wiz-soul-sliders');
  if (host) {
    host.innerHTML = WIZARD_SOUL_GROUPS.map(([group, heading]) => {
      const entries = Object.entries(source[group] || {});
      let sliders = entries.map(([key, value]) => wizardSliderHtml(group, key, value, (settings[group] || {})[key])).join('');
      if (group === 'dispositions') {
        const selfPresVal = source.self_preservation === undefined ? 0.5 : source.self_preservation;
        const selfPresSetting = ((settings.self_preservation || {}).self_preservation) || ((settings.dispositions || {}).self_preservation);
        sliders += wizardSliderHtml('self_preservation', 'self_preservation', selfPresVal, selfPresSetting);
      }
      if (!sliders) return '';
      return '<div><label>' + esc(heading) + '</label><div class="wizard-slider-grid">' + sliders + '</div></div>';
    }).join('') +
      '<div><label>Spontaneity</label><small>How much chance enters its choices. At 0 the same situation always gives the same choice. At 0.5 about one close call in ten goes the other way and clear choices never do; at 1 about three in ten. Strong feeling raises it.</small><div class="wizard-slider-grid">' +
      wizardSliderHtml('spontaneity', 'spontaneity', source.spontaneity === undefined ? 0.5 : source.spontaneity,
        (settings.spontaneity || {}).spontaneity) + '</div></div>';
  }
  Object.keys(WIZARD_SOUL_RECORDS).forEach(field => wizardRenderRecords(field, source[field] || []));
  wizardUpdateSliderLabels();
}

async function wizardDraftSoul() {
  const description = gv('wiz-soul-description').trim();
  const noteEl = document.getElementById('wiz-soul-draft-note');
  if (description.length < 8) {
    wizardShowResult('wiz-soul-result', 'error', 'Write at least a short sentence describing the character.');
    return;
  }
  const btn = document.getElementById('wiz-draft-soul-btn');
  if (btn) btn.disabled = true;
  if (noteEl) noteEl.textContent = '';
  wizardShowResult('wiz-soul-result', '', 'Drafting personality from description...');
  try {
    const res = await authedFetch('/admin/soul/draft', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({description}),
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error((data && (data.detail || (data.llm_error && data.llm_error.message))) || 'HTTP ' + res.status);
    wizardDraftActive = true;
    wizardRenderArchetypeOptions();
    const archetypeEl = document.getElementById('wiz-soul-archetype');
    if (archetypeEl) archetypeEl.value = WIZARD_DRAFT_ARCHETYPE;
    const desc = document.getElementById('wiz-soul-archetype-desc');
    if (desc) desc.textContent = '';
    wizardRenderSoul(data.draft || {}, data.settings || {}, { fromDraft: true });
    const notes = Array.isArray(data.notes) ? data.notes : [];
    if (noteEl) noteEl.textContent = notes.join(' ');
    wizardShowResult('wiz-soul-result', 'ok', notes.length ? notes.join(' ') : 'Draft ready. Review and edit before saving.');
  } catch (err) {
    wizardShowResult('wiz-soul-result', 'error', 'Draft failed: ' + err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function wizardSliderHtml(group, key, value, setting) {
  const pct = Math.round(Number(value) * 100);
  const role = WIZARD_ROLE_LABELS[(setting || {}).role];
  const meaning = (setting || {}).meaning || '';
  return '<div class="wizard-slider"><div class="wizard-slider-head"><span>' + esc(key.replace(/_/g, ' ')) +
    (role ? ' <span class="wizard-role" title="' + escAttr(role[1]) + '">' + esc(role[0]) + '</span>' : '') +
    '</span><span class="wiz-val-label">' + (pct / 100).toFixed(2) + '</span></div>' +
    (meaning ? '<small class="wizard-meaning">' + esc(meaning) + '</small>' : '') +
    '<input type="range" min="0" max="100" step="5" value="' + pct + '" id="wiz-val-' + escAttr(group) + '-' + escAttr(key) +
    '" data-group="' + escAttr(group) + '" data-key="' + escAttr(key) + '"></div>';
}

// Starting interests and opinions are edited as rows; what the rows hold is what gets saved.
function wizardRenderRecords(field, records) {
  const host = document.getElementById('wiz-soul-' + field);
  if (!host) return;
  const [heading, columns] = WIZARD_SOUL_RECORDS[field];
  host.innerHTML = records.map((record, index) =>
    '<div class="wizard-record" data-record="' + escAttr(field) + '" data-topic="' + escAttr(record.topic || '') + '">' +
    '<div class="wizard-slider-head"><span>' + esc(heading + ' ' + (index + 1)) + '</span>' +
    '<button type="button" class="secondary" data-action="wizard-remove-record">Remove</button></div>' +
    columns.map(([key, label, kind]) => {
      const id = escAttr('wiz-soul-' + field + '-' + index + '-' + key);
      const value = record[key];
      let input;
      if (kind === 'lines') {
        input = '<textarea id="' + id + '" rows="2" data-key="' + escAttr(key) + '" data-kind="lines">' + esc((value || []).join('\n')) + '</textarea>';
      } else if (kind === 'unit') {
        input = '<input id="' + id + '" type="number" min="0" max="1" step="0.05" data-key="' + escAttr(key) + '" data-kind="unit" value="' +
          escAttr(String(value === undefined ? 0.5 : value)) + '">';
      } else {
        input = '<input id="' + id + '" type="text" data-key="' + escAttr(key) + '" data-kind="line" value="' + escAttr(value || '') + '">';
      }
      return '<label for="' + id + '">' + esc(label) + '</label>' + input;
    }).join('') + '</div>').join('');
}

function wizardReadRecords(field) {
  const records = [];
  document.querySelectorAll('#wiz-soul-' + field + ' .wizard-record').forEach(row => {
    // An opinion keeps the topic it is filed under; a new one is filed under its view.
    const record = row.dataset.topic ? {topic: row.dataset.topic} : {};
    row.querySelectorAll('[data-key]').forEach(input => {
      if (input.dataset.kind === 'lines') record[input.dataset.key] = input.value.split('\n').map(v => v.trim()).filter(Boolean);
      else if (input.dataset.kind === 'unit') record[input.dataset.key] = Math.min(1, Math.max(0, Number(input.value) || 0));
      else record[input.dataset.key] = input.value.trim();
    });
    records.push(record);
  });
  return records;
}

function wizardAddRecord(field) {
  wizardRenderRecords(field, wizardReadRecords(field).concat([{}]));
  wizardUpdateSoulPreview();
}

function wizardRemoveRecord(button) {
  const row = button.closest('.wizard-record');
  if (!row) return;
  const field = row.dataset.record;
  row.remove();
  wizardRenderRecords(field, wizardReadRecords(field));
  wizardUpdateSoulPreview();
}

function wizardUpdateSliderLabels() {
  document.querySelectorAll('#wiz-soul-sliders input[type="range"]').forEach(input => {
    const label = input.parentElement && input.parentElement.querySelector('.wiz-val-label');
    if (label) label.textContent = (Number(input.value || 0) / 100).toFixed(2);
  });
  wizardUpdateSoulPreview();
}

function wizardUpdateSoulPreview() {
  const preview = document.getElementById('wiz-soul-preview');
  if (!preview) return;
  try { preview.textContent = JSON.stringify(wizardBuildSoulPayload(), null, 2); }
  catch (err) { preview.textContent = err.message; }
}

function wizardBuildSoulPayload() {
  const name = (document.getElementById('wiz-soul-name')?.value || '').trim();
  if (!name) throw new Error('Choose a name for the agent.');
  const preset = wizardCurrentPreset();
  if (!wizardActiveSoul && !preset) throw new Error('Character presets have not loaded yet.');
  const base = wizardActiveSoul || (preset && preset.soul) || {};
  const payload = {schema_version: 2, character_seed: 0, name};
  WIZARD_SOUL_FIELDS.forEach(field => { if (base[field] !== undefined) payload[field] = base[field]; });
  payload.identity = gv('wiz-soul-identity').trim();
  payload.voice = gv('wiz-soul-voice').trim();
  payload.relational_stance = gv('wiz-soul-stance').trim();
  WIZARD_SOUL_GROUPS.forEach(([group]) => {
    const values = Object.assign({}, base[group] || {});
    document.querySelectorAll('#wiz-soul-sliders input[data-group="' + group + '"]').forEach(input => {
      values[input.dataset.key] = Number(input.value) / 100;
    });
    payload[group] = values;
  });
  const selfPres = document.getElementById('wiz-val-self_preservation-self_preservation');
  payload.self_preservation = selfPres ? Number(selfPres.value) / 100 : (base.self_preservation === undefined ? 0.5 : base.self_preservation);
  const spontaneity = document.getElementById('wiz-val-spontaneity-spontaneity');
  payload.spontaneity = spontaneity ? Number(spontaneity.value) / 100 : (base.spontaneity === undefined ? 0.5 : base.spontaneity);
  // A row without its first field (topic or view) is an empty row, not a record.
  payload.interests = wizardReadRecords('interests').filter(record => record.topic);
  payload.opinions = wizardReadRecords('opinions').filter(record => record.view);
  return payload;
}

async function wizardSaveSoul() {
  try {
    const payload = wizardBuildSoulPayload();
    if (wizardReplacing && !window.confirm(newCharacterWarning())) return;
    wizardShowResult('wiz-soul-result', '', wizardReplacing ? 'Archiving the current character and saving the new one...' : 'Saving identity...');
    const res = await authedFetch(wizardReplacing ? '/admin/character/replace' : '/admin/soul', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(wizardReplacing ? { ...payload, confirmation: 'REPLACE' } : payload),
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error((data && data.detail) || 'HTTP ' + res.status);
    wizardSoulDraft = payload;
    applyAgentName(payload.name);
    const archivedId = data && data.archived_previous && data.archived_previous.id;
    wizardShowResult('wiz-soul-result', 'ok', archivedId
      ? 'New character saved. The previous one is archived as ' + archivedId + ' and can be restored in Settings.'
      : 'Identity saved.');
    wizardReplacing = false;
    setTimeout(() => wizardGoto(5), 250);
  } catch (err) {
    wizardShowResult('wiz-soul-result', 'error', 'Save failed: ' + err.message);
  }
}

function wizardSkipLife() {
  wizardLifeStatus = 'skipped';
  wizardGoto(6);
}

async function wizardSaveLife() {
  const uploadInput = document.getElementById('wiz-life-upload');
  const upload = uploadInput?.files?.[0] || null;
  const text = (document.getElementById('wiz-life-text')?.value || '').trim();
  if (!upload && !text) {
    wizardSkipLife();
    return;
  }
  wizardShowResult('wiz-life-result', '', 'Offering the first document to the character...');
  try {
    const title = (document.getElementById('wiz-life-title')?.value || '').trim() || 'Initial formative context';
    const participants = splitLoose(document.getElementById('wiz-life-participants')?.value || '');
    let res;
    if (upload) {
      const form = new FormData();
      form.append('file', upload);
      form.append('title', title);
      form.append('participants', participants.join(', '));
      res = await authedFetch('/admin/life/experiences/upload', {
        method: 'POST',
        body: form,
      });
    } else {
      res = await authedFetch('/admin/life/experiences/text', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({
          title,
          source_type: 'birth_seed',
          text,
          participants,
        }),
      });
    }
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error((data && data.detail) || 'HTTP ' + res.status);
    if (data && data.generated_owner_token) {
      setOwnerToken(data.generated_owner_token);
      wizardGeneratedOwnerToken = data.generated_owner_token;
    }
    wizardLifeStatus = 'digested';
    if (uploadInput) uploadInput.value = '';
    wizardShowResult('wiz-life-result', 'ok', 'First document offered. The character decides whether to read it; it is kept either way.');
    setTimeout(() => wizardGoto(6), 250);
  } catch (err) {
    wizardShowResult('wiz-life-result', 'error', 'Life History save failed: ' + err.message);
  }
}

function wizardRenderSummary() {
  const el = document.getElementById('wiz-summary');
  const preset = wizardPreset ? WIZARD_PRESET_CONFIG[wizardPreset] : null;
  const llmLine = preset ? preset.label : 'Not configured';
  el.innerHTML =
    '<div>Agent name: <strong>' + esc(agentName) + '</strong></div>' +
    '<div>LLM backend: <strong>' + esc(llmLine) + '</strong></div>' +
    '<div>Console: <strong>' + esc(gv('wiz-console_enabled') === 'true' ? 'Enabled' : 'Disabled') + '</strong></div>' +
    '<div>Telegram: <strong>' + esc(gv('wiz-telegram_token') ? 'Configured' : 'Not configured') + '</strong></div>' +
    '<div>Tools: <strong>' + esc(gv('wiz-tools_enabled') === 'true' ? ('Enabled / ' + (gv('wiz-autonomy_level') || 'assisted')) : 'Disabled') + '</strong></div>' +
    '<div>Shell tool: <strong>' + esc(gv('wiz-shell_tool_enabled') === 'true' ? 'Enabled' : 'Disabled') + '</strong></div>' +
    '<div>Character: <strong>' + esc(wizardDraftActive ? WIZARD_DRAFT_LABEL : ((wizardCurrentPreset() || {}).label || 'Custom')) + '</strong></div>' +
    '<div>First experience: <strong>' + esc(wizardLifeStatus === 'digested' ? 'Offered to the character (it decides whether to read it)' : 'Skipped') + '</strong></div>' +
    (preset && preset.base_url ? '<div>Endpoint: <strong>' + esc(gv('wiz-llm_base_url') || preset.base_url) + '</strong></div>' : '') +
    (preset ? '<div>Model: <strong>' + esc(gv('wiz-llm_model') || (preset.backend === 'codex' ? 'Codex default' : 'Not selected')) + '</strong></div>' : '');
}

async function wizardCopyOwnerToken() {
  const text = (document.getElementById('wiz-owner-token')?.textContent || '').trim();
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    wizardShowResult('wiz-finish-result', 'ok', 'Owner token copied to clipboard.');
  } catch (_) {
    wizardShowResult('wiz-finish-result', '', 'Select and copy the token shown above.');
  }
}

async function wizardFinish() {
  if (wizardFinished) {
    const tokenCode = document.getElementById('wiz-owner-token');
    if (tokenCode) tokenCode.textContent = '';
    const tokenBox = document.getElementById('wiz-owner-token-box');
    if (tokenBox) tokenBox.hidden = true;
    setWizardOpen(false);
    return;
  }
  // Mark setup complete. Merge with current snapshot so we don't reset other fields.
  try {
    const cur = await authedFetch('/admin/config');
    const curJson = await readJsonResponse(cur);
    if (!cur.ok) throw new Error(curJson.detail || 'HTTP ' + cur.status);
    const payload = Object.assign({}, curJson.config || {}, {
      setup_completed: true,
      consent_acknowledged: true,
      telegram_token: '', llm_api_key: '', api_key: '', owner_token: '',
      clear_telegram_token: false, clear_llm_api_key: false,
      clear_api_key: false,
    });
    const res = await authedFetch('/admin/config', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload),
    });
    const data = await readJsonResponse(res);
    if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
    const shownToken = data.generated_owner_token || wizardGeneratedOwnerToken;
    wizardGeneratedOwnerToken = '';
    if (shownToken) {
      setOwnerToken(shownToken);
      wizardFinished = true;
      const code = document.getElementById('wiz-owner-token');
      if (code) code.textContent = shownToken;
      const box = document.getElementById('wiz-owner-token-box');
      if (box) box.hidden = false;
      const backBtn = document.getElementById('wiz-back-6');
      if (backBtn) backBtn.hidden = true;
      wizardShowResult('wiz-finish-result', 'ok', 'Setup complete. Save your owner token above, then press Start chatting.');
      loadChatStatus().catch(() => {});
      return;
    }
    loadChatStatus().catch(() => {});
    setWizardOpen(false);
  } catch (err) {
    // Show the error on the summary step itself so the operator notices
    // it (the wizard does not close), and also fall back to the LLM
    // step's slot for backward-compatible visibility.
    const msg = 'Could not mark setup complete: ' + err.message;
    wizardShowResult('wiz-finish-result', 'error', msg);
    wizardShowResult('wiz-llm-result', 'error', msg);
  }
}

function setStatus(msg, err, ok) { setStatusHtml(esc(msg), err, ok); }
function setStatusHtml(msg, err, ok) {
  AdminOverlayState.statusError = !!err;
  AdminOverlayState.statusOk = !!ok && !err;
  AdminOverlayState.statusHtml = msg;
}
function gv(id) {
  const el = document.getElementById(id);
  if (el && el.type === 'checkbox') return String(!!el.checked);
  return el ? el.value : '';
}
function sv(id, v) {
  const el = document.getElementById(id);
  if (!el) return;
  if (el.type === 'checkbox') {
    el.checked = v === true || v === 'true';
    return;
  }
  el.value = v;
}
function gi(id) { return parseInt(gv(id), 10); }
function gf(id) { return parseFloat(gv(id)); }
function gb(id) {
  const el = document.getElementById(id);
  if (el && el.type === 'checkbox') return !!el.checked;
  return gv(id) === 'true';
}
function lines(id) { return gv(id).split('\n').map(s=>s.trim()).filter(Boolean); }
function splitLoose(value) { return String(value || '').split(/[\n,]/).map(s=>s.trim()).filter(Boolean); }
function esc(s) { const d = document.createElement('div'); d.textContent = s||''; return d.innerHTML; }
function escAttr(s) { return esc(s).replace(/"/g, '&quot;'); }
function trunc(s, n) { return s && s.length > n ? s.substring(0, n) + '...' : (s || ''); }
function downloadJson(filename, data) {
  const blob = new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
function getOrCreateId(key, store) { let v = store.getItem(key); if (!v) { v = crypto.randomUUID ? crypto.randomUUID() : 'id-' + Math.random().toString(36).slice(2); store.setItem(key, v); } return v; }

// Settings > Create a new character opens setup at the identity step with the replacement warning.
function newCharacterWarning() {
  const box = document.getElementById('wizNewCharacterWarning');
  return (box && box.textContent.trim()) || 'This replaces the current character. It is archived first and can be restored.';
}

async function startNewCharacter() {
  wizardReplacing = true;
  window.history.replaceState(null, '', window.location.pathname);
  openWizard();
  wizardGoto(4);
  const box = document.getElementById('wizNewCharacterWarning');
  if (!box) return;
  box.hidden = false;
  try {
    const res = await authedFetch('/admin/character');
    const data = await readJsonResponse(res);
    if (res.ok && data && data.warning) box.textContent = data.warning;
  } catch (_) { /* the written warning stays */ }
}

if (new URLSearchParams((window.location || {}).search || '').get('new_character') === '1') {
  startNewCharacter().catch(err => setStatus('Error: ' + err.message, true));
}
