import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const readAsset = name => readFileSync(new URL('../interface/static/' + name, import.meta.url), 'utf8');
const context = vm.createContext({});
vm.runInContext(readAsset('lib/llm-backend-fields.js').replace(/^export /gm, ''), context);

function field(value = '') {
  const card = {hidden: false};
  return {value, checked: false, disabled: false, closest: () => card};
}

function setupBackend(backendName, baseUrlValue) {
  const fields = {
    backend: field(backendName), baseUrl: field(baseUrlValue),
    apiKey: field(), clearApiKey: field(),
  };
  const controller = context.attachBackendFields(fields);
  return {...fields, select(name) { fields.backend.value = name; controller.update(); }};
}

function setupAdmin() {
  const elements = new Map();
  const document = {
    getElementById: id => elements.get(id) || null,
    querySelector: selector => elements.get(selector.match(/="([^"]+)"/)?.[1]) || null,
  };
  const admin = vm.createContext({
    document, CSS: {escape: value => value},
    createSurfaceState: value => value,
    healthLabel: () => '', backendLabel: () => '',
    renderMarkdown: value => String(value ?? ''),
  });
  vm.runInContext(readAsset('lib/http.js').replace(/^export /gm, ''), admin);
  // Load declarations without booting the network-backed page.
  const source = readAsset('admin.js').split('\n  wireEvents();')[0].replace(/^import .*;\n/gm, '');
  vm.runInContext(source, admin);
  return {admin, elements};
}

const scenario = process.argv[2];
if (scenario === 'tool_inventory_error') {
  const {admin} = setupAdmin();
  vm.runInContext(`
    authedFetch = async () => ({
      ok: false, status: 500, text: async () => 'Internal Server Error',
    });
  `, admin);
  await assert.rejects(admin.loadTools(), {message: 'Internal Server Error'});
  vm.runInContext(`
    authedFetch = async () => ({
      ok: false, status: 503,
      text: async () => JSON.stringify({detail: 'No model is selected.'}),
    });
  `, admin);
  await assert.rejects(admin.loadTools(), {message: 'No model is selected.'});
} else if (scenario === 'codex_fields') {
  const app = setupBackend('codex', 'http://localhost:11434/v1');
  for (const input of [app.baseUrl, app.apiKey, app.clearApiKey]) {
    assert.equal(input.disabled, true);
    assert.equal(input.closest('.field-card').hidden, true);
  }
  assert.equal(app.baseUrl.value, '');
  app.select('provider');
  assert.equal(app.baseUrl.value, '');
  assert.equal(app.baseUrl.disabled, false);
  assert.equal(app.apiKey.closest('.field-card').hidden, false);
} else if (scenario === 'backend_defaults_and_drafts') {
  const app = setupBackend('provider', 'https://gateway.example/v1');
  app.apiKey.value = 'unsaved-test-key';
  app.clearApiKey.checked = true;
  app.select('openai_compatible');
  assert.equal(app.baseUrl.value, 'http://localhost:11434/v1');
  assert.equal(app.apiKey.value, '');
  assert.equal(app.clearApiKey.checked, false);
  app.baseUrl.value = 'http://localhost:22444/v1';
  app.select('codex');
  assert.equal(app.baseUrl.value, '');
  assert.equal(app.apiKey.value, '');
  assert.equal(app.clearApiKey.checked, false);
  app.select('openai_compatible');
  assert.equal(app.baseUrl.value, 'http://localhost:22444/v1');
  app.select('provider');
  assert.equal(app.baseUrl.value, 'https://gateway.example/v1');
  assert.equal(app.apiKey.value, 'unsaved-test-key');
  assert.equal(app.clearApiKey.checked, true);
  app.select('auto');
  assert.equal(app.baseUrl.value, '');
} else if (scenario === 'section_help') {
  const {admin, elements} = setupAdmin();
  const form = {closest: () => ({id: 'settings-advanced'})};
  elements.set('characterForm', form);
  vm.runInContext(`
    state.metadata = fieldSections.character.map(([name]) => ({name, session_manager_reload: true}));
    renderConfigForm('characterForm', fieldSections.character);
  `, admin);
  assert.equal(form.innerHTML.match(/Reloads active runtime manager on save\./g).length, 1);
  assert.doesNotMatch(form.innerHTML, /character_independence|coherence/);
  assert.doesNotMatch(form.innerHTML, /<details/);
} else if (scenario === 'advanced_payload') {
  const {admin, elements} = setupAdmin();
  const values = {metabolism_min_elapsed_days: 0.75};
  for (const [name, value] of Object.entries(values)) {
    elements.set(name, {value: String(value), type: typeof value === 'number' ? 'number' : 'select'});
  }
  const payload = admin.collectConfigPayload();
  for (const [name, value] of Object.entries(values)) assert.equal(payload[name], value);
  assert.equal('learning_budget_kind' in payload, false);
  assert.equal('learning_max_questions_per_day' in payload, false);
  assert.equal('learning_max_seconds_per_day' in payload, false);
} else if (scenario === 'llm_timeout') {
  const {admin, elements} = setupAdmin();
  assert.equal(vm.runInContext('fieldSections.models.some(([name]) => name === "llm_request_timeout_seconds")', admin), true);
  elements.set('llm_request_timeout_seconds', {value: '1200.5', type: 'number'});
  assert.equal(admin.collectConfigPayload().llm_request_timeout_seconds, 1200.5);
  const markup = admin.renderConfigInput('llm_request_timeout_seconds', 'number', 600, {});
  assert.match(markup, /min="1" step="any"/);
  assert.match(markup, /value="600"/);
} else if (scenario === 'thinking_level') {
  const {admin, elements} = setupAdmin();
  // Any other form renders the same fields without wiring up the model picker.
  const form = {closest: () => null};
  elements.set('characterForm', form);
  vm.runInContext(`
    state.config = {llm_reasoning_effort: 'low'};
    renderConfigForm('characterForm', fieldSections.models);
  `, admin);
  const [, before, listed] = form.innerHTML.match(
    /^([\s\S]*)<select id="cfg-llm_reasoning_effort"[^>]*>([\s\S]*?)<\/select>/);
  assert.equal([...before.matchAll(/id="cfg-([^"]+)"/g)].at(-1)[1], 'llm_model');
  const options = [...listed.matchAll(/<option value="([^"]*)" (selected)?>([^<]*)</g)]
    .map(([, value, selected, label]) => [value, label, !!selected]);
  assert.deepEqual(options, [
    ['lowest', 'Lowest supported (fastest)', false], ['none', 'Off (none)', false],
    ['minimal', 'Minimal', false], ['low', 'Low', true], ['medium', 'Medium', false],
    ['high', 'High', false], ['default', 'Server default', false],
  ]);
  assert.match(form.innerHTML, /How much the model thinks before it answers\./);
  assert.match(form.innerHTML, /count thinking toward max_tokens, Medium and High share the reply/);
  // Lists without names of their own read as before.
  assert.match(admin.renderConfigInput('autonomy_level', 'select', 'off', {}), />high risk</);
  // The chosen level is saved, and the connection test tries it before it is.
  elements.set('llm_reasoning_effort', {value: 'high', type: 'select-one'});
  assert.equal(admin.collectConfigPayload().llm_reasoning_effort, 'high');
  elements.set('testLlmBtn', {});
  elements.set('llmTestOutput', {});
  vm.runInContext(`
    authedFetch = async (url, options) => {
      tested = {url, body: JSON.parse(options.body)};
      return {ok: true, status: 200, text: async () => '{"ok": true}'};
    };
    renderConnectionResult = () => {};
    refreshStatusBestEffort = async () => {};
  `, admin);
  await admin.testLlm();
  assert.equal(admin.tested.url, '/admin/test/llm');
  assert.equal(admin.tested.body.llm_reasoning_effort, 'high');
} else if (scenario === 'speech_to_text') {
  const {admin, elements} = setupAdmin();
  const form = {closest: () => null};
  elements.set('channelsForm', form);
  vm.runInContext(`
    state.config = {stt_base_url: 'https://speech.example/v1', stt_model: 'a-model', stt_api_key: '', stt_language: 'ar'};
    state.metadata = [{name: 'stt_api_key', secret_status: {configured: true}}];
    renderConfigForm('channelsForm', fieldSections.channels);
  `, admin);
  const names = [...form.innerHTML.matchAll(/data-config-field="(stt_[^"]+)"/g)].map(([, name]) => name);
  assert.deepEqual(names, ['stt_base_url', 'stt_model', 'stt_api_key', 'stt_language']);
  assert.match(form.innerHTML, /id="cfg-stt_api_key"[^>]*type="password"[^>]*placeholder="Configured - leave blank to keep"/);
  assert.match(form.innerHTML, /Each recording is sent to this server\./);
  // A save sends all four, and the key with a box of its own that clears it.
  elements.set('stt_api_key', {value: 'a-new-key', checked: true, type: 'password'});
  const payload = admin.collectConfigPayload();
  assert.deepEqual(names.map(name => payload[name]), ['https://speech.example/v1', 'a-model', 'a-new-key', 'ar']);
  assert.equal(payload.clear_stt_api_key, true);
} else if (scenario === 'advanced_deep_link') {
  const {admin, elements} = setupAdmin();
  const advanced = {tagName: 'DETAILS', open: false, parentElement: null};
  const container = {tagName: 'DIV', parentElement: advanced};
  const section = {
    tagName: 'DETAILS', open: false, parentElement: container,
    scrollIntoView() { assert.equal(advanced.open, true); },
  };
  elements.set('settings-runtime', section);
  admin.openSettingsSection('runtime');
  assert.equal(section.open, true);
  assert.equal(advanced.open, true);
} else if (scenario === 'overview_paths') {
  const {admin, elements} = setupAdmin();
  const cards = {};
  elements.set('overviewCards', cards);
  vm.runInContext(`
    state.status = {tools: {workspace: '/a/long/workspace'}, setup: {state_path: '/a/"quoted"/admin_state.json'}};
    renderOverviewPersona = () => {};
    renderPersonaAdminPage = () => {};
    renderWarnings = () => {};
    setStatus = () => {};
    renderOverview();
  `, admin);
  assert.match(cards.innerHTML, /class="metric-foot metric-path" title="\/a\/long\/workspace"/);
  assert.match(cards.innerHTML, /title="\/a\/&quot;quoted&quot;\/admin_state\.json"/);
} else if (scenario === 'observability_labels') {
  const {admin, elements} = setupAdmin();
  const page = {};
  const overview = {};
  elements.set('personaAdminPage', page);
  elements.set('overviewPersona', overview);
  vm.runInContext(`
    state.persona = {sessions: [{persona_view: {
      relationship: {
        strategy: "practical_help", strategy_label: "Practical help",
        strategy_reason: "actionable_request_practical_help",
        strategy_reason_label: "The message asks for practical help",
      },
      perception: {
        target: "assistant", target_label: "OpenRook",
        social_move: "request", social_move_label: "A request",
        intent: "seek_action", intent_label: "Asking for action",
        summary: "Read as a request directed at OpenRook.",
      },
    }}]};
    renderPersonaAdminPage();
    renderOverviewPersona();
  `, admin);
  const primaryCopy = page.innerHTML.replace(/<small class="persona-debug-id">.*?<\/small>/gs, '');
  assert.match(primaryCopy, /Practical help/);
  assert.match(primaryCopy, /Asking for action/);
  assert.match(primaryCopy, /Read as a request directed at OpenRook\./);
  for (const rawId of ['practical_help', 'actionable_request_practical_help', 'seek_action']) {
    assert.ok(page.innerHTML.includes(rawId), rawId + ' remains available for debugging');
    assert.ok(!primaryCopy.includes(rawId), rawId + ' must be secondary');
    assert.ok(!overview.innerHTML.includes(rawId), rawId + ' must stay out of Overview');
  }
  assert.match(overview.innerHTML, /Practical help/);
  assert.match(
    admin.renderDebugId('<img src=x onerror=alert(1)>'),
    /&lt;img src=x onerror=alert\(1\)&gt;/,
  );
} else if (scenario === 'open_question_copy') {
  const {admin, elements} = setupAdmin();
  const list = {};
  elements.set('lifeOpenQuestions', list);
  admin.renderLifeOpenQuestions([], {});
  assert.match(list.innerHTML, /reviews past conversations/);
  assert.doesNotMatch(list.innerHTML, /metabolism tick/);
  const html = readAsset('admin.html');
  assert.match(html, /Questions raised while reviewing past conversations/);
  assert.doesNotMatch(html, /nothing drains|Epistemic gaps/);
} else {
  throw new Error('Unknown scenario: ' + scenario);
}
