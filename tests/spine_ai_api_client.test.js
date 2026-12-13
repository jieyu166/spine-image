'use strict';

// spine-ai-report.html 的 api-client（瀏覽器端 Anthropic SDK 呼叫）測試。不連網：SDK 與 client 都是假的。
const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { extractScriptById } = require('./html_script_harness');

const pagePath = path.join(__dirname, '..', 'spine-ai-report.html');
const ctx = { module: { exports: {} } };
vm.createContext(ctx);
vm.runInContext(extractScriptById(pagePath, 'api-client'), ctx);
const A = ctx.module.exports;
const plain = v => JSON.parse(JSON.stringify(v));

const FAKE_KEY = 'sk-ant-api03-FAKEKEYFORTESTS-0123456789abcdef';
const PARAMS = { model: 'claude-opus-5-5', effort: 'high', system: 'sys', content: [{ type: 'text', text: 'hi' }],
  schema: { type: 'object' }, maxTokens: 32000 };

// 假 client：記錄送出的請求，finalMessage 回傳指定訊息（或拋出指定錯誤）
function fakeClient(message, error) {
  const calls = [];
  return {
    calls,
    beta: { messages: { stream(req) {
      calls.push(req);
      return { finalMessage: async () => { if (error) throw error; return message; } };
    } } },
  };
}
const msg = (over = {}) => ({ model: 'claude-opus-5-5', stop_reason: 'end_turn', stop_details: null,
  usage: { input_tokens: 10, output_tokens: 5 }, content: [{ type: 'text', text: '{"ok":true}' }], ...over });

test('SDK_URL 沿用探針釘選的版本', () => {
  assert.equal(A.SDK_URL, 'https://cdn.jsdelivr.net/npm/@anthropic-ai/sdk@1.20.0/+esm');
});

test('createClient 以 dangerouslyAllowBrowser: true 建構（default export）', async () => {
  let seen = null, url = null;
  class Fake { constructor(opts) { seen = opts; } }
  const client = await A.createClient(FAKE_KEY, async u => { url = u; return { default: Fake }; });
  assert.ok(client instanceof Fake);
  assert.equal(url, A.SDK_URL);
  assert.equal(seen.dangerouslyAllowBrowser, true);
  assert.equal(seen.apiKey, FAKE_KEY);
});

test('createClient 也接受具名匯出 Anthropic；空 key 拒絕', async () => {
  let seen = null;
  class Fake { constructor(opts) { seen = opts; } }
  await A.createClient(' ' + FAKE_KEY + ' ', async () => ({ Anthropic: Fake }));
  assert.equal(seen.apiKey, FAKE_KEY);
  await assert.rejects(A.createClient('  ', async () => ({ default: Fake })), e => A.classifyError(e).kind === 'auth');
});

test('createClient：SDK 載入失敗歸為 network，訊息不含 key', async () => {
  const err = await A.createClient(FAKE_KEY, async () => { throw new TypeError('Failed to fetch dynamically imported module'); })
    .then(() => null, e => e);
  assert.ok(err);
  const c = A.classifyError(err, [FAKE_KEY]);
  assert.equal(c.kind, 'network');
  assert.match(c.userMessage, /SDK/);
  assert.ok(!c.userMessage.includes(FAKE_KEY));
});

test('callStage：請求內容符合 run_two_stage.py（betas、fallbacks、output_config、max_tokens）', async () => {
  const client = fakeClient(msg());
  const r = await A.callStage(client, PARAMS);
  assert.deepEqual(plain(r.json), { ok: true });
  assert.deepEqual(plain(r.usage), { input_tokens: 10, output_tokens: 5 });
  assert.equal(r.model, 'claude-opus-5-5');
  assert.equal(typeof r.latencyMs, 'number');
  const req = plain(client.calls[0]);
  assert.deepEqual(req, {
    model: 'claude-opus-5-5', max_tokens: 32000, system: 'sys',
    messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    output_config: { effort: 'high', format: { type: 'json_schema', schema: { type: 'object' } } },
    betas: ['server-side-fallback-2026-07-01'], fallbacks: 'default',
  });
  assert.ok(!('thinking' in req));
});

test('callStage：max_tokens 預設 16000', async () => {
  const client = fakeClient(msg());
  const { maxTokens, ...p } = PARAMS;
  await A.callStage(client, p);
  assert.equal(client.calls[0].max_tokens, 16000);
});

test('callStage：略過 thinking／fallback 區塊，取第一個 text 區塊', async () => {
  const client = fakeClient(msg({ model: 'claude-opus-5', content: [{ type: 'thinking', thinking: '' },
    { type: 'fallback' }, { type: 'text', text: '{"a":1}' }] }));
  const r = await A.callStage(client, PARAMS);
  assert.deepEqual(plain(r.json), { a: 1 });
  assert.equal(r.model, 'claude-opus-5');
});

test('callStage：refusal → 可判為 refusal，帶 stop_details', async () => {
  const sd = { type: 'refusal', category: 'cyber', explanation: 'declined' };
  const err = await A.callStage(fakeClient(msg({ stop_reason: 'refusal', stop_details: sd, content: [] })), PARAMS)
    .then(() => null, e => e);
  assert.ok(err);
  const c = A.classifyError(err);
  assert.equal(c.kind, 'refusal');
  assert.deepEqual(plain(err.stopDetails), sd);
  assert.match(c.userMessage, /cyber/);
});

test('callStage：max_tokens → truncated', async () => {
  const err = await A.callStage(fakeClient(msg({ stop_reason: 'max_tokens', content: [{ type: 'text', text: '{"a":' }] })), PARAMS)
    .then(() => null, e => e);
  assert.equal(A.classifyError(err).kind, 'truncated');
});

test('callStage：文字不是合法 JSON、或沒有 text 區塊 → invalid_json', async () => {
  for (const content of [[{ type: 'text', text: 'not json' }], [{ type: 'thinking', thinking: '' }], []]) {
    const err = await A.callStage(fakeClient(msg({ content })), PARAMS).then(() => null, e => e);
    assert.equal(A.classifyError(err).kind, 'invalid_json');
  }
});

test('callStage：API 錯誤原樣拋出，交給 classifyError', async () => {
  const e = Object.assign(new Error('401 invalid x-api-key'), { status: 401, name: 'AuthenticationError' });
  const err = await A.callStage(fakeClient(null, e), PARAMS).then(() => null, x => x);
  assert.equal(A.classifyError(err).kind, 'auth');
});

test('callStage：SDK 自行解析 structured output 失敗（無 status）→ invalid_json', async () => {
  const err = await A.callStage(fakeClient(null, new Error('Failed to parse structured output: Unexpected end of JSON input')), PARAMS)
    .then(() => null, x => x);
  assert.equal(A.classifyError(err).kind, 'invalid_json');
  const net = await A.callStage(fakeClient(null, new TypeError('Failed to fetch')), PARAMS).then(() => null, x => x);
  assert.equal(A.classifyError(net).kind, 'network');
});

test('classifyError：HTTP 狀態碼', () => {
  assert.equal(A.classifyError({ status: 401 }).kind, 'auth');
  assert.equal(A.classifyError({ status: 403 }).kind, 'auth');
  assert.equal(A.classifyError({ status: 429 }).kind, 'rate');
  assert.equal(A.classifyError({ status: 529 }).kind, 'rate');
  assert.equal(A.classifyError({ status: 400 }).kind, 'other');
  assert.equal(A.classifyError({ status: 500 }).kind, 'other');
});

test('classifyError：串流中的錯誤只有 type（status 200 或未設）', () => {
  assert.equal(A.classifyError({ status: 200, error: { type: 'error', error: { type: 'overloaded_error' } } }).kind, 'rate');
  assert.equal(A.classifyError({ error: { type: 'error', error: { type: 'rate_limit_error' } } }).kind, 'rate');
  assert.equal(A.classifyError({ type: 'authentication_error' }).kind, 'auth');
});

test('classifyError：網路錯誤', () => {
  assert.equal(A.classifyError(new TypeError('Failed to fetch')).kind, 'network');
  assert.equal(A.classifyError('TypeError: Failed to fetch').kind, 'network');
  assert.equal(A.classifyError({ name: 'APIConnectionError', message: 'Connection error.' }).kind, 'network');
  assert.equal(A.classifyError({ name: 'APIConnectionTimeoutError', message: 'Request timed out.' }).kind, 'network');
});

test('classifyError：userMessage 與 detail 不含 key，即使原始訊息帶 key', () => {
  const inputs = [
    { status: 401, message: `invalid key ${FAKE_KEY}` },
    { status: 400, message: `bad ${FAKE_KEY}`, error: { error: { type: 'invalid_request_error', message: `echo ${FAKE_KEY}` } } },
    new Error(`boom ${FAKE_KEY}`),
    `TypeError: Failed to fetch ${FAKE_KEY}`,
    { status: 500, message: 'x', error: { error: { message: 'key=custom-secret-value' } } },
  ];
  for (const e of inputs) {
    const c = A.classifyError(e, [FAKE_KEY, 'custom-secret-value']);
    assert.equal(typeof c.userMessage, 'string');
    assert.ok(c.userMessage.length > 0);
    for (const s of [c.userMessage, c.detail || '']) {
      assert.ok(!s.includes(FAKE_KEY), s);
      assert.ok(!s.includes('custom-secret-value'), s);
      assert.ok(!/sk-ant-/.test(s), s);
    }
  }
});

test('classifyError：400 的 detail 帶 API 說明（已遮蔽）', () => {
  const c = A.classifyError({ status: 400, error: { error: { type: 'invalid_request_error', message: 'image exceeds limits' } } });
  assert.equal(c.kind, 'other');
  assert.match(c.detail, /image exceeds limits/);
});

test('classifyError：userMessage 是繁體中文', () => {
  for (const e of [{ status: 401 }, { status: 429 }, new TypeError('Failed to fetch'), { status: 400 }, {}, null]) {
    assert.match(A.classifyError(e).userMessage, /[一-鿿]/);
  }
});
