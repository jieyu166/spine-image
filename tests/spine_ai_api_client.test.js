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

const OPUS56 = 'claude-opus-5-6';
const stopped = (over, params = PARAMS) => A.callStage(fakeClient(msg(over)), params).then(() => null, e => e);

test('callStage：schema_enforcement_failed 且 content 為空 → schema_failed；5.6 的訊息提示可切回 5.5', async () => {
  const err = await stopped({ stop_reason: 'schema_enforcement_failed', content: [] });
  assert.ok(err);
  assert.equal(err.kind, 'schema_failed');
  const c = A.classifyError(err, undefined, undefined, OPUS56);
  assert.equal(c.kind, 'invalid_json');
  assert.match(c.userMessage, /不符合指定格式/);
  assert.match(c.userMessage, /Claude Opus 5\.5/);
});

test('callStage：schema_enforcement_failed 且文字被截斷 → 仍是 schema_failed，不當成不可解析的 JSON', async () => {
  const err = await stopped({ stop_reason: 'schema_enforcement_failed', content: [{ type: 'text', text: '{"a":' }] });
  assert.equal(err.kind, 'schema_failed');
});

test('callStage：end_turn 有多個 text 區塊時取最後一個', async () => {
  const r = await A.callStage(fakeClient(msg({ content: [{ type: 'text', text: '{"a":' }, { type: 'thinking', thinking: '' },
    { type: 'text', text: '{"last":1}' }] })), PARAMS);
  assert.deepEqual(plain(r.json), { last: 1 });
});

test('callStage：未知或缺少的 stop_reason → stopped，不解析', async () => {
  for (const sr of ['pause_turn', 'stop_sequence', null]) {
    const err = await stopped({ stop_reason: sr, content: [{ type: 'text', text: '{"ok":true}' }] });
    assert.equal(err.kind, 'stopped', String(sr));
    const c = A.classifyError(err);
    assert.equal(c.kind, 'other');
    assert.match(c.userMessage, /回應提前結束/);
  }
  const c = A.classifyError(await stopped({ stop_reason: 'pause_turn' }));
  assert.match(c.userMessage, /pause_turn/);
  assert.match(A.classifyError(await stopped({ stop_reason: null })).userMessage, /未提供/);
});

test('classifyError：refusal 的切回提示只在 Opus 5.6 出現；其餘維持原文', async () => {
  const err = await stopped({ stop_reason: 'refusal', stop_details: { category: 'bio', explanation: 'x' }, content: [] });
  const base = '模型拒絕回應（類別：bio）。可改用另一個模型重試，或改為人工標註。';
  assert.equal(A.classifyError(err).userMessage, base);
  assert.equal(A.classifyError(err, undefined, undefined, 'claude-opus-5-5').userMessage, base);
  assert.equal(A.classifyError(err, undefined, undefined, 'claude-sonnet-5-5').userMessage, base);
  assert.equal(A.classifyError(err, undefined, undefined, OPUS56).userMessage,
    '模型拒絕回應（類別：bio）。可改選 Claude Opus 5.5（前一版）重試，或改為人工標註。');
});

test('classifyError：invalid_json 的切回提示；OpenAI 路徑文字不變', () => {
  const e = new A.StageError('invalid_json', 'unparseable JSON');
  assert.equal(A.classifyError(e, undefined, 'anthropic', OPUS56).userMessage,
    '回應不是可解析的 JSON，請重試；若一再發生，可改選 Claude Opus 5.5（前一版）重試。');
  assert.equal(A.classifyError(e, undefined, 'anthropic', 'claude-sonnet-5-5').userMessage,
    '回應不是可解析的 JSON，請重試；若一再發生，可改用另一個模型重試。');
  assert.equal(A.classifyError(e, undefined, 'openai', 'gpt-6.3-astra').userMessage, '回應不是可解析的 JSON，請重試。');
});

test('classifyError：HTTP 400 的資料保留與切回提示', () => {
  const mk = message => ({ status: 400, error: { error: { type: 'invalid_request_error', message } } });
  const ret = A.classifyError(mk('This model requires 30-day data retention'), undefined, undefined, OPUS56);
  assert.equal(ret.kind, 'other');
  assert.match(ret.userMessage, /30 天資料保留/);
  assert.match(ret.userMessage, /Claude Opus 5\.5/);
  const plainBase = 'API 拒絕這次請求（HTTP 400，invalid_request_error）。';
  // 沒選 Opus 5.6 時，含 retention 的 400 不套用 5.6 的說明
  assert.equal(A.classifyError(mk('This model requires 30-day data retention')).userMessage, plainBase);
  assert.equal(A.classifyError(mk('This model requires 30-day data retention'), undefined, undefined, 'claude-opus-5-5').userMessage, plainBase);
  assert.equal(A.classifyError(mk('image exceeds limits')).userMessage, plainBase);
  assert.equal(A.classifyError(mk('image exceeds limits'), undefined, undefined, 'claude-opus-5-5').userMessage, plainBase);
  assert.equal(A.classifyError(mk('image exceeds limits'), undefined, undefined, OPUS56).userMessage,
    plainBase + '若一再發生，可改選 Claude Opus 5.5（前一版）重試。');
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

// ==================== OpenAI（GPT-6.3 Astra）路徑 ====================
const prompts = JSON.parse(extractScriptById(pagePath, 'pipeline-prompts'));
const OPENAI_KEY = 'sk-proj-FAKEOPENAIKEYFORTESTS_0123456789abcdefXYZ';
const GPT = 'gpt-6.3-astra';

// 最小的 PNG 開頭（簽章＋IHDR 寬高），夠 pngSize 判讀
function fakePngB64(w, h) {
  const b = Buffer.alloc(33);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52]).copy(b, 0);
  b.writeUInt32BE(w, 16);
  b.writeUInt32BE(h, 20);
  return b.toString('base64');
}
const img = (w, h) => ({ type: 'image', source: { type: 'base64', media_type: 'image/png', data: fakePngB64(w, h) },
  transformations: { oversized_image: 'error' } });
const GPT_PARAMS = { model: GPT, effort: 'high', system: 'sys', content: [img(800, 600), { type: 'text', text: 'hi' }],
  schema: { type: 'object', additionalProperties: false, required: ['ok'], properties: { ok: { type: 'boolean' } } }, maxTokens: 32000 };

function fakeOpenAI(response, error) {
  const calls = [];
  return { calls, responses: { async create(req) { calls.push(req); if (error) throw error; return response; } } };
}
const resp = (over = {}) => ({ id: 'resp_1', status: 'completed', model: GPT,
  output: [{ type: 'reasoning', summary: [] }, { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: '{"ok":true}' }] }],
  usage: { input_tokens: 100, output_tokens: 50, output_tokens_details: { reasoning_tokens: 30 } }, ...over });

// strict 規則檢查器：每層 object 都 additionalProperties:false、required 列出全部屬性；沒有不支援的關鍵字
function strictViolations(s, where = '#', out = []) {
  if (!s || typeof s !== 'object') return out;
  for (const k of ['allOf', 'not', 'if', 'then', 'else', 'dependentRequired', 'dependentSchemas']) if (k in s) out.push(`${where} 有 ${k}`);
  if (s.type === 'object' || s.properties) {
    if (s.additionalProperties !== false) out.push(`${where} 缺 additionalProperties:false`);
    const keys = Object.keys(s.properties || {});
    const req = s.required || [];
    if (keys.length !== req.length || keys.some(k => !req.includes(k))) out.push(`${where} required 不完整`);
    for (const k of keys) strictViolations(s.properties[k], `${where}.${k}`, out);
  }
  if (s.items) strictViolations(s.items, `${where}[]`, out);
  for (const [i, x] of (s.anyOf || []).entries()) strictViolations(x, `${where}|${i}`, out);
  for (const [k, x] of Object.entries(s.$defs || {})) strictViolations(x, `${where}$${k}`, out);
  return out;
}

test('providerOf：gpt-* 走 OpenAI，其餘走 Anthropic', () => {
  assert.equal(A.providerOf('gpt-6.3-astra'), 'openai');
  assert.equal(A.providerOf('GPT-6.3-astra'), 'openai');
  assert.equal(A.providerOf('claude-opus-5-5'), 'anthropic');
  assert.equal(A.providerOf('claude-sonnet-5-5'), 'anthropic');
  assert.equal(A.providerOf(''), 'anthropic');
  assert.equal(A.providerOf(undefined), 'anthropic');
});

test('createClient（openai）：載入釘選的 openai SDK，dangerouslyAllowBrowser、maxRetries 0、長 timeout', async () => {
  assert.equal(A.OPENAI_SDK_URL, 'https://cdn.jsdelivr.net/npm/openai@7.74.0/+esm');
  let seen = null, url = null;
  class Fake { constructor(opts) { seen = opts; } }
  const c = await A.createClient(' ' + OPENAI_KEY + ' ', async u => { url = u; return { OpenAI: Fake }; }, 'openai');
  assert.ok(c instanceof Fake);
  assert.equal(url, A.OPENAI_SDK_URL);
  assert.deepEqual(plain(seen), { apiKey: OPENAI_KEY, dangerouslyAllowBrowser: true, maxRetries: 0, timeout: A.OPENAI_TIMEOUT_MS });
  assert.ok(A.OPENAI_TIMEOUT_MS >= 10 * 60 * 1000);
});

test('createClient（openai）：空 key 提示輸入 OpenAI key；CDN 載不到 SDK 有專屬訊息', async () => {
  class Fake {}
  const e1 = await A.createClient('  ', async () => ({ default: Fake }), 'openai').then(() => null, e => e);
  assert.match(A.classifyError(e1).userMessage, /OpenAI API Key/);
  const e2 = await A.createClient(OPENAI_KEY, async () => { throw new TypeError('Failed to fetch dynamically imported module'); }, 'openai')
    .then(() => null, e => e);
  const c = A.classifyError(e2, [OPENAI_KEY]);
  assert.equal(c.kind, 'network');
  assert.match(c.userMessage, /無法載入 OpenAI SDK/);
  assert.notEqual(c.userMessage, A.OPENAI_UNREADABLE_TEXT);
});

test('toStrictSchema：實際的 stage1／stage2 schema 轉換後符合 strict 規則，且不改動原 schema', () => {
  for (const stage of ['stage1', 'stage2']) {
    const orig = prompts[stage].schema;
    const before = JSON.stringify(orig);
    const strict = A.toStrictSchema(orig);
    assert.deepEqual(strictViolations(strict), [], stage);
    assert.equal(JSON.stringify(orig), before, `${stage} 原 schema 被改動`);
    assert.notEqual(strict, orig);
    // 兩份 schema 本來就全部 required：轉換後內容相同（stage2 的 $defs／$ref／anyOf null 保留）
    assert.deepEqual(plain(strict), JSON.parse(before), stage);
  }
  const s2 = A.toStrictSchema(prompts.stage2.schema);
  assert.deepEqual(plain(s2.properties.bodies.items.properties.superior.properties.anterior),
    { anyOf: [{ $ref: '#/$defs/Pt' }, { type: 'null' }] });
  assert.equal(s2.$defs.Pt.additionalProperties, false);
});

test('toStrictSchema：補齊 required、可選欄位改成可為 null、每層 object 補 additionalProperties:false', () => {
  const schema = {
    type: 'object',
    required: ['a'],
    properties: {
      a: { type: 'string' },
      b: { type: 'string', description: 'opt' },
      c: { type: 'string', enum: ['x', 'y'] },
      d: { $ref: '#/$defs/P' },
      e: { anyOf: [{ type: 'integer' }, { type: 'string' }] },
      f: { type: 'array', items: { type: 'object', properties: { g: { type: 'number' } } } },
      not: { type: 'boolean' }, // 屬性名稱叫 not 不算不支援的關鍵字
      h: { type: ['string', 'null'] },
    },
    $defs: { P: { type: 'object', properties: { x: { type: 'number' } }, required: ['x'] } },
  };
  const before = JSON.stringify(schema);
  const s = plain(A.toStrictSchema(schema));
  assert.equal(JSON.stringify(schema), before);
  assert.deepEqual(strictViolations(s), []);
  assert.deepEqual(s.required, ['a', 'b', 'c', 'd', 'e', 'f', 'not', 'h']);
  assert.deepEqual(s.properties.a, { type: 'string' });
  assert.deepEqual(s.properties.b, { type: ['string', 'null'], description: 'opt' });
  assert.deepEqual(s.properties.c, { type: ['string', 'null'], enum: ['x', 'y', null] });
  assert.deepEqual(s.properties.d, { anyOf: [{ $ref: '#/$defs/P' }, { type: 'null' }] });
  assert.deepEqual(s.properties.e, { anyOf: [{ type: 'integer' }, { type: 'string' }, { type: 'null' }] });
  assert.deepEqual(s.properties.f.type, ['array', 'null']);
  assert.deepEqual(s.properties.f.items, { type: 'object', properties: { g: { type: ['number', 'null'] } }, required: ['g'], additionalProperties: false });
  assert.deepEqual(s.properties.not, { type: ['boolean', 'null'] });
  assert.deepEqual(s.properties.h, { type: ['string', 'null'] });
  assert.deepEqual(s.$defs.P, { type: 'object', properties: { x: { type: 'number' } }, required: ['x'], additionalProperties: false });
});

test('toStrictSchema：不支援的關鍵字與根層非 object 時拋錯', () => {
  const wrap = sub => ({ type: 'object', required: ['a'], properties: { a: sub } });
  for (const bad of [{ allOf: [{ type: 'string' }] }, { type: 'string', not: { enum: ['x'] } },
    { type: 'object', if: {}, then: {}, else: {} }, { type: 'object', dependentRequired: {} }]) {
    assert.throws(() => A.toStrictSchema(wrap(bad)), /不支援/, JSON.stringify(bad));
  }
  assert.throws(() => A.toStrictSchema({ type: 'object', allOf: [] }), /不支援/);
  assert.throws(() => A.toStrictSchema({ type: 'array', items: {} }), /根層/);
  assert.throws(() => A.toStrictSchema(null), /根層/);
  assert.throws(() => A.toStrictSchema(wrap({ type: 'object', additionalProperties: true })), /additionalProperties/);
});

test('denullOptional：只刪除原本可選（被改成可為 null）的欄位；原本就允許 null 的欄位保留', () => {
  const schema = {
    type: 'object', required: ['a', 'list', 'pt'],
    properties: {
      a: { type: 'string' }, opt: { type: 'string' },
      list: { type: 'array', items: { $ref: '#/$defs/I' } },
      pt: { anyOf: [{ $ref: '#/$defs/I' }, { type: 'null' }] },
    },
    $defs: { I: { type: 'object', required: ['x'], properties: { x: { anyOf: [{ type: 'number' }, { type: 'null' }] }, note: { type: 'string' } } } },
  };
  const got = plain(A.denullOptional({ a: 'v', opt: null, list: [{ x: null, note: null }, { x: 1, note: 'n' }], pt: null }, schema));
  assert.deepEqual(got, { a: 'v', list: [{ x: null }, { x: 1, note: 'n' }], pt: null });
  const got2 = plain(A.denullOptional({ a: 'v', list: [], pt: { x: 2, note: null } }, schema));
  assert.deepEqual(got2, { a: 'v', list: [], pt: { x: 2 } });
  // 實際 stage2：角點 null 是「無法判定」，必須保留
  const s2json = { bodies: [{ index: 0, superior: { anterior: null, posterior: { x: 1, y: 2 } }, inferior: { anterior: null, posterior: null }, uncertain: [] }] };
  assert.deepEqual(plain(A.denullOptional(s2json, prompts.stage2.schema)), s2json);
});

test('pngSize／openAIPatches：從 base64 PNG 讀寬高；非 PNG 回 null', () => {
  assert.deepEqual(plain(A.pngSize(fakePngB64(2576, 1840))), { width: 2576, height: 1840 });
  assert.equal(A.pngSize('aGVsbG8gd29ybGQgaGVsbG8gd29ybGQgaGVsbG8='), null);
  assert.equal(A.pngSize(''), null);
  assert.equal(A.openAIPatches(64, 33), 2 * 2);
  // 頁面送出的影像最長邊 ≤ 2576（Claude 上限），遠低於 30000 patches
  assert.ok(A.openAIPatches(2576, 2576) <= A.OPENAI_MAX_PATCHES);
});

test('buildOpenAIRequest：Responses API 形狀（instructions、input_image original、strict schema、high、store:true、多 50% 輸出）', () => {
  const req = plain(A.buildOpenAIRequest(GPT_PARAMS));
  const data = GPT_PARAMS.content[0].source.data;
  assert.deepEqual(req, {
    model: GPT,
    instructions: 'sys',
    input: [{ role: 'user', content: [
      { type: 'input_image', image_url: 'data:image/png;base64,' + data, detail: 'original' },
      { type: 'input_text', text: 'hi' },
    ] }],
    reasoning: { effort: 'high' },
    max_output_tokens: 48000,
    text: { format: { type: 'json_schema', name: 'spine_stage', schema: GPT_PARAMS.schema, strict: true } },
    store: true,
  });
  for (const k of ['temperature', 'betas', 'fallbacks', 'output_config', 'max_tokens', 'messages', 'system']) assert.ok(!(k in req), k);
  assert.equal(A.buildOpenAIRequest({ ...GPT_PARAMS, maxTokens: 16000 }).max_output_tokens, 24000);
  assert.equal(A.buildOpenAIRequest({ ...GPT_PARAMS, maxTokens: 200000 }).max_output_tokens, 128000);
});

test('buildOpenAIRequest：影像超過 30000 patches（或讀不到尺寸）時報錯，不送出', async () => {
  const big = { ...GPT_PARAMS, content: [img(6000, 6000), { type: 'text', text: 'hi' }] };
  assert.throws(() => A.buildOpenAIRequest(big), e => e.kind === 'image_limit' && e.patches === 188 * 188);
  const client = fakeOpenAI(resp());
  const err = await A.callStage(client, big).then(() => null, e => e);
  assert.equal(client.calls.length, 0);
  const c = A.classifyError(err);
  assert.equal(c.kind, 'other');
  assert.match(c.userMessage, /30,000 patches/);
  assert.match(c.userMessage, /6000x6000/);
  const bad = { ...GPT_PARAMS, content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'bm90IGEgcG5n' } }] };
  assert.throws(() => A.buildOpenAIRequest(bad), e => e.kind === 'image_limit');
});

test('callStage（openai）：用 responses.create，成功時回傳與 Anthropic 相同形狀', async () => {
  const client = fakeOpenAI(resp());
  const r = await A.callStage(client, GPT_PARAMS);
  assert.equal(client.calls.length, 1);
  assert.deepEqual(plain(r.json), { ok: true });
  assert.equal(r.model, GPT);
  assert.equal(r.stopReason, 'completed');
  assert.equal(r.usage.input_tokens, 100);
  assert.equal(r.usage.output_tokens, 50);
  assert.equal(r.usage.output_tokens_details.reasoning_tokens, 30);
  assert.equal(typeof r.latencyMs, 'number');
  assert.deepEqual(Object.keys(r).sort(), ['json', 'latencyMs', 'model', 'responseId', 'stopReason', 'usage']); // responseId：儲存訓練資料（2026-12-14）
  // SDK 的 output_text 便利屬性優先；帶日期的 servedModel 原樣回傳
  const r2 = await A.callStage(fakeOpenAI(resp({ output_text: '{"ok":false}', model: 'gpt-6.3-astra-2026-12-11' })), GPT_PARAMS);
  assert.deepEqual(plain(r2.json), { ok: false });
  assert.equal(r2.model, 'gpt-6.3-astra-2026-12-11');
});

test('callStage（openai）：可選欄位回傳的 null 在交給驗證前先刪除', async () => {
  const schema = { type: 'object', required: ['ok'], properties: { ok: { type: 'boolean' }, note: { type: 'string' } } };
  const client = fakeOpenAI(resp({ output: [{ type: 'message', content: [{ type: 'output_text', text: '{"ok":true,"note":null}' }] }] }));
  const r = await A.callStage(client, { ...GPT_PARAMS, schema });
  assert.deepEqual(plain(r.json), { ok: true });
  assert.deepEqual(plain(client.calls[0].text.format.schema.properties.note), { type: ['string', 'null'] });
});

test('callStage（openai）：refusal → refusal，帶拒答文字', async () => {
  const err = await A.callStage(fakeOpenAI(resp({ output: [{ type: 'message', content: [{ type: 'refusal', refusal: 'I cannot help.' }] }] })), GPT_PARAMS)
    .then(() => null, e => e);
  const c = A.classifyError(err);
  assert.equal(c.kind, 'refusal');
  assert.equal(err.provider, 'openai');
  assert.match(c.detail, /I cannot help/);
});

test('callStage（openai）：incomplete（max_output_tokens）→ truncated；content_filter → refusal', async () => {
  const e1 = await A.callStage(fakeOpenAI(resp({ status: 'incomplete', incomplete_details: { reason: 'max_output_tokens' },
    output: [{ type: 'message', content: [{ type: 'output_text', text: '{"ok":' }] }] })), GPT_PARAMS).then(() => null, e => e);
  const c1 = A.classifyError(e1);
  assert.equal(c1.kind, 'truncated');
  assert.match(c1.userMessage, /max_output_tokens/);
  const e2 = await A.callStage(fakeOpenAI(resp({ status: 'incomplete', incomplete_details: { reason: 'content_filter' } })), GPT_PARAMS)
    .then(() => null, e => e);
  const c2 = A.classifyError(e2);
  assert.equal(c2.kind, 'refusal');
  assert.match(c2.userMessage, /content_filter/);
});

test('callStage（openai）：沒有文字或不是 JSON → invalid_json；status failed → other', async () => {
  for (const output of [[], [{ type: 'message', content: [{ type: 'output_text', text: 'not json' }] }]]) {
    const err = await A.callStage(fakeOpenAI(resp({ output })), GPT_PARAMS).then(() => null, e => e);
    assert.equal(A.classifyError(err).kind, 'invalid_json');
  }
  const f = await A.callStage(fakeOpenAI(resp({ status: 'failed', error: { message: `server boom ${OPENAI_KEY}` } })), GPT_PARAMS)
    .then(() => null, e => e);
  const c = A.classifyError(f, [OPENAI_KEY]);
  assert.equal(c.kind, 'other');
  assert.match(c.detail, /server boom/);
  assert.ok(!c.detail.includes(OPENAI_KEY));
});

test('callStage（openai）：Connection error／CORS／斷網一律顯示同一句「無法讀取 OpenAI 的回應」', async () => {
  const errors = [
    Object.assign(new Error('Connection error.'), { name: 'APIConnectionError' }),
    Object.assign(new Error(`Connection error. ${OPENAI_KEY}`), { name: 'APIConnectionError' }),
    new TypeError('Failed to fetch'),
  ];
  for (const e of errors) {
    const err = await A.callStage(fakeOpenAI(null, e), GPT_PARAMS).then(() => null, x => x);
    const c = A.classifyError(err, [OPENAI_KEY]);
    assert.equal(c.kind, 'network');
    assert.equal(c.userMessage, A.OPENAI_UNREADABLE_TEXT);
    assert.ok(!JSON.stringify(c).includes(OPENAI_KEY));
  }
  assert.match(A.OPENAI_UNREADABLE_TEXT, /OpenAI 後台的 Logs 頁面/);
  assert.match(A.OPENAI_UNREADABLE_TEXT, /請求格式不被 OpenAI 接受/);
  // 直接分類（未經 callStage）時給 provider 也是同一句
  assert.equal(A.classifyError({ name: 'APIConnectionError', message: 'Connection error.' }, [], 'openai').userMessage, A.OPENAI_UNREADABLE_TEXT);
});

test('callStage（openai）：讀得到 HTTP 錯誤時（將來或測試）依狀態碼分類，訊息為中文且遮蔽 key', async () => {
  const apiErr = (status, code, type, msg) => Object.assign(new Error(`${status} ${msg}`),
    { status, code, type, error: { message: msg, type, code, param: null }, name: 'APIError' });
  const cases = [
    [apiErr(401, 'invalid_api_key', 'invalid_request_error', `Incorrect API key provided: sk-proj-****abcd ${OPENAI_KEY}`), 'auth', /OpenAI API Key 無效/],
    [apiErr(403, null, 'invalid_request_error', 'Project does not have access'), 'auth', /gpt-6\.3-astra/],
    [apiErr(404, 'model_not_found', 'invalid_request_error', 'The model does not exist'), 'auth', /此 API key 的專案可能未啟用 gpt-6\.3-astra/],
    [apiErr(429, 'insufficient_quota', 'insufficient_quota', 'quota'), 'rate', /額度不足/],
    [apiErr(429, 'rate_limit_exceeded', 'requests', 'slow down'), 'rate', /速率上限/],
    [apiErr(500, null, 'server_error', 'oops'), 'other', /OpenAI 伺服器錯誤/],
    [apiErr(400, 'invalid_json_schema', 'invalid_request_error', `bad schema ${OPENAI_KEY}`), 'other', /OpenAI API 拒絕/],
  ];
  for (const [e, kind, re] of cases) {
    const err = await A.callStage(fakeOpenAI(null, e), GPT_PARAMS).then(() => null, x => x);
    const c = A.classifyError(err, [OPENAI_KEY]);
    assert.equal(c.kind, kind, e.message);
    assert.match(c.userMessage, re);
    assert.match(c.userMessage, /[一-鿿]/);
    for (const s of [c.userMessage, c.detail]) {
      assert.ok(!s.includes(OPENAI_KEY), s);
      assert.ok(!/sk-/.test(s), s);
    }
  }
});

test('redact：遮蔽 sk-ant-、sk-proj-、sk- 與半遮的 sk-xxxx****yyyy，不誤傷一般單字', () => {
  const s = A.redact(`a sk-ant-api03-XYZ b sk-proj-AbC_12-x c sk-1234567890 d sk-inval****robe. e risk-free task-list`);
  assert.ok(!/sk-/.test(s.replace(/risk-free|task-list/g, '')), s);
  assert.match(s, /risk-free task-list/);
  assert.match(s, /\[已遮蔽\] e/); // 句尾的 . 也一起遮（避免 sk-abc1...wxyz 露出末 4 碼）
  assert.equal(A.redact(`x ${OPENAI_KEY} y`, [OPENAI_KEY]), 'x [已遮蔽] y');
  assert.equal(A.redact('key=sk-proj-abc_1 1sk-xyz'), 'key=[已遮蔽] 1[已遮蔽]');
});

test('callStage：Claude 模型仍走 Anthropic 串流路徑，不呼叫 responses', async () => {
  const client = { ...fakeClient(msg()), responses: { create() { throw new Error('不該呼叫 OpenAI'); } } };
  const r = await A.callStage(client, PARAMS);
  assert.deepEqual(plain(r.json), { ok: true });
  assert.equal(client.calls.length, 1);
});

test('redact：前面黏著字元的 sk-ant- 仍遮蔽；sk-abc1...wxyz 不露出末 4 碼', () => {
  assert.equal(A.redact('xsk-ant-api03-SECRETVALUE_123 end'), 'x[已遮蔽] end');
  assert.equal(A.redact('id_sk-ant-abc'), 'id_[已遮蔽]');
  assert.equal(A.redact('key sk-abc1...wxyz end'), 'key [已遮蔽] end');
  assert.ok(!/wxyz|SECRET/.test(A.redact('a sk-abc1...wxyz b xsk-ant-api03-SECRET')));
  assert.equal(A.redact('risk-free'), 'risk-free');
});

test('callStage（openai）：逾時有自己的類別與訊息（可能已計費、重試會再收費）', async () => {
  for (const e of [Object.assign(new Error('Request timed out.'), { name: 'APIConnectionTimeoutError' }),
    Object.assign(new Error('signal timed out'), { name: 'TimeoutError' })]) {
    const err = await A.callStage(fakeOpenAI(null, e), GPT_PARAMS).then(() => null, x => x);
    const c = A.classifyError(err);
    assert.equal(c.kind, 'timeout');
    assert.equal(c.userMessage, 'OpenAI 回應逾時。這次請求可能已經計費；按「重試這張」會重新送出並再次收費。');
  }
  assert.equal(A.classifyError({ name: 'APIConnectionTimeoutError', message: 'Request timed out.' }, [], 'openai').kind, 'timeout');
  assert.ok(A.KINDS.includes('timeout') && A.KINDS.includes('internal'));
});

test('callStage（openai）：程式錯誤（TypeError 等）不算連線問題，顯示為內部程式錯誤', async () => {
  for (const [e, n] of [[new TypeError('client.responses.create is not a function'), 'TypeError'],
    [new ReferenceError('x is not defined'), 'ReferenceError'], [new Error(`weird ${OPENAI_KEY}`), 'Error']]) {
    const err = await A.callStage(fakeOpenAI(null, e), GPT_PARAMS).then(() => null, x => x);
    const c = A.classifyError(err, [OPENAI_KEY]);
    assert.equal(c.kind, 'internal', e.message);
    assert.match(c.userMessage, new RegExp(`頁面程式內部錯誤（${n}）`));
    assert.match(c.userMessage, /不是連線問題/);
    assert.notEqual(c.userMessage, A.OPENAI_UNREADABLE_TEXT);
    assert.ok(!JSON.stringify(c).includes(OPENAI_KEY));
  }
  // 沒有 responses 的 client（程式錯誤）也一樣
  const err = await A.callStage({}, GPT_PARAMS).then(() => null, x => x);
  assert.equal(A.classifyError(err).kind, 'internal');
});

test('callStage（openai）：completed 以外的未知狀態（cancelled、queued、未提供）有自己的錯誤，不當成 invalid_json', async () => {
  for (const status of ['cancelled', 'queued', 'in_progress', undefined]) {
    const err = await A.callStage(fakeOpenAI(resp({ status })), GPT_PARAMS).then(() => null, x => x);
    assert.equal(err.kind, 'openai_status', String(status));
    const c = A.classifyError(err);
    assert.equal(c.kind, 'other');
    assert.match(c.userMessage, new RegExp(`OpenAI 回應狀態異常（${status || '未提供'}）`));
  }
});

test('toStrictSchema：拒絕 oneOf、prefixItems，並限制最多 10 層巢狀', () => {
  const wrap = sub => ({ type: 'object', required: ['a'], properties: { a: sub } });
  assert.throws(() => A.toStrictSchema(wrap({ oneOf: [{ type: 'string' }, { type: 'number' }] })), /oneOf/);
  assert.throws(() => A.toStrictSchema(wrap({ type: 'array', prefixItems: [{ type: 'string' }] })), /prefixItems/);
  const nest = n => { let s = { type: 'string' }; for (let i = 1; i < n; i++) s = { type: 'object', required: ['k'], properties: { k: s } }; return s; };
  // nest(n)：最外層是 object、共 n 層（根層為第 1 層）
  assert.equal(A.OPENAI_MAX_NESTING, 10);
  assert.doesNotThrow(() => A.toStrictSchema(nest(10)));
  assert.throws(() => A.toStrictSchema(nest(11)), /巢狀上限 10 層/);
  // 陣列的 items 也算一層
  const arr = { type: 'object', required: ['k'], properties: { k: { type: 'array', items: nest(9) } } };
  assert.throws(() => A.toStrictSchema(arr), /巢狀上限/);
  // 實際 schema 在上限內
  for (const stage of ['stage1', 'stage2']) assert.doesNotThrow(() => A.toStrictSchema(prompts[stage].schema));
});
