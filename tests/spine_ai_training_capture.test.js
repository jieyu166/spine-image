'use strict';

// spine-ai-report.html「儲存訓練資料」的純函式測試（ui-core）與 API 回應識別碼（api-client）。
// 設計：docs/superpowers/specs/2026-12-14-training-capture-design.md。資料全部在測試內合成，不含真實檔名或病歷號。
const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { extractScriptById } = require('./html_script_harness');

const pagePath = path.join(__dirname, '..', 'spine-ai-report.html');
const ctx = { module: { exports: {} } };
vm.createContext(ctx);
for (const id of ['pipeline-core', 'rules-core', 'report-core', 'cspine-rules', 'cspine-report']) {
  vm.runInContext(extractScriptById(pagePath, id), ctx);
}
vm.runInContext(extractScriptById(pagePath, 'ui-core'), ctx);
const U = ctx.module.exports;
const P = vm.runInContext('PipelineCore', ctx);
const actx = { module: { exports: {} }, setTimeout, clearTimeout };
vm.createContext(actx);
vm.runInContext(extractScriptById(pagePath, 'api-client'), actx);
const A = actx.module.exports;
const plain = v => JSON.parse(JSON.stringify(v));
const pt = (x, y) => ({ x, y });

const ORIGINAL_NAME = 'case99_original_name.png';   // 假的原始檔名：任何儲存檔都不可出現
const HASH = '3fa9c1d2' + 'e'.repeat(56);
const info = () => ({ filename: ORIGINAL_NAME, width: 1240, height: 3408, size: 1234, lastModified: 1700000000000,
  sha256: 'f'.repeat(64), pixelSha256: HASH, pixelHashMethod: 'r-channel-v1' });

// ---------- 合成腰椎影像：10 節、S1 在 index 7；第 2 階段 index 3 的上終板在 crop 外被拒絕 ----------
function lumbarBodies(n = 10) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const y = 100 + i * 70;
    out.push({ index: i, bbox: [400, y, 440, y + 50],
      sup: { a: pt(400, y), p: pt(440, y) }, inf: { a: pt(400, y + 50), p: pt(440, y + 50) }, uncertain: [] });
  }
  return out;
}
const LQUAL = { spondylosis: true, facetArthrosis: 'none', baastrup: false, boneDensity: 'normal',
  degenerativeEndplateChange: false, hardware: [], vertebroplastyBodyIndices: [], aorticCalcification: false, otherIncidental: [] };
function lumbarIm(over = {}) {
  const bodies = lumbarBodies();
  bodies[3].sup = { a: null, p: null };   // 驗證器已把 crop 外的點改成 null
  const stage1 = { bodies: bodies.map(b => ({ index: b.index, bbox: b.bbox })), suggestedS1Index: 7, anteriorDirection: 'left', qualitative: LQUAL };
  const stage2 = { bodies: lumbarBodies().map(b => ({ index: b.index,
    superior: b.index === 3 ? { anterior: pt(5, 5), posterior: pt(6, 5) } : { anterior: b.sup.a, posterior: b.sup.p },
    inferior: { anterior: b.inf.a, posterior: b.inf.p }, uncertain: [] })) };
  const fields = U.stage2ResultFields(stage1, { bodies, needsManual: [3] }, 'L');
  const masks = [{ x0: 0, y0: 0, x1: 372, y1: 205 }];
  const im = { role: 'neutral', W: 1240, H: 3408, imageInfo: info(), masks: masks.map(m => ({ ...m })),
    status: 'done', model: 'claude-opus-5-5', region: 'L',
    calls: [{ stage: 'stage1', latencyMs: 10, usage: { input_tokens: 1, output_tokens: 2 }, model: 'claude-opus-5-5', responseId: 'msg_synth_1' },
      { stage: 'stage2', latencyMs: 20, usage: { input_tokens: 3, output_tokens: 4 }, model: 'claude-opus-5-5', responseId: 'msg_synth_2' }],
    stage1, ...fields, hiddenFrom: null, confirmed: true, confirmedAt: '2026-12-14T01:00:00.000Z', ...over };
  im.aiOriginal = U.aiSnapshot({ masks, stage1, stage2, fields });
  return im;
}

// ---------- 合成頸椎影像：C2..C7，C7 下終板 null ----------
const LAB_C = ['C2', 'C3', 'C4', 'C5', 'C6', 'C7'];
const CQUAL = { boneDensity: 'normal', spondylosis: true, uncovertebral: false, facetArthrosis: false,
  opll: { present: false, levels: [] }, ankylosis: { present: false, levels: [] }, hardware: [],
  atlantoaxialNormal: true, retropharyngealWidened: false, aorticCalcification: false, dish: false, otherIncidental: [] };
function cervicalIm(role = 'flexion') {
  const bodies = [];
  for (let i = 0; i < 6; i++) {
    const y = 100 + i * 120;
    bodies.push({ index: i, bbox: [300, y, 340, y + 100],
      sup: i === 0 ? { a: null, p: null } : { a: pt(300, y), p: pt(340, y) },
      inf: i === 5 ? { a: null, p: null } : { a: pt(300, y + 100), p: pt(340, y + 100) }, uncertain: [] });
  }
  const stage1 = { regionCheck: 'cervical', bodies: bodies.map(b => ({ index: b.index, bbox: b.bbox })), suggestedC2Index: 0,
    lowestVisibleLevel: 4, anteriorDirection: 'left', qualitative: CQUAL };
  const stage2 = { bodies: bodies.map(b => ({ index: b.index, superior: { anterior: b.sup.a, posterior: b.sup.p },
    inferior: { anterior: b.inf.a, posterior: b.inf.p }, uncertain: [] })) };
  const fields = U.stage2ResultFields(stage1, { bodies, needsManual: [] }, 'C');
  const masks = [{ x0: 0, y0: 0, x1: 300, y1: 60 }];
  const im = { role, W: 1000, H: 1000, imageInfo: { ...info(), width: 1000, height: 1000, pixelSha256: 'abcdef01' + '0'.repeat(56) },
    masks: masks.map(m => ({ ...m })), status: 'done', model: 'gpt-6.3-astra', region: 'C',
    calls: [{ stage: 'stage1', model: 'gpt-6.3-astra-2026-12-11', responseId: 'resp_synth_1' },
      { stage: 'stage2', model: 'gpt-6.3-astra-2026-12-11', responseId: 'resp_synth_2' }],
    stage1, ...fields, hiddenFrom: null, confirmed: true, confirmedAt: 't' };
  im.aiOriginal = U.aiSnapshot({ masks, stage1, stage2, fields });
  return im;
}
const CTX = { region: 'L', mode: 'single', savedAt: '2026-12-14T02:00:00.000Z', promptVersion: '1',
  reportText: 'Spondylosis of spine.', unchecked: ['側照：需人工補點 L1'] };

// ---------- id 與檔名 ----------

test('trainingId：部位_像素雜湊前 8 碼_角色；兩個部位、三種角色', () => {
  const im = lumbarIm();
  assert.equal(U.trainingId(im, 'L'), 'L_3fa9c1d2_neutral');
  assert.equal(U.trainingId({ ...im, role: 'flexion' }, 'C'), 'C_3fa9c1d2_flexion');
  assert.equal(U.trainingId({ ...im, role: 'extension' }, 'C'), 'C_3fa9c1d2_extension');
  assert.equal(U.trainingId(im), 'L_3fa9c1d2_neutral');   // 部位預設 L
});

test('trainingId：沒有像素雜湊時回 null（不退回檔名或其他欄位）', () => {
  const im = lumbarIm();
  assert.equal(U.trainingId({ ...im, imageInfo: { ...im.imageInfo, pixelSha256: null } }, 'L'), null);
  assert.equal(U.trainingId({ ...im, imageInfo: null }, 'L'), null);
  assert.equal(U.trainingId({ ...im, imageInfo: { ...im.imageInfo, pixelSha256: 'abc' } }, 'L'), null);
});

test('trainingFileNames：<id>.png、<id>.json、ai/<id>.json；下載時 <id>.ai.json', () => {
  assert.deepEqual(plain(U.trainingFileNames('C_3fa9c1d2_neutral')),
    { png: 'C_3fa9c1d2_neutral.png', json: 'C_3fa9c1d2_neutral.json', aiDir: 'ai', ai: 'C_3fa9c1d2_neutral.json',
      aiDownload: 'C_3fa9c1d2_neutral.ai.json' });
});

// ---------- 遮罩：送出時 ∪ 儲存時 ----------

test('trainingMasks：送出時與儲存時遮罩的聯集（去重）；送出後新增或刪除遮罩都不會讓 PNG 少塗黑', () => {
  const im = lumbarIm();
  assert.deepEqual(plain(U.trainingMasks(im)), [{ x0: 0, y0: 0, x1: 372, y1: 205 }]);   // 相同遮罩只算一次
  im.masks.push({ x0: 500, y0: 600, x1: 700, y1: 800 });   // 送出後新增
  assert.deepEqual(plain(U.trainingMasks(im)), [{ x0: 0, y0: 0, x1: 372, y1: 205 }, { x0: 500, y0: 600, x1: 700, y1: 800 }]);
  im.masks = [];                                            // 送出後刪光
  assert.deepEqual(plain(U.trainingMasks(im)), [{ x0: 0, y0: 0, x1: 372, y1: 205 }]);
  assert.deepEqual(plain(U.trainingMasks({ masks: [{ x0: 1, y0: 1, x1: 2, y1: 2 }], aiOriginal: null })), [{ x0: 1, y0: 1, x1: 2, y1: 2 }]);
});

// ---------- 校正後 JSON（<id>.json，與 <id>.png 配對）----------

const PNG = { sha256: 'a'.repeat(64), pixelSha256: 'b'.repeat(64), pixelHashMethod: 'r-channel-v1', size: 4321 };

test('buildTrainingCorrected（腰椎）：等於 buildExport；imageInfo 描述寫出的 PNG，原圖雜湊改記為 source*', () => {
  const im = lumbarIm();
  const d = plain(U.buildTrainingCorrected(im, '2026-12-14T02:00:00.000Z', 'L', PNG));
  const e = plain(U.buildExport(im, '2026-12-14T02:00:00.000Z', 'L'));
  assert.deepEqual(d.imageInfo, { filename: 'L_3fa9c1d2_neutral.png', width: 1240, height: 3408, size: 4321, lastModified: null,
    sha256: PNG.sha256, pixelSha256: PNG.pixelSha256, pixelHashMethod: 'r-channel-v1',
    sourceSha256: 'f'.repeat(64), sourcePixelSha256: HASH });
  assert.deepEqual({ ...d, imageInfo: null }, { ...e, imageInfo: null });
  assert.ok(!JSON.stringify(d).includes(ORIGINAL_NAME));
  assert.ok(!JSON.stringify(d).includes('case99'));
  assert.ok(!JSON.stringify(d).includes('1700000000000'), '不留原檔 lastModified');
  assert.equal(im.imageInfo.filename, ORIGINAL_NAME, '不可改到頁面上的 imageInfo');
  assert.equal(im.imageInfo.sha256, 'f'.repeat(64));
});

test('buildTrainingCorrected：PNG 沒有像素雜湊（平坦影像）時 pixelHashMethod 也是 null', () => {
  const d = plain(U.buildTrainingCorrected(lumbarIm(), 'now', 'L', { ...PNG, pixelSha256: null }));
  assert.equal(d.imageInfo.pixelSha256, null);
  assert.equal(d.imageInfo.pixelHashMethod, null);
  assert.equal(d.imageInfo.sha256, PNG.sha256);
});

test('buildTrainingCorrected（頸椎）：spineType C、檔名用 C_ 開頭的 id', () => {
  const im = cervicalIm('extension');
  const d = plain(U.buildTrainingCorrected(im, 'now', 'C', PNG));
  assert.equal(d.spineType, 'C');
  assert.equal(d.imageInfo.filename, 'C_abcdef01_extension.png');
  assert.equal(d.imageInfo.sourcePixelSha256, 'abcdef01' + '0'.repeat(56));
  assert.ok(!JSON.stringify(d).includes(ORIGINAL_NAME));
});

test('buildTrainingCorrected：沒有像素雜湊時回 null', () => {
  const im = lumbarIm();
  im.imageInfo.pixelSha256 = null;
  assert.equal(U.buildTrainingCorrected(im, 'now', 'L', PNG), null);
});

// ---------- 校正前快照 ----------

test('aiSnapshot：深拷貝；醫師之後就地修改點位、命名、拒絕清單與遮罩，快照不變', () => {
  const im = lumbarIm();
  const before = plain(im.aiOriginal);
  im.bodies[4].sup.a.x += 7;          // 拖曳角點（就地修改）
  im.bodies[3].sup.a = pt(401, 310);  // 補點
  im.labels[0] = 'XX';
  im.rejected.push(9);
  im.masks[0].x1 = 10;                // 送出後改遮罩
  im.stage1.suggestedS1Index = 6;
  assert.deepEqual(plain(im.aiOriginal), before);
  assert.equal(im.aiOriginal.bodies[4].sup.a.x, 400);
  assert.equal(im.aiOriginal.masks[0].x1, 372);
  assert.equal(im.aiOriginal.stage1.suggestedS1Index, 7);
});

test('resultResetFields：清除 aiOriginal', () => {
  assert.equal(U.resultResetFields().aiOriginal, null);
});

// ---------- ai/<id>.json ----------

const CTXP = { ...CTX, png: PNG };

test('buildTrainingAi（腰椎）：設計列出的欄位齊全', () => {
  const im = lumbarIm();
  im.masks.push({ x0: 500, y0: 600, x1: 700, y1: 800 });   // 送出後新增的遮罩
  const a = plain(U.buildTrainingAi(im, CTXP));
  for (const k of ['id', 'region', 'mode', 'role', 'savedAt', 'model', 'servedModels', 'promptVersion', 'responseIds', 'calls',
    'sourceSha256', 'sourcePixelSha256', 'image', 'stage1Raw', 'stage2Raw', 'stage2Original', 'rejected', 'needsManual', 'hiddenFrom', 'final']) {
    assert.ok(k in a, k);
  }
  assert.equal(a.id, 'L_3fa9c1d2_neutral');
  assert.equal(a.region, 'L');
  assert.equal(a.mode, 'single');
  assert.equal(a.role, 'neutral');
  assert.equal(a.savedAt, '2026-12-14T02:00:00.000Z');
  assert.equal(a.model, 'claude-opus-5-5');
  assert.equal(a.provider, 'anthropic');
  assert.deepEqual(a.servedModels, ['claude-opus-5-5']);
  assert.equal(a.promptVersion, '1');
  assert.deepEqual(a.responseIds, { stage1: 'msg_synth_1', stage2: 'msg_synth_2' });
  assert.deepEqual(a.calls.map(c => [c.stage, c.responseId]), [['stage1', 'msg_synth_1'], ['stage2', 'msg_synth_2']]);
  assert.equal(a.sourceSha256, 'f'.repeat(64));
  assert.equal(a.sourcePixelSha256, HASH);
  assert.deepEqual(a.image, { file: 'L_3fa9c1d2_neutral.png', width: 1240, height: 3408,
    sha256: PNG.sha256, pixelSha256: PNG.pixelSha256, pixelHashMethod: 'r-channel-v1',
    masks: [{ x0: 0, y0: 0, x1: 372, y1: 205 }],
    masksAtSave: [{ x0: 0, y0: 0, x1: 372, y1: 205 }, { x0: 500, y0: 600, x1: 700, y1: 800 }] });
  assert.equal(a.stage1Raw.suggestedS1Index, 7);
  assert.deepEqual(a.stage2Raw.bodies[3].superior, { anterior: { x: 5, y: 5 }, posterior: { x: 6, y: 5 } });
  assert.equal(a.stage2Original.bodies.length, 10);
  assert.equal(a.stage2Original.labels[7], 'S1');
  // 被驗證器拒絕的點：索引、AI 當時的命名、模型原本給的座標（驗證器已在 bodies 裡改成 null）
  assert.deepEqual(a.rejected, [{ index: 3, label: 'L2', modelOutput: a.stage2Raw.bodies[3] }]);
  assert.deepEqual(a.needsManual, { ai: ['L2'], final: ['L2'] });
  assert.equal(a.hiddenFrom, null);
  assert.deepEqual(a.final, { labels: plain(im.labels), reportText: 'Spondylosis of spine.', unchecked: ['側照：需人工補點 L1'] });
});

test('buildTrainingAi：醫師校正後，校正前快照仍是模型原本的點，與校正後 JSON 不同', () => {
  const im = lumbarIm();
  const modelPt = plain(im.bodies[4].sup.a);
  im.bodies[4].sup.a.x += 7;                  // 醫師拖曳 L3（index 4；S1 在 index 7）上終板前角
  im.bodies[3].sup = { a: pt(400, 310), p: pt(440, 310) };   // 醫師補齊被拒絕的 L2
  const a = plain(U.buildTrainingAi(im, CTXP));
  const d = plain(U.buildTrainingCorrected(im, 'now', 'L', PNG));
  assert.deepEqual(a.stage2Original.bodies[4].sup.a, modelPt);
  const l3 = d.vertebrae.find(v => v.name === 'L3');
  assert.deepEqual(l3.points.anteriorSuperior, { x: modelPt.x + 7, y: modelPt.y });
  assert.notDeepEqual(a.stage2Original.bodies[4].sup.a, l3.points.anteriorSuperior);
  assert.deepEqual(a.needsManual, { ai: ['L2'], final: [] });
  assert.deepEqual(a.stage2Original.bodies[3].sup, { a: null, p: null });
});

test('buildTrainingAi（頸椎、GPT）：OpenAI response id、醫師標示的看不到、needsManual', () => {
  const im = cervicalIm('flexion');
  im.hiddenFrom = 5;
  const a = plain(U.buildTrainingAi(im, { ...CTXP, region: 'C', mode: 'dynamic' }));
  assert.equal(a.id, 'C_abcdef01_flexion');
  assert.equal(a.region, 'C');
  assert.equal(a.mode, 'dynamic');
  assert.equal(a.provider, 'openai');
  assert.deepEqual(a.responseIds, { stage1: 'resp_synth_1', stage2: 'resp_synth_2' });
  assert.deepEqual(a.servedModels, ['gpt-6.3-astra-2026-12-11']);
  assert.deepEqual(a.hiddenFrom, { index: 5, label: 'C7' });
  assert.deepEqual(a.stage2Original.labels, LAB_C);
  assert.deepEqual(a.rejected, []);
  // lowestVisibleLevel 4（C6）：C7 下終板缺 → AI 當時不是必要節；醫師標示 C7 以下看不到 → 最後也沒有
  assert.deepEqual(a.needsManual, { ai: [], final: [] });
  assert.equal(a.image.file, 'C_abcdef01_flexion.png');
});

test('buildTrainingAi／buildTrainingCorrected：不含原始檔名、原檔 lastModified、API key（key 放進影像狀態與 ctx 也不會帶出）', () => {
  const FAKE_KEY = 'sk-ant-api03-FAKEKEYFORTESTS-0123456789abcdef', FAKE_OPENAI = 'sk-proj-FAKEOPENAIKEY-0123456789';
  const im = lumbarIm();
  Object.assign(im, { apiKey: FAKE_KEY, error: { detail: FAKE_KEY } });
  im.calls[0].request = { headers: { 'x-api-key': FAKE_KEY } };
  const ctx = { ...CTXP, apiKey: FAKE_OPENAI, openaiKey: FAKE_OPENAI };
  for (const s of [JSON.stringify(U.buildTrainingAi(im, ctx)), JSON.stringify(U.buildTrainingCorrected(im, 'now', 'L', PNG))]) {
    assert.ok(!s.includes(ORIGINAL_NAME));
    assert.ok(!s.includes('case99'));
    assert.ok(!s.includes('1700000000000'));
    assert.ok(!s.includes(FAKE_KEY));
    assert.ok(!s.includes(FAKE_OPENAI));
    assert.ok(!s.includes('FAKEKEY') && !s.includes('FAKEOPENAI'));
  }
});

test('buildTrainingAi：沒有快照（例如尚未完成）或沒有像素雜湊時回 null', () => {
  assert.equal(U.buildTrainingAi({ ...lumbarIm(), aiOriginal: null }, CTXP), null);
  const im = lumbarIm();
  im.imageInfo.pixelSha256 = null;
  assert.equal(U.buildTrainingAi(im, CTXP), null);
});

test('buildTrainingAi：沒有 responseId 的舊呼叫紀錄記為 null', () => {
  const im = lumbarIm();
  im.calls = im.calls.map(({ responseId, ...c }) => c);
  assert.deepEqual(plain(U.buildTrainingAi(im, CTXP).responseIds), { stage1: null, stage2: null });
});

// ---------- 覆蓋前的碰撞檢查（同 id、不同原圖）----------

test('trainingCollision：既有 ai/<id>.json 的 sourcePixelSha256 不同 → 不覆蓋；相同、空檔或沒有欄位 → 可覆蓋；壞檔 → 不覆蓋', () => {
  const im = lumbarIm();
  const same = JSON.stringify(U.buildTrainingAi(im, CTXP));
  assert.equal(U.trainingCollision(same, im), null);
  assert.equal(U.trainingCollision('', im), null);                       // 上次 createWritable 失敗留下的空檔
  assert.equal(U.trainingCollision(JSON.stringify({ id: 'x' }), im), null);
  assert.deepEqual(plain(U.trainingCollision(JSON.stringify({ sourcePixelSha256: '3fa9c1d2' + '0'.repeat(56) }), im)), { reason: 'different' });
  assert.deepEqual(plain(U.trainingCollision('{not json', im)), { reason: 'unreadable' });
});

// ---------- api-client：回應識別碼 ----------

const PARAMS = { model: 'claude-opus-5-5', effort: 'high', system: 'sys', content: [{ type: 'text', text: 'hi' }],
  schema: { type: 'object' }, maxTokens: 32000 };
const GPT_PARAMS = { ...PARAMS, model: 'gpt-6.3-astra' };
const fakeClaude = msg => ({ beta: { messages: { stream: () => ({ finalMessage: async () => msg }) } } });
const fakeOpenAI = res => ({ responses: { create: async () => res } });
const claudeMsg = over => ({ content: [{ type: 'text', text: '{"ok":true}' }], stop_reason: 'end_turn',
  usage: { input_tokens: 1, output_tokens: 1 }, model: 'claude-opus-5-5', ...over });
const openaiRes = over => ({ status: 'completed', model: 'gpt-6.3-astra', usage: {},
  output: [{ type: 'message', content: [{ type: 'output_text', text: '{"ok":true}' }] }], ...over });

test('callStage：回傳 responseId（Claude message id／OpenAI response id）；沒有時為 null', async () => {
  assert.equal((await A.callStage(fakeClaude(claudeMsg({ id: 'msg_01synthetic' })), PARAMS)).responseId, 'msg_01synthetic');
  assert.equal((await A.callStage(fakeClaude(claudeMsg()), PARAMS)).responseId, null);
  assert.equal((await A.callStage(fakeOpenAI(openaiRes({ id: 'resp_synthetic' })), GPT_PARAMS)).responseId, 'resp_synthetic');
  assert.equal((await A.callStage(fakeOpenAI(openaiRes()), GPT_PARAMS)).responseId, null);
});
