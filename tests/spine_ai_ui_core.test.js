'use strict';

// spine-ai-report.html 的 ui-core（頁面用的純函式：影像規劃、請求內容、needsManual、報告組裝）測試。
// 期望值來自 llm_eval/run_two_stage.py 與 llm_eval/imaging.py（Python 參考實作）。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { extractScriptById } = require('./html_script_harness');

const pagePath = path.join(__dirname, '..', 'spine-ai-report.html');
const ctx = { module: { exports: {} } };
vm.createContext(ctx);
for (const id of ['pipeline-core', 'rules-core', 'report-core']) vm.runInContext(extractScriptById(pagePath, id), ctx);
const P = vm.runInContext('PipelineCore', ctx);
vm.runInContext(extractScriptById(pagePath, 'ui-core'), ctx);
const U = ctx.module.exports;
const prompts = JSON.parse(extractScriptById(pagePath, 'pipeline-prompts'));
const plain = v => JSON.parse(JSON.stringify(v));
const pt = (x, y) => ({ x, y });

// ---------- 遮罩 ----------

test('defaultMasksPx：相對座標轉原圖整數像素（起點 floor、終點 ceil，同 imaging.apply_masks）', () => {
  assert.deepEqual(plain(U.defaultMasksPx(prompts.maskDefaults, 1240, 3408)), [
    { x0: 0, y0: 0, x1: 372, y1: 205 },     // 0.06*3408 = 204.48 → ceil 205
    { x0: 0, y0: 3237, x1: 372, y1: 3408 }, // 0.95*3408 = 3237.6 → floor 3237
  ]);
  assert.deepEqual(plain(U.defaultMasksPx([{ x0: 0.5, y0: 0.5, x1: 0.5, y1: 0.9 }], 100, 100)), []);
});

test('normalizeRect：任意拖曳方向 → 正規化、裁在影像內的整數框', () => {
  assert.deepEqual(plain(U.normalizeRect(50.6, 80.2, 10.4, 20.9, 100, 100)), { x0: 10, y0: 20, x1: 51, y1: 81 });
  assert.deepEqual(plain(U.normalizeRect(-5, -5, 500, 500, 100, 60)), { x0: 0, y0: 0, x1: 100, y1: 60 });
  assert.equal(U.maskAt([{ x0: 0, y0: 0, x1: 10, y1: 10 }, { x0: 5, y0: 5, x1: 20, y1: 20 }], 7, 7), 1);
  assert.equal(U.maskAt([{ x0: 0, y0: 0, x1: 10, y1: 10 }], 30, 30), -1);
});

// ---------- 影像規劃（尺寸、縮放、格線）----------

test('stage1Plan：全景＋兩張錨點，box／zoom／輸出尺寸與 run_two_stage.stage1_images 相同', () => {
  const cases = [
    [1240, 3408, [['panorama', [0, 0, 1240, 3408], 0.755645161, [937, 2575], 200, false],
      ['lumbosacral', [0, 1874, 1240, 3408], 1, [1240, 1534], 100, true],
      ['thoracolumbar', [0, 0, 1240, 1534], 1, [1240, 1534], 100, true]]],
    [1744, 3408, [['panorama', [0, 0, 1744, 3408], 0.755733945, [1318, 2575], 200, false],
      ['lumbosacral', [0, 1874, 1744, 3408], 1, [1744, 1534], 100, true],
      ['thoracolumbar', [0, 0, 1744, 1534], 1, [1744, 1534], 100, true]]],
    [800, 600, [['panorama', [0, 0, 800, 600], 1, [800, 600], 200, false],
      ['lumbosacral', [0, 330, 800, 600], 1, [800, 270], 100, true],
      ['thoracolumbar', [0, 0, 800, 270], 1, [800, 270], 100, true]]],
  ];
  for (const [W, H, want] of cases) {
    const plan = U.stage1Plan(W, H, prompts.anchorCrops);
    assert.equal(plan.length, 3);
    plan.forEach((p, i) => {
      const [name, box, zoom, size, step, stretch] = want[i];
      assert.equal(p.name, name);
      assert.deepEqual(plain(p.box), box);
      assert.ok(Math.abs(p.zoom - zoom) < 1e-8, `${W}x${H} ${name} zoom ${p.zoom}`);
      assert.deepEqual([p.outW, p.outH], size);
      assert.equal(p.step, step);
      assert.equal(p.stretch, stretch);
      assert.ok(U.fitsApi(p.outW, p.outH));
    });
  }
});

test('stage2Plan：每個 crop 的 zoom 與輸出尺寸同 run_two_stage.stage2_images', () => {
  const bodies = [];
  for (let i = 0; i < 8; i++) bodies.push({ index: i, bbox: [400, 100 + i * 120, 600, 200 + i * 120] });
  const boxes = P.stage2CropBoxes(bodies, 1240, 3408);
  const plan = U.stage2Plan(boxes);
  assert.equal(plan.length, boxes.length);
  assert.deepEqual(plain(plan.slice(0, 3).map(p => [p.name, p.box, p.zoom, p.outW, p.outH, p.step, p.stretch])), [
    ['crop_top', [300, 50, 700, 150], 2, 800, 200, 25, true],
    ['crop_0-1', [300, 150, 700, 270], 2, 800, 240, 25, true],
    ['crop_1-2', [300, 270, 700, 390], 2, 800, 240, 25, true],
  ]);
  assert.equal(plan[1].crop.key, '0-1');
});

test('stage2Plan：大 crop 受 1400 長邊與 API 上限夾住；寬或高為 0 時拋錯', () => {
  const [p] = U.stage2Plan([{ key: 'top', upperIndex: null, lowerIndex: 0, box: [0, 0, 1000, 2800] }]);
  assert.ok(p.zoom <= 0.5 + 1e-12);
  assert.ok(U.fitsApi(p.outW, p.outH));
  assert.throws(() => U.stage2Plan([{ key: '0-1', upperIndex: 0, lowerIndex: 1, box: [10, 10, 10, 50] }]), /0-1/);
});

test('renderSize／gridTicks／gridFontSize 同 imaging.render_grid', () => {
  assert.deepEqual(plain(U.renderSize([0, 0, 1240, 3408], 2575 / 3408)), [936, 2575]);
  assert.deepEqual(plain(U.renderSize([10, 10, 20, 20], 0.01)), [1, 1]);
  assert.deepEqual(plain(U.gridTicks(0, 1240, 200)), [200, 400, 600, 800, 1000, 1200]);
  assert.deepEqual(plain(U.gridTicks(300, 400, 25)), [325, 350, 375]); // 起點剛好在格線上不畫
  assert.deepEqual(plain(U.gridTicks(310, 360, 25)), [325, 350]);
  assert.equal(U.gridFontSize(25, 2, 2), 15);     // round(15.0)
  assert.equal(U.gridFontSize(200, 0.7556, 0.7556), 22); // 上限 22
  assert.equal(U.gridFontSize(25, 1, 1), 11);     // round(7.5)=8 → 下限 11
  assert.equal(U.gridFontSize(50, 1, 1), 15);     // round(15.0)
  assert.equal(U.gridFontSize(25, 1.7, 1.7), 13); // round(12.75)
});

test('fitsApi 與 Python fits_api 相同', () => {
  assert.equal(U.fitsApi(1240, 3408), false);
  assert.equal(U.fitsApi(937, 2575), true);
  assert.equal(U.fitsApi(2576, 100), true);
  assert.equal(U.fitsApi(2577, 100), false);
});

// ---------- contrast stretch ----------

test('luma：PIL convert("L") 的 ITU-R 601 整數公式', () => {
  assert.equal(U.luma(100, 100, 100), 100);
  assert.equal(U.luma(255, 255, 255), 255);
  assert.equal(U.luma(255, 0, 0), 76);
  assert.equal(U.luma(0, 255, 0), 150);
  assert.equal(U.luma(0, 0, 255), 29);
});

test('stretchLut：與 numpy 版 contrast_stretch 逐值相同（> 0 像素算百分位、不足 1% 用全部、平坦回 null）', () => {
  const fx = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'contrast_stretch_cases.json'), 'utf8'));
  for (const c of fx.cases) {
    const lut = U.stretchLut(c.hist);
    if (c.flat) { assert.equal(lut, null, c.name); continue; }
    for (const [k, v] of Object.entries(c.lut)) assert.equal(lut[Number(k)], v, `${c.name} gray ${k}`);
  }
});

test('percentileFromHist：numpy 線性內插', () => {
  const hist = new Array(256).fill(0);
  hist[10] = 1; hist[20] = 1; hist[30] = 1; hist[40] = 1;
  assert.equal(U.percentileFromHist(hist, 0, 50), 25);
  assert.ok(Math.abs(U.percentileFromHist(hist, 0, 1) - 10.3) < 1e-9);
  assert.ok(Math.abs(U.percentileFromHist(hist, 0, 99) - 39.7) < 1e-9);
  assert.equal(U.percentileFromHist(hist, 15, 50), 30); // 只看 >= 15 的值：20,30,40
});

// ---------- 請求內容 ----------

test('imageBlock：base64 PNG + oversized_image error', () => {
  assert.deepEqual(plain(U.imageBlock('QUJD')), { type: 'image',
    source: { type: 'base64', media_type: 'image/png', data: 'QUJD' }, transformations: { oversized_image: 'error' } });
});

test('stage2CropText 與 run_two_stage.crop_text 逐字相同', () => {
  assert.equal(U.stage2CropText({ key: 'top', upperIndex: null, lowerIndex: 0, box: [300, 50, 700, 150] }, 'left'),
    'Crop top: superior endplate of body 0. Original-image pixel range x 300-700, y 50-150. Anterior is on the left side of the image.');
  assert.equal(U.stage2CropText({ key: '0-1', upperIndex: 0, lowerIndex: 1, box: [300, 150, 700, 270] }, 'right'),
    'Crop 0-1: inferior endplate of body 0 and superior endplate of body 1. Original-image pixel range x 300-700, y 150-270. Anterior is on the right side of the image.');
});

test('buildStage1Content：全景 → 腰薦 → 胸腰，最後是 user 文字', () => {
  const c = plain(U.buildStage1Content(['P', 'L', 'T'], prompts.stage1.user));
  assert.deepEqual(c.map(b => b.type), ['image', 'image', 'image', 'text']);
  assert.deepEqual(c.slice(0, 3).map(b => b.source.data), ['P', 'L', 'T']);
  assert.equal(c[3].text, prompts.stage1.user);
  assert.throws(() => U.buildStage1Content(['P', 'L'], 'x'));
});

test('buildStage2Content：user 文字在前，每張 crop 先文字後影像；anterior 只有 right／left', () => {
  const crops = [{ key: 'top', upperIndex: null, lowerIndex: 0, box: [1, 2, 3, 4] },
    { key: '0-1', upperIndex: 0, lowerIndex: 1, box: [5, 6, 7, 8] }];
  const c = plain(U.buildStage2Content(prompts.stage2.user, crops.map((crop, i) => ({ crop, b64: 'B' + i })), 'right'));
  assert.deepEqual(c.map(b => b.type), ['text', 'text', 'image', 'text', 'image']);
  assert.equal(c[0].text, prompts.stage2.user);
  assert.match(c[1].text, /^Crop top: .* Anterior is on the right side/);
  assert.equal(c[2].source.data, 'B0');
  assert.match(c[3].text, /^Crop 0-1: /);
  const c2 = plain(U.buildStage2Content('u', [{ crop: crops[0], b64: 'x' }], 'weird'));
  assert.match(c2[1].text, /left side/);
});

test('stageParams：effort／system／schema 來自 prompts，max_tokens 第 1 階段 32000、第 2 階段 16000', () => {
  const s1 = U.stageParams(prompts, 'stage1', 'claude-sonnet-5-5', ['c']);
  assert.equal(s1.model, 'claude-sonnet-5-5');
  assert.equal(s1.effort, prompts.effort.stage1);
  assert.equal(s1.system, prompts.stage1.system);
  assert.equal(s1.schema, prompts.stage1.schema);
  assert.equal(s1.maxTokens, 32000);
  assert.equal(U.stageParams(prompts, 'stage2', 'claude-opus-5-5', []).maxTokens, 16000);
  assert.equal(U.DEFAULT_MODEL, 'claude-opus-5-6');
  assert.deepEqual(plain(U.MODELS.map(m => m.id)), ['claude-opus-5-6', 'claude-opus-5-5', 'claude-sonnet-5-5', 'gpt-6.3-astra']);
});

// ---------- 椎體、命名、needsManual、報告 ----------

// 10 節矩形椎體，前方朝左；index 7 = S1（T11..S2）
function makeBodies(n = 10) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const y = 100 + i * 70;
    out.push({ index: i, bbox: [400, y, 440, y + 50],
      sup: { a: pt(400, y), p: pt(440, y) }, inf: { a: pt(400, y + 50), p: pt(440, y + 50) }, uncertain: [] });
  }
  return out;
}
const QUAL = { spondylosis: true, facetArthrosis: 'none', baastrup: false, boneDensity: 'normal',
  degenerativeEndplateChange: false, hardware: [{ description: 'interbody cage', bodyIndices: [5, 6] }],
  vertebroplastyBodyIndices: [3], aorticCalcification: false, otherIncidental: [] };

test('requiredCorners：T12 只要下終板、S1 只要上終板、L1–L5 四角', () => {
  assert.deepEqual(plain(U.requiredCorners('T12')), [['inf', 'a'], ['inf', 'p']]);
  assert.deepEqual(plain(U.requiredCorners('S1')), [['sup', 'a'], ['sup', 'p']]);
  assert.equal(U.requiredCorners('L3').length, 4);
  assert.deepEqual(plain(U.requiredCorners('T11')), []);
});

test('computeNeedsManual：必要角點有 null 的節段名（依 T12→S1 排序）', () => {
  const b = makeBodies();
  const labels = P.assignLabels(b.length, 7, 'S1');
  b[4].sup.p = null;            // L3
  b[7].inf.a = null;            // S1 下終板不需要
  b[1].sup.a = null;            // T12 上終板不需要
  b[0].inf.a = null;            // T11 不在報告範圍
  b[6].inf.p = null;            // L5
  assert.deepEqual(plain(U.computeNeedsManual(P.toLevels(b, labels))), ['L3', 'L5']);
  b[1].inf.p = null;
  b[7].sup.a = null;
  assert.deepEqual(plain(U.computeNeedsManual(P.toLevels(b, labels))), ['T12', 'L3', 'L5', 'S1']);
});

test('qualitativeToLevels：bodyIndices → 節段名；null 名稱與超出範圍的 index 丟掉；instrumentedLevels 為 hardware 聯集', () => {
  const labels = P.assignLabels(10, 7, 'S1');
  const { qualitative, instrumentedLevels } = U.qualitativeToLevels(QUAL, labels);
  assert.deepEqual(plain(qualitative.hardware), [{ description: 'interbody cage', levels: ['L4', 'L5'] }]);
  assert.deepEqual(plain(qualitative.vertebroplastyLevels), ['L2']);
  assert.equal(qualitative.spondylosis, true);
  assert.ok(!('vertebroplastyBodyIndices' in qualitative));
  assert.deepEqual(plain(instrumentedLevels), ['L4', 'L5']);
  // 改名後跟著平移
  const shifted = U.qualitativeToLevels(QUAL, P.assignLabels(10, 6, 'S1'));
  assert.deepEqual(plain(shifted.qualitative.hardware[0].levels), ['L5', 'S1']);
  // 超出 LABEL_ORDER（null）與不存在的 index
  const odd = U.qualitativeToLevels({ ...QUAL, hardware: [{ description: 'x', bodyIndices: [0, 42, -1] }],
    vertebroplastyBodyIndices: [99] }, P.assignLabels(10, 9, 'L4'));
  assert.deepEqual(plain(odd.qualitative.hardware), [{ description: 'x', levels: [] }]);
  assert.deepEqual(plain(odd.qualitative.vertebroplastyLevels), []);
  assert.deepEqual(plain(U.qualitativeToLevels(null, labels).qualitative.hardware), []);
});

test('mergeQualitative：布林取 OR、骨密度取較嚴重、facet 取較廣、清單聯集去重', () => {
  const a = { spondylosis: false, facetArthrosis: 'lowerLumbar', baastrup: false, boneDensity: 'diminished',
    degenerativeEndplateChange: true, hardware: [{ description: 'interbody cage', levels: ['L4', 'L5'] }],
    vertebroplastyLevels: ['L2'], aorticCalcification: false, otherIncidental: ['Cholelithiasis'] };
  const b = { spondylosis: true, facetArthrosis: 'none', baastrup: true, boneDensity: 'osteopenic',
    degenerativeEndplateChange: false, hardware: [{ description: 'Interbody cage', levels: ['L5', 'S1'] }],
    vertebroplastyLevels: ['L2', 'L3'], aorticCalcification: true, otherIncidental: ['cholelithiasis.', 'Renal stone'] };
  const m = plain(U.mergeQualitative([a, b]));
  assert.equal(m.spondylosis, true);
  assert.equal(m.baastrup, true);
  assert.equal(m.degenerativeEndplateChange, true);
  assert.equal(m.aorticCalcification, true);
  assert.equal(m.boneDensity, 'osteopenic');
  assert.equal(m.facetArthrosis, 'lowerLumbar');
  assert.deepEqual(m.hardware, [{ description: 'interbody cage', levels: ['L4', 'L5', 'S1'] }]);
  assert.deepEqual(m.vertebroplastyLevels, ['L2', 'L3']);
  assert.deepEqual(m.otherIncidental, ['Cholelithiasis', 'Renal stone']);
  assert.equal(U.mergeQualitative([{ ...a, facetArthrosis: 'lumbar' }, b]).facetArthrosis, 'lumbar');
  assert.deepEqual(plain(U.mergeQualitative([a])), plain(a));
});

test('composeReport（單張）：無缺點時有 No definite compression fracture；缺點時沒有且回報 needsManual', () => {
  const b = makeBodies();
  const img = { role: 'neutral', bodies: b, labels: P.assignLabels(b.length, 7, 'S1'), stage1: { qualitative: QUAL } };
  const r = U.composeReport({ mode: 'single', images: [img] });
  const lines = r.text.split('\n');
  assert.equal(lines[0], 'L-S Spine (Lat.):');
  assert.ok(lines.includes('No definite compression fracture.'));
  assert.ok(lines.includes('Status post L2 vertebroplasty.'));
  assert.ok(lines.includes('Status post L4-L5 interbody cage.'));
  assert.ok(lines.includes('Spondylosis of spine.'));
  assert.deepEqual(plain(r.needsManual), [[]]);
  b[3].sup.a = null; // L2
  const r2 = U.composeReport({ mode: 'single', images: [img] });
  assert.ok(!r2.text.includes('No definite compression fracture.'));
  assert.deepEqual(plain(r2.needsManual), [['L2']]);
});

test('composeReport：改名只改 labels，點位不動，報告跟著換節段名', () => {
  const b = makeBodies();
  const before = JSON.stringify(b);
  const img = { role: 'neutral', bodies: b, labels: P.assignLabels(b.length, 6, 'S1'), stage1: { qualitative: QUAL } };
  const r = U.composeReport({ mode: 'single', images: [img] });
  assert.ok(r.text.includes('Status post L3 vertebroplasty.'));
  assert.ok(r.text.includes('Status post L5-S1 interbody cage.'));
  assert.equal(JSON.stringify(b), before);
});

test('composeReport（兩張）：dynamic 標題、qualitative 合併', () => {
  const f = { role: 'flexion', bodies: makeBodies(), labels: P.assignLabels(10, 7, 'S1'), stage1: { qualitative: { ...QUAL, aorticCalcification: true } } };
  const e = { role: 'extension', bodies: makeBodies(), labels: P.assignLabels(10, 7, 'S1'), stage1: { qualitative: QUAL } };
  const r = U.composeReport({ mode: 'dynamic', images: [f, e] });
  const lines = r.text.split('\n');
  assert.equal(lines[0], 'L-S Spine (Flex.+Ext.):');
  assert.ok(lines.includes('No obvious hypermobility.'));
  assert.ok(lines.includes('Intimal calcification of aorta.'));
  assert.deepEqual(plain(r.analyses.map(a => a.mode)), ['flexion', 'extension']);
});

test('allConfirmed：每張都已完成且已確認節數', () => {
  assert.equal(U.allConfirmed([]), false);
  assert.equal(U.allConfirmed([{ status: 'done', confirmed: true }]), true);
  assert.equal(U.allConfirmed([{ status: 'done', confirmed: true }, { status: 'done', confirmed: false }]), false);
  assert.equal(U.allConfirmed([{ status: 'failed', confirmed: true }]), false);
});

test('buildExport：v2.3 帶 imageInfo、醫師確認時間、hardware 註記，點位不含中點', () => {
  const b = makeBodies();
  const info = { filename: 'x.png', width: 1240, height: 3408, size: 1, lastModified: 2, sha256: 'a', pixelSha256: 'b', pixelHashMethod: 'r-channel-v1' };
  const img = { role: 'neutral', bodies: b, labels: P.assignLabels(10, 7, 'S1'), stage1: { qualitative: QUAL },
    imageInfo: info, confirmed: true, confirmedAt: '2026-12-13T00:00:00.000Z' };
  img.model = 'claude-opus-5-5';
  img.calls = [{ stage: 'stage1', model: 'claude-opus-5-5' }, { stage: 'stage2', model: 'claude-opus-5-5' }];
  const d = plain(U.buildExport(img, '2026-12-13T01:00:00.000Z'));
  assert.equal(d.version, '2.3');
  assert.deepEqual(d.imageInfo, info);
  assert.equal(d.annotationReview.physicianReviewed, true);
  assert.equal(d.annotationReview.reviewedAt, '2026-12-13T00:00:00.000Z');
  assert.equal(d.annotationReview.method, 'Claude two-stage (claude-opus-5-5)');
  assert.equal(d.caseFlags.hasImplant, true);
  assert.equal(d.caseFlags.implantNote, 'interbody cage');
  assert.deepEqual(d.vertebrae.map(v => v.name), ['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']);
  assert.ok(d.vertebrae.every(v => v.hasMiddlePoints === false));
  assert.equal(d.exportDate, '2026-12-13T01:00:00.000Z');
  assert.deepEqual(d.annotationReview.servedModels, ['claude-opus-5-5']);
});

test('buildExport：method 取該張影像自己的 im.model；servedModels 記錄實際回應的模型（含備援）', () => {
  const img = { role: 'flexion', bodies: makeBodies(), labels: P.assignLabels(10, 7, 'S1'), stage1: { qualitative: QUAL },
    imageInfo: null, confirmed: true, confirmedAt: 't', model: 'claude-sonnet-5-5',
    calls: [{ stage: 'stage1', model: 'claude-sonnet-5-5' }, { stage: 'stage2', model: 'claude-sonnet-5' }] };
  const d = plain(U.buildExport(img, 'now'));
  assert.equal(d.annotationReview.method, 'Claude two-stage (claude-sonnet-5-5)');
  assert.deepEqual(d.annotationReview.servedModels, ['claude-sonnet-5-5', 'claude-sonnet-5']);
});

test('modelOptionText：下拉選單文字；只有 DEFAULT_MODEL 帶「預設」', () => {
  const texts = plain(U.MODELS.map(m => U.modelOptionText(m)));
  assert.deepEqual(texts, ['Claude Opus 5.6（預設，試用中）', 'Claude Opus 5.5（前一版，可切回）',
    'Claude Sonnet 5.5（較快、較便宜）', 'GPT-6.3 Astra（OpenAI）']);
  const marked = U.MODELS.filter(m => U.modelOptionText(m).includes('預設'));
  assert.deepEqual(plain(marked.map(m => m.id)), [U.DEFAULT_MODEL]);
  assert.equal(U.modelOptionText({ id: 'x', label: 'X' }), 'X');
});

test('MODELS：第四個選項為 GPT-6.3 Astra（OpenAI）；modelProvider 依 id 分流', () => {
  assert.deepEqual(plain(U.MODELS.map(m => m.id)), ['claude-opus-5-6', 'claude-opus-5-5', 'claude-sonnet-5-5', 'gpt-6.3-astra']);
  assert.equal(U.MODELS[3].label, 'GPT-6.3 Astra');
  assert.equal(U.DEFAULT_MODEL, 'claude-opus-5-6');
  for (const m of U.MODELS) assert.equal(U.modelProvider(m.id), m.provider, m.id);
  assert.equal(U.modelProvider('gpt-6.3-astra'), 'openai');
  assert.equal(U.modelProvider('claude-opus-5-5'), 'anthropic');
});

test('buildExport：GPT 跑的影像 method 標為 GPT two-stage，servedModels 記錄實際回應的模型', () => {
  const img = { role: 'neutral', bodies: makeBodies(), labels: P.assignLabels(10, 7, 'S1'), stage1: { qualitative: QUAL },
    imageInfo: null, confirmed: true, confirmedAt: 't', model: 'gpt-6.3-astra',
    calls: [{ stage: 'stage1', model: 'gpt-6.3-astra' }, { stage: 'stage2', model: 'gpt-6.3-astra' }] };
  const d = plain(U.buildExport(img, 'now'));
  assert.equal(d.annotationReview.method, 'GPT two-stage (gpt-6.3-astra)');
  assert.deepEqual(d.annotationReview.servedModels, ['gpt-6.3-astra']);
});

test('modelMismatchNote：兩張影像要求的模型不同時給一行提醒；相同或只有一張時為空', () => {
  assert.equal(U.modelMismatchNote([{ role: 'flexion', model: 'claude-opus-5-5' }, { role: 'extension', model: 'gpt-6.3-astra' }]),
    '兩張影像使用不同模型：Flexion claude-opus-5-5、Extension gpt-6.3-astra。');
  assert.equal(U.modelMismatchNote([{ role: 'flexion', model: 'gpt-6.3-astra' }, { role: 'extension', model: 'gpt-6.3-astra' }]), '');
  assert.equal(U.modelMismatchNote([{ role: 'neutral', model: 'gpt-6.3-astra' }]), '');
  assert.equal(U.modelMismatchNote([{ role: 'flexion', model: 'gpt-6.3-astra' }, { role: 'extension', model: null }]), '');
  assert.equal(U.modelMismatchNote([]), '');
});

test('otherServedModels：OpenAI 帶日期後綴的 snapshot id 不算備援；Claude 維持完全比對', () => {
  assert.deepEqual(plain(U.otherServedModels({ model: 'gpt-6.3-astra',
    calls: [{ model: 'gpt-6.3-astra-2026-12-11' }, { model: 'gpt-6.3-astra-20261211' }, { model: 'gpt-6.3-astra' }] })), []);
  assert.deepEqual(plain(U.otherServedModels({ model: 'gpt-6.3-astra', calls: [{ model: 'gpt-6.3-astra-mini' }, { model: 'gpt-6-astra' }] })),
    ['gpt-6.3-astra-mini', 'gpt-6-astra']);
  assert.deepEqual(plain(U.otherServedModels({ model: 'claude-sonnet-5-5', calls: [{ model: 'claude-sonnet-5-5-20260101' }] })),
    ['claude-sonnet-5-5-20260101']);
  assert.equal(U.sameServedModel('gpt-6.3-astra-2026-12-11', 'gpt-6.3-astra'), true);
  assert.equal(U.sameServedModel('gpt-6.3-astra-x', 'gpt-6.3-astra'), false);
});

test('otherServedModels：只列出與該張要求模型不同的實際回應模型', () => {
  assert.deepEqual(plain(U.otherServedModels({ model: 'claude-opus-5-5',
    calls: [{ model: 'claude-opus-5-5' }, { model: 'claude-opus-5' }, { model: 'claude-opus-5' }, { model: null }] })), ['claude-opus-5']);
  assert.deepEqual(plain(U.otherServedModels({ model: 'claude-sonnet-5-5', calls: [{ model: 'claude-sonnet-5-5' }] })), []);
  assert.deepEqual(plain(U.otherServedModels({ calls: [] })), []);
  assert.deepEqual(plain(U.servedModels([{ model: 'a' }, { model: 'b' }, { model: 'a' }, {}])), ['a', 'b']);
});

// ---------- R21a：遮罩覆蓋 ----------

test('maskCoverage：預設區域被完整覆蓋才算 complete（多個遮罩拼起來也可以）', () => {
  const W = 1000, H = 2000, defs = prompts.maskDefaults;
  const dflt = U.defaultMasksPx(defs, W, H);
  assert.deepEqual(plain(U.maskCoverage(dflt, defs, W, H)), { complete: true, uncovered: [] });
  // 刪掉左下
  assert.deepEqual(plain(U.maskCoverage([dflt[0]], defs, W, H)), { complete: false, uncovered: [1] });
  // 縮小左上
  const shrunk = [{ ...dflt[0], x1: dflt[0].x1 - 1 }, dflt[1]];
  assert.deepEqual(plain(U.maskCoverage(shrunk, defs, W, H)), { complete: false, uncovered: [0] });
  // 兩塊拼起來覆蓋左上、再加更大的一塊蓋住左下
  const a = dflt[0];
  const pieces = [{ x0: 0, y0: 0, x1: 150, y1: a.y1 }, { x0: 150, y0: 0, x1: a.x1, y1: a.y1 }, { x0: 0, y0: 1500, x1: 1000, y1: 2000 }];
  assert.deepEqual(plain(U.maskCoverage(pieces, defs, W, H)), { complete: true, uncovered: [] });
  // 拼起來中間留一條縫
  const gap = [{ x0: 0, y0: 0, x1: 150, y1: a.y1 }, { x0: 151, y0: 0, x1: a.x1, y1: a.y1 }, dflt[1]];
  assert.deepEqual(plain(U.maskCoverage(gap, defs, W, H)), { complete: false, uncovered: [0] });
  assert.deepEqual(plain(U.maskCoverage([], defs, W, H)), { complete: false, uncovered: [0, 1] });
  assert.equal(U.MASK_CONFIRM_TEXT, '遮罩未完整覆蓋預設的病歷號／日期區域，仍要送出嗎？');
});

// ---------- R21b：醫師改過的報告不可被默默清掉 ----------

test('reportView：未確認且沒改過 → 清空唯讀；確認後產生報告', () => {
  assert.deepEqual(plain(U.reportView({ ready: false, dirty: false, currentText: 'x', generatedText: null })),
    { text: '', readOnly: true, dirty: false, carried: false, notice: 'none', showRegen: false, showKeep: false, copyEnabled: false, exportEnabled: false });
  assert.deepEqual(plain(U.reportView({ ready: true, dirty: false, currentText: '', generatedText: 'R' })),
    { text: 'R', readOnly: false, dirty: false, carried: false, notice: 'none', showRegen: false, showKeep: false, copyEnabled: true, exportEnabled: true });
});

test('reportView：已確認且醫師改過、與重算結果不同 → 保留文字並提示可重新產生', () => {
  assert.deepEqual(plain(U.reportView({ ready: true, dirty: true, currentText: 'edited', generatedText: 'R2' })),
    { text: 'edited', readOnly: false, dirty: true, carried: false, notice: 'changed', showRegen: true, showKeep: false, copyEnabled: true, exportEnabled: true });
  // 改過但剛好與重算結果相同 → 不再算手動修改
  assert.equal(U.reportView({ ready: true, dirty: true, currentText: 'R2', generatedText: 'R2' }).dirty, false);
});

test('reportView：閘門關閉（取消確認、改名、重試）時醫師改過的報告保留，標示可能過時，仍不可複製匯出', () => {
  const v = plain(U.reportView({ ready: false, dirty: true, currentText: 'edited', generatedText: null }));
  assert.deepEqual(v, { text: 'edited', readOnly: false, dirty: true, carried: false, notice: 'outdated', showRegen: false, showKeep: false, copyEnabled: false, exportEnabled: false });
  // 重新確認後：仍保留手動文字，提示可重新產生
  const v2 = plain(U.reportView({ ready: true, dirty: v.dirty, currentText: v.text, generatedText: 'R3' }));
  assert.equal(v2.text, 'edited');
  assert.equal(v2.showRegen, true);
  // 醫師把文字清空：視為沒有需要保留的內容
  assert.equal(U.reportView({ ready: false, dirty: true, currentText: '  \n', generatedText: null }).dirty, false);
});

// ---------- C1：換影像／換模式／整批重跑時，上一份手動修改的報告 ----------

test('studyChangeReport：沒有手動修改 → 不詢問', () => {
  let asked = 0;
  const ask = () => { asked++; return true; };
  assert.deepEqual(plain(U.studyChangeReport({ dirty: false, carried: false, currentText: 'R' }, ask)),
    { asked: false, discard: false, dirty: false, carried: false });
  // dirty 但文字是空的：沒有東西要保留
  assert.deepEqual(plain(U.studyChangeReport({ dirty: true, carried: false, currentText: ' \n' }, ask)),
    { asked: false, discard: true, dirty: false, carried: false });
  assert.equal(asked, 0);
});

test('studyChangeReport：有手動修改 → confirm；確定＝清除，取消＝保留但標成上一份（carried）', () => {
  const msgs = [];
  const yes = U.studyChangeReport({ dirty: true, carried: false, currentText: 'edited A' }, m => { msgs.push(m); return true; });
  assert.deepEqual(plain(yes), { asked: true, discard: true, dirty: false, carried: false });
  assert.equal(msgs[0], U.REPORT_DISCARD_TEXT);
  assert.ok(/清除上一份手動修改的報告/.test(U.REPORT_DISCARD_TEXT));
  const no = U.studyChangeReport({ dirty: true, carried: false, currentText: 'edited A' }, () => false);
  assert.deepEqual(plain(no), { asked: true, discard: false, dirty: true, carried: true });
  // 已經是 carried 的再換一次影像：再問一次
  let n = 0;
  U.studyChangeReport({ dirty: true, carried: true, currentText: 'edited A' }, () => { n++; return false; });
  assert.equal(n, 1);
});

test('reportView：carried（上一份檢查的手動報告）→ 不論是否確認都不可複製匯出；確認後可重新產生或明確保留', () => {
  const before = plain(U.reportView({ ready: false, dirty: true, carried: true, currentText: 'edited A', generatedText: null }));
  assert.deepEqual(before, { text: 'edited A', readOnly: false, dirty: true, carried: true, notice: 'carried', showRegen: false, showKeep: false, copyEnabled: false, exportEnabled: false });
  const after = plain(U.reportView({ ready: true, dirty: true, carried: true, currentText: 'edited A', generatedText: 'R(B)' }));
  assert.deepEqual(after, { text: 'edited A', readOnly: false, dirty: true, carried: true, notice: 'carried', showRegen: true, showKeep: true, copyEnabled: false, exportEnabled: false });
  // 醫師繼續打字：仍是 carried
  assert.equal(U.reportView({ ready: true, dirty: true, carried: true, currentText: 'edited A + more', generatedText: 'R(B)' }).copyEnabled, false);
  // 按「保留為本次報告」（carried=false）→ 一般的手動修改狀態，可複製
  const kept = plain(U.reportView({ ready: true, dirty: true, carried: false, currentText: 'edited A', generatedText: 'R(B)' }));
  assert.equal(kept.notice, 'changed');
  assert.equal(kept.copyEnabled, true);
  // 按「重新產生報告」（dirty=false、carried=false）→ 本次檢查的報告
  const regen = plain(U.reportView({ ready: true, dirty: false, carried: false, currentText: 'edited A', generatedText: 'R(B)' }));
  assert.equal(regen.text, 'R(B)');
  assert.equal(regen.copyEnabled, true);
  // 文字清空不解除 carried；再復原（Ctrl+Z）回上一份文字仍不可複製
  const emptied = plain(U.reportView({ ready: true, dirty: true, carried: true, currentText: '', generatedText: 'R(B)' }));
  assert.equal(emptied.carried, true);
  assert.equal(emptied.copyEnabled, false);
  const undone = plain(U.reportView({ ready: true, dirty: emptied.dirty, carried: emptied.carried, currentText: 'edited A', generatedText: 'R(B)' }));
  assert.equal(undone.carried, true);
  assert.equal(undone.copyEnabled, false);
  assert.equal(U.reportView({ ready: false, dirty: true, carried: true, currentText: '', generatedText: null }).carried, true);
  // 文字剛好等於本次產生的報告 → 不再算 carried
  assert.equal(U.reportView({ ready: true, dirty: true, carried: true, currentText: 'R(B)', generatedText: 'R(B)' }).copyEnabled, true);
});

test('baseName：去掉副檔名與路徑', () => {
  assert.equal(U.baseName('C:\\a\\b\\img01.PNG'), 'img01');
  assert.equal(U.baseName('scan.v2.jpg'), 'scan.v2');
  assert.equal(U.baseName(''), 'spine');
  assert.equal(U.baseName(null), 'spine');
});

// ---------- 點選 ----------

test('nearestCorner：最近的角點（含 null 略過）且在距離內', () => {
  const b = makeBodies(3);
  b[1].sup.a = null;
  assert.deepEqual(plain(U.nearestCorner(b, 441, 172, 5)), { pos: 1, end: 'sup', side: 'p', dist: Math.hypot(1, 2) });
  assert.equal(U.nearestCorner(b, 401, 171, 2), null); // sup.a 是 null，其他點太遠
  assert.equal(U.nearestCorner(b, 1000, 1000, 5), null);
});

test('bodyAt：點在 bbox 內時回傳該節（重疊時取中心最近）', () => {
  const b = makeBodies(3);
  assert.equal(U.bodyAt(b, 420, 190), 1);
  assert.equal(U.bodyAt(b, 10, 10), -1);
  const nb = makeBodies(2); delete nb[1].bbox;   // 沒有 bbox 時用角點算框，與右鍵判定一致
  assert.equal(U.bodyAt(nb, 420, 190), 1);
  b[2].bbox = [400, 160, 440, 260]; // 與第 1 節重疊
  assert.equal(U.bodyAt(b, 420, 215), 2);
  assert.equal(U.bodyAt(b, 420, 180), 1);
});

// ---------- 右鍵補點選單 ----------
test('contextTargetBody：落在框內就是該節；重疊取中心最近', () => {
  const b = makeBodies(3);
  assert.equal(U.contextTargetBody(pt(420, 190), b, 0), 1);   // 框內優先於選取
  b[2].bbox = [400, 160, 440, 260];                           // 與第 1 節重疊
  assert.equal(U.contextTargetBody(pt(420, 215), b, 0), 2);
  assert.equal(U.contextTargetBody(pt(420, 180), b, 0), 1);
});

test('contextTargetBody：框外用目前選取；無選取取中心最近；沒有椎體回 -1', () => {
  const b = makeBodies(3);                                    // 框 y：100–150、170–220、240–290
  assert.equal(U.contextTargetBody(pt(10, 10), b, 2), 2);
  assert.equal(U.contextTargetBody(pt(10, 300), b, -1), 2);
  assert.equal(U.contextTargetBody(pt(10, 10), b, null), 0);
  assert.equal(U.contextTargetBody(pt(10, 10), b, 9), 0);     // 選取超出範圍視為沒選
  assert.equal(U.contextTargetBody(pt(10, 10), [], 0), -1);
});

test('contextTargetBody：沒有 bbox 時依現有角點算框', () => {
  const b = makeBodies(2);
  delete b[1].bbox;
  assert.equal(U.contextTargetBody(pt(420, 225), b, -1), 1);
});

test('contextMenuItems：缺的角點排前面並寫「補」，已有的寫「移到這裡」', () => {
  const lv = { sup: { a: null, p: pt(1, 1) }, inf: { a: pt(2, 2), p: null } };
  const items = plain(U.contextMenuItems('L2', lv, U.requiredCorners('L2')));
  assert.deepEqual(items.map(i => [i.corner, i.missing, i.label]), [
    ['sup.a', true, '補：上終板前角'],
    ['inf.p', true, '補：下終板後角'],
    ['sup.p', false, '移到這裡：上終板後角'],
    ['inf.a', false, '移到這裡：下終板前角'],
  ]);
});

test('contextMenuItems：邊界椎體只列需要的角點（T12 只有下終板、S1 只有上終板）', () => {
  const t12 = plain(U.contextMenuItems('T12', { inf: { a: pt(1, 1), p: null } }, U.requiredCorners('T12')));
  assert.deepEqual(t12.map(i => i.label), ['補：下終板後角', '移到這裡：下終板前角']);
  const s1 = plain(U.contextMenuItems('S1', { sup: { a: null, p: null } }, U.requiredCorners('S1')));
  assert.deepEqual(s1.map(i => i.label), ['補：上終板前角', '補：上終板後角']);
  assert.deepEqual(plain(U.contextMenuItems('T11', undefined, U.requiredCorners('T11'))), []);
  assert.equal(plain(U.contextMenuItems('L1', undefined, U.requiredCorners('L1'))).every(i => i.missing), true);
});

// ---------- 新增整節 ----------
test('addableLevels：缺口超過一節時只列緊鄰既有節段的（L1、L2 都缺 → 只能先補 L2）', () => {
  const labels = ['L3', 'L4', 'L5', 'S1', 'S2'];
  assert.deepEqual(plain(U.addableLevels(['L1', 'L2'], labels)), ['L2']);
  assert.deepEqual(plain(U.addableLevels(['L1'], ['L2', 'L3'])), ['L1']);
  assert.deepEqual(plain(U.addableLevels(['S1'], ['L4', 'L5'])), ['S1']);
  // 補上 L2 之後 L1 才可補；而且補 L2 不會改動其他節段名稱
  const im = { bodies: makeBodies(5), labels, stage1: null, rejected: [3] };
  const r = U.insertLevel(im, 'L2', pt(300, 20));
  assert.deepEqual(plain(r.labels), ['L2', 'L3', 'L4', 'L5', 'S1', 'S2']);
  assert.deepEqual(plain(r.rejected), [4]);   // 原 index 3 後移為 4
  assert.deepEqual(plain(U.addableLevels(['L1'], r.labels)), ['L1']);
  assert.deepEqual(plain(U.removeLevel(r, 0).rejected), [3]);
});

function levelsOf(im) { return P.toLevels(im.bodies, im.labels); }
// 模型少列 L1：命名改成最上面是 L2 → L2…S2
function missingL1() {
  const bodies = makeBodies(6);
  return { bodies, labels: P.assignLabels(6, 0, 'L2'), stage1: { suggestedS1Index: 4,
    qualitative: { hardware: [{ description: 'cage', bodyIndices: [2, 3] }], vertebroplastyBodyIndices: [1] } } };
}

test('insertPosition：依命名順序決定插入位置', () => {
  assert.equal(U.insertPosition(['L2', 'L3', 'L4'], 'L1'), 0);
  assert.equal(U.insertPosition(['L1', 'L2', 'L4'], 'L3'), 2);
  assert.equal(U.insertPosition(['L3', 'L4', 'L5'], 'S1'), 3);
  assert.equal(U.insertPosition([null, 'L5', 'S1', null], 'L4'), 1);
  assert.equal(U.insertPosition([], 'L1'), 0);
});

test('insertLevel：L1 插在 L2 上方，其餘節段名稱不變、缺少清單更新', () => {
  const im = missingL1();
  assert.deepEqual(plain(U.missingLevels(levelsOf(im))), ['L1']);
  const r = U.insertLevel(im, 'L1', pt(300, 20));
  assert.equal(r.pos, 0);
  assert.equal(r.bodies.length, 7);
  assert.deepEqual(plain(r.labels), ['L1', 'L2', 'L3', 'L4', 'L5', 'S1', 'S2']);
  assert.deepEqual(plain(r.bodies.map(b => b.index)), [0, 1, 2, 3, 4, 5, 6]);
  assert.deepEqual(plain(r.bodies[0].sup.a), { x: 300, y: 20 });
  assert.equal(r.bodies[0].sup.p, null);
  assert.equal(r.bodies[0].added, true);
  assert.deepEqual(plain(r.bodies[0].bbox), [400, 20, 440, 70]);   // 取相鄰椎體的寬高
  // 原有各節資料原封不動（只是索引後移）
  assert.deepEqual(plain(r.bodies.slice(1).map(b => b.sup)), plain(im.bodies.map(b => b.sup)));
  assert.deepEqual(plain(U.missingLevels(P.toLevels(r.bodies, r.labels))), []);
  // 輸入不被改動
  assert.equal(im.bodies.length, 6);
});

test('insertLevel：第 1 階段以索引記錄的 hardware、椎體成形術、suggestedS1Index 跟著後移', () => {
  const im = missingL1();
  const r = U.insertLevel(im, 'L1', pt(300, 20));
  assert.deepEqual(plain(r.stage1.qualitative.hardware[0].bodyIndices), [3, 4]);
  assert.deepEqual(plain(r.stage1.qualitative.vertebroplastyBodyIndices), [2]);
  assert.equal(r.stage1.suggestedS1Index, 5);
  assert.equal(im.stage1.suggestedS1Index, 4);   // 原物件不變
  const q = U.removeLevel(r, 0);
  assert.deepEqual(plain(q.labels), plain(im.labels));
  assert.deepEqual(plain(q.stage1), plain(im.stage1));
  assert.deepEqual(plain(q.bodies.map(b => b.index)), [0, 1, 2, 3, 4, 5]);
});

test('insertLevel：S1 補在最後；新節段的角點與外框', () => {
  const bodies = makeBodies(3);
  const im = { bodies, labels: ['L4', 'L5', null], stage1: null };
  const r = U.insertLevel(im, 'S1', pt(410, 400));
  assert.equal(r.pos, 2);
  assert.deepEqual(plain(r.labels), ['L4', 'L5', 'S1', 'S2']);
  assert.deepEqual(plain(r.bodies[2].sup.a), { x: 410, y: 400 });
  assert.equal(r.stage1, null);
  assert.throws(() => U.insertLevel(im, 'T11', pt(1, 1)));
});

test('refitBox：只重算手動新增的節段，且至少 3 個角點', () => {
  const r = U.insertLevel(missingL1(), 'L1', pt(300, 20));
  const b = r.bodies[0];
  assert.deepEqual(plain(U.refitBox(b)), [400, 20, 440, 70]);
  b.sup.p = pt(380, 22); b.inf.a = pt(300, 90);
  assert.deepEqual(plain(U.refitBox(b)), [300, 20, 380, 90]);
  const orig = r.bodies[1];
  assert.deepEqual(plain(U.refitBox(orig)), plain(orig.bbox));
});

test('新增補齊後：toLevels 與 toV23Export 含新節段，改名後新節段跟著正確命名', () => {
  const r = U.insertLevel(missingL1(), 'L1', pt(300, 20));
  const b = r.bodies[0];
  b.sup.p = pt(380, 22); b.inf.a = pt(300, 90); b.inf.p = pt(380, 92);
  const lv = P.toLevels(r.bodies, r.labels);
  assert.deepEqual(plain(lv.L1.sup.a), { x: 300, y: 20 });
  assert.deepEqual(plain(U.computeNeedsManual(lv)), []);
  assert.deepEqual(plain(U.missingLevels(lv)), []);
  const exp = P.toV23Export(lv, { filename: 'x.png' }, {});
  const l1 = exp.vertebrae.find(v => v.name === 'L1');
  assert.ok(l1);
  assert.deepEqual(plain(l1.points.anteriorSuperior), { x: 300, y: 20 });
  assert.equal(exp.caseFlags.annotationComplete, true);
  // 醫師把最上面那節（新增的）改名為 T12：整體依位置重新命名
  const re = P.assignLabels(r.bodies.length, 0, 'T12');
  assert.deepEqual(plain(re.slice(0, 3)), ['T12', 'L1', 'L2']);
  assert.equal(P.toLevels(r.bodies, re).T12.inf.a.y, 90);
});

test('contextAddItems／addPrompt：新增項目與逐點提示', () => {
  assert.deepEqual(plain(U.contextAddItems(['L1'], ['L2', 'L3'])), [{ name: 'L1', label: '新增 L1' }]);
  assert.deepEqual(plain(U.contextAddItems([], ['L2'])), []);
  assert.deepEqual(plain(U.contextAddItems(['L1'])), []);
  assert.equal(U.addPrompt('L1', 1), '新增 L1：請點上終板後角（2/4）；Esc 取消');
  assert.equal(U.addPrompt('L1', 3), '新增 L1：請點下終板後角（4/4）；Esc 取消');
  assert.equal(U.addPrompt('S1', 0), '新增 S1：請點上終板前角（1/2）；Esc 取消');
  assert.equal(U.addPrompt('S1', 2), '');
});

test('送出影像仍依遮罩塗黑：maskedCanvas 內容未因顯示改動而變', () => {
  const app = extractScriptById(pagePath, 'app-main');
  const m = app.match(/function maskedCanvas\(im\) \{[\s\S]*?\n  \}/);
  assert.ok(m, 'maskedCanvas 存在');
  assert.match(m[0], /g\.fillStyle = '#000';\s+for \(const m of im\.masks\) g\.fillRect\(m\.x0, m\.y0, m\.x1 - m\.x0, m\.y1 - m\.y0\);/);
  assert.doesNotMatch(m[0], /rgba|globalAlpha|review/);
});

// ---------- I4：缺節段、需人工、方向不合理、未評估：報告旁的清單 ----------

test('missingLevels：L1–L5 與 S1 中整節不存在的節段', () => {
  const b = makeBodies();
  assert.deepEqual(plain(U.missingLevels(P.toLevels(b, P.assignLabels(b.length, 7, 'S1')))), []);
  // 只有 7 節、最下面那節叫 L5 → 缺 S1
  assert.deepEqual(plain(U.missingLevels(P.toLevels(b.slice(0, 7), P.assignLabels(7, 6, 'L5')))), ['S1']);
  assert.deepEqual(plain(U.missingLevels(P.toLevels(b.slice(0, 4), P.assignLabels(4, 3, 'L2')))), ['L3', 'L4', 'L5', 'S1']);
  assert.deepEqual(plain(U.missingLevels(null)), ['L1', 'L2', 'L3', 'L4', 'L5', 'S1']);
});

test('composeReport：全部齊全時 unchecked 為空，gate 為 ok', () => {
  const b = makeBodies();
  const r = U.composeReport({ mode: 'single', images: [{ role: 'neutral', bodies: b, labels: P.assignLabels(b.length, 7, 'S1'), stage1: { qualitative: QUAL } }] });
  assert.deepEqual(plain(r.unchecked), []);
  assert.equal(U.reportGateClass(true, r.unchecked), 'ok');
  assert.equal(U.reportGateClass(false, r.unchecked), 'warn');
});

test('composeReport：缺 S1、需人工 L4 → unchecked 列出（含未評估節段），gate 不是 ok', () => {
  const b = makeBodies(8);
  b[6].inf.p = null; // index 6 = L4（index 7 叫 L5）
  const img = { role: 'neutral', bodies: b, labels: P.assignLabels(8, 7, 'L5'), stage1: { qualitative: QUAL } };
  const r = U.composeReport({ mode: 'single', images: [img] });
  const t = r.unchecked.join('\n');
  assert.ok(/缺少 S1/.test(t), t);
  assert.ok(/需人工補點 L4/.test(t), t);
  assert.ok(/未評估的椎體 L4/.test(t), t);
  assert.ok(/未評估的椎間節段 L3\/4、L4\/5、L5\/S1/.test(t), t); // 需人工的 L4 相鄰節段都不判
  assert.equal(U.reportGateClass(true, r.unchecked), 'warn');
  assert.ok(!r.text.includes('No definite compression fracture.')); // R19 維持
});

test('composeReport：前後角點對調的節段列在 unchecked，報告沒有該節段所見', () => {
  const b = makeBodies();
  const labels = P.assignLabels(b.length, 7, 'S1');
  b[7].sup = { a: b[7].sup.p, p: { x: b[7].sup.a.x, y: b[7].sup.a.y + 2 } }; // S1 上終板前後對調
  b[6].inf.p.x += 2; // L5 往後一點：修正前會算出 > 100% 前滑
  const r = U.composeReport({ mode: 'single', images: [{ role: 'neutral', bodies: b, labels, stage1: { qualitative: QUAL } }] });
  assert.ok(/前後角點方向不合理.*L5\/S1/.test(r.unchecked.join('\n')), r.unchecked.join('\n'));
  assert.ok(!/L5 on S1|L5\/S1 wedge/.test(r.text), r.text);
});

test('composeReport（兩張）：滑脫只在 flexion 量得到 → 報告帶 flexion 後綴，unchecked 說明 extension 無法量測', () => {
  const f = makeBodies(), e = makeBodies();
  for (let i = 0; i <= 4; i++) for (const end of ['sup', 'inf']) for (const s of ['a', 'p']) f[i][end][s].x -= 6; // L3（index 4）以上前滑 6 px（15%）
  e[5].sup.a = null; // extension 的 L4 缺點
  const labels = P.assignLabels(10, 7, 'S1');
  const r = U.composeReport({ mode: 'dynamic', images: [
    { role: 'flexion', bodies: f, labels, stage1: { qualitative: QUAL } },
    { role: 'extension', bodies: e, labels, stage1: { qualitative: QUAL } }] });
  assert.ok(r.text.includes('Grade 1 spondylolisthesis of L3 on L4, during flexion.'), r.text);
  const t = r.unchecked.join('\n');
  assert.ok(/L3\/4：滑脫只在 Flexion 量得到；Extension 同節段無法量測/.test(t), t);
  assert.ok(/Extension：需人工補點 L4/.test(t), t);
});

// ---------- I1：startRun 的防呆（純函式部分）----------

test('runStartCheck：執行中 → noop（第二次點擊不做事）；影像不齊 → 錯誤；齊全 → ok', () => {
  assert.deepEqual(plain(U.runStartCheck({ running: true, mode: 'single', count: 1 })), { action: 'noop' });
  assert.deepEqual(plain(U.runStartCheck({ running: true, mode: 'dynamic', count: 0 })), { action: 'noop' });
  assert.equal(U.runStartCheck({ running: false, mode: 'single', count: 0 }).action, 'error');
  assert.match(U.runStartCheck({ running: false, mode: 'dynamic', count: 1 }).userMessage, /flexion 與 extension/);
  assert.deepEqual(plain(U.runStartCheck({ running: false, mode: 'dynamic', count: 2 })), { action: 'ok' });
  assert.deepEqual(plain(U.runStartCheck({ running: false, mode: 'single', count: 1 })), { action: 'ok' });
});

test('maskCheck／needsMaskReconfirm：makeClient 之後重新檢查遮罩，有新的缺口或遮罩變動才再問', () => {
  const W = 1240, H = 3408;
  const full = U.defaultMasksPx(prompts.maskDefaults, W, H);
  const list = [{ masks: full, W, H }];
  const ok = U.maskCheck(list, [0], prompts.maskDefaults);
  assert.deepEqual(plain(ok.uncovered), []);
  // 等待期間沒變 → 不問
  assert.equal(U.needsMaskReconfirm(ok, U.maskCheck(list, [0], prompts.maskDefaults)), false);
  // 等待期間刪掉一塊遮罩 → 要問
  const deleted = [{ masks: full.slice(0, 1), W, H }];
  const after = U.maskCheck(deleted, [0], prompts.maskDefaults);
  assert.deepEqual(plain(after.uncovered), [0]);
  assert.equal(U.needsMaskReconfirm(ok, after), true);
  // 一開始就不完整且醫師已確認，等待期間沒變 → 不再問
  assert.equal(U.needsMaskReconfirm(after, U.maskCheck(deleted, [0], prompts.maskDefaults)), false);
  // 一開始不完整、醫師已確認，等待期間又縮小 → 再問
  const shrunk = [{ masks: [{ ...full[0], x1: 10 }], W, H }];
  assert.equal(U.needsMaskReconfirm(after, U.maskCheck(shrunk, [0], prompts.maskDefaults)), true);
  // 等待期間補好遮罩 → 不問
  assert.equal(U.needsMaskReconfirm(after, ok), false);
});

test('stage2ResultFields：寫入新的第 2 階段結果時一律清除節數確認', () => {
  const b = makeBodies(9);
  const f = plain(U.stage2ResultFields({ suggestedS1Index: 6 }, { bodies: b, needsManual: [3] }));
  assert.equal(f.confirmed, false);
  assert.equal(f.confirmedAt, null);
  assert.deepEqual(f.rejected, [3]);
  assert.equal(f.labels[6], 'S1');
  assert.equal(f.bodies.length, 9);
  assert.equal(f.status, 'done');
});

// ---------- 剪貼簿貼上 ----------

test('pasteTargetRole：單張模式一律 neutral', () => {
  assert.equal(U.pasteTargetRole('single', [], null), 'neutral');
  assert.equal(U.pasteTargetRole('single', ['neutral'], 'extension'), 'neutral');
});

test('pasteTargetRole：兩張模式先填第一個空欄（flexion、extension），不受選取欄位影響', () => {
  assert.equal(U.pasteTargetRole('dynamic', [], null), 'flexion');
  assert.equal(U.pasteTargetRole('dynamic', [], 'extension'), 'flexion');
  assert.equal(U.pasteTargetRole('dynamic', ['flexion'], null), 'extension');
  assert.equal(U.pasteTargetRole('dynamic', ['flexion'], 'flexion'), 'extension');
  assert.equal(U.pasteTargetRole('dynamic', ['extension'], 'extension'), 'flexion');
});

test('pasteTargetRole：兩欄都有影像時用選取欄位，預設 flexion', () => {
  assert.equal(U.pasteTargetRole('dynamic', ['flexion', 'extension'], 'extension'), 'extension');
  assert.equal(U.pasteTargetRole('dynamic', ['extension', 'flexion'], 'flexion'), 'flexion');
  assert.equal(U.pasteTargetRole('dynamic', ['flexion', 'extension'], null), 'flexion');
  assert.equal(U.pasteTargetRole('dynamic', ['flexion', 'extension'], 'neutral'), 'flexion');
});

test('isTextInputTarget：文字／密碼輸入、textarea、contenteditable 不攔截；檔案、按鈕、單選、一般元素要攔截', () => {
  assert.equal(U.isTextInputTarget({ tagName: 'INPUT', type: 'password' }), true);
  assert.equal(U.isTextInputTarget({ tagName: 'INPUT', type: 'text' }), true);
  assert.equal(U.isTextInputTarget({ tagName: 'INPUT' }), true); // 未指定 type ＝ text
  assert.equal(U.isTextInputTarget({ tagName: 'TEXTAREA' }), true);
  assert.equal(U.isTextInputTarget({ tagName: 'DIV', isContentEditable: true }), true);
  assert.equal(U.isTextInputTarget({ tagName: 'INPUT', type: 'file' }), false);
  assert.equal(U.isTextInputTarget({ tagName: 'INPUT', type: 'radio' }), false);
  assert.equal(U.isTextInputTarget({ tagName: 'BUTTON' }), false);
  assert.equal(U.isTextInputTarget({ tagName: 'BODY' }), false);
  assert.equal(U.isTextInputTarget(null), false);
});

test('bodyBoxStrokes：椎體外框一律細虛線（不蓋住終板），用顏色區分選取中／待補點', () => {
  const all = [[false, false], [false, true], [true, false], [true, true]]
    .map(([isManual, sel]) => plain(U.bodyBoxStrokes({ isManual, sel, color: '#38e07b' })));
  // 沒有任何一種狀態是實線，線寬都不超過 1.5
  for (const strokes of all) for (const k of strokes) {
    assert.ok(k.dash.length === 2 && k.dash.every(d => d > 0), JSON.stringify(k));
    assert.ok(k.width <= 1.5, JSON.stringify(k));
  }
  assert.deepEqual(all[0], [{ color: '#38e07b', dash: [6, 4], offset: 0, width: 1, alpha: 0.6 }]); // 一般：沿用該節顏色、半透明
  assert.deepEqual(all[1], [{ color: '#ffd400', dash: [8, 5], offset: 0, width: 1.5, alpha: 1 }]); // 選取中：黃
  assert.deepEqual(all[2], [{ color: '#ff3b3b', dash: [8, 5], offset: 0, width: 1.5, alpha: 1 }]); // 待補點：紅
  // 選取中且待補點：同一個框紅黃相間（週期 20，黃色位移 10，兩色線段不重疊）
  assert.deepEqual(all[3], [{ color: '#ff3b3b', dash: [7, 13], offset: 0, width: 1.5, alpha: 1 },
    { color: '#ffd400', dash: [7, 13], offset: 10, width: 1.5, alpha: 1 }]);
});
