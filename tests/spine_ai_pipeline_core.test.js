'use strict';

// spine-ai-report.html 的 pipeline-core（純函式）與 pipeline-prompts（JSON）測試。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { extractScriptById } = require('./html_script_harness');

const pagePath = path.join(__dirname, '..', 'spine-ai-report.html');
const ctx = { module: { exports: {} } };
vm.createContext(ctx);
vm.runInContext(extractScriptById(pagePath, 'pipeline-core'), ctx);
const C = ctx.module.exports;
// vm context 的陣列與物件來自另一個 realm，deepEqual 前先轉成本 realm 的值
const plain = v => JSON.parse(JSON.stringify(v));

const pt = (x, y) => ({ x, y });

// 8 節椎體，0 = 最上面；每節高 100、間隔 20，前方朝左
function stage1Fixture(overrides = {}) {
  const bodies = [];
  for (let i = 0; i < 8; i++) {
    const y0 = 100 + i * 120;
    bodies.push({ index: i, bbox: [400, y0, 600, y0 + 100] });
  }
  return {
    bodies,
    suggestedS1Index: 5,
    numberingConfidence: 'high',
    numberingEvidence: 'sacrum identified',
    alternativeHypothesis: 'none',
    anteriorDirection: 'left',
    qualitative: {},
    ...overrides,
  };
}

test('apiResizedSize 依 resized_size 演算法縮到 Opus 5.5 上限', () => {
  assert.deepEqual(plain(C.apiResizedSize(1528, 3408)), [1155, 2576]);
  assert.deepEqual(plain(C.apiResizedSize(1240, 3408)), [937, 2576]);
  assert.deepEqual(plain(C.apiResizedSize(800, 600)), [800, 600]);
});

test('apiResizedSize 結果一定符合長邊與 visual token 上限', () => {
  for (const [w, h] of [[1744, 3408], [3408, 1744], [4000, 4000], [2576, 2576]]) {
    const [w2, h2] = C.apiResizedSize(w, h);
    assert.ok(Math.ceil(w2 / 28) * 28 <= 2576 && Math.ceil(h2 / 28) * 28 <= 2576, `${w}x${h}`);
    assert.ok(Math.ceil(w2 / 28) * Math.ceil(h2 / 28) <= 4784, `${w}x${h} tokens`);
  }
});

test('assignLabels 依錨點位置平移命名，超出範圍給 null', () => {
  assert.deepEqual(plain(C.assignLabels(9, 8, 'S1')),
    ['T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']);
  assert.deepEqual(plain(C.assignLabels(9, 7, 'S1')),
    ['T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1', 'S2']);
  assert.deepEqual(plain(C.assignLabels(3, 0, 'T9')), ['T9', 'T10', 'T11']);
  assert.deepEqual(plain(C.assignLabels(3, 2, 'T9')), [null, null, 'T9']);
  assert.deepEqual(plain(C.LABEL_ORDER), ['T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1', 'S2']);
});

function bodiesForLevels(n) {
  return Array.from({ length: n }, (_, i) => ({
    index: i,
    bbox: [0, 0, 1, 1],
    sup: { a: pt(i, 10 * i), p: pt(i + 100, 10 * i) },
    inf: { a: pt(i, 10 * i + 5), p: pt(i + 100, 10 * i + 5) },
    uncertain: [],
  }));
}

test('toLevels：T12 只取下終板、S1 只取上終板，其他節段不輸出', () => {
  const bodies = bodiesForLevels(9);
  const levels = plain(C.toLevels(bodies, C.assignLabels(9, 8, 'S1')));
  assert.deepEqual(Object.keys(levels).sort(), ['L1', 'L2', 'L3', 'L4', 'L5', 'S1', 'T12']);
  assert.deepEqual(Object.keys(levels.T12), ['inf']);
  assert.deepEqual(Object.keys(levels.S1), ['sup']);
  assert.deepEqual(Object.keys(levels.L3).sort(), ['inf', 'sup']);
  assert.deepEqual(levels.T12.inf, { a: pt(2, 25), p: pt(102, 25) });
  assert.deepEqual(levels.S1.sup, bodies[8].sup);
});

test('toLevels：改錨點後原本的 L5 變成 S1，只保留上終板', () => {
  const bodies = bodiesForLevels(9);
  const before = plain(C.toLevels(bodies, C.assignLabels(9, 8, 'S1')));
  const after = plain(C.toLevels(bodies, C.assignLabels(9, 7, 'S1')));
  assert.deepEqual(before.L5.inf, bodies[7].inf);
  assert.deepEqual(after.S1, { sup: bodies[7].sup });
  assert.deepEqual(after.T12, { inf: bodies[1].inf });
});

test('toLevels：null 角點保留為 null（給後續判斷「需人工」用）', () => {
  const bodies = bodiesForLevels(9);
  bodies[5].sup.a = null;
  const levels = plain(C.toLevels(bodies, C.assignLabels(9, 8, 'S1')));
  assert.equal(levels.L3.sup.a, null);
});

test('validateStage1：合法結果回 ok', () => {
  const r = plain(C.validateStage1(stage1Fixture(), 1200, 1500));
  assert.deepEqual(r, { ok: true, errors: [] });
});

test('validateStage1：S1 下方不足兩節時回 ok:false（R15）', () => {
  assert.equal(C.validateStage1(stage1Fixture({ suggestedS1Index: 5 }), 1200, 1500).ok, true);
  assert.equal(C.validateStage1(stage1Fixture({ suggestedS1Index: 6 }), 1200, 1500).ok, false);
  const r = C.validateStage1(stage1Fixture({ suggestedS1Index: 7 }), 1200, 1500);
  assert.equal(r.ok, false);
  assert.ok(r.errors.length >= 1);
});

test('validateStage1：節數不足、index 不連續、bbox 出界、y 未遞增都會報錯', () => {
  const few = stage1Fixture();
  few.bodies = few.bodies.slice(0, 6);
  few.suggestedS1Index = 3;
  assert.equal(C.validateStage1(few, 1200, 1500).ok, false);

  const gap = stage1Fixture();
  gap.bodies[3].index = 9;
  assert.equal(C.validateStage1(gap, 1200, 1500).ok, false);

  const out = stage1Fixture();
  out.bodies[7].bbox = [400, 940, 600, 1600];
  assert.equal(C.validateStage1(out, 1200, 1500).ok, false);

  const order = stage1Fixture();
  [order.bodies[2].bbox, order.bodies[3].bbox] = [order.bodies[3].bbox, order.bodies[2].bbox];
  assert.equal(C.validateStage1(order, 1200, 1500).ok, false);

  const shortBox = stage1Fixture();
  shortBox.bodies[1].bbox = [400, 220, 600];
  assert.equal(C.validateStage1(shortBox, 1200, 1500).ok, false);
});

test('validateStage1：傾斜椎體的 bbox 互相重疊仍算合法', () => {
  const s = stage1Fixture();
  s.bodies[6].bbox = [400, 790, 600, 960]; // 與第 7 節（y0=940）重疊
  assert.equal(C.validateStage1(s, 1200, 1500).ok, true);
});

const threeBodies = [
  { index: 0, bbox: [400, 100, 600, 200] },
  { index: 1, bbox: [380, 230, 620, 330] },
  { index: 2, bbox: [360, 360, 640, 480] },
];

test('stage2CropBoxes：3 節回傳頂端一個加 2 個交界', () => {
  const boxes = plain(C.stage2CropBoxes(threeBodies, 1000, 1000));
  assert.equal(boxes.length, 3);
  assert.equal(boxes[0].upperIndex, null);
  assert.equal(boxes[0].lowerIndex, 0);
  assert.deepEqual([boxes[1].upperIndex, boxes[1].lowerIndex], [0, 1]);
  assert.deepEqual([boxes[2].upperIndex, boxes[2].lowerIndex], [1, 2]);
  assert.equal(new Set(boxes.map(b => b.key)).size, 3);
  for (const b of boxes) {
    const [x0, y0, x1, y1] = b.box;
    assert.ok(x0 >= 0 && y0 >= 0 && x1 <= 1000 && y1 <= 1000 && x0 < x1 && y0 < y1, JSON.stringify(b));
  }
  // 交界 box 同時涵蓋上節下緣與下節上緣
  for (const b of boxes.slice(1)) {
    const up = threeBodies[b.upperIndex].bbox, lo = threeBodies[b.lowerIndex].bbox;
    assert.ok(b.box[1] < up[3] && b.box[3] > up[3]);
    assert.ok(b.box[1] < lo[1] && b.box[3] > lo[1]);
    assert.ok(b.box[0] <= Math.min(up[0], lo[0]) && b.box[2] >= Math.max(up[2], lo[2]));
  }
  // 頂端 box 涵蓋最上節的上緣
  assert.ok(boxes[0].box[1] < 100 && boxes[0].box[3] > 100);
});

test('stage2CropBoxes：數值符合 40% 外推（R14）與 35% 高度，並 floor/ceil 成整數', () => {
  const boxes = plain(C.stage2CropBoxes(threeBodies, 1000, 1000));
  // 交界 0-1：x 聯集 380..620（寬 240）外推 96；y 200-35=165 到 230+35=265
  assert.deepEqual(boxes[1].box, [284, 165, 716, 265]);
  // 頂端：x 400..600 外推 80；y 100±35
  assert.deepEqual(boxes[0].box, [320, 65, 680, 135]);
});

test('stage2CropBoxes：超出影像的範圍會被裁掉', () => {
  const edge = [
    { index: 0, bbox: [10, 5, 300, 100] },
    { index: 1, bbox: [20, 120, 310, 220] },
  ];
  const boxes = plain(C.stage2CropBoxes(edge, 320, 240));
  assert.deepEqual(boxes[0].box.slice(0, 2), [0, 0]);
  for (const b of boxes) assert.ok(b.box[2] <= 320 && b.box[3] <= 240);
});

test('stage2CropBoxes：傾斜重疊時交界 box 仍涵蓋兩個終板（R7）', () => {
  // 上節下緣 300 在下節上緣 140 之下：y 從 min(300,140) − 0.35×200 = 70 到 max(300,140) + 0.35×200 = 370
  const tilted = [
    { index: 0, bbox: [400, 100, 600, 300] },
    { index: 1, bbox: [420, 140, 620, 340] },
  ];
  const boxes = plain(C.stage2CropBoxes(tilted, 1000, 1000));
  assert.deepEqual(boxes[1].box, [312, 70, 708, 370]);
  assert.ok(boxes[1].box[1] < 140 && boxes[1].box[3] > 300, '涵蓋下節上緣與上節下緣');
  // 原本會變成零高度的一對（上節下緣 300、下節上緣 160）
  const zero = plain(C.stage2CropBoxes([
    { index: 0, bbox: [200, 100, 400, 300] },
    { index: 1, bbox: [200, 160, 400, 360] },
  ], 1000, 1000));
  assert.deepEqual(zero[1].box, [120, 90, 480, 370]);
  for (const b of boxes.concat(zero)) assert.ok(b.box[0] < b.box[2] && b.box[1] < b.box[3], JSON.stringify(b));
});

// 與 Python（llm_eval/imaging.py::stage2_crop_boxes）共用的 parity fixture
test('stage2CropBoxes 與 tests/fixtures/stage2_crop_cases.json 逐值相同', () => {
  const fx = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'stage2_crop_cases.json'), 'utf8'));
  assert.ok(fx.cases.length >= 4);
  for (const c of fx.cases) {
    assert.deepEqual(plain(C.stage2CropBoxes(c.bodies, c.imgW, c.imgH)), c.expected, c.name);
  }
});

test('cropZoom 取 min(2, 上限 / 長邊)', () => {
  assert.equal(C.cropZoom([0, 0, 400, 300]), 2);
  assert.equal(C.cropZoom([0, 0, 1400, 100]), 1);
  assert.equal(C.cropZoom([100, 100, 300, 1100], 1000), 1);
});

function stage2Fixture() {
  // 與 threeBodies 對應；前方朝左（x 小 = 前）
  return {
    bodies: [
      { index: 0, superior: { anterior: pt(410, 100), posterior: pt(590, 102) },
        inferior: { anterior: pt(410, 198), posterior: pt(590, 200) }, uncertain: [] },
      { index: 1, superior: { anterior: pt(390, 232), posterior: pt(610, 232) },
        inferior: { anterior: pt(390, 328), posterior: pt(610, 330) }, uncertain: ['double contour at posterior superior'] },
      { index: 2, superior: { anterior: pt(370, 362), posterior: pt(630, 362) },
        inferior: { anterior: null, posterior: null }, uncertain: [] },
    ],
  };
}

const stage1Three = { bodies: threeBodies, anteriorDirection: 'left' };

test('validateStage2：合法點全部保留，轉成 Body 形狀', () => {
  const boxes = C.stage2CropBoxes(threeBodies, 1000, 1000);
  const r = plain(C.validateStage2(stage2Fixture(), boxes, stage1Three));
  assert.deepEqual(r.needsManual, []);
  assert.equal(r.bodies.length, 3);
  assert.deepEqual(r.bodies[1], {
    index: 1, bbox: [380, 230, 620, 330],
    sup: { a: pt(390, 232), p: pt(610, 232) },
    inf: { a: pt(390, 328), p: pt(610, 330) },
    uncertain: ['double contour at posterior superior'],
  });
});

test('validateStage2：點落在 box 外設為 null，該節進 needsManual', () => {
  const boxes = C.stage2CropBoxes(threeBodies, 1000, 1000);
  const s2 = stage2Fixture();
  s2.bodies[1].superior.anterior = pt(390, 120); // 遠在 0-1 交界 box（y 165..265）之上
  const r = plain(C.validateStage2(s2, boxes, stage1Three));
  assert.equal(r.bodies[1].sup.a, null);
  assert.deepEqual(r.bodies[1].sup.p, pt(610, 232));
  assert.deepEqual(r.needsManual, [1]);
});

test('validateStage2：前角後角顛倒時兩點都設為 null', () => {
  const boxes = C.stage2CropBoxes(threeBodies, 1000, 1000);
  const s2 = stage2Fixture();
  s2.bodies[2].superior = { anterior: pt(630, 362), posterior: pt(370, 362) };
  const r = plain(C.validateStage2(s2, boxes, stage1Three));
  assert.deepEqual(r.bodies[2].sup, { a: null, p: null });
  assert.deepEqual(r.needsManual, [2]);

  // 前方朝右時，同一組點就是正確的
  const right = plain(C.validateStage2(s2, boxes, { ...stage1Three, anteriorDirection: 'right' }));
  assert.deepEqual(right.bodies[2].sup, { a: pt(630, 362), p: pt(370, 362) });
});

test('validateStage2：上終板在下終板之下時設為 null', () => {
  // stage2CropBoxes 產生的上下 box 不會重疊，這裡手動給重疊的 box 才測得到順序檢查
  const tall = [
    { index: 0, bbox: [400, 100, 600, 140] },
    { index: 1, bbox: [400, 150, 600, 190] },
  ];
  const boxes = [
    { key: 'top', upperIndex: null, lowerIndex: 0, box: [300, 0, 700, 300] },
    { key: '0-1', upperIndex: 0, lowerIndex: 1, box: [300, 0, 700, 300] },
  ];
  const s2 = { bodies: [
    { index: 0, superior: { anterior: pt(410, 120), posterior: pt(590, 100) },
      inferior: { anterior: pt(410, 110), posterior: pt(590, 140) }, uncertain: [] },
    { index: 1, superior: { anterior: pt(410, 150), posterior: pt(590, 150) },
      inferior: { anterior: null, posterior: null }, uncertain: [] },
  ] };
  const r = plain(C.validateStage2(s2, boxes, { bodies: tall, anteriorDirection: 'left' }));
  assert.equal(r.bodies[0].sup.a, null);
  assert.equal(r.bodies[0].inf.a, null);
  assert.deepEqual(r.bodies[0].sup.p, pt(590, 100));
  assert.deepEqual(r.needsManual, [0]);
});

test('validateStage2：缺少的椎體全部為 null 並進 needsManual；最下節下終板沒有 box 時不算錯', () => {
  const boxes = C.stage2CropBoxes(threeBodies, 1000, 1000);
  const s2 = stage2Fixture();
  s2.bodies[2].inferior = { anterior: pt(370, 470), posterior: pt(630, 470) };
  s2.bodies.splice(1, 1);
  const r = plain(C.validateStage2(s2, boxes, stage1Three));
  assert.deepEqual(r.bodies[1].sup, { a: null, p: null });
  assert.deepEqual(r.bodies[1].inf, { a: null, p: null });
  assert.deepEqual(r.bodies[2].inf, { a: null, p: null });
  assert.deepEqual(r.needsManual, [1]);
});

test('validateStage2：缺 stage1 或 stage1.bodies 時丟出明確錯誤（R5）', () => {
  const boxes = C.stage2CropBoxes(threeBodies, 1000, 1000);
  assert.throws(() => C.validateStage2(stage2Fixture(), boxes), /stage1/);
  assert.throws(() => C.validateStage2(stage2Fixture(), boxes, null), /stage1/);
  assert.throws(() => C.validateStage2(stage2Fixture(), boxes, { anteriorDirection: 'left' }), /stage1\.bodies/);
});

// 與 Python（run_two_stage.derive_s1_from_junctions）共用的手寫案例
test('deriveS1FromJunctions 與 tests/fixtures/derive_s1_cases.json 相同（R15）', () => {
  const fx = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'derive_s1_cases.json'), 'utf8'));
  assert.ok(fx.cases.length >= 6);
  for (const c of fx.cases) {
    const stage1 = { bodies: fx.bodies, suggestedS1Index: c.stage1S1, anteriorDirection: 'left' };
    assert.deepEqual(plain(C.deriveS1FromJunctions(c.stage2, fx.cropBoxes, stage1)), c.expected, c.name);
  }
  assert.throws(() => C.deriveS1FromJunctions({}, fx.cropBoxes, null), /stage1/);
});

test('toV23Export：鍵名照 spinal-annotation-web.html buildExportData', () => {
  const bodies = bodiesForLevels(9);
  const levels = C.toLevels(bodies, C.assignLabels(9, 8, 'S1'));
  const imageInfo = { filename: 'case01.png', width: 1528, height: 3408, size: 123, lastModified: 1,
    sha256: 'aa', pixelSha256: 'bb', pixelHashMethod: 'r-channel-v1' };
  const out = plain(C.toV23Export(levels, imageInfo, { model: 'claude-opus-5-5', physicianReviewed: true }));
  assert.equal(out.version, '2.3');
  assert.equal(out.spineType, 'L');
  assert.deepEqual(out.imageInfo, imageInfo);
  assert.equal(out.annotationReview.method, 'Claude two-stage (claude-opus-5-5)');
  assert.equal(out.annotationReview.physicianReviewed, true);
  assert.deepEqual(out.vertebrae.map(v => v.name), ['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']);
  const l3 = out.vertebrae.find(v => v.name === 'L3');
  assert.deepEqual(Object.keys(l3.points).sort(),
    ['anteriorInferior', 'anteriorSuperior', 'posteriorInferior', 'posteriorSuperior']);
  assert.equal(l3.hasMiddlePoints, false);
  assert.equal(l3.boundaryType, null);
  assert.deepEqual(l3.points.anteriorSuperior, bodies[5].sup.a); // T10..S1：L3 是第 6 節（index 5）
  const t12 = out.vertebrae.find(v => v.name === 'T12');
  assert.equal(t12.boundaryType, 'lower');
  assert.deepEqual(Object.keys(t12.points).sort(), ['anteriorInferior', 'posteriorInferior']);
  const s1 = out.vertebrae.find(v => v.name === 'S1');
  assert.equal(s1.boundaryType, 'upper');
  assert.deepEqual(Object.keys(s1.points).sort(), ['anteriorSuperior', 'posteriorSuperior']);
  assert.ok(out.vertebrae.every(v => v.hasMiddlePoints === false));

  const unreviewed = plain(C.toV23Export(levels, imageInfo, { model: 'claude-sonnet-5-5', physicianReviewed: false }));
  assert.equal(unreviewed.annotationReview.physicianReviewed, false);
  assert.equal(unreviewed.annotationReview.method, 'Claude two-stage (claude-sonnet-5-5)');
});

// ---------- pipeline-prompts ----------

function readPrompts() {
  return JSON.parse(extractScriptById(pagePath, 'pipeline-prompts'));
}

const UNSUPPORTED = ['oneOf', 'allOf', 'not', 'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum',
  'multipleOf', 'minLength', 'maxLength', 'maxItems', 'pattern', 'format', 'minProperties', 'maxProperties'];

// 走遍 schema（含 $defs、anyOf、items），回傳每個節點與路徑
function walkSchema(node, at, visit) {
  if (Array.isArray(node)) { node.forEach((n, i) => walkSchema(n, `${at}[${i}]`, visit)); return; }
  if (!node || typeof node !== 'object') return;
  visit(node, at);
  for (const [k, v] of Object.entries(node)) {
    if (k === 'properties' || k === '$defs') {
      for (const [name, sub] of Object.entries(v)) walkSchema(sub, `${at}.${k}.${name}`, visit);
    } else if (k === 'items' || k === 'anyOf') {
      walkSchema(v, `${at}.${k}`, visit);
    }
  }
}

test('pipeline-prompts 可被 JSON.parse，且固定值照規格', () => {
  const p = readPrompts();
  assert.equal(p.version, '1');
  assert.deepEqual(p.maskDefaults, [{ x0: 0, y0: 0, x1: 0.30, y1: 0.06 }, { x0: 0, y0: 0.95, x1: 0.30, y1: 1 }]);
  assert.deepEqual(p.anchorCrops, { lumbosacral: { y0: 0.55, y1: 1.0 }, thoracolumbar: { y0: 0.0, y1: 0.45 } });
  assert.deepEqual(p.effort, { stage1: 'high', stage2: 'high' }); // R13：xhigh 會用完 token 上限，改回 high
  for (const stage of ['stage1', 'stage2']) {
    assert.equal(typeof p[stage].system, 'string');
    assert.equal(typeof p[stage].user, 'string');
    assert.ok(p[stage].system.length > 100);
    assert.equal(p[stage].schema.type, 'object');
  }
});

test('pipeline-prompts：兩個 schema 的每個 object 都有 additionalProperties:false 且 required 列出全部屬性', () => {
  const p = readPrompts();
  for (const stage of ['stage1', 'stage2']) {
    let objects = 0;
    walkSchema(p[stage].schema, stage, (node, at) => {
      for (const k of UNSUPPORTED) assert.ok(!(k in node), `${at} uses unsupported ${k}`);
      if ('minItems' in node) assert.ok(node.minItems === 0 || node.minItems === 1, `${at} minItems`);
      if (node.type === 'object') {
        objects++;
        assert.equal(node.additionalProperties, false, `${at} additionalProperties`);
        assert.deepEqual([...(node.required || [])].sort(), Object.keys(node.properties || {}).sort(), `${at} required`);
      }
    });
    assert.ok(objects >= 3, `${stage} has nested objects`);
  }
});

test('pipeline-prompts：schema 欄位對得上介面', () => {
  const p = readPrompts();
  const s1 = p.stage1.schema.properties;
  assert.deepEqual(Object.keys(s1).sort(), ['alternativeHypothesis', 'anteriorDirection', 'bodies',
    'numberingConfidence', 'numberingEvidence', 'qualitative', 'suggestedS1Index']);
  assert.deepEqual(s1.numberingConfidence.enum, ['high', 'medium', 'low']);
  assert.deepEqual(s1.anteriorDirection.enum, ['left', 'right']);
  assert.deepEqual(Object.keys(s1.bodies.items.properties).sort(),
    ['bbox', 'discBelow', 'index', 'ribAttached', 'shapeNote']); // R12：每節結構化觀察
  assert.deepEqual(s1.bodies.items.properties.discBelow.enum, ['normal', 'narrow', 'fused_or_absent', 'unclear']);
  assert.deepEqual(s1.bodies.items.properties.ribAttached.enum, ['yes', 'no', 'unclear']);
  assert.equal(s1.bodies.items.properties.shapeNote.type, 'string');
  const q = s1.qualitative.properties;
  assert.deepEqual(Object.keys(q).sort(), ['aorticCalcification', 'baastrup', 'boneDensity',
    'degenerativeEndplateChange', 'facetArthrosis', 'hardware', 'otherIncidental', 'spondylosis',
    'vertebroplastyBodyIndices']);
  assert.deepEqual(q.facetArthrosis.enum, ['none', 'lumbar', 'lowerLumbar']);
  assert.deepEqual(q.boneDensity.enum, ['normal', 'diminished', 'osteopenic', 'osteoporotic']);

  const jn = p.stage2.schema.properties.junctions; // R15：每個交界 crop 的椎間盤判讀
  assert.ok(jn && jn.type === 'array', 'stage2 has junctions array');
  assert.deepEqual(Object.keys(jn.items.properties).sort(), ['junction', 'key']);
  assert.deepEqual(jn.items.properties.junction.enum, ['disc_space', 'fused_or_absent', 'unclear']);
  assert.deepEqual(Object.keys(p.stage2.schema.properties).sort(), ['bodies', 'junctions']);
  const s2body = p.stage2.schema.properties.bodies.items;
  assert.deepEqual(Object.keys(s2body.properties).sort(), ['index', 'inferior', 'superior', 'uncertain']);
  const corner = s2body.properties.superior.properties.anterior;
  const ref = corner.$ref || (corner.anyOf && corner.anyOf.find(a => a.$ref || a.type === 'object'));
  assert.ok(corner.anyOf && corner.anyOf.some(a => a.type === 'null'), 'corner is nullable via anyOf');
  assert.ok(ref, 'corner has a point branch');
});

test('pipeline-prompts：prompt 含必要指示', () => {
  const p = readPrompts();
  const s1 = (p.stage1.system + '\n' + p.stage1.user).toLowerCase();
  for (const phrase of ['sacrum', 'no normal disc', 'l5', 'alternativehypothesis', 'gridline', 'original',
    'index 0', 'below', 'discbelow', 'fused_or_absent', 'cannot be s1', 'ribattached', 'shapenote',
    'at least two']) {
    assert.ok(s1.includes(phrase), `stage1 mentions ${phrase}`);
  }
  const s2 = (p.stage2.system + '\n' + p.stage2.user).toLowerCase();
  for (const phrase of ['corner', 'osteophyte', 'null', 'gridline', 'original', 'anterior', 'posterior',
    'junctions', 'disc_space', 'fused_or_absent', 'lucent']) {
    assert.ok(s2.includes(phrase), `stage2 mentions ${phrase}`);
  }
  assert.ok(!/<\/script/i.test(JSON.stringify(p)));
});

test('toV23Export：有 null 角點時 caseFlags.annotationComplete 為 false', () => {
  const bodies = bodiesForLevels(9);
  const complete = plain(C.toV23Export(C.toLevels(bodies, C.assignLabels(9, 8, 'S1')), null,
    { model: 'm', physicianReviewed: false }));
  assert.deepEqual(complete.caseFlags, { hasImplant: false, implantNote: '', annotationComplete: true, truncatedReason: null });
  bodies[5].inf.p = null;
  const partial = plain(C.toV23Export(C.toLevels(bodies, C.assignLabels(9, 8, 'S1')), null,
    { model: 'm', physicianReviewed: false }));
  assert.equal(partial.caseFlags.annotationComplete, false);
  assert.equal(partial.caseFlags.truncatedReason, 'other');
  assert.equal(partial.vertebrae.find(v => v.name === 'L3').points.posteriorInferior, null);
});

test('toV23Export 輸出可被 spinal-annotation-web.html 匯入（7 節，自動補中點）', () => {
  const { loadHtmlScript } = require('./html_script_harness');
  const editor = loadHtmlScript(path.join(__dirname, '..', 'spinal-annotation-web.html'));
  editor.initialize();
  editor.evaluate(`commitLoadedImage(
    { width: 800, height: 1000, naturalWidth: 800, naturalHeight: 1000 },
    { name: 'case.png', size: 1234, lastModified: 42 },
    'abc123'
  )`);
  const levels = C.toLevels(bodiesForLevels(9), C.assignLabels(9, 8, 'S1'));
  editor.context.__exp = plain(C.toV23Export(levels,
    { filename: 'case.png', width: 800, height: 1000, sha256: 'abc123' },
    { model: 'claude-opus-5-5', physicianReviewed: false }));
  assert.equal(editor.evaluate("importAnnotationJson(__exp, { jsonFilename: 'case.json', silent: true })"), true);
  assert.deepEqual(editor.snapshot('vertebrae.map(v => v.name)'), ['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']);
  assert.deepEqual(editor.snapshot("vertebrae.find(v => v.name === 'L3').points.length"), 6);
});
