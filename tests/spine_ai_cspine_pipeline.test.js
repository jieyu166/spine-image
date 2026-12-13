'use strict';

// spine-ai-report.html 的 pipeline-core 頸椎支援測試（部位設定、命名、終板、crop box、驗證、v2.3 匯出）。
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
const end = (y, x = 100) => ({ a: pt(x, y), p: pt(x + 100, y) });

// 第 i 節：上終板 y = 100 + 100i，下終板 y = 180 + 100i，前方朝左
function body(i) {
  return { index: i, bbox: [100, 100 + 100 * i, 200, 180 + 100 * i], sup: end(100 + 100 * i), inf: end(180 + 100 * i) };
}

// 依 reportLevels 產生完整的頸椎 levels（C2 只有下終板、T1 只有上終板）
function cervicalLevels(names = ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1']) {
  const out = {};
  names.forEach((n, i) => {
    if (n === 'C2') out.C2 = { inf: end(180) };
    else if (n === 'T1') out.T1 = { sup: end(100 + 100 * i) };
    else out[n] = { sup: end(100 + 100 * i), inf: end(180 + 100 * i) };
  });
  return out;
}

// 6 節頸椎 stage 1（C2–C7），每節高 80、間隔 20
function cervicalStage1(overrides = {}) {
  const bodies = [];
  for (let i = 0; i < 6; i++) bodies.push({ index: i, bbox: [100, 100 + 100 * i, 200, 180 + 100 * i] });
  return {
    regionCheck: 'cervical',
    bodies,
    suggestedC2Index: 0,
    lowestVisibleLevel: 4,
    anteriorDirection: 'left',
    ...overrides,
  };
}

test('regionConfig：L 沿用 LABEL_ORDER 與 suggestedS1Index；C 依設定；未知值拋錯', () => {
  const L = C.regionConfig('L');
  assert.equal(L.labelOrder, C.LABEL_ORDER);
  assert.equal(L.anchorField, 'suggestedS1Index');
  assert.equal(L.anchorLabel, 'S1');
  assert.equal(L.spineType, 'L');
  assert.deepEqual(plain(L.reportLevels), ['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']);
  assert.deepEqual(plain(L.requiredLevels), ['L1', 'L2', 'L3', 'L4', 'L5', 'S1']);
  assert.deepEqual(plain(L.anchorCropNames), ['lumbosacral', 'thoracolumbar']);
  assert.equal(L.stage2Bottom, false);
  assert.deepEqual(plain(L.corners), { T12: ['inf'], L1: ['sup', 'inf'], L2: ['sup', 'inf'], L3: ['sup', 'inf'],
    L4: ['sup', 'inf'], L5: ['sup', 'inf'], S1: ['sup'] });
  assert.equal(C.regionConfig(), L);

  const Cv = C.regionConfig('C');
  assert.equal(Cv.spineType, 'C');
  assert.deepEqual(plain(Cv.labelOrder), ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2']);
  assert.equal(Cv.anchorLabel, 'C2');
  assert.equal(Cv.anchorField, 'suggestedC2Index');
  assert.deepEqual(plain(Cv.corners), { C2: ['inf'], C3: ['sup', 'inf'], C4: ['sup', 'inf'], C5: ['sup', 'inf'],
    C6: ['sup', 'inf'], C7: ['sup', 'inf'], T1: ['sup'] });
  assert.deepEqual(plain(Cv.reportLevels), ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1']);
  assert.deepEqual(plain(Cv.requiredLevels), ['C2', 'C3', 'C4']);
  assert.deepEqual(plain(Cv.anchorCropNames), ['craniocervical', 'cervicothoracic']);
  assert.equal(Cv.stage2Bottom, true);
  assert.equal(C.REGIONS.C, Cv);

  assert.throws(() => C.regionConfig('X'), /X/);
  assert.throws(() => C.regionConfig('toString'));
});

test('assignLabels：頸椎依 C 的 labelOrder；腰椎預設不認得 C2', () => {
  assert.deepEqual(plain(C.assignLabels(6, 0, 'C2', 'C')), ['C2', 'C3', 'C4', 'C5', 'C6', 'C7']);
  assert.deepEqual(plain(C.assignLabels(9, 1, 'C2', 'C')), [null, 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2']);
  assert.throws(() => C.assignLabels(3, 0, 'C2'), /C2/);
});

test('toLevels(C)：C2 只有下終板、T1 只有上終板、C3–C7 上下皆有，T2 與 null 不輸出', () => {
  const bodies = [];
  for (let i = 0; i < 9; i++) bodies.push(body(i));
  const labels = plain(C.assignLabels(9, 1, 'C2', 'C'));
  const lv = plain(C.toLevels(bodies, labels, 'C'));
  assert.deepEqual(Object.keys(lv).sort(), ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1']);
  assert.deepEqual(Object.keys(lv.C2), ['inf']);
  assert.deepEqual(Object.keys(lv.T1), ['sup']);
  assert.deepEqual(Object.keys(lv.C5).sort(), ['inf', 'sup']);
  assert.deepEqual(lv.C2.inf, end(280)); // labels[1] = C2 → body(1)
  assert.deepEqual(lv.T1.sup, end(800)); // labels[7] = T1 → body(7)
  assert.equal(lv.T2, undefined);
});

test('toLevels(C)：角點是複本，null 角點保留為 null', () => {
  const bodies = [body(0), { ...body(1), sup: { a: null, p: pt(1, 2) } }];
  const lv = C.toLevels(bodies, ['C2', 'C3'], 'C');
  assert.deepEqual(plain(lv.C3.sup), { a: null, p: pt(1, 2) });
  lv.C2.inf.a.x = -1;
  assert.equal(bodies[0].inf.a.x, 100);
});

test('lowestCompleteLevel：C2–C7 中角點齊全的最下面一節', () => {
  const lv = cervicalLevels(['C2', 'C3', 'C4', 'C5', 'C6']);
  lv.C7 = { sup: end(700), inf: { a: null, p: null } };
  assert.equal(C.lowestCompleteLevel(lv), 'C6');

  assert.equal(C.lowestCompleteLevel({ C2: { inf: end(180) } }), 'C2');

  const gap = cervicalLevels(['C2', 'C3']);
  gap.C2.inf.p = null;
  assert.equal(C.lowestCompleteLevel(gap), 'C3');

  // T1 不算；缺 sup/inf 鍵不拋錯；什麼都不完整回 null
  assert.equal(C.lowestCompleteLevel(cervicalLevels()), 'C7');
  assert.equal(C.lowestCompleteLevel({ C3: { sup: end(100) } }), null);
  assert.equal(C.lowestCompleteLevel({ C2: { inf: { a: null, p: pt(1, 1) } } }), null);
  assert.equal(C.lowestCompleteLevel({}), null);
});

test('stage2CropBoxes 與 tests/fixtures/stage2_crop_cases_cspine.json 逐值相同（含 bottom box）', () => {
  const cases = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'stage2_crop_cases_cspine.json'), 'utf8'));
  assert.ok(Array.isArray(cases) && cases.length >= 3);
  for (const c of cases) {
    assert.deepEqual(plain(C.stage2CropBoxes(c.bodies, c.imgW, c.imgH, c.opts)), c.expected);
  }
});

test('stage2CropBoxes：不傳 opts 或 bottom 不是 true 時沒有 bottom box（腰椎行為不變）', () => {
  const bodies = [{ index: 0, bbox: [100, 100, 200, 180] }, { index: 1, bbox: [100, 200, 200, 280] }];
  for (const boxes of [C.stage2CropBoxes(bodies, 1000, 1000), C.stage2CropBoxes(bodies, 1000, 1000, { bottom: 1 }),
    C.stage2CropBoxes(bodies, 1000, 1000, null)]) {
    assert.deepEqual(plain(boxes).map(b => b.key), ['top', '0-1']);
  }
  assert.deepEqual(plain(C.stage2CropBoxes([], 1000, 1000, { bottom: true })), []);
});

test('validateStage2 搭配 bottom box：最後一節下終板在 box 內時保留', () => {
  const s1 = { bodies: [{ index: 0, bbox: [100, 100, 200, 180] }, { index: 1, bbox: [100, 200, 200, 280] }],
    anteriorDirection: 'left' };
  const boxes = C.stage2CropBoxes(s1.bodies, 1000, 1000, { bottom: true });
  const p = (x, y) => ({ x, y });
  const s2 = { bodies: [
    { index: 0, superior: { anterior: p(110, 100), posterior: p(190, 100) },
      inferior: { anterior: p(110, 180), posterior: p(190, 180) } },
    { index: 1, superior: { anterior: p(110, 200), posterior: p(190, 200) },
      inferior: { anterior: p(110, 280), posterior: p(190, 280) } },
  ] };
  const r = plain(C.validateStage2(s2, boxes, s1));
  assert.deepEqual(r.needsManual, []);
  assert.deepEqual(r.bodies[1].inf, { a: p(110, 280), p: p(190, 280) });

  // 沒有 bottom box 時同一點被丟掉（腰椎舊行為：最下節下終板不送）
  const noBottom = plain(C.validateStage2(s2, C.stage2CropBoxes(s1.bodies, 1000, 1000), s1));
  assert.deepEqual(noBottom.bodies[1].inf, { a: null, p: null });
  assert.deepEqual(noBottom.needsManual, []);

  // bottom box 外的點仍然進 needsManual
  const out = JSON.parse(JSON.stringify(s2));
  out.bodies[1].inferior.anterior = p(110, 330);
  assert.deepEqual(plain(C.validateStage2(out, boxes, s1)).needsManual, [1]);
});

test('validateStage1Cervical：合法與各種不合法', () => {
  const W = 1000, H = 1000;
  const ok = plain(C.validateStage1Cervical(cervicalStage1(), W, H));
  assert.deepEqual(ok, { ok: true, errors: [] });
  for (const r of ['lumbar', 'other']) {
    assert.equal(C.validateStage1Cervical(cervicalStage1({ regionCheck: r }), W, H).ok, true);
  }
  assert.equal(C.validateStage1Cervical(cervicalStage1({ suggestedC2Index: 1, lowestVisibleLevel: 3 }), W, H).ok, true);

  assert.equal(C.validateStage1Cervical(cervicalStage1({ suggestedC2Index: 2 }), W, H).ok, false);
  assert.equal(C.validateStage1Cervical(cervicalStage1({ suggestedC2Index: 0.5 }), W, H).ok, false);
  assert.equal(C.validateStage1Cervical(cervicalStage1({ suggestedC2Index: -1 }), W, H).ok, false);

  const two = cervicalStage1();
  two.bodies = two.bodies.slice(0, 2);
  two.lowestVisibleLevel = 1;
  const r2 = plain(C.validateStage1Cervical(two, W, H));
  assert.equal(r2.ok, false);
  assert.ok(r2.errors.some(e => /2 節/.test(e)), r2.errors.join('；'));

  const three = cervicalStage1({ lowestVisibleLevel: 1 });
  three.bodies = three.bodies.slice(0, 3);
  assert.equal(C.validateStage1Cervical(three, W, H).ok, false);
  three.lowestVisibleLevel = 2;
  assert.equal(C.validateStage1Cervical(three, W, H).ok, true);

  assert.equal(C.validateStage1Cervical(cervicalStage1({ lowestVisibleLevel: 6 }), W, H).ok, false);
  assert.equal(C.validateStage1Cervical(cervicalStage1({ lowestVisibleLevel: 5 }), W, H).ok, true);
  assert.equal(C.validateStage1Cervical(cervicalStage1({ lowestVisibleLevel: '4' }), W, H).ok, false);
  assert.equal(C.validateStage1Cervical(cervicalStage1({ regionCheck: 'x' }), W, H).ok, false);
  assert.equal(C.validateStage1Cervical(cervicalStage1({ regionCheck: undefined }), W, H).ok, false);
  assert.equal(C.validateStage1Cervical(cervicalStage1({ anteriorDirection: 'up' }), W, H).ok, false);
  assert.deepEqual(plain(C.validateStage1Cervical({}, W, H)), { ok: false, errors: ['bodies 不是陣列'] });
  assert.deepEqual(plain(C.validateStage1Cervical(null, W, H)), { ok: false, errors: ['bodies 不是陣列'] });
});

test('validateStage1Cervical 與 validateStage1 共用 bbox 規則（同樣的錯誤訊息）', () => {
  const W = 1000, H = 1000;
  const bad = cervicalStage1();
  bad.bodies[1] = { index: 1, bbox: [100, 100, 200] };
  bad.bodies[2] = { index: 7, bbox: [100, 300, 1200, 380] };
  bad.bodies[3] = { index: 3, bbox: [100, 10, 200, 20] };
  const r = plain(C.validateStage1Cervical(bad, W, H));
  assert.equal(r.ok, false);
  const lumbar = plain(C.validateStage1({ ...bad, suggestedS1Index: 0 }, W, H));
  const bboxErrors = ['第 2 節的 bbox 不是 4 個數字', '第 3 節的 index 應為 2', '第 3 節的 bbox 超出影像或寬高不為正',
    '第 4 節沒有在上一節下方'];
  for (const e of bboxErrors) {
    assert.ok(r.errors.includes(e), `頸椎缺少：${e}`);
    assert.ok(lumbar.errors.includes(e), `腰椎缺少：${e}`);
  }
});

test('toV23Export(C)：C2–C6 完整、C7 只有上終板 → 只匯出 C2–C6，obscured', () => {
  const lv = cervicalLevels(['C2', 'C3', 'C4', 'C5', 'C6']);
  lv.C7 = { sup: end(700), inf: { a: null, p: null } };
  const out = plain(C.toV23Export(lv, { width: 1000, height: 1000 },
    { model: 'claude-opus-5-5', exportDate: '2026-12-13T00:00:00.000Z' }, 'C'));
  assert.equal(out.version, '2.3');
  assert.equal(out.spineType, 'C');
  assert.equal(out.endplatePointMode, 2);
  assert.deepEqual(out.vertebrae.map(v => v.name), ['C2', 'C3', 'C4', 'C5', 'C6']);
  const c2 = out.vertebrae[0];
  assert.equal(c2.boundaryType, 'lower');
  assert.equal(c2.hasMiddlePoints, false);
  assert.deepEqual(Object.keys(c2.points), ['anteriorInferior', 'posteriorInferior']);
  assert.deepEqual(c2.points, { anteriorInferior: pt(100, 180), posteriorInferior: pt(200, 180) });
  const c3 = out.vertebrae[1];
  assert.equal(c3.boundaryType, null);
  assert.deepEqual(Object.keys(c3.points), ['anteriorSuperior', 'posteriorSuperior', 'posteriorInferior', 'anteriorInferior']);
  assert.equal(out.caseFlags.annotationComplete, false);
  assert.equal(out.caseFlags.truncatedReason, 'obscured');
  assert.equal(out.annotationReview.method, 'Claude two-stage (claude-opus-5-5)');
  assert.deepEqual(out.imageInfo, { width: 1000, height: 1000 });
});

test('toV23Export(C)：C2–T1 完整 → annotationComplete true、truncatedReason null，依 reportLevels 排序', () => {
  const lv = cervicalLevels();
  const shuffled = {};
  for (const k of ['T1', 'C5', 'C2', 'C7', 'C3', 'C6', 'C4']) shuffled[k] = lv[k];
  const out = plain(C.toV23Export(shuffled, null, { model: 'm' }, 'C'));
  assert.deepEqual(out.vertebrae.map(v => v.name), ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1']);
  const t1 = out.vertebrae[6];
  assert.equal(t1.boundaryType, 'upper');
  assert.deepEqual(Object.keys(t1.points), ['anteriorSuperior', 'posteriorSuperior']);
  assert.equal(out.caseFlags.annotationComplete, true);
  assert.equal(out.caseFlags.truncatedReason, null);
});

test('toV23Export(C)：匯出範圍內有 null 角點 → other', () => {
  const lv = cervicalLevels();
  lv.C4.sup.a = null;
  const out = plain(C.toV23Export(lv, null, { model: 'm' }, 'C'));
  assert.deepEqual(out.vertebrae.map(v => v.name), ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1']);
  assert.equal(out.vertebrae[2].points.anteriorSuperior, null);
  assert.equal(out.caseFlags.annotationComplete, false);
  assert.equal(out.caseFlags.truncatedReason, 'other');
});

test('toV23Export(C)：T1 上終板缺角不匯出；C7 完整、無 T1 → obscured', () => {
  const lv = cervicalLevels();
  lv.T1.sup.p = null;
  const out = plain(C.toV23Export(lv, null, { model: 'm' }, 'C'));
  assert.deepEqual(out.vertebrae.map(v => v.name), ['C2', 'C3', 'C4', 'C5', 'C6', 'C7']);
  assert.equal(out.caseFlags.annotationComplete, false);
  assert.equal(out.caseFlags.truncatedReason, 'obscured');

  const none = plain(C.toV23Export({}, null, { model: 'm' }, 'C'));
  assert.deepEqual(none.vertebrae, []);
  assert.equal(none.caseFlags.truncatedReason, 'obscured');
});

test('toV23Export(C)：T1 上終板可見但 C7 不完整 → other（R14，同 R12：T1 可見時 C7 為必要節）', () => {
  const lv = cervicalLevels();
  lv.C7.inf = { a: null, p: null };
  const out = plain(C.toV23Export(lv, null, { model: 'm' }, 'C'));
  assert.deepEqual(out.vertebrae.map(v => v.name), ['C2', 'C3', 'C4', 'C5', 'C6', 'T1']);
  assert.equal(out.caseFlags.annotationComplete, false);
  assert.equal(out.caseFlags.truncatedReason, 'other');

  // C7 整節不存在、T1 可見，也是 other
  delete lv.C7;
  const noC7 = plain(C.toV23Export(lv, null, { model: 'm' }, 'C'));
  assert.equal(noC7.caseFlags.annotationComplete, false);
  assert.equal(noC7.caseFlags.truncatedReason, 'other');
});

test('toV23Export 預設仍為腰椎（spineType L、truncatedReason other）', () => {
  const bodies = [];
  for (let i = 0; i < 7; i++) bodies.push(body(i));
  const levels = C.toLevels(bodies, C.assignLabels(7, 6, 'S1'));
  const full = plain(C.toV23Export(levels, null, { model: 'm' }));
  assert.equal(full.spineType, 'L');
  assert.deepEqual(full.vertebrae.map(v => v.name), ['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']);
  assert.equal(full.caseFlags.annotationComplete, true);
  delete levels.L3;
  const partial = plain(C.toV23Export(levels, null, { model: 'm' }, 'L'));
  assert.equal(partial.caseFlags.truncatedReason, 'other');
});
