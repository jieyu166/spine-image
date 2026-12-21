'use strict';

// spine-ai-report.html 的 cspine-rules（頸椎判讀規則，純函式）測試。點位全部在測試內合成。
const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { extractScriptById } = require('./html_script_harness');

const pagePath = path.join(__dirname, '..', 'spine-ai-report.html');
const ctx = { module: { exports: {} } };
vm.createContext(ctx);
vm.runInContext(extractScriptById(pagePath, 'rules-core'), ctx);
ctx.RulesCore = ctx.module.exports;
ctx.module = { exports: {} };
vm.runInContext(extractScriptById(pagePath, 'cspine-rules'), ctx);
const C = ctx.module.exports;
const RC = ctx.RulesCore;
const plain = v => JSON.parse(JSON.stringify(v)); // 跨 vm realm 比對
const deepEqual = (a, b) => assert.deepEqual(plain(a), b);

const pt = (x, y) => ({ x, y });
const W = 40; // 終板長度；前方朝左（x 小），影像 y 向下
const rad = d => d * Math.PI / 180;

// 終板：後角 p 在 (x0+W, y)，前角 a 在 p 往左 W、並依 deg（前開為正，前端往上）旋轉
function endplate(y, deg, x0 = 0) {
  const p = pt(x0 + W, y);
  return { a: pt(p.x - W * Math.cos(rad(deg)), p.y - W * Math.sin(rad(deg))), p };
}

// C2 下終板在上方（水平），下位終板相對 C2 下終板前開 deg
function lordosisLevels(deg, lowerLabel = 'C7') {
  const levels = { C2: { inf: endplate(0, 0) } };
  levels[lowerLabel] = { inf: endplate(200, -deg) };
  return levels;
}

// 上椎下終板（水平在 yL-disc）與下椎上終板（水平在 yL），上椎往前滑 slip 像素
function segPair(slip = 0, disc = 10) {
  const L = { sup: { a: pt(0, 100), p: pt(W, 100) }, inf: { a: pt(0, 130), p: pt(W, 130) } };
  const piY = 100 - disc;
  const U = { sup: { a: pt(-slip, piY - 30), p: pt(W - slip, piY - 30) }, inf: { a: pt(-slip, piY), p: pt(W - slip, piY) } };
  return { U, L };
}

const rect = (ha, hp) => ({
  sup: { a: pt(0, 0), p: pt(W, 0) },
  inf: { a: pt(0, ha), p: pt(W, hp) },
});

test('cervicalSegmentName', () => {
  assert.equal(C.cervicalSegmentName('C3', 'C4'), 'C3/4');
  assert.equal(C.cervicalSegmentName('C7', 'T1'), 'C7/T1');
  assert.equal(C.cervicalSegmentName('C2', 'C3'), 'C2/3');
});

test('C_RULES 門檻與 spec 一致', () => {
  deepEqual(C.C_RULES, {
    lordosis: { loss: 10, reversal: -10 }, listhesisPercent: 10, listhesisAnteriorPercent: 5, gradeIMaxPercent: 25,
    narrowing: { ratio: 0.75, baseline: ['C2/3', 'C3/4', 'C4/5'] },
    collapse: { suspect: 0.8, mild: 0.75 }, collapseLevels: ['C3', 'C4', 'C5', 'C6', 'C7'],
    hypermobilityDiffDeg: 11, segOrder: ['C2/3', 'C3/4', 'C4/5', 'C5/6', 'C6/7', 'C7/T1'],
  });
});

test('cobbDeg：前開為正，反向或退化回 null', () => {
  const up = endplate(0, 0), lo = endplate(200, -15);
  assert.ok(Math.abs(C.cobbDeg(up, lo) - 15) < 1e-9);
  assert.ok(Math.abs(C.cobbDeg(up, endplate(200, 15)) + 15) < 1e-9);
  assert.equal(C.cobbDeg(up, { a: pt(W, 200), p: pt(0, 200) }), null); // 反向
  assert.equal(C.cobbDeg(up, { a: pt(5, 5), p: pt(5, 5) }), null); // 零長度
  assert.equal(C.cobbDeg(null, lo), null);
  assert.equal(C.cobbDeg(up, { a: pt(NaN, 1), p: pt(0, 0) }), null);
});

test('cobbDeg 與 RulesCore.lordosisFinding 的算法一致（loss 邊界交叉驗證）', () => {
  // 腰椎 loss 為 < 20：19° → 'loss'、21° → null；cobbDeg 應對應回 19、21
  const mk = d => ({ T12: { inf: endplate(0, 0) }, L5: { inf: endplate(200, -d) } });
  assert.equal(RC.lordosisFinding(mk(19)), 'loss');
  assert.equal(RC.lordosisFinding(mk(21)), null);
  assert.ok(Math.abs(C.cobbDeg(mk(19).T12.inf, mk(19).L5.inf) - 19) < 1e-9);
});

test('cervicalLordosis 判定', () => {
  assert.equal(C.cervicalLordosis(lordosisLevels(15), 'C7').finding, null);
  assert.equal(C.cervicalLordosis(lordosisLevels(9.5), 'C7').finding, 'loss');
  assert.equal(C.cervicalLordosis(lordosisLevels(-9.5), 'C7').finding, 'loss');
  assert.equal(C.cervicalLordosis(lordosisLevels(-10.5), 'C7').finding, 'reversal');
  const r = C.cervicalLordosis(lordosisLevels(15, 'C6'), 'C6');
  assert.equal(r.to, 'C6');
  assert.ok(Math.abs(r.deg - 15) < 1e-6);
  const noC2 = lordosisLevels(15); delete noC2.C2.inf.a;
  assert.equal(C.cervicalLordosis(noC2, 'C7'), null);
  assert.equal(C.cervicalLordosis({}, 'C7'), null);
  assert.equal(C.cervicalLordosis(lordosisLevels(15), 'C6'), null); // 沒有 C6
});

test('R10 曲度精確邊界與浮點雜訊', () => {
  const at = deg => C.cervicalLordosis({ C2: { inf: endplate(0, 0) }, C7: { inf: endplate(200, -deg) } }, 'C7');
  assert.equal(at(10).finding, null); // 剛好 10 不算 loss
  assert.equal(at(-10).finding, 'reversal'); // 剛好 -10 為 reversal
  assert.equal(at(9.9999999996).finding, null); // 1e-6 四捨五入後為 10
  assert.equal(at(-9.9999999996).finding, 'reversal');
  assert.equal(at(9.99).finding, 'loss');
  assert.equal(at(-9.99).finding, 'loss');
});

test('cervicalListhesis', () => {
  const g = (p, a = p) => ({ slipPercent: p, anteriorSlipPercent: a }); // 前緣預設與後緣相同（純平移）
  assert.equal(C.cervicalListhesis('C4/5', g(9.5)), null);
  deepEqual(C.cervicalListhesis('C4/5', g(10.5)), { segName: 'C4/5', direction: 'antero', percent: 10.5, wording: 'gradeI',
    posteriorOnly: false, anteriorPercent: 10.5 });
  const r = C.cervicalListhesis('C4/5', g(-10.5));
  assert.equal(r.direction, 'retro'); assert.equal(r.wording, 'mild');
  const big = C.cervicalListhesis('C4/5', g(30));
  assert.equal(big.direction, 'antero'); assert.equal(big.wording, null);
  assert.equal(C.cervicalListhesis('C4/5', g(-30)).wording, null);
  assert.equal(C.cervicalListhesis('C4/5', null), null);
  assert.equal(C.cervicalListhesis('C4/5', { slipPercent: NaN }), null);
});

test('R10 滑脫精確邊界與浮點雜訊', () => {
  const g = (p, a = p) => ({ slipPercent: p, anteriorSlipPercent: a });
  const a = C.cervicalListhesis('C3/4', g(10));
  assert.equal(a.direction, 'antero'); assert.equal(a.wording, 'gradeI');
  const b = C.cervicalListhesis('C3/4', g(-10));
  assert.equal(b.direction, 'retro'); assert.equal(b.wording, 'mild');
  assert.equal(C.cervicalListhesis('C3/4', g(9.9999999996)).wording, 'gradeI'); // 視為剛好 10
  assert.equal(C.cervicalListhesis('C3/4', g(10.0000000004)).wording, 'gradeI');
  assert.equal(C.cervicalListhesis('C3/4', g(25)).wording, 'gradeI'); // 上限 25 含
  assert.equal(C.cervicalListhesis('C3/4', g(25.0000000004)).wording, 'gradeI');
  assert.equal(C.cervicalListhesis('C3/4', g(25.1)).wording, null);
  assert.equal(C.cervicalListhesis('C3/4', g(-25)).wording, 'mild');
});

test('cervicalListhesis 前緣條件（2026-12-21）：後緣 ≥ 10% 且前緣同向 ≥ 5% 才報', () => {
  const g = (p, a) => (a === undefined ? { slipPercent: p } : { slipPercent: p, anteriorSlipPercent: a });
  const r1 = C.cervicalListhesis('C4/5', g(12, 6));
  assert.equal(r1.wording, 'gradeI'); assert.equal(r1.posteriorOnly, false); assert.equal(r1.anteriorPercent, 6);
  const r2 = C.cervicalListhesis('C4/5', g(-12, -6));
  assert.equal(r2.wording, 'mild'); assert.equal(r2.direction, 'retro'); assert.equal(r2.posteriorOnly, false);
  deepEqual(C.cervicalListhesis('C4/5', g(12, 4.999)), { segName: 'C4/5', direction: 'antero', percent: 12, wording: null,
    posteriorOnly: true, anteriorPercent: 4.999 });
  const edge = C.cervicalListhesis('C4/5', g(12, 5));
  assert.equal(edge.wording, 'gradeI'); assert.equal(edge.posteriorOnly, false);
  const rev = C.cervicalListhesis('C4/5', g(-12, 6)); // 前後緣反向
  assert.equal(rev.posteriorOnly, true); assert.equal(rev.wording, null); assert.equal(rev.direction, 'retro');
  const missing = C.cervicalListhesis('C4/5', g(12)); // 缺 anteriorSlipPercent
  assert.equal(missing.posteriorOnly, true); assert.equal(missing.anteriorPercent, null);
  assert.equal(C.cervicalListhesis('C4/5', g(12, NaN)).posteriorOnly, true);
  const large = C.cervicalListhesis('C4/5', g(30, 20)); // 超過 25%：沒有核定句型，但不是 posterior-only
  assert.equal(large.wording, null); assert.equal(large.posteriorOnly, false);
  assert.equal(C.cervicalListhesis('C4/5', g(30, 2)).posteriorOnly, true);
  assert.equal(C.cervicalListhesis('C4/5', g(9.9, 20)), null); // 後緣未達 10% 先擋掉
});

test('cervicalListhesis 搭配 segmentGeometry 的真實幾何', () => {
  const { U, L } = segPair(8, 10); // 滑 8 / 40 = 20%
  const r = C.cervicalListhesis('C4/5', RC.segmentGeometry(U, L));
  assert.equal(r.direction, 'antero');
  assert.ok(Math.abs(r.percent - 20) < 1e-6);
});

test('cervicalNarrowing', () => {
  const d = v => ({ discMean: v });
  const segs = { 'C2/3': d(40), 'C3/4': d(48), 'C4/5': d(50), 'C5/6': d(37), 'C6/7': d(36) };
  deepEqual(C.cervicalNarrowing(segs), { narrowed: ['C5/6', 'C6/7'], baseline: 'C4/5' });
  deepEqual(C.cervicalNarrowing({ ...segs, 'C5/6': d(37.6) }).narrowed, ['C6/7']);
  deepEqual(C.cervicalNarrowing({ 'C5/6': d(30), 'C6/7': d(30) }), { narrowed: [], baseline: null });
  deepEqual(C.cervicalNarrowing({ 'C2/3': d(0), 'C3/4': d(-3), 'C5/6': d(30) }), { narrowed: [], baseline: null });
  const ex1 = C.cervicalNarrowing({ ...segs, 'C5/6': d(10) }, ['C5/6']);
  assert.ok(!ex1.narrowed.includes('C5/6'));
  deepEqual(ex1.narrowed, ['C6/7']);
  const ex2 = C.cervicalNarrowing(segs, ['C4/5']);
  assert.equal(ex2.baseline, 'C3/4');
  deepEqual(ex2.narrowed, []); // 48 × 0.75 = 36：C6/7 剛好 36 不算、C5/6 37 不算
});

test('cervicalNarrowing excluded:C4/5 後以 C3/4 為基準重算', () => {
  const d = v => ({ discMean: v });
  const r = C.cervicalNarrowing({ 'C2/3': d(40), 'C3/4': d(48), 'C4/5': d(50), 'C5/6': d(35), 'C6/7': d(37) }, ['C4/5']);
  assert.equal(r.baseline, 'C3/4');
  deepEqual(r.narrowed, ['C5/6']); // 35 < 36；37 不算
});

test('R10 狹窄精確邊界', () => {
  const d = v => ({ discMean: v });
  const base = { 'C4/5': d(50) };
  deepEqual(C.cervicalNarrowing({ ...base, 'C5/6': d(37.5) }).narrowed, []); // 剛好 0.75
  deepEqual(C.cervicalNarrowing({ ...base, 'C5/6': d(37.4999999996) }).narrowed, []); // 浮點雜訊
  deepEqual(C.cervicalNarrowing({ ...base, 'C5/6': d(37.49) }).narrowed, ['C5/6']);
  // 0.75 × 非整數 baseline 的浮點誤差
  deepEqual(C.cervicalNarrowing({ 'C4/5': d(33.3), 'C5/6': d(33.3 * 0.75) }).narrowed, []);
});

test('cervicalCollapse', () => {
  const v = r => rect(r * 30, 30);
  assert.equal(C.cervicalCollapse('C5', v(0.79)).kind, 'suspect');
  assert.equal(C.cervicalCollapse('C5', v(0.80)), null);
  assert.equal(C.cervicalCollapse('C5', v(0.75)).kind, 'suspect');
  assert.equal(C.cervicalCollapse('C5', v(0.74)).kind, 'mild');
  assert.equal(C.cervicalCollapse('C5', v(0.74)).level, 'C5');
  assert.ok(Math.abs(C.cervicalCollapse('C5', v(0.74)).ratio - 0.74) < 1e-6);
  assert.equal(C.cervicalCollapse('C2', v(0.5)), null);
  assert.equal(C.cervicalCollapse('T1', v(0.5)), null);
  assert.equal(C.cervicalCollapse('C5', null), null);
  assert.equal(C.cervicalCollapse('C5', { sup: rect(1, 1).sup }), null);
});

test('R10 collapse 精確邊界與浮點雜訊', () => {
  const v = r => rect(r * 30, 30);
  assert.equal(C.cervicalCollapse('C4', v(0.8)), null);
  assert.equal(C.cervicalCollapse('C4', v(0.8 - 4e-10)), null); // 1e-6 四捨五入後為 0.8
  assert.equal(C.cervicalCollapse('C4', v(0.75)).kind, 'suspect'); // 不是 mild
  assert.equal(C.cervicalCollapse('C4', v(0.75 - 4e-10)).kind, 'suspect');
  assert.equal(C.cervicalCollapse('C4', v(0.7499)).kind, 'mild');
});

test('cervicalHypermobility', () => {
  let r = C.cervicalHypermobility({ 'C2/3': 8, 'C3/4': 10, 'C4/5': 22, 'C5/6': 9 });
  deepEqual(r.positives, [{ segName: 'C4/5', deg: 22 }]);
  deepEqual(r.judged, ['C2/3', 'C3/4', 'C4/5', 'C5/6']);
  deepEqual(r.unjudged, []);

  r = C.cervicalHypermobility({ 'C3/4': 10, 'C4/5': 21, 'C5/6': 9 });
  deepEqual(r.positives, [{ segName: 'C4/5', deg: 21 }]); // 與 C5/6 差 12

  r = C.cervicalHypermobility({ 'C3/4': 10, 'C4/5': 21, 'C5/6': 10 });
  deepEqual(r.positives, []); // 差 11 不算

  r = C.cervicalHypermobility({ 'C2/3': 20, 'C3/4': 8 });
  deepEqual(r.positives, [{ segName: 'C2/3', deg: 20 }]);

  r = C.cervicalHypermobility({ 'C3/4': 9, 'C4/5': 'fused', 'C5/6': 21, 'C6/7': 8 });
  deepEqual(r.positives, [{ segName: 'C5/6', deg: 21 }]);
  deepEqual(r.unjudged, ['C3/4']);
  deepEqual(r.judged, ['C5/6', 'C6/7']);
  assert.ok(![...r.judged, ...r.unjudged].includes('C4/5'));

  r = C.cervicalHypermobility({ 'C3/4': null, 'C4/5': 22, 'C5/6': 10 });
  deepEqual(r.positives, [{ segName: 'C4/5', deg: 22 }]);
  deepEqual(r.unjudged, ['C3/4']);
  deepEqual(r.judged, ['C4/5', 'C5/6']);
});

test('cervicalHypermobility 單向與 deg 取整', () => {
  // 活動度小的那節不標
  const r = C.cervicalHypermobility({ 'C4/5': 5, 'C5/6': 20 });
  deepEqual(r.positives, [{ segName: 'C5/6', deg: 20 }]);
  const r2 = C.cervicalHypermobility({ 'C4/5': 22.6, 'C5/6': 5 });
  deepEqual(r2.positives, [{ segName: 'C4/5', deg: 23 }]);
  // 不跨過 null 比較
  const r3 = C.cervicalHypermobility({ 'C3/4': 2, 'C4/5': null, 'C5/6': 20 });
  deepEqual(r3.positives, []);
  deepEqual(r3.unjudged.sort(), ['C3/4', 'C4/5', 'C5/6']);
  deepEqual(C.cervicalHypermobility({}), { positives: [], judged: [], unjudged: [] });
});

test('R10 hypermobility 差值精確邊界與浮點雜訊', () => {
  deepEqual(C.cervicalHypermobility({ 'C4/5': 21, 'C5/6': 10 }).positives, []); // 剛好 11
  deepEqual(C.cervicalHypermobility({ 'C4/5': 21.0000000004, 'C5/6': 10 }).positives, []); // 雜訊
  assert.equal(C.cervicalHypermobility({ 'C4/5': 21.01, 'C5/6': 10 }).positives.length, 1);
});
