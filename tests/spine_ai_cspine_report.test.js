'use strict';

// spine-ai-report.html 的 cspine-report（頸椎電報式報告組裝，純函式）測試。點位全部在測試內合成。
const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { extractScriptById } = require('./html_script_harness');

const pagePath = path.join(__dirname, '..', 'spine-ai-report.html');
const ctx = { module: { exports: {} } };
vm.createContext(ctx);
const load = (id, name) => {
  ctx.module = { exports: {} };
  vm.runInContext(extractScriptById(pagePath, id), ctx);
  ctx[name] = ctx.module.exports;
};
load('pipeline-core', 'PipelineCore');
load('rules-core', 'RulesCore');
load('report-core', 'ReportCore'); // 只用來確認腰椎 dynamicFindings 語意不變（R15）
load('cspine-rules', 'CervicalRules');
load('cspine-report', 'CervicalReport');
const CR = ctx.CervicalReport;
const plain = v => JSON.parse(JSON.stringify(v)); // 跨 vm realm 比對
const deepEqual = (a, b) => assert.deepEqual(plain(a), b);

// 所有報告輸出都不得有腰椎表頭、mm 或 %
const FORBIDDEN = /L-S Spine|mm\b|%/;
function build(input) {
  const text = CR.buildCervicalReport(input);
  assert.equal(typeof text, 'string');
  assert.doesNotMatch(text, FORBIDDEN);
  return text;
}
const linesOf = text => text.split('\n');

// ---------- 合成角點：矩形堆疊，前方朝左（x 小），影像 y 向下 ----------
const pt = (x, y) => ({ x, y });
const W = 40; // 終板長度
const ORDER = ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1'];
const flat = (y, dx = 0) => ({ a: pt(dx, y), p: pt(dx + W, y) });
const nullEnd = () => ({ a: null, p: null });

// names：要出現的節；disc：{ 'C5/6': 4 } 椎間高度（預設 20）；shift：{ C5: 6 } 該節往前（x 減）移幾像素
function stack({ names = ORDER, disc = {}, shift = {}, height = 60 } = {}) {
  const out = {};
  let y = 100;
  names.forEach((n, i) => {
    const dx = -(shift[n] || 0);
    if (i > 0) y += disc[`${names[i - 1]}/${n.replace(/^C/, '')}`] ?? disc[`${names[i - 1]}/${n}`] ?? 20;
    if (n === 'C2') { out.C2 = { inf: flat(y, dx) }; return; }
    if (n === 'T1') { out.T1 = { sup: flat(y, dx) }; return; }
    out[n] = { sup: flat(y, dx), inf: flat(y + height, dx) };
    y += height;
  });
  return out;
}

// 終板：後角 p 在 (W, y)，前角 a 依 deg（前開為正）旋轉；同 cspine-rules 測試
const rad = d => d * Math.PI / 180;
function tilted(y, deg) {
  const p = pt(W, y);
  return { a: pt(p.x - W * Math.cos(rad(deg)), p.y - W * Math.sin(rad(deg))), p };
}
// C2 下終板水平；C7 下終板相對前開 deg
function lordosisLevels(deg) {
  return { C2: { inf: flat(0) }, C7: { sup: flat(140), inf: tilted(200, -deg) } };
}

// ---------- 手寫的 CAnalysis／qualitative／CDyn（全部正常、完整評估） ----------
const SEGS = ['C2/3', 'C3/4', 'C4/5', 'C5/6', 'C6/7', 'C7/T1'];
function cleanA(over = {}) {
  const segments = {};
  for (const n of SEGS) segments[n] = { slipPercent: 0, angleDeg: 0, discA: 10, discP: 10, discMean: 10 };
  return Object.assign({
    mode: 'neutral', collapses: [], listheses: [], largeSlips: [], posteriorOnlySlips: [], segments, existingSegments: SEGS.slice(),
    fixedSegments: [], narrowing: [], narrowingBaseline: 'C2/3', lordosis: { deg: 20, finding: null, to: 'C7' },
    belowNote: null, reviewLevels: [], reviewSegments: [], needsManual: [],
  }, over);
}
function cleanQ(over = {}) {
  return Object.assign({
    boneDensity: 'normal', spondylosis: false, uncovertebral: false, facetArthrosis: false,
    opll: { present: false, levels: [] }, ankylosis: { present: false, levels: [] }, hardware: [], dish: false,
    atlantoaxialNormal: true, retropharyngealWidened: false, aorticCalcification: false, otherIncidental: [],
  }, over);
}
function cleanDyn(over = {}) {
  return Object.assign({
    listheses: [], largeSlips: [], posteriorOnlySlips: [], hypermobility: [], allMeasurable: true, unjudged: [],
    judged: SEGS.slice(), singleViewSlips: [],
  }, over);
}
const single = (a, q) => build({ mode: 'single', analyses: [a], qualitative: q });
const dynamic = (flex, ext, q, dyn) => build({ mode: 'dynamic', analyses: [flex, ext], qualitative: q, dyn });
const flexA = (over = {}) => cleanA(Object.assign({ mode: 'flexion', lordosis: null }, over));
const extA = (over = {}) => cleanA(Object.assign({ mode: 'extension' }, over));
const slip = (segName, direction, percent, suffix) => {
  const f = { segName, direction, percent, wording: direction === 'antero' ? 'gradeI' : 'mild' };
  if (suffix !== undefined) f.suffix = suffix;
  return f;
};

const UNREMARKABLE = 'Unremarkable bony structure.';
const AA_OK = 'The atlantoaxial distance is within normal limit.';
const RETRO_OK = 'No widening of retropharyngeal and retrotracheal space.';

// ===================== bodyChain／segmentChain =====================

test('bodyChain：連續段用斜線、跨字母保留字母', () => {
  assert.equal(CR.bodyChain(['C4', 'C5', 'C6']), 'C4/5/6');
  assert.equal(CR.bodyChain(['C6', 'C7', 'T1']), 'C6/7/T1');
  assert.equal(CR.bodyChain(['C6', 'C4', 'C5', 'C5']), 'C4/5/6'); // 排序、去重
  assert.equal(CR.bodyChain(['C3', 'C5', 'C6']), 'C3, C5/6');
  assert.equal(CR.bodyChain(['C5']), 'C5');
});

test('segmentChain：只合併共用椎體的相鄰節段（R5）', () => {
  assert.equal(CR.segmentChain(['C5/6', 'C6/7']), 'C5/6/7');
  assert.equal(CR.segmentChain(['C3/4', 'C5/6']), 'C3/4, C5/6');
  assert.equal(CR.segmentChain(['C6/7', 'C7/T1']), 'C6/7/T1');
  assert.equal(CR.segmentChain(['C6/7', 'C3/4', 'C4/5']), 'C3/4/5, C6/7');
  assert.equal(CR.segmentChain(['C4/5']), 'C4/5');
});

// ===================== analyzeCervical =====================

test('analyzeCervical：C2–C7＋T1 完整直立堆疊 → belowNote null、無 collapse、曲度約 0° 為 loss', () => {
  const a = CR.analyzeCervical(stack(), { mode: 'neutral' });
  assert.equal(a.mode, 'neutral');
  assert.equal(a.belowNote, null);
  deepEqual(a.collapses, []);
  deepEqual(a.existingSegments, SEGS);
  deepEqual(Object.keys(a.segments), SEGS);
  deepEqual(a.listheses, []);
  deepEqual(a.largeSlips, []);
  deepEqual(a.narrowing, []);
  assert.equal(a.narrowingBaseline, 'C2/3');
  deepEqual(a.reviewLevels, []);
  deepEqual(a.reviewSegments, []);
  deepEqual(a.needsManual, []);
  assert.equal(a.lordosis.finding, 'loss');
  assert.ok(Math.abs(a.lordosis.deg) < 1e-9);
  assert.equal(a.lordosis.to, 'C7');
});

test('analyzeCervical：Review Focus 1 — C7 只有上終板、沒有 T1', () => {
  const lv = stack({ names: ['C2', 'C3', 'C4', 'C5', 'C6', 'C7'] });
  lv.C7.inf = nullEnd(); // 被肩膀擋住
  const a = CR.analyzeCervical(lv, { mode: 'neutral' });
  assert.equal(a.belowNote, 'C6');
  assert.ok(a.segments['C6/7'], 'C6/7 仍用 C7 上終板量');
  assert.ok(a.existingSegments.includes('C6/7'));
  assert.equal(a.lordosis.to, 'C6');
  assert.ok(!a.collapses.some(c => c.level === 'C7'));
  assert.ok(!a.reviewLevels.includes('C7'));
  deepEqual(a.reviewSegments, []);
});

test('analyzeCervical：Review Focus 2 — 融合節段不判狹窄、不判滑脫', () => {
  // C5/6 很窄且 C5 往前滑 15%（C5 以上整段前移 6 像素，W = 40）
  const lv = stack({ disc: { 'C5/6': 4 }, shift: { C2: 6, C3: 6, C4: 6, C5: 6 } });
  const ref = CR.analyzeCervical(lv, { mode: 'neutral' });
  assert.ok(ref.narrowing.includes('C5/6'), '對照：未融合時判狹窄');
  assert.ok(ref.listheses.some(f => f.segName === 'C5/6'), '對照：未融合時判滑脫');

  const a = CR.analyzeCervical(lv, { mode: 'neutral', fixedLevels: ['C5', 'C6'] });
  deepEqual(a.fixedSegments, ['C5/6']);
  assert.ok(!a.narrowing.includes('C5/6'));
  assert.ok(!a.listheses.some(f => f.segName === 'C5/6'));
  assert.ok(!a.largeSlips.some(f => f.segName === 'C5/6'));
  assert.ok(a.existingSegments.includes('C5/6'));
});

test('analyzeCervical：C4 上終板前後對調 → reviewLevels C4、reviewSegments C3/4', () => {
  const lv = stack();
  const { a, p } = lv.C4.sup;
  lv.C4.sup = { a: p, p: a };
  const r = CR.analyzeCervical(lv, { mode: 'neutral' });
  assert.ok(r.reviewLevels.includes('C4'));
  assert.ok(r.reviewSegments.includes('C3/4'));
  assert.ok(!r.segments['C3/4']);
});

test('analyzeCervical：滑脫 ≥ 10% 進 listheses；超過 25%（wording null）進 largeSlips', () => {
  const small = CR.analyzeCervical(stack({ shift: { C2: 5, C3: 5 } }), {}); // C3/4 前滑 12.5%
  deepEqual(small.listheses.map(f => [f.segName, f.direction, f.wording]), [['C3/4', 'antero', 'gradeI']]);
  deepEqual(small.largeSlips, []);
  const big = CR.analyzeCervical(stack({ shift: { C2: 12, C3: 12 } }), {}); // 30%
  deepEqual(big.listheses, []);
  deepEqual(big.largeSlips.map(f => [f.segName, f.direction]), [['C3/4', 'antero']]);
});

test('analyzeCervical：needsManual 的節不量（椎體與相鄰節段）', () => {
  const a = CR.analyzeCervical(stack(), { needsManual: ['C4'] });
  deepEqual(a.needsManual, ['C4']);
  assert.ok(!a.segments['C3/4'] && !a.segments['C4/5']);
  assert.ok(a.existingSegments.includes('C3/4'));
  assert.ok(!a.reviewSegments.includes('C3/4'));
});

test('analyzeCervical：flexion 不算曲度；extension 與 neutral 同門檻（R3）', () => {
  assert.equal(CR.analyzeCervical(stack(), { mode: 'flexion' }).lordosis, null);
  assert.notEqual(CR.analyzeCervical(stack(), { mode: 'extension' }).lordosis, null);
  for (const deg of [15, 5, -12]) {
    const n = CR.analyzeCervical(lordosisLevels(deg), { mode: 'neutral' }).lordosis;
    const e = CR.analyzeCervical(lordosisLevels(deg), { mode: 'extension' }).lordosis;
    assert.notEqual(e, null);
    assert.equal(e.finding, n.finding);
    assert.ok(Math.abs(e.deg - deg) < 1e-9);
    assert.equal(CR.analyzeCervical(lordosisLevels(deg), { mode: 'flexion' }).lordosis, null);
  }
  assert.equal(CR.analyzeCervical(lordosisLevels(15), { mode: 'extension' }).lordosis.finding, null);
  assert.equal(CR.analyzeCervical(lordosisLevels(5), { mode: 'extension' }).lordosis.finding, 'loss');
  assert.equal(CR.analyzeCervical(lordosisLevels(-12), { mode: 'extension' }).lordosis.finding, 'reversal');
});

test('analyzeCervical：曲度下端略過 needsManual 的節', () => {
  const a = CR.analyzeCervical(stack(), { needsManual: ['C7'] });
  assert.equal(a.lordosis.to, 'C6');
  assert.equal(CR.analyzeCervical(stack(), { needsManual: ['C2'] }).lordosis, null);
});

test('analyzeCervical：R11 — 模型列出 C7 但四角全 null、T1 不可見 → 不算節段、不算未評估', () => {
  const lv = stack({ names: ['C2', 'C3', 'C4', 'C5', 'C6', 'C7'] });
  lv.C7 = { sup: nullEnd(), inf: nullEnd() };
  const a = CR.analyzeCervical(lv, { mode: 'neutral' });
  assert.ok(!a.existingSegments.includes('C6/7'));
  assert.ok(!a.existingSegments.includes('C7/T1'));
  assert.ok(!a.reviewSegments.includes('C6/7'));
  assert.ok(!a.reviewSegments.includes('C7/T1'));
  assert.ok(!a.reviewLevels.includes('C7'));
  assert.equal(a.belowNote, 'C6');
});

test('analyzeCervical：R12 — T1 上終板兩角都有、C7 缺一角 → belowNote null、needsManual 含 C7', () => {
  const lv = stack();
  lv.C7.inf.p = null;
  // needsManual 由呼叫端 Task 5 computeNeedsManual(levels, 'C') 產生；本檔不載入 ui-core，以 ['C7'] 代替
  const a = CR.analyzeCervical(lv, { mode: 'neutral', needsManual: ['C7'] });
  assert.equal(a.belowNote, null);
  assert.ok(a.needsManual.includes('C7'));
  assert.ok(!a.segments['C6/7'] && !a.segments['C7/T1']);
  // 沒有代替值時，C7/T1 仍量不到幾何（existingSegment 沒有幾何），所以 Unremarkable 仍會被擋
  const b = CR.analyzeCervical(lv, { mode: 'neutral' });
  b.lordosis = { deg: 15, finding: null, to: 'C6' }; // 排除直立堆疊 0° 的 loss，只看節段是否擋住
  assert.equal(b.belowNote, null);
  assert.ok(b.existingSegments.includes('C7/T1') && !b.segments['C7/T1']);
  assert.ok(!build({ mode: 'single', analyses: [b], qualitative: cleanQ() }).includes(UNREMARKABLE));
});

test('analyzeCervical：T1 可見時，C7 四角全 null 不套用 R11（C7 為必要節）', () => {
  const lv = stack();
  lv.C7 = { sup: nullEnd(), inf: nullEnd() };
  const a = CR.analyzeCervical(lv, { mode: 'neutral' });
  a.lordosis = { deg: 15, finding: null, to: 'C6' };
  assert.equal(a.belowNote, null);
  assert.ok(a.existingSegments.includes('C6/7') && a.existingSegments.includes('C7/T1'));
  assert.ok(!build({ mode: 'single', analyses: [a], qualitative: cleanQ() }).includes(UNREMARKABLE));
});

test('analyzeCervical：真實堆疊全部正常 → 可輸出 Unremarkable（端到端）', () => {
  // 曲度需 ≥ 10° 才不是 loss：用手寫曲度替換（直立堆疊約 0°）
  const a = CR.analyzeCervical(stack(), { mode: 'neutral' });
  a.lordosis = { deg: 15, finding: null, to: 'C7' };
  assert.equal(single(a, cleanQ()), [UNREMARKABLE, AA_OK, RETRO_OK].join('\n'));
});

// ===================== cervicalDynamic =====================

function dynSegs(angles) {
  const s = {};
  for (const [n, deg] of Object.entries(angles)) s[n] = { slipPercent: 0, angleDeg: deg, discA: 10, discP: 10, discMean: 10 };
  return s;
}

test('cervicalDynamic：滑脫後綴（單張才有、方向相反、兩張同向取較大）', () => {
  const segs = dynSegs({ 'C2/3': 0, 'C3/4': 0, 'C4/5': 0, 'C5/6': 0, 'C6/7': 0 });
  const names = Object.keys(segs);
  const flex = flexA({ segments: segs, existingSegments: names,
    listheses: [slip('C3/4', 'antero', 12), slip('C5/6', 'antero', 12), slip('C6/7', 'antero', 11)] });
  const ext = extA({ segments: segs, existingSegments: names,
    listheses: [slip('C4/5', 'retro', -12), slip('C5/6', 'antero', 14), slip('C6/7', 'retro', -10)] });
  const d = CR.cervicalDynamic(flex, ext);
  deepEqual(d.listheses.map(f => [f.segName, f.direction, f.wording, f.suffix]), [
    ['C3/4', 'antero', 'gradeI', 'flexion'],
    ['C4/5', 'retro', 'mild', 'extension'],
    ['C5/6', 'antero', 'gradeI', ''],
    ['C6/7', 'antero', 'gradeI', 'flexion'],
    ['C6/7', 'retro', 'mild', 'extension'],
  ]);
  assert.equal(d.listheses.find(f => f.segName === 'C5/6').percent, 14);
  deepEqual(d.largeSlips, []);
  deepEqual(d.singleViewSlips, []);
  deepEqual(d.hypermobility, []);
  assert.equal(d.allMeasurable, true);

  const text = dynamic(flex, ext, cleanQ(), d);
  const lines = linesOf(text);
  assert.equal(lines[0], 'No obvious hypermobility.');
  const idx = s => lines.indexOf(s);
  // 依 (direction, suffix) 分組，每組一行，組間依最上面那節排序
  assert.deepEqual(lines.slice(1, 4), [
    'Grade I spondylolisthesis of C3/4, C6/7 during flexion.',
    'Mild retrolisthesis of C4/5, C6/7 during extension.',
    'Grade I spondylolisthesis of C5/6.',
  ]);
  assert.ok(idx('Grade I spondylolisthesis of C5/6.') > 0);
});

test('cervicalDynamic：只有一張量得到幾何且有滑脫 → 帶該張後綴、記入 singleViewSlips', () => {
  const flex = flexA({ segments: dynSegs({ 'C3/4': 0, 'C4/5': 0 }), existingSegments: ['C3/4', 'C4/5'],
    listheses: [slip('C4/5', 'antero', 12)] });
  const ext = extA({ segments: dynSegs({ 'C3/4': 0 }), existingSegments: ['C3/4', 'C4/5'] });
  const d = CR.cervicalDynamic(flex, ext);
  deepEqual(d.listheses.map(f => [f.segName, f.suffix]), [['C4/5', 'flexion']]);
  deepEqual(d.singleViewSlips, [{ segName: 'C4/5', measuredIn: 'flexion', unmeasuredIn: 'extension' }]);
  deepEqual(d.unjudged, ['C3/4', 'C4/5']);
  assert.equal(d.allMeasurable, false);
});

test('cervicalDynamic：同向時任一張超過 25% → largeSlips，不輸出 Grade I 句', () => {
  const segs = dynSegs({ 'C3/4': 0, 'C4/5': 0 });
  const big = { segName: 'C4/5', direction: 'antero', percent: 30, wording: null };
  const flex = flexA({ segments: segs, existingSegments: ['C3/4', 'C4/5'], largeSlips: [big] });
  const ext = extA({ segments: segs, existingSegments: ['C3/4', 'C4/5'], listheses: [slip('C4/5', 'antero', 12)] });
  const d = CR.cervicalDynamic(flex, ext);
  deepEqual(d.listheses, []);
  deepEqual(d.largeSlips.map(f => [f.segName, f.direction, f.suffix]), [['C4/5', 'antero', '']]);
  const text = dynamic(flex, ext, cleanQ(), d);
  assert.ok(!linesOf(text).some(l => /listhesis/.test(l) && l.includes('C4/5')));
  assert.ok(!text.includes(UNREMARKABLE));
});

test('cervicalDynamic：hypermobility 角度變化量交給 cervicalHypermobility', () => {
  const names = ['C2/3', 'C3/4', 'C4/5', 'C5/6'];
  const flex = flexA({ segments: dynSegs({ 'C2/3': 8, 'C3/4': 10, 'C4/5': 22, 'C5/6': 9 }), existingSegments: names });
  const ext = extA({ segments: dynSegs({ 'C2/3': 0, 'C3/4': 0, 'C4/5': 0, 'C5/6': 0 }), existingSegments: names });
  const d = CR.cervicalDynamic(flex, ext);
  deepEqual(d.hypermobility, [{ segName: 'C4/5', deg: 22 }]);
  assert.equal(d.allMeasurable, true);
  const lines = linesOf(dynamic(flex, ext, cleanQ(), d));
  assert.equal(lines[0], 'Mild C4/5 hypermobility, angle change about 22 degree.');
  assert.ok(!lines.includes('No obvious hypermobility.'));
  assert.ok(!lines.includes(UNREMARKABLE));
});

test('cervicalDynamic：Review Focus 3 — flexion 到 C6/7、extension 只到 C5/6', () => {
  const fNames = ['C2/3', 'C3/4', 'C4/5', 'C5/6', 'C6/7'], eNames = fNames.slice(0, 4);
  const flex = flexA({ segments: dynSegs({ 'C2/3': 5, 'C3/4': 6, 'C4/5': 7, 'C5/6': 6, 'C6/7': 5 }),
    existingSegments: fNames, belowNote: 'C7' });
  const ext = extA({ segments: dynSegs({ 'C2/3': 0, 'C3/4': 0, 'C4/5': 0, 'C5/6': 0 }),
    existingSegments: eNames, belowNote: 'C6' });
  const d = CR.cervicalDynamic(flex, ext);
  assert.ok(d.unjudged.includes('C6/7'));
  assert.equal(d.allMeasurable, false);
  deepEqual(d.hypermobility, []);
  const lines = linesOf(dynamic(flex, ext, cleanQ(), d));
  assert.ok(lines.includes("*Below C6 couldn't be evaluated at lateral view."));
  assert.ok(!lines.some(l => l.startsWith('*Below C7')));
  assert.ok(!lines.includes('No obvious hypermobility.'));
  assert.ok(!lines.includes(UNREMARKABLE));
});

test('cervicalDynamic：R13 — 只在 flexion 固定的節段仍判 fused（兩張聯集）', () => {
  const names = ['C2/3', 'C3/4', 'C4/5', 'C5/6'];
  const fAngles = { 'C2/3': 14, 'C3/4': 15, 'C4/5': 22, 'C5/6': 2 };
  const eAngles = { 'C2/3': 0, 'C3/4': 0, 'C4/5': 0, 'C5/6': 0 };
  // 對照：沒有固定時 C4/5 與 C5/6 差 20 → 陽性
  const ref = CR.cervicalDynamic(flexA({ segments: dynSegs(fAngles), existingSegments: names }),
    extA({ segments: dynSegs(eAngles), existingSegments: names }));
  deepEqual(ref.hypermobility, [{ segName: 'C4/5', deg: 22 }]);

  const d = CR.cervicalDynamic(
    flexA({ segments: dynSegs(fAngles), existingSegments: names, fixedSegments: ['C5/6'] }),
    extA({ segments: dynSegs(eAngles), existingSegments: names }));
  assert.equal(d.changes['C5/6'], 'fused');
  deepEqual(d.hypermobility, []); // C4/5 只和 C3/4 比（差 7），不和 fused 的 C5/6 比
  assert.ok(!d.judged.includes('C5/6'));
  assert.ok(!d.unjudged.includes('C5/6'));
  deepEqual(d.judged, ['C2/3', 'C3/4', 'C4/5']);
  deepEqual(d.unjudged, []);
  assert.equal(d.allMeasurable, true);
});

// ===================== buildCervicalReport：句型與順序 =====================

test('buildCervicalReport：單張綜合例逐字相等', () => {
  const a = cleanA({
    listheses: [slip('C3/4', 'antero', 12), slip('C4/5', 'antero', 11)],
    collapses: [{ level: 'C5', kind: 'suspect', ratio: 0.78 }],
    narrowing: ['C5/6', 'C6/7'],
    lordosis: { deg: 3, finding: 'loss', to: 'C6' },
    belowNote: 'C6',
  });
  const q = cleanQ({ boneDensity: 'diminished', spondylosis: true, uncovertebral: true, facetArthrosis: true,
    atlantoaxialNormal: true, retropharyngealWidened: false, aorticCalcification: true,
    otherIncidental: ['Bilateral apical pleural fibrotic changes'] });
  assert.equal(single(a, q), [
    'Grade I spondylolisthesis of C3/4/5.',
    'Suspect mild C5 collapse.',
    'Generalized diminished bone density.',
    'Degenerative disc disease with C5/6/7 disc space narrowing.',
    'Loss of lordosis of spine.',
    'Spondylosis of spine.',
    'Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.',
    "*Below C6 couldn't be evaluated at lateral view.",
    'The atlantoaxial distance is within normal limit.',
    'No widening of retropharyngeal and retrotracheal space.',
    'Intimal calcification of aorta.',
    'Bilateral apical pleural fibrotic changes.',
  ].join('\n'));
});

test('buildCervicalReport：動態 No obvious hypermobility 與 allMeasurable', () => {
  assert.equal(linesOf(dynamic(flexA(), extA(), cleanQ(), cleanDyn()))[0], 'No obvious hypermobility.');
  const t = dynamic(flexA(), extA(), cleanQ(), cleanDyn({ allMeasurable: false, unjudged: ['C6/7'] }));
  assert.ok(!t.includes('No obvious hypermobility.'));
  assert.ok(!t.includes('hypermobility'));
  assert.ok(!t.includes(UNREMARKABLE));
});

test('buildCervicalReport：動態滑脫句（during flexion／extension、兩張都有不加後綴）', () => {
  const dyn = cleanDyn({ listheses: [
    slip('C5/6', 'antero', 12, ''), slip('C4/5', 'retro', -12, 'extension'), slip('C3/4', 'antero', 12, 'flexion')] });
  const lines = linesOf(dynamic(flexA(), extA(), cleanQ(), dyn));
  assert.deepEqual(lines.slice(0, 4), [
    'No obvious hypermobility.',
    'Grade I spondylolisthesis of C3/4 during flexion.',
    'Mild retrolisthesis of C4/5 during extension.',
    'Grade I spondylolisthesis of C5/6.',
  ]);
});

test('buildCervicalReport：同方向同後綴的滑脫合併成一行，依最上節排序', () => {
  const a = cleanA({ listheses: [slip('C6/7', 'retro', -11), slip('C3/4', 'antero', 12),
    slip('C4/5', 'retro', -11), slip('C5/6', 'antero', 12)] });
  const lines = linesOf(single(a, cleanQ()));
  assert.deepEqual(lines.slice(0, 2), [
    'Grade I spondylolisthesis of C3/4, C5/6.',
    'Mild retrolisthesis of C4/5, C6/7.',
  ]);
});

test('buildCervicalReport：動態曲度只用 extension（R3）', () => {
  const loss = dynamic(flexA(), extA({ lordosis: { deg: 5, finding: 'loss', to: 'C6' } }), cleanQ(), cleanDyn());
  assert.ok(linesOf(loss).includes('Loss of lordosis of spine.'));
  const t = dynamic(flexA({ lordosis: { deg: -20, finding: 'reversal', to: 'C6' } }),
    extA({ lordosis: { deg: 15, finding: null, to: 'C6' } }), cleanQ(), cleanDyn());
  assert.ok(!/lordosis/.test(t));
  // 陣列順序顛倒時仍依 mode 取 extension
  const swapped = build({ mode: 'dynamic', qualitative: cleanQ(), dyn: cleanDyn(), analyses: [
    extA({ lordosis: { deg: 15, finding: null, to: 'C6' } }),
    flexA({ lordosis: { deg: -20, finding: 'reversal', to: 'C6' } })] });
  assert.ok(!/lordosis/.test(swapped));
});

test('buildCervicalReport：collapse 兩張取較嚴重者', () => {
  const t = dynamic(flexA({ collapses: [{ level: 'C5', kind: 'suspect', ratio: 0.78 }] }),
    extA({ collapses: [{ level: 'C5', kind: 'mild', ratio: 0.7 }, { level: 'C4', kind: 'suspect', ratio: 0.79 }] }),
    cleanQ(), cleanDyn());
  const lines = linesOf(t);
  assert.ok(lines.indexOf('Suspect mild C4 collapse.') < lines.indexOf('Mild C5 collapse.'));
  assert.ok(lines.includes('Mild C5 collapse.'));
  assert.ok(!lines.includes('Suspect mild C5 collapse.'));
});

test('buildCervicalReport：動態狹窄取兩張聯集', () => {
  const t = dynamic(flexA({ narrowing: ['C5/6'] }), extA({ narrowing: ['C6/7'] }), cleanQ(), cleanDyn());
  assert.ok(linesOf(t).includes('Degenerative disc disease with C5/6/7 disc space narrowing.'));
});

test('buildCervicalReport：句型 — reversal、osteoporotic、uncovertebral／facet', () => {
  const lines = linesOf(single(cleanA({ lordosis: { deg: -15, finding: 'reversal', to: 'C7' } }),
    cleanQ({ boneDensity: 'osteoporotic', uncovertebral: true })));
  assert.ok(lines.includes('Reversal of lordosis of spine.'));
  assert.ok(lines.includes('Osteoporotic change of visible bony structures.'));
  assert.ok(lines.includes('Uncovertebral joint hypertrophy of cervical spine.'));
  assert.ok(!lines.some(l => /facet/.test(l)));

  const facetOnly = single(cleanA(), cleanQ({ facetArthrosis: true }));
  assert.ok(!linesOf(facetOnly).some(l => /facet/i.test(l)));
  assert.ok(!facetOnly.includes(UNREMARKABLE), '只有 facet 也不輸出 Unremarkable');
});

test('buildCervicalReport：hardware＋OPLL＋ankylosis＋DISH 依序', () => {
  const q = cleanQ({ hardware: [{ description: 'anterior fixation', levels: ['C6', 'C4', 'C5'] }],
    opll: { present: true, levels: ['C4', 'C5', 'C6'] }, ankylosis: { present: true, levels: ['C5', 'C6'] }, dish: true });
  const lines = linesOf(single(cleanA(), q));
  assert.deepEqual(lines.slice(0, 4), [
    'Status post anterior fixation of C4/5/6.',
    'Suspect ossification of posterior longitudinal ligament (OPLL) at C4/5/6 level.',
    'C5/6 ankylosis/fusion suspected.',
    'Suspect diffuse idiopathic skeletal hyperostosis (DISH).',
  ]);
  assert.ok(!lines.includes(UNREMARKABLE));
});

test('buildCervicalReport：hardware 沒有節段；OPLL／ankylosis 沒有節段不輸出但擋 Unremarkable', () => {
  const t1 = single(cleanA(), cleanQ({ hardware: [{ description: 'anterior fixation.', levels: [] }] }));
  assert.ok(linesOf(t1).includes('Status post anterior fixation.'));
  for (const key of ['opll', 'ankylosis']) {
    const t = single(cleanA(), cleanQ({ [key]: { present: true, levels: [] } }));
    assert.ok(!/OPLL|ankylosis/.test(t));
    assert.ok(!t.includes(UNREMARKABLE));
  }
});

test('buildCervicalReport：atlantoaxial／retropharyngeal 的 false、true 與 unclear', () => {
  const lines = linesOf(single(cleanA(), cleanQ({ atlantoaxialNormal: false, retropharyngealWidened: true })));
  assert.ok(lines.includes('Suspect widening of the atlantoaxial distance.'));
  assert.ok(lines.includes('Suspect widening of retropharyngeal and retrotracheal space.'));
  assert.ok(!lines.includes(AA_OK) && !lines.includes(RETRO_OK));
  assert.ok(!lines.includes(UNREMARKABLE));

  const t = single(cleanA(), cleanQ({ atlantoaxialNormal: 'unclear', retropharyngealWidened: 'unclear' }));
  assert.ok(!/atlantoaxial|retropharyngeal/.test(t));
});

test('buildCervicalReport：不連續狹窄、largeSlips 不出滑脫句', () => {
  const t = single(cleanA({ narrowing: ['C3/4', 'C5/6'] }), cleanQ());
  assert.ok(linesOf(t).includes('Degenerative disc disease with C3/4, C5/6 disc space narrowing.'));
  const big = single(cleanA({ largeSlips: [{ segName: 'C4/5', direction: 'antero', percent: 30, wording: null }] }), cleanQ());
  assert.ok(!linesOf(big).some(l => /listhesis/.test(l) && l.includes('C4/5')));
  assert.ok(!big.includes(UNREMARKABLE));
});

test('buildCervicalReport：otherIncidental 去空白、補句點、跳過空字串', () => {
  const t = single(cleanA({ lordosis: { deg: 3, finding: 'loss', to: 'C7' } }),
    cleanQ({ otherIncidental: ['  Calcified lymph node  ', '', '   ', 'Tracheal deviation.'] }));
  const lines = linesOf(t);
  assert.deepEqual(lines.slice(-2), ['Calcified lymph node.', 'Tracheal deviation.']);
  assert.ok(!lines.includes(''));
});

// ===================== Unremarkable =====================

test('Unremarkable：全部正常、T1 可見、完整評估', () => {
  assert.equal(single(cleanA(), cleanQ()), [UNREMARKABLE, AA_OK, RETRO_OK].join('\n'));
  assert.equal(dynamic(flexA(), extA(), cleanQ(), cleanDyn()),
    ['No obvious hypermobility.', UNREMARKABLE, AA_OK, RETRO_OK].join('\n'));
});

test('Unremarkable：T1 不可見（*Below C6）不擋；atlantoaxial unclear 不擋', () => {
  assert.equal(single(cleanA({ belowNote: 'C6' }), cleanQ()),
    [UNREMARKABLE, "*Below C6 couldn't be evaluated at lateral view.", AA_OK, RETRO_OK].join('\n'));
  assert.equal(single(cleanA(), cleanQ({ atlantoaxialNormal: 'unclear' })), [UNREMARKABLE, RETRO_OK].join('\n'));
});

test('Unremarkable：Review Focus 5 — 未完整評估時不輸出', () => {
  const cases = {
    needsManual: cleanA({ needsManual: ['C4'] }),
    narrowingBaseline: cleanA({ narrowingBaseline: null }),
    reviewSegments: cleanA({ reviewSegments: ['C3/4'] }),
    reviewLevels: cleanA({ reviewLevels: ['C4'] }),
    segmentWithoutGeometry: (() => { const a = cleanA(); delete a.segments['C4/5']; return a; })(),
    lordosisNull: cleanA({ lordosis: null }),
  };
  for (const [name, a] of Object.entries(cases)) {
    const t = single(a, cleanQ());
    assert.ok(!t.includes(UNREMARKABLE), name);
    assert.ok(!t.includes('Unremarkable'), name);
  }
  // 有固定節段卻沒有 hardware／ankylosis（輸入不一致）時也不輸出（fail closed）
  const fixedA = cleanA({ fixedSegments: ['C4/5'] });
  delete fixedA.segments['C4/5'];
  assert.ok(!single(fixedA, cleanQ()).includes(UNREMARKABLE));
});

test('Unremarkable：動態 — 任一張未完整、allMeasurable false、extension 曲度 null 都擋', () => {
  const cases = [
    [flexA({ needsManual: ['C4'] }), extA(), cleanDyn()],
    [flexA(), extA({ reviewSegments: ['C3/4'] }), cleanDyn()],
    [flexA({ narrowingBaseline: null }), extA(), cleanDyn()],
    [flexA(), extA(), cleanDyn({ allMeasurable: false })],
    [flexA(), extA({ lordosis: null }), cleanDyn()],
    [flexA(), flexA(), cleanDyn()], // 沒有 extension 那張
    [flexA(), extA(), cleanDyn({ largeSlips: [{ segName: 'C4/5', direction: 'antero', wording: null, suffix: '' }] })],
    [flexA({ listheses: [slip('C3/4', 'antero', 12)] }), extA(), cleanDyn()],
  ];
  cases.forEach(([f, e, d], i) => assert.ok(!dynamic(f, e, cleanQ(), d).includes(UNREMARKABLE), `case ${i}`));
});

test('Unremarkable：任何定性所見或缺值都擋（fail closed）', () => {
  const overrides = [
    { boneDensity: 'diminished' }, { boneDensity: undefined }, { spondylosis: true }, { uncovertebral: true },
    { facetArthrosis: true }, { aorticCalcification: true }, { dish: true }, { otherIncidental: ['Goiter'] },
    { atlantoaxialNormal: false }, { retropharyngealWidened: true }, { spondylosis: undefined },
    { hardware: [{ description: '', levels: ['C5'] }] },
    { dish: undefined }, { hardware: undefined }, { opll: undefined }, { ankylosis: undefined },
    { opll: { levels: [] } }, { ankylosis: { present: 'unclear', levels: [] } },
  ];
  for (const o of overrides) assert.ok(!single(cleanA(), cleanQ(o)).includes(UNREMARKABLE), JSON.stringify(o));
  assert.ok(!build({ mode: 'single', analyses: [], qualitative: cleanQ() }).includes(UNREMARKABLE));
  assert.ok(!build({ mode: 'single', analyses: [cleanA()] }).includes(UNREMARKABLE));
  const findings = [{ collapses: [{ level: 'C5', kind: 'suspect', ratio: 0.79 }] }, { narrowing: ['C5/6'] },
    { lordosis: { deg: 3, finding: 'loss', to: 'C7' } }, { listheses: [slip('C3/4', 'antero', 12)] }];
  for (const o of findings) assert.ok(!single(cleanA(o), cleanQ()).includes(UNREMARKABLE), JSON.stringify(o));
});

// ===================== R15：兩張模式下任一張固定的節段，兩張都不判節段所見 =====================

test('R15：flexion 的 hardware 涵蓋 C5–C6、extension 沒有；extension 的 C5/6 滑脫與狹窄不寫入報告', () => {
  const flex = CR.analyzeCervical(stack(), { mode: 'flexion', fixedLevels: ['C5', 'C6'] });
  // extension：C5/6 很窄、C5 以上前滑 15%
  const ext = CR.analyzeCervical(stack({ disc: { 'C5/6': 4 }, shift: { C2: 6, C3: 6, C4: 6, C5: 6 } }), { mode: 'extension' });
  deepEqual(flex.fixedSegments, ['C5/6']);
  deepEqual(ext.fixedSegments, []); // 單張介面不變（Task 6 逐張呼叫）
  assert.ok(ext.listheses.some(f => f.segName === 'C5/6'));
  assert.ok(ext.narrowing.includes('C5/6'));

  const d = CR.cervicalDynamic(flex, ext);
  assert.ok(!d.listheses.some(f => f.segName === 'C5/6'));
  assert.ok(!d.largeSlips.some(f => f.segName === 'C5/6'));
  assert.ok(!d.singleViewSlips.some(f => f.segName === 'C5/6'));
  assert.equal(d.changes['C5/6'], 'fused');
  assert.ok(!d.unjudged.includes('C5/6'), '融合節段不算未評估');
  assert.ok(!d.judged.includes('C5/6'));
  deepEqual(d.fixedSegments, ['C5/6']);

  const q = cleanQ({ hardware: [{ description: 'anterior fixation', levels: ['C5', 'C6'] }] });
  const text = build({ mode: 'dynamic', analyses: [flex, ext], qualitative: q });
  const lines = linesOf(text);
  assert.ok(lines.includes('Status post anterior fixation of C5/6.'));
  assert.ok(!lines.some(l => /listhesis|disc space narrowing/.test(l) && l.includes('C5/6')), text);
  assert.ok(!text.includes('Degenerative disc disease'));
  assert.ok(!text.includes(UNREMARKABLE));
});

test('R15：手寫的 dyn 帶有融合節段的滑脫時，報告仍依兩張 fixedSegments 聯集排除', () => {
  const dyn = cleanDyn({ listheses: [slip('C5/6', 'antero', 12, 'extension'), slip('C3/4', 'antero', 12, '')] });
  const t = dynamic(flexA({ fixedSegments: ['C5/6'] }), extA({ narrowing: ['C5/6', 'C6/7'] }), cleanQ(), dyn);
  const lines = linesOf(t);
  assert.ok(lines.includes('Grade I spondylolisthesis of C3/4.'));
  assert.ok(!lines.some(l => /listhesis/.test(l) && l.includes('C5/6')));
  assert.ok(lines.includes('Degenerative disc disease with C6/7 disc space narrowing.'));
});

test('R15：腰椎 dynamicFindings 語意不變（只在一張固定的節段仍照報另一張的滑脫）', () => {
  const RPT = ctx.ReportCore;
  const fx = { segments: { 'L4/5': { angleDeg: 0 } }, fixedSegments: ['L4/5'], listheses: [], existingSegments: ['L4/5'] };
  const ex = { segments: { 'L4/5': { angleDeg: 20 } }, fixedSegments: [], existingSegments: ['L4/5'],
    listheses: [{ segName: 'L4/5', direction: 'antero', percent: 15, grade: 1, upper: 'L4', lower: 'L5' }] };
  const d = RPT.dynamicFindings(fx, ex);
  deepEqual(d.listheses, [{ segName: 'L4/5', text: 'Grade 1 spondylolisthesis of L4 on L5, during extension.' }]);
  deepEqual(d.hypermobility, []);
});

// ===================== Fix round 1 =====================

test('中間整節缺漏（沒有 C5）：單張 → C4/5、C5/6 為沒有幾何的 existingSegments，不輸出 Unremarkable', () => {
  const lv = stack({ names: ['C2', 'C3', 'C4', 'C6', 'C7', 'T1'] });
  const a = CR.analyzeCervical(lv, { mode: 'neutral' });
  a.lordosis = { deg: 15, finding: null, to: 'C7' }; // 排除直立堆疊 0° 的 loss
  assert.ok(a.existingSegments.includes('C4/5') && a.existingSegments.includes('C5/6'));
  assert.ok(!a.segments['C4/5'] && !a.segments['C5/6']);
  assert.equal(a.belowNote, null);
  const t = single(a, cleanQ());
  assert.ok(!t.includes(UNREMARKABLE), t);
});

test('中間整節缺漏（沒有 C5）：動態 → C4/5、C5/6 在 unjudged，沒有 No obvious hypermobility', () => {
  const lv = stack({ names: ['C2', 'C3', 'C4', 'C6', 'C7', 'T1'] });
  const flex = CR.analyzeCervical(lv, { mode: 'flexion' });
  const ext = CR.analyzeCervical(lv, { mode: 'extension' });
  ext.lordosis = { deg: 15, finding: null, to: 'C7' };
  const d = CR.cervicalDynamic(flex, ext);
  assert.ok(d.unjudged.includes('C4/5') && d.unjudged.includes('C5/6'));
  assert.equal(d.allMeasurable, false);
  const t = build({ mode: 'dynamic', analyses: [flex, ext], qualitative: cleanQ(), dyn: d });
  assert.ok(!t.includes('No obvious hypermobility.'), t);
  assert.ok(!t.includes(UNREMARKABLE), t);
});

test('整節缺漏只補到 T1（可見時）或 lowestCompleteLevel；R11 與 Review Focus 1 不受影響', () => {
  // T1 不可見、最下完整節 C6：C6/7（C7 只有上終板）仍是有幾何的節段，C7/T1 不列
  const lv = stack({ names: ['C2', 'C3', 'C4', 'C5', 'C6', 'C7'] });
  lv.C7.inf = nullEnd();
  const a = CR.analyzeCervical(lv, {});
  deepEqual(a.existingSegments, ['C2/3', 'C3/4', 'C4/5', 'C5/6', 'C6/7']);
  assert.ok(a.segments['C6/7']);
  // 最下只到 C5（C6 以下沒有鍵）：不補 C5/6 以下
  const b = CR.analyzeCervical(stack({ names: ['C2', 'C3', 'C4', 'C5'] }), {});
  deepEqual(b.existingSegments, ['C2/3', 'C3/4', 'C4/5']);
  assert.equal(b.belowNote, 'C5');
});

test('動態：狹窄基準排除兩張 fixedSegments 聯集（撐高的融合椎間盤不當基準）', () => {
  // C3/4 有 cage 撐高（40），其他 20；flexion 的 hardware 涵蓋 C3–C4，extension 沒有
  const lv = stack({ disc: { 'C3/4': 40 } });
  const flex = CR.analyzeCervical(lv, { mode: 'flexion', fixedLevels: ['C3', 'C4'] });
  const ext = CR.analyzeCervical(lv, { mode: 'extension' });
  assert.equal(ext.narrowingBaseline, 'C3/4', '對照：單張分析以 C3/4 為基準');
  assert.ok(ext.narrowing.length > 0, '對照：單張會把其他節段判成狹窄');
  const d = CR.cervicalDynamic(flex, ext);
  assert.notEqual(d.narrowingByView.extension.baseline, 'C3/4');
  assert.notEqual(d.narrowingByView.extension.baseline, null);
  deepEqual(d.narrowingByView.extension.narrowed, []);
  deepEqual(d.narrowing, []);
  const q = cleanQ({ hardware: [{ description: 'anterior fixation', levels: ['C3', 'C4'] }] });
  const t = build({ mode: 'dynamic', analyses: [flex, ext], qualitative: q, dyn: d });
  assert.ok(!t.includes('disc space narrowing'), t);
});

test('Unremarkable：atlantoaxial／retropharyngeal／otherIncidental 缺值或非預期值都擋', () => {
  const overrides = [{ atlantoaxialNormal: undefined }, { retropharyngealWidened: undefined },
    { otherIncidental: undefined }, { atlantoaxialNormal: 'yes' }, { retropharyngealWidened: null }];
  for (const o of overrides) assert.ok(!single(cleanA(), cleanQ(o)).includes(UNREMARKABLE), JSON.stringify(o));
  const noKeys = cleanQ();
  delete noKeys.atlantoaxialNormal; delete noKeys.retropharyngealWidened; delete noKeys.otherIncidental;
  assert.ok(!single(cleanA(), noKeys).includes(UNREMARKABLE));
  // 'unclear' 仍可輸出
  assert.ok(single(cleanA(), cleanQ({ atlantoaxialNormal: 'unclear', retropharyngealWidened: 'unclear' })).includes(UNREMARKABLE));
});

// ---------- final review fix wave ----------
test('final I1：needsManual 低於 lowestCompleteLevel 的節 → *Below 延伸到它、相鄰節段列為必要但不判讀', () => {
  const lv = stack({ names: ['C2', 'C3', 'C4', 'C5', 'C6', 'C7'] });
  lv.C6 = { sup: nullEnd(), inf: nullEnd() };
  lv.C7 = { sup: nullEnd(), inf: nullEnd() };
  const before = CR.analyzeCervical(lv, { mode: 'neutral' });
  assert.equal(before.belowNote, 'C5');
  assert.ok(!before.existingSegments.includes('C5/6'));
  const a = CR.analyzeCervical(lv, { mode: 'neutral', needsManual: ['C6', 'C7'] });
  assert.equal(a.belowNote, 'C7');
  deepEqual(a.existingSegments, ['C2/3', 'C3/4', 'C4/5', 'C5/6', 'C6/7']);
  assert.ok(!('C5/6' in a.segments) && !('C6/7' in a.segments));
  // lowestCompleteLevel 為 null 時維持原行為（不寫 *Below）
  const none = { C2: { inf: nullEnd() }, C3: { sup: nullEnd(), inf: nullEnd() }, C4: { sup: nullEnd(), inf: nullEnd() } };
  assert.equal(CR.analyzeCervical(none, { mode: 'neutral', needsManual: ['C2', 'C3', 'C4'] }).belowNote, null);
  // T1 可見時仍不寫
  const t1 = stack({ names: ORDER });
  assert.equal(CR.analyzeCervical(t1, { mode: 'neutral', needsManual: ['C7'] }).belowNote, null);
});

test('final I4：曲度至少要 C2–C4（最下只到 C3 → lordosis null）', () => {
  const c3 = stack({ names: ['C2', 'C3', 'C4'] });
  c3.C4.inf = nullEnd();
  assert.equal(CR.analyzeCervical(c3, { mode: 'neutral' }).lordosis, null);
  assert.equal(CR.analyzeCervical(c3, { mode: 'extension' }).lordosis, null);
  const c4 = stack({ names: ['C2', 'C3', 'C4'] });
  const l = CR.analyzeCervical(c4, { mode: 'neutral' }).lordosis;
  assert.ok(l && l.to === 'C4', JSON.stringify(l));
});

test('final I3：hasNumber 與報告過濾（附帶所見、植入物描述）', () => {
  for (const s of ['5 mm nodule', 'Nodule 2cm', 'about 20%', 'MM lesion', 'C5-6 fixation']) assert.equal(CR.hasNumber(s), true, s);
  for (const s of ['Fibrotic change of lung apex', 'anterior fixation', 'Carotid artery calcification', 'commissure']) assert.equal(CR.hasNumber(s), false, s);
  const q = cleanQ({ otherIncidental: ['Nodule 5 mm', 'Fibrotic change of lung apex'],
    hardware: [{ description: 'two-level 2 plate', levels: ['C4', 'C5'] }, { description: 'anterior fixation', levels: ['C5', 'C6'] }] });
  const text = single(cleanA({ fixedSegments: ['C4/5', 'C5/6'] }), q);
  assert.doesNotMatch(text, /Nodule|plate/);
  assert.match(text, /Status post anterior fixation of C5\/6\./);
  assert.match(text, /Fibrotic change of lung apex\./);
});

// ===================== 2026-12-21 posterior-only 滑脫 =====================
// 後緣錯位但前緣沒跟著同向動：不進 listheses／largeSlips，只進 posteriorOnlySlips（未涵蓋清單）。
const pslip = (segName, direction, percent, suffix) => {
  const f = { segName, direction, percent, wording: null, posteriorOnly: true, anteriorPercent: 0 };
  if (suffix !== undefined) f.suffix = suffix;
  return f;
};

test('analyzeCervical：posterior-only 節段進 posteriorOnlySlips，不進 listheses／largeSlips，也不出句子', () => {
  // C2、C3 都往前移 5px：C3/4 後緣前滑 5/40 = 12.5%；再把 C3 下終板前角拉回原位（前緣沒動）→ 前緣位移 0 → posterior-only
  const lv = stack({ shift: { C2: 5, C3: 5 } });
  lv.C3.inf.a = pt(0, lv.C3.inf.a.y);
  const a = CR.analyzeCervical(lv, {});
  deepEqual(a.listheses, []);
  deepEqual(a.largeSlips, []);
  deepEqual(a.posteriorOnlySlips.map(f => [f.segName, f.direction, f.posteriorOnly]), [['C3/4', 'antero', true]]);
  assert.ok(Math.abs(a.posteriorOnlySlips[0].percent - 12.5) < 1e-6);
  assert.ok(Math.abs(a.posteriorOnlySlips[0].anteriorPercent) < 1e-6);
  a.lordosis = { deg: 15, finding: null, to: 'C7' };
  assert.ok(!linesOf(single(a, cleanQ())).some(l => /listhesis/.test(l)));
  // 對照：前緣同步移動 → 照報
  const ok = CR.analyzeCervical(stack({ shift: { C2: 5, C3: 5 } }), {});
  assert.equal(ok.posteriorOnlySlips.length, 0);
  assert.equal(ok.listheses.length, 1);
});

test('analyzeCervical：融合節段不判 posterior-only', () => {
  const lv = stack({ shift: { C2: 5, C3: 5 } });
  lv.C3.inf.a = pt(0, lv.C3.inf.a.y);
  const a = CR.analyzeCervical(lv, { fixedLevels: ['C3', 'C4'] });
  deepEqual(a.posteriorOnlySlips, []);
});

test('cervicalDynamic：一張 posterior-only、另一張真滑脫 → 句子帶真滑脫那張的後綴', () => {
  const segs = dynSegs({ 'C3/4': 0, 'C4/5': 0 });
  const names = Object.keys(segs);
  const flex = flexA({ segments: segs, existingSegments: names, posteriorOnlySlips: [pslip('C4/5', 'antero', 12)] });
  const ext = extA({ segments: segs, existingSegments: names, listheses: [slip('C4/5', 'antero', 12)] });
  const d = CR.cervicalDynamic(flex, ext);
  deepEqual(d.listheses.map(f => [f.segName, f.suffix]), [['C4/5', 'extension']]);
  deepEqual(d.posteriorOnlySlips.map(f => [f.segName, f.suffix]), [['C4/5', 'flexion']]);
  assert.ok(linesOf(dynamic(flex, ext, cleanQ(), d)).includes('Grade I spondylolisthesis of C4/5 during extension.'));
});

test('cervicalDynamic：兩張都 posterior-only → 沒有滑脫句，posteriorOnlySlips 兩筆各帶 suffix；fixed 節段不列', () => {
  const segs = dynSegs({ 'C3/4': 0, 'C4/5': 0, 'C5/6': 0 });
  const names = Object.keys(segs);
  const flex = flexA({ segments: segs, existingSegments: names,
    posteriorOnlySlips: [pslip('C4/5', 'antero', 12), pslip('C5/6', 'retro', -11)] });
  const ext = extA({ segments: segs, existingSegments: names, posteriorOnlySlips: [pslip('C4/5', 'antero', 13)] });
  const d = CR.cervicalDynamic(flex, ext);
  deepEqual(d.listheses, []);
  deepEqual(d.largeSlips, []);
  deepEqual(d.posteriorOnlySlips, [
    { segName: 'C4/5', direction: 'antero', percent: 12, suffix: 'flexion' },
    { segName: 'C4/5', direction: 'antero', percent: 13, suffix: 'extension' },
    { segName: 'C5/6', direction: 'retro', percent: -11, suffix: 'flexion' },
  ]);
  assert.ok(!linesOf(dynamic(flex, ext, cleanQ(), d)).some(l => /listhesis/.test(l)));
  // C5/6 任一張融合 → 兩張都不列
  const fixedFlex = { ...flex, fixedSegments: ['C5/6'] };
  deepEqual(CR.cervicalDynamic(fixedFlex, ext).posteriorOnlySlips.map(f => f.segName), ['C4/5', 'C4/5']);
});

test('cervicalDynamic：R15 跨張——flexion 該節 posterior-only、extension 標為 fixed → 不列該節', () => {
  const segs = dynSegs({ 'C3/4': 0, 'C4/5': 0 });
  const names = Object.keys(segs);
  const flex = flexA({ segments: segs, existingSegments: names, posteriorOnlySlips: [pslip('C4/5', 'antero', 12)] });
  const ext = extA({ segments: segs, existingSegments: names, fixedSegments: ['C4/5'] });
  deepEqual(CR.cervicalDynamic(flex, ext).posteriorOnlySlips, []);
});

// 2026-12-21 醫師裁定：posterior-only 也擋 Unremarkable（仍不寫滑脫句，只列未涵蓋清單）
test('Unremarkable：只有 posterior-only、其餘乾淨 → 單張不輸出 Unremarkable 也沒有滑脫句', () => {
  const a = cleanA({ posteriorOnlySlips: [pslip('C4/5', 'antero', 12)] });
  const t = single(a, cleanQ());
  assert.ok(!t.includes(UNREMARKABLE), t);
  assert.ok(!/listhesis/.test(t), t);
  assert.equal(single(cleanA({ posteriorOnlySlips: [] }), cleanQ()), [UNREMARKABLE, AA_OK, RETRO_OK].join('\n')); // 對照
});

test('Unremarkable：只有 posterior-only、其餘乾淨 → 動態不輸出 Unremarkable 也沒有滑脫句', () => {
  const po = [{ segName: 'C4/5', direction: 'antero', percent: 12, suffix: 'flexion' }];
  // 只有 dyn 帶 posteriorOnlySlips（動態分支）
  const t1 = dynamic(flexA(), extA(), cleanQ(), cleanDyn({ posteriorOnlySlips: po }));
  assert.ok(!t1.includes(UNREMARKABLE), t1);
  assert.ok(!/listhesis/.test(t1), t1);
  // 只有單張分析帶 posteriorOnlySlips（imageHasFinding，每一張都適用）
  const t2 = dynamic(flexA(), extA({ posteriorOnlySlips: [pslip('C4/5', 'antero', 12)] }), cleanQ(), cleanDyn());
  assert.ok(!t2.includes(UNREMARKABLE), t2);
  assert.equal(dynamic(flexA(), extA(), cleanQ(), cleanDyn()), ['No obvious hypermobility.', UNREMARKABLE, AA_OK, RETRO_OK].join('\n')); // 對照
});
