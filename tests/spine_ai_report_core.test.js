'use strict';

// spine-ai-report.html 的 report-core（電報式報告產生）測試。
const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { extractScriptById } = require('./html_script_harness');

const pagePath = path.join(__dirname, '..', 'spine-ai-report.html');
const ctx = { module: { exports: {} } };
vm.createContext(ctx);
vm.runInContext(extractScriptById(pagePath, 'rules-core'), ctx); // 定義全域 RulesCore
vm.runInContext(extractScriptById(pagePath, 'report-core'), ctx);
const C = ctx.module.exports;

const pt = (x, y) => ({ x, y });
const W = 40, H = 30;
const NAMES = ['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1'];

// 垂直堆疊的矩形椎體（前方朝左）。opts：
//   disc[i]：第 i 節與下一節的間距；shift[name]：該節（含以上）往前滑的像素；
//   ha[name]：該節前緣高度（上下各縮一半，使鄰近椎間盤不失衡）；
//   rotate[name]：以上終板後緣為軸剛體旋轉的角度（前下為正），該節與其下所有節一起轉。
function makeLevels(o = {}) {
  const disc = o.disc || [20, 20, 20, 20, 20, 20];
  const levels = {};
  let y = 100;
  NAMES.forEach((n, i) => {
    const ha = (o.ha && o.ha[n]) || H;
    const cut = (H - ha) / 2;
    levels[n] = {
      sup: { a: pt(0, y + cut), p: pt(W, y) },
      inf: { a: pt(0, y + H - cut), p: pt(W, y + H) },
    };
    y += H + (disc[i] || 20);
  });
  NAMES.forEach((n, i) => {
    let dx = 0;
    for (const [k, s] of Object.entries(o.shift || {})) if (NAMES.indexOf(k) >= i) dx -= s;
    if (dx) for (const e of ['sup', 'inf']) for (const k of ['a', 'p']) levels[n][e][k].x += dx;
  });
  for (const [k, deg] of Object.entries(o.rotate || {})) {
    const i0 = NAMES.indexOf(k);
    const piv = { ...levels[k].sup.p };
    const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    for (let i = i0; i < NAMES.length; i++) for (const e of ['sup', 'inf']) for (const kk of ['a', 'p']) {
      const q = levels[NAMES[i]][e][kk];
      const dx = q.x - piv.x, dy = q.y - piv.y;
      // 前方在左：前緣往下 = 逆時針於螢幕座標（x 向右、y 向下）
      levels[NAMES[i]][e][kk] = pt(piv.x + dx * c + dy * s, piv.y - dx * s + dy * c);
    }
  }
  return levels;
}

const plain = v => JSON.parse(JSON.stringify(v));
const analyze = (lv, o = {}) => C.analyzeImage(lv, { mode: 'neutral', instrumentedLevels: [], needsManual: [], ...o });
const single = (a, q) => C.buildReport({ mode: 'single', analyses: [a], qualitative: q });
const Q = { spondylosis: true, facetArthrosis: 'none', baastrup: false, boneDensity: 'normal',
  degenerativeEndplateChange: false, hardware: [], vertebroplastyLevels: [], aorticCalcification: true, otherIncidental: [] };

// 主案例：L2 ratio 0.78、L3 on L4 前滑 10%、L4/5 narrowing、L4/5 wedge 23°
function mainCase() {
  return makeLevels({ ha: { L2: 23.4 }, shift: { L3: 4, L4: 3.1 }, disc: [20, 20, 20, 20, 8, 20], rotate: { L5: 23 } });
}

test('單張主案例逐字比對', () => {
  const a = analyze(mainCase());
  assert.equal(single(a, Q), [
    'L-S Spine (Lat.):',
    'L2 compression fracture cannot be excluded.',
    'Grade 1 spondylolisthesis of L3 on L4.',
    'L4/5 disc space narrowing.',
    'Increased L4/5 wedge angle, 23 degree.',
    'Spondylosis of spine.',
    '',
    'Intimal calcification of aorta.',
  ].join('\n'));
});

test('degenerativeEndplateChange：一節與兩節的 narrowing 句', () => {
  const a = analyze(mainCase());
  const r = single(a, { ...Q, degenerativeEndplateChange: true });
  assert.ok(r.includes('\nDegenerative disc disease with L4/5 disc space narrowing.\n'));
  const two = { ...a, narrowing: ['L3/4', 'L4/5'] };
  assert.ok(single(two, { ...Q, degenerativeEndplateChange: true }).includes('Degenerative disc disease with L3/4 and L4/5 disc space narrowing.'));
  assert.ok(single(two, Q).includes('\nL3/4 and L4/5 disc space narrowing.\n'));
});

test('No definite compression fracture：無骨折且無 needsManual 才輸出', () => {
  const lv = makeLevels();
  const r = single(analyze(lv), Q).split('\n');
  assert.equal(r[1], 'No definite compression fracture.');
  const lv2 = makeLevels(); lv2.L3.sup.a = null;
  const a2 = analyze(lv2, { needsManual: ['L3'] });
  assert.ok(!single(a2, Q).includes('No definite compression fracture.'));
});

test('needsManual 的椎體與節段不判讀', () => {
  const lv = makeLevels({ ha: { L2: 23.4 } });
  const a = analyze(lv, { needsManual: ['L2'] });
  assert.deepEqual(plain(a.fractures), []);
  assert.ok(!('L1/2' in a.segments) && !('L2/3' in a.segments));
  assert.ok('L3/4' in a.segments);
  assert.deepEqual(plain(a.needsManual), ['L2']);
  // 缺角點但未列入 needsManual：仍不丟例外、不判
  const lv2 = makeLevels(); lv2.L4.inf.p = null;
  const b = analyze(lv2);
  assert.ok(!('L4/5' in b.segments) && ('L3/4' in b.segments));
});

test('固定節段不列 listhesis', () => {
  const lv = makeLevels({ shift: { L3: 4 } });
  assert.equal(analyze(lv).listheses.length, 1);
  assert.equal(analyze(lv, { instrumentedLevels: ['L3', 'L4'] }).listheses.length, 0);
  assert.equal(analyze(lv, { instrumentedLevels: ['L3'] }).listheses.length, 1);
});

test('後滑 30% → Moderate retrolisthesis', () => {
  const lv = makeLevels({ shift: { L2: -12 } });
  const r = single(analyze(lv), Q);
  assert.ok(r.includes('Moderate retrolisthesis of L2 on L3.'), r);
});

test('qualitative 措辭', () => {
  const a = { ...analyze(makeLevels()), lordosis: null };
  const r = single(a, { ...Q, spondylosis: false, facetArthrosis: 'lowerLumbar', baastrup: true, boneDensity: 'osteopenic',
    hardware: [{ description: 'posterior instrumental fixation and interbody fusion', levels: ['L5', 'L4'] }], vertebroplastyLevels: ['L3'],
    aorticCalcification: false, otherIncidental: ['Cholelithiasis'] });
  assert.equal(r, [
    'L-S Spine (Lat.):', 'No definite compression fracture.',
    'Status post L3 vertebroplasty.',
    'Status post L4-L5 posterior instrumental fixation and interbody fusion.',
    'Facet joint arthrosis of lower lumbar spine.',
    'Baastrup disease/kissing spinous processes of lower lumbar spine.',
    'Osteopenic change of visible bony structures.',
    '', 'Cholelithiasis.',
  ].join('\n'));
  const r2 = single(a, { ...Q, facetArthrosis: 'lumbar', boneDensity: 'diminished' });
  assert.ok(r2.includes('Facet joint arthrosis of lumbar spine.') && r2.includes('Generalized diminished bone density.'));
  assert.ok(single(a, { ...Q, boneDensity: 'osteoporotic' }).includes('Osteoporotic change of visible bony structures.'));
});

test('lordosis 位置：Baastrup 之後、bone density 之前', () => {
  const a = { ...analyze(makeLevels()), lordosis: 'loss' };
  const r = single(a, { ...Q, baastrup: true, boneDensity: 'diminished' }).split('\n');
  const i = r.indexOf('Loss of lordosis.');
  assert.ok(r[i - 1].startsWith('Baastrup') && r[i + 1].startsWith('Generalized'));
  const h = single({ ...a, lordosis: 'hyper' }, Q);
  assert.ok(h.includes('\nHyperlordosis.\n') && !h.includes('Loss of'));
});

// 動態：以 rotate 製造角度差（前下旋轉讓 L4/5 的 angle 變動）
const dynA = (lv, mode, o = {}) => analyze(lv, { mode, ...o });

test('動態：listhesis 後綴與兩張皆有', () => {
  const flex = dynA(makeLevels({ shift: { L3: 4 } }), 'flexion');
  const ext = dynA(makeLevels(), 'extension');
  const d = C.dynamicFindings(flex, ext);
  assert.equal(d.listheses[0].text, 'Grade 1 spondylolisthesis of L3 on L4, during flexion.');
  const d2 = C.dynamicFindings(ext, flex);
  assert.equal(d2.listheses[0].text, 'Grade 1 spondylolisthesis of L3 on L4, during extension.');
  const both = C.dynamicFindings(flex, dynA(makeLevels({ shift: { L3: 4 } }), 'extension'));
  assert.equal(both.listheses[0].text, 'Grade 1 spondylolisthesis of L3 on L4.');
  const r = C.buildReport({ mode: 'dynamic', analyses: [flex, ext], qualitative: Q });
  assert.ok(r.startsWith('L-S Spine (Flex.+Ext.):\nNo definite compression fracture.\nNo obvious hypermobility.\nGrade 1 spondylolisthesis of L3 on L4, during flexion.'));
});

test('動態：hypermobility 差 14 度；差 11.5 度不算；no obvious', () => {
  const a = dynA(makeLevels({ rotate: { L5: -2 } }), 'flexion');
  const b = dynA(makeLevels({ rotate: { L5: 12 } }), 'extension');
  const d = C.dynamicFindings(a, b);
  assert.deepEqual(plain(d.hypermobility), [{ segName: 'L4/5', deg: 14 }]);
  assert.ok(d.allMeasurable);
  const r = C.buildReport({ mode: 'dynamic', analyses: [a, b], qualitative: Q });
  assert.ok(r.includes('L4/5 hypermobility, with approximately 14-degree angular change.'));
  assert.ok(!r.includes('No obvious hypermobility.'));
  const c = dynA(makeLevels({ rotate: { L5: 0 } }), 'flexion');
  const e = dynA(makeLevels({ rotate: { L5: 11.5 } }), 'extension');
  const d3 = C.dynamicFindings(c, e);
  assert.deepEqual(plain(d3.hypermobility), []);
  const r3 = C.buildReport({ mode: 'dynamic', analyses: [c, e], qualitative: Q });
  assert.ok(r3.includes('No obvious hypermobility.'));
});

test('動態：有節段缺 geometry 時不輸出 No obvious hypermobility', () => {
  const lv = makeLevels(); lv.L2.inf.a = null;
  const a = dynA(lv, 'flexion', { needsManual: ['L2'] });
  const b = dynA(makeLevels(), 'extension');
  const d = C.dynamicFindings(a, b);
  assert.equal(d.allMeasurable, false);
  const r = C.buildReport({ mode: 'dynamic', analyses: [a, b], qualitative: Q });
  assert.ok(!r.includes('No obvious hypermobility.'));
  assert.ok(!r.includes('No definite compression fracture.'));
});

test('動態：只比較兩張都有 geometry 的節段', () => {
  const lv = makeLevels({ rotate: { L5: 30 } }); lv.L3.sup.a = null; // L3/4 與 L2/3 在 flexion 缺
  const a = dynA(lv, 'flexion', { needsManual: ['L3'] });
  const b = dynA(makeLevels({ rotate: { L5: 0 } }), 'extension');
  const d = C.dynamicFindings(a, b);
  assert.ok(!d.hypermobility.some(h => h.segName === 'L2/3' || h.segName === 'L3/4'));
  assert.ok(d.hypermobility.some(h => h.segName === 'L4/5'));
});

test('動態模式不輸出 wedge angle 與 lordosis', () => {
  const a = { ...dynA(mainCase(), 'flexion'), lordosis: 'loss' };
  const b = { ...dynA(mainCase(), 'extension'), lordosis: 'loss' };
  assert.ok(a.wedgeAngles.length > 0);
  const r = C.buildReport({ mode: 'dynamic', analyses: [a, b], qualitative: Q });
  assert.ok(!/wedge angle/.test(r) && !/lordosis/.test(r));
});

test('hypermobility 邊界：恰好 12.0 度不算；12.4 度印 12.4；14.2 度印 14', () => {
  const lvA = makeLevels({ rotate: { L5: 0 } });
  const exact = C.dynamicFindings(dynA(lvA, 'flexion'), dynA(makeLevels({ rotate: { L5: 12 } }), 'extension'));
  assert.deepEqual(plain(exact.hypermobility), []);
  const over = C.dynamicFindings(dynA(lvA, 'flexion'), dynA(makeLevels({ rotate: { L5: 12.4 } }), 'extension'));
  assert.deepEqual(plain(over.hypermobility), [{ segName: 'L4/5', deg: 12.4 }]);
  const r142 = C.dynamicFindings(dynA(lvA, 'flexion'), dynA(makeLevels({ rotate: { L5: 14.2 } }), 'extension'));
  assert.deepEqual(plain(r142.hypermobility), [{ segName: 'L4/5', deg: 14 }]);
});

test('R19：No definite 需至少一張、L1-L5 皆實際評估、無 needsManual', () => {
  assert.ok(!C.buildReport({ mode: 'single', analyses: [], qualitative: Q }).includes('No definite compression fracture.'));
  const lv = makeLevels(); delete lv.L3;
  assert.ok(!single(analyze(lv), Q).includes('No definite compression fracture.'));
  const lv2 = makeLevels(); lv2.L3.inf.p = null; // 缺角點但未列入 needsManual
  assert.ok(!single(analyze(lv2), Q).includes('No definite compression fracture.'));
  assert.ok(single(analyze(makeLevels()), Q).includes('No definite compression fracture.'));
});

test('degenerativeEndplateChange 無 narrowing → Degenerative disc disease.', () => {
  const r = single(analyze(makeLevels()), { ...Q, degenerativeEndplateChange: true });
  assert.ok(r.split('\n').includes('Degenerative disc disease.'));
});

test('hardware 句：單節與多節範圍', () => {
  const a = analyze(makeLevels());
  const r = single(a, { ...Q, hardware: [{ description: 'interbody cage', levels: ['L4'] }, { description: 'posterior instrumental fixation', levels: ['L5', 'S1', 'L4'] }] });
  assert.ok(r.includes('Status post L4 interbody cage.') && r.includes('Status post L4-S1 posterior instrumental fixation.'));
});

test('完整字串：動態報告順序', () => {
  const lvF = makeLevels({ shift: { L3: 4 }, disc: [20, 20, 20, 20, 8, 20], rotate: { L5: -2 } });
  const lvE = makeLevels({ disc: [20, 20, 20, 20, 8, 20], rotate: { L5: 12 } });
  const F2 = { level: 'L2', kind: 'definite', ratio: 0.7 };
  const flex = { ...dynA(lvF, 'flexion'), fractures: [F2] }, ext = dynA(lvE, 'extension');
  const q = { ...Q, facetArthrosis: 'lowerLumbar', boneDensity: 'diminished', hardware: [{ description: 'posterior instrumental fixation', levels: ['L5', 'S1'] }] };
  const r = C.buildReport({ mode: 'dynamic', analyses: [flex, ext], qualitative: q });
  assert.equal(r, [
    'L-S Spine (Flex.+Ext.):',
    'L2 compression fracture.',
    'Status post L5-S1 posterior instrumental fixation.',
    'L4/5 hypermobility, with approximately 14-degree angular change.',
    'Grade 1 spondylolisthesis of L3 on L4, during flexion.',
    'L4/5 disc space narrowing.',
    'Spondylosis of spine.',
    'Facet joint arthrosis of lower lumbar spine.',
    'Generalized diminished bone density.',
    '',
    'Intimal calcification of aorta.',
  ].join('\n'));
});

test('完整字串：術後 lateral 順序', () => {
  const a = analyze(makeLevels());
  const r = single({ ...a, fractures: [{ level: 'L2', kind: 'definite', ratio: 0.7 }], narrowing: ['L5/S1'], lordosis: null }, { ...Q, spondylosis: false, degenerativeEndplateChange: true, facetArthrosis: 'lowerLumbar',
    vertebroplastyLevels: ['L3'], hardware: [{ description: 'posterior instrumental fixation and interbody fusion', levels: ['L5', 'S1'] }],
    otherIncidental: ['Pelvic phleboliths'] });
  assert.equal(r, [
    'L-S Spine (Lat.):',
    'L2 compression fracture.',
    'Status post L3 vertebroplasty.',
    'Status post L5-S1 posterior instrumental fixation and interbody fusion.',
    'Degenerative disc disease with L5/S1 disc space narrowing.',
    'Facet joint arthrosis of lower lumbar spine.',
    '',
    'Intimal calcification of aorta.',
    'Pelvic phleboliths.',
  ].join('\n'));
});

// ---------- I3：前後角點對調不得成為所見，改列需人工核對 ----------

test('I3：S1 上終板前後對調（case10 型）→ 不報 Grade 5／163 度，L5/S1 列入 reviewSegments', () => {
  const lv = makeLevels({ shift: { L5: -2 } }); // 修正前：slip 105%（Grade 5）、wedge angle 180 度
  lv.S1.sup = { a: lv.S1.sup.p, p: lv.S1.sup.a };
  const a = analyze(lv);
  assert.deepEqual(plain(a.listheses), []);
  assert.deepEqual(plain(a.wedgeAngles), []);
  assert.ok(!('L5/S1' in a.segments));
  assert.deepEqual(plain(a.reviewSegments), ['L5/S1']);
  const r = single(a, Q);
  assert.ok(!/Grade 5|Grade 4|wedge angle|degree/.test(r), r);
  // R19 照原裁定：L1–L5 椎體高度都量得到，所以 No definite 仍會印（L5/S1 另列在未評估清單）
  assert.ok(r.includes('No definite compression fracture.'), r);
});

test('I3：椎體上下終板軸向相反 → 不判骨折、不算已評估、列入 reviewLevels，也不印 No definite', () => {
  const lv = makeLevels();
  lv.L3.sup = { a: pt(W, lv.L3.sup.a.y + 3), p: pt(0, lv.L3.sup.p.y) };
  const a = analyze(lv);
  assert.deepEqual(plain(a.fractures), []);
  assert.ok(!a.evaluatedLevels.includes('L3'));
  assert.deepEqual(plain(a.reviewLevels), ['L3']);
  assert.deepEqual(plain(a.reviewSegments), ['L2/3']); // L3 上終板與 L2 下終板反向；L3/4 用的是 L3 下終板，正常
  assert.ok(!single(a, Q).includes('No definite compression fracture.'));
  // 正常點位：清單為空
  const ok = analyze(makeLevels());
  assert.deepEqual(plain(ok.reviewLevels), []);
  assert.deepEqual(plain(ok.reviewSegments), []);
  assert.equal(ok.lordosisUnevaluable, false);
});

test('I3：T12 下終板前後對調 → 不印 lordosis，標記 lordosisUnevaluable', () => {
  const lv = makeLevels({ rotate: { L1: 40 } });
  const a0 = analyze(lv);
  const sw = makeLevels({ rotate: { L1: 40 } });
  sw.T12.inf = { a: sw.T12.inf.p, p: sw.T12.inf.a };
  const a = analyze(sw);
  assert.equal(a.lordosis, null);
  assert.equal(a.lordosisUnevaluable, true);
  assert.ok(a.reviewSegments.includes('T12/L1'));
  assert.ok(!/lordosis/i.test(single(a, Q)));
  assert.notEqual(a0.lordosisUnevaluable, true);
});

// ---------- I2：同一節段兩張方向相反 ----------

test('I2：flexion 前滑、extension 後滑 → 兩行各帶後綴；同方向仍為一行無後綴', () => {
  const flex = dynA(makeLevels({ shift: { L3: 4 } }), 'flexion');
  const ext = dynA(makeLevels({ shift: { L3: -4 } }), 'extension');
  const d = C.dynamicFindings(flex, ext);
  assert.deepEqual(plain(d.listheses.map(l => l.text)), [
    'Grade 1 spondylolisthesis of L3 on L4, during flexion.',
    'Mild retrolisthesis of L3 on L4, during extension.',
  ]);
  const r = C.buildReport({ mode: 'dynamic', analyses: [flex, ext], qualitative: Q }).split('\n');
  const i = r.indexOf('Grade 1 spondylolisthesis of L3 on L4, during flexion.');
  assert.ok(i > 0 && r[i + 1] === 'Mild retrolisthesis of L3 on L4, during extension.', r.join('\n'));
  // 反過來：flexion 後滑、extension 前滑
  const d2 = C.dynamicFindings(dynA(makeLevels({ shift: { L3: -4 } }), 'flexion'), dynA(makeLevels({ shift: { L3: 4 } }), 'extension'));
  assert.deepEqual(plain(d2.listheses.map(l => l.text)), [
    'Mild retrolisthesis of L3 on L4, during flexion.',
    'Grade 1 spondylolisthesis of L3 on L4, during extension.',
  ]);
  // 同方向（兩張都前滑）：一行、無後綴、取較大者
  const same = C.dynamicFindings(flex, dynA(makeLevels({ shift: { L3: 12 } }), 'extension'));
  assert.deepEqual(plain(same.listheses.map(l => l.text)), ['Grade 2 spondylolisthesis of L3 on L4.']);
});

// ---------- I4(c)：只有一張量得到 ----------

test('I4c：flexion 量到滑脫、extension 同節段無法量測 → 照報（flexion 後綴）並列入 singleViewSlips', () => {
  const flex = dynA(makeLevels({ shift: { L3: 4 } }), 'flexion');
  const lv = makeLevels(); lv.L4.sup.a = null;
  const ext = dynA(lv, 'extension', { needsManual: ['L4'] });
  const d = C.dynamicFindings(flex, ext);
  assert.deepEqual(plain(d.listheses.map(l => l.text)), ['Grade 1 spondylolisthesis of L3 on L4, during flexion.']);
  assert.deepEqual(plain(d.singleViewSlips), [{ segName: 'L3/4', measuredIn: 'flexion', unmeasuredIn: 'extension' }]);
  const r = C.buildReport({ mode: 'dynamic', analyses: [flex, ext], qualitative: Q });
  assert.ok(r.includes('Grade 1 spondylolisthesis of L3 on L4, during flexion.'), r);
  // 反向：只有 extension 量得到
  const d2 = C.dynamicFindings(dynA(lv, 'flexion', { needsManual: ['L4'] }), dynA(makeLevels({ shift: { L3: -4 } }), 'extension'));
  assert.deepEqual(plain(d2.listheses.map(l => l.text)), ['Mild retrolisthesis of L3 on L4, during extension.']);
  assert.deepEqual(plain(d2.singleViewSlips), [{ segName: 'L3/4', measuredIn: 'extension', unmeasuredIn: 'flexion' }]);
  // 兩張都量得到：singleViewSlips 為空
  assert.deepEqual(plain(C.dynamicFindings(flex, dynA(makeLevels(), 'extension')).singleViewSlips), []);
});
