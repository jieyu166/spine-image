'use strict';

// spine-ai-report.html 的 rules-core（純函式，只用角點）測試。
const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const { extractScriptById } = require('./html_script_harness');

const pagePath = path.join(__dirname, '..', 'spine-ai-report.html');
const ctx = { module: { exports: {} } };
vm.createContext(ctx);
vm.runInContext(extractScriptById(pagePath, 'rules-core'), ctx);
const R = ctx.module.exports;

const near = (a, b, eps = 0.01) => assert.ok(Math.abs(a - b) < eps, `${a} !~ ${b}`);
const pt = (x, y) => ({ x, y });
const W = 40; // 終板長度；前方朝左（x 小），影像 y 向下

// 矩形椎體：上緣 yTop，前高 ha、後高 hp，前方在 x0
function body(x0, yTop, ha, hp) {
  return {
    sup: { a: pt(x0, yTop), p: pt(x0 + W, yTop) },
    inf: { a: pt(x0, yTop + ha), p: pt(x0 + W, yTop + hp) },
  };
}

// 下椎 L 的上終板在 yL，上椎 U 的下終板在 yL - disc，並依 slip（往前的像素數）與角度 deg（前開為正）調整
function segmentPair(slip = 0, deg = 0, disc = 10) {
  const L = body(0, 100, 30, 30);
  const th = deg * Math.PI / 180;
  const piY = 100 - disc;
  const PI = pt(W - slip, piY);
  const AI = pt(PI.x - W * Math.cos(th), piY - W * Math.sin(th));
  const U = { sup: { a: pt(AI.x, AI.y - 30), p: pt(PI.x, PI.y - 30) }, inf: { a: AI, p: PI } };
  return { U, L };
}

function rotateVertebra(v, deg, cx = 200, cy = 200) {
  const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
  const rp = p => p && pt(cx + (p.x - cx) * c - (p.y - cy) * s, cy + (p.x - cx) * s + (p.y - cy) * c);
  const re = e => e && { a: rp(e.a), p: rp(e.p) };
  return { sup: re(v.sup), inf: re(v.inf) };
}

test('RULES 常數', () => {
  assert.equal(R.RULES.fracture.possible, 0.8);
  assert.equal(R.RULES.fracture.definite, 0.75);
  assert.equal(R.RULES.hypermobilityDeg, 12);
  assert.equal(R.RULES.wedgeAngle.default, 20);
  assert.equal(R.RULES.wedgeAngle['L5/S1'], 25);
});

test('fractureFinding：矩形不判；0.78 possible；0.70 definite；缺點 null', () => {
  assert.equal(R.fractureFinding('L1', body(0, 0, 30, 30)), null);
  const p = R.fractureFinding('L2', body(0, 0, 23.4, 30));
  assert.equal(p.kind, 'possible'); assert.equal(p.level, 'L2'); near(p.ratio, 0.78);
  const d = R.fractureFinding('L3', body(0, 0, 21, 30));
  assert.equal(d.kind, 'definite'); near(d.ratio, 0.7);
  const v = body(0, 0, 30, 30); v.sup.p = null;
  assert.equal(R.vertebraHeights(v), null);
  assert.equal(R.fractureFinding('L1', v), null);
});

test('vertebraHeights：前方在右側也成立', () => {
  const v = body(0, 0, 24, 30);
  const m = { sup: { a: pt(W, 0), p: pt(0, 0) }, inf: { a: pt(W, 24), p: pt(0, 30) } };
  const a = R.vertebraHeights(v), b = R.vertebraHeights(m);
  near(a.Ha, b.Ha); near(a.Hp, b.Hp); near(a.Ha, 24, 0.2); near(a.Hp, 30, 0.2); // 梯形：沿平均軸法線投影，略小於垂直差
});

test('listhesis：前滑 10% grade 1；4% null；後滑 30% retro Moderate', () => {
  let { U, L } = segmentPair(4); // 10% of 40
  let g = R.segmentGeometry(U, L);
  near(g.slipPercent, 10);
  const f = R.listhesisFinding('L3/4', g);
  assert.equal(f.direction, 'antero'); assert.equal(f.grade, 1); near(f.percent, 10);
  ({ U, L } = segmentPair(1.6));
  assert.equal(R.listhesisFinding('L3/4', R.segmentGeometry(U, L)), null);
  ({ U, L } = segmentPair(-12));
  const r = R.listhesisFinding('L3/4', R.segmentGeometry(U, L));
  assert.equal(r.direction, 'retro'); assert.equal(r.grade, 'Moderate'); near(r.percent, -30);
  assert.equal(R.listhesisFinding('L3/4', { slipPercent: 60 }).grade, 3);
  assert.equal(R.listhesisFinding('L3/4', { slipPercent: 120 }).grade, 5);
  assert.equal(R.listhesisFinding('L3/4', { slipPercent: -10 }).grade, 'Mild');
  assert.equal(R.listhesisFinding('L3/4', { slipPercent: -80 }).grade, 'Severe');
});

test('旋轉不變性：繞影像中心旋轉 15 度', () => {
  const { U, L } = segmentPair(6, 9, 12);
  const g0 = R.segmentGeometry(U, L);
  const g1 = R.segmentGeometry(rotateVertebra(U, 15), rotateVertebra(L, 15));
  near(g0.slipPercent, g1.slipPercent); near(g0.angleDeg, g1.angleDeg);
  near(g0.discA, g1.discA); near(g0.discP, g1.discP);
  near(g0.angleDeg, 9);
  const h0 = R.vertebraHeights(L), h1 = R.vertebraHeights(rotateVertebra(L, 15));
  near(h0.Ha, h1.Ha); near(h0.Hp, h1.Hp);
  // 鏡射（前方在右）同樣成立
  const mir = v => { const f = p => p && pt(400 - p.x, p.y); const e = x => x && { a: f(x.a), p: f(x.p) }; return { sup: e(v.sup), inf: e(v.inf) }; };
  const g2 = R.segmentGeometry(mir(U), mir(L));
  near(g0.slipPercent, g2.slipPercent); near(g0.angleDeg, g2.angleDeg);
});

test('segmentGeometry：椎間盤高度與缺點', () => {
  const { U, L } = segmentPair(0, 0, 10);
  const g = R.segmentGeometry(U, L);
  near(g.discA, 10); near(g.discP, 10); near(g.discMean, 10);
  const bad = { sup: U.sup, inf: { a: null, p: U.inf.p } };
  assert.equal(R.segmentGeometry(bad, L), null);
  assert.equal(R.segmentGeometry(null, L), null);
});

const mk = h => ({ discA: h, discP: h, discMean: h });
const NAMES = ['L1/2', 'L2/3', 'L3/4', 'L4/5', 'L5/S1'];
const segs = hs => Object.fromEntries(hs.map((h, i) => [NAMES[i], mk(h)]));
const plain = v => JSON.parse(JSON.stringify(v));

test('narrowingFindings', () => {
  assert.deepEqual(plain(R.narrowingFindings(segs([40, 45, 50, 55, 30]))), []);
  assert.deepEqual(plain(R.narrowingFindings(segs([40, 45, 38, 55, 30]))), ['L3/4']);
  assert.deepEqual(plain(R.narrowingFindings(segs([40, 45, 50, 44, 30]))), ['L4/5']);
  assert.deepEqual(plain(R.narrowingFindings(segs([40, 45, 50, 47, 30]))), []);
  const o = segs([40, 45, 50, 55, 30]); o['L2/3'] = { discA: -2, discP: 3, discMean: 0.5 };
  assert.ok(R.narrowingFindings(o).includes('L2/3'));
  // 鄰居比例規則（①）：中間節段遠小於兩側
  assert.deepEqual(plain(R.narrowingFindings(segs([50, 20, 50, 50, 30]))), ['L2/3']);
});

test('wedgeAngleFinding：L5/S1 門檻為 >25°（White & Panjabi），L4/5 仍為 >20°', () => {
  assert.equal(R.wedgeAngleFinding('L5/S1', { angleDeg: 21.6 }), null);
  assert.equal(R.wedgeAngleFinding('L5/S1', { angleDeg: 25 }), null);
  assert.deepEqual(plain(R.wedgeAngleFinding('L5/S1', { angleDeg: 26 })), { segName: 'L5/S1', deg: 26 });
  assert.deepEqual(plain(R.wedgeAngleFinding('L4/5', { angleDeg: 21 })), { segName: 'L4/5', deg: 21 });
});

test('wedgeAngleFinding', () => {
  assert.deepEqual(plain(R.wedgeAngleFinding('L4/5', { angleDeg: 21 })), { segName: 'L4/5', deg: 21 });
  assert.equal(R.wedgeAngleFinding('L4/5', { angleDeg: 19 }), null);
  assert.deepEqual(plain(R.wedgeAngleFinding('L2/3', { angleDeg: 15 })), { segName: 'L2/3', deg: 15 });
  assert.equal(R.wedgeAngleFinding('L4/5', { angleDeg: -10 }), null);
  const { U, L } = segmentPair(0, 21);
  assert.equal(R.wedgeAngleFinding('L4/5', R.segmentGeometry(U, L)).deg, 21);
});

test('segmentName', () => {
  assert.equal(R.segmentName('L4', 'L5'), 'L4/5');
  assert.equal(R.segmentName('T12', 'L1'), 'T12/L1');
  assert.equal(R.segmentName('L5', 'S1'), 'L5/S1');
});

// T12 下終板與 L5 下終板的夾角（前開為正）
function lordosisLevels(deg) {
  const th = deg * Math.PI / 180;
  const L5pi = pt(W, 500);
  const L5ai = pt(0, 500);
  const pi = pt(W, 100);
  const ai = pt(W - W * Math.cos(th), 100 - W * Math.sin(th));
  return { T12: { inf: { a: ai, p: pi } }, L5: { sup: { a: pt(0, 470), p: pt(W, 470) }, inf: { a: L5ai, p: L5pi } } };
}

test('lordosisFinding', () => {
  assert.equal(R.lordosisFinding(lordosisLevels(15)), 'loss');
  assert.equal(R.lordosisFinding(lordosisLevels(30)), null);
  assert.equal(R.lordosisFinding(lordosisLevels(50)), 'hyper');
  assert.equal(R.lordosisFinding({}), null);
});

// ---------- I3：前後角點對調（相鄰終板軸向相反）----------

const swapSup = v => ({ ...v, sup: { a: v.sup.p, p: v.sup.a } });

test('axesOpposed：同向不算；夾角 > 60 度或反向算對調', () => {
  const a = pt(0, 0), p = pt(40, 0);
  assert.equal(R.axesOpposed(a, p, pt(0, 10), pt(40, 10)), false);
  const at = (deg) => pt(40 - 40 * Math.cos(deg * Math.PI / 180), 10 - 40 * Math.sin(deg * Math.PI / 180));
  assert.equal(R.axesOpposed(a, p, at(59), pt(40, 10)), false);
  assert.equal(R.axesOpposed(a, p, at(61), pt(40, 10)), true);
  assert.equal(R.axesOpposed(a, p, pt(40, 10), pt(0, 10)), true); // 前後對調 = 180 度
  assert.equal(R.axesOpposed(a, p, pt(20, 0), pt(20, 50)), true); // 90 度：dot = 0
  // 指定 maxDeg（lordosis 用 90 度：只擋 dot <= 0）
  assert.equal(R.axesOpposed(a, p, at(70), pt(40, 10), 90), false);
  assert.equal(R.axesOpposed(a, p, pt(40, 10), pt(0, 10), 90), true);
});

test('segmentGeometry：下節上終板前後對調（case10 型）→ null，不再算出 Grade 5 與 163 度', () => {
  // 修正前：這組點算出 slip 105%（Grade 5）與 wedge angle 163 度
  const { U, L } = segmentPair(-2, 17, 10);
  const g0 = R.segmentGeometry(U, L);
  near(g0.angleDeg, 17);
  // 正常方向：UPI−LPS = (2, −10)，eD 在 8.5°（eL 與 eU 夾 17°）：
  // slip = 100·(−2·cos8.5° + 10·sin8.5°)/40 ≈ −1.25%（舊 eL 投影為 −5%），遠低於 8%，視為誤差
  near(g0.slipPercent, 100 * (-2 * Math.cos(8.5 * Math.PI / 180) + 10 * Math.sin(8.5 * Math.PI / 180)) / W, 1e-9);
  assert.equal(R.listhesisFinding('L5/S1', g0), null);
  const g = R.segmentGeometry(U, swapSup(L));
  assert.equal(g, null);
  assert.equal(R.listhesisFinding('L5/S1', g), null);
  assert.equal(R.wedgeAngleFinding('L5/S1', g), null);
  // 上節下終板對調同樣不算
  const swapInf = v => ({ ...v, inf: { a: v.inf.p, p: v.inf.a } });
  assert.equal(R.segmentGeometry(swapInf(U), L), null);
  // 夾角 45 度（未超過 60）仍正常計算
  const w = segmentPair(0, 45, 10);
  near(R.segmentGeometry(w.U, w.L).angleDeg, 45);
});

test('vertebraHeights／fractureFinding：上下終板軸向相反 → null（不判骨折）', () => {
  const v = body(0, 0, 30, 30);
  assert.ok(R.vertebraHeights(v));
  assert.equal(R.vertebraHeights(swapSup(v)), null);
  // 近乎相反（對調後略傾斜）：修正前算出 Ha < 0 卻仍算「已評估」
  const near180 = body(0, 0, 30, 30); near180.sup = { a: pt(40, 3), p: pt(0, 0) };
  assert.equal(R.vertebraHeights(near180), null);
  assert.equal(R.fractureFinding('L3', near180), null);
  // 上終板傾斜 50 度仍可計算
  const t = body(0, 0, 30, 30);
  t.sup.a = pt(40 - 40 * Math.cos(50 * Math.PI / 180), -40 * Math.sin(50 * Math.PI / 180));
  assert.ok(R.vertebraHeights(t));
});

test('lordosisFinding：T12 下終板前後對調 → null（不印 Hyperlordosis）', () => {
  const lv = lordosisLevels(30);
  const sw = { ...lv, T12: { inf: { a: lv.T12.inf.p, p: lv.T12.inf.a } } };
  assert.equal(R.lordosisFinding(sw), null);
  assert.equal(R.lordosisFinding(lordosisLevels(50)), 'hyper');
});

// ---------- 2026-12-21 滑脫：投影到上下終板角平分線 eD ----------
// 對稱椎間：下椎上終板 LAS=(0,100)、LPS=(W,100)，eL=(-1,0)；上椎下終板方向 eU 與 eL 夾 deg 度（前開）。
// 角平分線 eD = unit(eU+eL)，上椎下終板是下椎上終板對 eD 的鏡射，所以 UPI−LPS 垂直於 eD 時，
// 前、後緣沿 eD 的位移都是 0。extraAnt 讓上終板在前緣多延伸（比下終板寬）。
function bisectorPair({ deg = 20, shift = 0, extraAnt = 0, rise = 10 } = {}) {
  const th = deg * Math.PI / 180, h = th / 2;
  const eD = pt(-Math.cos(h), -Math.sin(h));
  const nD = pt(Math.sin(h), -Math.cos(h)); // 朝上（朝向椎間盤另一側）
  const LAS = pt(0, 100), LPS = pt(W, 100);
  const UPI = pt(LPS.x + rise * nD.x + shift * eD.x, LPS.y + rise * nD.y + shift * eD.y);
  const eU = pt(-Math.cos(th), -Math.sin(th));
  const UAI = pt(UPI.x + (W + extraAnt) * eU.x, UPI.y + (W + extraAnt) * eU.y);
  const U = { sup: { a: pt(UAI.x, UAI.y - 30), p: pt(UPI.x, UPI.y - 30) }, inf: { a: UAI, p: UPI } };
  const L = { sup: { a: LAS, p: LPS }, inf: { a: pt(0, 130), p: pt(W, 130) } };
  return { U, L, eD };
}

test('slipPercent：夾角 20 度、UPI−LPS 垂直於角平分線 → 0（舊的 eL 投影會得到非 0）', () => {
  const { U, L } = bisectorPair({ deg: 20 });
  // 舊算法：UPI−LPS = rise·nD，dot(·, eL) = rise·sin(10°)·… ≠ 0（約 −10·0.1736/40 = −4.34%）
  near(R.segmentGeometry(U, L).slipPercent, 0, 1e-9);
});

test('anteriorSlipPercent：純平移前後緣相等 = 100·d/W；上終板較寬時前緣 > 後緣', () => {
  const d = 6;
  const tp = bisectorPair({ deg: 20, shift: d });
  const t = R.segmentGeometry(tp.U, tp.L);
  near(t.slipPercent, 100 * d / W, 1e-9);
  near(t.anteriorSlipPercent, 100 * d / W, 1e-9);
  // 上終板前緣多延伸 4 px：前緣沿 eD 多 4·cos(10°)，後緣不變
  const w = bisectorPair({ deg: 20, shift: d, extraAnt: 4 });
  const g = R.segmentGeometry(w.U, w.L);
  near(g.slipPercent, 100 * d / W, 1e-9);
  near(g.anteriorSlipPercent, 100 * (d + 4 * Math.cos(10 * Math.PI / 180)) / W, 1e-9);
  assert.ok(g.anteriorSlipPercent > g.slipPercent);
  // 平行終板（deg 0）：前後緣都等於一般位移
  const p = segmentPair(4, 0, 10);
  const gp = R.segmentGeometry(p.U, p.L);
  near(gp.slipPercent, 10, 1e-9); near(gp.anteriorSlipPercent, 10, 1e-9);
});

test('listhesisFinding 腰椎邊界：8% 以上才報（比較 < 8 → null）', () => {
  assert.equal(R.RULES.listhesisMinPercent, 8);
  assert.equal(R.listhesisFinding('L4/5', { slipPercent: 7.999 }), null);
  const a = R.listhesisFinding('L4/5', { slipPercent: 8 });
  assert.equal(a.direction, 'antero'); assert.equal(a.grade, 1); assert.equal(a.percent, 8);
  const r = R.listhesisFinding('L4/5', { slipPercent: -8 });
  assert.equal(r.direction, 'retro'); assert.equal(r.grade, 'Mild');
  assert.equal(R.listhesisFinding('L4/5', { slipPercent: 5.5 }), null); // 舊門檻會報
  assert.equal(R.listhesisFinding('L4/5', { slipPercent: -7.9999 }), null);
  // 浮點雜訊不跨邊界：7.9999999（四捨五入到 1e-6 為 8）視為 8
  const n = R.listhesisFinding('L4/5', { slipPercent: 7.9999999 });
  assert.ok(n && n.percent === 7.9999999); // percent 維持未四捨五入原值
});
