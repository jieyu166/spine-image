'use strict';

// spine-ai-report.html 的 ui-core 頸椎部位感知（請求參數、命名、補點、錯誤訊息）測試。點位全部在測試內合成。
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
const prompts = JSON.parse(extractScriptById(pagePath, 'pipeline-prompts'));
const plain = v => JSON.parse(JSON.stringify(v));
const deepEqual = (a, b) => assert.deepEqual(plain(a), b);

const pt = (x, y) => ({ x, y });
const full = () => ({ sup: { a: pt(1, 1), p: pt(2, 1) }, inf: { a: pt(1, 2), p: pt(2, 2) } });

test('promptsFor：L 回傳原物件，C 重組並共用 stage2 schema', () => {
  assert.equal(U.promptsFor(prompts), prompts);
  assert.equal(U.promptsFor(prompts, 'L'), prompts);
  const c = U.promptsFor(prompts, 'C');
  assert.equal(c.stage2.schema, prompts.stage2.schema);
  assert.equal(c.stage2.system, prompts.cervical.stage2.system);
  assert.equal(c.anchorCrops, prompts.cervical.anchorCrops);
  assert.equal(c.maskDefaults, prompts.maskDefaults);
  assert.equal(c.effort, prompts.effort);
  assert.match(U.stageParams(c, 'stage1', 'm', []).system, /C2/);
  assert.equal(U.stageParams(c, 'stage2', 'm', []).schema, prompts.stage2.schema);
});

test('stage1Plan：頸椎錨點名稱，每張都通過 fitsApi', () => {
  const plan = U.stage1Plan(1462, 1755, prompts.cervical.anchorCrops, ['craniocervical', 'cervicothoracic']);
  deepEqual(plan.map(p => p.name), ['panorama', 'craniocervical', 'cervicothoracic']);
  for (const p of plan) assert.ok(U.fitsApi(p.outW, p.outH), p.name);
  deepEqual(U.stage1Plan(1462, 1755, prompts.anchorCrops).map(p => p.name), ['panorama', 'lumbosacral', 'thoracolumbar']);
});

test('buildStage1Content：預設訊息不變，可傳入張數說明', () => {
  assert.throws(() => U.buildStage1Content(['P'], 'x'), /腰薦/);
  assert.throws(() => U.buildStage1Content(['P'], 'x', ['全景', '顱頸', '頸胸']), /顱頸/);
});

test('stage2CropText：下方 crop 不出現 null 與 superior', () => {
  const t = U.stage2CropText({ key: 'bottom', upperIndex: 5, lowerIndex: null, box: [0, 0, 10, 10] }, 'left');
  assert.match(t, /inferior endplate of body 5/);
  assert.doesNotMatch(t, /superior|null/);
  assert.match(U.stage2CropText({ key: 'top', upperIndex: null, lowerIndex: 0, box: [0, 0, 10, 10] }, 'left'), /superior endplate of body 0/);
  assert.doesNotMatch(U.stage2CropText({ key: 'j', upperIndex: 1, lowerIndex: 2, box: [0, 0, 10, 10] }, 'right'), /null/);
});

test('requiredCorners：頸椎與腰椎', () => {
  deepEqual(U.requiredCorners('C2', 'C'), [['inf', 'a'], ['inf', 'p']]);
  deepEqual(U.requiredCorners('T1', 'C'), [['sup', 'a'], ['sup', 'p']]);
  deepEqual(U.requiredCorners('C5', 'C'), [['sup', 'a'], ['sup', 'p'], ['inf', 'a'], ['inf', 'p']]);
  deepEqual(U.requiredCorners('L3', 'C'), []);
  deepEqual(U.requiredCorners('C5'), []);
  deepEqual(U.requiredCorners('S1'), [['sup', 'a'], ['sup', 'p']]);
});

test('computeNeedsManual（頸椎）：只列 lowestCompleteLevel 以上缺角點的節', () => {
  const lv = o => o;
  const c2 = () => ({ inf: { a: pt(1, 2), p: pt(2, 2) } });
  const base = () => ({ C2: c2(), C3: full(), C4: full(), C5: full(), C6: full() });
  deepEqual(U.computeNeedsManual(lv({ ...base(), C7: { sup: { a: pt(1, 1), p: pt(2, 1) }, inf: { a: null, p: null } } }), 'C'), []);
  const l2 = base(); l2.C4.inf.p = null;
  deepEqual(U.computeNeedsManual(l2, 'C'), ['C4']);
  const l3 = { C2: { inf: { a: null, p: null } }, C3: full(), C4: { sup: { a: null, p: null }, inf: { a: null, p: null } } };
  l3.C3.sup.a = null;
  deepEqual(U.computeNeedsManual(l3, 'C'), ['C2', 'C3', 'C4']);
  // R12：T1 上終板兩角都有 → C7 為必要節
  const l4 = { ...base(), C7: { sup: { a: null, p: null }, inf: { a: pt(1, 2), p: null } }, T1: { sup: { a: pt(1, 3), p: pt(2, 3) } } };
  deepEqual(U.computeNeedsManual(l4, 'C'), ['C7']);
  const l5 = { ...l4, T1: { sup: { a: pt(1, 3), p: null } } };
  deepEqual(U.computeNeedsManual(l5, 'C'), []);
  // 腰椎不受影響
  deepEqual(U.computeNeedsManual({ L1: full(), L2: { sup: { a: null, p: null }, inf: full().inf } }), ['L2']);
});

test('missingLevels／addCandidates／addableLevels（頸椎）', () => {
  deepEqual(U.missingLevels({ C2: {}, C3: {} }, 'C'), ['C4']);
  deepEqual(U.missingLevels({ L1: {} }), ['L2', 'L3', 'L4', 'L5', 'S1']);
  const lv = { C2: {}, C3: {}, C4: {}, C5: {}, C6: {} };
  deepEqual(U.addCandidates(lv, 'C'), ['C7', 'T1']);
  deepEqual(U.addCandidates({ L1: {} }), plain(U.missingLevels({ L1: {} })));
  deepEqual(U.addableLevels(['C7', 'T1'], ['C2', 'C3', 'C4', 'C5', 'C6'], 'C'), ['C7']);
  deepEqual(U.contextAddItems(['C7', 'T1'], ['C2', 'C3', 'C4', 'C5', 'C6'], 'C'), [{ name: 'C7', label: '新增 C7' }]);
  deepEqual(U.addableLevels(['L5'], ['L3', 'L4']), ['L5']);
  assert.equal(U.addPrompt('C7', 0, 'C'), '新增 C7：請點上終板前角（1/4）；Esc 取消');
  assert.equal(U.addPrompt('T1', 2, 'C'), '');
  assert.equal(U.insertPosition(['C3', 'C4'], 'C2', 'C'), 0);
  assert.equal(U.insertPosition(['C2', 'C3'], 'C4', 'C'), 2);
});

test('stage2ResultFields：頸椎用 suggestedC2Index 命名', () => {
  const bodies = Array.from({ length: 7 }, (_, i) => ({ index: i }));
  const r = U.stage2ResultFields({ suggestedC2Index: 1 }, { bodies, needsManual: [] }, 'C');
  deepEqual(r.labels, [null, 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']);
  const l = U.stage2ResultFields({ suggestedS1Index: 6 }, { bodies, needsManual: [] });
  deepEqual(l.labels, ['L1', 'L2', 'L3', 'L4', 'L5', null, 'S1'].map((x, i) => P.assignLabels(7, 6, 'S1')[i]));
});

test('Review Focus 4：插入／移除節段時 stage1 索引一起位移', () => {
  const bodies = Array.from({ length: 5 }, (_, i) => ({ index: i, bbox: [0, i * 40, 80, i * 40 + 30],
    sup: { a: null, p: null }, inf: { a: null, p: null }, uncertain: [] }));
  const stage1 = { suggestedC2Index: 0, lowestVisibleLevel: 4,
    qualitative: { opll: { present: true, levels: [2, 3] }, ankylosis: { present: true, levels: [3, 4] },
      hardware: [{ description: 'x', bodyIndices: [2, 3] }] } };
  const labels = P.assignLabels(5, 0, 'C3', 'C');
  deepEqual(labels, ['C3', 'C4', 'C5', 'C6', 'C7']);
  const im = { bodies, labels, stage1, rejected: [] };
  const names = (l, idx) => idx.map(i => l[i]);
  deepEqual(names(labels, stage1.qualitative.opll.levels), ['C5', 'C6']);
  const r = U.insertLevel(im, 'C2', pt(10, 10), 'C');
  assert.equal(r.pos, 0);
  deepEqual(r.labels, ['C2', 'C3', 'C4', 'C5', 'C6', 'C7']);
  assert.equal(r.stage1.suggestedC2Index, 1);
  assert.equal(r.stage1.lowestVisibleLevel, 5);
  deepEqual(r.stage1.qualitative.opll.levels, [3, 4]);
  deepEqual(r.stage1.qualitative.ankylosis.levels, [4, 5]);
  deepEqual(r.stage1.qualitative.hardware[0].bodyIndices, [3, 4]);
  deepEqual(names(r.labels, r.stage1.qualitative.opll.levels), ['C5', 'C6']);
  assert.equal(stage1.suggestedC2Index, 0); // 不改動輸入
  const back = U.removeLevel(r, r.pos);
  assert.equal(back.stage1.suggestedC2Index, 0);
  assert.equal(back.stage1.lowestVisibleLevel, 4);
  deepEqual(back.stage1.qualitative.opll.levels, [2, 3]);
  deepEqual(back.stage1.qualitative.ankylosis.levels, [3, 4]);
  deepEqual(back.stage1.qualitative.hardware[0].bodyIndices, [2, 3]);
  // 腰椎 stage1 沒有這些欄位時不新增
  const s = U.shiftStage1({ suggestedS1Index: 3 }, 0, 1);
  deepEqual(s, { suggestedS1Index: 4 });
  assert.throws(() => U.insertLevel(im, 'L3', pt(1, 1), 'C'));
});

test('resultResetFields', () => {
  deepEqual(U.resultResetFields(), { status: 'idle', phase: '', error: null, calls: [], model: null, stage1: null,
    bodies: null, labels: null, rejected: [], hiddenFrom: null, selected: -1, confirmed: false, confirmedAt: null, aiOriginal: null });
  assert.notEqual(U.resultResetFields().calls, U.resultResetFields().calls);
});

test('regionMismatchMessage 與 stage1ErrorMessage', () => {
  assert.equal(U.regionMismatchMessage('C', { regionCheck: 'lumbar' }), '影像看起來是腰椎，請確認部位選擇。');
  assert.equal(U.regionMismatchMessage('C', { regionCheck: 'other' }), '影像看起來不是頸椎側照，請確認部位選擇。');
  assert.equal(U.regionMismatchMessage('C', { regionCheck: 'cervical' }), null);
  assert.equal(U.regionMismatchMessage('L', { regionCheck: 'lumbar' }), null);
  assert.equal(U.stage1ErrorMessage('L', { suggestedS1Index: -1 }),
    '找不到薦椎（S1）：本模式只支援腰椎側照。若是頸椎影像，請把部位改成頸椎後重試。');
  assert.equal(U.stage1ErrorMessage('L', { suggestedS1Index: 3 }), '第 1 階段回傳的椎體清單不合格，請重試。');
  assert.equal(U.stage1ErrorMessage('C', { suggestedC2Index: 0 }),
    '第 1 階段回傳的頸椎清單不合格。可能原因：部位選錯，或影像沒有拍到上段頸椎（需看得到 C2、C3、C4）。');
});

// ---------- Task 6：頸椎報告組合、未涵蓋清單、匯出 ----------
const LAB = ['C2', 'C3', 'C4', 'C5', 'C6', 'C7'];
const normalQ = (over = {}) => ({
  boneDensity: 'normal', spondylosis: true, uncovertebral: false, facetArthrosis: false,
  opll: { present: false, levels: [] }, ankylosis: { present: false, levels: [] }, hardware: [],
  atlantoaxialNormal: true, retropharyngealWidened: false, aorticCalcification: false, dish: false,
  otherIncidental: [], ...over,
});

test('cervicalQualitativeToLevels：索引換名稱、fixedLevels 為 hardware 與 ankylosis 的聯集', () => {
  const q = normalQ({
    hardware: [{ description: 'anterior fixation', bodyIndices: [2, 3, 9, 2] }],
    ankylosis: { present: true, levels: [3, 4] }, opll: { present: true, levels: [1, 99] },
    otherIncidental: ['Carotid artery calcification'], uncovertebral: true,
  });
  const r = U.cervicalQualitativeToLevels(q, LAB);
  deepEqual(r.fixedLevels, ['C4', 'C5', 'C6']);
  deepEqual(r.qualitative.hardware, [{ description: 'anterior fixation', levels: ['C4', 'C5'] }]);
  deepEqual(r.qualitative.ankylosis, { present: true, levels: ['C5', 'C6'] });
  deepEqual(r.qualitative.opll, { present: true, levels: ['C3'] });
  assert.equal(r.qualitative.uncovertebral, true);
  deepEqual(r.qualitative.otherIncidental, ['Carotid artery calcification']);
  // ankylosis 不 present 時不進 fixedLevels
  const r2 = U.cervicalQualitativeToLevels(normalQ({ ankylosis: { present: false, levels: [3] } }), LAB);
  deepEqual(r2.fixedLevels, []);
  deepEqual(U.cervicalQualitativeToLevels(null, LAB).fixedLevels, []);
});

test('mergeQualitativeCervical：R7 hardware levels 依頸椎 labelOrder 排序', () => {
  const m = U.mergeQualitativeCervical([
    normalQ({ hardware: [{ description: 'Anterior fixation', levels: ['C6', 'C4'] }] }),
    normalQ({ hardware: [{ description: 'anterior fixation', levels: ['C5'] }] }),
  ]);
  assert.equal(m.hardware.length, 1);
  deepEqual(m.hardware[0].levels, ['C4', 'C5', 'C6']);
  // 自由文字不解析、不改寫（只去重）
  const m2 = U.mergeQualitativeCervical([normalQ({ otherIncidental: ['Fibrotic change of lung apex.'] }),
    normalQ({ otherIncidental: ['fibrotic change of lung apex', 'Goiter'] })]);
  deepEqual(m2.otherIncidental, ['Fibrotic change of lung apex.', 'Goiter']);
});

test('mergeQualitativeCervical：布林、骨密度、三態欄位、opll／ankylosis', () => {
  const m = (a, b) => U.mergeQualitativeCervical([normalQ(a), normalQ(b)]);
  assert.equal(m({ atlantoaxialNormal: true }, { atlantoaxialNormal: 'unclear' }).atlantoaxialNormal, true);
  assert.equal(m({ atlantoaxialNormal: false }, { atlantoaxialNormal: true }).atlantoaxialNormal, false);
  assert.equal(m({ atlantoaxialNormal: 'unclear' }, { atlantoaxialNormal: 'unclear' }).atlantoaxialNormal, 'unclear');
  assert.equal(m({ retropharyngealWidened: false }, { retropharyngealWidened: 'unclear' }).retropharyngealWidened, false);
  assert.equal(m({ retropharyngealWidened: true }, { retropharyngealWidened: false }).retropharyngealWidened, true);
  assert.equal(m({ retropharyngealWidened: 'unclear' }, { retropharyngealWidened: 'unclear' }).retropharyngealWidened, 'unclear');
  assert.equal(m({ boneDensity: 'diminished' }, { boneDensity: 'osteoporotic' }).boneDensity, 'osteoporotic');
  assert.equal(m({ boneDensity: 'normal' }, { boneDensity: 'diminished' }).boneDensity, 'diminished');
  assert.equal(m({ spondylosis: false }, { spondylosis: true }).spondylosis, true);
  assert.equal(m({ dish: false }, { dish: false }).dish, false);
  const o = m({ opll: { present: true, levels: ['C6', 'C4'] } }, { opll: { present: false, levels: ['C5'] } });
  assert.equal(o.opll.present, true);
  deepEqual(o.opll.levels, ['C4', 'C5', 'C6']);
  const k = m({ ankylosis: { present: false, levels: [] } }, { ankylosis: { present: true, levels: ['C7', 'C6'] } });
  assert.equal(k.ankylosis.present, true);
  deepEqual(k.ankylosis.levels, ['C6', 'C7']);
  // 欄位缺漏時不得被合併成「正常」（fail closed）
  const miss = U.mergeQualitativeCervical([normalQ(), { boneDensity: 'normal' }]);
  assert.notEqual(miss.uncovertebral, false);
  assert.notEqual(miss.opll && miss.opll.present, false);
  // 單張：原樣複製
  deepEqual(U.mergeQualitativeCervical([normalQ()]), normalQ());
});

test('mergeQualitative（腰椎）輸出不變', () => {
  const lq = (h, extra = {}) => ({ spondylosis: false, facetArthrosis: 'none', baastrup: false, boneDensity: 'normal',
    degenerativeEndplateChange: false, hardware: h, vertebroplastyLevels: ['L3'], aorticCalcification: false, otherIncidental: [], ...extra });
  const m = U.mergeQualitative([lq([{ description: 'Cage', levels: ['L5', 'L4'] }]), lq([{ description: 'cage', levels: ['S1'] }], { facetArthrosis: 'lumbar' })]);
  deepEqual(m.hardware, [{ description: 'Cage', levels: ['L4', 'L5', 'S1'] }]);
  assert.equal(m.facetArthrosis, 'lumbar');
  deepEqual(m.vertebroplastyLevels, ['L3']);
});

// ---------- 合成影像 ----------
const rad = d => d * Math.PI / 180;
const cflat = y => ({ a: pt(0, y), p: pt(40, y) });
const ctilt = (y, deg) => { const p = pt(40, y); return { a: pt(p.x - 40 * Math.cos(rad(-deg)), p.y - 40 * Math.sin(rad(-deg))), p }; };
const nul = () => ({ a: null, p: null });
// C2–C6 完整、C7 只有上終板；deg：C6 下終板與 C7 上終板的前開角（= C2 下終板到 C6 下終板的曲度）
function cBodies(deg = 15) {
  const bodies = [{ index: 0, bbox: [0, 0, 40, 100], sup: nul(), inf: cflat(100), uncertain: [] }];
  let y = 100;
  for (let i = 1; i <= 4; i++) {
    y += 20;
    const inf = i === 4 ? ctilt(y + 100, deg) : cflat(y + 100);
    bodies.push({ index: i, bbox: [0, y, 40, y + 100], sup: cflat(y), inf, uncertain: [] });
    y += 100;
  }
  y += 20;
  bodies.push({ index: 5, bbox: [0, y, 40, y + 100], sup: ctilt(y, deg), inf: nul(), uncertain: [] });
  return bodies;
}
const cIm = (role, deg, q = normalQ(), over = {}) => ({ role, bodies: cBodies(deg), labels: LAB.slice(),
  stage1: { qualitative: q }, model: 'claude-opus-5-5', imageInfo: { width: 100, height: 200 }, ...over });

test('composeReport（頸椎單張）：*Below C6、未涵蓋清單為空', () => {
  const r = U.composeReport({ mode: 'single', images: [cIm('neutral', 15)], region: 'C' });
  assert.match(r.text, /\*Below C6 couldn't be evaluated at lateral view\./);
  deepEqual(r.unchecked, []);
  deepEqual(r.needsManual[0], []);
  assert.equal(r.analyses.length, 1);
});

test('R3 composeReport（頸椎兩張）：曲度只用 extension', () => {
  const ok = U.composeReport({ mode: 'dynamic', images: [cIm('flexion', -20), cIm('extension', 15)], region: 'C' });
  assert.doesNotMatch(ok.text, /lordosis/);
  assert.equal(ok.analyses[0].lordosis, null);
  assert.notEqual(ok.analyses[1].lordosis, null);
  assert.ok(!ok.unchecked.some(l => l.includes('曲度未評估')), ok.unchecked.join('\n'));
  const loss = U.composeReport({ mode: 'dynamic', images: [cIm('flexion', -20), cIm('extension', 5)], region: 'C' });
  assert.match(loss.text, /Loss of lordosis of spine\./);
  // 順序顛倒也依 role 取
  const swapped = U.composeReport({ mode: 'dynamic', images: [cIm('extension', 5), cIm('flexion', -20)], region: 'C' });
  assert.match(swapped.text, /Loss of lordosis of spine\./);
});

test('buildExport（頸椎）：C2–C6、spineType C、截斷原因', () => {
  const im = cIm('neutral', 15, normalQ({ hardware: [{ description: 'anterior fixation', bodyIndices: [2, 3] }] }));
  const d = U.buildExport(im, '2026-12-14', 'C');
  assert.equal(d.spineType, 'C');
  deepEqual(d.vertebrae.map(v => v.name), ['C2', 'C3', 'C4', 'C5', 'C6']);
  assert.equal(d.caseFlags.annotationComplete, false);
  assert.equal(d.caseFlags.truncatedReason, 'obscured');
  assert.equal(d.caseFlags.hasImplant, true);
  assert.equal(d.caseFlags.implantNote, 'anterior fixation');
  const d2 = U.buildExport(cIm('neutral', 15), '2026-12-14', 'C');
  assert.equal(d2.caseFlags.hasImplant, false);
});

// ---------- uncheckedLinesCervical ----------
const cLevels = () => P.toLevels(cBodies(15), LAB, 'C');
const CR_ = vm.runInContext('CervicalReport', ctx);
const cAnalysis = (role, over = {}) => ({ ...plain(CR_.analyzeCervical(cLevels(), { mode: role })), ...over });
// final M1：per 項目帶完整的單張 qualitative（composeCervical 一定會帶）；沒帶時視為整個 qualitative 缺漏
const perOf = (role, over = {}, levels = cLevels()) => ({ role, levels, analysis: cAnalysis(role, over), qualitative: cq() });
const cq = (over = {}) => ({ ...normalQ(), ...over });
const has = (lines, s) => assert.ok(lines.some(l => l.includes(s)), `${s}\n---\n${lines.join('\n')}`);

test('uncheckedLinesCervical：每個 per 項目的文字', () => {
  const lv = cLevels();
  delete lv.C4;
  lv.C5.inf.p = null;
  const swapped = perOf('neutral', { reviewLevels: ['C5'], reviewSegments: ['C5/6'], narrowingBaseline: null, lordosis: null,
    existingSegments: ['C2/3', 'C3/4', 'C4/5'], segments: { 'C2/3': {}, 'C3/4': {} }, fixedSegments: [],
    largeSlips: [{ segName: 'C3/4', direction: 'antero', wording: null }, { segName: 'C4/5', direction: 'retro', wording: null }] }, lv);
  const lines = U.uncheckedLinesCervical({ mode: 'single', per: [swapped], dyn: null, qualitative: cq() });
  has(lines, '側照：缺少 C4（整節未標出，未評估）');
  has(lines, '側照：需人工補點 C5');
  has(lines, '側照：前後角點方向不合理（可能前後點對調）C5、C5/6，未判讀');
  has(lines, '側照：C2/3–C4/5 都量不到，未判讀椎間盤狹窄');
  has(lines, '側照：未評估的椎間節段 C4/5');
  has(lines, '側照：無法量測 C2 到最下可見椎體的下終板，未評估曲度');
  has(lines, '側照：C3/4 前滑脫超過 25%，沒有核定句型，未寫入報告');
  has(lines, '側照：C4/5 後滑脫超過 25%，沒有核定句型，未寫入報告');
});

test('uncheckedLinesCervical：融合節段不算未評估', () => {
  const per = perOf('neutral', { existingSegments: ['C2/3', 'C3/4'], fixedSegments: ['C3/4'], segments: { 'C2/3': {} } });
  const lines = U.uncheckedLinesCervical({ mode: 'single', per: [per], dyn: null, qualitative: cq() });
  assert.ok(!lines.some(l => l.includes('未評估的椎間節段')), lines.join('\n'));
});

test('uncheckedLinesCervical：動態（單側滑脫、hypermobility 無法判讀、extension 曲度、per-view 狹窄基準）', () => {
  // Review Focus 3：C6/7 只有 flexion 有幾何
  const seg = { slipPercent: 0, angleDeg: 0, discMean: 10 };
  const flexA = cAnalysis('flexion', { existingSegments: ['C2/3', 'C3/4', 'C4/5', 'C5/6', 'C6/7'],
    segments: { 'C2/3': seg, 'C3/4': seg, 'C4/5': seg, 'C5/6': seg, 'C6/7': seg } });
  const extA = cAnalysis('extension', { existingSegments: ['C2/3', 'C3/4', 'C4/5', 'C5/6', 'C6/7'],
    segments: { 'C2/3': seg, 'C3/4': seg, 'C4/5': seg, 'C5/6': seg }, lordosis: null });
  const dyn = plain(CR_.cervicalDynamic(flexA, extA));
  const per = [{ role: 'flexion', levels: cLevels(), analysis: flexA }, { role: 'extension', levels: cLevels(), analysis: extA }];
  const lines = U.uncheckedLinesCervical({ mode: 'dynamic', per, dyn, qualitative: cq() });
  has(lines, 'hypermobility 無法判讀的節段：C6/7');
  has(lines, '曲度未評估（extension 影像的 C2 或最下可見節終板缺點）');
  has(lines, 'Extension：未評估的椎間節段 C6/7');
  assert.ok(!lines.some(l => l.includes('無法量測 C2 到最下可見椎體')), lines.join('\n'));
  // 單側滑脫
  const slip = { ...dyn, singleViewSlips: [{ segName: 'C3/4', measuredIn: 'flexion', unmeasuredIn: 'extension' }] };
  has(U.uncheckedLinesCervical({ mode: 'dynamic', per, dyn: slip, qualitative: cq() }),
    'C3/4：滑脫只在 Flexion 量得到；Extension 同節段無法量測');
  // per-view 狹窄基準：用 dyn.narrowingByView，不重算
  const nb = { ...dyn, narrowingByView: { flexion: { narrowed: [], baseline: null }, extension: { narrowed: [], baseline: 'C2/3' } } };
  const l2 = U.uncheckedLinesCervical({ mode: 'dynamic', per, dyn: nb, qualitative: cq() });
  has(l2, 'Flexion：C2/3–C4/5 都量不到，未判讀椎間盤狹窄');
  assert.ok(!l2.some(l => l.startsWith('Extension：C2/3–C4/5')), l2.join('\n'));
  // 動態的大滑脫
  const big = { ...dyn, largeSlips: [{ segName: 'C4/5', direction: 'antero', wording: null, suffix: 'flexion' }] };
  has(U.uncheckedLinesCervical({ mode: 'dynamic', per, dyn: big, qualitative: cq() }), 'Flexion：C4/5 前滑脫超過 25%，沒有核定句型，未寫入報告');
});

test('uncheckedLinesCervical：定性欄位與 hardware 無描述', () => {
  const per = [{ ...perOf('neutral'), qualitative: { hardware: [{ description: '  ', levels: ['C4', 'C5'] }] } }];
  const q = cq({ atlantoaxialNormal: 'unclear', retropharyngealWidened: 'unclear', facetArthrosis: true, uncovertebral: false,
    opll: { present: true, levels: [] }, ankylosis: { present: true, levels: [] } });
  const lines = U.uncheckedLinesCervical({ mode: 'single', per, dyn: null, qualitative: q });
  has(lines, 'C1-2（atlantoaxial）距離：模型判斷不清楚，未寫入報告');
  has(lines, '咽後／氣管後軟組織：模型判斷不清楚，未寫入報告');
  has(lines, 'facet joint arthrosis（無 uncovertebral 肥厚）：沒有核定句型，未寫入報告');
  has(lines, 'OPLL：模型未提供節段，未寫入報告');
  has(lines, 'ankylosis：模型未提供節段，未寫入報告');
  has(lines, '側照：植入物未提供描述，未寫入報告');
  // facet 與 uncovertebral 並存 → 有句型，不列
  const ok = U.uncheckedLinesCervical({ mode: 'single', per: [perOf('neutral')], dyn: null, qualitative: cq({ facetArthrosis: true, uncovertebral: true }) });
  assert.ok(!ok.some(l => l.includes('facet joint')), ok.join('\n'));
  deepEqual(U.uncheckedLinesCervical({ mode: 'single', per: [perOf('neutral')], dyn: null, qualitative: cq() }), []);
});

// ---------- Task 6 review polish ----------
test('cervicalQualitativeToLevels：description 非字串仍保留，levels 依 labelOrder 排序', () => {
  const r = U.cervicalQualitativeToLevels(normalQ({
    hardware: [{ bodyIndices: [3, 2] }, { description: 5, bodyIndices: [4] }],
    opll: { present: true, levels: [4, 1] }, ankylosis: { present: true, levels: [5, 3] },
  }), LAB);
  deepEqual(r.qualitative.hardware, [{ description: '', levels: ['C4', 'C5'] }, { description: '', levels: ['C6'] }]);
  deepEqual(r.qualitative.opll.levels, ['C3', 'C6']);
  deepEqual(r.qualitative.ankylosis.levels, ['C5', 'C7']);
  deepEqual(r.fixedLevels, ['C4', 'C5', 'C6', 'C7']);
});

test('buildExport（頸椎）：implantNote 略過空白描述', () => {
  const q = normalQ({ hardware: [{ description: 'cage', bodyIndices: [2] }, { description: '  ', bodyIndices: [3] }, { bodyIndices: [4] }] });
  assert.equal(U.buildExport(cIm('neutral', 15, q), '2026-12-14', 'C').caseFlags.implantNote, 'cage');
  const blank = U.buildExport(cIm('neutral', 15, normalQ({ hardware: [{ description: '', bodyIndices: [2] }] })), '2026-12-14', 'C');
  assert.equal(blank.caseFlags.hasImplant, true);
  assert.equal(blank.caseFlags.implantNote, '');
});

test('composeReport（頸椎）：植入物無描述 → 報告不提、未涵蓋清單列出', () => {
  const q = normalQ({ hardware: [{ description: '', bodyIndices: [2, 3] }] });
  const r = U.composeReport({ mode: 'single', images: [cIm('neutral', 15, q)], region: 'C' });
  assert.doesNotMatch(r.text, /Status post/);
  has(r.unchecked, '側照：植入物未提供描述，未寫入報告');
});

test('uncheckedLinesCervical：動態大滑脫 suffix 為空 → Flexion／Extension', () => {
  const seg = { slipPercent: 0, angleDeg: 0, discMean: 10 };
  const mk = role => cAnalysis(role, { existingSegments: ['C2/3'], segments: { 'C2/3': seg } });
  const per = [{ role: 'flexion', levels: cLevels(), analysis: mk('flexion') }, { role: 'extension', levels: cLevels(), analysis: mk('extension') }];
  const dyn = { ...plain(CR_.cervicalDynamic(mk('flexion'), mk('extension'))),
    largeSlips: [{ segName: 'C4/5', direction: 'retro', wording: null, suffix: '' }] };
  has(U.uncheckedLinesCervical({ mode: 'dynamic', per, dyn, qualitative: cq() }),
    'Flexion／Extension：C4/5 後滑脫超過 25%，沒有核定句型，未寫入報告');
});

// ---------- final review fix wave ----------
// C2 下終板前開 15°、C3–C7 四角齊全（C2–C7 曲度 15°，正常）；qualitative 全正常 → 單張報告為 Unremarkable
const cleanQ = (over = {}) => normalQ({ spondylosis: false, ...over });
function cleanBodies() {
  const bodies = [{ index: 0, bbox: [0, 0, 40, 100], sup: nul(), inf: ctilt(100, -15), uncertain: [] }];
  let y = 100;
  for (let i = 1; i <= 5; i++) {
    y += 20;
    bodies.push({ index: i, bbox: [0, y, 40, y + 100], sup: cflat(y), inf: cflat(y + 100), uncertain: [] });
    y += 100;
  }
  return bodies;
}
const cleanIm = (role = 'neutral', q = cleanQ(), over = {}) => ({ role, bodies: cleanBodies(), labels: LAB.slice(),
  stage1: { lowestVisibleLevel: 5, qualitative: q }, rejected: [], model: 'claude-opus-5-5', imageInfo: { width: 100, height: 200 }, ...over });
const nullBodies = (im, idx) => { for (const i of idx) { im.bodies[i].sup = nul(); im.bodies[i].inf = nul(); } return im; };
const UNREMARKABLE = 'Unremarkable bony structure.';

test('final 前提：cleanIm 單張報告為 Unremarkable、*Below C7、未涵蓋清單為空', () => {
  const r = U.composeReport({ mode: 'single', images: [cleanIm()], region: 'C' });
  assert.equal(r.text, [UNREMARKABLE, "*Below C7 couldn't be evaluated at lateral view.",
    'The atlantoaxial distance is within normal limit.', 'No widening of retropharyngeal and retrotracheal space.'].join('\n'));
  deepEqual(r.unchecked, []);
  deepEqual(r.needsManual, [[]]);
});

test('final I1：模型說 C7 完整可見、C6／C7 四角都被第 2 階段拒絕 → 需人工補點，不被 *Below 吸收、不寫 Unremarkable', () => {
  const im = nullBodies(cleanIm('neutral', cleanQ(), { rejected: [4, 5] }), [4, 5]);
  const r = U.composeReport({ mode: 'single', images: [im], region: 'C' });
  deepEqual(r.needsManual, [['C6', 'C7']]);
  assert.doesNotMatch(r.text, /Unremarkable/);
  assert.doesNotMatch(r.text, /\*Below C5/);
  assert.match(r.text, /\*Below C7 couldn't be evaluated at lateral view\./);
  has(r.unchecked, '側照：需人工補點 C6、C7');
  has(r.unchecked, '側照：未評估的椎間節段 C5/6、C6/7');
  // 只靠 lowestVisibleLevel（沒有 rejected）也一樣
  const r2 = U.composeReport({ mode: 'single', images: [nullBodies(cleanIm(), [4, 5])], region: 'C' });
  deepEqual(r2.needsManual, [['C6', 'C7']]);
  assert.doesNotMatch(r2.text, /Unremarkable/);
  // 只靠 rejected（模型說最下完整可見是 C5）也一樣
  const r3 = U.composeReport({ mode: 'single', images: [nullBodies(cleanIm('neutral', cleanQ(), { rejected: [4, 5],
    stage1: { lowestVisibleLevel: 3, qualitative: cleanQ() } }), [4, 5])], region: 'C' });
  deepEqual(r3.needsManual, [['C6', 'C7']]);
  assert.doesNotMatch(r3.text, /Unremarkable/);
  // 醫師補齊後 rejected 仍在也不再列出（紅框可以消失）
  const fixed = U.composeReport({ mode: 'single', images: [cleanIm('neutral', cleanQ(), { rejected: [4, 5] })], region: 'C' });
  deepEqual(fixed.needsManual, [[]]);
  assert.match(fixed.text, /Unremarkable bony structure\./);
});

test('final I1：computeNeedsManual 的頸椎 opts（lowestVisibleLevel、rejected、T1／T2、無效值）與腰椎不受影響', () => {
  const lv = cLvl => cLvl;
  const levels = () => P.toLevels(nullBodies(cleanIm(), [4, 5]).bodies, LAB, 'C');
  deepEqual(U.computeNeedsManual(levels(), 'C'), []);
  deepEqual(U.computeNeedsManual(levels(), 'C', { stage1: { lowestVisibleLevel: 4 }, labels: LAB }), ['C6']);
  deepEqual(U.computeNeedsManual(levels(), 'C', { stage1: { lowestVisibleLevel: 3 }, labels: LAB, rejected: [5] }), ['C7']);
  deepEqual(U.computeNeedsManual(levels(), 'C', { stage1: { lowestVisibleLevel: 1 }, labels: ['C3', 'C4', 'C5', 'C6', 'T1', 'T2'] }), []);
  deepEqual(U.computeNeedsManual(levels(), 'C', { stage1: { lowestVisibleLevel: 6 }, labels: [...LAB, 'T1'] }), ['C6', 'C7']);
  deepEqual(U.computeNeedsManual(levels(), 'C', { stage1: { lowestVisibleLevel: 99 }, labels: LAB, rejected: [null, -1, 'x'] }), []);
  deepEqual(U.computeNeedsManual(levels(), 'C', U.manualOpts(cleanIm())), ['C6', 'C7']);
  deepEqual(U.computeNeedsManual(levels(), 'C', U.manualOpts(null)), []);
  const lumbar = { L1: full(), L2: { sup: { a: null, p: null }, inf: full().inf } };
  deepEqual(U.computeNeedsManual(lv(lumbar), 'L', { stage1: { lowestVisibleLevel: 0 }, labels: ['L1'], rejected: [0] }), ['L2']);
});

test('final I2：T1 上終板兩角都有 → C6、C7 缺角點都列出', () => {
  const lv = P.toLevels(nullBodies(cleanIm(), [4, 5]).bodies, LAB, 'C');
  lv.C7.sup = { a: pt(0, 700), p: pt(40, 700) };
  lv.T1 = { sup: { a: pt(0, 820), p: pt(40, 820) } };
  deepEqual(U.computeNeedsManual(lv, 'C'), ['C6', 'C7']);
});

test('final I3：含數字的附帶所見與植入物描述不寫入報告，改列未涵蓋清單', () => {
  const q = cleanQ({ otherIncidental: ['Nodule 5 mm in lung apex', 'Fibrotic change of lung apex', 'calcification about 20%', 'MM-sized lesion'],
    hardware: [{ description: 'C5-6 anterior fixation', bodyIndices: [3, 4] }] });
  const r = U.composeReport({ mode: 'single', images: [cleanIm('neutral', q)], region: 'C' });
  assert.doesNotMatch(r.text, /Nodule|20|MM-sized|Status post|\bmm\b|%/i);
  assert.match(r.text, /Fibrotic change of lung apex\./);
  has(r.unchecked, '附帶所見含數字，未寫入報告：Nodule 5 mm in lung apex');
  has(r.unchecked, '附帶所見含數字，未寫入報告：calcification about 20%');
  has(r.unchecked, '附帶所見含數字，未寫入報告：MM-sized lesion');
  has(r.unchecked, '植入物描述含數字，未寫入報告：C5-6 anterior fixation');
  assert.ok(!r.unchecked.some(l => l.includes('Fibrotic')), r.unchecked.join('\n'));
  // 植入物節段仍視為固定：C5/6 不判
  deepEqual(plain(r.analyses[0].fixedSegments), ['C5/6']);
  // 兩張模式同樣過濾（合併後）
  const d = U.composeReport({ mode: 'dynamic', images: [cleanIm('flexion', q), cleanIm('extension', cleanQ())], region: 'C' });
  assert.doesNotMatch(d.text, /Nodule|Status post/);
  has(d.unchecked, '附帶所見含數字，未寫入報告：Nodule 5 mm in lung apex');
  has(d.unchecked, '植入物描述含數字，未寫入報告：C5-6 anterior fixation');
});

test('final I3：頸椎第 1 階段提示詞要求自由文字不含數字；腰椎提示詞不變', () => {
  const sys = prompts.cervical.stage1.system;
  assert.match(sys, /description is generic type wording only, with no levels, no numbers or measurements and no brand names/);
  assert.match(sys, /otherIncidental: short English phrases[^\n]*with no numbers or measurements; empty array if none\./);
  assert.doesNotMatch(prompts.stage1.system, /numbers or measurements/);
});

test('final I4：只有 C2–C3 完整（C4 只有上終板）→ 不量曲度、未涵蓋清單列出（單張與兩張）', () => {
  const short = () => {
    const im = cleanIm();
    im.bodies[2].inf = nul();
    im.bodies = im.bodies.slice(0, 3);
    im.labels = LAB.slice(0, 3);
    im.stage1 = { lowestVisibleLevel: 1, qualitative: cleanQ() };
    return im;
  };
  const r = U.composeReport({ mode: 'single', images: [short()], region: 'C' });
  assert.equal(r.analyses[0].lordosis, null);
  assert.doesNotMatch(r.text, /lordosis|Unremarkable/);
  has(r.unchecked, '側照：無法量測 C2 到最下可見椎體的下終板，未評估曲度');
  const flex = short(); flex.role = 'flexion';
  const ext = short(); ext.role = 'extension';
  const d = U.composeReport({ mode: 'dynamic', images: [flex, ext], region: 'C' });
  assert.equal(d.analyses[1].lordosis, null);
  assert.doesNotMatch(d.text, /lordosis/);
  has(d.unchecked, '曲度未評估（extension 影像的 C2 或最下可見節終板缺點）');
  // 到 C4 下終板就量
  const c4 = cleanIm();
  c4.bodies = c4.bodies.slice(0, 3); c4.labels = LAB.slice(0, 3); c4.stage1 = { lowestVisibleLevel: 2, qualitative: cleanQ() };
  assert.notEqual(U.composeReport({ mode: 'single', images: [c4], region: 'C' }).analyses[0].lordosis, null);
});

test('final M1：缺漏或不合法的定性欄位列出（單張、兩張、整個 qualitative 缺漏），並擋 Unremarkable', () => {
  const q = cleanQ({ boneDensity: 'osteopenic' });
  delete q.dish;
  const r = U.composeReport({ mode: 'single', images: [cleanIm('neutral', q)], region: 'C' });
  has(r.unchecked, '側照：定性欄位缺漏：boneDensity、dish');
  assert.doesNotMatch(r.text, /Unremarkable/);
  const none = U.composeReport({ mode: 'single', images: [cleanIm('neutral', null)], region: 'C' });
  has(none.unchecked, '側照：定性欄位缺漏：boneDensity、spondylosis、uncovertebral、facetArthrosis、opll、ankylosis、hardware、'
    + 'atlantoaxialNormal、retropharyngealWidened、aorticCalcification、dish、otherIncidental');
  assert.doesNotMatch(none.text, /Unremarkable/);
  const fq = cleanQ(); delete fq.spondylosis;
  const eq = cleanQ({ opll: { present: 'maybe', levels: [] } });
  const d = U.composeReport({ mode: 'dynamic', images: [cleanIm('flexion', fq), cleanIm('extension', eq)], region: 'C' });
  has(d.unchecked, 'Flexion：定性欄位缺漏：spondylosis');
  has(d.unchecked, 'Extension：定性欄位缺漏：opll');
  assert.doesNotMatch(d.text, /Unremarkable/);
  deepEqual(U.cervicalQualitativeProblems(cleanQ()), []);
  deepEqual(U.cervicalQualitativeProblems(cleanQ({ atlantoaxialNormal: 'unclear', retropharyngealWidened: 'unclear' })), []);
});

test('final M3：hardware／otherIncidental 整欄缺漏不當成空陣列（單張與兩張都不寫 Unremarkable）', () => {
  for (const key of ['hardware', 'otherIncidental']) {
    const q = cleanQ(); delete q[key];
    const r = U.composeReport({ mode: 'single', images: [cleanIm('neutral', q)], region: 'C' });
    assert.doesNotMatch(r.text, /Unremarkable/, key);
    has(r.unchecked, `側照：定性欄位缺漏：${key}`);
    assert.equal(U.cervicalQualitativeToLevels(q, LAB).qualitative[key], undefined);
    const merged = U.mergeQualitativeCervical([U.cervicalQualitativeToLevels(q, LAB).qualitative, U.cervicalQualitativeToLevels(cleanQ(), LAB).qualitative]);
    assert.equal(merged[key], undefined, key);
  }
  // 空陣列仍是「沒有」：兩張都 [] → []
  const both = U.mergeQualitativeCervical([cleanQ(), cleanQ()]);
  deepEqual(both.hardware, []);
  deepEqual(both.otherIncidental, []);
  // 一張缺漏、另一張有內容 → 保留內容
  const noHw = cleanQ(); delete noHw.hardware;
  const withHw = U.cervicalQualitativeToLevels(cleanQ({ hardware: [{ description: 'anterior fixation', bodyIndices: [3, 4] }] }), LAB).qualitative;
  deepEqual(U.mergeQualitativeCervical([U.cervicalQualitativeToLevels(noHw, LAB).qualitative, withHw]).hardware,
    [{ description: 'anterior fixation', levels: ['C5', 'C6'] }]);
});

test('final M2：不連續的 hardware 節（C4, C6）→ fixedLevels 填滿 C4–C6，報告仍寫列出的節', () => {
  const q = cleanQ({ hardware: [{ description: 'anterior fixation', bodyIndices: [2, 4] }, { description: 'cage', bodyIndices: [0] }] });
  deepEqual(U.cervicalQualitativeToLevels(q, LAB).fixedLevels, ['C2', 'C4', 'C5', 'C6']);
  const r = U.composeReport({ mode: 'single', images: [cleanIm('neutral', q)], region: 'C' });
  assert.match(r.text, /Status post anterior fixation of C4, C6\./);
  deepEqual(plain(r.analyses[0].fixedSegments), ['C4/5', 'C5/6']);
});

test('final M4：stage1ImageNames 依部位，頸椎錯誤訊息不出現腰薦／胸腰', () => {
  deepEqual(U.stage1ImageNames('C'), ['全景', '顱頸', '頸胸']);
  deepEqual(U.stage1ImageNames(), ['全景', '腰薦', '胸腰']);
  assert.throws(() => U.buildStage1Content(['P'], 'x', U.stage1ImageNames('C')), e => /顱頸/.test(e.message) && !/腰薦|胸腰/.test(e.message));
});

// ---------- 醫師標示「下終板看不到」（hiddenFrom，2026-12-14）----------
// 探針：C2–C6 完整、C7 只有上終板、沒有拒絕，但模型說 C7 完整可見（lowestVisibleLevel = 5）
const probeIm = (over = {}) => cIm('neutral', 15, normalQ(), { stage1: { lowestVisibleLevel: 5, qualitative: normalQ() }, rejected: [], ...over });

test('hiddenFrom：探針案例 C7 紅框；標示 C7 看不到 → needsManual []、報告同單張預期（*Below C6）、清單為空', () => {
  const base = U.composeReport({ mode: 'single', images: [cIm('neutral', 15)], region: 'C' });
  const before = U.composeReport({ mode: 'single', images: [probeIm()], region: 'C' });
  deepEqual(before.needsManual, [['C7']]);
  assert.match(before.text, /\*Below C7 couldn't be evaluated at lateral view\./);
  deepEqual(before.unchecked, ['側照：需人工補點 C7', '側照：未評估的椎間節段 C6/7']);
  const after = U.composeReport({ mode: 'single', images: [probeIm({ hiddenFrom: 5 })], region: 'C' });
  deepEqual(after.needsManual, [[]]);
  deepEqual(after.unchecked, []);
  assert.match(after.text, /\*Below C6 couldn't be evaluated at lateral view\./);
  assert.doesNotMatch(after.text, /\*Below C7/);
  assert.equal(after.text, base.text);
  assert.equal(after.analyses[0].belowNote, 'C6');
  // null／undefined 不影響
  deepEqual(U.composeReport({ mode: 'single', images: [probeIm({ hiddenFrom: null })], region: 'C' }).needsManual, [['C7']]);
});

test('hiddenFrom：manualOpts 帶入；被拒絕的 C7 也清除；C7 以上被拒絕的 C5 仍列出', () => {
  deepEqual(plain(U.manualOpts(probeIm({ hiddenFrom: 5 }))).hiddenFrom, 5);
  assert.equal(U.manualOpts(null).hiddenFrom, null);
  // 只靠 rejected（模型說最下完整可見是 C6）
  const rej = probeIm({ rejected: [5], stage1: { lowestVisibleLevel: 4, qualitative: normalQ() } });
  deepEqual(U.composeReport({ mode: 'single', images: [rej], region: 'C' }).needsManual, [['C7']]);
  const rejHidden = { ...rej, hiddenFrom: 5 };
  const r = U.composeReport({ mode: 'single', images: [rejHidden], region: 'C' });
  deepEqual(r.needsManual, [[]]);
  assert.match(r.text, /\*Below C6 couldn't be evaluated/);
  // C5 被拒絕且缺下終板（在 lowestCompleteLevel C6 之上）＋標示 C7 看不到 → C5 仍列出、C7 清除
  const c5 = probeIm({ rejected: [3, 5] });
  c5.bodies[3].inf = nul();
  const lv = P.toLevels(c5.bodies, c5.labels, 'C');
  deepEqual(U.computeNeedsManual(lv, 'C', U.manualOpts(c5)), ['C5', 'C7']);
  deepEqual(U.computeNeedsManual(lv, 'C', U.manualOpts({ ...c5, hiddenFrom: 5 })), ['C5']);
  // 標示點在 lowestCompleteLevel 之上（C5）：上限不低於 lowestCompleteLevel，C5 仍必要
  deepEqual(U.computeNeedsManual(lv, 'C', U.manualOpts({ ...c5, hiddenFrom: 3 })), ['C5']);
});

test('hiddenFrom：C6、C7 都被模型說可見 → 標示 C6 看不到時兩節都清除、*Below C5', () => {
  const im = nullBodies(cleanIm(), [4, 5]);
  im.bodies[4].sup = cflat(480);   // C6 只有上終板，C7 全無
  deepEqual(U.composeReport({ mode: 'single', images: [im], region: 'C' }).needsManual, [['C6', 'C7']]);
  const r = U.composeReport({ mode: 'single', images: [{ ...im, hiddenFrom: 4 }], region: 'C' });
  deepEqual(r.needsManual, [[]]);
  assert.match(r.text, /\*Below C5 couldn't be evaluated/);
  deepEqual(r.unchecked, []);
  // 只標示 C7 → C6 仍列出
  deepEqual(U.composeReport({ mode: 'single', images: [{ ...im, hiddenFrom: 5 }], region: 'C' }).needsManual, [['C6']]);
});

test('hiddenFrom：R12 T1 上終板兩角都有 → C7 仍必要，按鈕不提供', () => {
  const lv = P.toLevels(nullBodies(cleanIm(), [4, 5]).bodies, LAB, 'C');
  lv.C6 = full();
  lv.C7.sup = { a: pt(0, 700), p: pt(40, 700) };
  lv.T1 = { sup: { a: pt(0, 820), p: pt(40, 820) } };
  const opts = { stage1: { lowestVisibleLevel: 5 }, labels: [...LAB, 'T1'], rejected: [], hiddenFrom: 5 };
  deepEqual(U.computeNeedsManual(lv, 'C', opts), ['C7']);
  deepEqual(U.hideCandidates(lv, opts), []);
});

test('hideCandidates：紅框且在 lowestCompleteLevel 之下的節（模型宣稱可見或被拒絕）；腰椎回 []', () => {
  const probe = probeIm();
  const lvOf = im => P.toLevels(im.bodies, im.labels, 'C');
  deepEqual(U.hideCandidates(lvOf(probe), U.manualOpts(probe)), ['C7']);
  deepEqual(U.hideCandidates(lvOf(probe), U.manualOpts({ ...probe, hiddenFrom: 5 })), []);
  // 沒有模型宣稱、沒有拒絕 → C7 本來就不是紅框
  deepEqual(U.hideCandidates(lvOf(cIm('neutral', 15)), U.manualOpts(cIm('neutral', 15))), []);
  // C6、C7 都紅
  const two = nullBodies(cleanIm(), [4, 5]);
  deepEqual(U.hideCandidates(lvOf(two), U.manualOpts(two)), ['C6', 'C7']);
  // C5 被拒絕但在 lowestCompleteLevel（C6）之上 → 不提供（只提供 C7）
  const c5 = probeIm({ rejected: [3, 5] });
  c5.bodies[3].inf = nul();
  deepEqual(U.hideCandidates(lvOf(c5), U.manualOpts(c5)), ['C7']);
  deepEqual(U.hideCandidates({ L1: full() }, {}), []);
});

test('hiddenFrom：resultResetFields 為 null；插入／移除節段時跟著同一節椎體', () => {
  assert.equal(U.resultResetFields().hiddenFrom, null);
  const bodies = Array.from({ length: 5 }, (_, i) => ({ index: i, bbox: [0, i * 40, 80, i * 40 + 30],
    sup: { a: null, p: null }, inf: { a: null, p: null }, uncertain: [] }));
  const labels = P.assignLabels(5, 0, 'C3', 'C');   // C3..C7
  const im = { bodies, labels, stage1: { suggestedC2Index: 0, lowestVisibleLevel: 4 }, rejected: [], hiddenFrom: 4 };
  const r = U.insertLevel(im, 'C2', pt(10, 10), 'C');
  assert.equal(r.hiddenFrom, 5);
  assert.equal(r.labels[r.hiddenFrom], 'C7');
  const back = U.removeLevel(r, r.pos);
  assert.equal(back.hiddenFrom, 4);
  assert.equal(back.labels[back.hiddenFrom], 'C7');
  // 插在標示點之下不位移；移除的正是標示的那節 → 清除
  const below = U.insertLevel({ ...im, hiddenFrom: 2 }, 'T1', pt(10, 400), 'C');
  assert.equal(below.hiddenFrom, 2);
  assert.equal(U.removeLevel({ ...im, hiddenFrom: 4 }, 4).hiddenFrom, null);
  // 沒有標示時維持 null
  assert.equal(U.insertLevel({ ...im, hiddenFrom: undefined }, 'C2', pt(10, 10), 'C').hiddenFrom, null);
});

test('hiddenStatus：標示的節名、T1 上終板（okPt 判定）、標示目前是否不影響 needsManual', () => {
  const probe = probeIm({ hiddenFrom: 5 });
  const lv = P.toLevels(probe.bodies, probe.labels, 'C');
  assert.equal(U.hiddenStatus(lv, U.manualOpts(probeIm())), null);
  deepEqual(U.hiddenStatus(lv, U.manualOpts(probe)), { label: 'C7', t1Sup: false, noEffect: false });
  // 最下一節 C7 下終板補齊 → 有無標示 needsManual 都是 [] → noEffect（顯示「標示目前不影響報告」）
  const done = P.toLevels(probe.bodies, probe.labels, 'C');
  done.C7 = full();
  deepEqual(U.hiddenStatus(done, U.manualOpts(probe)), { label: 'C7', t1Sup: false, noEffect: true });
  // T1 上終板：兩角都是有限座標才算；只有物件但座標 NaN 不算
  const t1 = P.toLevels(probe.bodies, probe.labels, 'C');
  t1.T1 = { sup: { a: pt(0, 820), p: pt(40, 820) } };
  assert.equal(U.hiddenStatus(t1, U.manualOpts(probe)).t1Sup, true);
  t1.T1 = { sup: { a: pt(0, 820), p: pt(NaN, 820) } };
  assert.equal(U.hiddenStatus(t1, U.manualOpts(probe)).t1Sup, false);
});

test('hiddenStatus：標示中間節（C5）且 C5 已補齊，但 C6／C7 仍靠標示才不紅 → noEffect false（不得顯示「不影響報告」）', () => {
  // C2–C5 完整、C6／C7 下終板缺，模型說 C7 完整可見；醫師標示 C5（hiddenFrom 3）
  const im = cleanIm();
  im.bodies[4].inf = nul(); im.bodies[5].inf = nul();
  const lv = P.toLevels(im.bodies, im.labels, 'C');
  deepEqual(U.computeNeedsManual(lv, 'C', U.manualOpts(im)), ['C6', 'C7']);
  const marked = { ...im, hiddenFrom: 3 };
  deepEqual(U.computeNeedsManual(lv, 'C', U.manualOpts(marked)), []);
  deepEqual(U.hiddenStatus(lv, U.manualOpts(marked)), { label: 'C5', t1Sup: false, noEffect: false });
  // 對照：補齊 C6、C7 後標示確實不再影響 → noEffect true
  const lvDone = P.toLevels(cleanIm().bodies, LAB, 'C');
  assert.equal(U.hiddenStatus(lvDone, U.manualOpts(marked)).noEffect, true);
});

test('uncheckedLinesCervical：posterior-only 滑脫（單張與動態）列出，不寫入報告', () => {
  const seg = { slipPercent: 0, angleDeg: 0, discMean: 10 };
  const po = { segName: 'C4/5', direction: 'retro', percent: -12.4, wording: null, posteriorOnly: true, anteriorPercent: 1 };
  const one = perOf('neutral', { posteriorOnlySlips: [po] });
  const lines = U.uncheckedLinesCervical({ mode: 'single', per: [one], dyn: null, qualitative: cq() });
  has(lines, '側照：C4/5 後緣後錯位 12%，前緣未同向錯位，未寫入報告');
  const mk = role => cAnalysis(role, { existingSegments: ['C2/3'], segments: { 'C2/3': seg } });
  const per = [{ role: 'flexion', levels: cLevels(), analysis: mk('flexion') }, { role: 'extension', levels: cLevels(), analysis: mk('extension') }];
  const dyn = { ...plain(CR_.cervicalDynamic(mk('flexion'), mk('extension'))),
    posteriorOnlySlips: [{ segName: 'C3/4', direction: 'antero', percent: 11.6, suffix: 'extension' }] };
  has(U.uncheckedLinesCervical({ mode: 'dynamic', per, dyn, qualitative: cq() }),
    'Extension：C3/4 後緣前錯位 12%，前緣未同向錯位，未寫入報告');
});
