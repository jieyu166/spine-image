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
    bodies: null, labels: null, rejected: [], selected: -1, confirmed: false, confirmedAt: null });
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
