// AI 報告頁「儲存訓練資料」端到端 smoke：真實 Chrome（CDP）、file:// 開 spine-ai-report.html，mock Claude／GPT（不連網、不需 API Key）。
// 設計：docs/superpowers/specs/2026-12-14-training-capture-design.md。
//
//   T1. 頸椎＋Claude：標註完成後醫師拖一個角點、再刪掉所有遮罩（送出後才改），確認節數 → 按「儲存訓練資料」，
//       window.showDirectoryPicker 換成記憶體裡的假資料夾：寫出 3 個檔（<id>_masked.png、<id>.json、<id>_ai.json），
//       PNG 是原尺寸且燒入文字區仍為黑色（用送出當時的遮罩）、校正後 JSON 等於「匯出 JSON」只差 filename、
//       _ai.json 有模型原本的點與 Claude message id；檔名與 JSON 不含原始檔名。
//   T2. 再存一次：不再選資料夾、同名覆蓋。
//   T3. 模擬重新開頁面（從 IndexedDB 讀回的 handle）：先 queryPermission 再 requestPermission；拒絕時訊息點名資料夾。
//   T4. 某個檔寫入失敗：訊息點名是哪張影像（角色＋id）。
//   T5. 「更換資料夾」：重新選資料夾並顯示新名稱。
//   T6. 腰椎＋GPT（mock OpenAI）、瀏覽器沒有 showDirectoryPicker：改為下載 3 個檔，_ai.json 有 OpenAI response id。
//   T7. 兩張（flexion＋extension，同一張合成影像）：寫出 6 個檔；extension 的 _ai.json 寫入失敗時訊息點名 Extension、
//       flexion 照常存好；沒有 showDirectoryPicker 時下載 6 個檔，每個 _ai.json 的 role 與檔名一致。
//
// 用法：node tests/chrome_ai_report_training_smoke.mjs <chrome.exe> <work-dir>      （CDP_PORT 可指定埠，預設 9242）
// 結果寫到 <work-dir>/ai_report_training_smoke_result.json。
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

const [chromePath, workDir] = process.argv.slice(2);
if (!chromePath || !workDir) throw new Error('Usage: node chrome_ai_report_training_smoke.mjs <chrome.exe> <work-dir>');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const fixture = name => JSON.parse(fs.readFileSync(path.join(root, 'tests', 'fixtures', name), 'utf8'));
const LS = fixture('ai_report_mock.json'), CS = fixture('ai_report_cspine_mock.json');
const cdpPort = Number(process.env.CDP_PORT || 9242);   // 9305–9404 在這台 Windows 被保留
fs.mkdirSync(workDir, { recursive: true });
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
async function poll(fn, timeoutMs, what) {
  const deadline = Date.now() + timeoutMs;
  let lastError;
  while (Date.now() < deadline) {
    try { const r = await fn(); if (r) return r; } catch (e) { if (e && e.fatal) throw e; lastError = e; }
    await delay(200);
  }
  throw lastError || new Error(`Timed out waiting for ${what}`);
}

// 兩個部位的合成幾何（取自既有 fixture；燒入「文字」一律畫成預設遮罩內的白色方塊）
const GEO = {
  L: { region: 'L', image: LS.image, xA: LS.body.xAnterior, xP: LS.body.xPosterior,
    tops: Array.from({ length: LS.single.bodyCount }, (_, i) => LS.body.top0 + LS.body.pitch * i),
    heights: Array.from({ length: LS.single.bodyCount }, () => LS.body.height),
    burn: [{ x: 20, y: 20, w: 200, h: 90 }, { x: 20, y: 1882, w: 200, h: 78 }], suggestedS1Index: LS.single.suggestedS1Index },
  C: { region: 'C', image: CS.image, xA: CS.body.xAnterior, xP: CS.body.xPosterior, tops: CS.body.tops, heights: CS.body.heights,
    burn: [{ x: 20, y: 20, w: 250, h: 40 }, { x: 20, y: 1345, w: 250, h: 40 }],
    suggestedC2Index: CS.cervical.suggestedC2Index, lowestVisibleLevel: CS.cervical.lowestVisibleLevel, qualitative: CS.cervicalQualitative },
};

// ---------- 頁面內注入：合成影像、mock（Claude／OpenAI，都帶回應 id）----------
function installMock(G) {
  const corners = i => ({ AS: { x: G.xA, y: G.tops[i] }, PS: { x: G.xP, y: G.tops[i] },
    AI: { x: G.xA, y: G.tops[i] + G.heights[i] }, PI: { x: G.xP, y: G.tops[i] + G.heights[i] } });
  const bbox = c => [G.xA, Math.max(0, c.AS.y - 1), G.xP, Math.min(G.image.height, c.AI.y + 1)];
  async function makeFile(name) {
    const c = document.createElement('canvas');
    c.width = G.image.width; c.height = G.image.height;
    const g = c.getContext('2d');
    g.fillStyle = `rgb(${G.image.background},${G.image.background},${G.image.background})`;
    g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = `rgb(${G.image.bodyFill},${G.image.bodyFill},${G.image.bodyFill})`;
    for (let i = 0; i < G.tops.length; i++) g.fillRect(G.xA, G.tops[i], G.xP - G.xA, G.heights[i]);
    g.fillStyle = 'rgb(255,255,255)';
    for (const b of G.burn) g.fillRect(b.x, b.y, b.w, b.h);
    const blob = await new Promise(r => c.toBlob(r, 'image/png'));
    return new File([blob], name, { type: 'image/png', lastModified: 1700000000000 });
  }
  async function pixelHash(file) {
    const bmp = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
    const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(bmp, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height).data;
    const pre = new TextEncoder().encode(`${c.height}x${c.width}:`);
    const buf = new Uint8Array(pre.length + c.width * c.height); buf.set(pre);
    for (let i = 0, j = 0; i < c.width * c.height; i++, j += 4) buf[pre.length + i] = d[j];
    const dig = await crypto.subtle.digest('SHA-256', buf);
    return Array.from(new Uint8Array(dig), b => b.toString(16).padStart(2, '0')).join('');
  }
  // PNG blob → 尺寸、指定點的 RGB、檔頭
  async function probePng(blob, pts) {
    const head = Array.from(new Uint8Array(await blob.slice(0, 8).arrayBuffer()));
    const bmp = await createImageBitmap(blob);
    const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
    const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(bmp, 0, 0);
    return { width: bmp.width, height: bmp.height, size: blob.size, type: blob.type, head,
      px: pts.map(p => Array.from(g.getImageData(p.x, p.y, 1, 1).data.slice(0, 3))) };
  }
  window.__H = { corners, makeFile, pixelHash, probePng };
  const msg = (req, obj, meta) => (meta.provider === 'openai'
    ? { id: `resp_mock_${meta.stage}_${meta.imageIndex}`, object: 'response', status: 'completed', model: req.model,
      output: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: JSON.stringify(obj) }] }],
      usage: { input_tokens: 1000, output_tokens: 500 } }
    : { id: `msg_mock_${meta.stage}_${meta.imageIndex}`, content: [{ type: 'text', text: JSON.stringify(obj) }], stop_reason: 'end_turn',
      usage: { input_tokens: 1000, output_tokens: 500 }, model: req.model });
  window.__SPINE_AI_MOCK__ = {
    async respond(req, meta) {
      const n = G.tops.length, bodies = [];
      for (let i = 0; i < n; i++) bodies.push({ i, c: corners(i) });
      if (meta.stage === 'stage1') {
        if (G.region === 'L') {
          return msg(req, {
            bodies: bodies.map(b => ({ index: b.i, bbox: bbox(b.c), discBelow: 'normal', ribAttached: 'no', shapeNote: 'mock' })),
            suggestedS1Index: G.suggestedS1Index, numberingConfidence: 'high', numberingEvidence: 'mock evidence',
            alternativeHypothesis: 'mock alt', anteriorDirection: 'left',
            qualitative: { spondylosis: true, facetArthrosis: 'none', baastrup: false, boneDensity: 'normal',
              degenerativeEndplateChange: false, hardware: [], vertebroplastyBodyIndices: [], aorticCalcification: false, otherIncidental: [] },
          }, meta);
        }
        return msg(req, {
          regionCheck: 'cervical', bodies: bodies.map(b => ({ index: b.i, bbox: bbox(b.c), discBelow: 'normal', shapeNote: 'mock' })),
          suggestedC2Index: G.suggestedC2Index, lowestVisibleLevel: G.lowestVisibleLevel, numberingConfidence: 'high',
          numberingEvidence: 'mock evidence', alternativeHypothesis: 'mock alt', anteriorDirection: 'left',
          qualitative: JSON.parse(JSON.stringify(G.qualitative)),
        }, meta);
      }
      const last = n - 1;
      return msg(req, { bodies: bodies.map(b => ({ index: b.i,
        superior: { anterior: { ...b.c.AS }, posterior: { ...b.c.PS } },
        inferior: G.region === 'C' && b.i === last ? { anterior: null, posterior: null } : { anterior: { ...b.c.AI }, posterior: { ...b.c.PI } },
        uncertain: [] })) }, meta);
    },
  };
  return true;
}

// 記憶體裡的假資料夾：getFileHandle／createWritable／write／close、queryPermission／requestPermission
function installFakeFs() {
  const F = window.__fs = { files: new Map(), writes: 0, pickerCalls: [], query: 0, request: 0, modes: [], permState: 'granted', failNames: new Set(), nextName: 'train_fake' };
  F.mkDir = name => ({ kind: 'directory', name,
    async queryPermission(o) { F.query++; F.modes.push(o && o.mode); return 'prompt'; },
    async requestPermission(o) { F.request++; F.modes.push(o && o.mode); return F.permState; },
    async getFileHandle(fname, opts) {
      if (!opts || !opts.create) throw new DOMException('not found', 'NotFoundError');
      return { kind: 'file', name: fname, async createWritable() {
        if (F.failNames.has(fname)) throw new DOMException('denied', 'NotAllowedError');
        const chunks = [];
        return { async write(d) { chunks.push(d); }, async close() { F.files.set(fname, new Blob(chunks, { type: chunks[0] && chunks[0].type })); F.writes++; }, async abort() {} };
      } };
    } });
  window.showDirectoryPicker = async opts => { F.pickerCalls.push(opts || null); return F.mkDir(F.nextName); };
  return true;
}

const results = [];
let failed = 0;
function check(name, cond, detail) {
  const ok = Boolean(cond);
  if (!ok) failed++;
  results.push({ name, ok, detail: ok ? undefined : detail });
  process.stdout.write(`${ok ? 'PASS' : 'FAIL'}  ${name}${ok ? '' : '  ' + JSON.stringify(detail)}\n`);
}
const outPath = path.join(workDir, 'ai_report_training_smoke_result.json');
const extra = {};
const writeResults = status => {
  try { fs.writeFileSync(outPath, JSON.stringify({ status, passed: results.filter(r => r.ok).length, total: results.length, results, ...extra }, null, 2)); } catch { /* 忽略 */ }
};
const WATCHDOG_MS = Number(process.env.SMOKE_WATCHDOG_MS || 180000);
const CALL_TIMEOUT_MS = 30000;
const chrome = spawn(chromePath, ['--headless=new', `--remote-debugging-port=${cdpPort}`, '--window-size=1400,1000',
  `--user-data-dir=${path.join(workDir, 'chrome-profile-ai-report-training-smoke')}`, 'about:blank'], { stdio: 'ignore', windowsHide: true });
let socket;
let exitCode = 0;
setTimeout(() => {
  process.stdout.write(`\nWATCHDOG ${WATCHDOG_MS} ms 逾時，終止\n`);
  try { chrome.kill(); } catch { /* 忽略 */ }
  writeResults('watchdog');
  process.exit(2);
}, WATCHDOG_MS).unref();
try {
  const target = await poll(async () => (await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json()).find(t => t.type === 'page'), 20000, 'chrome');
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  let nextId = 0;
  const pending = new Map();
  const dialogs = [], consoleProblems = [];
  extra.dialogs = dialogs; extra.consoleProblems = consoleProblems;
  socket.addEventListener('message', event => {
    const m = JSON.parse(event.data);
    if (m.method === 'Page.javascriptDialogOpening') {
      dialogs.push({ type: m.params.type, message: m.params.message });
      send('Page.handleJavaScriptDialog', { accept: true }).catch(() => {});
      return;
    }
    if (m.method === 'Runtime.exceptionThrown') consoleProblems.push('exception: ' + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
    if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) {
      consoleProblems.push(m.params.type + ': ' + m.params.args.map(a => a.value ?? a.description).join(' '));
    }
    if (!m.id || !pending.has(m.id)) return;
    const { resolve, reject } = pending.get(m.id);
    pending.delete(m.id);
    m.error ? reject(new Error(m.error.message)) : resolve(m.result);
  });
  const rejectAll = reason => { for (const [id, p] of pending) { pending.delete(id); p.reject(new Error(reason)); } };
  socket.addEventListener('close', () => rejectAll('CDP socket closed'));
  socket.addEventListener('error', () => rejectAll('CDP socket error'));
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++nextId;
    const timer = setTimeout(() => { pending.delete(id); reject(new Error(`CDP ${method} 逾時 ${CALL_TIMEOUT_MS} ms`)); }, CALL_TIMEOUT_MS);
    pending.set(id, { resolve: v => { clearTimeout(timer); resolve(v); }, reject: e => { clearTimeout(timer); reject(e); } });
    socket.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async expression => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1400, height: 2600, deviceScaleFactor: 1, mobile: false });

  const pageUrl = pathToFileURL(path.join(root, 'spine-ai-report.html')).href;
  const open = async () => {
    await send('Page.navigate', { url: pageUrl });
    await poll(() => evaluate("document.readyState === 'complete' && !!window.SpineAiApp"), 20000, 'page');
    // 攔截下載：不真的下載，只收 Blob 與檔名（同 tests/chrome_ai_report_smoke.mjs）
    await evaluate(`window.__exports = [];
      { const o = URL.createObjectURL.bind(URL); URL.createObjectURL = b => { window.__lastBlob = b; return o(b); }; }
      HTMLAnchorElement.prototype.click = function () { if (this.download) window.__exports.push({ name: this.download, blob: window.__lastBlob }); };
      true`);
  };
  const snap = () => evaluate('window.SpineAiApp.snapshot()');
  const click = id => evaluate(`(() => { const e = document.getElementById(${JSON.stringify(id)}); if (!e || e.disabled) throw new Error('button ${id} missing/disabled'); e.click(); return true; })()`);
  const inject = G => evaluate(`${installMock.toString()}\ninstallMock(${JSON.stringify(G)});`);
  const waitDone = async (n = 1) => poll(async () => {
    const s = await snap();
    if (s.globalError) throw Object.assign(new Error('頁面錯誤：' + JSON.stringify(s.globalError)), { fatal: true });
    const bad = s.images.find(i => i.status === 'failed');
    if (bad) throw Object.assign(new Error('標註失敗：' + JSON.stringify(bad.error)), { fatal: true });
    return !s.running && s.images.length === n && s.images.every(i => i.status === 'done') ? s : null;
  }, 60000, 'annotation done');
  const setFile = (name, inputId = 'fileNeutral') => evaluate(`(async () => {
    const f = await window.__H.makeFile(${JSON.stringify(name)});
    window.__origHash = await window.__H.pixelHash(f);
    const dt = new DataTransfer(); dt.items.add(f);
    const el = document.getElementById(${JSON.stringify(inputId)}); el.files = dt.files;
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return true; })()`);
  const save = async () => {
    await click('saveTrainingBtn');
    return poll(async () => { const s = await snap(); return !s.training.saving && s.training.status && s.training.status !== '儲存中…' ? s : null; }, 30000, 'training saved');
  };
  const fsFiles = () => evaluate(`(async () => { const out = {}; for (const [k, b] of window.__fs.files) out[k] = { size: b.size, type: b.type,
    text: k.endsWith('.json') ? await b.text() : null }; return out; })()`);
  const ORIG = 'case99_train_original';   // 假的原始檔名：任何儲存檔都不可出現
  const noOrig = s => !String(s).includes(ORIG) && !String(s).includes('case99');
  const sortedKeys = o => Object.keys(o).sort();
  const strip = d => ({ ...d, exportDate: 'X', imageInfo: { ...d.imageInfo, filename: 'X' } });

  // ================= T1. 頸椎＋Claude，假資料夾 =================
  await open();
  await inject(GEO.C);
  await click('regionCervical');
  await setFile(`${ORIG}_c.png`);
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
  const hashC = await evaluate('window.__origHash');
  const s0 = await snap();
  check('T0 按鈕在節數確認前停用', s0.training.enabled === false && s0.training.folder === '' && s0.training.changeVisible === false, s0.training);
  await click('startBtn');
  const sDone = await waitDone();
  const modelC3 = sDone.images[0].bodies[1].sup.a;
  const edited = { x: modelC3.x + 6, y: modelC3.y + 2 };
  const sentMasks = sDone.images[0].masks;
  await evaluate(`window.SpineAiApp.setCorner(0, 1, 'sup', 'a', ${JSON.stringify(edited)}); window.SpineAiApp.setMasks(0, []); true`);
  await click('confirmBtn');
  const sConf = await snap();
  check('T0b 確認節數後「儲存訓練資料」可按（同匯出）', sConf.training.enabled === true && sConf.exportEnabled === true && sConf.images[0].masks.length === 0,
    { training: sConf.training, exportEnabled: sConf.exportEnabled, masks: sConf.images[0].masks });
  await evaluate(installFakeFs.toString() + '\ninstallFakeFs();');
  const sSaved = await save();
  const idC = `C_${hashC.slice(0, 8)}_neutral`;
  const files = await fsFiles();
  const pick = await evaluate('window.__fs.pickerCalls');
  check('T1a 第一次儲存：選資料夾一次（readwrite）、寫出 3 個檔，檔名為 <id>_masked.png、<id>.json、<id>_ai.json',
    JSON.stringify(sortedKeys(files)) === JSON.stringify([`${idC}.json`, `${idC}_ai.json`, `${idC}_masked.png`])
    && pick.length === 1 && pick[0] && pick[0].mode === 'readwrite' && sSaved.training.kind === '' && sSaved.training.status.includes(idC)
    && sSaved.training.status.includes('train_fake'),
    { keys: sortedKeys(files), pick, training: sSaved.training });
  check('T1b 旁邊顯示資料夾名稱與「更換資料夾」', sSaved.training.folder === '訓練資料夾：train_fake' && sSaved.training.changeVisible === true, sSaved.training);
  const B = GEO.C, c3mid = { x: Math.round((B.xA + B.xP) / 2), y: Math.round(B.tops[1] + B.heights[1] / 2) };
  const png = await evaluate(`window.__H.probePng(window.__fs.files.get(${JSON.stringify(idC + '_masked.png')}), ${JSON.stringify([{ x: 30, y: 30 }, { x: 30, y: 1360 }, c3mid])})`);
  check('T1c 遮罩後 PNG：PNG 檔頭、原尺寸；燒入文字區為黑色（用送出時的遮罩，雖然之後遮罩被刪光）、椎體區保留原值',
    JSON.stringify(png.head) === JSON.stringify([137, 80, 78, 71, 13, 10, 26, 10]) && png.size > 1000 && png.type === 'image/png'
    && png.width === B.image.width && png.height === B.image.height
    && JSON.stringify(png.px[0]) === '[0,0,0]' && JSON.stringify(png.px[1]) === '[0,0,0]' && JSON.stringify(png.px[2]) === JSON.stringify([B.image.bodyFill, B.image.bodyFill, B.image.bodyFill]),
    png);
  await click('exportBtn');
  const exp = JSON.parse(await evaluate('window.__exports.at(-1).blob.text()'));
  const corr = JSON.parse(files[`${idC}.json`].text);
  const corrC3 = corr.vertebrae.find(v => v.name === 'C3');
  check('T1d 校正後 JSON 等於「匯出 JSON」（只差 exportDate 與 filename），filename 為 <id>_masked.png，C3 為醫師拖過的點',
    JSON.stringify(strip(corr)) === JSON.stringify(strip(exp)) && corr.imageInfo.filename === `${idC}_masked.png`
    && corr.imageInfo.pixelSha256 === hashC && JSON.stringify(corrC3.points.anteriorSuperior) === JSON.stringify(edited),
    { corr: strip(corr).imageInfo, exp: strip(exp).imageInfo, c3: corrC3 && corrC3.points });
  const ai = JSON.parse(files[`${idC}_ai.json`].text);
  check('T1e _ai.json：模型原本的點（校正前）、Claude message id、部位／模式／角色／提示詞版本、送出時的遮罩',
    JSON.stringify(ai.stage2Original.bodies[1].sup.a) === JSON.stringify(modelC3) && JSON.stringify(modelC3) !== JSON.stringify(edited)
    && JSON.stringify(ai.responseIds) === JSON.stringify({ stage1: 'msg_mock_stage1_0', stage2: 'msg_mock_stage2_0' })
    && ai.id === idC && ai.region === 'C' && ai.mode === 'single' && ai.role === 'neutral' && ai.promptVersion === '1'
    && ai.model === 'claude-opus-5-5' && JSON.stringify(ai.image.masks) === JSON.stringify(sentMasks) && ai.image.file === `${idC}_masked.png`
    && ai.stage1Raw && ai.stage1Raw.suggestedC2Index === 0 && ai.stage2Raw && ai.stage2Raw.bodies.length === 6
    && JSON.stringify(ai.stage2Original.labels) === JSON.stringify(['C2', 'C3', 'C4', 'C5', 'C6', 'C7'])
    && ai.final.reportText === sConf.reportText && Array.isArray(ai.needsManual.ai) && Array.isArray(ai.needsManual.final),
    { c3: ai.stage2Original.bodies[1].sup.a, modelC3, responseIds: ai.responseIds, id: ai.id, region: ai.region, masks: ai.image.masks, sentMasks });
  check('T1f 檔名與兩個 JSON 都不含原始檔名', Object.keys(files).every(noOrig) && noOrig(files[`${idC}.json`].text) && noOrig(files[`${idC}_ai.json`].text),
    Object.keys(files));

  // ================= T2. 再存一次：不再選資料夾、同名覆蓋 =================
  const sAgain = await save();
  const f2 = await evaluate('({ n: window.__fs.files.size, writes: window.__fs.writes, picks: window.__fs.pickerCalls.length, q: window.__fs.query, r: window.__fs.request })');
  check('T2 再存一次：不再選資料夾、不要求權限，同名覆蓋（仍 3 個檔，累計寫入 6 次）',
    f2.n === 3 && f2.writes === 6 && f2.picks === 1 && f2.q === 0 && f2.r === 0 && sAgain.training.kind === '', { f2, training: sAgain.training });

  // ================= T3. 重新開頁面後（IndexedDB 讀回的 handle）：要求權限 =================
  await evaluate(`window.__fs.files.clear(); window.SpineAiApp.setTrainingDir(window.__fs.mkDir('reloaded_fake')); true`);
  const sRe = await save();
  const f3 = await evaluate('({ n: window.__fs.files.size, picks: window.__fs.pickerCalls.length, q: window.__fs.query, r: window.__fs.request, modes: window.__fs.modes })');
  check('T3a 讀回的資料夾：第一次儲存先 queryPermission 再 requestPermission（readwrite），不重選資料夾，寫出 3 個檔',
    f3.q === 1 && f3.r === 1 && f3.modes.every(m => m === 'readwrite') && f3.picks === 1 && f3.n === 3
    && sRe.training.status.includes('reloaded_fake') && sRe.training.folder === '訓練資料夾：reloaded_fake', { f3, training: sRe.training });
  await save();
  const f3b = await evaluate('({ q: window.__fs.query, r: window.__fs.request })');
  check('T3b 同一次開頁面的第二次儲存不再要求權限', f3b.q === 1 && f3b.r === 1, f3b);
  await evaluate(`window.__fs.files.clear(); window.__fs.permState = 'denied'; window.SpineAiApp.setTrainingDir(window.__fs.mkDir('denied_fake')); true`);
  const sDen = await save();
  const f3c = await evaluate('window.__fs.files.size');
  check('T3c 權限被拒：沒有寫檔、錯誤訊息點名資料夾', f3c === 0 && sDen.training.kind === 'error'
    && sDen.training.status.includes('沒有資料夾「denied_fake」的寫入權限，訓練資料沒有儲存'), { f3c, training: sDen.training });

  // ================= T4. 某個檔寫入失敗：點名是哪張 =================
  await evaluate(`window.__fs.permState = 'granted'; window.__fs.failNames.add(${JSON.stringify(idC + '_ai.json')});
    window.SpineAiApp.setTrainingDir(window.__fs.mkDir('fail_fake')); true`);
  const sFail = await save();
  check('T4 _ai.json 寫入失敗：錯誤訊息點名「側照（<id>）沒有存成功：沒有寫入權限」', sFail.training.kind === 'error'
    && sFail.training.status.includes(`側照（${idC}）沒有存成功：沒有寫入權限。`) && !sFail.training.status.includes('已儲存'), sFail.training);
  await evaluate(`window.__fs.failNames.clear(); true`);

  // ================= T5. 更換資料夾 =================
  await evaluate(`window.__fs.nextName = 'train_fake2'; true`);
  await click('trainingFolderBtn');
  const sChg = await poll(async () => { const s = await snap(); return s.training.folder === '訓練資料夾：train_fake2' ? s : null; }, 10000, 'folder changed');
  const picks5 = await evaluate('window.__fs.pickerCalls.length');
  check('T5 「更換資料夾」重新選資料夾、顯示新名稱', picks5 === 2 && sChg.training.status.includes('train_fake2'), { picks5, training: sChg.training });

  // ================= T6. 腰椎＋GPT、不支援 showDirectoryPicker → 下載 =================
  await open();
  await inject(GEO.L);
  await evaluate(`(() => { const m = document.getElementById('modelSelect'); m.value = 'gpt-6.3-astra'; m.dispatchEvent(new Event('change', { bubbles: true })); return true; })()`);
  await setFile(`${ORIG}_l.png`);
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'lumbar image loaded');
  const hashL = await evaluate('window.__origHash');
  await click('startBtn');
  await waitDone();
  await click('confirmBtn');
  await evaluate('window.showDirectoryPicker = undefined; true');
  const sDl = await save();
  const idL = `L_${hashL.slice(0, 8)}_neutral`;
  const dl = await evaluate(`(async () => Promise.all(window.__exports.map(async e => ({ name: e.name, size: e.blob.size, type: e.blob.type,
    text: e.name.endsWith('.json') ? await e.blob.text() : null }))))()`);
  const dAi = dl.find(d => d.name === `${idL}_ai.json`), dJson = dl.find(d => d.name === `${idL}.json`), dPng = dl.find(d => d.name === `${idL}_masked.png`);
  const aiL = dAi ? JSON.parse(dAi.text) : {};
  const corrL = dJson ? JSON.parse(dJson.text) : {};
  check('T6a 不支援選資料夾：改為下載 3 個檔（PNG 非空、校正後 JSON 為腰椎 v2.3 且 filename 為 <id>_masked.png）',
    dl.length === 3 && dPng && dPng.size > 1000 && dPng.type === 'image/png' && corrL.version === '2.3' && corrL.spineType === 'L'
    && corrL.imageInfo && corrL.imageInfo.filename === `${idL}_masked.png` && sDl.training.status.includes('已改為下載 3 個檔案')
    && sDl.training.folder === '' && sDl.training.changeVisible === false,
    { dl: dl.map(d => [d.name, d.size, d.type]), training: sDl.training });
  check('T6b _ai.json：腰椎、GPT、OpenAI response id、模型原本的點；不含原始檔名',
    aiL.region === 'L' && aiL.provider === 'openai' && aiL.model === 'gpt-6.3-astra'
    && JSON.stringify(aiL.responseIds) === JSON.stringify({ stage1: 'resp_mock_stage1_0', stage2: 'resp_mock_stage2_0' })
    && aiL.stage2Original && aiL.stage2Original.bodies.length === GEO.L.tops.length && aiL.stage2Original.labels[GEO.L.suggestedS1Index] === 'S1'
    && dl.every(d => noOrig(d.name) && (d.text === null || noOrig(d.text))),
    { region: aiL.region, provider: aiL.provider, responseIds: aiL.responseIds });

  // ================= T7. 兩張頸椎 =================
  await open();
  await inject(GEO.C);
  await click('regionCervical');
  await click('modeDynamic');
  await setFile(`${ORIG}_flex.png`, 'fileFlexion');
  await setFile(`${ORIG}_ext.png`, 'fileExtension');
  await poll(async () => { const s = await snap(); return s.images.length === 2 && s.images.every(i => i.imageInfo.pixelSha256); }, 20000, 'two images');
  const hash2 = await evaluate('window.__origHash');
  await click('startBtn');
  await waitDone(2);
  for (const i of [0, 1]) {
    await evaluate(`document.querySelectorAll('#imageTabs button')[${i}].click(); true`);
    await click('confirmBtn');
  }
  await evaluate(installFakeFs.toString() + '\ninstallFakeFs();');
  const s7 = await save();
  const idF = `C_${hash2.slice(0, 8)}_flexion`, idE = `C_${hash2.slice(0, 8)}_extension`;
  const names7 = sortedKeys(await fsFiles());
  const want7 = [`${idE}.json`, `${idE}_ai.json`, `${idE}_masked.png`, `${idF}.json`, `${idF}_ai.json`, `${idF}_masked.png`];
  check('T7a 兩張：寫出 6 個檔（flexion、extension 各 3 個，id 只差角色）、訊息寫已儲存 2 張',
    JSON.stringify(names7) === JSON.stringify(want7) && s7.training.kind === '' && s7.training.status.includes('已儲存 2 張'), { names7, training: s7.training });
  await evaluate(`window.__fs.files.clear(); window.__fs.failNames.add(${JSON.stringify(idE + '_ai.json')});
    window.SpineAiApp.setTrainingDir(window.__fs.mkDir('two_fail')); true`);
  const s7b = await save();
  const names7b = sortedKeys(await fsFiles());
  check('T7b extension 的 _ai.json 寫入失敗：訊息點名 Extension（<id>）、flexion 3 個檔照常寫出、已儲存 1 張',
    s7b.training.kind === 'error' && s7b.training.status.includes(`Extension（${idE}）沒有存成功：沒有寫入權限。`)
    && s7b.training.status.includes('已儲存 1 張') && !s7b.training.status.includes(`Flexion（${idF}）沒有存成功`)
    && [`${idF}.json`, `${idF}_ai.json`, `${idF}_masked.png`].every(n => names7b.includes(n)) && !names7b.includes(`${idE}_ai.json`),
    { names7b, training: s7b.training });
  await evaluate('window.__fs.failNames.clear(); window.showDirectoryPicker = undefined; window.__exports = []; true');
  await save();
  const dl7 = await evaluate(`(async () => Promise.all(window.__exports.map(async e => ({ name: e.name, size: e.blob.size,
    role: e.name.endsWith('_ai.json') ? JSON.parse(await e.blob.text()).role : null,
    file: e.name.endsWith('.json') && !e.name.endsWith('_ai.json') ? JSON.parse(await e.blob.text()).imageInfo.filename : null }))))()`);
  const ai7 = dl7.filter(d => d.name.endsWith('_ai.json')), corr7 = dl7.filter(d => d.file !== null);
  check('T7c 兩張改為下載：6 個檔、每個 _ai.json 的 role 與檔名一致、每個校正後 JSON 的 filename 與檔名一致（Blob 與檔名配對正確）',
    JSON.stringify(dl7.map(d => d.name).sort()) === JSON.stringify(want7) && ai7.length === 2
    && ai7.every(d => d.name === `C_${hash2.slice(0, 8)}_${d.role}_ai.json`)
    && corr7.length === 2 && corr7.every(d => d.file === d.name.replace(/\.json$/, '_masked.png')) && dl7.every(d => d.size > 0),
    dl7);

  check('Z1 全程 console 沒有 error、warning 或例外', consoleProblems.length === 0, consoleProblems);
  process.stdout.write(`\n${results.filter(r => r.ok).length}/${results.length} assertions passed\n`);
  if (failed) exitCode = 1;
} catch (e) {
  process.stdout.write('ERROR ' + (e && e.stack || e) + '\n');
  exitCode = 1;
} finally {
  writeResults(exitCode ? 'failed' : 'passed');
  try { socket?.close(); } catch { /* 忽略 */ }
  chrome.kill();
}
process.exit(exitCode);
