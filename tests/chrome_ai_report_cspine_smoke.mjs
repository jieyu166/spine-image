// AI 報告頁頸椎端到端 smoke：真實 Chrome（CDP）、file:// 開 spine-ai-report.html，mock Claude／GPT（不連網、不需 API Key）。
//
//   C1. 部位選頸椎：標題、snapshot.region；第 1 階段請求用頸椎提示詞（3 張影像在前、文字在後），第 2 階段有 bottom crop；命名 C2..C7。
//   C2. 節數確認後 needsManual 為空，報告逐字等於核定句型（C7 下終板被擋住 → *Below C6）。
//   C3. 匯出 spineType 'C'、C2 為 lower、像素雜湊＝塗黑前。
//   C4. 兩張（flexion＋extension）：C5 上終板 ±10° → 報告第一行 Mild C4/5 hypermobility。
//   C5. 手動改報告後換部位：詢問 REPORT_DISCARD_TEXT，接受後清空、影像回到 idle。
//   C6. 頸椎模式但模型自報腰椎 → 部位不符訊息，不送第 2 階段。
//   C7. 腰椎模式、suggestedS1Index -1 → 「找不到薦椎（S1）」訊息。
//   C8. 執行中點部位 → 部位不變。
//   C9. GPT-6.3 Astra（mock OpenAI）＋頸椎：strict schema 帶 suggestedC2Index、命名 C2..C7、報告同 C2。
//   C10. 補一節 T1（側欄按鈕＋真實滑鼠點兩下）：R12 使 C7 成為必要節 → needsManual [C7]；補齊 C7 下終板後報告沒有 *Below。
//   C11. final I1：模型說 C7 完整可見、第 2 階段 C6／C7 的點都在 crop 外被拒絕 → 紅框與 needsManual [C6, C7]、
//        報告沒有 Unremarkable 也沒有 *Below C5；醫師補齊後才是 Unremarkable、*Below C7。
//   C12. 模型說 C7 完整可見但 C7 下終板 null → C7 紅框；真實滑鼠點「下終板看不到（被肩膀擋住）」→ needsManual []、
//        重新確認後報告等於 C2；標示的節補齊時加註（C12g）；點「取消（重新要求補點）」→ C7 再度紅框；重跑後 hiddenFrom 清除。
//   P1–P3. 2026-12-21 滑脫新規則（C3/4，W = 下節上終板寬 = 560−420 = 140 px，前方在左所以往後 = x 增大 = 負值）：
//        P1 上節下終板後角往後多 16.8 px（上終板比下終板寬）：後緣 = −16.8/140 = −12%、前緣 = 0 → posterior-only：
//           沒有 listhesis 句、沒有 Unremarkable、未涵蓋清單有「後緣後錯位 12%，前緣未同向錯位」；
//        P2 C2、C3 整體往後移 16.8 px：後緣與前緣都 −12% → 報告有 Mild retrolisthesis of C3/4.、清單沒有 posterior-only 那句；
//        P3 對照：角點乾淨 → 報告有 Unremarkable bony structure.。
//
// R6：CDP 啟動、evaluate、poll、匯出攔截、對話框自動接受的樣板刻意從 tests/chrome_ai_report_smoke.mjs 複製
// （該檔凍結不改）；mock 為頸椎自寫。
//
// 用法：node tests/chrome_ai_report_cspine_smoke.mjs <chrome.exe> <work-dir>      （CDP_PORT 可指定埠，預設 9242）
// 結果寫到 <work-dir>/ai_report_cspine_smoke_result.json。
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

const [chromePath, workDir] = process.argv.slice(2);
if (!chromePath || !workDir) throw new Error('Usage: node chrome_ai_report_cspine_smoke.mjs <chrome.exe> <work-dir>');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const spec = JSON.parse(fs.readFileSync(path.join(root, 'tests', 'fixtures', 'ai_report_cspine_mock.json'), 'utf8'));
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

// ---------- 頁面內的 helper（序列化後注入）----------
function pageHelpers(S) {
  const B = S.body;
  const clampInt = (v, lo, hi) => Math.max(lo, Math.min(hi, Math.round(v)));
  // 一節椎體的四角（每節各自的 top／height）；tiltBody 的上終板繞中點傾斜 tiltDeg
  function corners(v, i) {
    const t = B.tops[i], h = B.heights[i];
    const c = { AS: { x: B.xAnterior, y: t }, PS: { x: B.xPosterior, y: t },
                AI: { x: B.xAnterior, y: t + h }, PI: { x: B.xPosterior, y: t + h } };
    if (v.tiltBody === i) {
      const dy = ((B.xPosterior - B.xAnterior) / 2) * Math.tan(v.tiltDeg * Math.PI / 180);
      c.AS.y = t + dy; c.PS.y = t - dy;
    }
    if (v.infTiltBody === i) {   // 下終板繞中點傾斜：前角往上 dy（前開為正）
      const dy = ((B.xPosterior - B.xAnterior) / 2) * Math.tan(v.infTiltDeg * Math.PI / 180);
      c.AI.y = t + h - dy; c.PI.y = t + h + dy;
    }
    if (v.widenInfPost && v.widenInfPost[i]) c.PI.x += v.widenInfPost[i];
    if (v.shiftUpTo && i <= v.shiftUpTo.upTo) for (const k of Object.keys(c)) c[k].x += v.shiftUpTo.dx;
    return c;
  }
  function bbox(c) {
    const xs = Object.values(c).map(p => p.x), ys = Object.values(c).map(p => p.y);
    return [Math.floor(Math.min(...xs)), clampInt(Math.min(...ys) - 1, 0, S.image.height),
            Math.ceil(Math.max(...xs)), clampInt(Math.max(...ys) + 1, 0, S.image.height)];
  }
  async function makeFile(v, name) {
    const c = document.createElement('canvas');
    c.width = S.image.width; c.height = S.image.height;
    const g = c.getContext('2d');
    g.fillStyle = `rgb(${S.image.background},${S.image.background},${S.image.background})`;
    g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = `rgb(${S.image.bodyFill},${S.image.bodyFill},${S.image.bodyFill})`;
    for (let i = 0; i < B.tops.length; i++) {
      const k = corners(v, i);
      g.beginPath();
      g.moveTo(k.AS.x, k.AS.y); g.lineTo(k.PS.x, k.PS.y); g.lineTo(k.PI.x, k.PI.y); g.lineTo(k.AI.x, k.AI.y);
      g.closePath(); g.fill();
    }
    g.fillStyle = 'rgb(255,255,255)';   // 燒入文字（假字串）
    g.textBaseline = 'top';
    for (const t of S.textBlocks) { g.font = `${t.size}px Arial, sans-serif`; g.fillText(t.text, t.x, t.y); }
    const blob = await new Promise(r => c.toBlob(r, 'image/png'));
    return new File([blob], name, { type: 'image/png', lastModified: 1700000000000 });
  }
  // 與頁面相同的像素雜湊定義（r-channel-v1），在塗黑前的原檔上算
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
  return { corners, bbox, makeFile, pixelHash };
}

// 注入：頸椎 mock（Claude 與 OpenAI 兩種回應形狀），window.__calls 記錄每次請求（摘要）與 meta
function installMock(S, variantsKey, delayMs) {
  const H = pageHelpers(S);
  const variants = variantsKey.map(k => ({ ...S[k] }));
  window.__H = H;
  window.__variants = variants;
  window.__calls = [];
  const msg = (req, obj, meta) => (meta.provider === 'openai'
    ? { id: 'resp_mock', object: 'response', status: 'completed', model: req.model,
      output: [{ type: 'reasoning', summary: [] }, { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: JSON.stringify(obj) }] }],
      usage: { input_tokens: 1000, output_tokens: 500, output_tokens_details: { reasoning_tokens: 200 } } }
    : { content: [{ type: 'text', text: JSON.stringify(obj) }], stop_reason: 'end_turn',
      usage: { input_tokens: 1000, output_tokens: 500 }, model: req.model });
  // OpenAI 請求（input／input_image）換成與 Anthropic 相同的區塊形狀
  const blocksOf = req => (req.input
    ? req.input[0].content.map(b => (b.type === 'input_image' ? { type: 'image' }
      : b.type === 'input_text' ? { type: 'text', text: b.text } : b))
    : req.messages[0].content);
  window.__SPINE_AI_MOCK__ = {
    async respond(req, meta) {
      const v = variants[meta.imageIndex];
      const content = blocksOf(req);
      const schema = req.input ? req.text?.format?.schema : req.output_config?.format?.schema;
      window.__calls.push({ meta: { ...meta }, model: req.model,
        system: String(req.input ? req.instructions : req.system), blocks: content.map(b => b.type),
        nImages: content.filter(b => b.type === 'image').length,
        texts: content.filter(b => b.type === 'text').map(b => b.text),
        schema: JSON.stringify(schema || null), strict: req.text?.format?.strict ?? null });
      if (delayMs) await new Promise(r => setTimeout(r, delayMs));
      const n = S.body.tops.length;
      const bodies = [];
      for (let i = 0; i < n; i++) bodies.push({ i, c: H.corners(v, i) });
      if (meta.stage === 'stage1') {
        if (v.kind === 'lumbar') {
          return msg(req, {
            bodies: bodies.map(b => ({ index: b.i, bbox: H.bbox(b.c), discBelow: 'normal', ribAttached: 'no', shapeNote: 'mock' })),
            suggestedS1Index: v.suggestedS1Index, numberingConfidence: 'low', numberingEvidence: 'mock evidence',
            alternativeHypothesis: 'mock alt', anteriorDirection: 'left',
            qualitative: { spondylosis: false, facetArthrosis: 'none', baastrup: false, boneDensity: 'normal',
              degenerativeEndplateChange: false, hardware: [], vertebroplastyBodyIndices: [], aorticCalcification: false, otherIncidental: [] },
          }, meta);
        }
        return msg(req, {
          regionCheck: v.regionCheck,
          bodies: bodies.map(b => ({ index: b.i, bbox: H.bbox(b.c), discBelow: 'normal', shapeNote: 'mock' })),
          suggestedC2Index: v.suggestedC2Index, lowestVisibleLevel: v.lowestVisibleLevel,
          numberingConfidence: 'high', numberingEvidence: 'mock evidence', alternativeHypothesis: 'mock alt',
          anteriorDirection: 'left', qualitative: JSON.parse(JSON.stringify(v.qualitative || S.cervicalQualitative)),
        }, meta);
      }
      // 第 2 階段：依幾何回傳；最下一節（C7）的 inferior 兩角回 null（被肩膀擋住）；outOfCrop 的節四角都回 crop 外的點
      const last = n - 1;
      const far = { x: 5, y: 5 };
      const out = new Set(v.outOfCrop || []);
      if (out.size) return msg(req, { bodies: bodies.map(b => (out.has(b.i)
        ? { index: b.i, superior: { anterior: { ...far }, posterior: { ...far } }, inferior: { anterior: { ...far }, posterior: { ...far } }, uncertain: [] }
        : { index: b.i, superior: { anterior: { ...b.c.AS }, posterior: { ...b.c.PS } }, inferior: { anterior: { ...b.c.AI }, posterior: { ...b.c.PI } }, uncertain: [] })) }, meta);
      return msg(req, { bodies: bodies.map(b => ({ index: b.i,
        superior: { anterior: { ...b.c.AS }, posterior: { ...b.c.PS } },
        inferior: b.i === last ? { anterior: null, posterior: null } : { anterior: { ...b.c.AI }, posterior: { ...b.c.PI } },
        uncertain: [] })) }, meta);
    },
  };
  return true;
}

const EXPECTED_REPORT = [
  'Generalized diminished bone density.',
  'Loss of lordosis of spine.',
  'Spondylosis of spine.',
  'Uncovertebral joint hypertrophy and facet joint arthrosis of cervical spine.',
  "*Below C6 couldn't be evaluated at lateral view.",
  'The atlantoaxial distance is within normal limit.',
  'No widening of retropharyngeal and retrotracheal space.',
].join('\n');
const C_LABELS = ['C2', 'C3', 'C4', 'C5', 'C6', 'C7'];
const MSG_WRONG_REGION = '影像看起來是腰椎，請確認部位選擇。';
const MSG_NO_S1 = '找不到薦椎（S1）：本模式只支援腰椎側照。若是頸椎影像，請把部位改成頸椎後重試。';

const results = [];
let failed = 0;
function check(name, cond, detail) {
  const ok = Boolean(cond);
  if (!ok) failed++;
  results.push({ name, ok, detail: ok ? undefined : detail });
  process.stdout.write(`${ok ? 'PASS' : 'FAIL'}  ${name}${ok ? '' : '  ' + JSON.stringify(detail)}\n`);
}

const outPath = path.join(workDir, 'ai_report_cspine_smoke_result.json');
const extra = {};
const writeResults = status => {
  try {
    fs.writeFileSync(outPath, JSON.stringify({ status, passed: results.filter(r => r.ok).length, total: results.length, results, ...extra }, null, 2));
  } catch { /* 忽略 */ }
};
const WATCHDOG_MS = Number(process.env.SMOKE_WATCHDOG_MS || 180000);
const CALL_TIMEOUT_MS = 30000;

const chrome = spawn(chromePath, ['--headless=new', `--remote-debugging-port=${cdpPort}`, '--window-size=1400,1000',
  `--user-data-dir=${path.join(workDir, 'chrome-profile-ai-report-cspine-smoke')}`, 'about:blank'], { stdio: 'ignore', windowsHide: true });

let socket;
let exitCode = 0;
// 全域看門狗：整個 smoke 超過時限就殺掉 Chrome、寫出部分結果、以 2 離開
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
  const dialogs = [];
  const consoleProblems = [];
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
  const open = async query => {
    await send('Page.navigate', { url: pageUrl + (query || '') });
    await poll(() => evaluate("document.readyState === 'complete' && !!window.SpineAiApp"), 20000, 'page');
    // 攔截匯出：不真的下載，只收 Blob 與檔名
    await evaluate(`window.__exports = [];
      { const o = URL.createObjectURL.bind(URL); URL.createObjectURL = b => { window.__lastBlob = b; return o(b); }; }
      HTMLAnchorElement.prototype.click = function () { if (this.download) window.__exports.push({ name: this.download, blob: window.__lastBlob }); };
      true`);
  };
  const snap = () => evaluate('window.SpineAiApp.snapshot()');
  // 選用：設了 SHOT_DIR 就把目前 viewer 畫布存成 PNG（人工檢視外框樣式用；不影響任何檢查）
  const shot = async name => {
    if (!process.env.SHOT_DIR) return;
    const url = await evaluate(`document.getElementById('viewer').toDataURL('image/png')`);
    fs.mkdirSync(process.env.SHOT_DIR, { recursive: true });
    fs.writeFileSync(path.join(process.env.SHOT_DIR, name + '.png'), Buffer.from(url.split(',')[1], 'base64'));
  };
  const waitDone = async n => poll(async () => {
    const s = await snap();
    if (s.globalError) throw Object.assign(new Error('頁面錯誤：' + JSON.stringify(s.globalError)), { fatal: true });
    const bad = s.images.find(i => i.status === 'failed');
    if (bad) throw Object.assign(new Error('標註失敗：' + JSON.stringify(bad.error)), { fatal: true });
    return !s.running && s.images.length === n && s.images.every(i => i.status === 'done') ? s : null;
  }, 60000, 'annotation done');
  // C6／C7 的錯誤變體會讓狀態變成 failed：另寫等待（waitDone 遇到 failed 會拋 fatal）
  const waitFailed = async () => poll(async () => {
    const s = await snap();
    return !s.running && s.images.length === 1 && s.images[0].status === 'failed' ? s : null;
  }, 60000, 'annotation failed');
  const setFile = (inputId, varIdx, name) => evaluate(`(async () => {
    const f = await window.__H.makeFile(window.__variants[${varIdx}], ${JSON.stringify(name)});
    window.__origHash = window.__origHash || {}; window.__origHash[${varIdx}] = await window.__H.pixelHash(f);
    const dt = new DataTransfer(); dt.items.add(f);
    const el = document.getElementById(${JSON.stringify(inputId)}); el.files = dt.files;
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return true; })()`);
  const click = id => evaluate(`(() => { const e = document.getElementById(${JSON.stringify(id)}); if (!e || e.disabled) throw new Error('button ${id} missing/disabled'); e.click(); return true; })()`);
  const inject = (keys, delayMs = 0) => evaluate(`${pageHelpers.toString()}\n${installMock.toString()}\ninstallMock(${JSON.stringify(spec)}, ${JSON.stringify(keys)}, ${JSON.stringify(delayMs)});`);
  const firstLine = t => String(t || '').split('\n')[0].trim();
  const lastExport = async () => JSON.parse(await evaluate(`window.__exports.at(-1).blob.text()`));
  const title = () => evaluate(`(document.getElementById('pageTitle') || {}).textContent`);
  const selModel = id => evaluate(`(() => { const m = document.getElementById('modelSelect'); m.value = ${JSON.stringify(id)};
    m.dispatchEvent(new Event('change', { bubbles: true })); return m.value; })()`);
  const typeReport = text => evaluate(`(() => { const t = document.getElementById('reportText'); t.value = ${JSON.stringify(text)};
    t.dispatchEvent(new Event('input', { bubbles: true })); return true; })()`);
  const tab = i => evaluate(`document.querySelectorAll('#imageTabs button')[${i}].click(); true`);
  // 真實滑鼠（同腰椎 smoke）：影像座標 → canvas 的 CSS 座標 → CDP Input.dispatchMouseEvent
  const toScreen = async pts => evaluate(`(() => {
    const c = document.getElementById('viewer'); c.scrollIntoView({ block: 'center' });
    const r = c.getBoundingClientRect(), S = window.SpineAiApp.snapshot(), v = S.images[S.active].view;
    return { zoom: v.zoom, vw: innerWidth, vh: innerHeight,
      pts: ${JSON.stringify(pts)}.map(p => ({ x: r.left + v.panX + p.x * v.zoom, y: r.top + v.panY + p.y * v.zoom })) };
  })()`).then(r => {
    for (const p of r.pts) if (!(p.x >= 0 && p.y >= 0 && p.x < r.vw && p.y < r.vh)) throw Object.assign(new Error('目標點在視窗外 ' + JSON.stringify({ p, vw: r.vw, vh: r.vh })), { fatal: true });
    return r;
  });
  const mouse = (type, x, y, buttons) => send('Input.dispatchMouseEvent', { type, x, y, button: type === 'mouseMoved' && !buttons ? 'none' : 'left', buttons: buttons || 0, clickCount: type === 'mouseMoved' ? 0 : 1 });
  const mouseClickImg = async pt => {
    const { pts } = await toScreen([pt]);
    await mouse('mouseMoved', pts[0].x, pts[0].y, 0);
    await mouse('mousePressed', pts[0].x, pts[0].y, 1);
    await mouse('mouseReleased', pts[0].x, pts[0].y, 0);
  };
  const near = (p, q) => Boolean(p && q && Math.abs(p.x - q.x) <= 3 && Math.abs(p.y - q.y) <= 3);

  // ================= C1–C3. 單張頸椎 =================
  await open('');
  await inject(['cervical']);
  await click('regionCervical');
  const s0 = await snap();
  const t0 = await title();
  check('C1a 點「頸椎」後 snapshot().region === "C"、標題為頸椎側照 AI 標註與報告', s0.region === 'C' && t0 === '頸椎側照 AI 標註與報告', { region: s0.region, title: t0 });
  await setFile('fileNeutral', 0, 'cspine_synth.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
  const origHash = await evaluate('window.__origHash[0]');
  await click('startBtn');
  const sDone = await waitDone(1);
  const calls = await evaluate('window.__calls');
  const c1 = calls.find(c => c.meta.stage === 'stage1'), c2 = calls.find(c => c.meta.stage === 'stage2');
  check('C1b 兩階段各呼叫一次', calls.length === 2 && c1 && c2, calls.map(c => c.meta));
  check('C1c 第 1 階段 system 符合 /C2/，3 張影像在前、文字在後',
    c1 && /C2/.test(c1.system) && JSON.stringify(c1.blocks) === JSON.stringify(['image', 'image', 'image', 'text']), c1 && { blocks: c1.blocks, sys: c1.system.slice(0, 200) });
  check('C1d 第 2 階段含 Crop bottom: 文字，system 符合 /bottom/、不符合 /iliac/',
    c2 && c2.texts.some(t => /^Crop bottom:/.test(t)) && /bottom/.test(c2.system) && !/iliac/.test(c2.system), c2 && { texts: c2.texts.slice(1), sys: c2.system.slice(0, 200) });
  check('C1e 命名為 C2..C7', JSON.stringify(sDone.images[0].labels) === JSON.stringify(C_LABELS), sDone.images[0].labels);
  await click('confirmBtn');
  const sConf = await snap();
  check('C2a 節數確認後 needsManual 為 []', JSON.stringify(sConf.images[0].needsManual) === '[]', sConf.images[0].needsManual);
  check('C2b 報告完全等於核定句型（*Below C6）', sConf.reportText === EXPECTED_REPORT, sConf.reportText);
  await click('exportBtn');
  const exp = await lastExport();
  const vC2 = exp.vertebrae.find(v => v.name === 'C2');
  check('C3 匯出 spineType === "C"、C2 boundaryType === "lower"、pixelSha256 等於塗黑前的雜湊',
    exp.spineType === 'C' && vC2 && vC2.boundaryType === 'lower' && exp.imageInfo.pixelSha256 === origHash,
    { spineType: exp.spineType, vC2, hash: exp.imageInfo.pixelSha256, origHash });

  // ---------- 補一節：T1（頸胸交界被擋住時醫師自己標）----------
  const banner = await evaluate(`document.getElementById('numberingBanner').textContent`);
  const hasT1Btn = await evaluate(`!!document.querySelector('#sidePanel [data-add-level="T1"]')`);
  check('C10a 側欄有「補這一節：T1」、橫幅有「模型判斷最下完整可見：C6」', hasT1Btn && banner.includes('模型判斷最下完整可見：C6'), { hasT1Btn, banner });
  const B = spec.body, t1Top = B.tops.at(-1) + B.heights.at(-1) + 40;   // C7 下方再隔 40 px
  const t1A = { x: B.xAnterior, y: t1Top }, t1P = { x: B.xPosterior, y: t1Top };
  await evaluate(`document.querySelector('#sidePanel [data-add-level="T1"]').click(); true`);
  await mouseClickImg(t1A);
  await mouseClickImg(t1P);
  const sT1 = await snap();
  const t1 = sT1.images[0].bodies.at(-1);
  // R12：T1 上終板可見 → C7 成為必要節，C7 下終板缺點 → 需人工；加節清除節數確認
  check('C10b 真實點兩下放好 T1 上終板：命名結尾為 T1、兩角在點擊處、needsManual 變成 [C7]、節數確認清除、新增結束',
    JSON.stringify(sT1.images[0].labels) === JSON.stringify([...C_LABELS, 'T1']) && near(t1.sup.a, t1A) && near(t1.sup.p, t1P)
    && JSON.stringify(sT1.images[0].needsManual) === '["C7"]' && sT1.images[0].confirmed === false && sT1.reportText === '' && sT1.adding === null,
    { labels: sT1.images[0].labels, sup: t1.sup, nm: sT1.images[0].needsManual, confirmed: sT1.images[0].confirmed, adding: sT1.adding });
  await click('confirmBtn');
  const sT1c = await snap();
  const noBelow = EXPECTED_REPORT.split('\n').filter(l => !l.startsWith('*Below')).join('\n');
  check('C10c 重新確認：報告沒有 *Below 行（其餘同 C2），未評估清單列出需人工補點 C7 與 C6/7、C7/T1',
    sT1c.reportText === noBelow && JSON.stringify(sT1c.unchecked) === JSON.stringify(['側照：需人工補點 C7', '側照：未評估的椎間節段 C6/7、C7/T1']),
    { r: sT1c.reportText, unchecked: sT1c.unchecked });
  const c7 = 5;
  await evaluate(`window.SpineAiApp.setCorner(0, ${c7}, 'inf', 'a', ${JSON.stringify({ x: B.xAnterior, y: B.tops[c7] + B.heights[c7] })});
    window.SpineAiApp.setCorner(0, ${c7}, 'inf', 'p', ${JSON.stringify({ x: B.xPosterior, y: B.tops[c7] + B.heights[c7] })}); true`);
  const sC7 = await snap();
  check('C10d 補齊 C7 下終板：needsManual 為 []、未評估清單為空、報告同 C2 但沒有 *Below 行',
    JSON.stringify(sC7.images[0].needsManual) === '[]' && sC7.unchecked.length === 0 && sC7.reportText === noBelow,
    { nm: sC7.images[0].needsManual, unchecked: sC7.unchecked, r: sC7.reportText });

  // ================= C11. final I1：第 2 階段拒絕的下段節 =================
  await open('');
  await inject(['rejectedLow']);
  await click('regionCervical');
  await setFile('fileNeutral', 0, 'cspine_rejected.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
  await click('startBtn');
  await waitDone(1);
  await click('confirmBtn');
  const sRej = await snap();
  await shot('cspine_boxes_manual');
  const redChips = await evaluate(`Array.from(document.querySelectorAll('#sidePanel .chip.manual')).map(e => e.textContent)`);
  check('C11a C6／C7 被拒絕：rejected [4,5]、needsManual 與紅框 [C6,C7]、清單有需人工補點、報告沒有 Unremarkable 與 *Below C5',
    JSON.stringify(sRej.images[0].rejected) === '[4,5]' && JSON.stringify(sRej.images[0].needsManual) === '["C6","C7"]'
    && JSON.stringify(redChips) === '["C6","C7"]' && sRej.unchecked.includes('側照：需人工補點 C6、C7')
    && sRej.reportText !== '' && !sRej.reportText.includes('Unremarkable bony structure.') && !sRej.reportText.includes('*Below C5'),
    { rejected: sRej.images[0].rejected, nm: sRej.images[0].needsManual, redChips, unchecked: sRej.unchecked, r: sRej.reportText });
  {
    const rv = spec.rejectedLow;
    const geo = await evaluate(`[4, 5].map(i => window.__H.corners(window.__variants[0], i))`);
    for (const [k, i] of [[0, 4], [1, 5]]) {
      const c = geo[k];
      await evaluate(`(() => { const A = window.SpineAiApp;
        A.setCorner(0, ${i}, 'sup', 'a', ${JSON.stringify(c.AS)}); A.setCorner(0, ${i}, 'sup', 'p', ${JSON.stringify(c.PS)});
        A.setCorner(0, ${i}, 'inf', 'a', ${JSON.stringify(c.AI)}); A.setCorner(0, ${i}, 'inf', 'p', ${JSON.stringify(c.PI)}); return true; })()`);
    }
    const sFix = await snap();
    const fixedReport = ['Unremarkable bony structure.', "*Below C7 couldn't be evaluated at lateral view.",
      'The atlantoaxial distance is within normal limit.', 'No widening of retropharyngeal and retrotracheal space.'].join('\n');
    check('C11b 醫師補齊 C6／C7 四角（rejected 仍在）：needsManual []、清單為空、報告為 Unremarkable＋*Below C7',
      rv.lowestVisibleLevel === 5 && JSON.stringify(sFix.images[0].needsManual) === '[]' && sFix.unchecked.length === 0 && sFix.reportText === fixedReport,
      { nm: sFix.images[0].needsManual, unchecked: sFix.unchecked, r: sFix.reportText });
  }

  // ================= C4–C5. 兩張頸椎 =================
  await open('');
  await inject(['flexion', 'extension']);
  await click('regionCervical');
  await click('modeDynamic');
  await setFile('fileFlexion', 0, 'cflex.png');
  await setFile('fileExtension', 1, 'cext.png');
  await poll(async () => { const s = await snap(); return s.images.length === 2 && s.images.every(i => i.imageInfo.pixelSha256); }, 20000, 'two images');
  await click('startBtn');
  await waitDone(2);
  await tab(0);
  await click('confirmBtn');
  await tab(1);
  await click('confirmBtn');
  const d2 = await snap();
  check('C4 兩張都確認後報告第一行為 Mild C4/5 hypermobility, angle change about 20 degree.，全文沒有 Unremarkable bony structure.',
    firstLine(d2.reportText) === 'Mild C4/5 hypermobility, angle change about 20 degree.' && !d2.reportText.includes('Unremarkable bony structure.'), d2.reportText);
  await typeReport('EDITED CERVICAL REPORT');
  const discardText = await evaluate('UiCore.REPORT_DISCARD_TEXT');
  const nDialogs = dialogs.length;
  await click('regionLumbar');   // CDP 自動按「確定」
  const sSwitch = await snap();
  const newDialogs = dialogs.slice(nDialogs);
  check('C5 手動改報告後換部位：對話框訊息等於 REPORT_DISCARD_TEXT；接受後文字清空、每張 idle、bodies 為 null',
    newDialogs.length === 1 && newDialogs[0].type === 'confirm' && newDialogs[0].message === discardText
    && sSwitch.region === 'L' && sSwitch.reportText === '' && sSwitch.images.length === 2
    && sSwitch.images.every(i => i.status === 'idle' && i.bodies === null),
    { newDialogs, region: sSwitch.region, r: sSwitch.reportText, imgs: sSwitch.images.map(i => [i.status, i.bodies]) });

  // ================= C6. 頸椎模式、模型自報腰椎 =================
  await open('');
  await inject(['wrongRegion']);
  await click('regionCervical');
  await setFile('fileNeutral', 0, 'cspine_wrong.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
  await click('startBtn');
  const sWrong = await waitFailed();
  const wCalls = await evaluate('window.__calls');
  check('C6 regionCheck lumbar → 部位不符訊息、只呼叫 1 次（沒有送第 2 階段）',
    sWrong.images[0].error && sWrong.images[0].error.userMessage === MSG_WRONG_REGION && wCalls.length === 1,
    { err: sWrong.images[0].error, calls: wCalls.map(c => c.meta) });

  // ================= C7＋C8. 腰椎模式、suggestedS1Index -1；執行中點頸椎 =================
  await open('');
  await inject(['lumbarNoS1'], 1500);
  await setFile('fileNeutral', 0, 'cspine_as_lumbar.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
  await click('startBtn');
  await poll(async () => (await snap()).running, 10000, 'running');
  await click('regionCervical');
  const sRun = await snap();
  const radios = await evaluate(`[document.getElementById('regionLumbar').checked, document.getElementById('regionCervical').checked]`);
  check('C8 執行中點「頸椎」：region 不變（仍為 L）、radio 改回腰椎、標題不變',
    sRun.running && sRun.region === 'L' && radios[0] === true && radios[1] === false && (await title()) === '腰椎側照 AI 標註與報告',
    { running: sRun.running, region: sRun.region, radios });
  const sNoS1 = await waitFailed();
  check('C7 腰椎模式＋suggestedS1Index -1 → 「找不到薦椎（S1）」全文', sNoS1.images[0].error && sNoS1.images[0].error.userMessage === MSG_NO_S1, sNoS1.images[0].error);

  // ================= C9. GPT-6.3 Astra（mock OpenAI）＋頸椎 =================
  const GPT = 'gpt-6.3-astra';
  await open('');
  await inject(['cervical']);
  await selModel(GPT);
  await click('regionCervical');
  await setFile('fileNeutral', 0, 'cspine_gpt.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'gpt image loaded');
  await click('startBtn');
  const gDone = await waitDone(1);
  const gCalls = await evaluate('window.__calls');
  const g1 = gCalls.find(c => c.meta.stage === 'stage1');
  await click('confirmBtn');
  const gConf = await snap();
  check('C9 GPT＋頸椎：兩階段走 OpenAI、stage 1 strict schema 含 suggestedC2Index、命名 C2..C7、報告與 C2 相同',
    gCalls.length === 2 && gCalls.every(c => c.meta.provider === 'openai' && c.model === GPT)
    && g1 && g1.strict === true && g1.schema.includes('suggestedC2Index')
    && JSON.stringify(gDone.images[0].labels) === JSON.stringify(C_LABELS) && gConf.reportText === EXPECTED_REPORT,
    { calls: gCalls.map(c => ({ meta: c.meta, model: c.model, strict: c.strict, c2: c.schema.includes('suggestedC2Index') })), labels: gDone.images[0].labels, r: gConf.reportText });

  // ================= C12. 醫師標示「下終板看不到」（模型說 C7 完整可見，但 C7 下終板被擋住）=================
  await open('');
  await inject(['claimC7']);
  await click('regionCervical');
  await setFile('fileNeutral', 0, 'cspine_claim_c7.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'claim image loaded');
  await click('startBtn');
  await waitDone(1);
  await click('confirmBtn');
  const HIDE_SEL = '#sidePanel [data-hide-level="C7"]', UNHIDE_SEL = '#sidePanel [data-unhide]';
  const redChipsNow = () => evaluate(`Array.from(document.querySelectorAll('#sidePanel .chip.manual')).map(e => e.textContent)`);
  const textOf = sel => evaluate(`(document.querySelector(${JSON.stringify(sel)}) || {}).textContent || null`);
  // 真實滑鼠點側欄按鈕：元素中心 → CDP Input.dispatchMouseEvent
  const mouseClickEl = async sel => {
    const r = await evaluate(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e || e.disabled) return null;
      e.scrollIntoView({ block: 'center' }); const b = e.getBoundingClientRect();
      return { x: b.left + b.width / 2, y: b.top + b.height / 2, vw: innerWidth, vh: innerHeight }; })()`);
    if (!r || !(r.x >= 0 && r.y >= 0 && r.x < r.vw && r.y < r.vh)) throw Object.assign(new Error('按鈕不存在或在視窗外 ' + sel + ' ' + JSON.stringify(r)), { fatal: true });
    await mouse('mouseMoved', r.x, r.y, 0);
    await mouse('mousePressed', r.x, r.y, 1);
    await mouse('mouseReleased', r.x, r.y, 0);
  };
  const sCl = await snap();
  const chipsCl = await redChipsNow();
  const hideText = await textOf(HIDE_SEL);
  check('C12a 模型說 C7 完整可見、C7 下終板 null：needsManual 與紅框 [C7]、報告有 *Below C7 沒有 *Below C6、清單列出 C7 與 C6/7、有「下終板看不到」按鈕',
    JSON.stringify(sCl.images[0].needsManual) === '["C7"]' && JSON.stringify(chipsCl) === '["C7"]' && sCl.images[0].hiddenFrom === null
    && sCl.reportText.includes("*Below C7 couldn't be evaluated at lateral view.") && !sCl.reportText.includes('*Below C6')
    && !sCl.reportText.includes('Unremarkable bony structure.')
    && JSON.stringify(sCl.unchecked) === JSON.stringify(['側照：需人工補點 C7', '側照：未評估的椎間節段 C6/7'])
    && hideText === '下終板看不到（被肩膀擋住）',
    { nm: sCl.images[0].needsManual, chipsCl, hiddenFrom: sCl.images[0].hiddenFrom, r: sCl.reportText, unchecked: sCl.unchecked, hideText });
  await mouseClickEl(HIDE_SEL);
  const sHid = await snap();
  const hidLine = await evaluate(`document.getElementById('sidePanel').textContent`);
  check('C12b 真實點「下終板看不到」：hiddenFrom 5、needsManual 與紅框 []、節數確認清除、顯示「已標示 C7 以下看不到。」與取消鈕、C7 按鈕消失',
    sHid.images[0].hiddenFrom === 5 && JSON.stringify(sHid.images[0].needsManual) === '[]' && JSON.stringify(await redChipsNow()) === '[]'
    && sHid.images[0].confirmed === false && sHid.reportText === '' && hidLine.includes('已標示 C7 以下看不到。')
    && (await textOf(UNHIDE_SEL)) === '取消（重新要求補點）' && (await textOf(HIDE_SEL)) === null,
    { hiddenFrom: sHid.images[0].hiddenFrom, nm: sHid.images[0].needsManual, confirmed: sHid.images[0].confirmed, r: sHid.reportText });
  await click('confirmBtn');
  const sHidC = await snap();
  check('C12c 重新確認：報告完全等於 C2 核定句型（*Below C6）、未評估清單為空',
    sHidC.reportText === EXPECTED_REPORT && sHidC.unchecked.length === 0, { r: sHidC.reportText, unchecked: sHidC.unchecked });
  // 標示的 C7 之後被補齊：那行加註「此節角點已補齊，標示目前不影響報告」；刪掉後註記消失
  const STALE = '（此節角點已補齊，標示目前不影響報告）';
  const c7i = 5, c7Bot = spec.body.tops[c7i] + spec.body.heights[c7i];
  await evaluate(`window.SpineAiApp.setCorner(0, ${c7i}, 'inf', 'a', ${JSON.stringify({ x: spec.body.xAnterior, y: c7Bot })});
    window.SpineAiApp.setCorner(0, ${c7i}, 'inf', 'p', ${JSON.stringify({ x: spec.body.xPosterior, y: c7Bot })}); true`);
  const staleOn = await evaluate(`document.getElementById('sidePanel').textContent`);
  await evaluate(`window.SpineAiApp.setCorner(0, ${c7i}, 'inf', 'a', null); window.SpineAiApp.setCorner(0, ${c7i}, 'inf', 'p', null); true`);
  const staleOff = await evaluate(`document.getElementById('sidePanel').textContent`);
  const sStale = await snap();
  check('C12g 標示的 C7 補齊下終板：「已標示 C7 以下看不到。」後加註已補齊；刪除角點後註記消失、報告回到 C2',
    staleOn.includes('已標示 C7 以下看不到。' + STALE) && staleOff.includes('已標示 C7 以下看不到。') && !staleOff.includes(STALE)
    && sStale.reportText === EXPECTED_REPORT, { staleOn: staleOn.slice(0, 300), staleOff: staleOff.slice(0, 300), r: sStale.reportText });
  await mouseClickEl(UNHIDE_SEL);
  const sUn = await snap();
  check('C12d 真實點「取消（重新要求補點）」：hiddenFrom null、needsManual 與紅框回到 [C7]、按鈕重新出現、節數確認清除',
    sUn.images[0].hiddenFrom === null && JSON.stringify(sUn.images[0].needsManual) === '["C7"]' && JSON.stringify(await redChipsNow()) === '["C7"]'
    && (await textOf(HIDE_SEL)) === '下終板看不到（被肩膀擋住）' && (await textOf(UNHIDE_SEL)) === null && sUn.images[0].confirmed === false,
    { hiddenFrom: sUn.images[0].hiddenFrom, nm: sUn.images[0].needsManual, confirmed: sUn.images[0].confirmed });
  await click('confirmBtn');
  const sUnC = await snap();
  check('C12e 取消後再確認：報告回到 *Below C7、清單又列出 C7', sUnC.reportText.includes('*Below C7') && sUnC.unchecked.includes('側照：需人工補點 C7'),
    { r: sUnC.reportText, unchecked: sUnC.unchecked });
  // 重跑：hiddenFrom 不得殘留到新的椎體上
  await mouseClickEl(HIDE_SEL);
  const hidBeforeRerun = (await snap()).images[0].hiddenFrom;
  await click('startBtn');
  const sRe = await waitDone(1);
  check('C12f 標示後重跑：hiddenFrom 回到 null、C7 再度紅框', hidBeforeRerun === 5 && sRe.images[0].hiddenFrom === null
    && JSON.stringify(sRe.images[0].needsManual) === '["C7"]', { hidBeforeRerun, hiddenFrom: sRe.images[0].hiddenFrom, nm: sRe.images[0].needsManual });

  // ================= P1–P3. 滑脫新規則（頸椎單張）=================
  // 乾淨底圖：rejectedLow 去掉 outOfCrop（C2 下終板前開 15° 曲度正常、定性全正常、最下可見 C6）
  const runSlip = async (over, fname) => {
    await open('');
    await inject(['rejectedLow']);
    await evaluate(`window.__variants[0] = { ...window.__variants[0], outOfCrop: [], lowestVisibleLevel: 4, ...${JSON.stringify(over)} }; true`);
    await click('regionCervical');
    await setFile('fileNeutral', 0, fname);
    await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
    await click('startBtn');
    await waitDone(1);
    await click('confirmBtn');
    return snap();
  };
  const PO_LINE = '側照：C3/4 後緣後錯位 12%，前緣未同向錯位，未寫入報告';
  const sP3 = await runSlip({}, 'cspine_slip_clean.png');
  check('P3 對照：角點乾淨 → needsManual 為空、報告有 Unremarkable bony structure.、沒有 listhesis 句、清單沒有 posterior-only 句',
    sP3.images[0].needsManual.length === 0 && sP3.reportText.includes('Unremarkable bony structure.')
    && !/listhesis/.test(sP3.reportText) && !sP3.unchecked.some(l => l.includes('後緣')),
    { nm: sP3.images[0].needsManual, r: sP3.reportText, unchecked: sP3.unchecked });
  const sP1 = await runSlip({ widenInfPost: { 1: 16.8 } }, 'cspine_slip_posterior_only.png');
  check('P1 後緣 −12%、前緣 0（上終板較寬）→ 沒有 listhesis 句、沒有 Unremarkable、清單有完整 posterior-only 句',
    !/listhesis/.test(sP1.reportText) && !sP1.reportText.includes('Unremarkable bony structure.') && sP1.reportText !== ''
    && sP1.unchecked.includes(PO_LINE),
    { r: sP1.reportText, unchecked: sP1.unchecked });
  const sP2 = await runSlip({ shiftUpTo: { upTo: 1, dx: 16.8 } }, 'cspine_slip_translate.png');
  check('P2 整體平移（後緣與前緣都 −12%）→ 報告有 Mild retrolisthesis of C3/4.、清單沒有「後緣後錯位」句',
    sP2.reportText.split('\n').includes('Mild retrolisthesis of C3/4.') && !sP2.unchecked.some(l => l.includes('後緣')),
    { r: sP2.reportText, unchecked: sP2.unchecked });

  check('Z1 全程 console 沒有 error、warning 或例外', consoleProblems.length === 0, consoleProblems);

  Object.assign(extra, { dialogs, consoleProblems });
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
