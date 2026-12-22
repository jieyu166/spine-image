// AI 報告頁端到端 smoke：真實 Chrome（CDP）、file:// 開 spine-ai-report.html，mock Claude（不連網、不需 API Key）。
//
//   A. 單張：合成影像（灰底＋9 個白色梯形椎體＋燒入文字）→ 開始標註 → 確認節數 → 報告第一行 L-S Spine (Lat.):
//      → 把 mock 標成 S1 的第 7 節改名為 L5（點位不動、名稱下移、第 8 節成為 S1、報告重新產生且不同）
//      → 拖動角點後報告更新 → 匯出 v2.3 JSON（版本、無中點、像素雜湊＝塗黑前、method 含模型）
//      → 同時檢查實際送出的影像：燒入文字區在全景／錨點中已塗黑。
//      → 一節缺角點時複製鈕旁列出未評估節段、閘門不為綠色（I4）；換影像時手動修改的報告要詢問（確定清除／取消保留但不能複製，C1）；
//      連點開始鈕只送出一次（I1）。
//   B. 兩張：flexion＋extension，一節角度差 ≥ 12° → hypermobility；兩張都確認後才有報告，第一行 L-S Spine (Flex.+Ext.):
//   G. GPT-6.3 Astra（mock OpenAI Responses API）：選 GPT 才顯示 OpenAI key 欄；請求形狀（input_image original、strict、high、store:true）；
//      送出影像的遮罩區仍為黑色；完整跑完並產生報告；匯出 servedModels 為 gpt-6.3-astra；帶日期的 id 不顯示備援；Connection error 的訊息。
//   L-slip. 2026-12-21 腰椎滑脫門檻 ≥ 8%（沿終板角平分線的位移 ÷ 下節上終板寬；這裡終板平行，角平分線＝水平，W = 470−330 = 140 px）：
//      L-slip1 第 0–3 節整體往前移 8.4 px → L3/4 位移 8.4/140 = 6%（舊規則 >5% 會報）→ 報告沒有 spondylolisthesis／retrolisthesis 句；
//      L-slip2 往前移 14 px → 14/140 = 10% → 報告有 Grade 1 spondylolisthesis of L3 on L4.
//
// 用法：node tests/chrome_ai_report_smoke.mjs <chrome.exe> <work-dir>      （CDP_PORT 可指定埠，預設 9242）
// 結果寫到 <work-dir>/ai_report_smoke_result.json。
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

const [chromePath, workDir] = process.argv.slice(2);
if (!chromePath || !workDir) throw new Error('Usage: node chrome_ai_report_smoke.mjs <chrome.exe> <work-dir>');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const spec = JSON.parse(fs.readFileSync(path.join(root, 'tests', 'fixtures', 'ai_report_mock.json'), 'utf8'));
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
  // 一節椎體的四角；tiltBody 的上終板繞中點傾斜 tiltDeg
  function corners(v, i) {
    const t = B.top0 + B.pitch * i, h = B.height;
    const c = { AS: { x: B.xAnterior, y: t }, PS: { x: B.xPosterior, y: t },
                AI: { x: B.xAnterior, y: t + h }, PI: { x: B.xPosterior, y: t + h } };
    if (v.tiltBody === i) {
      const dy = ((B.xPosterior - B.xAnterior) / 2) * Math.tan(v.tiltDeg * Math.PI / 180);
      c.AS.y = t + dy; c.PS.y = t - dy;
    }
    // 滑脫測試用：shiftUpTo＝{ upTo, dx }，第 0..upTo 節整體平移 dx（x 減小＝往前），只在 upTo／upTo+1 之間造成錯位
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
    for (let i = 0; i < v.bodyCount; i++) {
      const k = corners(v, i);
      g.beginPath();
      g.moveTo(k.AS.x, k.AS.y); g.lineTo(k.PS.x, k.PS.y); g.lineTo(k.PI.x, k.PI.y); g.lineTo(k.AI.x, k.AI.y);
      g.closePath(); g.fill();
    }
    g.fillStyle = 'rgb(255,255,255)';   // 燒入「文字」
    for (const t of S.textBlocks) g.fillRect(t.x, t.y, t.w, t.h);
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
  // 影像區塊 → 區域內「灰階且非 0」像素數（格線是彩色，黑底標籤方塊是 0，所以塗黑區應為 0）
  async function grayNonZero(block, region) {
    const bin = atob(block.source.data), u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    const bmp = await createImageBitmap(new Blob([u], { type: 'image/png' }));
    const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
    const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(bmp, 0, 0);
    const [x0, y0, x1, y1] = region.map(Math.round);
    const w = Math.max(1, Math.min(c.width, x1) - x0), h = Math.max(1, Math.min(c.height, y1) - y0);
    const d = g.getImageData(x0, y0, w, h).data;
    let gray = 0, white = 0, total = w * h;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i] === d[i + 1] && d[i + 1] === d[i + 2] && d[i] > 0) gray++;
      if (Math.min(d[i], d[i + 1], d[i + 2]) > 200) white++;
    }
    return { width: bmp.width, height: bmp.height, gray, white, total };
  }
  return { corners, bbox, makeFile, pixelHash, grayNonZero };
}

// 注入：mock Claude，記錄每次請求與影像像素檢查
function installMock(S, variantsKey, servedSuffix) {
  const H = pageHelpers(S);
  const variants = variantsKey.map(k => ({ ...S[k] }));
  window.__H = H;
  window.__variants = variants;
  window.__calls = [];
  window.__pixel = [];
  window.__pixel2 = [];
  // 依 provider 回應：Anthropic Message，或 OpenAI Response（不帶 output_text 便利屬性，走頁面的退回解析）
  const msg = (req, obj, meta) => (meta.provider === 'openai'
    ? { id: 'resp_mock', object: 'response', status: 'completed', model: req.model + (servedSuffix || ''),
      output: [{ type: 'reasoning', summary: [] }, { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: JSON.stringify(obj) }] }],
      usage: { input_tokens: 1000, output_tokens: 500, output_tokens_details: { reasoning_tokens: 200 } } }
    : { content: [{ type: 'text', text: JSON.stringify(obj) }], stop_reason: 'end_turn',
      usage: { input_tokens: 1000, output_tokens: 500 }, model: req.model + (servedSuffix || '') });
  // OpenAI 請求（input／input_image 的 data URL）換成與 Anthropic 相同的區塊形狀，後面的像素檢查共用
  const blocksOf = req => (req.input
    ? req.input[0].content.map(b => (b.type === 'input_image'
      ? { type: 'image', detail: b.detail, source: { type: 'base64', data: b.image_url.slice(b.image_url.indexOf(',') + 1) } }
      : b.type === 'input_text' ? { type: 'text', text: b.text } : b))
    : req.messages[0].content);
  window.__SPINE_AI_MOCK__ = {
    async respond(req, meta) {
      const v = variants[meta.imageIndex];
      const content = blocksOf(req);
      const imgs = content.filter(b => b.type === 'image');
      window.__calls.push({ stage: meta.stage, imageIndex: meta.imageIndex, role: meta.role, model: req.model, provider: meta.provider,
        max_tokens: req.input ? req.max_output_tokens : req.max_tokens, blocks: content.map(b => b.type), nImages: imgs.length,
        details: imgs.map(b => b.detail || null), store: req.store, effort: req.input ? req.reasoning?.effort : req.output_config?.effort,
        strict: req.text?.format?.strict ?? null, strictRequiredOk: req.text ? JSON.stringify(req.text.format.schema.required) === JSON.stringify(Object.keys(req.text.format.schema.properties)) : null,
        hasInstructions: typeof req.instructions === 'string' && req.instructions.length > 0,
        extraKeys: Object.keys(req).filter(k => ['temperature', 'betas', 'fallbacks', 'output_config', 'messages'].includes(k) && req.input) });
      const bodies = [];
      for (let i = 0; i < v.bodyCount; i++) bodies.push({ i, c: H.corners(v, i) });
      if (meta.stage === 'stage1') {
        // 實際送出的影像：燒入文字區必須已塗黑（全景、兩張錨點都檢查）
        const W = S.image.width, Hh = S.image.height;
        const tops = S.textBlocks.filter(t => t.y < Hh / 2), bots = S.textBlocks.filter(t => t.y >= Hh / 2);
        const rect = (b, s, y0) => [b.x * s, (b.y - y0) * s, (b.x + b.w) * s, (b.y - y0 + b.h) * s];
        const probe = i => H.grayNonZero(imgs[i], [0, 0, 1, 1]);
        const [pan, lumbo, thor] = [await probe(0), await probe(1), await probe(2)];
        const sc = pan.width / W, sc1 = lumbo.width / W, sc2 = thor.width / W;
        const lumboY0 = Math.floor(0.55 * Hh);
        const sum = async (i, blocks, s, y0) => {
          let gray = 0, total = 0;
          for (const t of blocks) { const r = await H.grayNonZero(imgs[i], rect(t, s, y0)); gray += r.gray; total += r.total; }
          return { gray, total };
        };
        window.__pixel.push({
          imageIndex: meta.imageIndex,
          sizes: [pan, lumbo, thor].map(p => [p.width, p.height]),
          panoramaTop: await sum(0, tops, sc, 0),
          panoramaBottom: await sum(0, bots, sc, 0),
          lumbosacralBottom: await sum(1, bots, sc1, lumboY0),
          thoracolumbarTop: await sum(2, tops, sc2, 0),
          // 對照：未遮罩區域（椎體所在）必須還有內容
          panoramaBodies: await H.grayNonZero(imgs[0], [330 * sc, 300 * sc, 470 * sc, 450 * sc]),
        });
        const hw = v.hardwareBodyIndices && v.hardwareBodyIndices.length
          ? [{ description: 'interbody cage', bodyIndices: v.hardwareBodyIndices }] : [];
        return msg(req, {
          bodies: bodies.map(b => ({ index: b.i, bbox: H.bbox(b.c), discBelow: 'normal', ribAttached: 'no', shapeNote: 'mock' })),
          suggestedS1Index: v.suggestedS1Index, numberingConfidence: 'high',
          numberingEvidence: 'mock evidence', alternativeHypothesis: 'mock alt: 第 7 節其實是 L5',
          anteriorDirection: 'left',
          qualitative: { spondylosis: true, facetArthrosis: 'none', baastrup: false, boneDensity: 'normal',
            degenerativeEndplateChange: false, hardware: hw, vertebroplastyBodyIndices: [], aorticCalcification: false,
            otherIncidental: [] },
        }, meta);
      }
      // 第 2 階段：每張 crop 與燒入文字區的交集（原圖座標）換算到 crop 像素，必須已塗黑
      {
        const checks = [];
        for (let k = 0; k < content.length; k++) {
          if (content[k].type !== 'image' || content[k - 1]?.type !== 'text') continue;
          const m = /Crop (\S+):.*x (\d+)-(\d+), y (\d+)-(\d+)\./.exec(content[k - 1].text);
          if (!m) continue;
          const [x0, x1, y0, y1] = [m[2], m[3], m[4], m[5]].map(Number);
          for (const [bi, t] of S.textBlocks.entries()) {
            const ix0 = Math.max(t.x, x0), ix1 = Math.min(t.x + t.w, x1), iy0 = Math.max(t.y, y0), iy1 = Math.min(t.y + t.h, y1);
            if (ix1 <= ix0 || iy1 <= iy0) continue;
            const probe = await H.grayNonZero(content[k], [0, 0, 1, 1]);
            const sx = probe.width / (x1 - x0), sy = probe.height / (y1 - y0);
            const r = await H.grayNonZero(content[k], [(ix0 - x0) * sx, (iy0 - y0) * sy, (ix1 - x0) * sx, (iy1 - y0) * sy]);
            checks.push({ imageIndex: meta.imageIndex, crop: m[1], block: bi, overlapImgPx: [ix1 - ix0, iy1 - iy0], gray: r.gray, total: r.total });
          }
        }
        window.__pixel2.push(...checks);
      }
      const last = v.bodyCount - 1;
      return msg(req, { bodies: bodies.map(b => ({ index: b.i,
        superior: { anterior: { ...b.c.AS }, posterior: { ...b.c.PS } },
        inferior: b.i === last ? { anterior: null, posterior: null } : { anterior: { ...b.c.AI }, posterior: { ...b.c.PI } },
        uncertain: [] })) }, meta);
    },
  };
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

const outPath = path.join(workDir, 'ai_report_smoke_result.json');
const extra = {};
const writeResults = status => {
  try {
    fs.writeFileSync(outPath, JSON.stringify({ status, passed: results.filter(r => r.ok).length, total: results.length, results, ...extra }, null, 2));
  } catch { /* 忽略 */ }
};
const WATCHDOG_MS = Number(process.env.SMOKE_WATCHDOG_MS || 180000);
const CALL_TIMEOUT_MS = 30000;

const chrome = spawn(chromePath, ['--headless=new', `--remote-debugging-port=${cdpPort}`, '--window-size=1400,1000',
  `--user-data-dir=${path.join(workDir, 'chrome-profile-ai-report-smoke')}`, 'about:blank'], { stdio: 'ignore', windowsHide: true });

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
  const waitDone = async n => poll(async () => {
    const s = await snap();
    if (s.globalError) throw Object.assign(new Error('頁面錯誤：' + JSON.stringify(s.globalError)), { fatal: true });
    const bad = s.images.find(i => i.status === 'failed');
    if (bad) throw Object.assign(new Error('標註失敗：' + JSON.stringify(bad.error)), { fatal: true });
    return !s.running && s.images.length === n && s.images.every(i => i.status === 'done') ? s : null;
  }, 60000, 'annotation done');
  const setFile = (inputId, varIdx, name) => evaluate(`(async () => {
    const f = await window.__H.makeFile(window.__variants[${varIdx}], ${JSON.stringify(name)});
    window.__origHash = window.__origHash || {}; window.__origHash[${varIdx}] = await window.__H.pixelHash(f);
    const dt = new DataTransfer(); dt.items.add(f);
    const el = document.getElementById(${JSON.stringify(inputId)}); el.files = dt.files;
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return true; })()`);
  const click = id => evaluate(`(() => { const e = document.getElementById(${JSON.stringify(id)}); if (!e || e.disabled) throw new Error('button ${id} missing/disabled'); e.click(); return true; })()`);
  const clipPoint = p => p && { x: p.x, y: p.y };
  const bodyPts = b => JSON.stringify({ sup: b.sup, inf: b.inf });

  const inject = (keys, suffix = '') => evaluate(`${pageHelpers.toString()}\n${installMock.toString()}\ninstallMock(${JSON.stringify(spec)}, ${JSON.stringify(keys)}, ${JSON.stringify(suffix)});`);
  // 真實滑鼠：影像座標 → canvas 的 CSS 座標（getBoundingClientRect＋頁面的 pan／zoom）→ CDP Input.dispatchMouseEvent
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
  const mouseDragImg = async (from, to) => {
    const { pts } = await toScreen([from, to]);
    const [a, b] = pts;
    await mouse('mouseMoved', a.x, a.y, 0);
    await mouse('mousePressed', a.x, a.y, 1);
    for (let k = 1; k <= 5; k++) await mouse('mouseMoved', a.x + (b.x - a.x) * k / 5, a.y + (b.y - a.y) * k / 5, 1);
    await mouse('mouseReleased', b.x, b.y, 0);
  };
  const firstLine = t => String(t || '').split('\n')[0].trim();
  const lastExport = async () => JSON.parse(await evaluate(`window.__exports.at(-1).blob.text()`));
  const B = spec.body;
  const pt = (i, which) => ({ x: which.endsWith('A') ? B.xAnterior : B.xPosterior,
    y: B.top0 + B.pitch * i + (which.startsWith('I') ? B.height : 0) });

  // ================= A. 單張 =================
  await open('');
  await inject(['single']);
  await setFile('fileNeutral', 0, 'case_synth.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
  const origHash = await evaluate('window.__origHash[0]');
  const s0 = await snap();
  check('A1 載入後 imageInfo.pixelSha256 等於塗黑前原檔的雜湊', s0.images[0].imageInfo.pixelSha256 === origHash, { page: s0.images[0].imageInfo.pixelSha256, origHash });
  check('A2 預設遮罩已帶入（2 塊）', s0.images[0].masks.length === 2, s0.images[0].masks);
  await click('startBtn');
  const sDone = await waitDone(1);
  const calls = await evaluate('window.__calls');
  check('A3 兩階段各呼叫一次，模型為預設 claude-opus-5-6',
    calls.length === 2 && calls[0].stage === 'stage1' && calls[1].stage === 'stage2' && calls.every(c => c.model === 'claude-opus-5-6'), calls);
  check('A4 max_tokens：第 1 階段 32000、第 2 階段 16000', calls[0].max_tokens === 32000 && calls[1].max_tokens === 16000, calls);
  check('A5 第 1 階段請求為 3 張影像在前、文字在後', JSON.stringify(calls[0].blocks) === JSON.stringify(['image', 'image', 'image', 'text']), calls[0].blocks);
  check('A6 第 2 階段 9 張 crop 影像（1 個頂端＋8 個接面）', calls[1].nImages === 9, calls[1]);
  const px = (await evaluate('window.__pixel'))[0];
  check('A7 全景左上燒入文字區已塗黑（無非 0 灰階像素）', px.panoramaTop.gray === 0 && px.panoramaTop.total > 100, px.panoramaTop);
  check('A8 全景左下燒入文字區已塗黑', px.panoramaBottom.gray === 0 && px.panoramaBottom.total > 100, px.panoramaBottom);
  check('A9 腰薦錨點左下燒入文字區已塗黑', px.lumbosacralBottom.gray === 0 && px.lumbosacralBottom.total > 100, px.lumbosacralBottom);
  check('A10 胸腰錨點左上燒入文字區已塗黑', px.thoracolumbarTop.gray === 0 && px.thoracolumbarTop.total > 100, px.thoracolumbarTop);
  check('A11 對照：未遮罩的椎體區域仍有灰階內容', px.panoramaBodies.gray > 0, px.panoramaBodies);
  check('A12 未確認節數前報告為空、複製與匯出停用', sDone.reportText === '' && !sDone.copyEnabled && !sDone.exportEnabled, { r: sDone.reportText, c: sDone.copyEnabled, e: sDone.exportEnabled });
  check('A13 初始命名：第 7 節（index 6）被 mock 標成 S1',
    JSON.stringify(sDone.images[0].labels) === JSON.stringify(['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1', 'S2', null]), sDone.images[0].labels);
  const maskConfirm = d => d.type === 'confirm' && d.message.includes('遮罩未完整覆蓋');
  check('A14 沒有出現遮罩覆蓋確認對話框', !dialogs.some(maskConfirm), dialogs);

  const px2 = await evaluate('window.__pixel2');
  const topHit = px2.filter(c => c.block === 1), botHit = px2.filter(c => c.block === 3);
  check('A14b 第 2 階段 crop 與燒入文字區有實際重疊（頂端與底端都有，檢查才有意義）', topHit.length > 0 && botHit.length > 0 && px2.every(c => c.total > 0), px2);
  check('A14c 第 2 階段所有重疊區域的燒入文字已塗黑（無非 0 灰階像素）', px2.length > 0 && px2.every(c => c.gray === 0), px2.filter(c => c.gray !== 0));
  await click('confirmBtn');
  const sConf = await snap();
  const reportBefore = sConf.reportText;
  check('A15 按「節數已確認」後報告第一行為 L-S Spine (Lat.):', firstLine(reportBefore) === 'L-S Spine (Lat.):', reportBefore);
  check('A16 確認後複製與匯出啟用', sConf.copyEnabled && sConf.exportEnabled, sConf);
  check('A17 改名前報告含 hardware 行 L4-L5（依 mock 的 S1 位置）', reportBefore.includes('Status post L4-L5 interbody cage.'), reportBefore);

  // 醫師把第 7 節改名為 L5
  const bodiesBefore = sConf.images[0].bodies.map(bodyPts);
  await mouseClickImg({ x: (B.xAnterior + B.xPosterior) / 2, y: B.top0 + B.pitch * 6 + B.height / 2 });
  const sSel = await snap();
  const selText = await evaluate(`[...document.querySelectorAll('#sidePanel h3, h3')].map(h => h.textContent).join('|')`);
  check('A17b 真實點擊 canvas 選到第 7 節（index 6）', sSel.images[0].selected === 6 && /由上數第 7 節/.test(selText), { selected: sSel.images[0].selected, selText });
  await evaluate(`(() => { const s = document.getElementById('labelSelect'); s.value = 'L5'; return s.value; })()`);
  await click('applyLabelBtn');
  const sRel = await snap();
  const im = sRel.images[0];
  check('A18 改名後所有點座標完全不變', JSON.stringify(im.bodies.map(bodyPts)) === JSON.stringify(bodiesBefore), 'bodies changed');
  check('A19 改名後名稱整體下移一節：index 6=L5、7=S1、8=S2',
    JSON.stringify(im.labels) === JSON.stringify(['T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1', 'S2']), im.labels);
  const s1b = im.bodies[7];
  check('A20 第 8 節（index 7）成為 S1 且上終板兩個角點齊全且為原座標',
    JSON.stringify(s1b.sup.a) === JSON.stringify(pt(7, 'SA')) && JSON.stringify(s1b.sup.p) === JSON.stringify(pt(7, 'SP')), s1b.sup);
  check('A21 改名後 needsManual 為空', im.needsManual.length === 0, im.needsManual);
  check('A22 改名清除節數確認，報告與匯出關閉', im.confirmed === false && sRel.reportText === '' && !sRel.exportEnabled, { c: im.confirmed, r: sRel.reportText });
  await click('confirmBtn');
  const sRe = await snap();
  check('A23 重新確認後報告重新產生且內容改變，hardware 行移到 L3-L4',
    sRe.reportText !== reportBefore && firstLine(sRe.reportText) === 'L-S Spine (Lat.):' && sRe.reportText.includes('Status post L3-L4 interbody cage.'), sRe.reportText);

  // 真實拖曳：L2 下終板前角（index 3 的 inf.a）往上拖 60 影像像素 → 角點移動、報告更新
  const dragFrom = pt(3, 'IA'), dragDelta = { x: 0, y: -60 };
  await mouseDragImg(dragFrom, { x: dragFrom.x + dragDelta.x, y: dragFrom.y + dragDelta.y });
  const sMouse = await snap();
  const moved = sMouse.images[0].bodies[3].inf.a;
  check('A23b 真實拖曳後角點約移動拖曳量（容差 3 影像像素）',
    Math.abs(moved.x - (dragFrom.x + dragDelta.x)) <= 3 && Math.abs(moved.y - (dragFrom.y + dragDelta.y)) <= 3, { moved, expected: { x: dragFrom.x, y: dragFrom.y - 60 } });
  check('A23c 拖曳後報告已更新（出現 L2 compression fracture）', sMouse.reportText !== sRe.reportText && /L2 compression fracture/.test(sMouse.reportText), sMouse.reportText);
  check('A23d 其他角點沒被動到', JSON.stringify(sMouse.images[0].bodies.filter((_, i) => i !== 3).map(bodyPts)) === JSON.stringify(sRe.images[0].bodies.filter((_, i) => i !== 3).map(bodyPts)), 'others changed');
  // 精確值檢查：setCorner（L3 上終板前角往下 60 px）→ 報告再更新
  const dragged = { x: B.xAnterior, y: B.top0 + B.pitch * 4 + 60 };
  await evaluate(`window.SpineAiApp.setCorner(0, 4, 'sup', 'a', ${JSON.stringify(dragged)}); true`);
  const sDrag = await snap();
  check('A24 拖動角點後報告自動更新並出現 L3 compression fracture',
    sDrag.reportText !== sMouse.reportText && /L3 compression fracture/.test(sDrag.reportText), sDrag.reportText);
  check('A25 拖動角點不取消節數確認', sDrag.images[0].confirmed === true && sDrag.exportEnabled, sDrag.images[0].confirmed);
  check('A25b 所有節段都評估到：報告閘門為綠色、未評估清單隱藏',
    /\bok\b/.test(sDrag.reportGateClass) && sDrag.unchecked.length === 0 && !sDrag.uncheckedVisible, { gate: sDrag.reportGateClass, unchecked: sDrag.unchecked });

  // 匯出 v2.3
  await click('exportBtn');
  const exp = await lastExport();
  const names = (await evaluate('window.__exports.map(e => e.name)'));
  check('A26 匯出檔名為 <主檔名>.json', names.length === 1 && names[0] === 'case_synth.json', names);
  check('A27 匯出 version === "2.3"', exp.version === '2.3', exp.version);
  check('A28 所有椎體 hasMiddlePoints === false', exp.vertebrae.length > 0 && exp.vertebrae.every(v => v.hasMiddlePoints === false), exp.vertebrae.map(v => v.hasMiddlePoints));
  check('A29 匯出椎體為 T12、L1–L5、S1', JSON.stringify(exp.vertebrae.map(v => v.name)) === JSON.stringify(['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']), exp.vertebrae.map(v => v.name));
  check('A30 imageInfo.pixelSha256 等於塗黑前的雜湊', exp.imageInfo.pixelSha256 === origHash && exp.imageInfo.pixelHashMethod === 'r-channel-v1', exp.imageInfo);
  check('A31 annotationReview.method 含要求的模型、servedModels 為實際回應、physicianReviewed 為 true',
    exp.annotationReview.method.includes('claude-opus-5-6') && JSON.stringify(exp.annotationReview.servedModels) === JSON.stringify(['claude-opus-5-6']) && exp.annotationReview.physicianReviewed === true && !!exp.annotationReview.reviewedAt, exp.annotationReview);
  const vS1 = exp.vertebrae.find(v => v.name === 'S1'), vL3 = exp.vertebrae.find(v => v.name === 'L3');
  check('A32 匯出的 S1 上終板為原座標、L3 上終板前角為拖動後座標',
    JSON.stringify(vS1.points.anteriorSuperior) === JSON.stringify(pt(7, 'SA')) && JSON.stringify(vS1.points.posteriorSuperior) === JSON.stringify(pt(7, 'SP'))
    && JSON.stringify(vL3.points.anteriorSuperior) === JSON.stringify(dragged), { vS1: vS1.points, vL3: vL3.points });
  check('A33 匯出 JSON 不含影像資料（無 base64）', !JSON.stringify(exp).includes('iVBOR'), 'png in export');

  // ---------- I4：需人工的節段要列在複製鈕旁，閘門不得為綠色 ----------
  await evaluate(`window.SpineAiApp.setCorner(0, 5, 'inf', 'p', null); true`);   // index 5 = L4
  const sGap = await snap();
  check('A34 L4 缺角點：複製鈕旁清單列出 L4，閘門不是綠色',
    sGap.uncheckedVisible && /需人工補點 L4/.test(sGap.uncheckedText) && /未評估的椎體 L4/.test(sGap.uncheckedText)
    && !/\bok\b/.test(sGap.reportGateClass) && /warn/.test(sGap.reportGateClass), { gate: sGap.reportGateClass, text: sGap.uncheckedText });
  check('A35 R19：L4 未評估時報告沒有 No definite compression fracture', !sGap.reportText.includes('No definite compression fracture.'), sGap.reportText);
  await evaluate(`window.SpineAiApp.setCorner(0, 5, 'inf', 'p', ${JSON.stringify(pt(5, 'IP'))}); true`);
  const sFill = await snap();
  check('A36 補回角點後清單消失、閘門恢復綠色', !sFill.uncheckedVisible && /\bok\b/.test(sFill.reportGateClass), { gate: sFill.reportGateClass, text: sFill.uncheckedText });

  // ---------- C1：手動修改的報告不得帶到下一份檢查 ----------
  const typeReport = text => evaluate(`(() => { const t = document.getElementById('reportText'); t.value = ${JSON.stringify(text)};
    t.dispatchEvent(new Event('input', { bubbles: true })); return true; })()`);
  await typeReport('EDITED REPORT OF STUDY A');
  const sEdit = await snap();
  check('C1a 醫師修改報告後為手動修改狀態、可複製', sEdit.reportDirty && sEdit.copyEnabled && sEdit.reportText === 'EDITED REPORT OF STUDY A', sEdit);
  const discardBefore = dialogs.filter(d => d.type === 'confirm' && d.message.includes('清除上一份手動修改的報告')).length;
  await setFile('fileNeutral', 0, 'case_next.png');   // CDP 自動按「確定」
  await poll(async () => (await snap()).images[0]?.imageInfo?.filename === 'case_next.png', 20000, 'next image');
  const sNext = await snap();
  check('C1b 換影像時詢問是否清除上一份手動修改的報告（確定＝清除）',
    dialogs.filter(d => d.type === 'confirm' && d.message.includes('清除上一份手動修改的報告')).length === discardBefore + 1
    && sNext.reportText === '' && !sNext.reportDirty && !sNext.reportCarried && !sNext.copyEnabled, { dialogs, r: sNext.reportText });
  // 第二份：跑完、確認、修改，換第三張影像時按「取消」（保留）
  const callsBefore = (await evaluate('window.__calls')).length;
  await evaluate(`(() => { const b = document.getElementById('startBtn'); b.click(); b.click(); return true; })()`);   // I1：連點兩下
  await waitDone(1);
  check('I1a 連點「開始標註」兩下只送出一次（第 1、2 階段各一次）', (await evaluate('window.__calls')).length === callsBefore + 2,
    { before: callsBefore, after: (await evaluate('window.__calls')).length });
  await click('confirmBtn');
  await typeReport('EDITED REPORT OF STUDY B');
  await evaluate(`window.__origConfirm = window.confirm; window.__confirms = [];
    window.confirm = m => { window.__confirms.push(m); return false; }; true`);
  await setFile('fileNeutral', 0, 'case_third.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.filename === 'case_third.png', 20000, 'third image');
  const sKeep = await snap();
  check('C1c 按「取消」：文字保留但標成上一份檢查，複製與匯出停用',
    sKeep.reportText === 'EDITED REPORT OF STUDY B' && sKeep.reportCarried && !sKeep.copyEnabled && !sKeep.exportEnabled
    && /上一份檢查/.test(sKeep.reportNotice), sKeep);
  await click('startBtn');   // 整批重跑會再問一次；仍按「取消」
  await waitDone(1);
  await click('confirmBtn');
  const sCarry = await snap();
  check('C1d 新影像節數確認後，上一份的手動報告仍不可複製匯出，顯示「重新產生」與「保留為本次報告」',
    sCarry.reportText === 'EDITED REPORT OF STUDY B' && sCarry.reportCarried && !sCarry.copyEnabled && !sCarry.exportEnabled
    && sCarry.regenVisible && sCarry.keepVisible, sCarry);
  check('C1e 換影像與整批重跑各詢問一次', JSON.stringify(await evaluate('window.__confirms.map(m => m.split("\\n")[0])'))
    === JSON.stringify(['清除上一份手動修改的報告？', '清除上一份手動修改的報告？']), await evaluate('window.__confirms'));
  await evaluate('window.confirm = window.__origConfirm; true');
  await click('keepBtn');
  const sKept = await snap();
  check('C1f 按「保留為本次報告」後可複製，文字不變', sKept.copyEnabled && !sKept.reportCarried && sKept.reportText === 'EDITED REPORT OF STUDY B', sKept);
  await click('regenBtn');
  const sRegen = await snap();
  check('C1g 按「重新產生報告」後為本次結果', firstLine(sRegen.reportText) === 'L-S Spine (Lat.):' && !sRegen.reportDirty && sRegen.copyEnabled, sRegen.reportText);

  // ---------- I3：S1（mock 標在 index 6）上終板前後對調 → 不成為所見，列入清單與側欄 ----------
  const sidePanelText = () => evaluate(`document.getElementById('sidePanel').textContent`);
  await evaluate(`window.SpineAiApp.setCorner(0, 6, 'sup', 'a', ${JSON.stringify(pt(6, 'SP'))});
    window.SpineAiApp.setCorner(0, 6, 'sup', 'p', ${JSON.stringify(pt(6, 'SA'))}); true`);
  const sSwap = await snap();
  check('I3a S1 前後角點對調：報告沒有 L5 on S1 與 L5/S1 wedge，清單與側欄列出 L5/S1，閘門不是綠色',
    !/L5 on S1|L5\/S1 wedge/.test(sSwap.reportText) && /前後角點方向不合理.*L5\/S1/.test(sSwap.uncheckedText)
    && /前後角點方向不合理.*L5\/S1/.test(await sidePanelText()) && !/\bok\b/.test(sSwap.reportGateClass),
    { r: sSwap.reportText, u: sSwap.uncheckedText, gate: sSwap.reportGateClass });
  await evaluate(`window.SpineAiApp.setCorner(0, 6, 'sup', 'a', ${JSON.stringify(pt(6, 'SA'))});
    window.SpineAiApp.setCorner(0, 6, 'sup', 'p', ${JSON.stringify(pt(6, 'SP'))}); true`);

  // ---------- I4a：最下面一節改叫 L5 → 沒有 S1：清單、側欄、匯出都要反映 ----------
  await evaluate(`window.SpineAiApp.relabel(0, 8, 'L5'); window.SpineAiApp.setConfirmed(0, true); true`);
  const sNoS1 = await snap();
  check('I4a 缺 S1：複製鈕旁清單與側欄都列出缺少 S1，閘門不是綠色',
    /缺少 S1/.test(sNoS1.uncheckedText) && /缺少節段（整節未標出）：S1/.test(await sidePanelText()) && !/\bok\b/.test(sNoS1.reportGateClass),
    { u: sNoS1.uncheckedText, gate: sNoS1.reportGateClass });
  await click('exportBtn');
  const expNoS1 = await lastExport();
  check('I4b 缺 S1 時匯出 annotationComplete === false', expNoS1.caseFlags.annotationComplete === false && !expNoS1.vertebrae.some(v => v.name === 'S1'), expNoS1.caseFlags);

  // ================= B. 兩張 =================
  await open('?dynamic');
  await inject(['flexion', 'extension'].concat([]), '-20260101');
  await click('modeDynamic');
  const modelSet = await evaluate(`(() => { const m = document.getElementById('modelSelect'); m.value = 'claude-sonnet-5-5'; m.dispatchEvent(new Event('change', { bubbles: true })); return m.value; })()`);
  await setFile('fileFlexion', 0, 'flex.png');
  await setFile('fileExtension', 1, 'ext.png');
  await poll(async () => { const s = await snap(); return s.images.length === 2 && s.images.every(i => i.imageInfo.pixelSha256); }, 20000, 'two images');
  await click('startBtn');
  const dDone = await waitDone(2);
  const dCalls = await evaluate('window.__calls');
  check('B1 兩張模式共 4 次呼叫（每張 stage1＋stage2）',
    dCalls.length === 4 && dCalls.filter(c => c.stage === 'stage1').length === 2 && dCalls.filter(c => c.stage === 'stage2').length === 2
    && new Set(dCalls.map(c => c.role)).size === 2, dCalls);
  check('B2 兩張各自的 pixelSha256 與原檔相符',
    dDone.images[0].imageInfo.pixelSha256 === (await evaluate('window.__origHash[0]')) && dDone.images[1].imageInfo.pixelSha256 === (await evaluate('window.__origHash[1]')), 'hash');
  const tab = i => evaluate(`document.querySelectorAll('#imageTabs button')[${i}].click(); true`);
  await tab(0);
  await click('confirmBtn');
  const d1 = await snap();
  check('B3 只確認一張時報告仍為空、複製與匯出停用', d1.reportText === '' && !d1.copyEnabled && !d1.exportEnabled && d1.images[0].confirmed && !d1.images[1].confirmed, d1);
  await tab(1);
  await click('confirmBtn');
  const d2 = await snap();
  check('B4 兩張都確認後才出現報告，第一行為 L-S Spine (Flex.+Ext.):', firstLine(d2.reportText) === 'L-S Spine (Flex.+Ext.):', d2.reportText);
  check('B4b 兩張都評估齊全：閘門為綠色、未評估清單隱藏', /\bok\b/.test(d2.reportGateClass) && d2.unchecked.length === 0 && !d2.uncheckedVisible, { gate: d2.reportGateClass, unchecked: d2.unchecked });
  check('B5 差 16° 的 L3/4 出現 hypermobility 行', /L3\/4 hypermobility, with approximately 16-degree angular change\./.test(d2.reportText), d2.reportText);
  check('B6 只有該節出現 hypermobility（其他節段不報）', (d2.reportText.match(/hypermobility, with approximately/g) || []).length === 1, d2.reportText);
  check('B7 兩張模式匯出啟用，各一個 json', d2.exportEnabled && d2.copyEnabled, d2);
  await click('exportBtn');
  const dNames = await evaluate('window.__exports.map(e => e.name)');
  const expB = await evaluate(`Promise.all(window.__exports.map(async e => JSON.parse(await e.blob.text())))`);
  check('B9 UI 選了非預設的 claude-sonnet-5-5，所有請求的 req.model 都是它', modelSet === 'claude-sonnet-5-5' && dCalls.every(c => c.model === 'claude-sonnet-5-5'), { modelSet, models: dCalls.map(c => c.model) });
  check('B10 兩份匯出 method 都含要求的 claude-sonnet-5-5（且不含預設的 opus）', expB.length === 2 && expB.every(e => e.annotationReview.method.includes('claude-sonnet-5-5') && !e.annotationReview.method.includes('opus')), expB.map(e => e.annotationReview));
  check('B11 servedModels 反映 mock 回的實際模型（帶日期後綴），與 method 的要求模型不同',
    expB.every(e => JSON.stringify(e.annotationReview.servedModels) === JSON.stringify(['claude-sonnet-5-5-20260101'])), expB.map(e => e.annotationReview.servedModels));
  const px2d = await evaluate('window.__pixel2');
  check('B12 兩張模式的第 2 階段 crop 重疊區也已塗黑', px2d.length > 0 && px2d.every(c => c.gray === 0), px2d.filter(c => c.gray !== 0));
  check('B8 匯出兩個檔：flex.json、ext.json', JSON.stringify(dNames) === JSON.stringify(['flex.json', 'ext.json']), dNames);

  // ================= P. 剪貼簿貼上（Ctrl+V 與按鈕，走同一個 loadFile）=================
  // 在指定元素上 dispatch 帶 PNG File 的 ClipboardEvent('paste')；回傳事件是否「沒被攔截」（dispatchEvent 的回傳值）
  const pasteImage = (varIdx, name, targetSel) => evaluate(`(async () => {
    const f = await window.__H.makeFile(window.__variants[${varIdx}], ${JSON.stringify(name)});
    window.__pasteHash = await window.__H.pixelHash(f);
    const dt = new DataTransfer(); dt.items.add(f);
    const el = ${targetSel ? `document.querySelector(${JSON.stringify(targetSel)})` : 'document.body'};
    return el.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true }));
  })()`);
  const imgInfo = async () => (await snap()).images.map(i => ({ role: i.role, name: i.imageInfo.filename, hash: i.imageInfo.pixelSha256 }));
  const mouseClickEl = async sel => {
    const r = await evaluate(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); e.scrollIntoView({ block: 'center' });
      const b = e.getBoundingClientRect(); return { x: b.left + b.width / 2, y: b.top + b.height / 2 }; })()`);
    await mouse('mouseMoved', r.x, r.y, 0); await mouse('mousePressed', r.x, r.y, 1); await mouse('mouseReleased', r.x, r.y, 0);
  };

  // P1：單張模式，頁面任何地方 Ctrl+V → neutral，之後跑完 mock 流程
  await open('');
  await inject(['single']);
  const c1Result = await pasteImage(0, 'ignored.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'pasted single image');
  const c1 = await snap();
  check('P1a 單張貼上：載入為 neutral、檔名 clipboard-neutral.png、事件被接管（preventDefault）',
    c1Result === false && c1.images.length === 1 && c1.images[0].role === 'neutral' && c1.images[0].imageInfo.filename === 'clipboard-neutral.png', { c1Result, imgs: c1.images.map(i => i.imageInfo) });
  check('P1b 貼上的像素雜湊等於原圖', c1.images[0].imageInfo.pixelSha256 === await evaluate('window.__pasteHash'), c1.images[0].imageInfo);
  check('P1c 貼上後該列 file input 值已清空', c1.fileInputs.neutral === '', c1.fileInputs);
  await click('startBtn');
  await waitDone(1);
  await click('confirmBtn');
  const c1r = await snap();
  check('P1d 貼上後可跑完 mock 流程，報告第一行 L-S Spine (Lat.):', firstLine(c1r.reportText) === 'L-S Spine (Lat.):', c1r.reportText);
  await click('exportBtn');
  check('P1e 匯出檔名為 clipboard-neutral.json', (await evaluate('window.__exports.map(e => e.name)')).join() === 'clipboard-neutral.json', await evaluate('window.__exports.map(e => e.name)'));

  // P2：兩張模式：第一次 → flexion，第二次 → extension；兩欄都有時 → 選取欄位（預設 flexion，點某列後改成該列）
  await open('?dynamic');
  await inject(['flexion', 'extension']);
  await click('modeDynamic');
  const c2s0 = await snap();
  check('P2a 兩張模式空欄時貼上目標為 flexion，該列有選取框', c2s0.pasteTarget === 'flexion'
    && await evaluate(`document.getElementById('rowFlexion').classList.contains('paste-sel') && !document.getElementById('rowExtension').classList.contains('paste-sel')`), c2s0.pasteTarget);
  await pasteImage(0, 'x.png');
  await poll(async () => (await imgInfo()).length === 1, 20000, 'first paste');
  const hashFlex = await evaluate('window.__pasteHash');
  check('P2b 第一次貼到 flexion', JSON.stringify((await imgInfo()).map(i => [i.role, i.name])) === JSON.stringify([['flexion', 'clipboard-flexion.png']]), await imgInfo());
  await pasteImage(1, 'y.png');
  await poll(async () => (await imgInfo()).length === 2, 20000, 'second paste');
  const hashExt = await evaluate('window.__pasteHash');
  const c2b = await imgInfo();
  check('P2c 第二次貼到 extension', c2b[1].role === 'extension' && c2b[1].name === 'clipboard-extension.png' && c2b[0].hash === hashFlex && c2b[1].hash === hashExt, c2b);
  // 兩欄都有：預設 flexion；真滑鼠點 extension 列標籤後改貼 extension
  check('P2d 兩欄都有影像、未選取時目標為 flexion', (await snap()).pasteTarget === 'flexion', (await snap()).pasteTarget);
  await mouseClickEl('#rowExtension .lbl');
  const c2t = await snap();
  check('P2e 點 extension 列後目標改為 extension，且該列有選取框', c2t.pasteTarget === 'extension'
    && await evaluate(`document.getElementById('rowExtension').classList.contains('paste-sel') && !document.getElementById('rowFlexion').classList.contains('paste-sel')`), c2t.pasteTarget);
  await pasteImage(0, 'z.png');
  const hashRe = await evaluate('window.__pasteHash');
  await poll(async () => (await imgInfo())[1]?.hash === hashRe, 20000, 'replace extension');
  const c2c = await imgInfo();
  check('P2f 選取 extension 時再貼，換掉 extension、flexion 不變', c2c[0].hash === hashFlex && c2c[1].hash === hashRe && hashRe !== hashExt, c2c);

  // P3：焦點在文字欄位不攔截；剪貼簿沒有影像不做事、不報錯
  const before = await imgInfo();
  const apiResult = await pasteImage(1, 'api.png', '#apiKey');
  await delay(500);
  const c3 = await snap();
  check('P3a 焦點在 API key 欄位貼上：事件不被攔截、影像不變', apiResult === true && JSON.stringify(await imgInfo()) === JSON.stringify(before), { apiResult, before, after: await imgInfo() });
  const taResult = await pasteImage(1, 'ta.png', '#reportText');
  await delay(300);
  check('P3b 焦點在報告編輯框貼上：事件不被攔截、影像不變', taResult === true && JSON.stringify(await imgInfo()) === JSON.stringify(before), { taResult });
  const textOnly = await evaluate(`(() => { const dt = new DataTransfer(); dt.setData('text/plain', 'hello');
    return document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true })); })()`);
  await delay(300);
  const c3t = await snap();
  check('P3c 剪貼簿沒有影像：不攔截、影像不變、沒有錯誤訊息', textOnly === true && !c3t.globalError && JSON.stringify(await imgInfo()) === JSON.stringify(before), { textOnly, err: c3t.globalError });

  // P4：按鈕貼上（stub navigator.clipboard.read；真滑鼠點按鈕）。每次先清掉 state.globalError，確認是這次點擊產生的新錯誤
  const stubClipboard = reader => evaluate(`window.__reads = 0; Object.defineProperty(navigator, 'clipboard', { configurable: true,
    value: { read: async () => { window.__reads++; return (${reader})(); } } }); true`);
  await stubClipboard(`() => [{ types: ['text/plain'], getType: async () => new Blob(['x']) }]`);
  await evaluate('window.SpineAiApp.clearGlobalError()');
  check('P4-0 點擊前錯誤已清空', (await snap()).globalError === null, (await snap()).globalError);
  await mouseClickEl('#pasteFlexion');
  await poll(async () => (await snap()).globalError, 5000, 'paste button error');
  check('P4a 按鈕貼上、剪貼簿沒有影像：read 被呼叫 1 次、顯示「剪貼簿沒有影像」，影像不變',
    await evaluate('window.__reads') === 1 && /剪貼簿沒有影像/.test((await snap()).globalError.userMessage) && JSON.stringify(await imgInfo()) === JSON.stringify(before), (await snap()).globalError);
  await stubClipboard(`() => { throw new DOMException('denied', 'NotAllowedError'); }`);
  await evaluate('window.SpineAiApp.clearGlobalError()');
  check('P4b-0 權限被拒案例點擊前錯誤已清空', (await snap()).globalError === null, (await snap()).globalError);
  await mouseClickEl('#pasteExtension');
  await poll(async () => (await snap()).globalError, 5000, 'paste button denied');
  check('P4b 按鈕貼上、權限被拒：read 被呼叫並丟出例外、顯示含 Ctrl+V 的新錯誤，影像不變',
    await evaluate('window.__reads') === 1 && /Ctrl\+V/.test((await snap()).globalError.userMessage) && JSON.stringify(await imgInfo()) === JSON.stringify(before), (await snap()).globalError);
  await stubClipboard(`() => [{ types: ['image/webp'], getType: async () => new Blob(['x'], { type: 'image/webp' }) }]`);
  await evaluate('window.SpineAiApp.clearGlobalError()');
  await mouseClickEl('#pasteFlexion');
  await poll(async () => (await snap()).globalError, 5000, 'paste button webp');
  check('P4d 按鈕貼上、只有 webp：顯示「只支援 PNG 或 JPEG」，不是「沒有影像」', /只支援 PNG 或 JPEG/.test((await snap()).globalError.userMessage) && JSON.stringify(await imgInfo()) === JSON.stringify(before), (await snap()).globalError);
  await evaluate('window.SpineAiApp.clearGlobalError()');
  const hashBtn = await evaluate(`(async () => { const f = await window.__H.makeFile(window.__variants[1], 'q.png'); const h = await window.__H.pixelHash(f);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { read: async () => [{ types: ['image/png'], getType: async () => f }] } }); return h; })()`);
  await mouseClickEl('#pasteFlexion');
  await poll(async () => (await imgInfo())[0]?.hash === hashBtn, 20000, 'paste button ok');
  const c4 = await snap();
  check('P4c 按鈕貼上成功：換掉該列（flexion），檔名 clipboard-flexion.png，錯誤訊息清除', c4.images[0].imageInfo.filename === 'clipboard-flexion.png' && !c4.globalError, c4.images.map(i => i.imageInfo.filename));

  // P3d：剪貼簿只有 webp 影像：Ctrl+V 顯示不支援格式，不換影像
  await evaluate('window.SpineAiApp.clearGlobalError()');
  const webpPrevented = await evaluate(`(() => { const dt = new DataTransfer(); dt.items.add(new File([new Uint8Array(4)], 'a.webp', { type: 'image/webp' }));
    return document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true })); })()`);
  await delay(300);
  check('P3d Ctrl+V 只有 webp：顯示「只支援 PNG 或 JPEG」、影像不變', /只支援 PNG 或 JPEG/.test((await snap()).globalError?.userMessage || '') && (await imgInfo())[0].hash === hashBtn, { webpPrevented, e: (await snap()).globalError });

  // P5：手動修改報告後 Ctrl+V → 走 study-change 詢問（確定＝清除）
  await open('');
  await inject(['single', 'single']);
  await pasteImage(0, 'a.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'p5 first');
  await click('startBtn');
  await waitDone(1);
  await click('confirmBtn');
  await typeReport('EDITED BEFORE PASTE');
  const p5Before = dialogs.filter(d => d.type === 'confirm' && d.message.includes('清除上一份手動修改的報告')).length;
  await pasteImage(1, 'b.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256 === (await evaluate('window.__pasteHash')), 20000, 'p5 second');
  const p5 = await snap();
  check('P5 手動修改報告後 Ctrl+V 換影像：出現 confirm 一次，按確定後報告清除',
    dialogs.filter(d => d.type === 'confirm' && d.message.includes('清除上一份手動修改的報告')).length === p5Before + 1 && p5.reportText === '' && !p5.reportDirty, { r: p5.reportText });

  // P6：標註進行中 Ctrl+V → 影像不變、顯示「標註進行中」
  await open('');
  await inject(['single', 'single']);
  await evaluate(`(() => { const o = window.__SPINE_AI_MOCK__.respond; window.__gate = new Promise(r => { window.__open = r; });
    window.__SPINE_AI_MOCK__.respond = async (a, b) => { await window.__gate; return o(a, b); }; return true; })()`);
  await pasteImage(0, 'a.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'rp6 first');
  const p6Hash = (await snap()).images[0].imageInfo.pixelSha256;
  await click('startBtn');
  await poll(async () => (await snap()).running, 5000, 'running');
  await pasteImage(1, 'b.png');
  await delay(500);
  const rp6 = await snap();
  check('P6 標註進行中 Ctrl+V：影像不變、顯示「標註進行中」', rp6.running && rp6.images[0].imageInfo.pixelSha256 === p6Hash && /標註進行中/.test(rp6.globalError?.userMessage || ''), { e: rp6.globalError });
  await evaluate('window.__open(); true');
  await poll(async () => { const s = await snap(); return !s.running && s.images.every(i => i.status === 'done'); }, 60000, 'rp6 done');

  // P7：連按兩次 Ctrl+V（解碼未完成）→ 第二次被忽略，不會落到同一欄
  await open('?dynamic');
  await inject(['flexion', 'extension']);
  await click('modeDynamic');
  await evaluate(`(async () => { const mk = async v => { const f = await window.__H.makeFile(window.__variants[v], 'd.png'); const dt = new DataTransfer(); dt.items.add(f); return dt; };
    const d0 = await mk(0), d1 = await mk(1);
    document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData: d0, bubbles: true, cancelable: true }));
    document.body.dispatchEvent(new ClipboardEvent('paste', { clipboardData: d1, bubbles: true, cancelable: true })); return true; })()`);
  await delay(1500);
  const p7 = await imgInfo();
  check('P7 連按兩次貼上：只載入一張（flexion），第二次被忽略', p7.length === 1 && p7[0].role === 'flexion', p7);

  // ================= R. 右鍵補點選單、遮罩顯示、新增整節 =================
  const rmouse = (type, x, y) => send('Input.dispatchMouseEvent', { type, x, y, button: type === 'mouseMoved' ? 'none' : 'right', buttons: type === 'mousePressed' ? 2 : 0, clickCount: type === 'mouseMoved' ? 0 : 1 });
  const rightClickImg = async pt => {
    const { pts } = await toScreen([pt]);
    await rmouse('mouseMoved', pts[0].x, pts[0].y);
    await rmouse('mousePressed', pts[0].x, pts[0].y);
    await rmouse('mouseReleased', pts[0].x, pts[0].y);
    return pts[0];
  };
  const pressEsc = async () => {
    await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  };
  const menuState = () => evaluate(`(() => { const m = document.getElementById('ctxMenu');
    if (!m || m.classList.contains('hidden')) return null;
    return { title: m.querySelector('.ctx-title').textContent, items: [...m.querySelectorAll('button')].map(b => b.textContent),
      addItems: [...m.querySelectorAll('button[data-add-level]')].map(b => b.dataset.addLevel) }; })()`);
  const clickMenu = text => evaluate(`(() => { const b = [...document.querySelectorAll('#ctxMenu button')].find(x => x.textContent === ${JSON.stringify(text)});
    if (!b) throw new Error('menu item missing: ${text}'); b.click(); return true; })()`);
  await open('');
  await inject(['single']);
  await setFile('fileNeutral', 0, 'case_rc.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
  await click('startBtn');
  await waitDone(1);

  // R4：點位核對時遮罩只剩淡外框（不擋影像）；送出的影像仍塗黑
  const tb = spec.textBlocks[0];
  const rcPx = await evaluate(`(() => { const c = document.getElementById('viewer'), S = window.SpineAiApp.snapshot(), v = S.images[0].view;
    const r = c.getBoundingClientRect(), dpr = c.width / r.width;
    const x = Math.round((v.panX + (${tb.x + tb.w / 2}) * v.zoom) * dpr), y = Math.round((v.panY + (${tb.y + tb.h / 2}) * v.zoom) * dpr);
    const d = c.getContext('2d').getImageData(x, y, 1, 1).data; return { tool: S.tool, rgb: [d[0], d[1], d[2]] }; })()`);
  const sentPx = (await evaluate('window.__pixel'))[0];
  check('R4 點位核對視圖：遮罩區的燒入文字仍看得見（畫面像素 > 200，不被灰底遮住）',
    rcPx.tool === 'review' && rcPx.rgb.every(v => v > 200), rcPx);
  check('R4b 送出的影像在遮罩區仍為黑色（全景左上、左下無灰階像素）',
    sentPx.panoramaTop.gray === 0 && sentPx.panoramaTop.total > 100 && sentPx.panoramaBottom.gray === 0, sentPx);

  // R1：L3（index 3）缺下終板前角 → 框內右鍵，選單標題 L3，缺角排前
  const mid3 = { x: (B.xAnterior + B.xPosterior) / 2, y: B.top0 + B.pitch * 3 + B.height / 2 };
  await evaluate(`window.SpineAiApp.setCorner(0, 3, 'inf', 'a', null); true`);
  const rcBefore = await snap();
  check('R0 L3 缺角後在需人工清單', rcBefore.images[0].needsManual.includes('L3'), rcBefore.images[0].needsManual);
  await rightClickImg(mid3);
  const rcM1 = await menuState();
  check('R1 框內右鍵出現選單：標題 L3、缺角排前、最後是取消、沒有「新增」項',
    rcM1 && rcM1.title === 'L3' && rcM1.items[0] === '補：下終板前角' && rcM1.items.slice(1, 4).every(t => t.startsWith('移到這裡：')) && rcM1.items.at(-1) === '取消' && rcM1.addItems.length === 0, rcM1);

  // R3：Esc 關閉選單、點位不變
  await pressEsc();
  const afterEsc = await snap();
  check('R3 Esc 關閉選單、角點不變', (await menuState()) === null && JSON.stringify(afterEsc.images[0].bodies[3]) === JSON.stringify(rcBefore.images[0].bodies[3]), await menuState());

  // R2：再右鍵、選「補：下終板前角」→ 角點在右鍵位置，L3 從需人工清單消失
  const rcTarget = { x: B.xAnterior + 6, y: B.top0 + B.pitch * 3 + B.height - 5 };
  await rightClickImg(rcTarget);
  await clickMenu('補：下終板前角');
  const sR2 = await snap();
  const rcPlaced = sR2.images[0].bodies[3].inf.a;
  check('R2 補點落在右鍵位置（容差 4 影像像素）', rcPlaced && Math.abs(rcPlaced.x - rcTarget.x) <= 4 && Math.abs(rcPlaced.y - rcTarget.y) <= 4, { rcPlaced, rcTarget });
  check('R2b L3 從需人工清單消失、選單已關閉', !sR2.images[0].needsManual.includes('L3') && (await menuState()) === null, sR2.images[0].needsManual);
  // 已有角點：選「移到這裡」
  const rcTarget2 = { x: B.xPosterior - 8, y: B.top0 + B.pitch * 3 + 8 };
  await rightClickImg(rcTarget2);
  const rcM2 = await menuState();
  await clickMenu('移到這裡：上終板後角');
  const moved2 = (await snap()).images[0].bodies[3].sup.p;
  check('R2c 「移到這裡」把已有角點移到右鍵位置', rcM2.items.every(t => t.startsWith('移到這裡：') || t === '取消') && Math.abs(moved2.x - rcTarget2.x) <= 4 && Math.abs(moved2.y - rcTarget2.y) <= 4, { rcM2, moved2 });

  // R5：模型少列 L1、醫師改名後 L1 缺少 → 右鍵新增整節
  await evaluate(`window.SpineAiApp.relabel(0, 0, 'L2'); true`);
  const sR5a = await snap();
  const nBodies = sR5a.images[0].bodies.length;
  check('R5a 改名後最上面是 L2、報告缺少 L1（側欄有「補這一節」按鈕）',
    sR5a.images[0].labels[0] === 'L2' && (await evaluate(`!!document.querySelector('#sidePanel button[data-add-level="L1"]')`)), sR5a.images[0].labels);
  const outside = { x: 250, y: 40 };   // 影像左上方空白處，不在任何椎體框內
  await rightClickImg(outside);
  const m5 = await menuState();
  check('R5b 框外右鍵：選單列出「新增 L1」', m5 && m5.addItems.join() === 'L1' && m5.items.includes('新增 L1'), m5);
  await clickMenu('新增 L1');
  const hint1 = await evaluate(`document.getElementById('toolHint').textContent`);
  const sMid = await snap();
  check('R5c 右鍵位置成為上終板前角；提示「新增 L1：請點上終板後角（2/4）」；L1 插在 L2 上方',
    sMid.images[0].bodies.length === nBodies + 1 && sMid.images[0].labels[0] === 'L1' && sMid.images[0].labels[1] === 'L2'
    && Math.abs(sMid.images[0].bodies[0].sup.a.x - outside.x) <= 4 && /新增 L1：請點上終板後角（2\/4）/.test(hint1), { hint1, labels: sMid.images[0].labels });
  // Esc 取消：移除未完成的 L1，回到原狀
  await pressEsc();
  const sCancel = await snap();
  check('R5d Esc 取消新增：L1 被移除、命名與節數回到原狀', sCancel.images[0].bodies.length === nBodies && JSON.stringify(sCancel.images[0].labels) === JSON.stringify(sR5a.images[0].labels), sCancel.images[0].labels);
  // 完整新增：右鍵＋左鍵點 3 下
  await rightClickImg(outside);
  await clickMenu('新增 L1');
  for (const p of [{ x: 390, y: 40 }, { x: 250, y: 100 }, { x: 390, y: 100 }]) await mouseClickImg(p);
  const sAdd = await snap();
  const l1 = sAdd.images[0].bodies[0];
  check('R5e 4 個角點依序放好，L1 不在需人工清單，缺少 L1 的提示消失',
    sAdd.images[0].labels[0] === 'L1' && l1.sup.a && l1.sup.p && l1.inf.a && l1.inf.p && !sAdd.images[0].needsManual.includes('L1')
    && !(await evaluate(`!!document.querySelector('#sidePanel button[data-add-level]')`)), { l1, nm: sAdd.images[0].needsManual });
  check('R5f 新增節段後節數確認被清除（必須重新確認）', sAdd.images[0].confirmed === false && sAdd.reportText === '', sAdd.images[0].confirmed);
  await click('confirmBtn');
  const sRep = await snap();
  check('R5g 重新確認後報告可產生、第一行 L-S Spine (Lat.):、匯出含 L1', firstLine(sRep.reportText) === 'L-S Spine (Lat.):' && sRep.exportEnabled, sRep.reportText);
  await click('exportBtn');
  const expR = await lastExport();
  check('R5h 匯出 v2.3 含 L1（四角點）', expR.vertebrae.some(v => v.name === 'L1' && v.points.anteriorSuperior && v.points.posteriorInferior), expR.vertebrae.map(v => v.name));
  // 新節段的角點可用右鍵移動（外框已依角點重算）
  const l1mid = { x: 320, y: 70 };
  await rightClickImg(l1mid);
  const m5b = await menuState();
  check('R5i 在新節段框內右鍵：標題 L1', m5b && m5b.title === 'L1', m5b);
  await pressEsc();

  // ---------- 新增整節進行中的索引、還原與取消流程 ----------
  const addOutside = { x: 150, y: 40 };   // 沒有任何椎體框的空白處
  const strip = b => JSON.stringify({ sup: b.sup, inf: b.inf });
  await evaluate(`window.SpineAiApp.relabel(0, 0, 'L2'); true`);
  const sBase = await snap();
  const nBase = sBase.images[0].bodies.length;
  check('R6-0 改名後缺 L1 且可新增', sBase.images[0].labels[0] === 'L2', sBase.images[0].labels);
  // R6：新增進行中，對另一節右鍵補點：點位落在被右鍵的那一節（不是隔壁），新節段被取消
  await rightClickImg(addOutside);
  await clickMenu('新增 L1');
  check('R6a 新增進行中（已放第 1 點）', (await snap()).adding?.done === 1, (await snap()).adding);
  const tgt6 = { x: B.xAnterior + 10, y: B.top0 + B.pitch * 3 + 10 };
  await rightClickImg(tgt6);
  const qm6 = await menuState();
  await clickMenu('移到這裡：上終板前角');
  const qs6 = await snap(), qb6 = sBase.images[0].bodies;
  const qp6 = qs6.images[0].bodies[4].sup.a;
  check('R6b 點位落在被右鍵的那一節（取消新增後的 index 4＝S1），位置正確', Math.abs(qp6.x - tgt6.x) <= 4 && Math.abs(qp6.y - tgt6.y) <= 4, { qp6, tgt6, qm6 });
  check('R6c 隔壁節不受影響、新增已取消（節數與命名回原狀）', strip(qs6.images[0].bodies[3]) === strip(qb6[3]) && strip(qs6.images[0].bodies[5]) === strip(qb6[5])
    && qs6.images[0].bodies.length === nBase && qs6.adding === null && JSON.stringify(qs6.images[0].labels) === JSON.stringify(sBase.images[0].labels), qs6.images[0].labels);
  // R7：新增進行中改名：以被改名的那一節為錨點，其他名稱依位置正確平移
  await rightClickImg(addOutside);
  await clickMenu('新增 L1');
  // 此時新節段在 index 0，原 index 3 的節現在是 index 4；側欄會用目前的索引（4）呼叫改名
  await evaluate(`window.SpineAiApp.relabel(0, 4, 'L5'); true`);
  const qs7 = await snap();
  check('R7 新增進行中改名：新增已取消，被改名的那一節（原 index 3）= L5，名稱沒有整體多移一格',
    qs7.adding === null && qs7.images[0].bodies.length === nBase && qs7.images[0].labels[3] === 'L5' && qs7.images[0].labels[4] === 'S1', qs7.images[0].labels);
  // R8：缺口超過一節：只提供緊鄰既有節段的缺少節段；取消後命名與原來完全一致
  await evaluate(`window.SpineAiApp.relabel(0, 0, 'L3'); true`);
  const s8a = await snap();
  await rightClickImg(addOutside);
  const qm8 = await menuState();
  check('R8a 缺 L1、L2 時選單只列「新增 L2」，不列 L1', qm8 && qm8.addItems.join() === 'L2', qm8);
  check('R8a2 側欄「補這一節」也只列 L2', await evaluate(`[...document.querySelectorAll('#sidePanel button[data-add-level]')].map(b => b.dataset.addLevel).join() === 'L2'`), 'side');
  await clickMenu('新增 L2');
  const s8b = await snap();
  check('R8b 新增 L2 後其他節段名稱不變（L3 仍是 L3）', s8b.images[0].labels[0] === 'L2' && s8b.images[0].labels[1] === 'L3' && s8b.images[0].labels.slice(2).join() === s8a.images[0].labels.slice(1).join(), s8b.images[0].labels);
  // Esc 在輸入框內不取消；刪除與補點按鈕在新增進行中停用
  await evaluate(`document.getElementById('reportText').focus(); true`);
  await pressEsc();
  check('R9a 在報告文字框按 Esc 不取消新增', (await snap()).adding?.name === 'L2', (await snap()).adding);
  check('R9b 新增進行中，側欄補點／刪除按鈕停用', await evaluate(`[...document.querySelectorAll('#sidePanel table button')].every(b => b.disabled)`), 'buttons');
  await evaluate(`document.activeElement.blur(); true`);
  await pressEsc();
  const s8c = await snap();
  check('R8c Esc 取消後命名與節數完全回到原狀', s8c.adding === null && JSON.stringify(s8c.images[0].labels) === JSON.stringify(s8a.images[0].labels) && s8c.images[0].bodies.length === nBase, s8c.images[0].labels);
  // R11：新增進行中，在新節段自己的框內右鍵補角：不取消、直接放角；改名按鈕停用；補齊後結束新增
  await rightClickImg(addOutside);
  await clickMenu('新增 L2');
  const own = { x: 400, y: 60 };   // 新節段初始框內（只在新框內）
  await rightClickImg(own);
  const qm11 = await menuState();
  await clickMenu('補：下終板後角');
  const qs11 = await snap();
  const nb11 = qs11.images[0].bodies[0];
  check('R11a 新節段框內右鍵補角：標題 L2、新節段仍在、新增模式未結束、角點在右鍵位置',
    qm11 && qm11.title === 'L2' && qs11.adding?.name === 'L2' && qs11.images[0].bodies.length === nBase + 1 && nb11.added
    && Math.abs(nb11.inf.p.x - own.x) <= 4 && Math.abs(nb11.inf.p.y - own.y) <= 4, { qm11, adding: qs11.adding, n: qs11.images[0].bodies.length });
  const hint11 = await evaluate(`document.getElementById('toolHint').textContent`);
  check('R11b 提示指向下一個還沒放的角（上終板後角 2/4）', /新增 L2：請點上終板後角（2\/4）/.test(hint11), hint11);
  check('R11c 新增中對新節段「設為此名稱」停用並提示', await evaluate(`document.getElementById('applyLabelBtn').disabled && /請先完成或按 Esc 取消新增/.test(document.getElementById('sidePanel').textContent)`), 'apply');
  await evaluate(`window.SpineAiApp.relabel(0, 0, 'L5'); true`);
  const qs11b = await snap();
  check('R11d 對新節段改名不做事：新節段與命名都還在', qs11b.adding?.name === 'L2' && qs11b.images[0].bodies.length === nBase + 1 && qs11b.images[0].labels[0] === 'L2', qs11b.images[0].labels);
  await mouseClickImg({ x: 390, y: 40 });
  await mouseClickImg({ x: 250, y: 100 });
  const qs11c = await snap(), nb11c = qs11c.images[0].bodies[0];
  check('R11e 其餘角點依序補齊後結束新增模式，四角點齊全', qs11c.adding === null && nb11c.sup.a && nb11c.sup.p && nb11c.inf.a && nb11c.inf.p && !qs11c.images[0].needsManual.includes('L2'), { adding: qs11c.adding, nm: qs11c.images[0].needsManual });
  const nB11 = qs11c.images[0].bodies.length;

  // R10：新增進行中切換模式：先取消，不留下半成品
  await rightClickImg(addOutside);
  await clickMenu('新增 L1');
  await click('modeDynamic');
  const qs10 = await snap();
  check('R10 新增進行中切換模式：新增狀態清除、原影像沒有殘留未完成節段（節數回到新增前）', qs10.adding === null && qs10.images.every(i => !(i.bodies || []).length || (i.bodies.length === nB11 && i.bodies.every(b => !b.added || (b.sup.a && b.sup.p && b.inf.a && b.inf.p)))), { adding: qs10.adding, n: qs10.images.map(i => (i.bodies || []).length), nB11 });

  // ================= G. GPT-6.3 Astra（mock OpenAI）=================
  const GPT = 'gpt-6.3-astra';
  const selModel = id => evaluate(`(() => { const m = document.getElementById('modelSelect'); m.value = ${JSON.stringify(id)};
    m.dispatchEvent(new Event('change', { bubbles: true })); return m.value; })()`);
  const progressText = () => evaluate(`document.getElementById('progressList').textContent`);
  await open('');
  await inject(['single']);
  const g0 = await snap();
  check('G1a 預設 Claude：只顯示 Anthropic key 欄', g0.keyRows.anthropic && !g0.keyRows.openai, g0.keyRows);
  const optList = await evaluate(`[...document.getElementById('modelSelect').options].map(o => o.value + '|' + o.textContent)`);
  check('G1b 模型下拉依序為 Opus 5.6（預設，試用中）、Opus 5.5（前一版，可切回）、Sonnet 5.5、GPT-6.3 Astra（OpenAI）', JSON.stringify(optList) === JSON.stringify(['claude-opus-5-6|Claude Opus 5.6（預設，試用中）', 'claude-opus-5-5|Claude Opus 5.5（前一版，可切回）', 'claude-sonnet-5-5|Claude Sonnet 5.5（較快、較便宜）', `${GPT}|GPT-6.3 Astra（OpenAI）`]), optList);
  // 假 key（mock 不會用到），只檢查兩欄各自保留、snapshot 不帶出
  await evaluate(`document.getElementById('apiKey').value = 'sk-ant-smoke-fake-a'; true`);
  await selModel(GPT);
  const g1 = await snap();
  check('G1c 選 GPT：顯示 OpenAI key 欄、隱藏 Anthropic key 欄', g1.keyRows.openai && !g1.keyRows.anthropic, g1.keyRows);
  await evaluate(`document.getElementById('openaiKey').value = 'sk-proj-smoke-fake-o'; true`);
  await selModel('claude-opus-5-5');
  const g1b = await snap();
  await selModel(GPT);
  const kept = await evaluate(`document.getElementById('apiKey').value === 'sk-ant-smoke-fake-a' && document.getElementById('openaiKey').value === 'sk-proj-smoke-fake-o'`);
  check('G1d 切回 Claude 時欄位跟著換；來回切換兩個 key 欄互不覆蓋', g1b.keyRows.anthropic && !g1b.keyRows.openai && kept, g1b.keyRows);
  check('G1e snapshot 不含任何 key', !JSON.stringify(await snap()).includes('sk-'), 'snapshot');
  await setFile('fileNeutral', 0, 'case_gpt.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'gpt image loaded');
  await click('startBtn');
  const gDone = await waitDone(1);
  const gCalls = await evaluate('window.__calls');
  check('G2 兩階段都走 OpenAI（responses.create），模型 gpt-6.3-astra', gCalls.length === 2 && gCalls[0].stage === 'stage1' && gCalls[1].stage === 'stage2'
    && gCalls.every(c => c.provider === 'openai' && c.model === GPT) && gDone.runModel === GPT, gCalls);
  check('G3 max_output_tokens 第 1 階段 48000、第 2 階段 24000（含推理 token，多 50%）', gCalls[0].max_tokens === 48000 && gCalls[1].max_tokens === 24000, gCalls.map(c => c.max_tokens));
  check('G4 reasoning high、store:true、strict schema（required 列全部屬性）、有 instructions、沒有 Anthropic 專用參數',
    gCalls.every(c => c.effort === 'high' && c.store === true && c.strict === true && c.strictRequiredOk && c.hasInstructions && c.extraKeys.length === 0), gCalls);
  check('G5 第 1 階段 3 張影像在前、文字在後；第 2 階段 9 張；全部 detail original',
    JSON.stringify(gCalls[0].blocks) === JSON.stringify(['image', 'image', 'image', 'text']) && gCalls[1].nImages === 9
    && gCalls.every(c => c.details.length === c.nImages && c.details.every(d => d === 'original')), gCalls);
  const gpx = (await evaluate('window.__pixel'))[0];
  check('G6 送給 GPT 的影像：燒入文字區已塗黑（全景上下、腰薦、胸腰），椎體區仍有內容',
    [gpx.panoramaTop, gpx.panoramaBottom, gpx.lumbosacralBottom, gpx.thoracolumbarTop].every(r => r.gray === 0 && r.total > 100) && gpx.panoramaBodies.gray > 0, gpx);
  const gpx2 = await evaluate('window.__pixel2');
  check('G7 送給 GPT 的第 2 階段 crop 重疊區也已塗黑', gpx2.length > 0 && gpx2.every(c => c.gray === 0), gpx2.filter(c => c.gray !== 0));
  const gProg = await progressText();
  check('G8 進度區記錄要求模型 gpt-6.3-astra、token 數，沒有備援提示', gProg.includes(`要求模型 ${GPT}`) && gProg.includes('1,000') && !gProg.includes('備援'), gProg);
  await click('confirmBtn');
  const gConf = await snap();
  check('G9 確認節數後產生報告（第一行 L-S Spine (Lat.):）、可匯出', firstLine(gConf.reportText) === 'L-S Spine (Lat.):' && gConf.exportEnabled, gConf.reportText);
  await click('exportBtn');
  const gExp = await lastExport();
  check('G10 匯出 servedModels 為 gpt-6.3-astra、method 為 GPT two-stage (gpt-6.3-astra)',
    JSON.stringify(gExp.annotationReview.servedModels) === JSON.stringify([GPT]) && gExp.annotationReview.method === `GPT two-stage (${GPT})`, gExp.annotationReview);
  check('G11 匯出 JSON 不含 key', !JSON.stringify(gExp).includes('sk-'), 'export');

  // 帶日期後綴的 servedModel：是同一個模型，不顯示備援
  await open('');
  await inject(['single'], '-2026-12-11');
  await selModel(GPT);
  await setFile('fileNeutral', 0, 'case_gpt2.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'gpt image 2 loaded');
  await click('startBtn');
  const gDated = await waitDone(1);
  const gProg2 = await progressText();
  check('G12 OpenAI 回 gpt-6.3-astra-2026-12-11：不判為備援模型，進度區照實記錄實際回應的 id', gDated.images[0].otherServedModels.length === 0 && !gProg2.includes('備援') && gProg2.includes(`實際回應 ${GPT}-2026-12-11`)
    && gDated.images[0].calls.every(c => c.model === `${GPT}-2026-12-11`), { other: gDated.images[0].otherServedModels, gProg2 });

  // 錯誤回應讀不到（實測：CORS）：SDK 只拋 Connection error → 固定一句中文
  await evaluate(`window.__SPINE_AI_MOCK__.respond = async () => { throw Object.assign(new Error('Connection error.'), { name: 'APIConnectionError' }); }; true`);
  await click('startBtn');
  const gFail = await poll(async () => { const s = await snap(); return !s.running && s.images[0].status === 'failed' ? s : null; }, 20000, 'gpt failure');
  const gProg3 = await progressText();
  check('G13 Connection error 顯示「無法讀取 OpenAI 的回應…請到 OpenAI 後台查看」，且有「重試這張」',
    gFail.images[0].error.kind === 'network' && /^無法讀取 OpenAI 的回應。/.test(gFail.images[0].error.userMessage)
    && gFail.images[0].error.userMessage.includes('OpenAI 後台') && gProg3.includes('無法讀取 OpenAI 的回應') && gProg3.includes('重試這張'), gFail.images[0].error);

  // 選 GPT 但沒填 OpenAI key（Anthropic 欄有值也不能拿來用）：顯示缺 key 訊息，不載入 SDK、不送任何請求
  await open('');
  await inject(['single']);
  await selModel(GPT);
  await setFile('fileNeutral', 0, 'case_gpt3.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'gpt image 3 loaded');
  await evaluate(`delete window.__SPINE_AI_MOCK__; document.getElementById('openaiKey').value = '';
    document.getElementById('apiKey').value = 'sk-ant-smoke-fake-a'; performance.clearResourceTimings(); true`);
  await click('startBtn');
  const gNoKey = await poll(async () => { const s = await snap(); return !s.running && s.globalError ? s : null; }, 10000, 'missing key error');
  const sentNoKey = await evaluate(`performance.getEntriesByType('resource').map(e => e.name).filter(n => /openai|anthropic|jsdelivr/i.test(n))`);
  check('G14 選 GPT 未填 OpenAI key：顯示「請先輸入 OpenAI API Key。」，影像未送出、沒有任何對外請求',
    gNoKey.globalError.userMessage === '請先輸入 OpenAI API Key。' && gNoKey.images[0].status === 'idle'
    && (await evaluate('window.__calls.length')) === 0 && sentNoKey.length === 0, { err: gNoKey.globalError, status: gNoKey.images[0].status, sentNoKey });

  // ================= L-slip. 腰椎滑脫門檻（單張）=================
  const runLumbarSlip = async (dx, fname) => {
    await open('');
    await inject(['single']);
    await evaluate(`window.__variants[0] = { ...window.__variants[0], shiftUpTo: { upTo: 3, dx: ${dx} } }; true`);
    await setFile('fileNeutral', 0, fname);
    await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'image loaded');
    await click('startBtn');
    await waitDone(1);
    await click('confirmBtn');
    return snap();
  };
  const sL1 = await runLumbarSlip(-8.4, 'case_slip6.png');
  check('L-slip1 L3/4 位移 6%（舊規則會報、新門檻 8% 不報）→ 報告有內容但沒有 spondylolisthesis／retrolisthesis 句',
    firstLine(sL1.reportText) === 'L-S Spine (Lat.):' && !/spondylolisthesis|retrolisthesis/.test(sL1.reportText), sL1.reportText);
  const sL2 = await runLumbarSlip(-14, 'case_slip10.png');
  check('L-slip2 L3/4 位移 10% → 報告有 Grade 1 spondylolisthesis of L3 on L4.',
    sL2.reportText.split('\n').includes('Grade 1 spondylolisthesis of L3 on L4.'), sL2.reportText);

  // ================= M56. Opus 5.6 輸出不符合格式 → 改選 Opus 5.5 重試 =================
  await open('');
  await inject(['single']);
  // 預設模型（Opus 5.6）一律回 schema_enforcement_failed；其他模型照原本的 mock 回應
  await evaluate(`(() => { const m = window.__SPINE_AI_MOCK__, orig = m.respond; window.__calls56 = 0;
    m.respond = async (req, meta) => (req.model === 'claude-opus-5-6'
      ? (window.__calls56++, { content: [], stop_reason: 'schema_enforcement_failed', stop_details: null, usage: { input_tokens: 1000, output_tokens: 0 }, model: req.model })
      : orig.call(m, req, meta)); return true; })()`);
  await setFile('fileNeutral', 0, 'case_m56.png');
  await poll(async () => (await snap()).images[0]?.imageInfo?.pixelSha256, 20000, 'm56 image loaded');
  const m56Default = await evaluate(`document.getElementById('modelSelect').value`);
  await click('startBtn');
  const m56Fail = await poll(async () => { const s = await snap(); return !s.running && s.images[0].status === 'failed' ? s : null; }, 20000, 'm56 failure');
  const m56Prog = await progressText();
  check('M56a 預設 Opus 5.6 回 schema_enforcement_failed：不解析、訊息說明輸出不符合格式並提示改選 Claude Opus 5.5，且有「重試這張」',
    m56Default === 'claude-opus-5-6' && m56Fail.images[0].error.kind === 'invalid_json' && m56Fail.images[0].error.userMessage.includes('不符合指定格式')
    && m56Fail.images[0].error.userMessage.includes('可改選 Claude Opus 5.5') && m56Prog.includes('重試這張') && (await evaluate('window.__calls56')) === 1
    && (await evaluate('window.__calls.length')) === 0, { err: m56Fail.images[0].error, m56Prog });
  await selModel('claude-opus-5-5');
  await evaluate(`(() => { const b = [...document.querySelectorAll('#progressList button')].find(x => x.textContent === '重試這張');
    if (!b || b.disabled) throw new Error('retry button missing/disabled'); b.click(); return true; })()`);
  const m56Done = await waitDone(1);
  const m56Calls = await evaluate('window.__calls.map(c => c.model)');
  check('M56b 改選 Opus 5.5 後按「重試這張」：兩階段都以 claude-opus-5-5 送出並完成，沒有再呼叫 5.6',
    m56Done.images[0].status === 'done' && m56Calls.length === 2 && m56Calls.every(m => m === 'claude-opus-5-5')
    && (await evaluate('window.__calls56')) === 1 && m56Done.images[0].calls.every(c => c.model === 'claude-opus-5-5'),
    { status: m56Done.images[0].status, m56Calls });

  check('Z1 全程沒有 confirm（遮罩覆蓋）對話框', !dialogs.some(maskConfirm), dialogs);
  check('Z2 全程 console 沒有 error、warning 或例外', consoleProblems.length === 0, consoleProblems);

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
