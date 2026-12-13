// AI 報告頁端到端 smoke：真實 Chrome（CDP）、file:// 開 spine-ai-report.html，mock Claude（不連網、不需 API Key）。
//
//   A. 單張：合成影像（灰底＋9 個白色梯形椎體＋燒入文字）→ 開始標註 → 確認節數 → 報告第一行 L-S Spine (Lat.):
//      → 把 mock 標成 S1 的第 7 節改名為 L5（點位不動、名稱下移、第 8 節成為 S1、報告重新產生且不同）
//      → 拖動角點後報告更新 → 匯出 v2.3 JSON（版本、無中點、像素雜湊＝塗黑前、method 含模型）
//      → 同時檢查實際送出的影像：燒入文字區在全景／錨點中已塗黑。
//   B. 兩張：flexion＋extension，一節角度差 ≥ 12° → hypermobility；兩張都確認後才有報告，第一行 L-S Spine (Flex.+Ext.):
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
    try { const r = await fn(); if (r) return r; } catch (e) { lastError = e; }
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
    for (const t of S.textBlocks) for (let j = 0; j < 4; j++) g.fillRect(t.x + j * 50, t.y, 30, t.h);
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
function installMock(S, variantsKey) {
  const H = pageHelpers(S);
  const variants = variantsKey.map(k => ({ ...S[k] }));
  window.__H = H;
  window.__variants = variants;
  window.__calls = [];
  window.__pixel = [];
  const msg = (req, obj) => ({ content: [{ type: 'text', text: JSON.stringify(obj) }], stop_reason: 'end_turn',
    usage: { input_tokens: 1000, output_tokens: 500 }, model: req.model });
  window.__SPINE_AI_MOCK__ = {
    async respond(req, meta) {
      const v = variants[meta.imageIndex];
      const content = req.messages[0].content;
      const imgs = content.filter(b => b.type === 'image');
      window.__calls.push({ stage: meta.stage, imageIndex: meta.imageIndex, role: meta.role, model: req.model,
        max_tokens: req.max_tokens, blocks: content.map(b => b.type), nImages: imgs.length });
      const bodies = [];
      for (let i = 0; i < v.bodyCount; i++) bodies.push({ i, c: H.corners(v, i) });
      if (meta.stage === 'stage1') {
        // 實際送出的影像：燒入文字區必須已塗黑（全景、兩張錨點都檢查）
        const W = S.image.width, Hh = S.image.height, top = S.textBlocks[0], bot = S.textBlocks[1];
        const rect = (b, s, y0) => [b.x * s, (b.y - y0) * s, (b.x + b.w) * s, (b.y - y0 + b.h) * s];
        const probe = i => H.grayNonZero(imgs[i], [0, 0, 1, 1]);
        const [pan, lumbo, thor] = [await probe(0), await probe(1), await probe(2)];
        const sc = pan.width / W, sc1 = lumbo.width / W, sc2 = thor.width / W;
        const lumboY0 = Math.floor(0.55 * Hh);
        window.__pixel.push({
          imageIndex: meta.imageIndex,
          sizes: [pan, lumbo, thor].map(p => [p.width, p.height]),
          panoramaTop: await H.grayNonZero(imgs[0], rect(top, sc, 0)),
          panoramaBottom: await H.grayNonZero(imgs[0], rect(bot, sc, 0)),
          lumbosacralBottom: await H.grayNonZero(imgs[1], rect(bot, sc1, lumboY0)),
          thoracolumbarTop: await H.grayNonZero(imgs[2], rect(top, sc2, 0)),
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
        });
      }
      const last = v.bodyCount - 1;
      return msg(req, { bodies: bodies.map(b => ({ index: b.i,
        superior: { anterior: { ...b.c.AS }, posterior: { ...b.c.PS } },
        inferior: b.i === last ? { anterior: null, posterior: null } : { anterior: { ...b.c.AI }, posterior: { ...b.c.PI } },
        uncertain: [] })) });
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

const chrome = spawn(chromePath, ['--headless=new', `--remote-debugging-port=${cdpPort}`, '--window-size=1400,1000',
  `--user-data-dir=${path.join(workDir, 'chrome-profile-ai-report-smoke')}`, 'about:blank'], { stdio: 'ignore', windowsHide: true });

let socket;
let exitCode = 0;
try {
  const target = await poll(async () => (await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json()).find(t => t.type === 'page'), 20000, 'chrome');
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  let nextId = 0;
  const pending = new Map();
  const dialogs = [];
  const consoleProblems = [];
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
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++nextId;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async expression => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  await send('Page.enable');
  await send('Runtime.enable');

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
    const bad = s.images.find(i => i.status === 'failed');
    if (bad) throw new Error('標註失敗：' + JSON.stringify(bad.error));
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

  const inject = keys => evaluate(`${pageHelpers.toString()}\n${installMock.toString()}\ninstallMock(${JSON.stringify(spec)}, ${JSON.stringify(keys)});`);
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
  check('A3 兩階段各呼叫一次，模型為預設 claude-opus-5-5',
    calls.length === 2 && calls[0].stage === 'stage1' && calls[1].stage === 'stage2' && calls.every(c => c.model === 'claude-opus-5-5'), calls);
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
  check('A14 沒有出現遮罩覆蓋確認對話框', !dialogs.some(d => d.type === 'confirm'), dialogs);

  await click('confirmBtn');
  const sConf = await snap();
  const reportBefore = sConf.reportText;
  check('A15 按「節數已確認」後報告第一行為 L-S Spine (Lat.):', firstLine(reportBefore) === 'L-S Spine (Lat.):', reportBefore);
  check('A16 確認後複製與匯出啟用', sConf.copyEnabled && sConf.exportEnabled, sConf);
  check('A17 改名前報告含 hardware 行 L4-L5（依 mock 的 S1 位置）', reportBefore.includes('Status post L4-L5 interbody cage.'), reportBefore);

  // 醫師把第 7 節改名為 L5
  const bodiesBefore = sConf.images[0].bodies.map(bodyPts);
  await evaluate('window.SpineAiApp.select(0, 6); true');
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

  // 拖動一個角點（L3 上終板前角往下 60 px）→ 報告更新
  const dragged = { x: B.xAnterior, y: B.top0 + B.pitch * 4 + 60 };
  await evaluate(`window.SpineAiApp.setCorner(0, 4, 'sup', 'a', ${JSON.stringify(dragged)}); true`);
  const sDrag = await snap();
  check('A24 拖動角點後報告自動更新並出現 L3 compression fracture',
    sDrag.reportText !== sRe.reportText && /L3 compression fracture/.test(sDrag.reportText), sDrag.reportText);
  check('A25 拖動角點不取消節數確認', sDrag.images[0].confirmed === true && sDrag.exportEnabled, sDrag.images[0].confirmed);

  // 匯出 v2.3
  await click('exportBtn');
  const exp = await lastExport();
  const names = (await evaluate('window.__exports.map(e => e.name)'));
  check('A26 匯出檔名為 <主檔名>.json', names.length === 1 && names[0] === 'case_synth.json', names);
  check('A27 匯出 version === "2.3"', exp.version === '2.3', exp.version);
  check('A28 所有椎體 hasMiddlePoints === false', exp.vertebrae.length > 0 && exp.vertebrae.every(v => v.hasMiddlePoints === false), exp.vertebrae.map(v => v.hasMiddlePoints));
  check('A29 匯出椎體為 T12、L1–L5、S1', JSON.stringify(exp.vertebrae.map(v => v.name)) === JSON.stringify(['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']), exp.vertebrae.map(v => v.name));
  check('A30 imageInfo.pixelSha256 等於塗黑前的雜湊', exp.imageInfo.pixelSha256 === origHash && exp.imageInfo.pixelHashMethod === 'r-channel-v1', exp.imageInfo);
  check('A31 annotationReview.method 含要求的模型、physicianReviewed 為 true',
    exp.annotationReview.method.includes('claude-opus-5-5') && exp.annotationReview.physicianReviewed === true && !!exp.annotationReview.reviewedAt, exp.annotationReview);
  const vS1 = exp.vertebrae.find(v => v.name === 'S1'), vL3 = exp.vertebrae.find(v => v.name === 'L3');
  check('A32 匯出的 S1 上終板為原座標、L3 上終板前角為拖動後座標',
    JSON.stringify(vS1.points.anteriorSuperior) === JSON.stringify(pt(7, 'SA')) && JSON.stringify(vS1.points.posteriorSuperior) === JSON.stringify(pt(7, 'SP'))
    && JSON.stringify(vL3.points.anteriorSuperior) === JSON.stringify(dragged), { vS1: vS1.points, vL3: vL3.points });
  check('A33 匯出 JSON 不含影像資料（無 base64）', !JSON.stringify(exp).includes('iVBOR'), 'png in export');

  // ================= B. 兩張 =================
  await open('?dynamic');
  await inject(['flexion', 'extension']);
  await click('modeDynamic');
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
  check('B5 差 16° 的 L3/4 出現 hypermobility 行', /L3\/4 hypermobility, with approximately 16-degree angular change\./.test(d2.reportText), d2.reportText);
  check('B6 只有該節出現 hypermobility（其他節段不報）', (d2.reportText.match(/hypermobility, with approximately/g) || []).length === 1, d2.reportText);
  check('B7 兩張模式匯出啟用，各一個 json', d2.exportEnabled && d2.copyEnabled, d2);
  await click('exportBtn');
  const dNames = await evaluate('window.__exports.map(e => e.name)');
  check('B8 匯出兩個檔：flex.json、ext.json', JSON.stringify(dNames) === JSON.stringify(['flex.json', 'ext.json']), dNames);

  check('Z1 全程沒有 confirm（遮罩覆蓋）對話框', !dialogs.some(d => d.type === 'confirm'), dialogs);
  check('Z2 全程 console 沒有 error、warning 或例外', consoleProblems.length === 0, consoleProblems);

  fs.writeFileSync(path.join(workDir, 'ai_report_smoke_result.json'), JSON.stringify({ passed: results.filter(r => r.ok).length, total: results.length, results, pixel: px, dialogs, consoleProblems, reportBefore, reportAfterRelabel: sRe.reportText, reportAfterDrag: sDrag.reportText, dynamicReport: d2.reportText }, null, 2));
  process.stdout.write(`\n${results.filter(r => r.ok).length}/${results.length} assertions passed\n`);
  if (failed) exitCode = 1;
} catch (e) {
  process.stdout.write('ERROR ' + (e && e.stack || e) + '\n');
  exitCode = 1;
} finally {
  try { socket?.close(); } catch { /* 忽略 */ }
  chrome.kill();
}
process.exit(exitCode);
