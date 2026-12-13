// AI 報告可行性探針：真實 Chrome、file:// 開探針頁，確認無效金鑰得到 HTTP 401（不是 CORS／網路／SDK 載入失敗）。
// 預設探 ai-report-probe.html（Anthropic，預期 401）；第三個參數給 ai-report-probe-openai.html 則探 OpenAI
// （預期 cors-or-network：OpenAI 的錯誤回應沒有 CORS 標頭，見下方註解）。
//
// 用法：node tests/chrome_ai_report_cors_probe.mjs <chrome.exe> <work-dir> [probe-page]
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

const [chromePath, workDir, probePage = 'ai-report-probe.html'] = process.argv.slice(2);
if (!chromePath || !workDir) throw new Error('Usage: node chrome_ai_report_cors_probe.mjs <chrome> <work-dir> [probe-page]');
if (!/^ai-report-probe(-openai)?\.html$/.test(probePage)) throw new Error(`未知的探針頁：${probePage}`);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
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

const chrome = spawn(chromePath, ['--headless=new', `--remote-debugging-port=${cdpPort}`, '--window-size=1400,1000',
  `--user-data-dir=${path.join(workDir, 'chrome-profile-cors-probe')}`, 'about:blank'], { stdio: 'ignore', windowsHide: true });

let socket;
try {
  const target = await poll(async () => (await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json()).find(t => t.type === 'page'), 20000, 'chrome');
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  let nextId = 0;
  const pending = new Map();
  socket.addEventListener('message', event => {
    const m = JSON.parse(event.data);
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

  await send('Page.navigate', { url: pathToFileURL(path.join(root, probePage)).href });
  const code = await poll(() => evaluate("document.readyState === 'complete' && document.body.dataset.probe || ''"), 45000, 'probe result');
  const text = await evaluate("document.getElementById('result').textContent");
  process.stdout.write(JSON.stringify({ page: probePage, code, text }, null, 2) + '\n');
  if (probePage === 'ai-report-probe-openai.html') {
    // 「真 key 最小測試」區塊：腳本只走假 key（不收費），永遠不用真 key
    const FAKE = 'sk-invalid-probe-realblock';
    const block = await evaluate(`(() => ({
      section: !!document.getElementById('realKeySection'),
      inputType: document.getElementById('realKey')?.type,
      button: document.getElementById('realKeyBtn')?.textContent || '',
      warning: document.getElementById('costWarning')?.textContent || '' }))()`);
    assert.ok(block.section && block.inputType === 'password' && /送出最小測試/.test(block.button), `真 key 區塊不完整：${JSON.stringify(block)}`);
    assert.match(block.warning, /真實費用/, '頁面上方應註明會產生真實費用');
    await evaluate(`document.getElementById('realKey').value = ${JSON.stringify(FAKE)}; document.getElementById('realKeyBtn').click(); true`);
    const real = await poll(() => evaluate("document.body.dataset.realtest || ''"), 45000, 'real-key block result');
    const realText = await evaluate("document.getElementById('realResult').textContent");
    const keyLeft = await evaluate("document.getElementById('realKey').value");
    process.stdout.write(JSON.stringify({ realKeyBlockWithFakeKey: real, realText }, null, 2) + '\n');
    assert.ok(['cors', 'api-error'].includes(real), `假 key 應得到「被 CORS 擋」或「OpenAI 回錯誤」，實際：${real}（${realText}）`);
    assert.ok(!realText.includes('sk-') && !realText.includes(FAKE), `輸出未遮蔽 key：${realText}`);
    assert.equal(keyLeft, '', '送出後 key 輸入框應清空');
    process.stdout.write('PASS 真 key 區塊存在；假 key 按鈕分類正確、key 已遮蔽、輸入框已清空\n');
  }
  if (probePage === 'ai-report-probe-openai.html') {
    // OpenAI 的錯誤回應（含假 key 的 401）沒有 Access-Control-Allow-Origin 標頭，瀏覽器讀不到，屬已知現象
    // （2026-12-13 實測；預檢 OPTIONS 與成功的 200 回應都有 CORS 標頭，醫師已用真 key 確認 200 讀得到）。
    // 所以這裡預期 cors-or-network；若變成 401，代表 OpenAI 補上了錯誤回應的 CORS 標頭，頁面的錯誤分類就能用上。
    assert.ok(['cors-or-network', '401'].includes(code), `OpenAI 假 key 探針應為 cors-or-network（已知）或 401，實際：${code}（${text}）`);
    process.stdout.write(code === '401'
      ? 'PASS 假 key 得到 401：OpenAI 的錯誤回應已可讀取\n'
      : 'PASS 假 key 得到 cors-or-network：OpenAI 錯誤回應沒有 CORS 標頭（已知現象），SDK 載入正常、請求有送出\n');
  } else {
    assert.equal(code, '401', `探針結果應為 401，實際：${code}（${text}）`);
  }
} finally {
  try { socket?.close(); } catch { /* 忽略 */ }
  chrome.kill();
}
