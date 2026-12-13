// AI 報告可行性探針：真實 Chrome、file:// 開探針頁，確認無效金鑰得到 HTTP 401（不是 CORS／網路／SDK 載入失敗）。
// 預設探 ai-report-probe.html（Anthropic）；第三個參數給 ai-report-probe-openai.html 則探 OpenAI。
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
  assert.equal(code, '401', `探針結果應為 401，實際：${code}（${text}）`);
} finally {
  try { socket?.close(); } catch { /* 忽略 */ }
  chrome.kill();
}
