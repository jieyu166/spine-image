// AI 報告頁「控制項與 JS 狀態一致」smoke：真實 Chrome（CDP）、file:// 開 spine-ai-report.html。不送任何請求、不輸入真的 key。
//
// 背景（2026-12-21 醫師回報）：選 GPT-6.3 後下方仍是 Anthropic API Key 欄。實測原因：Chrome 在上一頁／下一頁、
// 重開瀏覽器還原工作階段時把 <select>／radio 的舊值填回去，卻不觸發 change；JS 狀態仍是預設，
// 於是畫面顯示 GPT 但 key 欄是 Anthropic、畫面顯示「頸椎」但 snapshot.region 仍是 'L'（會跑腰椎流程）。
// 同一個選項再選一次不會觸發 change，所以必須先切到別的選項才會恢復。
//
//   R1. 剛開頁：select 為預設模型、key 欄對應、部位腰椎、模式單張。
//   R2. 選 GPT＋頸椎＋兩張＋key 欄填假值 → 離開到 about:blank 再按上一頁 → 控制項、標題、key 欄、snapshot 一致，key 欄為空。
//   R3. 同樣設定後 Page.reload → 一致、key 欄為空。
//   R4. 合成 pageshow（persisted:false）而控制項被改成與狀態不符 → 控制項回到狀態；persisted:true（bfcache）→ 保留 GPT 與 key 欄。
//   R5. 控制項都有 autocomplete="off"。
//   Z1. console 沒有 error／warning／例外。
//
// 用法：node tests/chrome_ai_report_restore_smoke.mjs <chrome.exe> <work-dir>      （CDP_PORT 可指定埠，預設 9242）
//   AI_REPORT_PAGE 可指定其他版本的頁面（用來確認修正前會失敗）。
// 結果寫到 <work-dir>/ai_report_restore_smoke_result.json。
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

const [chromePath, workDir] = process.argv.slice(2);
if (!chromePath || !workDir) throw new Error('Usage: node chrome_ai_report_restore_smoke.mjs <chrome.exe> <work-dir>');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const cdpPort = Number(process.env.CDP_PORT || 9242);   // 9305–9404 在這台 Windows 被保留
const pageFile = process.env.AI_REPORT_PAGE ? path.resolve(process.env.AI_REPORT_PAGE) : path.join(root, 'spine-ai-report.html');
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

const results = [];
let failed = false;
const check = (name, ok, detail) => {
  results.push({ name, ok: !!ok, detail });
  if (!ok) failed = true;
  process.stdout.write(`${ok ? 'PASS' : 'FAIL'} ${name}${ok ? '' : ' ' + JSON.stringify(detail)}\n`);
};
const outPath = path.join(workDir, 'ai_report_restore_smoke_result.json');
const extra = {};
const writeResults = status => {
  try {
    fs.writeFileSync(outPath, JSON.stringify({ status, passed: results.filter(r => r.ok).length, total: results.length, results, ...extra }, null, 2));
  } catch { /* 忽略 */ }
};
const WATCHDOG_MS = Number(process.env.SMOKE_WATCHDOG_MS || 120000);
const CALL_TIMEOUT_MS = 30000;

const chrome = spawn(chromePath, ['--headless=new', `--remote-debugging-port=${cdpPort}`, '--window-size=1400,1000',
  `--user-data-dir=${path.join(workDir, 'chrome-profile-ai-report-restore-smoke')}`, 'about:blank'], { stdio: 'ignore', windowsHide: true });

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

  const pageUrl = pathToFileURL(pageFile).href;
  const ready = async () => {
    await poll(() => evaluate("document.readyState === 'complete' && !!window.SpineAiApp"), 20000, 'page');
    await delay(400);   // 讓 Chrome 的表單還原與 pageshow 都跑完
  };
  const open = async () => { await send('Page.navigate', { url: pageUrl }); await ready(); };
  // 畫面上看得到的控制項與 JS 狀態
  const view = () => evaluate(`(() => {
    const $ = id => document.getElementById(id), s = window.SpineAiApp.snapshot();
    return { model: $('modelSelect').value, keyRows: s.keyRows, region: s.region, mode: s.mode,
      cervicalChecked: $('regionCervical').checked, lumbarChecked: $('regionLumbar').checked,
      dynamicChecked: $('modeDynamic').checked, singleChecked: $('modeSingle').checked,
      title: $('pageTitle').textContent, flexionRowVisible: !$('rowFlexion').classList.contains('hidden'),
      apiKeyEmpty: $('apiKey').value === '', openaiKeyEmpty: $('openaiKey').value === '' };
  })()`);
  // 一致性：key 欄跟著 select、radio 跟著 snapshot、標題跟著部位、兩張的列跟著模式
  const consistent = v => v.keyRows.openai === /^gpt-/.test(v.model) && v.keyRows.anthropic === !/^gpt-/.test(v.model)
    && v.cervicalChecked === (v.region === 'C') && v.lumbarChecked === (v.region === 'L')
    && v.dynamicChecked === (v.mode === 'dynamic') && v.singleChecked === (v.mode === 'single')
    && v.title === (v.region === 'C' ? '頸椎側照 AI 標註與報告' : '腰椎側照 AI 標註與報告')
    && v.flexionRowVisible === (v.mode === 'dynamic');
  // 模擬醫師操作：選 GPT、頸椎、兩張，key 欄填假值（不是 key，也不會送出）
  const chooseAll = () => evaluate(`(() => {
    const m = document.getElementById('modelSelect');
    m.value = [...m.options].find(o => /^gpt-/.test(o.value)).value;
    m.dispatchEvent(new Event('change', { bubbles: true }));
    document.getElementById('regionCervical').click();
    document.getElementById('modeDynamic').click();
    document.getElementById('apiKey').value = 'placeholder-not-a-key';
    document.getElementById('openaiKey').value = 'placeholder-not-a-key';
    return true; })()`);

  // R1
  await open();
  const v1 = await view();
  check('R1 剛開頁：預設模型、Anthropic key 欄、腰椎、單張，且一致', consistent(v1) && !/^gpt-/.test(v1.model) && v1.keyRows.anthropic
    && v1.region === 'L' && v1.mode === 'single', v1);

  // R2：上一頁
  await chooseAll();
  const v2a = await view();
  check('R2a 選 GPT＋頸椎＋兩張後：OpenAI key 欄、region C、mode dynamic', consistent(v2a) && v2a.keyRows.openai && v2a.region === 'C' && v2a.mode === 'dynamic', v2a);
  await send('Page.navigate', { url: 'about:blank' });
  await delay(600);
  const hist = await send('Page.getNavigationHistory');
  await send('Page.navigateToHistoryEntry', { entryId: hist.entries[hist.currentIndex - 1].id });
  await ready();
  const v2 = await view();
  check('R2b 上一頁回來：可見的 key 欄與 select 一致', v2.keyRows.openai === /^gpt-/.test(v2.model) && v2.keyRows.anthropic === !/^gpt-/.test(v2.model), v2);
  check('R2c 上一頁回來：部位 radio、標題、snapshot.region 一致', v2.cervicalChecked === (v2.region === 'C') && v2.lumbarChecked === (v2.region === 'L')
    && v2.title === (v2.region === 'C' ? '頸椎側照 AI 標註與報告' : '腰椎側照 AI 標註與報告'), v2);
  check('R2d 上一頁回來：模式 radio、flexion 列、snapshot.mode 一致', v2.dynamicChecked === (v2.mode === 'dynamic') && v2.singleChecked === (v2.mode === 'single')
    && v2.flexionRowVisible === (v2.mode === 'dynamic'), v2);
  check('R2e 上一頁回來：兩個 key 欄都是空的', v2.apiKeyEmpty && v2.openaiKeyEmpty, v2);

  // R3：重新整理
  await open();
  await chooseAll();
  await send('Page.reload');
  await ready();
  const v3 = await view();
  check('R3 重新整理後：控制項、標題、key 欄與 snapshot 一致，key 欄為空', consistent(v3) && v3.apiKeyEmpty && v3.openaiKeyEmpty, v3);

  // R4：pageshow 同步本身（不依賴 Chrome 何時還原）
  await open();
  await evaluate(`(() => {   // 不觸發 change 直接改控制項＝模擬瀏覽器還原
    const m = document.getElementById('modelSelect'); m.value = [...m.options].find(o => /^gpt-/.test(o.value)).value;
    document.getElementById('regionCervical').checked = true; document.getElementById('modeDynamic').checked = true;
    window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: false })); return true; })()`);
  const v4a = await view();
  check('R4a pageshow（非 bfcache）：控制項回到 JS 狀態（預設模型、腰椎、單張）', consistent(v4a) && !/^gpt-/.test(v4a.model) && v4a.region === 'L' && v4a.mode === 'single', v4a);
  await chooseAll();
  await evaluate(`window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true })); true`);
  const v4b = await view();
  check('R4b pageshow（bfcache）：整頁保留的 GPT、頸椎、兩張不被重設且一致', consistent(v4b) && v4b.keyRows.openai && v4b.region === 'C' && v4b.mode === 'dynamic', v4b);

  // R5
  const ac = await evaluate(`['modelSelect', 'regionLumbar', 'regionCervical', 'modeSingle', 'modeDynamic', 'apiKey', 'openaiKey']
    .filter(id => document.getElementById(id).getAttribute('autocomplete') !== 'off')`);
  check('R5 模型、部位、模式、兩個 key 欄都有 autocomplete="off"', ac.length === 0, ac);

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
