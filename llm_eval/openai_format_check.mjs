// OpenAI 請求格式檢查（付費，約 0.1 美元以內；需醫師同意後才執行）。
//
// 目的：瀏覽器讀不到 OpenAI 的錯誤回應（CORS），頁面上「請求格式被拒」與「key 無效」看起來一樣。
// Node 沒有 CORS，這支腳本用頁面自己的程式碼（extractScriptById 載入 spine-ai-report.html 的
// pipeline-core／ui-core／api-client 與 pipeline-prompts）組出與頁面完全相同的 stage 1、stage 2 請求
// （toStrictSchema、detail:'original'、store:false、reasoning high），各送一次，讀得到 OpenAI 的錯誤內容。
// 影像是程式產生的 256x256 灰色 PNG，不用任何病人影像。唯一與頁面不同的是 max_output_tokens 調小以省錢；
// 回應即使是 incomplete（被截斷）也代表格式已被接受。
//
// 用法（在 repo 根目錄）：
//   node llm_eval/openai_format_check.mjs --dry-run              只印請求結構（省略影像與 key），不送出、不收費
//   node llm_eval/openai_format_check.mjs                        真的送出 stage 1、stage 2 各一次（收費）
//   選項：--env <路徑>  指定 .env；--max-output-tokens <N>（預設 1024）；--stage stage1|stage2（只送一個）
//
// OPENAI_API_KEY 讀取順序：--env 指定的檔 → worktree 根目錄 .env → 主 checkout 根目錄 .env → 環境變數。
// .env 可為 UTF-16（有無 BOM）／UTF-8-sig／UTF-8，解析規則同 llm_eval/run_two_stage.py 的 read_env_file。
// key 絕不印出；所有輸出都經與頁面 ApiClient.redact 相同的規則遮蔽。
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const { extractScriptById } = require(path.join(ROOT, 'tests', 'html_script_harness.js'));
const PAGE = path.join(ROOT, 'spine-ai-report.html');
const MODEL = 'gpt-6.3-astra';
const PRICE = { input: 8, output: 40 }; // 美元／百萬 token（gpt-6.3-astra，2026-12-13 查證）
const API_URL = 'https://api.openai.com/v1/responses';

// ---------- 參數 ----------
function parseArgs(argv) {
  const a = { dryRun: false, env: null, maxOut: 1024, stages: ['stage1', 'stage2'] };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--dry-run') a.dryRun = true;
    else if (k === '--env') a.env = argv[++i];
    else if (k === '--max-output-tokens') a.maxOut = Number(argv[++i]);
    else if (k === '--stage') a.stages = [argv[++i]];
    else if (k === '-h' || k === '--help') { a.help = true; }
    else throw new Error(`未知的參數：${k}`);
  }
  if (!Number.isInteger(a.maxOut) || a.maxOut < 16 || a.maxOut > 128000) throw new Error('--max-output-tokens 必須是 16–128000 的整數');
  for (const s of a.stages) if (!['stage1', 'stage2'].includes(s)) throw new Error(`--stage 只能是 stage1 或 stage2：${s}`);
  return a;
}

// ---------- .env（不印出 key）----------
function decodeEnv(raw) {
  if (raw.length >= 2 && ((raw[0] === 0xff && raw[1] === 0xfe) || (raw[0] === 0xfe && raw[1] === 0xff))) {
    if (raw[0] === 0xff) return raw.subarray(2).toString('utf16le');
    const be = Buffer.from(raw.subarray(2)); be.swap16(); return be.toString('utf16le');
  }
  if (raw.length >= 3 && raw[0] === 0xef && raw[1] === 0xbb && raw[2] === 0xbf) return raw.subarray(3).toString('utf8');
  if (raw.length >= 2 && raw[1] === 0x00 && raw[0] !== 0x00) return raw.toString('utf16le'); // 無 BOM 的 UTF-16LE
  return raw.toString('utf8');
}
function readEnvFile(file) {
  const out = {};
  let raw;
  try { raw = fs.readFileSync(file); } catch { return null; }
  for (let line of decodeEnv(raw).split(/\r?\n/)) {
    line = line.trim();
    if (!line || line.startsWith('#') || !line.includes('=')) continue;
    let [key, ...rest] = line.split('=');
    key = key.trim();
    if (key.startsWith('export ')) key = key.slice(7).trim();
    let val = rest.join('=').trim();
    if (val.length >= 2 && val[0] === val[val.length - 1] && (val[0] === '"' || val[0] === "'")) val = val.slice(1, -1);
    out[key] = val;
  }
  return out;
}
function mainCheckoutRoot() {
  try {
    const common = execFileSync('git', ['rev-parse', '--git-common-dir'], { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    return path.dirname(path.resolve(ROOT, common));
  } catch { return null; }
}
function resolveKey(envArg) {
  const candidates = envArg ? [path.resolve(envArg)] : [path.join(ROOT, '.env'), mainCheckoutRoot() && path.join(mainCheckoutRoot(), '.env')].filter(Boolean);
  const tried = [];
  for (const f of [...new Set(candidates)]) {
    const env = readEnvFile(f);
    tried.push(`${f}${env ? '' : '（不存在）'}`);
    if (env && env.OPENAI_API_KEY) return { key: env.OPENAI_API_KEY, source: f, tried };
  }
  if (!envArg && process.env.OPENAI_API_KEY) return { key: process.env.OPENAI_API_KEY, source: '環境變數 OPENAI_API_KEY', tried };
  return { key: null, source: null, tried };
}

// ---------- 合成影像：256x256 灰色 RGB PNG（自行編碼，不需要套件）----------
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(buf) { let c = 0xffffffff; for (const b of buf) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
}
function grayPngB64(w, h, v = 128) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2; // 8-bit RGB
  const row = Buffer.alloc(1 + w * 3, v); row[0] = 0;
  const raw = Buffer.concat(Array.from({ length: h }, () => row));
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]).toString('base64');
}

// ---------- 載入頁面的程式碼 ----------
function loadPage() {
  const ctx = { module: { exports: {} } };
  vm.createContext(ctx);
  for (const id of ['pipeline-core', 'rules-core', 'report-core', 'ui-core']) vm.runInContext(extractScriptById(PAGE, id), ctx);
  const U = ctx.module.exports;
  const actx = { module: { exports: {} } };
  vm.createContext(actx);
  vm.runInContext(extractScriptById(PAGE, 'api-client'), actx);
  const A = actx.module.exports;
  const prompts = JSON.parse(extractScriptById(PAGE, 'pipeline-prompts'));
  return { U, A, prompts };
}

// 與頁面 runImage 相同的組法：UiCore.buildStage*Content → UiCore.stageParams → ApiClient.buildOpenAIRequest
function buildRequests({ U, A, prompts }, maxOut) {
  const b64 = grayPngB64(256, 256);
  const content1 = U.buildStage1Content([b64, b64, b64], prompts.stage1.user);
  const crops = [
    { crop: { key: 'top', box: [0, 0, 256, 256], upperIndex: null, lowerIndex: 0 }, b64 },
    { crop: { key: '0-1', box: [0, 200, 256, 456], upperIndex: 0, lowerIndex: 1 }, b64 },
  ];
  const content2 = U.buildStage2Content(prompts.stage2.user, crops, 'left');
  const out = {};
  for (const [stage, content] of [['stage1', content1], ['stage2', content2]]) {
    const params = U.stageParams(prompts, stage, MODEL, content);
    const req = A.buildOpenAIRequest(params);
    out[stage] = { req: { ...req, max_output_tokens: maxOut }, pageMaxOutput: req.max_output_tokens, nImages: content.filter(b => b.type === 'image').length };
  }
  return out;
}

// 印出用：影像與長文字省略
function describe(req) {
  return JSON.parse(JSON.stringify(req, (k, v) => {
    if (k === 'image_url' && typeof v === 'string') return `<影像已省略：data URL，${v.length} 字元>`;
    if (k === 'instructions' && typeof v === 'string') return `<system prompt，${v.length} 字元>`;
    if (k === 'text' && typeof v === 'string' && v.length > 120) return v.slice(0, 120) + `…（共 ${v.length} 字元）`;
    return v;
  }));
}

// 粗估：文字 4 字元 ≈ 1 token；影像 patches × 1.2；輸出以上限計
function estimateCost(A, req) {
  let chars = (req.instructions || '').length + JSON.stringify(req.text.format.schema).length;
  let imgTokens = 0;
  for (const b of req.input[0].content) {
    if (b.type === 'input_text') chars += b.text.length;
    if (b.type === 'input_image') {
      const s = A.pngSize(b.image_url.slice(b.image_url.indexOf(',') + 1));
      imgTokens += Math.ceil(A.openAIPatches(s.width, s.height) * 1.2);
    }
  }
  const input = Math.ceil(chars / 4) + imgTokens;
  return { input, outputMax: req.max_output_tokens, usd: (input * PRICE.input + req.max_output_tokens * PRICE.output) / 1e6 };
}

async function send(req, key) {
  const res = await fetch(API_URL, {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
    signal: AbortSignal.timeout(15 * 60 * 1000),
  });
  const text = await res.text();
  let body = null;
  try { body = JSON.parse(text); } catch { /* 不是 JSON */ }
  return { httpStatus: res.status, ok: res.ok, body, text };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) { console.log(fs.readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').filter(l => l.startsWith('//')).join('\n')); return 0; }
  const page = loadPage();
  const { A } = page;
  const { key, source, tried } = resolveKey(args.env);
  const say = s => console.log(redactAll(s, key));
  if (key) say(`已讀到 OPENAI_API_KEY（長度 ${key.length}），來源：${source}`);
  else say(`沒有 OPENAI_API_KEY。找過：${tried.join('；') || '（無）'}${args.env ? '' : '；環境變數也沒有'}`);

  const built = buildRequests(page, args.maxOut);
  let total = 0;
  for (const stage of args.stages) {
    const { req, pageMaxOutput, nImages } = built[stage];
    const est = estimateCost(A, req);
    total += est.usd;
    say(`\n=== ${stage}：${nImages} 張 256x256 合成灰圖；頁面的 max_output_tokens 為 ${pageMaxOutput}，這裡改為 ${req.max_output_tokens} ===`);
    say(`估計：輸入約 ${est.input} tokens，輸出最多 ${est.outputMax} tokens，最多約 ${est.usd.toFixed(4)} 美元`);
    if (args.dryRun) say(JSON.stringify(describe(req), null, 2));
  }
  say(`\n全部估計最多約 ${total.toFixed(4)} 美元（價格：輸入 $${PRICE.input}、輸出 $${PRICE.output}／百萬 token；推理 token 算在輸出內）`);
  if (args.dryRun) { say('\n--dry-run：沒有送出任何請求。'); return 0; }
  if (!key) { say('沒有 key，無法送出。請在 repo 根目錄（或主 checkout 根目錄）的 .env 寫入 OPENAI_API_KEY=…，或用 --env 指定。'); return 2; }

  let allOk = true;
  for (const stage of args.stages) {
    const { req } = built[stage];
    say(`\n送出 ${stage}…`);
    let r;
    try { r = await send(req, key); } catch (e) {
      allOk = false;
      say(`${stage}：無法判斷（連線失敗或逾時：${e && e.name}：${e && e.message}）`);
      continue;
    }
    if (r.ok) {
      const b = r.body || {};
      const u = b.usage || {};
      const cost = ((u.input_tokens || 0) * PRICE.input + (u.output_tokens || 0) * PRICE.output) / 1e6;
      const why = b.status === 'incomplete' ? `，原因 ${b.incomplete_details && b.incomplete_details.reason}` : '';
      say(`${stage}：格式被接受（status=${b.status}${why}；model=${b.model}；輸入 ${u.input_tokens}、輸出 ${u.output_tokens}`
        + `（推理 ${u.output_tokens_details && u.output_tokens_details.reasoning_tokens}）tokens，約 ${cost.toFixed(4)} 美元）`);
    } else {
      allOk = false;
      const err = (r.body && r.body.error) || {};
      const kind = r.httpStatus === 400 || r.httpStatus === 422 ? '被拒（請求格式）' : `被拒（不是格式問題，HTTP ${r.httpStatus}）`;
      say(`${stage}：${kind}：${err.type || '未提供 type'}${err.code ? '／' + err.code : ''}${err.param ? '（param：' + err.param + '）' : ''}：${err.message || r.text.slice(0, 300)}`);
    }
  }
  return allOk ? 0 : 1;
}

function redactAll(s, key) {
  // 規則同頁面的 ApiClient.redact，但不截到 300 字（dry-run 輸出很長）
  let out = String(s);
  if (key && key.length >= 4) out = out.split(key).join('[已遮蔽]');
  return out.replace(/sk-ant-[A-Za-z0-9_\-]*/g, '[已遮蔽]').replace(/(?<![A-Za-z])sk-[A-Za-z0-9_\-*.]*/g, '[已遮蔽]');
}

main().then(code => process.exit(code), e => { console.error('錯誤：' + redactAll(e && e.message || e, null)); process.exit(1); });
