#!/usr/bin/env python
"""把 spine-ai-report.html「儲存訓練資料」存出的資料夾匯入訓練資料 Images/。

設計：docs/superpowers/specs/2026-12-14-training-capture-import-design.md（醫師 2026-12-14 核可）。

capture 資料夾（每張影像三個檔，<id> = L|C_<原圖像素雜湊前 8 碼>_<角色>）：
  <id>.png        遮罩後影像
  <id>.json       校正後標註（v2.3；imageInfo 描述這個 PNG）
  ai/<id>.json    AI 輸出（savedAt、sourceSha256、sourcePixelSha256、role、region）

逐張檢查，不符合就拒絕並點名（不會中止整批）：
  - 三個檔齊全；<id>.json 的 imageInfo.sha256／pixelSha256 等於 PNG 本身（r-channel-v1）；有 vertebrae
  - ai/<id>.json 的 sourcePixelSha256 前 8 碼等於 <id> 的 8 碼；role／region／id 與 <id> 一致；savedAt 可解析
排除：
  - 外部測試集：sourcePixelSha256 比 holdout 影像的 r-channel 指紋，sourceSha256 比 holdout 的 image.sha256
    （預設檢查 manifests/ 裡全部 holdout_*.json；任一清單的原圖讀不到、清單不完整或找不到清單 → 整批停止，exit 3）
  - 重複：原圖已在 Images/（像素指紋或檔案雜湊相同）、已匯入過（依先前的匯入紀錄）、同一批同一張原圖出現兩次
匯入：複製到 Images/capture_YYYYMM/CAP<savedAt 的 UTC 時間 14 碼>-<角色>.png／.json（JSON 的 imageInfo.filename 同步改名）。
  AI 輸出留在原 capture 資料夾，不複製進 Images/。
紀錄：endplate_training_data/manifests/capture_import_<YYYYMMDD-HHMMSS>.json（--dry-run 不寫）。

用法：
  python import_training_capture.py <capture 資料夾> [--dry-run] [--holdout <manifest> ...]
                                    [--allowlist-out <新 allowlist>] [--allowlist-in <舊 allowlist>]
exit code：0 完成（含部分跳過或拒絕）；2 參數或環境錯誤（不做任何事）；3 外部測試集檢查失敗（fail closed，不做任何事）；
  4 影像已匯入、紀錄已寫，但新 allowlist 寫不出來（紀錄記 allowlistError）。
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from build_training_allowlist import _file_record, file_sha256
from export_medsam_onnx import HoldoutError, holdout_hashes, rchannel_fingerprint

ROOT = Path(__file__).resolve().parent
ID_RE = re.compile(r'^([LC])_([0-9a-f]{8})_([a-z]+)$')
HASH_RE = re.compile(r'^[0-9a-f]{64}$')
PIXEL_HASH_METHOD = 'r-channel-v1'
PAIRED_EXTS = ('.dcm', '.png', '.jpg', '.jpeg', '.json')   # regenerate_splits 會配對的副檔名＋JSON
HASHED_EXTS = ('.png', '.jpg', '.jpeg')                     # 既有訓練影像：PNG 算像素指紋，其他只算檔案雜湊
SKIP_DIRS = {'_json_backups'}
PROGRESS_EVERY = 50


class UsageError(Exception):
    """參數或環境錯誤：在複製任何檔案之前停止。"""


class Reject(Exception):
    """單張影像不符合，拒絕並點名原因。"""


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------- 雜湊與時間 ----------

def png_pixel_sha256(path: Path) -> str | None:
    """與標註工具／報告頁相同的 r-channel-v1 像素指紋（export_medsam_onnx.rchannel_fingerprint）；
    讀不到、解不開或不是 8-bit → None。用 imdecode 讀，非 ASCII 路徑也能用。"""
    try:
        buf = np.fromfile(str(path), np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return rchannel_fingerprint(cv2.imdecode(buf, cv2.IMREAD_UNCHANGED))


def saved_at_stamp(value) -> str:
    """ai/<id>.json 的 savedAt（toISOString，例如 2026-12-14T01:30:12.345Z）→ UTC 的 YYYYMMDDHHMMSS。"""
    if not isinstance(value, str) or 'T' not in value:
        raise ValueError(f'savedAt 不是 ISO 時間：{value!r}')
    text = value.strip()
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError(f'savedAt 沒有時區：{value!r}')
    return dt.astimezone(timezone.utc).strftime('%Y%m%d%H%M%S')


def _hash(value) -> str | None:
    return value.lower() if isinstance(value, str) and HASH_RE.match(value.lower()) else None


def _load_json(path: Path, what: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise Reject(f'{what} 讀不到或不是 JSON（{type(e).__name__}）') from e
    if not isinstance(data, dict):
        raise Reject(f'{what} 不是 JSON 物件')
    return data


def latest(manifest_dir: Path, pattern: str) -> Path | None:
    found = sorted(Path(manifest_dir).glob(pattern))
    return found[-1] if found else None


# ---------- 逐張檢查 ----------

def candidate_ids(capture_dir: Path) -> list[str]:
    """capture 資料夾頂層 PNG／JSON 與 ai/ 裡 JSON 的主檔名聯集：任何一個檔缺少都能點名。"""
    stems = {p.stem for p in capture_dir.glob('*.png') if p.is_file()}
    stems |= {p.stem for p in capture_dir.glob('*.json') if p.is_file()}
    stems |= {p.stem for p in (capture_dir / 'ai').glob('*.json') if p.is_file()}
    return sorted(stems)


def check_capture(capture_dir: Path, cid: str) -> dict:
    """檢查一張影像的三個檔；通過回傳匯入需要的資訊，否則丟 Reject。"""
    m = ID_RE.match(cid)
    if not m:
        if cid.endswith('.ai'):
            raise Reject('下載退回格式（<id>.ai.json）不支援：請放到 ai/<id>.json')
        raise Reject('檔名不是 <部位>_<8 碼雜湊>_<角色> 格式')
    region, prefix, role = m.groups()
    png, js, ai = capture_dir / f'{cid}.png', capture_dir / f'{cid}.json', capture_dir / 'ai' / f'{cid}.json'
    missing = [name for name, p in ((f'{cid}.png', png), (f'{cid}.json', js), (f'ai/{cid}.json', ai)) if not p.is_file()]
    if missing:
        raise Reject('缺檔：' + '、'.join(missing))

    corrected = _load_json(js, f'{cid}.json')
    info = corrected.get('imageInfo')
    if not isinstance(info, dict):
        raise Reject(f'{cid}.json 沒有 imageInfo')
    if not isinstance(corrected.get('vertebrae'), list):
        raise Reject(f'{cid}.json 沒有 vertebrae 陣列（regenerate_splits 不會收）')
    png_sha = file_sha256(png)
    png_pixel = png_pixel_sha256(png)
    if png_pixel is None:
        raise Reject(f'{cid}.png 無法解碼或不是 8-bit')
    if _hash(info.get('sha256')) != png_sha:
        raise Reject(f'{cid}.json 的 imageInfo.sha256 與 PNG 不符')
    method = info.get('pixelHashMethod')
    if method not in (None, PIXEL_HASH_METHOD):
        raise Reject(f'{cid}.json 的 pixelHashMethod 不是 {PIXEL_HASH_METHOD}')
    if _hash(info.get('pixelSha256')) != png_pixel:
        raise Reject(f'{cid}.json 的 imageInfo.pixelSha256 與 PNG 不符')

    meta = _load_json(ai, f'ai/{cid}.json')
    source_pixel = _hash(meta.get('sourcePixelSha256'))
    if not source_pixel:
        raise Reject(f'ai/{cid}.json 沒有 sourcePixelSha256（無法排除外部測試集）')
    if source_pixel[:8] != prefix:
        raise Reject(f'ai/{cid}.json 的 sourcePixelSha256 前 8 碼與 <id> 不符')
    raw_sha = meta.get('sourceSha256')
    source_sha = _hash(raw_sha)
    if raw_sha is not None and not source_sha:
        raise Reject(f'ai/{cid}.json 的 sourceSha256 格式錯誤')
    if meta.get('role') != role:
        raise Reject(f'ai/{cid}.json 的 role 與 <id> 不符')
    if meta.get('region') not in (None, region):
        raise Reject(f'ai/{cid}.json 的 region 與 <id> 不符')
    if meta.get('id') not in (None, cid):
        raise Reject(f'ai/{cid}.json 的 id 與檔名不符')
    try:
        stamp = saved_at_stamp(meta.get('savedAt'))
    except ValueError as e:
        raise Reject(f'ai/{cid}.json 的 savedAt 無法解析') from e
    return {'id': cid, 'region': region, 'role': role, 'savedAt': meta.get('savedAt'), 'stamp': stamp,
            'month': stamp[:6], 'new_stem': f'CAP{stamp}-{role}', 'png': png, 'corrected': corrected,
            'png_sha256': png_sha, 'png_pixel': png_pixel, 'source_json_sha256': file_sha256(js),
            'sourcePixelSha256': source_pixel, 'sourceSha256': source_sha}


# ---------- 既有資料 ----------

def previous_imports(manifest_dir: Path) -> set[str]:
    """先前匯入紀錄裡已匯入的 sourcePixelSha256。紀錄讀不到或格式不對 → UsageError（不能確定有沒有重複）。"""
    sources = set()
    for path in sorted(Path(manifest_dir).glob('capture_import_*.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as e:
            raise UsageError(f'先前的匯入紀錄 {path.name} 讀不到（{type(e).__name__}），無法判斷是否重複匯入') from e
        entries = data.get('entries') if isinstance(data, dict) else None
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise UsageError(f'先前的匯入紀錄 {path.name} 格式不對（entries 要是物件陣列），無法判斷是否重複匯入')
        for e in entries:
            if e.get('status') == 'imported' and e.get('sourcePixelSha256'):
                sources.add(str(e['sourcePixelSha256']).lower())
    return sources


def existing_training_hashes(root: Path, images_dir: Path) -> tuple[set[str], set[str]]:
    """Images/ 既有影像的 (像素指紋, 檔案雜湊)，跳過 _json_backups/。
    capture_*/ 裡先前匯入的 CAP PNG 也算：有人把匯入過的 CAP 影像再拿去報告頁重存時，它就是新 capture 的原圖。"""
    files = []
    for p in sorted(images_dir.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in HASHED_EXTS:
            continue
        rel = p.relative_to(images_dir).parts
        if any(part in SKIP_DIRS for part in rel[:-1]):
            continue
        files.append(p)
    pixels, shas = set(), set()
    total = len(files)
    log(f'掃描既有訓練影像：{total} 個檔（Images/）')
    for i, p in enumerate(files, start=1):
        try:
            shas.add(file_sha256(p))
        except OSError:
            log(f'  警告：讀不到 {p.relative_to(root).as_posix()}，略過')
            continue
        if p.suffix.lower() == '.png':
            fp = png_pixel_sha256(p)
            if fp:
                pixels.add(fp)
        if i % PROGRESS_EVERY == 0 or i == total:
            log(f'  掃描進度 {i}/{total}')
    return pixels, shas


# ---------- 寫檔 ----------

def _unique_record_path(manifest_dir: Path, now: str) -> Path:
    path = manifest_dir / f'capture_import_{now}.json'
    n = 2
    while path.exists():
        path = manifest_dir / f'capture_import_{now}-{n}.json'
        n += 1
    return path


def copy_pair(c: dict, root: Path, images_dir: Path) -> dict:
    """複製 PNG（位元組不變）並寫改名後的 JSON；任何一步失敗都清掉這次寫出的檔。"""
    out_dir = images_dir / f"capture_{c['month']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_out, js_out = out_dir / f"{c['new_stem']}.png", out_dir / f"{c['new_stem']}.json"
    data = copy.deepcopy(c['corrected'])
    data['imageInfo']['filename'] = png_out.name
    written = []
    try:
        shutil.copyfile(c['png'], png_out)
        written.append(png_out)
        if file_sha256(png_out) != c['png_sha256']:
            raise OSError('複製後的 PNG 雜湊不符')
        js_out.write_bytes(json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8'))
        written.append(js_out)
    except OSError:
        for p in written:
            p.unlink(missing_ok=True)
        raise
    return {'png': png_out.relative_to(root).as_posix(), 'json': js_out.relative_to(root).as_posix(),
            'json_sha256': file_sha256(js_out)}


def _write_json(path: Path, data) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def build_allowlist(old: dict, old_path: Path, imported: list[dict], root: Path, record_name: str) -> dict:
    """舊 allowlist ＋ 這批匯入的影像與 JSON（regenerate_splits.filter_pairs_by_allowlist 可直接使用）。"""
    new = copy.deepcopy(old)
    added = []
    for e in sorted(imported, key=lambda x: x['new_stem']):
        added.append({
            'stem': e['new_stem'],
            'image': _file_record(root, e['target']['png']),
            'annotation': _file_record(root, e['target']['json']),
            'selection': {'source': 'capture_import', 'import_record': record_name, 'capture_id': e['id']},
            'review': {'status': 'capture_import', 'reason': '', 'note': '醫師於 spine-ai-report.html 校正',
                       'reviewed_at': e['savedAt']},
        })
    new['entries'] = list(old['entries']) + added
    new['created_at'] = datetime.now(timezone.utc).isoformat()
    derived = dict(new.get('derived_from') or {})
    derived.setdefault('allowlist', old_path.name)
    derived['capture_imports'] = list(derived.get('capture_imports') or []) + [record_name]
    new['derived_from'] = derived
    summary = dict(new.get('summary') or {})
    summary['selected'] = len(new['entries'])
    summary['capture_imported'] = int(summary.get('capture_imported', 0)) + len(added)
    new['summary'] = summary
    return new


# ---------- 主流程 ----------

def _resolve_allowlist(manifest_dir: Path, allowlist_in, allowlist_out) -> tuple[Path | None, dict | None, Path | None]:
    if allowlist_out is None:
        if allowlist_in is not None:
            raise UsageError('--allowlist-in 要搭配 --allowlist-out')
        return None, None, None
    out = Path(allowlist_out)
    src = Path(allowlist_in) if allowlist_in is not None else latest(manifest_dir, 'training_allowlist_*.json')
    if src is None or not src.is_file():
        raise UsageError('找不到舊的 training allowlist（用 --allowlist-in 指定）')
    if out.exists():
        raise UsageError(f'--allowlist-out 已存在，不覆蓋：{out.name}')
    ancestor = out.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise UsageError(f'--allowlist-out 的上層路徑不是資料夾，寫不出來：{ancestor.name}')
    if out.resolve() == src.resolve():
        raise UsageError('--allowlist-out 不可與舊 allowlist 相同')
    try:
        old = json.loads(src.read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise UsageError(f'舊 allowlist 讀不到（{src.name}：{type(e).__name__}）') from e
    if not isinstance(old, dict) or old.get('version') != '1.0' or not isinstance(old.get('entries'), list):
        raise UsageError(f'舊 allowlist 格式不符（需要 version 1.0 與 entries）：{src.name}')
    return src, old, out


def run(capture_dir, *, root=ROOT, holdout=None, allowlist_in=None, allowlist_out=None,
        dry_run: bool = False, now: str | None = None) -> dict:
    root = Path(root).resolve()
    images_dir = root / 'Images'
    manifest_dir = root / 'endplate_training_data' / 'manifests'
    capture_dir = Path(capture_dir)
    if not capture_dir.is_dir():
        raise UsageError('capture 資料夾不存在')
    capture_dir = capture_dir.resolve()
    if capture_dir == images_dir or images_dir in capture_dir.parents:
        raise UsageError('capture 資料夾不可放在 Images/ 裡（regenerate_splits 會直接掃到，跳過外部測試集檢查）')
    allow_src, allow_old, allow_out = _resolve_allowlist(manifest_dir, allowlist_in, allowlist_out)
    prev_sources = previous_imports(manifest_dir)

    # 外部測試集：先載入，失敗就整批停止（任何檔案都還沒動）
    # 預設檢查 manifests/ 裡全部 holdout_*.json（2026-12-14 修訂）；--holdout 可重複，只檢查指定的清單
    if holdout:
        holdout_paths = [Path(p) for p in ([holdout] if isinstance(holdout, (str, Path)) else holdout)]
    else:
        holdout_paths = sorted(manifest_dir.glob('holdout_*.json'))
    if not holdout_paths:
        raise HoldoutError(f'找不到外部測試集清單（{manifest_dir.name}/holdout_*.json）；用 --holdout 指定')
    hold = holdout_hashes(paths=holdout_paths)
    if holdout and len(hold['manifests']) != len(holdout_paths):
        raise HoldoutError('--holdout 指定的檔案有不是外部測試集清單的（kind 不是 holdout）')
    log(f'外部測試集：{", ".join(hold["manifests"])}（{len(hold["files"])} 個檔案雜湊、{len(hold["pixels"])} 個像素指紋）')

    ids = candidate_ids(capture_dir)
    total = len(ids)
    log(f'capture 資料夾：{total} 張候選影像')
    entries: dict[str, dict] = {}
    checked: dict[str, dict] = {}   # 通過格式檢查的全部影像
    ok: dict[str, dict] = {}        # 其中還沒被排除的
    for i, cid in enumerate(ids, start=1):
        try:
            c = check_capture(capture_dir, cid)
        except Reject as e:
            entries[cid] = {'id': cid, 'status': 'rejected', 'reason': str(e)}
            log(f'[檢查 {i}/{total}] {cid}：拒絕（{e}）')
            continue
        ok[cid] = checked[cid] = c
        log(f'[檢查 {i}/{total}] {cid}：通過')

    def mark(c, status, reason):
        entries[c['id']] = {'id': c['id'], 'status': status, 'reason': reason}
        ok.pop(c['id'], None)

    for c in list(ok.values()):
        if c['sourcePixelSha256'] in hold['pixels']:
            mark(c, 'holdout', f"原圖像素指紋在外部測試集（{hold['pixels'][c['sourcePixelSha256']]}）")
        elif c['sourceSha256'] and c['sourceSha256'] in hold['files']:
            mark(c, 'holdout', f"原圖檔案雜湊在外部測試集（{hold['files'][c['sourceSha256']]}）")
        elif c['png_pixel'] in hold['pixels'] or c['png_sha256'] in hold['files']:
            mark(c, 'holdout', '遮罩後影像與外部測試集相同')
        elif c['sourcePixelSha256'] in prev_sources:
            mark(c, 'already_imported', '同一張原圖已在先前的匯入紀錄')

    if ok:
        pixels, shas = existing_training_hashes(root, images_dir)
        for c in list(ok.values()):
            if c['sourcePixelSha256'] in pixels or (c['sourceSha256'] and c['sourceSha256'] in shas):
                mark(c, 'duplicate', '同一張原圖已在 Images/ 訓練資料')

    for key, label in (('sourcePixelSha256', '同一張原圖在這批出現 {n} 次'), ('new_stem', '新主檔名 {k} 重複')):
        groups = defaultdict(list)
        for c in ok.values():
            groups[c[key]].append(c)
        for k, members in groups.items():
            if len(members) > 1:
                names = '、'.join(sorted(m['id'] for m in members))
                for c in members:
                    mark(c, 'rejected', label.format(n=len(members), k=k) + f'（{names}）')

    for c in list(ok.values()):
        out_dir = images_dir / f"capture_{c['month']}"
        clash = [ext for ext in PAIRED_EXTS if (out_dir / f"{c['new_stem']}{ext}").exists()]
        if clash:
            mark(c, 'rejected', f"Images/capture_{c['month']}/ 已有 {c['new_stem']}（{'、'.join(clash)}），不覆蓋")

    now = now or datetime.now().strftime('%Y%m%d-%H%M%S')
    record_path = None if dry_run else _unique_record_path(manifest_dir, now)
    todo = sorted(ok.values(), key=lambda x: x['id'])
    for i, c in enumerate(todo, start=1):
        entry = {'id': c['id'], 'status': 'imported', 'reason': None}
        if dry_run:
            entry['target'] = {'png': f"Images/capture_{c['month']}/{c['new_stem']}.png",
                               'json': f"Images/capture_{c['month']}/{c['new_stem']}.json"}
            log(f"[匯入 {i}/{len(todo)}] {c['id']} → {c['new_stem']}（dry-run，未複製）")
        else:
            try:
                written = copy_pair(c, root, images_dir)
            except OSError as e:
                entries[c['id']] = {'id': c['id'], 'status': 'rejected', 'reason': f'寫檔失敗（{type(e).__name__}）'}
                log(f"[匯入 {i}/{len(todo)}] {c['id']}：寫檔失敗（{type(e).__name__}），已清掉這張寫出的檔")
                continue
            entry['target'] = {'png': written['png'], 'json': written['json']}
            entry['json_sha256'] = written['json_sha256']
            log(f"[匯入 {i}/{len(todo)}] {c['id']} → {written['png']}")
        entries[c['id']] = entry

    # 補齊每筆的新舊檔名與雜湊（格式檢查沒過的沒有雜湊）
    out_entries = []
    for cid in ids:
        e = entries[cid]
        c = checked.get(cid)
        e.setdefault('target', None)
        e['old'] = {'png': f'{cid}.png', 'json': f'{cid}.json'}
        e['ai'] = f'ai/{cid}.json'
        if c:
            e.update(role=c['role'], region=c['region'], savedAt=c['savedAt'], new_stem=c['new_stem'],
                     png_sha256=c['png_sha256'], source_json_sha256=c['source_json_sha256'],
                     sourcePixelSha256=c['sourcePixelSha256'], sourceSha256=c['sourceSha256'])
        out_entries.append(e)

    counts = {'imported': 0, 'skipped': 0, 'rejected': 0, 'holdout': 0}
    for e in out_entries:
        s = e['status']
        counts['skipped' if s in ('duplicate', 'already_imported') else s] += 1
    log(f"結果：匯入 {counts['imported']}、跳過（重複／已匯入）{counts['skipped']}、"
        f"外部測試集 {counts['holdout']}、拒絕 {counts['rejected']}")

    result = {'version': '1.0', 'kind': 'capture_import', 'created_at': datetime.now().isoformat(timespec='seconds'),
              'capture_dir': str(capture_dir), 'holdout_manifests': [p.name for p in holdout_paths],
              'holdout_names': hold['manifests'], 'dry_run': dry_run, 'counts': counts, 'entries': out_entries,
              'allowlist_in': allow_src.name if allow_src else None, 'allowlist_out': None}
    if dry_run:
        log('[dry-run] 沒有複製檔案、沒有寫匯入紀錄' + ('與 allowlist' if allow_out else '') + '。')
        result['record'] = None
        return result

    # 先寫匯入紀錄（影像已複製，紀錄一定要留），再寫 allowlist；allowlist 失敗時把錯誤補記進紀錄
    imported = [e for e in out_entries if e['status'] == 'imported']
    manifest_dir.mkdir(parents=True, exist_ok=True)
    _write_json(record_path, result)
    result['record'] = str(record_path)
    log(f'匯入紀錄：{record_path.relative_to(root).as_posix()}')
    if allow_out is not None:
        if imported:
            try:
                allow = build_allowlist(allow_old, allow_src, imported, root, record_path.name)
                allow_out.parent.mkdir(parents=True, exist_ok=True)
                _write_json(allow_out, allow)
            except OSError as e:
                result['allowlistError'] = f'{type(e).__name__}: {e}'
                _write_json(record_path, {k: v for k, v in result.items() if k != 'record'})
                log(f'錯誤：新 allowlist 寫不出來（{type(e).__name__}）。影像已匯入、匯入紀錄已保留（記有 allowlistError）；'
                    '修正後請另外重建 allowlist。')
                return result
            result['allowlist_out'] = str(allow_out)
            _write_json(record_path, {k: v for k, v in result.items() if k != 'record'})
            log(f"新 allowlist：{allow_out.name}（舊 {len(allow_old['entries'])} ＋ 新 {len(imported)} 筆；舊檔未修改）")
        else:
            log('沒有新匯入的影像，不寫 allowlist。')
    return result


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('capture_dir', type=Path, help='「儲存訓練資料」選的資料夾')
    parser.add_argument('--dry-run', action='store_true', help='只列出結果，不複製、不寫紀錄與 allowlist')
    parser.add_argument('--holdout', type=Path, action='append',
                        help='外部測試集清單，可重複指定；預設檢查 manifests/ 裡全部 holdout_*.json')
    parser.add_argument('--allowlist-out', type=Path, help='寫出新的 allowlist（舊 allowlist ＋ 這批匯入），不改舊檔')
    parser.add_argument('--allowlist-in', type=Path, help='舊 allowlist；預設 manifests/ 裡檔名排序最後的 training_allowlist_*.json')
    parser.add_argument('--root', type=Path, default=ROOT, help=argparse.SUPPRESS)   # 測試用：專案根目錄
    args = parser.parse_args(argv)
    try:
        result = run(args.capture_dir, root=args.root, holdout=args.holdout, allowlist_in=args.allowlist_in,
            allowlist_out=args.allowlist_out, dry_run=args.dry_run)
    except UsageError as e:
        print(f'錯誤：{e}（沒有匯入任何影像）', file=sys.stderr, flush=True)
        return 2
    except HoldoutError as e:
        print(f'停止：外部測試集檢查失敗，沒有匯入任何影像。{e}', file=sys.stderr, flush=True)
        return 3
    if result.get('allowlistError'):
        print(f"錯誤：新 allowlist 沒有寫成（{result['allowlistError']}）；影像已匯入，匯入紀錄已保留。", file=sys.stderr, flush=True)
        return 4
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
