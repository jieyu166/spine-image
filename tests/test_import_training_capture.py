"""import_training_capture.py：把「儲存訓練資料」資料夾安全匯入 Images/（全部用合成影像與 tmp_path）。"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import export_medsam_onnx as ex
import import_training_capture as itc
import regenerate_splits as splits
from train_vertebra_model_cv import extract_group_id

SAVED_AT = '2026-12-14T01:30:12.345Z'          # UTC → CAP20261214013012
STEM_TIME = '20261214013012'


# ---------- 合成資料 ----------

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rpix(gray: np.ndarray) -> str:
    return _sha(f'{gray.shape[0]}x{gray.shape[1]}:'.encode() + np.ascontiguousarray(gray).tobytes())


def _source(seed: int, shape=(24, 32), gray=None):
    """合成「原圖」：灰階 8-bit PNG 的位元組、像素雜湊（r-channel-v1）、檔案雜湊。gray 指定時用它的像素。"""
    if gray is None:
        gray = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    png = cv2.imencode('.png', gray)[1].tobytes()
    return {'gray': gray, 'png': png, 'sha256': _sha(png), 'pixel': _rpix(gray)}


def make_capture(folder: Path, seed: int, role: str = 'flexion', region: str = 'L', saved_at: str = SAVED_AT,
                 resaved: bool = False, gray=None):
    """依 spine-ai-report.html 的格式寫 <id>.png、<id>.json、ai/<id>.json；回傳 id 與原圖資訊。"""
    src = _source(seed, gray=gray)
    cid = f"{region}_{src['pixel'][:8]}_{role}"
    masked = src['gray'].copy()
    masked[:4, :6] = 0                                          # 遮罩區塗黑
    bgra = cv2.cvtColor(masked, cv2.COLOR_GRAY2BGRA)            # canvas toBlob 存成 RGBA
    png = cv2.imencode('.png', bgra)[1].tobytes()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{cid}.png').write_bytes(png)
    info = {'filename': f'{cid}.png', 'width': 32, 'height': 24, 'size': len(png), 'lastModified': None,
            'sha256': _sha(png), 'pixelSha256': _rpix(masked), 'pixelHashMethod': 'r-channel-v1'}
    if not resaved:                                             # 標註工具重存後沒有 source 欄位、exportDate 換新
        info.update(sourceSha256=src['sha256'], sourcePixelSha256=src['pixel'])
    corrected = {'version': '2.3', 'spineType': region, 'exportDate': '2026-12-15T00:00:00.000Z' if resaved else saved_at,
                 'imageInfo': info, 'vertebrae': [{'name': 'L1', 'points': []}]}
    (folder / f'{cid}.json').write_text(json.dumps(corrected, indent=2), encoding='utf-8')
    ai = {'format': 'spine-ai-training-ai/2', 'id': cid, 'region': region, 'mode': 'dynamic', 'role': role,
          'savedAt': saved_at, 'sourceSha256': src['sha256'], 'sourcePixelSha256': src['pixel'],
          'image': {'file': f'{cid}.png', 'sha256': info['sha256'], 'pixelSha256': info['pixelSha256']}}
    (folder / 'ai').mkdir(exist_ok=True)
    (folder / 'ai' / f'{cid}.json').write_text(json.dumps(ai, indent=2), encoding='utf-8')
    return {'id': cid, 'src': src, 'png': png}


def write_holdout(manifest_dir: Path, holdout_dir: Path, sources, name='holdout_20990101', extra_entries=()):
    """外部測試集清單：每個 source 寫成 PNG（entries[].image.path／sha256）。"""
    holdout_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, src in enumerate(sources):
        p = holdout_dir / f'h{i}.png'
        p.write_bytes(src['png'])
        entries.append({'stem': f'h{i}', 'group': None, 'image': {'path': str(p), 'sha256': src['sha256']}})
    entries.extend(extra_entries)
    path = manifest_dir / f'{name}.json'
    path.write_text(json.dumps({'version': '1.0', 'kind': 'holdout', 'name': name, 'source_dir': str(holdout_dir),
                                'groups': [], 'entries': entries}), encoding='utf-8')
    return path


@pytest.fixture
def env(tmp_path):
    root = tmp_path / 'repo'
    images = root / 'Images'
    manifests = root / 'endplate_training_data' / 'manifests'
    images.mkdir(parents=True)
    write_holdout(manifests, tmp_path / 'holdout_imgs', [_source(999)])   # 與任何 capture 無關的外部測試集
    return {'root': root, 'images': images, 'manifests': manifests, 'capture': tmp_path / 'capture', 'tmp': tmp_path}


def run_main(env, *extra):
    return itc.main([str(env['capture']), '--root', str(env['root']), *extra])


def records(env):
    return sorted(env['manifests'].glob('capture_import_*.json'))


def status_of(record_path):
    data = json.loads(record_path.read_text(encoding='utf-8'))
    return {e['id']: (e['status'], e.get('reason')) for e in data['entries']}


# ---------- 雜湊與時間 ----------

def test_pixel_hash_equals_page_rchannel_v1(tmp_path):
    rgb = np.random.default_rng(1).integers(0, 256, (5, 7, 3), dtype=np.uint8)   # R、G、B 各不相同
    bgra = np.dstack([rgb[..., 2], rgb[..., 1], rgb[..., 0], np.full((5, 7), 255, np.uint8)])
    p = tmp_path / '中文路徑.png'
    p.write_bytes(cv2.imencode('.png', bgra)[1].tobytes())
    want = _sha(b'5x7:' + np.ascontiguousarray(rgb[..., 0]).tobytes())   # JS：`${h}x${w}:` + R 通道
    assert itc.png_pixel_sha256(p) == want
    assert ex.rchannel_fingerprint(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)) == want


def test_pixel_hash_rejects_16bit(tmp_path):
    p = tmp_path / 'x.png'
    p.write_bytes(cv2.imencode('.png', np.arange(12, dtype=np.uint16).reshape(3, 4) * 1000)[1].tobytes())
    assert itc.png_pixel_sha256(p) is None


def test_saved_at_maps_to_utc_14_digits():
    assert itc.saved_at_stamp(SAVED_AT) == STEM_TIME
    assert itc.saved_at_stamp('2026-12-14T09:30:12+08:00') == STEM_TIME
    for bad in (None, '', 'yesterday', '2026-12-14'):
        with pytest.raises(ValueError):
            itc.saved_at_stamp(bad)


# ---------- 匯入 ----------

def test_happy_path_imports_renames_and_rewrites_filename(env):
    a = make_capture(env['capture'], 1, 'flexion')
    b = make_capture(env['capture'], 2, 'extension')
    before = {p: p.read_bytes() for p in env['capture'].rglob('*') if p.is_file()}

    assert run_main(env) == 0

    out = env['images'] / 'capture_202612'
    for cap, role in ((a, 'flexion'), (b, 'extension')):
        stem = f'CAP{STEM_TIME}-{role}'
        png, js = out / f'{stem}.png', out / f'{stem}.json'
        assert png.read_bytes() == cap['png']
        data = json.loads(js.read_text(encoding='utf-8'))
        assert data['imageInfo']['filename'] == f'{stem}.png'
        assert data['imageInfo']['sha256'] == _sha(png.read_bytes())       # 標註工具仍可直接配對
        assert data['vertebrae'] == [{'name': 'L1', 'points': []}]
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [f'CAP{STEM_TIME}-flexion.png', f'CAP{STEM_TIME}-flexion.json',
         f'CAP{STEM_TIME}-extension.png', f'CAP{STEM_TIME}-extension.json'])   # AI 輸出不進 Images/
    assert {p: p.read_bytes() for p in env['capture'].rglob('*') if p.is_file()} == before   # capture 原封不動

    [rec] = records(env)
    data = json.loads(rec.read_text(encoding='utf-8'))
    assert data['kind'] == 'capture_import'
    by_id = {e['id']: e for e in data['entries']}
    e = by_id[a['id']]
    assert e['status'] == 'imported'
    assert e['target']['png'] == f'Images/capture_202612/CAP{STEM_TIME}-flexion.png'
    assert e['target']['json'] == f'Images/capture_202612/CAP{STEM_TIME}-flexion.json'
    assert e['png_sha256'] == _sha(a['png'])
    assert e['json_sha256'] == _sha((out / f'CAP{STEM_TIME}-flexion.json').read_bytes())
    assert e['sourcePixelSha256'] == a['src']['pixel']
    assert e['ai'] == f"ai/{a['id']}.json"


def test_imported_pairs_are_scanned_by_regenerate_splits(env, monkeypatch):
    make_capture(env['capture'], 1, 'flexion')
    assert run_main(env) == 0
    monkeypatch.setattr(splits, 'ROOT', env['root'])
    monkeypatch.setattr(splits, 'IMAGES_DIR', env['images'])
    pairs, summary = splits.scan_samples()
    assert [p[0] for p in pairs] == [f'Images/capture_202612/CAP{STEM_TIME}-flexion.png']
    assert summary['missing_image'] == 0 and summary['missing_json'] == 0


def test_annotation_tool_resaved_json_still_passes(env):
    cap = make_capture(env['capture'], 3, 'neutral', region='C', resaved=True)
    assert run_main(env) == 0
    [rec] = records(env)
    assert status_of(rec)[cap['id']] == ('imported', None)


def test_holdout_match_by_pixel_hash_is_excluded(env):
    cap = make_capture(env['capture'], 4)
    bgr = cv2.imencode('.png', cv2.cvtColor(cap['src']['gray'], cv2.COLOR_GRAY2BGR))[1].tobytes()
    same_pixels = {'png': bgr, 'sha256': _sha(bgr)}                 # 像素相同、檔案雜湊不同
    assert same_pixels['sha256'] != cap['src']['sha256']
    write_holdout(env['manifests'], env['tmp'] / 'h2', [same_pixels], name='holdout_20991231')
    assert run_main(env) == 0
    [rec] = records(env)
    status, reason = status_of(rec)[cap['id']]
    assert status == 'holdout' and '像素' in reason
    assert not (env['images'] / 'capture_202612').exists()


def test_holdout_match_by_file_sha256_is_excluded(env):
    cap = make_capture(env['capture'], 5)
    other = _source(55)
    ai_path = env['capture'] / 'ai' / f"{cap['id']}.json"
    ai = json.loads(ai_path.read_text(encoding='utf-8'))
    ai['sourceSha256'] = other['sha256']                       # 只有檔案雜湊相符
    ai_path.write_text(json.dumps(ai), encoding='utf-8')
    write_holdout(env['manifests'], env['tmp'] / 'h2', [other], name='holdout_20991231')
    assert run_main(env) == 0
    [rec] = records(env)
    assert status_of(rec)[cap['id']][0] == 'holdout'
    assert not (env['images'] / 'capture_202612').exists()


def test_default_checks_all_holdout_manifests_match_only_in_older(env):
    cap = make_capture(env['capture'], 23)
    write_holdout(env['manifests'], env['tmp'] / 'h_old', [cap['src']], name='holdout_20980101')   # 比 20990101 舊
    assert run_main(env) == 0
    [rec] = records(env)
    status, reason = status_of(rec)[cap['id']]
    assert status == 'holdout' and 'holdout_20980101' in reason
    assert not (env['images'] / 'capture_202612').exists()
    data = json.loads(rec.read_text(encoding='utf-8'))
    assert data['holdout_manifests'] == ['holdout_20980101.json', 'holdout_20990101.json']


def test_default_fails_closed_when_older_manifest_is_unreadable(env):
    make_capture(env['capture'], 24)
    holdout_dir = env['tmp'] / 'h_old'
    write_holdout(env['manifests'], holdout_dir, [], name='holdout_20980101', extra_entries=[
        {'image': {'path': str(holdout_dir / 'gone.png'), 'sha256': 'ab' * 32}}])
    assert run_main(env) == 3
    assert records(env) == [] and not (env['images'] / 'capture_202612').exists()


def test_repeated_holdout_option_restricts_to_given_manifests(env):
    a = make_capture(env['capture'], 25, 'flexion')
    b = make_capture(env['capture'], 26, 'extension')
    pa = write_holdout(env['tmp'] / 'm1', env['tmp'] / 'h_a', [a['src']], name='holdout_a')
    pb = write_holdout(env['tmp'] / 'm2', env['tmp'] / 'h_b', [b['src']], name='holdout_b')
    holdout_dir = env['tmp'] / 'h_bad'                         # manifests/ 裡壞掉的清單：有指定時不讀
    write_holdout(env['manifests'], holdout_dir, [], name='holdout_20980101', extra_entries=[
        {'image': {'path': str(holdout_dir / 'gone.png'), 'sha256': 'ab' * 32}}])
    assert run_main(env, '--holdout', str(pa), '--holdout', str(pb)) == 0
    st = status_of(records(env)[0])
    assert st[a['id']][0] == 'holdout' and st[b['id']][0] == 'holdout'


def test_explicit_holdout_manifest_is_used(env):
    cap = make_capture(env['capture'], 4)
    path = write_holdout(env['tmp'] / 'elsewhere', env['tmp'] / 'h2', [cap['src']], name='holdout_custom')
    assert run_main(env, '--holdout', str(path)) == 0
    [rec] = records(env)
    assert status_of(rec)[cap['id']][0] == 'holdout'


@pytest.mark.parametrize('case', ['missing_image', 'not_png', 'no_sha', 'no_manifest', 'bad_path'])
def test_holdout_problems_fail_closed(env, case):
    make_capture(env['capture'], 6)
    for p in env['manifests'].glob('holdout_*.json'):
        p.unlink()
    holdout_dir = env['tmp'] / 'h3'
    if case == 'missing_image':
        write_holdout(env['manifests'], holdout_dir, [], extra_entries=[
            {'image': {'path': str(holdout_dir / 'gone.png'), 'sha256': 'ab' * 32}}])
    elif case == 'not_png':
        jpg = holdout_dir / 'x.jpg'
        holdout_dir.mkdir(parents=True)
        jpg.write_bytes(b'not really')
        write_holdout(env['manifests'], holdout_dir, [], extra_entries=[{'image': {'path': str(jpg), 'sha256': 'cd' * 32}}])
    elif case == 'no_sha':
        write_holdout(env['manifests'], holdout_dir, [], extra_entries=[{'image': {'path': 'x.png'}}])
    args = ('--holdout', str(env['tmp'] / 'nope.json')) if case == 'bad_path' else ()
    assert run_main(env, *args) == 3
    assert not (env['images'] / 'capture_202612').exists()
    assert records(env) == []


def test_duplicate_of_existing_training_image_is_skipped(env):
    cap = make_capture(env['capture'], 7)
    old = env['images'] / '202607'
    old.mkdir()
    gray = cap['src']['gray']
    (old / 'case01.png').write_bytes(cv2.imencode('.png', cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))[1].tobytes())  # 同像素、不同檔
    backups = env['images'] / '_json_backups'
    backups.mkdir()
    (backups / 'junk.png').write_bytes(b'not an image')         # 備份資料夾不掃
    assert run_main(env) == 0
    [rec] = records(env)
    assert status_of(rec)[cap['id']][0] == 'duplicate'
    assert not (env['images'] / 'capture_202612').exists()


def test_already_imported_is_skipped(env):
    cap = make_capture(env['capture'], 8)
    assert itc.run(env['capture'], root=env['root'], now='20261214-100000') ['counts']['imported'] == 1
    result = itc.run(env['capture'], root=env['root'], now='20261214-100001')
    assert result['counts'] == {'imported': 0, 'skipped': 1, 'rejected': 0, 'holdout': 0}
    second = env['manifests'] / 'capture_import_20261214-100001.json'
    assert status_of(second)[cap['id']][0] == 'already_imported'


def test_record_name_never_overwrites(env):
    make_capture(env['capture'], 8)
    itc.run(env['capture'], root=env['root'], now='20261214-100000')
    itc.run(env['capture'], root=env['root'], now='20261214-100000')
    assert len(records(env)) == 2


@pytest.mark.parametrize('case', ['missing_ai', 'missing_png', 'missing_json', 'sha_mismatch', 'pixel_mismatch',
                                  'prefix_mismatch', 'no_source_pixel', 'role_mismatch', 'bad_saved_at', 'no_vertebrae'])
def test_invalid_entries_are_rejected_not_fatal(env, case):
    good = make_capture(env['capture'], 10, 'flexion')
    bad = make_capture(env['capture'], 11, 'extension')
    c = env['capture']
    ai_path, js_path, png_path = c / 'ai' / f"{bad['id']}.json", c / f"{bad['id']}.json", c / f"{bad['id']}.png"
    ai = json.loads(ai_path.read_text(encoding='utf-8'))
    js = json.loads(js_path.read_text(encoding='utf-8'))
    if case == 'missing_ai':
        ai_path.unlink()
    elif case == 'missing_png':
        png_path.unlink()
    elif case == 'missing_json':
        js_path.unlink()
    elif case == 'sha_mismatch':
        js['imageInfo']['sha256'] = '0' * 64
    elif case == 'pixel_mismatch':
        js['imageInfo']['pixelSha256'] = '0' * 64
    elif case == 'prefix_mismatch':
        ai['sourcePixelSha256'] = _source(77)['pixel']
    elif case == 'no_source_pixel':
        del ai['sourcePixelSha256']
    elif case == 'role_mismatch':
        ai['role'] = 'flexion'
    elif case == 'bad_saved_at':
        ai['savedAt'] = 'not a date'
    elif case == 'no_vertebrae':
        del js['vertebrae']
    if ai_path.exists():
        ai_path.write_text(json.dumps(ai), encoding='utf-8')
    if js_path.exists():
        js_path.write_text(json.dumps(js), encoding='utf-8')

    assert run_main(env) == 0
    [rec] = records(env)
    st = status_of(rec)
    assert st[good['id']] == ('imported', None)
    assert st[bad['id']][0] == 'rejected' and st[bad['id']][1]
    assert not (env['images'] / 'capture_202612' / f'CAP{STEM_TIME}-extension.png').exists()


def test_non_id_files_are_reported(env):
    good = make_capture(env['capture'], 12)
    (env['capture'] / 'notes.json').write_text('{}', encoding='utf-8')
    assert run_main(env) == 0
    st = status_of(records(env)[0])
    assert st[good['id']][0] == 'imported'
    assert st['notes'][0] == 'rejected'


def test_download_fallback_layout_without_ai_folder_is_rejected_by_name(env):
    cap = make_capture(env['capture'], 22)
    ai = env['capture'] / 'ai' / f"{cap['id']}.json"
    ai.rename(env['capture'] / f"{cap['id']}.ai.json")             # 下載退回：<id>.ai.json 在同一層、沒有 ai/
    (env['capture'] / 'ai').rmdir()
    assert run_main(env) == 0
    st = status_of(records(env)[0])
    assert st[cap['id']] == ('rejected', f"缺檔：ai/{cap['id']}.json")
    assert st[f"{cap['id']}.ai"][0] == 'rejected' and 'ai/<id>.json' in st[f"{cap['id']}.ai"][1]
    assert not (env['images'] / 'capture_202612').exists()


def test_stem_collision_rejects_both(env):
    a = make_capture(env['capture'], 13, 'flexion')
    b = make_capture(env['capture'], 14, 'flexion')            # 同角色、同一秒 → 同一個新主檔名
    assert run_main(env) == 0
    st = status_of(records(env)[0])
    assert st[a['id']][0] == 'rejected' and st[b['id']][0] == 'rejected'
    assert 'CAP' in st[a['id']][1]
    assert not (env['images'] / 'capture_202612').exists()


def test_same_source_under_two_roles_rejects_both(env):
    a = make_capture(env['capture'], 15, 'flexion')
    b = make_capture(env['capture'], 15, 'extension')
    assert run_main(env) == 0
    st = status_of(records(env)[0])
    assert st[a['id']][0] == 'rejected' and st[b['id']][0] == 'rejected'


def test_existing_target_file_is_never_overwritten(env):
    cap = make_capture(env['capture'], 16, 'flexion')
    out = env['images'] / 'capture_202612'
    out.mkdir()
    (out / f'CAP{STEM_TIME}-flexion.png').write_bytes(b'someone else')
    assert run_main(env) == 0
    assert status_of(records(env)[0])[cap['id']][0] == 'rejected'
    assert (out / f'CAP{STEM_TIME}-flexion.png').read_bytes() == b'someone else'


def test_dry_run_writes_nothing(env):
    make_capture(env['capture'], 17)
    allow_out = env['manifests'] / 'training_allowlist_new.json'
    write_allowlist(env)
    before = sorted(p.relative_to(env['root']) for p in env['root'].rglob('*'))
    assert run_main(env, '--dry-run', '--allowlist-out', str(allow_out)) == 0
    assert sorted(p.relative_to(env['root']) for p in env['root'].rglob('*')) == before


def test_missing_capture_folder_is_usage_error(env):
    assert run_main(env) == 2


# ---------- allowlist ----------

def write_allowlist(env, name='training_allowlist_20990101.json'):
    old = env['images'] / '202607'
    old.mkdir(exist_ok=True)
    src = _source(500)
    (old / 'case02.png').write_bytes(src['png'])
    (old / 'case02.json').write_text(json.dumps({'vertebrae': []}), encoding='utf-8')
    rec = lambda p: {'path': p.relative_to(env['root']).as_posix(), 'size': p.stat().st_size,
                     'mtime_ms': int(p.stat().st_mtime * 1000), 'sha256': _sha(p.read_bytes())}
    data = {'version': '1.0', 'created_at': '2099-01-01T00:00:00+00:00', 'source_review': 'synthetic',
            'policy': {}, 'summary': {'selected': 1},
            'entries': [{'stem': 'case02', 'image': rec(old / 'case02.png'), 'annotation': rec(old / 'case02.json'),
                         'selection': {'source': 'review_match', 'mtime_drift': False}, 'review': {}}],
            'excluded': []}
    path = env['manifests'] / name
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')
    return path


def test_allowlist_out_is_old_plus_new_and_old_unchanged(env, monkeypatch):
    old_path = write_allowlist(env)
    old_bytes = old_path.read_bytes()
    make_capture(env['capture'], 18, 'flexion')
    make_capture(env['capture'], 19, 'extension')
    out = env['tmp'] / 'allow' / 'training_allowlist_new.json'
    assert run_main(env, '--allowlist-out', str(out)) == 0
    assert old_path.read_bytes() == old_bytes

    data = json.loads(out.read_text(encoding='utf-8'))
    assert data['version'] == '1.0'
    assert [e['stem'] for e in data['entries']] == ['case02', f'CAP{STEM_TIME}-extension', f'CAP{STEM_TIME}-flexion']
    new = data['entries'][2]
    assert new['image']['path'] == f'Images/capture_202612/CAP{STEM_TIME}-flexion.png'
    assert new['selection']['source'] == 'capture_import'

    monkeypatch.setattr(splits, 'ROOT', env['root'])
    monkeypatch.setattr(splits, 'IMAGES_DIR', env['images'])
    pairs = splits.filter_pairs_by_allowlist(splits.scan_samples()[0], out)   # 真正的使用者照樣接受
    assert sorted(p[0] for p in pairs) == sorted([
        'Images/202607/case02.png',
        f'Images/capture_202612/CAP{STEM_TIME}-extension.png',
        f'Images/capture_202612/CAP{STEM_TIME}-flexion.png'])


def test_allowlist_in_explicit_and_refuses_existing_out(env):
    old_path = write_allowlist(env, name='custom_allow.json')
    make_capture(env['capture'], 20)
    assert run_main(env, '--allowlist-in', str(old_path), '--allowlist-out', str(old_path)) == 2
    existing = env['tmp'] / 'exists.json'
    existing.write_text('{}', encoding='utf-8')
    assert run_main(env, '--allowlist-in', str(old_path), '--allowlist-out', str(existing)) == 2
    assert not (env['images'] / 'capture_202612').exists()      # 參數錯誤時什麼都不做
    out = env['tmp'] / 'new.json'
    assert run_main(env, '--allowlist-in', str(old_path), '--allowlist-out', str(out)) == 0
    assert len(json.loads(out.read_text(encoding='utf-8'))['entries']) == 2


def test_allowlist_out_without_any_allowlist_is_usage_error(env):
    make_capture(env['capture'], 21)
    assert run_main(env, '--allowlist-out', str(env['tmp'] / 'new.json')) == 2


# ---------- 病人分組 regex ----------

CAP_FLEX = 'Images/capture_202612/CAP20261214013012-flexion.png'
CAP_EXT = 'Images\\capture_202612\\CAP20261214013012-extension.png'


def _regen_group(path):
    m = splits.HOLDOUT_GROUP_REGEX.search(path.replace('\\', '/'))
    return m.group(1) if m else None


def test_regenerate_splits_regex_groups_each_capture_image_separately():
    assert _regen_group(CAP_FLEX) == 'CAP20261214013012-flexion'
    assert _regen_group(CAP_EXT) == 'CAP20261214013012-extension'
    assert _regen_group('Images/202610/90000005-2.png') == '90000005'      # 病歷號行為不變
    assert _regen_group('Images/20260218NHANES/C00172.png') == 'C00172'
    assert _regen_group('Images/x/L01234_a.png') == 'L01234'
    assert _regen_group('Images/x/CAP2026121401301-flexion.png') is None   # 13 碼不算
    entries = [{'image_path': p} for p in (CAP_FLEX, CAP_EXT, 'Images/a/90000005-1.png', 'Images/a/90000005-2.png')]
    train, val = splits.split_entries(entries, 0.5, 1, group_regex=splits.HOLDOUT_GROUP_REGEX.pattern)
    assert len(train) + len(val) == 4
    same_side = lambda a, b: (a in train) == (b in train)
    assert same_side(entries[2], entries[3])
    kept, dropped = splits.drop_holdout_patients(entries, {'90000005': 'holdout_t'})
    assert [e['image_path'] for e in kept] == [CAP_FLEX, CAP_EXT] and len(dropped) == 2


def test_cv_group_id_handles_capture_names():
    assert extract_group_id({'image_path': CAP_FLEX}) == 'CAP20261214013012-flexion'
    assert extract_group_id({'image_path': CAP_EXT}) == 'CAP20261214013012-extension'
    assert extract_group_id({'image_path': 'Images/202607/91000059-1.png'}) == '91000059'
    assert extract_group_id({'image_path': 'Images/20260218NHANES/C00172.png'}) == 'C00172'


# ---------- 審查修正（2026-12-14）----------

def test_allowlist_out_parent_is_a_file_is_usage_error_and_nothing_copied(env):
    write_allowlist(env)
    make_capture(env['capture'], 30)
    blocker = env['tmp'] / 'blocker'
    blocker.write_text('a file, not a folder', encoding='utf-8')
    assert run_main(env, '--allowlist-out', str(blocker / 'sub' / 'new.json')) == 2
    assert not (env['images'] / 'capture_202612').exists()
    assert records(env) == []


def test_allowlist_write_failure_keeps_record_with_error(env, monkeypatch):
    write_allowlist(env)
    cap = make_capture(env['capture'], 31)
    out = env['tmp'] / 'new_allow.json'
    real = itc._write_json

    def flaky(path, data):
        if Path(path) == out:
            raise OSError('disk full (synthetic)')
        return real(path, data)

    monkeypatch.setattr(itc, '_write_json', flaky)
    assert run_main(env, '--allowlist-out', str(out)) == 4
    assert not out.exists()
    [rec] = records(env)
    data = json.loads(rec.read_text(encoding='utf-8'))
    assert data['allowlistError'] and 'OSError' in data['allowlistError']
    assert status_of(rec)[cap['id']][0] == 'imported'               # 影像已匯入，紀錄保留


@pytest.mark.parametrize('content', [{'entries': 'oops'}, {'entries': ['not a dict']}, ['a', 'list']])
def test_malformed_previous_record_is_usage_error(env, content):
    make_capture(env['capture'], 32)
    (env['manifests'] / 'capture_import_20990101-000000.json').write_text(json.dumps(content), encoding='utf-8')
    assert run_main(env) == 2
    assert not (env['images'] / 'capture_202612').exists()


@pytest.mark.parametrize('content', [['not', 'an', 'object'], 'just a string', {'kind': 'holdout', 'entries': 'x'}])
def test_holdout_manifest_not_an_object_fails_closed(env, content):
    make_capture(env['capture'], 33)
    (env['manifests'] / 'holdout_20980101.json').write_text(json.dumps(content), encoding='utf-8')
    assert run_main(env) == 3
    assert records(env) == []


def _png_with_exif_orientation(gray, orientation, little_endian=False):
    import zlib
    png = cv2.imencode('.png', gray)[1].tobytes()
    o = 'little' if little_endian else 'big'
    entry = (0x0112).to_bytes(2, o) + (3).to_bytes(2, o) + (1).to_bytes(4, o) + orientation.to_bytes(2, o) + b'\0\0'
    tiff = (b'II*\0' if little_endian else b'MM\0*') + (8).to_bytes(4, o) + (1).to_bytes(2, o) + entry + b'\0\0\0\0'
    chunk = len(tiff).to_bytes(4, 'big') + b'eXIf' + tiff + zlib.crc32(b'eXIf' + tiff).to_bytes(4, 'big')
    return png[:33] + chunk + png[33:]                              # 簽章 8 + IHDR 25 之後


@pytest.mark.parametrize('orientation,little,ok', [(1, False, True), (1, True, True), (6, False, False), (6, True, False)])
def test_holdout_png_with_exif_rotation_fails_closed(tmp_path, orientation, little, ok):
    data = _png_with_exif_orientation(_source(40)['gray'], orientation, little)
    assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) is not None
    p = tmp_path / 'h.png'
    p.write_bytes(data)
    d = tmp_path / 'm'
    d.mkdir()
    (d / 'holdout_x.json').write_text(json.dumps({'kind': 'holdout', 'name': 'holdout_x', 'entries': [
        {'image': {'path': str(p), 'sha256': _sha(data)}}]}), encoding='utf-8')
    if ok:
        assert len(ex.holdout_hashes(d)['pixels']) == 1
    else:
        with pytest.raises(ex.HoldoutError, match='方向'):
            ex.holdout_hashes(d)


def test_resaved_imported_cap_png_is_duplicate(env):
    a = make_capture(env['capture'], 34, 'flexion')
    assert run_main(env) == 0
    cap_png = env['images'] / 'capture_202612' / f'CAP{STEM_TIME}-flexion.png'
    cap_r = cv2.imdecode(np.fromfile(str(cap_png), np.uint8), cv2.IMREAD_UNCHANGED)[..., 2]
    second = env['tmp'] / 'capture2'
    b = make_capture(second, 0, 'neutral', saved_at='2026-12-15T02:00:00.000Z', gray=cap_r)   # 把匯入的 CAP PNG 當原圖重存
    assert b['src']['pixel'] == itc.png_pixel_sha256(cap_png)
    assert itc.main([str(second), '--root', str(env['root'])]) == 0
    [st] = [status_of(r) for r in records(env) if b['id'] in status_of(r)]   # 同一秒時紀錄名加 -2，不靠排序
    assert st[b['id']][0] == 'duplicate'
    assert not (env['images'] / 'capture_202612' / 'CAP20261215020000-neutral.png').exists()
