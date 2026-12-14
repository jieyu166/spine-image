"""Score Claude-predicted vertebral corner points against physician GT.

Corner keys: AS, PS, PI, AI (T12 keeps AI/PI only, S1 keeps AS/PS only).
Shift convention: predicted level i corresponds to GT level i+shift.
Best shift (R11): among shifts matching >= 50% of the case's GT corners, lowest median error.
All printed output uses caseNN ids only; chart numbers are only used to open GT files.
"""
import argparse
import glob
import json
import math
import os
import statistics as st

LABELS = ['T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1', 'S2']
KEEP = ['T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'S1']
LABELS_C = ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2']
KEEP_C = LABELS_C[:-1]
REGION_LABELS = {'L': (LABELS, KEEP), 'C': (LABELS_C, KEEP_C)}
SHIFTS = (0, -1, 1, -2, 2)  # 0 first so it wins ties
GT_KEYS = {
    'AS': 'anteriorSuperior', 'PS': 'posteriorSuperior',
    'PI': 'posteriorInferior', 'AI': 'anteriorInferior',
}


def _allowed(label, region='L'):
    if region == 'C':
        if label == 'C2':  # the dens replaces the superior endplate
            return ('AI', 'PI')
        if label == 'T1':  # T1 is only needed as the C7/T1 boundary
            return ('AS', 'PS')
        if label in KEEP_C:
            return ('AS', 'PS', 'PI', 'AI')
        return ()
    if label == 'T12':
        return ('AI', 'PI')
    if label == 'S1':
        return ('AS', 'PS')
    if label in KEEP:
        return ('AS', 'PS', 'PI', 'AI')
    return ()


def load_gt_corners(gt_json_path, region='L'):
    with open(gt_json_path, encoding='utf-8') as f:
        g = json.load(f)
    out = {}
    for v in g['vertebrae']:
        name = v['name']
        pts = {}
        for k in _allowed(name, region):
            p = v.get('points', {}).get(GT_KEYS[k])
            if p is not None:
                pts[k] = (float(p['x']), float(p['y']))
        if pts:
            out[name] = pts
    return out


def assign_labels(body_count, anchor_index, anchor_label, labels=LABELS):
    """Name bodies by position relative to the anchor; out-of-range -> None."""
    a = labels.index(anchor_label)
    out = []
    for i in range(body_count):
        j = a + i - anchor_index
        out.append(labels[j] if 0 <= j < len(labels) else None)
    return out


def _pt(p):
    return (float(p['x']), float(p['y'])) if p else None


def to_levels(bodies, labels, region='L'):
    """Keep T12 inferior, S1 superior, L1-L5 both; drop other labels.
    Region C: C2 inferior, C3-C7 both, T1 superior."""
    keep = REGION_LABELS[region][1]
    out = {}
    for body, label in zip(bodies, labels):
        if label not in keep:
            continue
        cand = {
            'AS': _pt(body['sup'].get('a')), 'PS': _pt(body['sup'].get('p')),
            'AI': _pt(body['inf'].get('a')), 'PI': _pt(body['inf'].get('p')),
        }
        pts = {k: cand[k] for k in _allowed(label, region) if cand[k] is not None}
        if pts:
            out[label] = pts
    return out


def load_pred_corners(pred_json_path, region='L'):
    with open(pred_json_path, encoding='utf-8') as f:
        p = json.load(f)
    if 'bodies' in p:
        return to_levels(p['bodies'], p['labels'], region)
    keep = REGION_LABELS[region][1]
    out = {}
    for name, ss in p['levels'].items():
        if name not in keep:
            continue
        cand = {}
        if 'S' in ss:
            cand['AS'] = tuple(ss['S'][0])
            cand['PS'] = tuple(ss['S'][2])
        if 'I' in ss:
            cand['AI'] = tuple(ss['I'][0])
            cand['PI'] = tuple(ss['I'][2])
        pts = {k: cand[k] for k in _allowed(name, region) if k in cand}
        if pts:
            out[name] = pts
    return out


def _errors(gt, pred, shift, region='L'):
    order = REGION_LABELS[region][0]
    errs, matched = [], 0
    for name, pts in pred.items():
        i = order.index(name) + shift
        if not 0 <= i < len(order):
            continue
        g = gt.get(order[i])
        if not g:
            continue
        for k, p in pts.items():
            if k in g:
                errs.append(math.dist(p, g[k]))
                matched += 1
    return errs, matched


def _median(xs):
    return st.median(xs) if xs else float('inf')


def _best(candidates, gt_total):
    """candidates: {shift: errors}. R11: candidate shifts match >= 50% of the case's GT corners;
    among them the lowest median wins (ties -> shift 0, then SHIFTS order). If no shift
    qualifies, the shift with the most matches wins."""
    ok = [d for d in SHIFTS if len(candidates[d]) >= 0.5 * gt_total and candidates[d]]
    if not ok:
        return max(SHIFTS, key=lambda d: len(candidates[d]))  # max keeps the first on ties: 0 first
    return min(ok, key=lambda d: _median(candidates[d]))  # min keeps SHIFTS order on ties


def score_image(gt, pred, region='L'):
    cands = {d: _errors(gt, pred, d, region)[0] for d in SHIFTS}
    best = _best(cands, sum(len(v) for v in gt.values()))
    return {'shift': best, 'corner_errors': cands[0], 'corner_errors_at_best': cands[best]}


def score_relabel(gt, bodies, labels, region='L'):
    """labels = Claude's labels (shift 0); other shifts re-derive labels from the same bodies."""
    order = REGION_LABELS[region][0]
    anchor = next((i for i, l in enumerate(labels) if l in order), None)
    cands, cover = {}, {}
    gt_total = sum(len(v) for v in gt.values())
    for d in SHIFTS:
        if d == 0 or anchor is None:
            lab = list(labels) if d == 0 else [None] * len(bodies)
        else:
            idx = order.index(labels[anchor]) + d
            lab = (assign_labels(len(bodies), anchor, order[idx], order)
                   if 0 <= idx < len(order) else [None] * len(bodies))
        cands[d], cover[d] = _errors(gt, to_levels(bodies, lab, region), 0, region)
    best = _best(cands, gt_total)
    return {'shift': best, 'corner_errors': cands[0], 'corner_errors_at_best': cands[best],
            'coverage': (cover[best], gt_total)}


def _q(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(len(s) * p))] if s else float('nan')


def _score_file(gt, pred_path, region='L'):
    with open(pred_path, encoding='utf-8') as f:
        raw = json.load(f)
    if 'bodies' in raw:
        return score_relabel(gt, raw['bodies'], raw['labels'], region)
    return score_image(gt, load_pred_corners(pred_path, region), region)


def _run_summary(pred_dir):
    """(counted-as-wrong ids, excluded fallback-served ids) from summary.json's `gate`
    (the single definition, written by run_two_stage.summarize), or ([], [])."""
    path = os.path.join(pred_dir, 'summary.json')
    if not os.path.isfile(path):
        return [], []
    with open(path, encoding='utf-8') as f:
        s = json.load(f)
    g = s.get('gate') or {}
    return list(g.get('counted_as_wrong_failed') or []), list(g.get('excluded_fallback_served') or [])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt-dir', required=True)
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--aliases', required=True)
    ap.add_argument('--exclude', default='')
    ap.add_argument('--region', choices=sorted(REGION_LABELS), default='L')
    ap.add_argument('--group', help="only cases listed under this key of the alias table's `groups`")
    a = ap.parse_args(argv)
    with open(a.aliases, encoding='utf-8') as f:
        alias_doc = json.load(f)
    aliases = alias_doc['aliases']
    if a.group:
        members = (alias_doc.get('groups') or {}).get(a.group)
        if members is None:
            ap.error(f"group {a.group!r} not found in the alias table")
        aliases = {k: v for k, v in aliases.items() if k in set(members)}
    excl = {x.strip() for x in a.exclude.split(',') if x.strip()}
    # run_two_stage.py summary: failed cases count against the gate (level wrong, corners
    # uncovered); cases served by a fallback model are excluded and listed
    failed, fallback = _run_summary(a.pred_dir)
    if a.group:
        failed = [c for c in failed if c in aliases]
        fallback = [c for c in fallback if c in aliases]
    fallback = [c for c in fallback if c not in excl]
    failed = [c for c in failed if c not in excl and c not in fallback]
    excl |= set(fallback)
    rows, c0, cb, cov_m, cov_t = [], [], [], 0, 0
    print(f"{'case':8}{'shift':>6}{'med':>8}{'P90':>8} | {'@best med':>10}{'P90':>8}")
    for pf in sorted(glob.glob(os.path.join(a.pred_dir, '*.json'))):
        cid = os.path.basename(pf)[:-5]
        if cid in excl or cid == 'summary' or cid in failed:
            continue
        if cid not in aliases:
            if not a.group:
                print(f"{cid}: not in alias table, skipped")
            continue
        gt_path = os.path.join(a.gt_dir, aliases[cid] + '.json')
        if not os.path.isfile(gt_path):
            print(f"{cid}: GT not found")
            continue
        gt = load_gt_corners(gt_path, a.region)
        r = _score_file(gt, pf, a.region)
        c0 += r['corner_errors']
        cb += r['corner_errors_at_best']
        if 'coverage' in r:
            cov_m += r['coverage'][0]
            cov_t += r['coverage'][1]
        e0, eb = r['corner_errors'], r['corner_errors_at_best']
        rows.append(r['shift'])
        print(f"{cid:8}{r['shift']:>6}{_median(e0):8.1f}{_q(e0, .9):8.1f} | "
              f"{_median(eb):10.1f}{_q(eb, .9):8.1f}")
    for cid in failed:
        if cid not in aliases:
            if a.group:
                continue
            print(f"{cid}: not in alias table, skipped")
            continue
        gt_path = os.path.join(a.gt_dir, aliases[cid] + '.json')
        n_gt = sum(len(v) for v in load_gt_corners(gt_path, a.region).values()) if os.path.isfile(gt_path) else 0
        cov_t += n_gt
        rows.append(None)
        print(f"{cid:8}  FAILED (counted as level wrong, 0/{n_gt} corners covered)")
    ok = sum(1 for s in rows if s == 0)
    print(f"\nlevel correct: {ok}/{len(rows)}")
    print(f"failed (counted as wrong): {', '.join(failed) if failed else 'none'}")
    print(f"fallback-served (excluded): {', '.join(fallback) if fallback else 'none'}")
    print(f"corners med={_median(c0):.1f} P90={_q(c0, .9):.1f}")
    print(f"@best med={_median(cb):.1f} P90={_q(cb, .9):.1f}")
    if cov_t:
        print(f"coverage: {cov_m}/{cov_t}")


if __name__ == '__main__':
    main()
