import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llm_eval"))

import json

from score_corners import (
    LABELS,
    load_pred_corners,
    score_image,
    score_relabel,
)


def _gt():
    """T12 only inferior, L1..L5 four corners, S1 only superior = 24 corners."""
    gt = {"T12": {"AI": (100.0, 40.0), "PI": (160.0, 42.0)}}
    for i, name in enumerate(["L1", "L2", "L3", "L4", "L5"]):
        y = 60.0 + i * 50.0
        gt[name] = {
            "AS": (100.0, y),
            "PS": (160.0, y + 2),
            "PI": (160.0, y + 40),
            "AI": (100.0, y + 38),
        }
    gt["S1"] = {"AS": (100.0, 320.0), "PS": (160.0, 322.0)}
    return gt


def _shifted_up(gt):
    """Names move up one level: pred L1 holds the geometry of GT T12, etc."""
    order = ["T12", "L1", "L2", "L3", "L4", "L5", "S1"]
    return {order[i + 1]: dict(gt[order[i]]) for i in range(len(order) - 1)}


def _bodies_from_gt(gt, extra_top=2):
    """Build Task-2 style bodies top->bottom: extra_top unnamed bodies, then T12..S1."""
    def pt(p):
        return {"x": p[0], "y": p[1]}

    bodies = []
    for k in range(extra_top):
        y = -100.0 + 40 * k
        bodies.append({
            "index": k, "bbox": [0, y, 1, y + 1],
            "sup": {"a": pt((100, y)), "p": pt((160, y))},
            "inf": {"a": pt((100, y + 30)), "p": pt((160, y + 30))},
            "uncertain": [],
        })
    for name in ["T12", "L1", "L2", "L3", "L4", "L5", "S1"]:
        c = gt[name]
        bodies.append({
            "index": len(bodies), "bbox": [0, 0, 1, 1],
            "sup": {"a": pt(c["AS"]) if "AS" in c else None,
                    "p": pt(c["PS"]) if "PS" in c else None},
            "inf": {"a": pt(c["AI"]) if "AI" in c else None,
                    "p": pt(c["PI"]) if "PI" in c else None},
            "uncertain": [],
        })
    return bodies


def test_score_image_identical_points_zero_error():
    gt = _gt()
    r = score_image(gt, {k: dict(v) for k, v in gt.items()})
    assert r["shift"] == 0
    assert len(r["corner_errors"]) == 24
    assert all(e == 0 for e in r["corner_errors"])
    assert all(e == 0 for e in r["corner_errors_at_best"])


def test_score_image_detects_one_level_shift():
    gt = _gt()
    r = score_image(gt, _shifted_up(gt))
    assert r["shift"] == -1
    assert r["corner_errors_at_best"]
    assert all(e == 0 for e in r["corner_errors_at_best"])
    assert any(e > 0 for e in r["corner_errors"])


def test_load_pred_corners_accepts_three_point_format(tmp_path):
    p = tmp_path / "case01.json"
    p.write_text(json.dumps({"levels": {
        "L1": {"S": [[1, 2], [3, 4], [5, 6]], "I": [[7, 8], [9, 10], [11, 12]]},
        "T12": {"S": [[0, 0], [0, 0], [0, 0]], "I": [[13, 14], [0, 0], [15, 16]]},
    }}), encoding="utf-8")
    c = load_pred_corners(str(p))
    assert c["L1"] == {"AS": (1, 2), "PS": (5, 6), "AI": (7, 8), "PI": (11, 12)}
    assert c["T12"] == {"AI": (13, 14), "PI": (15, 16)}


def test_load_pred_corners_accepts_task3_bodies_format(tmp_path):
    gt = _gt()
    bodies = _bodies_from_gt(gt)
    labels = [None, "T11"] + ["T12", "L1", "L2", "L3", "L4", "L5", "S1"]
    p = tmp_path / "case02.json"
    p.write_text(json.dumps({"id": "case02", "model": "m", "labels": labels,
                             "bodies": bodies}), encoding="utf-8")
    c = load_pred_corners(str(p))
    assert set(c) == {"T12", "L1", "L2", "L3", "L4", "L5", "S1"}
    assert set(c["T12"]) == {"AI", "PI"}
    assert set(c["S1"]) == {"AS", "PS"}
    assert c["L3"] == gt["L3"]


def test_score_relabel_recovers_truncated_bottom():
    gt = _gt()
    bodies = _bodies_from_gt(gt, extra_top=2)  # 9 bodies; true S1 is the last
    assert len(bodies) == 9
    # Claude names the second-to-last body (really L5) as S1, last as S2.
    labels = [None] * 9
    for i in range(9):
        labels[i] = LABELS[LABELS.index("S1") - (7 - i)]
    assert labels[7] == "S1" and labels[8] == "S2"
    r = score_relabel(gt, bodies, labels)
    assert r["shift"] == -1
    assert r["coverage"] == (24, 24)
    assert all(e == 0 for e in r["corner_errors_at_best"])
    assert any(e > 0 for e in r["corner_errors"]) or len(r["corner_errors"]) < 24
