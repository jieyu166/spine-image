"""頸椎（region C）版 llm_eval 的測試：全部使用合成資料，不呼叫 API。"""
import json
import os
import sys

import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "llm_eval"))

import imaging  # noqa: E402
import run_two_stage as rts  # noqa: E402
import score_corners as sc  # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "fixtures", "stage2_crop_cases_cspine.json")


def _pt(x, y):
    return {"x": x, "y": y}


# ---------- imaging ----------

def test_stage2_crop_boxes_bottom_matches_js_fixture():
    with open(FIXTURE, encoding="utf-8") as f:
        cases = json.load(f)
    assert len(cases) >= 1
    for c in cases:
        got = imaging.stage2_crop_boxes(c["bodies"], c["imgW"], c["imgH"],
                                        bottom=bool(c.get("opts", {}).get("bottom")))
        assert got == c["expected"], c.get("name")


def test_stage2_crop_boxes_default_has_no_bottom():
    bodies = [{"index": 0, "bbox": [100, 100, 200, 180]}, {"index": 1, "bbox": [100, 200, 200, 280]}]
    assert [b["key"] for b in imaging.stage2_crop_boxes(bodies, 1000, 1000)] == ["top", "0-1"]
    assert imaging.stage2_crop_boxes([], 1000, 1000, bottom=True) == []


# ---------- validate_stage1_cervical ----------

def _c_stage1(**over):
    bodies = [{"index": i, "bbox": [100, 100 + 100 * i, 200, 180 + 100 * i]} for i in range(6)]
    r = {"regionCheck": "cervical", "bodies": bodies, "suggestedC2Index": 0,
         "lowestVisibleLevel": 4, "anteriorDirection": "left"}
    r.update(over)
    return r


def test_validate_stage1_cervical_matches_js_cases():
    W = H = 1000
    v = rts.validate_stage1_cervical
    assert v(_c_stage1(), W, H) == {"ok": True, "errors": []}
    for r in ("lumbar", "other"):
        assert v(_c_stage1(regionCheck=r), W, H)["ok"] is True
    assert v(_c_stage1(suggestedC2Index=1, lowestVisibleLevel=3), W, H)["ok"] is True
    assert v(_c_stage1(suggestedC2Index=2), W, H)["ok"] is False
    assert v(_c_stage1(suggestedC2Index=0.5), W, H)["ok"] is False
    assert v(_c_stage1(suggestedC2Index=-1), W, H)["ok"] is False

    two = _c_stage1(lowestVisibleLevel=1)
    two["bodies"] = two["bodies"][:2]
    r2 = v(two, W, H)
    assert r2["ok"] is False and any("2 節" in e for e in r2["errors"])

    three = _c_stage1(lowestVisibleLevel=1)
    three["bodies"] = three["bodies"][:3]
    assert v(three, W, H)["ok"] is False
    three["lowestVisibleLevel"] = 2
    assert v(three, W, H)["ok"] is True

    assert v(_c_stage1(lowestVisibleLevel=6), W, H)["ok"] is False
    assert v(_c_stage1(lowestVisibleLevel=5), W, H)["ok"] is True
    assert v(_c_stage1(lowestVisibleLevel="4"), W, H)["ok"] is False
    assert v(_c_stage1(regionCheck="x"), W, H)["ok"] is False
    no_region = _c_stage1()
    del no_region["regionCheck"]
    assert v(no_region, W, H)["ok"] is False
    assert v(_c_stage1(anteriorDirection="up"), W, H)["ok"] is False
    assert v({}, W, H) == {"ok": False, "errors": ["bodies 不是陣列"]}
    assert v(None, W, H) == {"ok": False, "errors": ["bodies 不是陣列"]}


def test_validate_stage1_cervical_shares_bbox_rules_with_lumbar():
    W = H = 1000
    bad = _c_stage1()
    bad["bodies"][1] = {"index": 1, "bbox": [100, 100, 200]}
    bad["bodies"][2] = {"index": 7, "bbox": [100, 300, 1200, 380]}
    bad["bodies"][3] = {"index": 3, "bbox": [100, 10, 200, 20]}
    c = rts.validate_stage1_cervical(bad, W, H)
    lum = rts.validate_stage1({**bad, "suggestedS1Index": 0}, W, H)
    for e in ["第 2 節的 bbox 不是 4 個數字", "第 3 節的 index 應為 2",
              "第 3 節的 bbox 超出影像或寬高不為正", "第 4 節沒有在上一節下方"]:
        assert e in c["errors"] and e in lum["errors"], e
    # R7: one shared helper, not a copied loop
    assert hasattr(rts, "_check_stage1_bodies")


# ---------- prompts / images / requests ----------

def test_region_prompts_cervical_reuses_lumbar_stage2_schema():
    p = rts.load_prompts()
    assert rts.region_prompts(p, "L") is p
    c = rts.region_prompts(p, "C")
    assert c["stage2"]["schema"] == p["stage2"]["schema"]
    assert c["stage1"] == p["cervical"]["stage1"]
    assert c["stage2"]["system"] == p["cervical"]["stage2"]["system"]
    assert c["anchorCrops"] == p["cervical"]["anchorCrops"]
    assert c["maskDefaults"] == p["maskDefaults"] and c["effort"] == p["effort"]
    assert rts.REGIONS["C"] == {"anchor_label": "C2", "anchor_field": "suggestedC2Index",
                                "crop_names": ("craniocervical", "cervicothoracic"), "bottom": True}
    assert rts.REGIONS["L"]["anchor_label"] == "S1" and rts.REGIONS["L"]["bottom"] is False


def test_stage1_images_cervical_names_order_and_masked():
    p = rts.load_prompts()
    img = Image.new("RGB", (200, 400), (255, 255, 255))
    out = rts.stage1_images(img, p, region="C")
    assert [o["name"] for o in out] == ["panorama", "craniocervical", "cervicothoracic"]
    # mask 1 (top-left) is inside panorama and the craniocervical crop (starts at y 0)
    assert out[0]["image"].getpixel((1, 1)) == (0, 0, 0)
    assert out[1]["image"].getpixel((1, 1)) == (0, 0, 0)
    # mask 2 (bottom-left) is inside the cervicothoracic crop (ends at the image bottom)
    ct = out[2]["image"]
    assert ct.getpixel((1, ct.size[1] - 2)) == (0, 0, 0)
    # anchor boxes follow the cervical anchorCrops, full width
    assert out[1]["box"] == [0, 0, 200, 280]
    assert out[2]["box"] == [0, 140, 200, 400]


def _body_dicts(n, step=150):
    return [{"index": i, "bbox": [200, 100 + i * step, 400, 220 + i * step]} for i in range(n)]


def test_build_stage2_request_cervical_has_bottom_crop_text():
    p = rts.load_prompts()
    img = Image.new("RGB", (600, 1400), (128, 128, 128))
    stage1 = {"bodies": _body_dicts(7), "suggestedC2Index": 0, "anteriorDirection": "left"}
    req, boxes = rts.build_stage2_request(img, stage1, p, "claude-opus-5-5", region="C")
    texts = [c["text"] for c in req["messages"][0]["content"] if c["type"] == "text"]
    assert any("Crop bottom: inferior endplate of body 6" in t for t in texts)
    assert boxes[-1]["key"] == "bottom" and len(boxes) == 8
    assert "bottom" in req["system"] and "iliac" not in req["system"]
    n_img = sum(1 for c in req["messages"][0]["content"] if c["type"] == "image")
    assert n_img == 8
    # lumbar default is unchanged: no bottom crop
    req_l, boxes_l = rts.build_stage2_request(img, stage1, p, "claude-opus-5-5")
    assert [b["key"] for b in boxes_l][-1] == "5-6"


def test_crop_text_bottom_branch():
    c = {"key": "bottom", "upperIndex": 6, "lowerIndex": None, "box": [1, 2, 3, 4]}
    assert rts.crop_text(c, "left") == ("Crop bottom: inferior endplate of body 6. "
                                        "Original-image pixel range x 1-3, y 2-4. "
                                        "Anterior is on the left side of the image.")


def test_case_record_cervical_labels_from_c2_anchor():
    stage1 = {"suggestedC2Index": 1, "bodies": _body_dicts(7)}
    rec = rts.case_record("caseC01", "m", stage1, [{}] * 7, {}, [], [], [], region="C")
    assert rec["labels"] == [None, "C2", "C3", "C4", "C5", "C6", "C7"]
    stage1["suggestedC2Index"] = 0
    rec = rts.case_record("caseC01", "m", stage1, [{}] * 7, {}, [], [], [], region="C")
    assert rec["labels"] == ["C2", "C3", "C4", "C5", "C6", "C7", "T1"]
    lum = rts.case_record("case01", "m", {"suggestedS1Index": 5}, [{}] * 8, {}, [], [], [])
    assert lum["labels"] == ["L1", "L2", "L3", "L4", "L5", "S1", "S2", None]


# ---------- score_corners ----------

def _gt_c_json(path):
    names = ["C2", "C3", "C4", "C5", "C6", "C7", "T1"]
    verts = []
    for i, n in enumerate(names):
        y = 100.0 + 60 * i
        full = {"anteriorSuperior": _pt(100, y), "posteriorSuperior": _pt(160, y + 2),
                "posteriorInferior": _pt(160, y + 40), "anteriorInferior": _pt(100, y + 38),
                "middleSuperior": _pt(130, y), "middleInferior": _pt(130, y + 39)}
        verts.append({"name": n, "points": full})
    path.write_text(json.dumps({"vertebrae": verts}), encoding="utf-8")


def test_load_gt_corners_cervical_boundary_points(tmp_path):
    p = tmp_path / "gt.json"
    _gt_c_json(p)
    gt = sc.load_gt_corners(str(p), region="C")
    assert set(gt["C2"]) == {"AI", "PI"}
    assert set(gt["T1"]) == {"AS", "PS"}
    assert set(gt["C4"]) == {"AS", "PS", "PI", "AI"}
    # default region L still ignores cervical names
    assert sc.load_gt_corners(str(p)) == {}


def _levels_c():
    gt = {"C2": {"AI": (100.0, 138.0), "PI": (160.0, 140.0)}}
    for i, n in enumerate(["C3", "C4", "C5", "C6", "C7"]):
        y = 160.0 + 60 * i
        gt[n] = {"AS": (100.0, y), "PS": (160.0, y + 2), "PI": (160.0, y + 40), "AI": (100.0, y + 38)}
    gt["T1"] = {"AS": (100.0, 460.0), "PS": (160.0, 462.0)}
    return gt


def _body(level_geom):
    g = level_geom or {}

    def p(k):
        return _pt(*g[k]) if k in g else None
    return {"sup": {"a": p("AS"), "p": p("PS")}, "inf": {"a": p("AI"), "p": p("PI")}}


def test_score_relabel_cervical_detects_shift():
    gt = _levels_c()
    order = sc.LABELS_C
    assert order == ["C2", "C3", "C4", "C5", "C6", "C7", "T1", "T2"]
    assert sc.KEEP_C == order[:-1]
    bodies = [_body(gt.get(n)) for n in order]
    # every body is named one level too low: body 0 (really C2) is called C3
    labels = sc.assign_labels(len(bodies), 0, "C3", order)
    assert labels == ["C3", "C4", "C5", "C6", "C7", "T1", "T2", None]
    r = sc.score_relabel(gt, bodies, labels, region="C")
    assert r["shift"] == -1
    assert r["corner_errors_at_best"] and all(e == 0 for e in r["corner_errors_at_best"])
    assert max(r["corner_errors"]) > 0
    assert r["coverage"] == (24, 24)
    ok = sc.score_relabel(gt, bodies, sc.assign_labels(len(bodies), 0, "C2", order), region="C")
    assert ok["shift"] == 0 and all(e == 0 for e in ok["corner_errors"])


def test_score_image_and_to_levels_cervical():
    gt = _levels_c()
    bodies = [_body(gt.get(n)) for n in sc.LABELS_C]
    lv = sc.to_levels(bodies, sc.LABELS_C, region="C")
    assert set(lv) == set(sc.KEEP_C)  # T2 dropped
    assert set(lv["C2"]) == {"AI", "PI"} and set(lv["T1"]) == {"AS", "PS"}
    r = sc.score_image(gt, lv, region="C")
    assert r["shift"] == 0 and all(e == 0 for e in r["corner_errors"])
    # lumbar call signature is unchanged
    assert sc.to_levels([], []) == {}


def test_anchor_crop_coverage():
    H = 1000
    gt = {"C2": {"AI": (100.0, 400.0), "PI": (160.0, 402.0)},
          "C3": {"AS": (100.0, 450.0), "PS": (160.0, 452.0), "PI": (160.0, 700.0), "AI": (100.0, 720.0)},
          "C6": {"AS": (100.0, 800.0), "PS": (160.0, 802.0), "PI": (160.0, 900.0), "AI": (100.0, 905.0)}}
    crops = {"craniocervical": {"y0": 0, "y1": 0.70}, "cervicothoracic": {"y0": 0.35, "y1": 1}}
    got = rts.anchor_crop_coverage(gt, H, crops)
    assert got == {"craniocervical": False, "cervicothoracic": True}
    crops["craniocervical"]["y1"] = 0.75
    assert rts.anchor_crop_coverage(gt, H, crops)["craniocervical"] is True
    # a C6 point above the cervicothoracic crop breaks it
    crops["cervicothoracic"]["y0"] = 0.85
    assert rts.anchor_crop_coverage(gt, H, crops)["cervicothoracic"] is False


def test_score_corners_cli_group_filter(tmp_path, capsys):
    gt_dir = tmp_path / "gt"
    pred = tmp_path / "pred"
    gt_dir.mkdir()
    pred.mkdir()
    gt = _levels_c()
    aliases = {}
    for cid, alias in (("caseC01", "x1"), ("caseC10", "x2")):
        aliases[cid] = alias
        verts = [{"name": n, "points": {GTK: _pt(*xy) for k, xy in pts.items()
                                         for GTK in [sc.GT_KEYS[k]]}} for n, pts in gt.items()]
        (gt_dir / (alias + ".json")).write_text(json.dumps({"vertebrae": verts}), encoding="utf-8")
        bodies = [_body(gt.get(n)) for n in sc.LABELS_C]
        (pred / (cid + ".json")).write_text(json.dumps(
            {"bodies": bodies, "labels": sc.assign_labels(8, 0, "C2", sc.LABELS_C)}), encoding="utf-8")
    al = tmp_path / "al.json"
    al.write_text(json.dumps({"aliases": aliases,
                              "groups": {"hospital": ["caseC10"], "nhanes": ["caseC01"]}}), encoding="utf-8")
    sc.main(["--region", "C", "--gt-dir", str(gt_dir), "--pred-dir", str(pred),
             "--aliases", str(al), "--group", "hospital"])
    out = capsys.readouterr().out
    assert "caseC10" in out and "caseC01" not in out
    assert "level correct: 1/1" in out


# ---------- paid path with a stub client (region C) ----------

class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def to_dict(self):
        return dict(self.__dict__)


def _msg(payload):
    content = [_Obj(type="thinking", thinking=""), _Obj(type="text", text=json.dumps(payload))]
    return _Obj(model="claude-opus-5-5", stop_reason="end_turn", stop_details=None, content=content,
                usage=_Obj(input_tokens=100, output_tokens=10))


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class _FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def stream(self, **req):
        self.calls.append(req)
        return _Stream(self.script.pop(0))


def _s1_c(n=7):
    return {"regionCheck": "cervical", "bodies": _body_dicts(n), "suggestedC2Index": 0,
            "lowestVisibleLevel": n - 1, "numberingConfidence": "high", "numberingEvidence": "e",
            "alternativeHypothesis": "a", "anteriorDirection": "left", "qualitative": {}}


def _s2_c(s1):
    out = []
    for b in s1["bodies"]:
        x0, y0, x1, y1 = b["bbox"]
        out.append({"index": b["index"],
                    "superior": {"anterior": _pt(x0 + 5, y0 + 2), "posterior": _pt(x1 - 5, y0 + 2)},
                    "inferior": {"anterior": _pt(x0 + 5, y1 - 2), "posterior": _pt(x1 - 5, y1 - 2)},
                    "uncertain": []})
    return {"bodies": out}


def test_main_region_c_paid_path_with_stub_client(tmp_path, monkeypatch, capsys):
    import anthropic
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGBA", (600, 1400), (128, 128, 128, 255)).save(img_dir / "chart1.png")
    (tmp_path / "al.json").write_text(json.dumps({"aliases": {"caseC01": "chart1"}}), encoding="utf-8")
    s1 = _s1_c()
    fake = _FakeMessages([_msg(s1), _msg(_s2_c(s1))])
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: _Obj(beta=_Obj(messages=fake)))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    out = tmp_path / "run"
    assert rts.main(["--images", str(img_dir), "--aliases", str(tmp_path / "al.json"),
                     "--region", "C", "--out", str(out)]) == 0
    assert len(fake.calls) == 2 and fake.script == []
    printed = capsys.readouterr().out
    assert "test-not-a-key" not in printed and "chart" not in printed
    rec = json.loads((out / "caseC01.json").read_text(encoding="utf-8"))
    assert rec["status"] == "ok" and rec["labels"][0] == "C2" and rec["labels"][-1] == "T1"
    assert rec["bodies"][-1]["inf"]["a"] == _pt(205, 100 + 6 * 150 + 220 - 100 - 2)
    # stage-1 request carried cervical prompts and 3 images; stage 2 ended with the bottom crop
    r1, r2 = fake.calls
    assert "cervical" in r1["system"] and sum(1 for c in r1["messages"][0]["content"] if c["type"] == "image") == 3
    last_text = [c["text"] for c in r2["messages"][0]["content"] if c["type"] == "text"][-1]
    assert last_text.startswith("Crop bottom:")


def test_check_anchor_crops_makes_no_api_call(tmp_path, monkeypatch, capsys):
    import anthropic
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (200, 900), (10, 10, 10)).save(img_dir / "chart1.png")
    gt = _levels_c()
    verts = [{"name": n, "points": {sc.GT_KEYS[k]: _pt(*xy) for k, xy in pts.items()}} for n, pts in gt.items()]
    (img_dir / "chart1.json").write_text(json.dumps({"vertebrae": verts}), encoding="utf-8")
    (tmp_path / "al.json").write_text(json.dumps({"aliases": {"caseC01": "chart1"}}), encoding="utf-8")
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: pytest.fail("no client for --check-anchor-crops"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert rts.main(["--images", str(img_dir), "--aliases", str(tmp_path / "al.json"),
                     "--region", "C", "--check-anchor-crops"]) == 0
    out = capsys.readouterr().out
    assert "craniocervical 1/1, cervicothoracic 1/1" in out and "chart" not in out
