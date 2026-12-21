"""llm_eval/imaging.py 與 run_two_stage.py 的純函式測試（不呼叫 API）。"""
import base64
import io
import json
import os
import sys

import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "llm_eval"))

import imaging  # noqa: E402
import run_two_stage as rts  # noqa: E402
from score_corners import _score_file  # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "fixtures", "stage2_crop_cases.json")
MASKS = [{"x0": 0, "y0": 0, "x1": 0.3, "y1": 0.06}, {"x0": 0, "y0": 0.95, "x1": 0.3, "y1": 1}]


# ---------- imaging ----------

def test_api_resized_size_matches_known_values():
    assert imaging.api_resized_size(1528, 3408) == (1155, 2576)
    assert imaging.api_resized_size(1240, 3408) == (937, 2576)
    assert imaging.api_resized_size(800, 600) == (800, 600)


def test_api_resized_size_always_fits():
    for w, h in [(1744, 3408), (3408, 1744), (4000, 4000), (2576, 2576)]:
        w2, h2 = imaging.api_resized_size(w, h)
        assert imaging.fits_api(w2, h2), (w, h)


def test_stage2_crop_boxes_match_js_fixture():
    with open(FIXTURE, encoding="utf-8") as f:
        fx = json.load(f)
    assert len(fx["cases"]) >= 4
    for c in fx["cases"]:
        assert imaging.stage2_crop_boxes(c["bodies"], c["imgW"], c["imgH"]) == c["expected"], c["name"]


def test_stage2_crop_boxes_hand_values():
    three = [
        {"index": 0, "bbox": [400, 100, 600, 200]},
        {"index": 1, "bbox": [380, 230, 620, 330]},
        {"index": 2, "bbox": [360, 360, 640, 480]},
    ]
    boxes = imaging.stage2_crop_boxes(three, 1000, 1000)
    assert boxes[0] == {"key": "top", "upperIndex": None, "lowerIndex": 0, "box": [300, 50, 700, 150]}
    assert boxes[1] == {"key": "0-1", "upperIndex": 0, "lowerIndex": 1, "box": [260, 150, 740, 280]}
    assert [b["key"] for b in boxes] == ["top", "0-1", "1-2"]


def test_stage2_crop_boxes_overlapping_pair_covers_both_endplates():
    tilted = [
        {"index": 0, "bbox": [400, 100, 600, 300]},
        {"index": 1, "bbox": [420, 140, 620, 340]},
    ]
    boxes = imaging.stage2_crop_boxes(tilted, 1000, 1000)
    assert boxes[1]["box"] == [290, 40, 730, 400]
    zero = imaging.stage2_crop_boxes([
        {"index": 0, "bbox": [200, 100, 400, 300]},
        {"index": 1, "bbox": [200, 160, 400, 360]},
    ], 1000, 1000)
    assert zero[1]["box"] == [100, 60, 500, 400]


def test_contrast_stretch_maps_percentiles_to_full_range():
    import numpy as np
    a = np.full((100, 100), 120, dtype=np.uint8)
    a[:, 50:] = 140
    a[0, 0] = 0      # outliers beyond 1st/99th percentile get clipped
    a[0, 1] = 255
    out = imaging.contrast_stretch(Image.fromarray(a).convert("RGB"))
    assert out.mode == "RGB" and out.size == (100, 100)
    o = np.asarray(out.convert("L"))
    assert o[50, 10] == 0 and o[50, 90] == 255
    flat = Image.new("RGB", (10, 10), (77, 77, 77))
    assert np.array_equal(np.asarray(imaging.contrast_stretch(flat)), np.asarray(flat))
    g = imaging.contrast_stretch(Image.fromarray(a), lo=0, hi=100)
    assert g.mode == "L" and np.asarray(g)[0, 0] == 0 and np.asarray(g)[0, 1] == 255


def test_contrast_stretch_ignores_black_pixels_for_percentiles():
    import numpy as np
    a = np.zeros((100, 100), dtype=np.uint8)   # 50% mask/air black
    a[:, 50:75] = 120
    a[:, 75:] = 140
    o = np.asarray(imaging.contrast_stretch(Image.fromarray(a)))
    assert o[10, 60] == 0 and o[10, 90] == 255  # percentiles from the 120/140 pixels only
    assert o[10, 10] == 0
    # fewer than 1% non-zero -> fall back to all pixels (no division blow-up, mapping stays sane)
    b = np.zeros((100, 100), dtype=np.uint8)
    b[0, :50] = 200                            # 0.5% non-zero
    ob = np.asarray(imaging.contrast_stretch(Image.fromarray(b)))
    assert ob.shape == (100, 100) and ob[50, 50] == 0


def test_render_grid_stretch_applies_before_gridlines():
    import numpy as np
    a = np.full((200, 200), 120, dtype=np.uint8)
    a[:, 100:] = 140
    img = Image.fromarray(a)
    plain = imaging.render_grid(img, [0, 0, 200, 200], 1, 1000)
    st = imaging.render_grid(img, [0, 0, 200, 200], 1, 1000, stretch=True)
    assert plain.getpixel((50, 150)) == (120, 120, 120)
    assert st.getpixel((50, 150)) == (0, 0, 0) and st.getpixel((150, 150)) == (255, 255, 255)


def test_stage2_crop_boxes_empty():
    assert imaging.stage2_crop_boxes([], 100, 100) == []


def test_apply_masks_blackens_relative_regions():
    img = Image.new("L", (200, 400), 255)
    out = imaging.apply_masks(img, MASKS[:1])
    px = out.load()
    # 左上 30% × 6% = 60 × 24 全黑
    assert all(px[x, y] == 0 for x in range(60) for y in range(24))
    # 其他不變
    assert all(px[x, y] == 255 for x in range(60, 200) for y in range(24))
    assert all(px[x, y] == 255 for x in range(200) for y in range(24, 400))
    assert img.getpixel((0, 0)) == 255  # 原圖不被修改


def test_apply_masks_rgba_becomes_opaque_black_and_rounds_outward():
    img = Image.new("RGBA", (101, 101), (255, 255, 255, 255))
    out = imaging.apply_masks(img, [{"x0": 0.105, "y0": 0.105, "x1": 0.205, "y1": 0.205}])
    # 10.605..20.705 → 像素 10..20（含）全黑
    assert out.getpixel((10, 10)) == (0, 0, 0, 255)
    assert out.getpixel((20, 20)) == (0, 0, 0, 255)
    assert out.getpixel((9, 15))[0] == 255
    assert out.getpixel((21, 15))[0] == 255


def test_render_grid_size_and_labels_use_original_coordinates():
    img = Image.new("L", (1000, 2000), 128)
    out = imaging.render_grid(img, [100, 200, 300, 260], zoom=2, step=25)
    assert out.size == (400, 120)
    assert out.mode == "RGB"
    # x=125 的格線落在 (125-100)*2 = 50
    col = [out.getpixel((50, y)) for y in range(40, 120)]
    assert any(p != (128, 128, 128) for p in col)


def test_render_grid_floor_size_never_exceeds_target():
    img = Image.new("L", (1528, 3408), 0)
    tw, th = imaging.api_resized_size(1528, 3408)
    out = imaging.render_grid(img, [0, 0, 1528, 3408], zoom=min(tw / 1528, th / 3408), step=200)
    assert out.size[0] <= tw and out.size[1] <= th
    assert imaging.fits_api(*out.size)


def test_to_png_b64_round_trip():
    img = Image.new("RGB", (7, 5), (1, 2, 3))
    data = imaging.to_png_b64(img)
    assert "\n" not in data
    back = Image.open(io.BytesIO(base64.b64decode(data)))
    assert back.format == "PNG" and back.size == (7, 5)


def test_visual_tokens():
    assert imaging.visual_tokens(1155, 2576) == 42 * 92
    assert imaging.visual_tokens(28, 29) == 2


# ---------- validate (ports of pipeline-core) ----------

def _stage1(**over):
    bodies = [{"index": i, "bbox": [400, 100 + i * 120, 600, 200 + i * 120]} for i in range(8)]
    s = {"bodies": bodies, "suggestedS1Index": 5, "anteriorDirection": "left"}
    s.update(over)
    return s


def test_validate_stage1_ok_and_errors():
    assert rts.validate_stage1(_stage1(), 1200, 1500) == {"ok": True, "errors": []}
    assert rts.validate_stage1(_stage1(suggestedS1Index=7), 1200, 1500)["ok"] is False
    assert rts.validate_stage1(_stage1(suggestedS1Index=6), 1200, 1500)["ok"] is False  # R15: two below S1
    few = _stage1()
    few["bodies"] = few["bodies"][:6]
    few["suggestedS1Index"] = 3
    assert rts.validate_stage1(few, 1200, 1500)["ok"] is False
    out = _stage1()
    out["bodies"][7]["bbox"] = [400, 940, 600, 1600]
    assert rts.validate_stage1(out, 1200, 1500)["ok"] is False
    assert rts.validate_stage1(_stage1(anteriorDirection="up"), 1200, 1500)["ok"] is False
    assert rts.validate_stage1({}, 1200, 1500)["ok"] is False


THREE = [
    {"index": 0, "bbox": [400, 100, 600, 200]},
    {"index": 1, "bbox": [380, 230, 620, 330]},
    {"index": 2, "bbox": [360, 360, 640, 480]},
]


def _pt(x, y):
    return {"x": x, "y": y}


def _stage2():
    return {"bodies": [
        {"index": 0, "superior": {"anterior": _pt(410, 100), "posterior": _pt(590, 102)},
         "inferior": {"anterior": _pt(410, 198), "posterior": _pt(590, 200)}, "uncertain": []},
        {"index": 1, "superior": {"anterior": _pt(390, 232), "posterior": _pt(610, 232)},
         "inferior": {"anterior": _pt(390, 328), "posterior": _pt(610, 330)}, "uncertain": ["dc"]},
        {"index": 2, "superior": {"anterior": _pt(370, 362), "posterior": _pt(630, 362)},
         "inferior": {"anterior": None, "posterior": None}, "uncertain": []},
    ]}


def test_validate_stage2_keeps_valid_points():
    boxes = imaging.stage2_crop_boxes(THREE, 1000, 1000)
    r = rts.validate_stage2(_stage2(), boxes, {"bodies": THREE, "anteriorDirection": "left"})
    assert r["needsManual"] == []
    assert r["bodies"][1] == {
        "index": 1, "bbox": [380, 230, 620, 330],
        "sup": {"a": _pt(390, 232), "p": _pt(610, 232)},
        "inf": {"a": _pt(390, 328), "p": _pt(610, 330)},
        "uncertain": ["dc"],
    }


def test_validate_stage2_rejects_outside_and_swapped():
    boxes = imaging.stage2_crop_boxes(THREE, 1000, 1000)
    s2 = _stage2()
    s2["bodies"][1]["superior"]["anterior"] = _pt(390, 120)
    s2["bodies"][2]["superior"] = {"anterior": _pt(630, 362), "posterior": _pt(370, 362)}
    r = rts.validate_stage2(s2, boxes, {"bodies": THREE, "anteriorDirection": "left"})
    assert r["bodies"][1]["sup"]["a"] is None
    assert r["bodies"][2]["sup"] == {"a": None, "p": None}
    assert r["needsManual"] == [1, 2]
    right = rts.validate_stage2(s2, boxes, {"bodies": THREE, "anteriorDirection": "right"})
    assert right["bodies"][2]["sup"] == {"a": _pt(630, 362), "p": _pt(370, 362)}


def test_validate_stage2_missing_body_and_bottom_inferior():
    boxes = imaging.stage2_crop_boxes(THREE, 1000, 1000)
    s2 = _stage2()
    s2["bodies"][2]["inferior"] = {"anterior": _pt(370, 470), "posterior": _pt(630, 470)}
    del s2["bodies"][1]
    r = rts.validate_stage2(s2, boxes, {"bodies": THREE, "anteriorDirection": "left"})
    assert r["bodies"][1]["sup"] == {"a": None, "p": None}
    assert r["bodies"][2]["inf"] == {"a": None, "p": None}
    assert r["needsManual"] == [1]


def test_validate_stage2_requires_stage1_bodies():
    boxes = imaging.stage2_crop_boxes(THREE, 1000, 1000)
    with pytest.raises(ValueError, match="stage1"):
        rts.validate_stage2(_stage2(), boxes, None)
    with pytest.raises(ValueError, match=r"stage1\.bodies"):
        rts.validate_stage2(_stage2(), boxes, {"anteriorDirection": "left"})


# ---------- request building / dry-run ----------

def _prompts():
    return rts.load_prompts()


def test_stage1_images_in_fixed_order_and_masked():
    img = Image.new("RGBA", (1528, 3408), (255, 255, 255, 255))
    p = _prompts()
    imgs = rts.stage1_images(img, p)
    assert [i["name"] for i in imgs] == ["panorama", "lumbosacral", "thoracolumbar"]
    for i in imgs:
        assert imaging.fits_api(*i["image"].size)
    pano = imgs[0]["image"]
    assert pano.size == (1154, 2576)  # floor of 1528 * 2576/3408; api_resized_size is 1155
    pw, ph = pano.size
    # 左下角（日期）在遮罩內：避開格線與刻度字取點
    assert pano.getpixel((int(0.15 * pw), int(0.98 * ph))) == (0, 0, 0)
    assert pano.getpixel((int(0.5 * pw), int(0.5 * ph))) == (255, 255, 255)
    # 胸腰錨點圖（原圖 y 0–45%）左上角（病歷號）是黑的；原圖 (229, 136) 不在格線上
    tl = imgs[2]
    z = tl["zoom"]
    assert tl["image"].getpixel((int(229 * z), int(136 * z))) == (0, 0, 0)


def test_build_stage1_request_shape():
    img = Image.new("RGBA", (1000, 2000), (200, 200, 200, 255))
    p = _prompts()
    req = rts.build_stage1_request(img, p, "claude-opus-5-5")
    assert req["model"] == "claude-opus-5-5"
    assert req["max_tokens"] == 32000  # R13: stage 1 gets 32k, stage 2 keeps 16k
    assert req["betas"] == ["server-side-fallback-2026-07-01"]
    assert req["fallbacks"] == "default"
    assert "thinking" not in req and "tool_choice" not in req
    assert req["output_config"]["effort"] == p["effort"]["stage1"]
    assert req["output_config"]["format"] == {"type": "json_schema", "schema": p["stage1"]["schema"]}
    assert req["system"] == p["stage1"]["system"]
    msgs = req["messages"]
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    content = msgs[0]["content"]
    images = [c for c in content if c["type"] == "image"]
    assert len(images) == 3
    for c in images:
        assert c["source"]["type"] == "base64" and c["source"]["media_type"] == "image/png"
        assert c["transformations"] == {"oversized_image": "error"}
    assert content[-1] == {"type": "text", "text": p["stage1"]["user"]}


def test_build_stage2_request_describes_each_crop():
    img = Image.new("RGBA", (1000, 1000), (200, 200, 200, 255))
    p = _prompts()
    stage1 = {"bodies": THREE, "anteriorDirection": "right"}
    req, boxes = rts.build_stage2_request(img, stage1, p, "claude-opus-5-5")
    content = req["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": p["stage2"]["user"]}
    rest = content[1:]
    assert len(rest) == 2 * len(boxes)
    for k, b in enumerate(boxes):
        text, image = rest[2 * k], rest[2 * k + 1]
        assert text["type"] == "text" and image["type"] == "image"
        t = text["text"]
        assert b["key"] in t
        assert "x {}-{}".format(b["box"][0], b["box"][2]) in t
        assert "y {}-{}".format(b["box"][1], b["box"][3]) in t
        assert "anterior is on the right side" in t.lower()
        if b["upperIndex"] is not None:
            assert "body {}".format(b["upperIndex"]) in t
        assert "body {}".format(b["lowerIndex"]) in t
    assert req["output_config"]["format"]["schema"] == p["stage2"]["schema"]
    assert req["max_tokens"] == 16000


def test_standin_bodies_from_gt():
    gt = {"vertebrae": [
        {"name": "L1", "points": {"anteriorSuperior": _pt(100, 100), "posteriorSuperior": _pt(200, 100),
                                  "posteriorInferior": _pt(200, 180), "anteriorInferior": _pt(100, 180)}},
        {"name": "L2", "points": {"anteriorSuperior": _pt(100, 200), "posteriorSuperior": _pt(200, 200),
                                  "posteriorInferior": _pt(200, 280), "anteriorInferior": _pt(100, 280)}},
    ]}
    bodies = rts.standin_bodies_from_gt(gt, 1000, 1000)
    assert [b["index"] for b in bodies] == list(range(len(bodies)))
    assert len(bodies) >= 4  # 上下各外推至少一節
    ys = [(b["bbox"][1] + b["bbox"][3]) / 2 for b in bodies]
    assert ys == sorted(ys)


# ---------- .env ----------

def test_load_env_key_parses_bom_quotes_crlf(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes('﻿# comment\r\nOTHER=1\r\nANTHROPIC_API_KEY="test-not-a-key"\r\n'.encode("utf-8"))
    assert rts.read_env_file(str(env)).get("ANTHROPIC_API_KEY") == "test-not-a-key"


def test_load_env_key_parses_utf16_powershell_file(tmp_path):
    # PowerShell 5.1 `Set-Content`/`>` writes UTF-16LE with BOM and CRLF
    env = tmp_path / ".env"
    env.write_bytes("ANTHROPIC_API_KEY=test-not-a-key  \r\n".encode("utf-16"))
    assert env.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")
    assert rts.read_env_file(str(env)) == {"ANTHROPIC_API_KEY": "test-not-a-key"}
    env.write_bytes(b"\xff\xfe" + "ANTHROPIC_API_KEY='test-not-a-key'".encode("utf-16-le"))
    assert rts.read_env_file(str(env))["ANTHROPIC_API_KEY"] == "test-not-a-key"
    env.write_bytes("ANTHROPIC_API_KEY=test-not-a-key\n".encode("utf-16-le"))  # no BOM
    assert rts.read_env_file(str(env))["ANTHROPIC_API_KEY"] == "test-not-a-key"
    env.write_bytes("ANTHROPIC_API_KEY=test-not-a-key\n".encode("utf-8"))
    assert rts.read_env_file(str(env))["ANTHROPIC_API_KEY"] == "test-not-a-key"


def test_resolve_api_key_prefers_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    assert rts.resolve_api_key(str(env)) == "from-env"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert rts.resolve_api_key(str(env)) == "from-file"
    assert rts.resolve_api_key(str(tmp_path / "missing.env")) is None


# ---------- output format is readable by score_corners ----------

def _gt_levels():
    gt = {"T12": {"AI": (100.0, 40.0), "PI": (160.0, 42.0)}}
    for i, name in enumerate(["L1", "L2", "L3", "L4", "L5"]):
        y = 60.0 + i * 50.0
        gt[name] = {"AS": (100.0, y), "PS": (160.0, y + 2), "PI": (160.0, y + 40), "AI": (100.0, y + 38)}
    gt["S1"] = {"AS": (100.0, 320.0), "PS": (160.0, 322.0)}
    return gt


def test_case_record_is_scored_by_score_corners(tmp_path):
    gt = _gt_levels()
    order = ["T11", "T12", "L1", "L2", "L3", "L4", "L5", "S1", "S2"]

    def end(c, a, p):
        return {"a": {"x": c[a][0], "y": c[a][1]} if a in c else None,
                "p": {"x": c[p][0], "y": c[p][1]} if p in c else None}

    bodies = []
    for i, name in enumerate(order):
        c = gt.get(name, {})
        bodies.append({"index": i, "bbox": [0, 0, 1, 1], "sup": end(c, "AS", "PS"),
                       "inf": end(c, "AI", "PI"), "uncertain": []})
    stage1 = {"bodies": [{"index": i, "bbox": [0, 0, 1, 1]} for i in range(9)], "suggestedS1Index": 7}
    rec = rts.case_record("case01", "claude-opus-5-5", stage1, bodies, None,
                          [{"input_tokens": 10, "output_tokens": 5}, {"input_tokens": 3, "output_tokens": 2}],
                          ["claude-opus-5-5", "claude-opus-5-5"], [1.0, 2.0])
    assert rec["labels"] == order
    assert set(rec) >= {"id", "model", "labels", "bodies", "stage1", "usage", "served_model", "latency_s"}
    path = tmp_path / "case01.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    r = _score_file(gt, str(path))
    assert r["shift"] == 0
    assert r["coverage"] == (24, 24)
    assert max(r["corner_errors"]) == 0


def test_failed_record_is_harmless_for_score_corners(tmp_path):
    rec = rts.failed_record("case02", "claude-opus-5-5", "stage1 refusal", stage1=None,
                            usage=[{"input_tokens": 1, "output_tokens": 0}], served_model=["x"],
                            latency_s=[0.5], stop_details={"category": None})
    assert rec["status"] == "failed" and rec["bodies"] == [] and rec["labels"] == []
    path = tmp_path / "case02.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    r = _score_file(_gt_levels(), str(path))
    assert r["coverage"][0] == 0


def test_summarize_costs():
    recs = [
        {"id": "case01", "status": "ok", "usage": [{"input_tokens": 1_000_000, "output_tokens": 0},
                                                   {"input_tokens": 0, "output_tokens": 100_000}],
         "latency_s": [10.0, 20.0], "served_model": ["claude-opus-5-5", "claude-opus-5-5"]},
        {"id": "case02", "status": "failed", "usage": [{"input_tokens": 0, "output_tokens": 0}],
         "latency_s": [4.0], "served_model": ["claude-opus-4-8"]},
    ]
    s = rts.summarize(recs, "claude-opus-5-5")
    assert s["input_tokens"] == 1_000_000 and s["output_tokens"] == 100_000
    assert s["estimated_cost_usd"] == pytest.approx(4.0 + 2.0)
    assert s["failed"] == ["case02"]
    assert s["served_model_mismatch"] == ["case02"]
    assert s["gate"]["excluded_fallback_served"] == ["case02"]
    assert s["gate"]["counted_as_wrong_failed"] == []
    s2 = rts.summarize(recs[:1] + [{**recs[1], "served_model": ["claude-opus-5-5"]}], "claude-opus-5-5")
    assert s2["gate"]["counted_as_wrong_failed"] == ["case02"] and s2["gate"]["excluded_fallback_served"] == []
    assert s["mean_latency_s"] == pytest.approx((30.0 + 4.0) / 2)


# ---------- paid path, exercised with a stub client (no network) ----------

class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}


def _msg(stop_reason="end_turn", payload=None, stop_details=None, model="claude-opus-5-5"):
    content = [_Obj(type="thinking", thinking="")]
    if payload is not None:
        content.append(_Obj(type="text", text=json.dumps(payload)))
    return _Obj(model=model, stop_reason=stop_reason, stop_details=stop_details, content=content,
                usage=_Obj(input_tokens=100, output_tokens=10))


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        if isinstance(self.msg, Exception):
            raise self.msg
        return self.msg


class _FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def stream(self, **req):
        self.calls.append(req)
        return _Stream(self.script.pop(0))


def _s1_payload(n=8):
    bodies = [{"index": i, "bbox": [200, 100 + i * 150, 400, 220 + i * 150]} for i in range(n)]
    return {"bodies": bodies, "suggestedS1Index": max(0, n - 3), "numberingConfidence": "high",
            "numberingEvidence": "e", "alternativeHypothesis": "a", "anteriorDirection": "left",
            "qualitative": {}}


def _s2_payload(s1):
    out = []
    for b in s1["bodies"]:
        x0, y0, x1, y1 = b["bbox"]
        out.append({"index": b["index"],
                    "superior": {"anterior": _pt(x0 + 5, y0 + 2), "posterior": _pt(x1 - 5, y0 + 2)},
                    "inferior": {"anterior": _pt(x0 + 5, y1 - 2), "posterior": _pt(x1 - 5, y1 - 2)},
                    "uncertain": []})
    return {"bodies": out}


def test_main_paid_path_with_stub_client(tmp_path, monkeypatch, capsys):
    import anthropic
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    aliases = {}
    for k in range(1, 6):
        Image.new("RGBA", (600, 1400), (128, 128, 128, 255)).save(img_dir / f"chart{k}.png")
        aliases[f"case0{k}"] = f"chart{k}"
    (tmp_path / "case_aliases.json").write_text(json.dumps({"aliases": aliases}), encoding="utf-8")

    s1 = _s1_payload()
    refusal = _Obj(type="refusal", category="cyber", explanation="x")
    script = [
        _msg(payload=s1), _msg(payload=_s2_payload(s1)),            # case01 ok
        _msg(stop_reason="refusal", stop_details=refusal),           # case02 stage-1 refusal
        _msg(payload=s1), _msg(stop_reason="max_tokens"),            # case03 stage-2 max_tokens
        _msg(payload=_s1_payload(3)),                                # case04 stage-1 invalid
        _msg(stop_reason="schema_enforcement_failed"),               # case05 stage-1 schema_enforcement_failed
    ]
    fake = _FakeMessages(script)
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: _Obj(beta=_Obj(messages=fake)))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    out = tmp_path / "run"
    assert rts.main(["--images", str(img_dir), "--out", str(out)]) == 0
    assert len(fake.calls) == 7 and fake.script == []
    printed = capsys.readouterr().out
    assert "test-not-a-key" not in printed and "chart" not in printed

    ok = json.loads((out / "case01.json").read_text(encoding="utf-8"))
    assert ok["status"] == "ok" and ok["needsManual"] == []
    assert ok["labels"] == ["L1", "L2", "L3", "L4", "L5", "S1", "S2", None]  # S1 = index 5 of 8
    assert ok["served_model"] == ["claude-opus-5-5"] * 2 and len(ok["usage"]) == 2
    assert ok["bodies"][0]["sup"]["a"] == _pt(205, 102)
    assert ok["bodies"][-1]["inf"] == {"a": None, "p": None}

    f2 = json.loads((out / "failed" / "case02.json").read_text(encoding="utf-8"))
    assert f2["error"] == "stage1 refusal" and f2["stop_details"]["category"] == "cyber"
    assert len(f2["served_model"]) == 1
    f3 = json.loads((out / "failed" / "case03.json").read_text(encoding="utf-8"))
    assert f3["error"] == "stage2 max_tokens" and len(f3["served_model"]) == 2 and f3["stage1"] == s1
    f4 = json.loads((out / "failed" / "case04.json").read_text(encoding="utf-8"))
    assert f4["error"].startswith("stage1 invalid") and len(f4["served_model"]) == 1
    f5 = json.loads((out / "failed" / "case05.json").read_text(encoding="utf-8"))
    assert f5["error"] == "stage1 schema_enforcement_failed" and len(f5["served_model"]) == 1
    assert not (out / "case02.json").exists()

    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summ["ok"] == ["case01"] and summ["failed"] == ["case02", "case03", "case04", "case05"]
    assert summ["input_tokens"] == 700 and summ["served_model_mismatch"] == []

    # every request has the agreed shape
    for req in fake.calls:
        assert req["betas"] == ["server-side-fallback-2026-07-01"] and req["fallbacks"] == "default"
        assert "thinking" not in req and "tool_choice" not in req


def test_prices_include_opus_5_6():
    assert rts.PRICES["claude-opus-5-6"] == (4.0, 20.0)


def test_call_stage_non_end_turn_and_last_text_block():
    # 非 end_turn 一律不解析，info["error"] 為 stop_reason；end_turn 取最後一個 text block
    for sr in ("schema_enforcement_failed", "pause_turn"):
        fake = _FakeMessages([_msg(stop_reason=sr, payload={"ok": 1})])
        client = _Obj(beta=_Obj(messages=fake))
        out, info = rts.call_stage(client, {})
        assert out is None and info["error"] == sr
    m = _msg(payload={"first": 1})
    m.content.append(_Obj(type="text", text=json.dumps({"last": 2})))
    out, info = rts.call_stage(_Obj(beta=_Obj(messages=_FakeMessages([m]))), {})
    assert out == {"last": 2} and info["error"] is None


def test_api_error_case_counts_as_wrong_not_excluded(tmp_path, monkeypatch, capsys):
    """R9: a typed API error leaves served_model [None]; it is a failure counted at the gate,
    not a fallback-served exclusion."""
    import anthropic
    import httpx
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    aliases = {}
    for k in (1, 2):
        Image.new("RGBA", (600, 1400), (128, 128, 128, 255)).save(img_dir / f"chart{k}.png")
        aliases[f"case0{k}"] = f"chart{k}"
    (tmp_path / "case_aliases.json").write_text(json.dumps({"aliases": aliases}), encoding="utf-8")
    s1 = _s1_payload()
    err = anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
    fake = _FakeMessages([err, _msg(payload=s1), _msg(payload=_s2_payload(s1))])
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key: _Obj(beta=_Obj(messages=fake)))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    out = tmp_path / "run"
    assert rts.main(["--images", str(img_dir), "--out", str(out)]) == 0
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summ["failed"] == ["case01"] and summ["ok"] == ["case02"]
    assert summ["served_model_mismatch"] == []
    assert summ["gate"]["counted_as_wrong_failed"] == ["case01"]
    assert summ["gate"]["excluded_fallback_served"] == []
    f1 = json.loads((out / "failed" / "case01.json").read_text(encoding="utf-8"))
    assert f1["error"] == "stage1 APIConnectionError" and f1["served_model"] == [None]


def test_call_stage_catches_apierror_base():
    import anthropic
    import httpx
    err = anthropic.APIError("boom", request=httpx.Request("POST", "https://example.invalid"), body=None)
    fake = _FakeMessages([err])
    parsed, info = rts.call_stage(_Obj(beta=_Obj(messages=fake)), {})
    assert parsed is None and info["error"].startswith("APIError")


def test_main_without_key_exits_without_calling(tmp_path, monkeypatch):
    import anthropic
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (tmp_path / "case_aliases.json").write_text(json.dumps({"aliases": {"case01": "c"}}), encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: pytest.fail("client must not be built"))
    rc = rts.main(["--images", str(img_dir), "--out", str(tmp_path / "o"),
                   "--env", str(tmp_path / "none.env")])
    assert rc == 2


def test_zero_area_crop_box_is_rejected():
    img = Image.new("RGB", (600, 1400), (128, 128, 128))
    with pytest.raises(ValueError, match="zero width or height"):
        rts.stage2_images(img, [{"key": "0-1", "upperIndex": 0, "lowerIndex": 1, "box": [10, 230, 300, 230]}],
                          rts.load_prompts())


def test_anchors_and_crops_are_stretched_but_not_panorama():
    import numpy as np
    a = np.full((1400, 600), 120, dtype=np.uint8)
    a[:, 300:] = 140
    img = Image.fromarray(a).convert("RGBA")
    p = rts.load_prompts()
    s1 = rts.stage1_images(img, p)
    pano, ls = s1[0]["image"], s1[1]["image"]
    assert pano.getpixel((int(0.4 * pano.size[0]), int(0.5 * pano.size[1]))) == (120, 120, 120)
    lz = s1[1]["zoom"]
    assert ls.getpixel((int(250 * lz), int((1050 - s1[1]["box"][1]) * lz))) != (120, 120, 120)
    crops = rts.stage2_images(img, [{"key": "0-1", "upperIndex": 0, "lowerIndex": 1,
                                     "box": [210, 500, 390, 600]}], p)
    c = crops[0]["image"]
    assert c.getpixel((int(50 * crops[0]["zoom"]), 30)) == (0, 0, 0)  # x=260 -> 120 -> darkest


def test_sdk_accepts_every_request_kwarg():
    import inspect
    import anthropic
    client = anthropic.Anthropic(api_key="test-not-a-key")  # constructing sends nothing
    img = Image.new("RGB", (600, 1400), (128, 128, 128))
    p = rts.load_prompts()
    req1 = rts.build_stage1_request(img, p, "claude-opus-5-5")
    req2, _ = rts.build_stage2_request(img, _s1_payload(), p, "claude-opus-5-5")
    sig = inspect.signature(client.beta.messages.stream)
    sig.bind(**req1)
    sig.bind(**req2)
