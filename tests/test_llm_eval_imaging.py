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
    assert boxes[0] == {"key": "top", "upperIndex": None, "lowerIndex": 0, "box": [360, 65, 640, 135]}
    assert boxes[1] == {"key": "0-1", "upperIndex": 0, "lowerIndex": 1, "box": [332, 165, 668, 265]}
    assert [b["key"] for b in boxes] == ["top", "0-1", "1-2"]


def test_stage2_crop_boxes_inverted_pair_is_normalized():
    tilted = [
        {"index": 0, "bbox": [400, 100, 600, 300]},
        {"index": 1, "bbox": [420, 140, 620, 340]},
    ]
    boxes = imaging.stage2_crop_boxes(tilted, 1000, 1000)
    assert boxes[1]["box"] == [356, 210, 664, 230]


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
    s = {"bodies": bodies, "suggestedS1Index": 6, "anteriorDirection": "left"}
    s.update(over)
    return s


def test_validate_stage1_ok_and_errors():
    assert rts.validate_stage1(_stage1(), 1200, 1500) == {"ok": True, "errors": []}
    assert rts.validate_stage1(_stage1(suggestedS1Index=7), 1200, 1500)["ok"] is False
    few = _stage1()
    few["bodies"] = few["bodies"][:6]
    few["suggestedS1Index"] = 4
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
    assert pano.size == (1155, 2576) or imaging.fits_api(*pano.size)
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
    assert req["max_tokens"] == 16000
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
    assert s["mean_latency_s"] == pytest.approx((30.0 + 4.0) / 2)
