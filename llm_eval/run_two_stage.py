"""Two-stage Claude evaluation (approach B) on the physician-annotated cases.

Stage 1: masked panorama + lumbosacral anchor + thoracolumbar anchor (in that order)
         -> body list, S1 index, qualitative findings.
Stage 2: one gridded crop per endplate junction, each preceded by a text block naming its
         key, body indices, original-pixel box and anterior side -> four corners per body.

Prompts, schemas, mask boxes and anchor crops come from the pipeline-prompts block of
spine-ai-report.html, so the browser page and this script never drift apart.

    # no API call: build both requests, print image sizes and token estimates
    python llm_eval/run_two_stage.py --images Images/202611 --dry-run \
        [--save-images llm_eval/runs/mask_check]

    # paid run (needs ANTHROPIC_API_KEY in the environment or in the repo-root .env)
    python llm_eval/run_two_stage.py --images Images/202611 \
        --out llm_eval/runs/<date>_<model>_<effort> [--model claude-opus-5-5|claude-opus-5-6] [--only case01,case02]

Outputs and printed text use caseNN ids only; chart numbers are used only to open files.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import imaging  # noqa: E402
from html_blocks import read_json_block  # noqa: E402
from score_corners import REGION_LABELS, assign_labels  # noqa: E402

HTML = os.path.join(REPO, "spine-ai-report.html")
DEFAULT_MODEL = "claude-opus-5-5"
BETAS = ["server-side-fallback-2026-07-01"]
MAX_TOKENS = {"stage1": 32000, "stage2": 16000}  # R13: stage 1 needs room for its thinking
PANORAMA_STEP, ANCHOR_STEP, CROP_STEP = 200, 100, 25
# USD per million tokens (input, output); claude-api skill model table, cached 2026-11-03
# claude-opus-5-6: official model page, checked 2026-12-22 (same price as 5.5)
PRICES = {
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
}


# per-region settings; the lumbar entry is the default everywhere
REGIONS = {
    "L": {"anchor_label": "S1", "anchor_field": "suggestedS1Index",
          "crop_names": ("lumbosacral", "thoracolumbar"), "bottom": False},
    "C": {"anchor_label": "C2", "anchor_field": "suggestedC2Index",
          "crop_names": ("craniocervical", "cervicothoracic"), "bottom": True},
}


def load_prompts(html_path=HTML):
    return read_json_block(html_path, "pipeline-prompts")


def region_prompts(prompts, region="L"):
    """Same as UiCore.promptsFor: L returns the object itself; C uses the `cervical` sub-object and
    shares the lumbar stage-2 schema. Idempotent: prompts already reduced to region C pass through."""
    if region != "C" or "cervical" not in prompts:
        return prompts
    c = prompts["cervical"]
    return {"version": prompts.get("version"), "effort": prompts["effort"],
            "maskDefaults": prompts["maskDefaults"], "anchorCrops": c["anchorCrops"],
            "stage1": c["stage1"],
            "stage2": {"system": c["stage2"]["system"], "user": c["stage2"]["user"],
                       "schema": prompts["stage2"]["schema"]}}


# ---------- credentials (never printed) ----------

def read_env_file(path):
    """Tiny KEY=VALUE parser: UTF-16 (PowerShell) / UTF-8-sig / UTF-8 by BOM, CRLF, comments,
    `export`, and quotes handled."""
    out = {}
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return out
    lines = _decode_env(raw).splitlines()
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        out[key] = val
    return out


def _decode_env(raw):
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")  # BOM selects LE/BE and is consumed
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    if len(raw) >= 2 and raw[1:2] == b"\x00" and raw[0:1] != b"\x00":
        return raw.decode("utf-16-le")  # BOM-less UTF-16LE
    return raw.decode("utf-8", errors="replace")


def resolve_api_key(env_path=None):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    return read_env_file(env_path or os.path.join(REPO, ".env")).get("ANTHROPIC_API_KEY") or None


# ---------- validation (ports of PipelineCore.validateStage1 / validateStage2) ----------

def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _check_stage1_bodies(bodies, img_w, img_h, errors):
    """Shared by validate_stage1 and validate_stage1_cervical (R7): consecutive index, a 4-number bbox
    inside the image, centre y strictly increasing top to bottom."""
    prev_cy = -math.inf
    for i, b in enumerate(bodies):
        if not isinstance(b, dict) or b.get("index") != i:
            errors.append(f"第 {i + 1} 節的 index 應為 {i}")
        bb = b.get("bbox") if isinstance(b, dict) else None
        if not isinstance(bb, list) or len(bb) != 4 or not all(_is_num(v) for v in bb):
            errors.append(f"第 {i + 1} 節的 bbox 不是 4 個數字")
            continue
        x0, y0, x1, y1 = bb
        if not (x0 >= 0 and y0 >= 0 and x1 <= img_w and y1 <= img_h and x0 < x1 and y0 < y1):
            errors.append(f"第 {i + 1} 節的 bbox 超出影像或寬高不為正")
        cy = (y0 + y1) / 2  # tilted bodies overlap, so compare centres only
        if not cy > prev_cy:
            errors.append(f"第 {i + 1} 節沒有在上一節下方")
        prev_cy = cy


def validate_stage1(result, img_w, img_h):
    errors = []
    bodies = result.get("bodies") if isinstance(result, dict) else None
    if not isinstance(bodies, list):
        return {"ok": False, "errors": ["bodies 不是陣列"]}
    if len(bodies) < 7:
        errors.append(f"椎體只有 {len(bodies)} 節（至少 7 節）")
    _check_stage1_bodies(bodies, img_w, img_h, errors)
    s1 = result.get("suggestedS1Index")
    if not _is_int(s1) or s1 < 0 or s1 > len(bodies) - 3:
        errors.append(f"suggestedS1Index（{s1}）必須是 0 到 {len(bodies) - 3}，S1 下方至少還要兩節")
    if result.get("anteriorDirection") not in ("left", "right"):
        errors.append("anteriorDirection 必須是 left 或 right")
    return {"ok": not errors, "errors": errors}


REGION_CHECKS = ("cervical", "lumbar", "other")


def validate_stage1_cervical(result, img_w, img_h):
    """Port of PipelineCore.validateStage1Cervical: at most one body above C2, at least C3 and C4
    below it; lowestVisibleLevel is a body index."""
    errors = []
    bodies = result.get("bodies") if isinstance(result, dict) else None
    if not isinstance(bodies, list):
        return {"ok": False, "errors": ["bodies 不是陣列"]}
    if len(bodies) < 3:
        errors.append(f"椎體只有 {len(bodies)} 節（至少 3 節）")
    _check_stage1_bodies(bodies, img_w, img_h, errors)
    c2 = result.get("suggestedC2Index")
    c2_max = min(1, len(bodies) - 3)
    if not _is_int(c2) or c2 < 0 or c2 > c2_max:
        errors.append(f"suggestedC2Index（{c2}）必須是 0 到 {c2_max}，C2 上方最多一節、下方至少還要兩節")
    v = result.get("lowestVisibleLevel")
    v_min = (c2 if _is_int(c2) else 0) + 2
    if not _is_int(v) or v < v_min or v > len(bodies) - 1:
        errors.append(f"lowestVisibleLevel（{v}）必須是 {v_min} 到 {len(bodies) - 1}，至少要看得到 C4")
    if result.get("anteriorDirection") not in ("left", "right"):
        errors.append("anteriorDirection 必須是 left 或 right")
    if result.get("regionCheck") not in REGION_CHECKS:
        errors.append(f"regionCheck（{result.get('regionCheck')}）必須是 cervical、lumbar 或 other")
    return {"ok": not errors, "errors": errors}


def anchor_crop_coverage(gt_corners, img_h, anchor_crops):
    """Free check (no API): do the two cervical anchor crops contain the GT points they must show?
    craniocervical: every C2 and C3 point; cervicothoracic: every point of C6 and the levels below.
    Uses the same pixel box as stage1_images (floor/ceil of the relative range)."""
    def inside(name, levels):
        a = anchor_crops[name]
        y0, y1 = max(0, math.floor(a["y0"] * img_h)), min(img_h, math.ceil(a["y1"] * img_h))
        return all(y0 <= p[1] <= y1 for lv in levels for p in (gt_corners.get(lv) or {}).values())
    order = REGION_LABELS["C"][0]
    return {"craniocervical": inside("craniocervical", ("C2", "C3")),
            "cervicothoracic": inside("cervicothoracic", order[order.index("C6"):])}


def _as_pt(p):
    if isinstance(p, dict) and _is_num(p.get("x")) and _is_num(p.get("y")):
        return {"x": p["x"], "y": p["y"]}
    return None


def _in_box(p, box):
    return box[0] <= p["x"] <= box[2] and box[1] <= p["y"] <= box[3]


def validate_stage2(result, crop_boxes, stage1):
    """stage1 supplies each body's bbox and anteriorDirection. Points outside their crop,
    swapped anterior/posterior, or superior below inferior become null; such bodies are listed
    in needsManual. Model-returned nulls stay null and are not listed (ruling R4)."""
    if stage1 is None:
        raise ValueError("validate_stage2 needs stage1 (the stage-1 result) as its third argument")
    if not isinstance(stage1, dict) or not isinstance(stage1.get("bodies"), list):
        raise ValueError("validate_stage2: stage1.bodies is not a list")
    anterior_left = stage1.get("anteriorDirection") != "right"
    by_index = {}
    raw_bodies = result.get("bodies") if isinstance(result, dict) else None
    for b in raw_bodies if isinstance(raw_bodies, list) else []:
        if isinstance(b, dict) and _is_int(b.get("index")) and b["index"] not in by_index:
            by_index[b["index"]] = b
    sup_box, inf_box = {}, {}
    for c in crop_boxes or []:
        if c.get("lowerIndex") is not None:
            sup_box[c["lowerIndex"]] = c["box"]
        if c.get("upperIndex") is not None:
            inf_box[c["upperIndex"]] = c["box"]
    needs_manual, bodies = [], []
    for s in stage1["bodies"]:
        idx = s.get("index")
        raw = by_index.get(idx)
        bad = raw is None

        def endplate(side, box):
            nonlocal bad
            e = raw.get(side) if raw and isinstance(raw.get(side), dict) else {}
            out = {"a": _as_pt(e.get("anterior")), "p": _as_pt(e.get("posterior"))}
            for k in ("a", "p"):
                if not out[k]:
                    continue
                if not box:
                    out[k] = None  # crop not sent (lowest body's inferior endplate): not an error
                    continue
                if not _in_box(out[k], box):
                    out[k] = None
                    bad = True
            if out["a"] and out["p"] and (out["a"]["x"] >= out["p"]["x"] if anterior_left
                                          else out["a"]["x"] <= out["p"]["x"]):
                out["a"] = out["p"] = None
                bad = True
            return out

        sup = endplate("superior", sup_box.get(idx))
        inf = endplate("inferior", inf_box.get(idx))
        for k in ("a", "p"):
            if sup[k] and inf[k] and sup[k]["y"] >= inf[k]["y"]:
                sup[k] = inf[k] = None
                bad = True
        if bad:
            needs_manual.append(idx)
        unc = raw.get("uncertain") if raw else None
        bodies.append({
            "index": idx,
            "bbox": list(s["bbox"]) if s.get("bbox") else None,
            "sup": sup, "inf": inf,
            "uncertain": [str(u) for u in unc] if isinstance(unc, list) else [],
        })
    return {"bodies": bodies, "needsManual": needs_manual}


# ---------- images and requests ----------

def load_case_image(path, case_id):
    """Open without letting the chart-number path reach tracebacks or logs."""
    from PIL import Image
    try:
        img = Image.open(path)
        img.load()
        return img
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"{case_id}: cannot open image ({type(e).__name__})") from None


def masked_image(img, prompts):
    """The only source for every image that is sent: RGB with maskDefaults burned in."""
    return imaging.apply_masks(img.convert("RGB"), prompts["maskDefaults"])


def _check_fits(name, im):
    if not imaging.fits_api(*im.size):
        raise ValueError(f"{name} {im.size} exceeds the API image limits")


def stage1_images(img, prompts, region="L"):
    """[panorama, anchor 1, anchor 2], each cut from the masked image (names from REGIONS)."""
    prompts = region_prompts(prompts, region)
    base = masked_image(img, prompts)
    W, H = base.size
    tw, th = imaging.api_resized_size(W, H)
    z = min(tw / W, th / H)
    out = [{"name": "panorama", "box": [0, 0, W, H], "zoom": z, "step": PANORAMA_STEP,
            "image": imaging.render_grid(base, [0, 0, W, H], z, PANORAMA_STEP)}]
    for name in REGIONS[region]["crop_names"]:
        a = prompts["anchorCrops"][name]
        box = [0, max(0, math.floor(a["y0"] * H)), W, min(H, math.ceil(a["y1"] * H))]
        cw, ch = box[2] - box[0], box[3] - box[1]
        rw, rh = imaging.api_resized_size(cw, ch)
        z = min(1.0, rw / cw, rh / ch)
        out.append({"name": name, "box": box, "zoom": z, "step": ANCHOR_STEP,
                    "image": imaging.render_grid(base, box, z, ANCHOR_STEP, stretch=True)})
    for o in out:
        _check_fits(o["name"], o["image"])
    return out


def stage2_images(img, crop_boxes, prompts):
    base = masked_image(img, prompts)
    out = []
    for c in crop_boxes:
        box = c["box"]
        w, h = box[2] - box[0], box[3] - box[1]
        if w <= 0 or h <= 0:
            raise ValueError(f"crop {c['key']} has zero width or height (overlapping bodies?)")
        z = imaging.crop_zoom(box)
        rw, rh = imaging.api_resized_size(max(1, math.floor(w * z)), max(1, math.floor(h * z)))
        z = min(z, rw / w, rh / h)
        im = imaging.render_grid(base, box, z, CROP_STEP, stretch=True)
        _check_fits("crop " + c["key"], im)
        out.append({"name": "crop_" + c["key"], "crop": c, "zoom": z, "step": CROP_STEP, "image": im})
    return out


def image_block(im):
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": imaging.to_png_b64(im)},
        "transformations": {"oversized_image": "error"},
    }


def _request(prompts, stage, model, content):
    return {
        "model": model,
        "max_tokens": MAX_TOKENS[stage],
        "system": prompts[stage]["system"],
        "messages": [{"role": "user", "content": content}],
        "output_config": {"effort": prompts["effort"][stage],
                          "format": {"type": "json_schema", "schema": prompts[stage]["schema"]}},
        "betas": list(BETAS),
        "fallbacks": "default",
    }


def build_stage1_request(img, prompts, model, images=None, region="L"):
    prompts = region_prompts(prompts, region)
    images = images or stage1_images(img, prompts, region)
    content = [image_block(i["image"]) for i in images]
    content.append({"type": "text", "text": prompts["stage1"]["user"]})
    return _request(prompts, "stage1", model, content)


def crop_text(c, anterior):
    x0, y0, x1, y1 = c["box"]
    if c["upperIndex"] is None:
        what = f"superior endplate of body {c['lowerIndex']}"
    elif c["lowerIndex"] is None:
        what = f"inferior endplate of body {c['upperIndex']}"
    else:
        what = (f"inferior endplate of body {c['upperIndex']} and "
                f"superior endplate of body {c['lowerIndex']}")
    return (f"Crop {c['key']}: {what}. Original-image pixel range x {x0}-{x1}, y {y0}-{y1}. "
            f"Anterior is on the {anterior} side of the image.")


def build_stage2_request(img, stage1, prompts, model, images=None, region="L"):
    prompts = region_prompts(prompts, region)
    W, H = img.size
    boxes = imaging.stage2_crop_boxes(stage1["bodies"], W, H, bottom=REGIONS[region]["bottom"])
    images = images or stage2_images(img, boxes, prompts)
    anterior = "right" if stage1.get("anteriorDirection") == "right" else "left"
    content = [{"type": "text", "text": prompts["stage2"]["user"]}]
    for i in images:
        content.append({"type": "text", "text": crop_text(i["crop"], anterior)})
        content.append(image_block(i["image"]))
    return _request(prompts, "stage2", model, content), boxes


# ---------- records ----------

def case_record(case_id, model, stage1, bodies, stage2, usage, served_model, latency_s,
                needs_manual=None, region="L"):
    cfg = REGIONS[region]
    labels = assign_labels(len(bodies), stage1[cfg["anchor_field"]], cfg["anchor_label"],
                           REGION_LABELS[region][0])
    return {
        "id": case_id, "model": model, "status": "ok",
        "labels": labels, "bodies": bodies,
        "needsManual": list(needs_manual or []),
        "stage1": stage1, "stage2": stage2,
        "usage": usage, "served_model": served_model, "latency_s": latency_s,
    }


def failed_record(case_id, model, error, stage1=None, usage=None, served_model=None,
                  latency_s=None, stop_details=None, stage2=None):
    # empty bodies/labels keep score_corners from crashing if the file is ever scored;
    # failed cases are written under <out>/failed/ and must count as wrong at the gate
    return {
        "id": case_id, "model": model, "status": "failed", "error": error,
        "stop_details": stop_details, "labels": [], "bodies": [],
        "stage1": stage1, "stage2": stage2,
        "usage": usage or [], "served_model": served_model or [], "latency_s": latency_s or [],
    }


def summarize(records, model):
    pin, pout = PRICES.get(model, (float("nan"), float("nan")))
    tin = tout = cw = cr = 0
    for r in records:
        for u in r.get("usage") or []:
            tin += u.get("input_tokens") or 0
            tout += u.get("output_tokens") or 0
            cw += u.get("cache_creation_input_tokens") or 0
            cr += u.get("cache_read_input_tokens") or 0
    cost = (tin * pin + cw * pin * 1.25 + cr * pin * 0.1 + tout * pout) / 1e6
    lat = [sum(r.get("latency_s") or []) for r in records]
    return {
        "model": model,
        "cases": [r["id"] for r in records],
        "ok": [r["id"] for r in records if r.get("status") == "ok"],
        "failed": [r["id"] for r in records if r.get("status") != "ok"],
        "served_model_mismatch": [r["id"] for r in records
                                  if any(m is not None and m != model for m in r.get("served_model") or [])],
        "input_tokens": tin, "output_tokens": tout,
        "cache_creation_input_tokens": cw, "cache_read_input_tokens": cr,
        "estimated_cost_usd": round(cost, 4),
        "gate": {
            "excluded_fallback_served": [r["id"] for r in records
                                         if any(m is not None and m != model
                                                for m in r.get("served_model") or [])],
            "counted_as_wrong_failed": [r["id"] for r in records if r.get("status") != "ok"
                                        and not any(m is not None and m != model
                                                    for m in r.get("served_model") or [])],
            "note": "failed cases count as level wrong with 0 corners covered; "
                    "fallback-served cases are excluded (score_corners.py reads this file)",
        },
        "price_note": "requested-model list price; a fallback-served call is billed at its own rate",
        "mean_latency_s": (sum(lat) / len(lat)) if lat else None,
    }


# ---------- API call ----------

def call_stage(client, req):
    """Returns (parsed JSON or None, info). Never raises for API errors."""
    import anthropic
    info = {"usage": {}, "served_model": None, "latency_s": None, "stop_reason": None,
            "stop_details": None, "error": None}
    t = time.monotonic()
    try:
        with client.beta.messages.stream(**req) as stream:
            msg = stream.get_final_message()
    except anthropic.BadRequestError as e:
        info["error"] = f"BadRequestError: {e.message}"
    except anthropic.AuthenticationError:
        info["error"] = "AuthenticationError (check ANTHROPIC_API_KEY)"
    except anthropic.PermissionDeniedError as e:
        info["error"] = f"PermissionDeniedError: {e.message}"
    except anthropic.RateLimitError:
        info["error"] = "RateLimitError after SDK retries"
    except anthropic.APIStatusError as e:
        info["error"] = f"APIStatusError {e.status_code}: {e.message}"
    except anthropic.APIConnectionError:
        info["error"] = "APIConnectionError"
    except anthropic.APIError as e:
        info["error"] = f"APIError: {type(e).__name__}"
    info["latency_s"] = round(time.monotonic() - t, 2)
    if info["error"]:
        return None, info
    info["usage"] = msg.usage.to_dict() if msg.usage else {}
    info["served_model"] = msg.model
    info["stop_reason"] = msg.stop_reason
    info["fallback_blocks"] = sum(1 for b in msg.content if b.type == "fallback")
    if msg.stop_reason == "refusal":
        info["stop_details"] = msg.stop_details.to_dict() if msg.stop_details else None
        info["error"] = "refusal"
        return None, info
    if msg.stop_reason == "max_tokens":
        info["error"] = "max_tokens"
        return None, info
    # Opus 5.6 may end with schema_enforcement_failed (HTTP 200, empty or truncated content, still billed);
    # only end_turn is parsed, anything else is reported as its stop_reason
    if msg.stop_reason != "end_turn":
        info["error"] = str(msg.stop_reason)
        return None, info
    # official guidance: read the last text block
    text = next((b.text for b in reversed(msg.content) if b.type == "text"), None)
    try:
        return json.loads(text), info
    except (TypeError, ValueError):
        info["error"] = "response has no parseable JSON text block"
        return None, info


def run_case(client, case_id, img, prompts, model, save_dir=None, region="L"):
    prompts = region_prompts(prompts, region)
    validate = validate_stage1_cervical if region == "C" else validate_stage1
    W, H = img.size
    usage, served, lat = [], [], []

    def fail(err, **kw):
        return failed_record(case_id, model, err, usage=usage, served_model=served, latency_s=lat, **kw)

    s1_imgs = stage1_images(img, prompts, region)
    if save_dir:
        _save(save_dir, case_id, s1_imgs)
    stage1, info = call_stage(client, build_stage1_request(img, prompts, model, s1_imgs, region))
    usage.append(info["usage"]); served.append(info["served_model"]); lat.append(info["latency_s"])
    print(f"  stage1 {info['latency_s']} s, served {info['served_model']}, stop {info['stop_reason']}")
    if stage1 is None:
        return fail("stage1 " + info["error"], stop_details=info["stop_details"])
    v1 = validate(stage1, W, H)
    if not v1["ok"]:
        return fail("stage1 invalid: " + "; ".join(v1["errors"]), stage1=stage1)

    try:
        boxes = imaging.stage2_crop_boxes(stage1["bodies"], W, H, bottom=REGIONS[region]["bottom"])
        s2_imgs = stage2_images(img, boxes, prompts)
        if save_dir:
            _save(save_dir, case_id, s2_imgs)
        req2, _ = build_stage2_request(img, stage1, prompts, model, s2_imgs, region)
    except Exception as e:  # noqa: BLE001 - keep stage-1 usage; message carries no path
        return fail(f"stage2 build {type(e).__name__}: {e}", stage1=stage1)
    stage2, info = call_stage(client, req2)
    usage.append(info["usage"]); served.append(info["served_model"]); lat.append(info["latency_s"])
    print(f"  stage2 {info['latency_s']} s, served {info['served_model']}, stop {info['stop_reason']}")
    if stage2 is None:
        return fail("stage2 " + info["error"], stage1=stage1, stop_details=info["stop_details"])
    v2 = validate_stage2(stage2, boxes, stage1)
    return case_record(case_id, model, stage1, v2["bodies"], stage2, usage, served, lat, v2["needsManual"],
                       region=region)


# ---------- dry run ----------

def standin_bodies_from_gt(gt, img_w, img_h, extra=2):
    """Stand-in stage-1 bboxes from the physician JSON (only to size stage-2 crops in a dry run
    or mask check; never sent): bodies with a real height, plus `extra` extrapolated above/below."""
    boxes = []
    for v in gt.get("vertebrae", []):
        pts = [p for p in (v.get("points") or {}).values() if p]
        if len(pts) < 4:
            continue
        xs, ys = [p["x"] for p in pts], [p["y"] for p in pts]
        if max(ys) - min(ys) >= 10:
            boxes.append([min(xs), min(ys), max(xs), max(ys)])
    boxes.sort(key=lambda b: b[1] + b[3])
    if not boxes:
        return []
    h = sum(b[3] - b[1] for b in boxes) / len(boxes)
    pitch = ((boxes[-1][1] - boxes[0][1]) / (len(boxes) - 1)) if len(boxes) > 1 else h * 1.25
    top, bot = boxes[0], boxes[-1]
    above = [[top[0], top[1] - k * pitch, top[2], top[3] - k * pitch] for k in range(extra, 0, -1)]
    below = [[bot[0], bot[1] + k * pitch, bot[2], bot[3] + k * pitch] for k in range(1, extra + 1)]
    out = []
    for b in above + boxes + below:
        c = [max(0.0, b[0]), max(0.0, b[1]), min(float(img_w), b[2]), min(float(img_h), b[3])]
        if c[3] - c[1] >= 10:
            out.append({"index": len(out), "bbox": [round(x, 1) for x in c]})
    return out


def _text_tokens(s):
    return math.ceil(len(s) / 3.5)  # rough estimate; count_tokens would be an API call


def _save(save_dir, case_id, images):
    os.makedirs(save_dir, exist_ok=True)
    for i in images:
        i["image"].save(os.path.join(save_dir, f"{case_id}_{i['name']}.png"))


def dry_run_case(case_id, img, prompts, model, gt=None, save_dir=None, region="L"):
    prompts = region_prompts(prompts, region)
    W, H = img.size
    rows = []
    s1 = stage1_images(img, prompts, region)
    req1 = build_stage1_request(img, prompts, model, s1, region)
    text1 = prompts["stage1"]["system"] + prompts["stage1"]["user"] + json.dumps(prompts["stage1"]["schema"])
    est = {"stage1_image_tokens": 0, "stage1_text_tokens": _text_tokens(text1),
           "stage2_image_tokens": 0, "stage2_text_tokens": 0, "stage2_crops": 0}
    for i, blk in zip(s1, [c for c in req1["messages"][0]["content"] if c["type"] == "image"]):
        t = imaging.visual_tokens(*i["image"].size)
        est["stage1_image_tokens"] += t
        rows.append(("stage1", i["name"], i["image"].size, t, len(blk["source"]["data"])))
    s2 = []
    if gt is not None:
        # cervical GT has no 4-point C2 (dens) or T1 (boundary only): one extrapolated body each side
        bodies = standin_bodies_from_gt(gt, W, H, extra=1) if region == "C" else standin_bodies_from_gt(gt, W, H)
        stage1 = {"bodies": bodies, "anteriorDirection": "left"}
        boxes = imaging.stage2_crop_boxes(bodies, W, H, bottom=REGIONS[region]["bottom"])
        s2 = stage2_images(img, boxes, prompts)
        req2, _ = build_stage2_request(img, stage1, prompts, model, s2, region)
        texts = [c["text"] for c in req2["messages"][0]["content"] if c["type"] == "text"]
        est["stage2_text_tokens"] = _text_tokens(prompts["stage2"]["system"] + "".join(texts)
                                                 + json.dumps(prompts["stage2"]["schema"]))
        est["stage2_crops"] = len(s2)
        for i, blk in zip(s2, [c for c in req2["messages"][0]["content"] if c["type"] == "image"]):
            t = imaging.visual_tokens(*i["image"].size)
            est["stage2_image_tokens"] += t
            rows.append(("stage2", i["name"], i["image"].size, t, len(blk["source"]["data"])))
    if save_dir:
        base = masked_image(img, prompts)
        extra = [
            {"name": "masked", "image": base},
            {"name": "strip_top", "image": base.crop((0, 0, W, math.ceil(0.12 * H)))},
            {"name": "strip_bottom", "image": base.crop((0, math.floor(0.90 * H), W, H))},
        ]
        _save(save_dir, case_id, extra + s1 + s2)
    est["total_input_tokens_est"] = (est["stage1_image_tokens"] + est["stage1_text_tokens"]
                                     + est["stage2_image_tokens"] + est["stage2_text_tokens"])
    return rows, est


# ---------- CLI ----------

def _cases(aliases, only):
    ids = sorted(aliases)
    if only:
        want = [x.strip() for x in only.split(",") if x.strip()]
        unknown = [x for x in want if x not in aliases]
        if unknown:
            raise SystemExit(f"unknown case id(s): {', '.join(unknown)}")
        ids = [x for x in ids if x in want]
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", required=True, help="folder with <chartno>.png (and GT .json)")
    ap.add_argument("--out", help="output folder (required unless --dry-run)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--only", default="", help="comma-separated caseNN ids")
    ap.add_argument("--aliases", help="default: <images>/../case_aliases.json")
    ap.add_argument("--dry-run", action="store_true", help="build requests, print sizes, call nothing")
    ap.add_argument("--save-images", help="also write every image that would be sent (PNG)")
    ap.add_argument("--env", default=os.path.join(REPO, ".env"))
    ap.add_argument("--region", choices=sorted(REGIONS), default="L", help="L lumbar (default) or C cervical")
    ap.add_argument("--check-anchor-crops", action="store_true",
                    help="free check, no API call: do the cervical anchor crops contain the GT points?")
    a = ap.parse_args(argv)
    if not a.dry_run and not a.check_anchor_crops and not a.out:
        ap.error("--out is required unless --dry-run or --check-anchor-crops")
    if a.check_anchor_crops and a.region != "C":
        ap.error("--check-anchor-crops needs --region C")

    aliases_path = a.aliases or os.path.join(os.path.dirname(os.path.abspath(a.images)), "case_aliases.json")
    with open(aliases_path, encoding="utf-8") as f:
        aliases = json.load(f)["aliases"]
    ids = _cases(aliases, a.only)
    prompts = region_prompts(load_prompts(), a.region)

    if a.check_anchor_crops:  # reads GT json + image size only; never builds a client
        from score_corners import load_gt_corners
        n = {"craniocervical": 0, "cervicothoracic": 0}
        for cid in ids:
            gt_path = os.path.join(a.images, aliases[cid] + ".json")
            if not os.path.isfile(gt_path):
                print(f"{cid}: GT not found")
                continue
            img = load_case_image(os.path.join(a.images, aliases[cid] + ".png"), cid)
            res = anchor_crop_coverage(load_gt_corners(gt_path, "C"), img.size[1], prompts["anchorCrops"])
            for k, v in res.items():
                n[k] += bool(v)
            print(f"{cid}  " + "  ".join(f"{k} {'ok' if v else 'MISS'}" for k, v in res.items()))
        print(f"craniocervical {n['craniocervical']}/{len(ids)}, cervicothoracic {n['cervicothoracic']}/{len(ids)}")
        return 0

    if a.dry_run:
        grand = []
        for n, cid in enumerate(ids, 1):
            img = load_case_image(os.path.join(a.images, aliases[cid] + ".png"), cid)
            gt_path = os.path.join(a.images, aliases[cid] + ".json")
            gt = None
            if os.path.isfile(gt_path):
                with open(gt_path, encoding="utf-8") as f:
                    gt = json.load(f)
            rows, est = dry_run_case(cid, img, prompts, a.model, gt, a.save_images, a.region)
            print(f"[{n}/{len(ids)}] {cid}  original {img.size[0]}x{img.size[1]}")
            for stage, name, size, tok, b64 in rows:
                print(f"    {stage:6} {name:16} {size[0]:>5}x{size[1]:<5} {tok:>5} img tok  {b64 / 1024:8.1f} KiB b64")
            print(f"    stage1 ~ {est['stage1_image_tokens'] + est['stage1_text_tokens']} input tok "
                  f"(images {est['stage1_image_tokens']} + text ~{est['stage1_text_tokens']}); "
                  f"stage2 ~ {est['stage2_image_tokens'] + est['stage2_text_tokens']} "
                  f"({est['stage2_crops']} crops from GT stand-in bboxes); "
                  f"case ~ {est['total_input_tokens_est']}")
            grand.append(est["total_input_tokens_est"])
        if grand:
            pin = PRICES.get(a.model, (float("nan"),))[0]
            print(f"\n{len(grand)} cases, mean ~ {sum(grand) / len(grand):.0f} input tok/case, "
                  f"input ~ ${sum(grand) * pin / 1e6:.2f} total (output tokens not estimated)")
        return 0

    key = resolve_api_key(a.env)
    if not key:
        print("找不到 ANTHROPIC_API_KEY：請在 repo 根目錄 .env（已列入 .gitignore）寫入 "
              "ANTHROPIC_API_KEY=...，或設定環境變數後再執行。", file=sys.stderr)
        return 2
    import anthropic
    client = anthropic.Anthropic(api_key=key)
    del key

    os.makedirs(os.path.join(a.out, "failed"), exist_ok=True)
    records = []
    for n, cid in enumerate(ids, 1):
        print(f"[{n}/{len(ids)}] {cid}", flush=True)
        try:
            img = load_case_image(os.path.join(a.images, aliases[cid] + ".png"), cid)
            rec = run_case(client, cid, img, prompts, a.model, a.save_images, a.region)
        except (RuntimeError, ValueError) as e:  # our own messages: caseNN only
            rec = failed_record(cid, a.model, str(e))
        except Exception as e:  # noqa: BLE001 - type name only, so no chart-number path leaks
            rec = failed_record(cid, a.model, f"unexpected {type(e).__name__}")
        sub = a.out if rec["status"] == "ok" else os.path.join(a.out, "failed")
        with open(os.path.join(sub, cid + ".json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        print(f"  -> {rec['status']}" + (f" ({rec['error']})" if rec["status"] != "ok" else
                                          f", needsManual {rec['needsManual']}"), flush=True)
        records.append(rec)
    summary = summarize(records, a.model)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"\nok {len(summary['ok'])}/{len(records)}; "
          f"failed (count as wrong at the gate) {summary['gate']['counted_as_wrong_failed']}; "
          f"fallback-served (excluded) {summary['gate']['excluded_fallback_served']}; "
          f"tokens in {summary['input_tokens']} out {summary['output_tokens']}, "
          f"~ ${summary['estimated_cost_usd']}, mean {summary['mean_latency_s']:.1f} s/case")
    return 0


if __name__ == "__main__":
    sys.exit(main())
