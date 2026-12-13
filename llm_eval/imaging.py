"""Image helpers for the two-stage Claude evaluation (approach B).

Python ports of the pure functions in spine-ai-report.html <script id="pipeline-core">:
api_resized_size and stage2_crop_boxes must give exactly the same values as the JS
versions (tests/fixtures/stage2_crop_cases.json is checked by both test suites).
Every image sent to the API is cut from the image returned by apply_masks.
"""
import base64
import io
import math

from PIL import Image, ImageDraw, ImageFont

MAX_EDGE = 2576
MAX_TOKENS = 4784


def fits_api(w, h, max_edge=MAX_EDGE, max_tokens=MAX_TOKENS):
    """True when the API would not resize a w x h image (high-resolution tier)."""
    return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
            and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)


def visual_tokens(w, h):
    return math.ceil(w / 28) * math.ceil(h / 28)


def api_resized_size(w, h, max_edge=MAX_EDGE, max_tokens=MAX_TOKENS):
    """Largest aspect-preserving size the API keeps unresized (claude-api vision-coordinates)."""
    if fits_api(w, h, max_edge, max_tokens):
        return (w, h)
    if h > w:
        h2, w2 = api_resized_size(h, w, max_edge, max_tokens)
        return (w2, h2)
    aspect = w / h
    lo, hi = 1, w  # lo always fits, hi never does
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits_api(mid, max(round(mid / aspect), 1), max_edge, max_tokens):
            lo = mid
        else:
            hi = mid
    return (lo, max(round(lo / aspect), 1))


def _clip_box(ax, ay, bx, by, img_w, img_h):
    # min/max first (tilted bodies can overlap and invert the range), then floor/ceil, then clip
    x0, x1 = min(ax, bx), max(ax, bx)
    y0, y1 = min(ay, by), max(ay, by)
    return [
        max(0, math.floor(x0)),
        max(0, math.floor(y0)),
        min(img_w, math.ceil(x1)),
        min(img_h, math.ceil(y1)),
    ]


def stage2_crop_boxes(bodies, img_w, img_h, bottom=False):
    """Same as PipelineCore.stage2CropBoxes: a 'top' box on body 0's superior endplate,
    then one junction box per adjacent pair; x is padded by 50% of the (union) width on each
    side and y by 50% of the body heights (R17). bottom=True (cervical) appends a 'bottom' box on the
    last body's inferior endplate, symmetric to 'top'. Arithmetic mirrors the JS expression by expression."""
    out = []
    if not bodies:
        return out
    first = bodies[0]
    fx0, fy0, fx1, fy1 = first["bbox"]
    fw, fh = fx1 - fx0, fy1 - fy0
    out.append({
        "key": "top",
        "upperIndex": None,
        "lowerIndex": first["index"],
        "box": _clip_box(fx0 - 0.5 * fw, fy0 - 0.5 * fh, fx1 + 0.5 * fw, fy0 + 0.5 * fh, img_w, img_h),
    })
    for i in range(len(bodies) - 1):
        u, l = bodies[i]["bbox"], bodies[i + 1]["bbox"]
        x0, x1 = min(u[0], l[0]), max(u[2], l[2])
        w = x1 - x0
        out.append({
            "key": "{}-{}".format(bodies[i]["index"], bodies[i + 1]["index"]),
            "upperIndex": bodies[i]["index"],
            "lowerIndex": bodies[i + 1]["index"],
            # overlapping tilted bodies: the upper bottom can lie below the lower top, so
            # span min..max of the two edges before extending (R7) -> both endplates covered
            "box": _clip_box(x0 - 0.5 * w, min(u[3], l[1]) - 0.5 * (u[3] - u[1]),
                             x1 + 0.5 * w, max(u[3], l[1]) + 0.5 * (l[3] - l[1]), img_w, img_h),
        })
    if bottom:
        last = bodies[-1]
        bx0, by0, bx1, by1 = last["bbox"]
        bw, bh = bx1 - bx0, by1 - by0
        out.append({
            "key": "bottom",
            "upperIndex": last["index"],
            "lowerIndex": None,
            "box": _clip_box(bx0 - 0.5 * bw, by1 - 0.5 * bh, bx1 + 0.5 * bw, by1 + 0.5 * bh, img_w, img_h),
        })
    return out


def crop_zoom(box, max_long_edge=1400):
    """Same as PipelineCore.cropZoom."""
    w, h = box[2] - box[0], box[3] - box[1]
    return min(2, max_long_edge / max(w, h))


_EPS = 1e-9


def _black(mode):
    if mode == "RGBA":
        return (0, 0, 0, 255)
    if mode == "LA":
        return (0, 255)
    if mode in ("RGB", "YCbCr", "HSV", "LAB"):
        return (0, 0, 0)
    return 0


def apply_masks(img, mask_defaults):
    """Return a copy with each relative rectangle {x0,y0,x1,y1} (0..1) filled opaque black.
    Edges round outward (floor start, ceil end) so a mask never leaves a sliver."""
    out = img.copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    for m in mask_defaults:
        x0 = max(0, math.floor(m["x0"] * w + _EPS))
        y0 = max(0, math.floor(m["y0"] * h + _EPS))
        x1 = min(w, math.ceil(m["x1"] * w - _EPS))
        y1 = min(h, math.ceil(m["y1"] * h - _EPS))
        if x1 > x0 and y1 > y0:
            # PIL rectangle end coordinates are inclusive
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=_black(out.mode))
    return out


def contrast_stretch(img, lo=1, hi=99):
    """Map the grayscale lo..hi percentiles of this image to 0..255 (clipped).
    Percentiles use pixels > 0 only, so mask/air black does not pin the low end (ruling R10);
    if fewer than 1% of pixels are non-zero, all pixels are used.
    Returns the input mode for L/RGB (RGB comes back as gray RGB); a flat image is returned as is."""
    import numpy as np
    gray = np.asarray(img.convert("L"), dtype=np.float64)
    nz = gray[gray > 0]
    sample = nz if nz.size >= 0.01 * gray.size else gray
    p_lo, p_hi = np.percentile(sample, [lo, hi])
    if p_hi <= p_lo:
        return img.copy()
    out = np.clip((gray - p_lo) * (255.0 / (p_hi - p_lo)), 0, 255).round().astype(np.uint8)
    res = Image.fromarray(out, mode="L")
    return res if img.mode == "L" else res.convert("RGB")


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


X_COLOR = (255, 220, 0)
Y_COLOR = (0, 230, 255)


def render_grid(img, box, zoom, step, stretch=False):
    """Crop box=[x0,y0,x1,y1] (original pixels), optionally contrast_stretch the crop,
    resize by zoom (size floored so it never exceeds the requested scale), then draw gridlines
    every `step` original pixels labelled with ORIGINAL-image coordinates (x along the top,
    y along the left). Returns RGB."""
    x0, y0, x1, y1 = box
    crop = img.crop((x0, y0, x1, y1))
    if stretch:
        crop = contrast_stretch(crop)
    crop = crop.convert("RGB")
    ow = max(1, math.floor((x1 - x0) * zoom + _EPS))
    oh = max(1, math.floor((y1 - y0) * zoom + _EPS))
    out = crop.resize((ow, oh), Image.LANCZOS) if (ow, oh) != crop.size else crop
    sx, sy = ow / (x1 - x0), oh / (y1 - y0)  # per-axis scale actually used
    draw = ImageDraw.Draw(out)
    fsize = int(min(22, max(11, round(step * min(sx, sy) * 0.3))))
    font = _font(fsize)
    for x in range((x0 // step + 1) * step, x1, step):
        X = (x - x0) * sx
        draw.line([(X, 0), (X, oh)], fill=X_COLOR, width=1)
        _label(draw, (X + 2, 2), str(x), X_COLOR, font)
    for y in range((y0 // step + 1) * step, y1, step):
        Y = (y - y0) * sy
        draw.line([(0, Y), (ow, Y)], fill=Y_COLOR, width=1)
        _label(draw, (2, Y + 2), str(y), Y_COLOR, font)
    return out


def _label(draw, xy, text, color, font):
    l, t, r, b = draw.textbbox(xy, text, font=font)
    draw.rectangle([l - 1, t - 1, r + 1, b + 1], fill=(0, 0, 0))
    draw.text(xy, text, fill=color, font=font)


def to_png_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")
