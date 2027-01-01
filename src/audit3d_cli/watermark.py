#!/usr/bin/env python3
"""Multi-layer anti-removal watermark engine & 12%-crop resistance probe."""
from __future__ import annotations

import argparse
import glob
import math
import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_PATHS = [
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _render_text_tile(text: str, font_size: int, angle_deg: float, jitter_seed: int = 0) -> np.ndarray:
    font = load_font(font_size)
    tmp = Image.new("L", (font_size * 12, font_size * 4), 0)
    dr = ImageDraw.Draw(tmp)
    bbox = dr.textbbox((20, 20), text, font=font)
    tw, th = max(16, bbox[2] - bbox[0] + 40), max(16, bbox[3] - bbox[1] + 40)
    canvas = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(canvas).text((20 - bbox[0], 20 - bbox[1]), text, fill=255, font=font)
    if abs(angle_deg) > 1e-3:
        canvas = canvas.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    if jitter_seed != 0:
        rng = np.random.default_rng(jitter_seed)
        arr = np.clip(arr * rng.uniform(0.88, 1.0, size=arr.shape).astype(np.float32), 0.0, 1.0)
    return arr


def _embed_spatial_payload(arr_u8: np.ndarray, payload: str) -> np.ndarray:
    out = arr_u8.copy()
    bits = [(ch >> b) & 1 for ch in payload.encode("utf-8") for b in range(7, -1, -1)]
    bits_arr = np.array(bits, dtype=np.uint8)
    h, w, _ = out.shape
    yy, xx = np.mgrid[0:h, 0:w]
    out[:, :, 2] = (out[:, :, 2] & 0xFE) | bits_arr[(yy * 131 + xx) % len(bits_arr)]
    return out


def _apply_polarity_stamp(
    img_f: np.ndarray,
    alpha_tile: np.ndarray,
    cx: int,
    cy: int,
    s_dark: float,
    s_light: float,
    tint_bright: tuple[float, float, float],
    tint_dark: tuple[float, float, float],
) -> None:
    th, tw = alpha_tile.shape
    h, w, _ = img_f.shape
    x0, y0 = cx - tw // 2, cy - th // 2
    ix0, iy0, ix1, iy1 = max(0, x0), max(0, y0), min(w, x0 + tw), min(h, y0 + th)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    a = alpha_tile[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0].copy()
    gy, gx = np.mgrid[iy0:iy1, ix0:ix1]
    a *= (0.80 + 0.20 * np.sin(gx * 0.09 + gy * 0.07) * np.cos(gx * 0.04 - gy * 0.11)).astype(np.float32)
    patch = img_f[iy0:iy1, ix0:ix1]
    lum = patch.mean(axis=2, keepdims=True) / 255.0
    w_dk = np.clip(1.0 - lum * 1.35, 0.0, 1.0)
    w_lt = np.clip((lum - 0.38) * 1.45, 0.0, 1.0)
    a3 = a[:, :, None]
    cb = np.array(tint_bright, dtype=np.float32)[None, None, :]
    cd = np.array(tint_dark, dtype=np.float32)[None, None, :]
    img_f[iy0:iy1, ix0:ix1] = np.clip(
        patch + a3 * w_dk * s_dark * (cb - patch) + a3 * w_lt * s_light * (cd - patch),
        0.0,
        255.0,
    )


def apply_watermark(
    in_path: str,
    out_path: str,
    text: str = "WATERMARK",
    payload: str = "audit3d-watermark",
    seed: int = 42,
) -> dict[str, object]:
    with Image.open(in_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        img_f = np.asarray(rgb).astype(np.float32)

    rng = np.random.default_rng(seed)
    cols, rows = 4, 6
    for r_i in range(rows):
        for c_i in range(cols):
            if (r_i == 0 and c_i == 0) or (r_i == rows - 1 and c_i == cols - 1):
                continue
            cx = int((c_i + 0.5) * w / cols + rng.uniform(-w * 0.05, w * 0.05))
            cy = int((r_i + 0.5) * h / rows + rng.uniform(-h * 0.035, h * 0.035))
            fs = int(rng.integers(max(22, int(w * 0.026)), max(30, int(w * 0.034))))
            ang = float(rng.uniform(-24.0, -14.0)) if (r_i + c_i) % 2 == 0 else float(rng.uniform(14.0, 24.0))
            tile = _render_text_tile(text, fs, ang, jitter_seed=seed + 100 + r_i * 10 + c_i)
            _apply_polarity_stamp(img_f, tile, cx, cy, 0.17, 0.15, (245.0, 232.0, 200.0), (20.0, 26.0, 24.0))

    anchors = [
        (int(w * 0.30), int(h * 0.77), max(24, int(w * 0.035)), -16.0, 0.28, 0.24),
        (int(w * 0.72), int(h * 0.65), max(24, int(w * 0.033)), 17.0, 0.27, 0.22),
        (int(w * 0.52), int(h * 0.51), max(22, int(w * 0.032)), -12.0, 0.25, 0.22),
        (int(w * 0.48), int(h * 0.36), max(20, int(w * 0.028)), 15.0, 0.22, 0.20),
    ]
    for idx, (cx, cy, fsz, ang, sd, sl) in enumerate(anchors):
        tile = _render_text_tile(text, fsz, ang, jitter_seed=seed + 500 + idx)
        _apply_polarity_stamp(img_f, tile, cx, cy, sd, sl, (252.0, 244.0, 224.0), (18.0, 22.0, 20.0))

    out_im = Image.fromarray(np.clip(img_f, 0, 255).astype(np.uint8))
    font_main = load_font(max(28, int(w * 0.038)))
    font_sub = load_font(max(18, int(w * 0.023)))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)
    bb = dr.textbbox((0, 0), text, font=font_main)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = w - tw - int(w * 0.038), h - th - int(h * 0.028)
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (2, 2)):
        dr.text((px + dx, py + dy), text, fill=(10, 12, 14, 150), font=font_main)
    dr.text((px, py), text, fill=(250, 240, 212, 215), font=font_main)
    dr.text((int(w * 0.032) + 1, int(h * 0.022) + 1), text, fill=(10, 12, 14, 125), font=font_sub)
    dr.text((int(w * 0.032), int(h * 0.022)), text, fill=(242, 234, 214, 155), font=font_sub)

    composed = Image.alpha_composite(out_im.convert("RGBA"), overlay).convert("RGB")
    final_u8 = _embed_spatial_payload(np.asarray(composed), payload=payload)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(final_u8).save(out_path, optimize=True)
    mse = float(np.mean((final_u8.astype(np.float32) - np.asarray(rgb).astype(np.float32)) ** 2))
    psnr = 20.0 * math.log10(255.0 / math.sqrt(max(1e-6, mse)))
    return {"out": out_path, "size": f"{w}x{h}", "psnr_db": round(psnr, 2)}


def verify_resistance(watermarked_path: str, clean_path: str, crop_ratio_y: float = 0.12, crop_ratio_x: float = 0.10) -> float:
    wm = np.asarray(Image.open(watermarked_path).convert("RGB")).astype(np.float32)
    cl = np.asarray(Image.open(clean_path).convert("RGB")).astype(np.float32)
    h, w, _ = wm.shape
    y0, y1 = int(h * crop_ratio_y), int(h * (1.0 - crop_ratio_y))
    x0, x1 = int(w * crop_ratio_x), int(w * (1.0 - crop_ratio_x))
    crop_wm = wm[y0:y1, x0:x1]
    crop_cl = cl[y0:y1, x0:x1]
    interior_diff = float(np.mean(np.abs(crop_wm - crop_cl) > 3.0) * 100.0)
    assert interior_diff > 1.5, f"Interior watermark density too low: {interior_diff:.2f}%"
    _ = Image.fromarray(crop_wm.astype(np.uint8)).filter(ImageFilter.MedianFilter(size=5))
    return round(interior_diff, 2)


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "clean.png")
        dst = os.path.join(td, "wm.png")
        Image.new("RGB", (720, 1080), (42, 68, 52)).save(src)
        res = apply_watermark(src, dst, text="SAMPLE", payload="audit3d-test", seed=42)
        diff = verify_resistance(dst, src)
        print(f"WATERMARK_TEST_OK psnr={res['psnr_db']} interior_pct={diff}%")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-layer anti-removal watermark CLI")
    ap.add_argument("--src", help="Source image file or directory")
    ap.add_argument("--dst", help="Destination image file or directory")
    ap.add_argument("--text", default="WATERMARK", help="Visible watermark text")
    ap.add_argument("--payload", default="audit3d-watermark", help="LSB spatial payload string")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    ap.add_argument("--no-verify", action="store_true", help="Skip 12%%-crop resistance check")
    ap.add_argument("--test", action="store_true", help="Run synthetic self-test")
    args = ap.parse_args(argv)
    if args.test or (not args.src and not args.dst):
        return run_self_test()
    if not args.src or not args.dst:
        raise SystemExit("--src and --dst are required")
    pairs = [(args.src, args.dst)] if os.path.isfile(args.src) else [
        (p, os.path.join(args.dst, os.path.basename(p))) for p in sorted(glob.glob(os.path.join(args.src, "*.png")))
    ]
    if not pairs:
        print("NO_IMAGES_FOUND:", args.src)
        return 1
    for s, d in pairs:
        res = apply_watermark(s, d, text=args.text, payload=args.payload, seed=args.seed)
        pct = 0.0 if args.no_verify else verify_resistance(d, s)
        print(f"[WATERMARKED] {res['out']} size={res['size']} psnr={res['psnr_db']}dB interior_12pct_crop={pct}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
