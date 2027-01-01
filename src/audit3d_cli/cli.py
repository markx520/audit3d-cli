#!/usr/bin/env python3
"""audit3d-cli: Unified 3D visual audit CLI (red-white overlay, quad ruler grid, crop-resistant watermark)."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from . import watermark


def _parse_box(spec: str | None) -> tuple[float, float, float, float]:
    if not spec:
        return (0.0, 0.0, 1.0, 1.0)
    vals = [float(x) for x in spec.split(",")]
    if len(vals) != 4:
        raise ValueError("Crop box must have 4 comma-separated floats: x0,y0,x1,y1")
    return vals[0], vals[1], vals[2], vals[3]


def _parse_size(spec: str) -> tuple[int, int]:
    w, h = spec.lower().split("x")
    return int(w), int(h)


def draw_ruler(im: Image.Image, step: int = 25) -> Image.Image:
    out = im.copy()
    dr = ImageDraw.Draw(out)
    w, h = out.size
    for y in range(step, h, step):
        col = (255, 65, 65) if y % (step * 4) == 0 else (0, 200, 255) if y % (step * 2) == 0 else (60, 70, 82)
        dr.line([(0, y), (w, y)], fill=col, width=1)
        if y % (step * 4) == 0:
            dr.text((4, y - 13), str(y), fill=(255, 235, 90))
    for x in range(step, w, step):
        col = (255, 130, 65) if x % (step * 4) == 0 else (0, 175, 165) if x % (step * 2) == 0 else (50, 60, 72)
        dr.line([(x, 0), (x, h)], fill=col, width=1)
        if x % (step * 4) == 0:
            dr.text((x + 3, 2), str(x), fill=(180, 255, 220))
    return out


def crop_res(path: str, box: tuple[float, float, float, float], size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as im:
        w, h = im.size
        c = im.convert("RGB").crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
        return c.resize(size, Image.Resampling.LANCZOS)


def cmd_purify(args: argparse.Namespace) -> int:
    font = watermark.load_font(16)
    pw, ph = _parse_size(args.size)
    im = crop_res(args.image, _parse_box(args.crop), (pw, ph))
    arr = np.asarray(im)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch = cv2.createCLAHE(clipLimit=args.clip, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    a_ch = np.clip(128.0 + (lab[:, :, 1].astype(np.float32) - 128.0) * args.amp, 0, 255).astype(np.uint8)
    b_ch = np.clip(128.0 + (lab[:, :, 2].astype(np.float32) - 128.0) * args.amp, 0, 255).astype(np.uint8)
    pur = Image.fromarray(cv2.cvtColor(np.stack([l_ch, a_ch, b_ch], axis=2), cv2.COLOR_LAB2RGB))
    lf = l_ch.astype(np.float32)
    hi = lf - cv2.GaussianBlur(lf, (19, 19), 4.0)
    seam = np.zeros_like(arr)
    seam[:, :, 0] = np.clip(128.0 + hi * 4.2, 0, 255).astype(np.uint8)
    seam[:, :, 1] = np.clip(128.0 + hi * 3.8, 0, 255).astype(np.uint8)
    seam[:, :, 2] = np.clip(128.0 - hi * 4.2, 0, 255).astype(np.uint8)

    can = Image.new("RGB", (10 + 3 * (pw + 10), 42 + ph + 12), (14, 16, 20))
    dr = ImageDraw.Draw(can)
    panels = (
        ("1. Raw Crop", im),
        ("2. LAB+CLAHE Purified", pur),
        ("3. Ridge(Yellow)/Groove(Blue)", Image.fromarray(seam)),
    )
    for i, (lbl, pan) in enumerate(panels):
        x = 10 + i * (pw + 10)
        can.paste(draw_ruler(pan, args.ruler), (x, 38))
        dr.text((x + 6, 12), lbl, fill=(245, 230, 175), font=font)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    can.save(args.out)
    print(f"PURIFY_OK out={args.out} size={can.size}")
    return 0


def _extract_mask(im: Image.Image, mode: str) -> np.ndarray:
    arr = np.asarray(im.convert("RGB"))
    if mode == "white":
        f = arr.astype(np.float32)
        score = np.minimum(np.minimum(f[:, :, 0], f[:, :, 1]), f[:, :, 2]) - 0.55 * np.maximum(0.0, f[:, :, 0] - f[:, :, 2])
        return np.clip((score - 115.0) / 100.0, 0.0, 1.0) > 0.42
    if mode == "gold":
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        m = (
            ((hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] >= 14) & (hsv[:, :, 2] >= 62))
            | ((hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 65))
        ).astype(np.uint8)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    return cv2.dilate(cv2.Canny(g, 38, 110), np.ones((3, 3), np.uint8)) > 0


def cmd_redwhite(args: argparse.Namespace) -> int:
    font = watermark.load_font(16)
    pw, ph = _parse_size(args.size)
    im_r = crop_res(args.ref, _parse_box(args.ref_crop), (pw, ph))
    im_t = crop_res(args.test, _parse_box(args.test_crop), (pw, ph))
    mr, mt = _extract_mask(im_r, args.mode), _extract_mask(im_t, args.mode)
    edt_r = distance_transform_edt(~mr)
    r_pts = np.argwhere(mr)
    best = (999.0, 1.0, 0, 0)
    if len(r_pts) > 20 and mt.sum() > 20:
        rcy, rcx = r_pts.mean(axis=0)
        for sc in np.arange(0.75, 1.28, 0.03):
            nh, nw = max(2, int(round(ph * sc))), max(2, int(round(pw * sc)))
            trs = cv2.resize(mt.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
            pts = np.argwhere(trs)
            if len(pts) < 20:
                continue
            pts_s = pts[:: max(1, len(pts) // 500)]
            tcy, tcx = pts.mean(axis=0)
            bdx, bdy = int(rcx - tcx), int(rcy - tcy)
            for dy in range(bdy - 36, bdy + 37, 6):
                for dx in range(bdx - 36, bdx + 37, 6):
                    err = float(edt_r[np.clip(pts_s[:, 0] + dy, 0, ph - 1), np.clip(pts_s[:, 1] + dx, 0, pw - 1)].mean())
                    if err < best[0]:
                        best = (err, float(sc), dx, dy)
    _, sc, fdx, fdy = best
    nh, nw = max(2, int(round(ph * sc))), max(2, int(round(pw * sc)))
    trs = cv2.resize(mt.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    al = np.zeros((ph, pw), dtype=bool)
    ys, xs = np.nonzero(trs)
    ny, nx = ys + fdy, xs + fdx
    ok = (ny >= 0) & (ny < ph) & (nx >= 0) & (nx < pw)
    al[ny[ok], nx[ok]] = True
    edt_t = distance_transform_edt(~al)
    cov = float((edt_t[mr] <= args.tol).mean()) * 100.0 if len(r_pts) else 0.0
    sym = 0.5 * (float(edt_r[al].mean()) + float(edt_t[mr].mean())) if (al.any() and mr.any()) else 999.0

    ov = np.full((ph, pw, 3), 14, dtype=np.uint8)
    ov[mr & (~al)] = (255, 40, 40)
    ov[al & (~mr)] = (70, 215, 235)
    ov[mr & al] = (255, 255, 255)
    can = Image.new("RGB", (10 + 3 * (pw + 10), 42 + ph + 12), (14, 16, 20))
    dr = ImageDraw.Draw(can)
    lbls = ("Real Ref", "Model Test", f"Red=Ref White=Cov({cov:.1f}%) sc={sc:.2f} err={sym:.2f}px")
    for i, (lbl, pan) in enumerate(zip(lbls, (im_r, im_t, Image.fromarray(ov)))):
        x = 10 + i * (pw + 10)
        can.paste(draw_ruler(pan, args.ruler), (x, 38))
        dr.text((x + 6, 12), lbl, fill=(255, 255, 255), font=font)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    can.save(args.out)
    print(json.dumps({"out": args.out, "scale": round(sc, 3), "shift": [fdx, fdy], "cov_pct": round(cov, 2), "sym_err_px": round(sym, 2)}))
    return 0


def cmd_clean_contour(args: argparse.Namespace) -> int:
    ref_g = np.array(Image.open(args.ref).convert("L"))
    sil_g = np.array(Image.open(args.sil).convert("L").resize((ref_g.shape[1], ref_g.shape[0]), Image.Resampling.NEAREST))
    k_env = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    fg_env = cv2.dilate((sil_g > 128).astype(np.uint8), k_env) > 0
    ref_edge_raw = cv2.Canny(cv2.GaussianBlur((ref_g * fg_env).astype(np.uint8), (3, 3), 0), 70, 170) > 0
    nl, lb, st, _ = cv2.connectedComponentsWithStats(ref_edge_raw.astype(np.uint8), connectivity=8)
    ref_edge = np.zeros_like(ref_edge_raw, dtype=bool)
    for lid in range(1, nl):
        if st[lid, cv2.CC_STAT_AREA] >= 18:
            ref_edge |= (lb == lid)
    closed = cv2.morphologyEx((sil_g > 128).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = np.zeros_like(sil_g, dtype=np.uint8)
    for cnt in contours:
        if cv2.contourArea(cnt) >= 120:
            cv2.drawContours(outer, [cnt], -1, 1, thickness=2)
    outer_b = outer > 0
    tol = int(max(1, round(args.tol)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    hit = cv2.dilate(ref_edge.astype(np.uint8), k) > 0
    matched_pct = round(float((outer_b & hit).sum()) / max(1, int(outer_b.sum())) * 100.0, 2)
    canvas = np.zeros((*ref_g.shape, 3), dtype=np.uint8)
    canvas[ref_edge & ~outer_b] = [255, 255, 255]
    canvas[outer_b & ~ref_edge] = [245, 35, 35]
    canvas[outer_b & ref_edge] = [0, 238, 255]
    out_im = draw_ruler(Image.fromarray(canvas), step=args.ruler) if args.ruler > 0 else Image.fromarray(canvas)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out_im.save(args.out)
    print(json.dumps({"matched_pct": matched_pct, "tol_px": tol, "out": args.out}, ensure_ascii=False))
    return 0


def cmd_stitch_grid(args: argparse.Namespace) -> int:
    font = watermark.load_font(16)
    pw, ph = _parse_size(args.size)
    labels = args.labels.split(",") if args.labels else ["View 1", "View 2", "View 3", "View 4"]
    can = Image.new("RGB", (10 + 2 * (pw + 10), 10 + 2 * (ph + 36)), (14, 16, 20))
    dr = ImageDraw.Draw(can)
    for idx, img_path in enumerate(args.images[:4]):
        with Image.open(img_path) as im:
            panel = im.convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        if args.edge_overlay:
            g = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(g, 50, 140) > 0
            arr = np.asarray(panel).copy()
            arr[edges] = (0, 235, 255)
            panel = Image.fromarray(arr)
        panel = draw_ruler(panel, args.ruler) if args.ruler > 0 else panel
        col, row = idx % 2, idx // 2
        x = 10 + col * (pw + 10)
        y = 10 + row * (ph + 36)
        lbl = labels[idx].strip() if idx < len(labels) else f"View {idx + 1}"
        dr.text((x + 6, y + 6), lbl, fill=(245, 230, 175), font=font)
        can.paste(panel, (x, y + 28))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    can.save(args.out)
    print(json.dumps({"out": args.out, "size": list(can.size), "panels": len(args.images[:4])}))
    return 0


def cmd_angle(args: argparse.Namespace) -> int:
    arr = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    fg = ~((arr[:, :, 2] - arr[:, :, 0] > 22) & (luma > 75)) if args.bg == "day_sky" else (luma > 26)
    yr, xr = [float(x) for x in args.y_range.split(",")], [float(x) for x in args.x_range.split(",")]
    y0, y1, xm0, xm1 = int(h * yr[0]), int(h * yr[1]), int(w * xr[0]), int(w * xr[1])
    xsl, xsr, yv = [], [], []
    for y in range(y0, y1, max(2, (y1 - y0) // 45)):
        idx = np.where(fg[y, xm0:xm1])[0] + xm0
        if len(idx) >= 12:
            longest = max(np.split(idx, np.where(np.diff(idx) > 12)[0] + 1), key=len)
            if len(longest) >= 12:
                xsl.append(float(longest[0]))
                xsr.append(float(longest[-1]))
                yv.append(float(y))
    if len(yv) < 4:
        raise ValueError("Insufficient clean foreground contour points")
    ya = np.array(yv)
    al = math.degrees(math.atan(abs(np.polyfit(ya, np.array(xsl), 1)[0])))
    ar = math.degrees(math.atan(abs(np.polyfit(ya, np.array(xsr), 1)[0])))
    print(json.dumps({"left_deg": round(al, 2), "right_deg": round(ar, 2), "full_apex_deg": round(al + ar, 2), "samples": len(yv)}))
    return 0


def cmd_solve_cam(args: argparse.Namespace) -> int:
    w, h = _parse_size(args.res)
    l_min, l_max = [float(v) for v in args.lens_range.split(",")]
    cy_min, cy_max = [int(v) for v in args.cy_range.split(",")]
    tz_min, tz_max = [float(v) for v in args.tz_range.split(",")]
    lms = []
    for item in args.landmarks.split(";"):
        xyz_s, y_s = item.strip().split(":")
        lms.append((np.array([float(v) for v in xyz_s.split(",")], dtype=np.float64), float(y_s)))
    s_max = 36.0
    sh = s_max * (h / max(w, h))
    best = (1e9, None)
    for lens in np.arange(l_min, l_max + 0.1, 1.5):
        for cy in range(cy_min, cy_max + 1, 1):
            cam_p = np.array([args.cx, float(cy), args.cz], dtype=np.float64)
            for tz in np.arange(tz_min, tz_max + 0.1, 0.5):
                fwd = np.array([0.0, 0.0, float(tz)]) - cam_p
                fwd /= np.linalg.norm(fwd)
                right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
                right /= np.linalg.norm(right)
                up = np.cross(right, fwd)
                err_px = 0.0
                preds = []
                for pt, tgt_yn in lms:
                    d = pt - cam_p
                    cz_cam = float(np.dot(d, fwd))
                    cy_cam = float(np.dot(d, up))
                    py_n = 0.5 - (cy_cam / max(0.1, cz_cam)) * (lens / sh)
                    err_px += abs(py_n - tgt_yn) * h
                    preds.append(round(py_n * h, 1))
                if err_px < best[0]:
                    best = (
                        err_px,
                        {
                            "lens_mm": round(float(lens), 1),
                            "cam": [args.cx, cy, args.cz],
                            "target_z": round(float(tz), 1),
                            "err_sum_px": round(float(err_px), 2),
                            "pred_y_px": preds,
                        },
                    )
    print(json.dumps(best[1], ensure_ascii=False))
    return 0


def cmd_backup(args: argparse.Namespace) -> int:
    bdir = os.path.join(args.project, "backups")
    os.makedirs(bdir, exist_ok=True)
    if args.snapshot:
        dst = os.path.join(bdir, args.snapshot)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.makedirs(os.path.join(dst, "modules"), exist_ok=True)
        for fn in os.listdir(args.project):
            fp = os.path.join(args.project, fn)
            if os.path.isfile(fp) and fn.endswith((".py", ".blend", ".glb")):
                shutil.copy2(fp, os.path.join(dst, fn))
        mdir = os.path.join(args.project, "modules")
        if os.path.isdir(mdir):
            for fn in os.listdir(mdir):
                if fn.endswith(".py"):
                    shutil.copy2(os.path.join(mdir, fn), os.path.join(dst, "modules", fn))
        print(f"BACKUP_SNAPSHOT_OK {dst}")
    elif args.restore:
        src = os.path.join(bdir, args.restore)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"Missing snapshot {src}")
        for fn in os.listdir(src):
            fp = os.path.join(src, fn)
            if os.path.isfile(fp):
                shutil.copy2(fp, os.path.join(args.project, fn))
        mods_src = os.path.join(src, "modules")
        if os.path.isdir(mods_src):
            os.makedirs(os.path.join(args.project, "modules"), exist_ok=True)
            for fn in os.listdir(mods_src):
                shutil.copy2(os.path.join(mods_src, fn), os.path.join(args.project, "modules", fn))
        print(f"BACKUP_RESTORE_OK {src} -> {args.project}")
    else:
        print(json.dumps(sorted(d for d in os.listdir(bdir) if os.path.isdir(os.path.join(bdir, d)))))
    return 0


def cmd_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = os.path.join(td, "ref.png"), os.path.join(td, "test.png")
        im = Image.new("RGB", (320, 320), (4, 6, 10))
        dr = ImageDraw.Draw(im)
        dr.polygon([(160, 40), (60, 280), (260, 280)], fill=(18, 90, 48), outline=(230, 200, 120))
        im.save(p1)
        im.save(p2)
        cmd_purify(argparse.Namespace(image=p1, crop=None, size="320x320", clip=3.5, amp=2.0, ruler=25, out=os.path.join(td, "pur.png")))
        cmd_redwhite(argparse.Namespace(ref=p1, ref_crop=None, test=p2, test_crop=None, mode="edges", tol=2.0, size="320x320", ruler=25, out=os.path.join(td, "rw.png")))
        cmd_clean_contour(argparse.Namespace(ref=p1, sil=p2, out=os.path.join(td, "cc.png"), tol=2.0, ruler=25))
        cmd_stitch_grid(argparse.Namespace(images=[p1, p2, p1, p2], labels="Front,Back,Left,Right", size="240x240", ruler=40, edge_overlay=True, out=os.path.join(td, "grid.png")))
        cmd_solve_cam(argparse.Namespace(res="767x1024", landmarks="0,0,20.65:0.0635;0,-5.88,6.32:0.5117;0,-6.70,0.05:0.8975", cx=1.4, cy_range="-24,-18", cz=1.8, tz_range="7.5,9.5", lens_range="28,36"))
        cmd_angle(argparse.Namespace(image=p1, y_range="0.20,0.80", x_range="0.10,0.90", bg="night"))
        proj = os.path.join(td, "proj")
        os.makedirs(os.path.join(proj, "modules"), exist_ok=True)
        with open(os.path.join(proj, "build.py"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# test\n")
        cmd_backup(argparse.Namespace(project=proj, snapshot="v1", restore=None))
        cmd_backup(argparse.Namespace(project=proj, snapshot=None, restore="v1"))
    assert watermark.run_self_test() == 0
    print("AUDIT3D_ALL_TESTS_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="audit3d",
        description="audit3d-cli: Unified 3D visual audit CLI (red-white overlay, quad ruler grid, crop-resistant watermark)",
        epilog="Author: pics (dy: pics) | https://github.com/markx520/audit3d-cli",
    )
    sub = ap.add_subparsers(dest="cmd")

    sp_p = sub.add_parser("purify", help="LAB+CLAHE purification and ridge/groove highlight panel")
    sp_p.add_argument("--image", required=True)
    sp_p.add_argument("--crop")
    sp_p.add_argument("--size", default="640x440")
    sp_p.add_argument("--clip", type=float, default=3.8)
    sp_p.add_argument("--amp", type=float, default=2.2)
    sp_p.add_argument("--ruler", type=int, default=25)
    sp_p.add_argument("--out", required=True)

    sp_r = sub.add_parser("redwhite", help="Scale/shift auto-aligned red-white coverage overlay diff")
    sp_r.add_argument("--ref", required=True)
    sp_r.add_argument("--ref-crop")
    sp_r.add_argument("--test", required=True)
    sp_r.add_argument("--test-crop")
    sp_r.add_argument("--mode", choices=("edges", "white", "gold"), default="edges")
    sp_r.add_argument("--tol", type=float, default=2.0)
    sp_r.add_argument("--size", default="640x680")
    sp_r.add_argument("--ruler", type=int, default=50)
    sp_r.add_argument("--out", required=True)

    sp_c = sub.add_parser("clean-contour", help="Outer silhouette vs reference edge match map")
    sp_c.add_argument("--ref", required=True)
    sp_c.add_argument("--sil", required=True)
    sp_c.add_argument("--out", required=True)
    sp_c.add_argument("--tol", type=float, default=2.0)
    sp_c.add_argument("--ruler", type=int, default=50)

    sp_g = sub.add_parser("stitch-grid", help="2x2 quad ruler grid with optional cyan edge overlay")
    sp_g.add_argument("--images", nargs=4, required=True)
    sp_g.add_argument("--labels", default="Front,Back,Left,Right")
    sp_g.add_argument("--size", default="480x480")
    sp_g.add_argument("--ruler", type=int, default=40)
    sp_g.add_argument("--edge-overlay", action="store_true")
    sp_g.add_argument("--out", required=True)

    sp_s = sub.add_parser("solve-cam", help="Grid-search lens/position/target Z from 3D-to-Y landmarks")
    sp_s.add_argument("--res", default="767x1024")
    sp_s.add_argument("--landmarks", required=True)
    sp_s.add_argument("--cx", type=float, default=1.4)
    sp_s.add_argument("--cy-range", default="-28,-14")
    sp_s.add_argument("--cz", type=float, default=1.8)
    sp_s.add_argument("--tz-range", default="7.5,10.5")
    sp_s.add_argument("--lens-range", default="22,38")

    sp_a = sub.add_parser("angle", help="Measure left/right silhouette slope and full apex angle")
    sp_a.add_argument("--image", required=True)
    sp_a.add_argument("--y-range", default="0.25,0.62")
    sp_a.add_argument("--x-range", default="0.15,0.85")
    sp_a.add_argument("--bg", choices=("day_sky", "night"), default="day_sky")

    sp_m = sub.add_parser("watermark", help="Multi-layer watermark with 12%%-crop resistance check")
    sp_m.add_argument("--src", required=True)
    sp_m.add_argument("--dst", required=True)
    sp_m.add_argument("--text", default="WATERMARK")
    sp_m.add_argument("--payload", default="audit3d-watermark")
    sp_m.add_argument("--seed", type=int, default=42)
    sp_m.add_argument("--no-verify", action="store_true")

    sp_b = sub.add_parser("backup", help="Project .py/.blend/.glb snapshot and restore")
    sp_b.add_argument("--project", required=True)
    sp_b.add_argument("--snapshot")
    sp_b.add_argument("--restore")
    sp_b.add_argument("--list", action="store_true")

    sub.add_parser("test", help="Run synthetic end-to-end self-test")

    args = ap.parse_args(argv)
    if args.cmd in (None, "test"):
        return cmd_test()
    if args.cmd == "purify":
        return cmd_purify(args)
    if args.cmd == "redwhite":
        return cmd_redwhite(args)
    if args.cmd == "clean-contour":
        return cmd_clean_contour(args)
    if args.cmd == "stitch-grid":
        return cmd_stitch_grid(args)
    if args.cmd == "solve-cam":
        return cmd_solve_cam(args)
    if args.cmd == "angle":
        return cmd_angle(args)
    if args.cmd == "backup":
        return cmd_backup(args)
    if args.cmd == "watermark":
        wm_argv = ["--src", args.src, "--dst", args.dst, "--text", args.text, "--payload", args.payload, "--seed", str(args.seed)]
        if args.no_verify:
            wm_argv.append("--no-verify")
        return watermark.main(wm_argv)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
