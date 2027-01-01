[中文](README.md) | [English](README_EN.md)

# audit3d-cli

> Author: **pics** | Douyin (`dy`): **pics** | GitHub: [@markx520](https://github.com/markx520)

A unified Python CLI for 3D reconstruction and visual QA, combining the core inspection steps in one standalone tool:

1. **Purification panel (`purify`)**: LAB+CLAHE enhancement with ridge/groove high-pass highlight and pixel rulers.
2. **Red-white coverage overlay (`redwhite`)**: Auto-aligned scale/shift diff reporting coverage percentage and symmetric edge error (px).
3. **Clean contour matching (`clean-contour`)**: Compares outer silhouette contours against reference edges within a pixel tolerance.
4. **2x2 ruler grid (`stitch-grid`)**: Stitches four multi-view renders into a labeled 2x2 grid with optional cyan edge overlay.
5. **Slope and apex angle (`angle`)**: Fits left/right foreground silhouette slopes and reports full apex angle in degrees.
6. **Camera solver (`solve-cam`)**: Grid-searches focal length, camera Y, and target Z from 3D-to-normalized-Y landmarks.
7. **Crop-resistant watermark (`watermark`)**: Applies multi-layer polarity-adaptive watermarks with an optional LSB payload and verifies density after 12% interior cropping.
8. **Project backup (`backup`)**: Snapshots and restores `.py`, `.blend`, `.glb`, and `modules/*.py` files inside a project directory.

## Install & Self-Test

```bash
pip install -e .
audit3d test
```

## Quick Examples

```bash
# LAB+CLAHE purification
audit3d purify --image ref.png --size 640x440 --out purify.png

# Red-white overlay diff
audit3d redwhite --ref real.png --test render.png --mode edges --out overlay.png

# 2x2 quad ruler grid
audit3d stitch-grid --images front.png back.png left.png right.png --edge-overlay --out grid.png

# Watermark with 12%-crop verification
audit3d watermark --src input.png --dst output.png --text "DEMO" --payload "demo-id" --seed 42
```

## Author

- **Author**: pics
- **Douyin (`dy`)**: `pics` (follow for more 3D visual QA, AI automation, and open-source CLI tools)
- **GitHub**: [https://github.com/markx520/audit3d-cli](https://github.com/markx520/audit3d-cli)

## License

MIT License © 2027 pics (`dy: pics`)
