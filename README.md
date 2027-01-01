[中文](README.md) | [English](README_EN.md)

# audit3d-cli

> 作者：**pics** ｜ 抖音（dy）：**pics** ｜ GitHub：[@markx520](https://github.com/markx520)

面向 3D 建模与视觉验收场景的单中枢命令行工具，把以下常用质检流程收拢到一个纯 Python CLI 中：

1. **色差提纯面板 (`purify`)**：对局部裁剪图执行 LAB+CLAHE 增强与脊/沟高频高亮，自动叠加像素标尺。
2. **红白双色叠影覆盖比对 (`redwhite`)**：自动搜索尺度与平移偏移，输出参考图与模型图的覆盖率百分比和对称误差（px）。
3. **轮廓匹配诊断 (`clean-contour`)**：对比参考边缘与剪影外轮廓，计算容差内匹配率。
4. **四联标尺网格 (`stitch-grid`)**：将四张多角度渲染图拼为 2×2 对比图，可选青色边缘叠加与标尺。
5. **斜率与夹角测量 (`angle`)**：测量前景左右边缘斜率与顶角度数。
6. **相机参数反求 (`solve-cam`)**：根据 3D 坐标与图像 Y 比例标定点网格搜索焦距与机位。
7. **抗消除水印与 12% 裁边验证 (`watermark`)**：多层极性水印 + 可选 LSB 载荷嵌入，并自动校验 12% 内裁后密度与 PSNR。
8. **项目快照与回滚 (`backup`)**：备份/还原目录下的 `.py`、`.blend`、`.glb` 及 `modules/*.py`。

## 安装与运行

```bash
pip install -e .
audit3d test
```

## 常用命令示例

```bash
# 色差提纯
audit3d purify --image ref.png --size 640x440 --out purify.png

# 红白双色叠影比对
audit3d redwhite --ref real.png --test render.png --mode edges --out overlay.png

# 四联标尺网格
audit3d stitch-grid --images front.png back.png left.png right.png --edge-overlay --out grid.png

# 水印 + 12% 裁边验证
audit3d watermark --src input.png --dst output.png --text "DEMO" --payload "demo-id" --seed 42
```

## 作者与关注

- **作者**：pics
- **抖音（dy）**：`pics`（欢迎关注交流 3D 建模质检、AI 工程化与实用开源小工具）
- **GitHub**：[https://github.com/markx520/audit3d-cli](https://github.com/markx520/audit3d-cli)

## 协议

MIT License © 2027 pics (`dy：pics`)
