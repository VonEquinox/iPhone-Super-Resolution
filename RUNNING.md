# N7 V5 七帧 Bayer RAW 推理包

本包对应 **N7-M v5，EMA 第 8,624 步**，契约 `n7-camera-linear-2x-v5`。输入为七张同曝光 Bayer RAW，输出为参考帧视角的 2× 相机线性 RGB。

在 GitHub 上先从 [v5-8624-ema Release](https://github.com/VonEquinox/iPhone-Super-Resolution/releases/tag/v5-8624-ema) 下载完整 ZIP，再按下面步骤运行。用 Git 克隆源码时，从 ZIP 的 `weights/` 提取两份权重到仓库的 `weights/`，并在 Apple Silicon Mac 上执行 `bash tools/build-native.sh`，或从 ZIP 取出 `bin/`。纯 PyTorch 路径只需要对应 `.pt` 文件。

## 权重

| 文件 | 用途 |
|---|---|
| `weights/n7v5-m-ema-fp16.bin` | GlassCam App 原版 FP16 权重，可用 Metal + MPSGraph 原生核心运行。184 个张量，14,953,214 个参数。 |
| `weights/n7v5-m-step-00008624-ema.pt` | 从同一训练检查点逐张量提取的 FP32 EMA，仅含推理参数、结构配置和版本字段。可直接用 `torch.load(path, map_location='cpu', weights_only=True)['ema']` 读张量。 |
| `weights/manifest.json`、`weights/provenance.json` | 权重格式、训练检查点身份和两份交付权重的 SHA-256。 |

列出 FP16 张量名称、类型和尺寸，或把指定张量导出为 NumPy 文件：

```sh
python3 -B tools/n7v5.py weights
python3 -B tools/n7v5.py weights --tensor prior.head.weight --save-npy prior-head.npy
```

第一条只需 Python 3.12。第二条需要 NumPy。建议在包目录内创建虚拟环境。

## 先跑内置样例

`sample/` 是 64×64 的七帧合成 Bayer 样例，含配准数据和 PyTorch 参考输出。预编译的 Metal 程序面向 Apple Silicon、macOS 27.0 及以上，已在 macOS 27.3 上验证。解包后进入 `N7V5-pipeline/`：

```sh
python3 -B tools/n7v5.py fuse sample out-metal --tile 16 --overlap 16
```

`out-metal/camera.f32` 是 128×128、逐像素交错的 little-endian Float32 RGBA，Alpha 为 1。`run.json` 记录形状和后端。可加 `--jpeg` 生成 sRGB 预览，需要 NumPy 和 Pillow。输出目录须使用新名称。

也可以安装 PyTorch 和 NumPy，在 CPU 上使用参考实现。Apple Silicon 可选择 `--backend mps`。

```sh
python3 -B tools/n7v5.py fuse sample out-torch --backend cpu --tile 16 --overlap 16
```

PyTorch 输出为 Float32 RGB，和 Metal 的 RGBA 文件使用不同通道布局。`sample/meta.json` 记录参考数组的尺寸、布局和哈希，浮点参考输出为 CHW。

## 用自己的七张 RAW

先安装 `requirements.txt` 中的依赖。第一张参数是参考帧，建议把连拍中间的一张移到第一位。以下示例以 `frame4.RW2` 为参考：

```sh
python3 -m pip install -r requirements.txt
python3 -B tools/prepare_raw.py --output burst \
  frame4.RW2 frame1.RW2 frame2.RW2 frame3.RW2 frame5.RW2 frame6.RW2 frame7.RW2
python3 -B tools/n7v5.py evidence burst/burst.json evidence
python3 -B tools/n7v5.py fuse evidence output --jpeg
```

1. `prepare_raw.py` 从 LibRaw 读取 Bayer 码值、CFA 和黑白电平，归一化到相机线性域。它按输入估计四相位噪声，并由参考帧的线性显影拟合 sRGB 转换，适用于能被 LibRaw 正常解码、曝光和 Bayer 几何一致的连拍。
2. `evidence` 调用冻结的 F5 Metal 前端做实际配准，写出位移、置信度及数据哈希。它也接受已有的 F5 二进制 `.spec`，或 `sample/normalized-burst.json` 所示的归一化 Bayer 输入。
3. `fuse` 默认走原生 Metal FP16。可改用 `--backend mps` 运行 PyTorch FP32 路径。`camera.f32` 保留线性数据。`--jpeg` 用同一相机矩阵做基础 sRGB 预览，`--ev` 可调整预览曝光。与原图的相机 JPEG 观感和 GlassCam 品牌风格、HDR 成片会有差别。

如需用 `.spec` 中记录的 Stage 3 镜头处理、裁剪及颜色矩阵，可把原生 Metal 的 RGBA 融合结果交回 F5 输出阶段：

```sh
python3 -B tools/n7v5.py render evidence/metadata.json output/camera.f32 output/linear-srgb.f32
```

临时 RAW 数据、配准数据及 2× 浮点结果可能各占数百 MB 或更多。全幅运行请准备足够磁盘空间。PyTorch 的 CPU 入口主要用于检查和小样例。

## 目录与重建

- `native/product/` 是 App 里的 N7 V5 C API、MPSGraph、Metal 内核及包内独立命令行入口。
- `native/research/` 是用于生成配准证据和 Stage 3 输出的冻结 F5 前端与原生源码。
- `native/apple-integration/` 提供 App 的 Swift 接入源码供查看。它依赖 GlassCam 的采集、图像处理和归档模块。独立命令行入口在 `tools/`。
- `research/` 是 PyTorch 模型定义和分块推理实现。
- `sample/` 是合成输入和对拍夹具。发布 ZIP 中附有 `SHA256SUMS.txt`。

要重新编译原生工具，在 Apple Silicon Mac 上选择带 macOS 27 SDK 的 Xcode 后执行 `bash tools/build-native.sh`。

```sh
# 在 Release ZIP 解包后的目录执行这一条
shasum -a 256 -c SHA256SUMS.txt
# Optional: compare all tensors after FP16 quantization (requires PyTorch)
python3 -B tools/verify_weights.py
```

权利和来源见 `NOTICE.md`。本交付的示例使用合成数据。
