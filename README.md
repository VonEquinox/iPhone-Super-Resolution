# iPhone Super Resolution · N7 V5

**N7-M v5** 是 GlassCam 的七帧 Bayer RAW 2× 超分辨率研究实现。本次公开的是第 **8,624** 步 EMA 模型，契约为 `n7-camera-linear-2x-v5`。

## 下载与使用

从 [v5-8624-ema Release](https://github.com/VonEquinox/iPhone-Super-Resolution/releases/tag/v5-8624-ema) 下载 `GlassCam-N7V5-Pipeline-8624-EMA.zip`。ZIP 内有可运行的命令行工具、Apple Silicon 原生二进制、PyTorch 源码、两份推理权重、SHA-256 清单和七帧合成样例。Release 另提供原始训练检查点 `step-00008624.pt`，含 EMA、即时模型、优化器和调度器状态。

- [运行说明](RUNNING.md)覆盖查看和导出张量、跑合成样例、用自己的七张 RAW 做配准和融合、输出浮点图与 sRGB JPEG。
- [`native/`](native/) 提供 Metal／MPSGraph 核心、F5 前端、App 的 Swift 接入源码和独立命令行工具。App 的 Swift 接入依赖 GlassCam 其他模块。
- [`research/`](research/) 提供 PyTorch 网络、训练器、退化模拟、损失、校准、测量和测试的源码快照。
- [权重身份](weights/provenance.json)记录原始检查点、App FP16 权重、FP32 EMA 推理权重的 SHA-256。权重共 184 个张量和 14,953,214 个参数。

## 训练和实拍验收状态

- **训练在第 8,624 步暂停。** 计划为 10,000 步，记录的停止原因为 `max_seconds`。这是诊断运行。正式的配准校准、损失校准和预检门槛尚未通过，这次训练允许继续运行，且未执行周期验证。完整参数、诊断原因和续跑分段见[训练记录](records/v5/checkpoints/training-run.json)和[损失校准记录](records/v5/checkpoints/loss.json)。
- **固定实拍已做完四景推理，画质验收待定。** [V5 四景与 23 个固定局部指标](records/v5/metrics.json)记录 `human_review: pending`、`quality_passed: null`。四景由 Mac 的 PyTorch MPS FP32 近似分块产生。`records/v5/infer/` 公开逐景运行记录。现有数据不足以得出整体超过 K7 的结论。
- **端侧性能仍待测。** iPhone 上 15 秒内合成是设计目标。历史文档里的内存和时延估计保留为估计，公开记录中的 Mac 时间来自对应的研究后端。
- **[发布包已独立验证](records/release-validation/README.md)。** 从 ZIP 解包后，Metal 和 CPU 各跑通内置的七帧合成样例。相机线性 RGB 对各自夹具的最大绝对误差分别为 `1.031×10⁻³` 和 `2.384×10⁻⁷`。另用七张合成 Bayer DNG 跑通了解码、配准、融合、浮点输出与 JPEG。184 个 App FP16 张量均与同一 FP32 EMA 转换后的值逐位一致。

## 实拍对比图

左上是 N7 V5，右上是 K7 Stormer，左下是 Lucky Image，右下是在同一张 Lucky Image 上做降噪和锐化。点击局部可查看原像素。[完整图库](comparisons/README.md)包含四景全图、23 个固定局部、夜景车辆的 +2 EV 版本、选帧与后处理细节。

| 夜景暗窗 | 日景百叶窗 |
|---|---|
| [![夜景暗窗四方法对比](comparisons/night/dark-window.png)](comparisons/night/dark-window.png) | [![日景百叶窗四方法对比](comparisons/scene-2/roi-01.png)](comparisons/scene-2/roi-01.png) |


| 夜景车辆与遮布 · +2 EV | 日景 1 亮部树叶 · ROI 02 |
|---|---|
| [![夜景车辆统一 +2 EV](comparisons/night/scooters-plus2ev.png)](comparisons/night/scooters-plus2ev.png) | [![日景 1 亮部树叶四方法对比](comparisons/scene-1/roi-02.png)](comparisons/scene-1/roi-02.png) |

| 日景 1 暗部树叶 · ROI 03 · +2 EV | 日景 3 卡车与围栏 · ROI 04 |
|---|---|
| [![日景 1 暗部树叶统一 +2 EV](comparisons/scene-1/roi-03.png)](comparisons/scene-1/roi-03.png) | [![日景 3 卡车与围栏四方法对比](comparisons/scene-3/roi-04.png)](comparisons/scene-3/roi-04.png) |

## 设计沿革和证据

- [架构](docs/research/architecture.md) · [训练方法](docs/research/training.md) · [评估方法](docs/research/evaluation.md) · [目标和验收](docs/research/requirements.md) · [算力估算](docs/research/compute.md)
- [早期诊断](docs/research/diagnosis-and-remediation.md) · [V4 完整诊断](docs/research/v4-diagnosis-and-remediation.md) · [V5 设计与问题清单](docs/research/v5-diagnosis-and-remediation.md)
- [V3 指标](records/v3/metrics.json) · [V4-full 指标](records/v4full/metrics.json) · [V5 指标](records/v5/metrics.json) · [App 接入记录](docs/app/f5.md)

历史文档保留当时的计划、取舍、失败和测量，部分路径指向原研究工作区或早期临时产物。公开仓库没有那套工作区原样重现训练所需的数据集、超算缓存和历史临时文件。目前公开的实拍证据包括四方法对照板、数值与运行记录。推理 ZIP 的输入样例为合成数据。源实拍 RAW、完整分辨率成片及第三方相机色彩资产未随项目发布。来源和权利见 [NOTICE.md](NOTICE.md)。
