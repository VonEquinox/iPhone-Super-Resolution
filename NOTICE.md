# 来源与权利

- GlassCam 的 N7 V5 原生推理与 Swift 接入源码来自产品提交 `25ca8b1b644d5b7082362486b5754ccb3f0836ff`。研究端在 `research/`，冻结 F5 前端在 `native/research/`。
- FP16 文件与 GlassCam 应用内资源逐字节一致。FP32 文件保留同一训练检查点的 EMA 推理权重，来源哈希见 `weights/provenance.json`。
- N7 V5 为 GlassCam 项目自行训练。权重和项目源码保留原权利，本包未附加新的公开分发许可。
- Bayer 配准参考 Jamy Lafenetre 的 Handheld Multi-Frame Super-Resolution，固定提交 `27c4655ae4752898e0ae6e9737697c4d89c95226`。许可全文见 `licenses/Handheld-SR-MIT.txt`。
