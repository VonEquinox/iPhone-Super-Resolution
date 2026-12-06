> 历史设计／交接记录，保留当时的项目状态。实际发布状态见[发布说明](../../README.md)。

# GlassCam 下一代超分：N7

N7 是下一代七帧 RAW 超分算法的设计。目标是在 iPhone 18 Pro Max 上 15 秒内完成合成，画质超过 K7。本目录目前只有设计、参考实现和支撑设计的测量；没有训练过的模型，也没有手机上的计时。

| 项目 | 内容 |
|---|---|
| 输入 | 7 张等曝光 Bayer，4032×3024，参考帧在前；沿用冻结前端的解码和配准 |
| 输出 | 2× 相机线性 RGB（8064×6048），经共同显影得到 5656×4242 |
| 对照 | RAW-fusion V13、Shadow r15、K7；固定四景、23 个局部，由[基线对比工具](../GlassCam-SR-Context/tools/benchmark/README.md)执行 |
| 时间 | iPhone 18 Pro Max 上合成运算不超过 15 秒，范围见[目标与验收](requirements.md#时间) |
| 帧数 | 以 7 张为标准；统计量对帧数不敏感，11 或 14 张不需要改结构 |

## 算法一句话

把七帧的每个可用样本按配准位置摊到参考帧的 2× 格点上，得到每个格点“测到了什么、测到多少”的统计量；一个只跑一遍的多尺度网络读这些统计量，补上没测到的部分并去噪。

```
7 帧 Bayer ─▶ 冻结前端（解码、修复、配准）─▶ 帧核对（每帧可信度与亚像素修正）
          ─▶ 展开（2× 格点上的 S、W、位置矩、删失权重）─▶ 先验网络（多尺度、单路）
          ─▶ 2× 相机 RGB ─▶ 共同显影与缩放 ─▶ 24MP
```

和 K7 的主要区别是多帧只在最前面的轻量阶段各算一次，重的网络只跑一路，计算量是 K7 的 1/15 到 1/4。和路线 B 的主要区别是网络容量大 25 到 150 倍、最深一层覆盖 1/32 分辨率，并且损失和归一化按噪声水平定标。理由和数字见[设计依据](evidence.md)。

## 文档

| 文档 | 回答的问题 |
|---|---|
| [目标与验收](requirements.md) | 做到什么算完成，“超过 K7”怎么判 |
| [设计依据](evidence.md) | 七帧能测到多少，K7 强在哪，以前的候选为什么没成 |
| [算法结构](architecture.md) | 每个阶段的输入输出、网络规模、取舍理由 |
| [数据与训练](training.md) | 训练数据、退化模拟、损失、选模和训练前检查 |
| [算力与内存](compute.md) | 15 秒怎么分配，哪些是实测、哪些是推算 |
| [评测](evaluation.md) | 和三个基线怎么比，用哪些指标 |
| [计划与风险](plan.md) | 里程碑、终止条件、需要你决定的事 |
| [交接](handoff.md) | 接手的人从哪里开始、怎么分工、哪些事不能做 |

## 参考实现与测量

`reference/` 是结构的可执行定义，`measurements/` 重现文档里的数字。都使用超分工作区现有的 Python 环境，从任意目录运行：

```sh
SR_PY=../GlassCam-SR-Context/research/runtime/sr-mps/bin/python
"$SR_PY" -B -m pytest -p no:cacheprovider -q reference/tests
"$SR_PY" -B measurements/frames_information.py
"$SR_PY" -B measurements/network_cost.py count
"$SR_PY" -B measurements/flat_noise.py ../GlassCam-SR-Context
```

| 文件 | 内容 |
|---|---|
| [reference/unfold.py](../../research/reference/unfold.py) | 展开阶段和物理初值，逐格点的直接写法 |
| [reference/network.py](../../research/reference/network.py) | 帧核对网络（普通和盲区两版）、先验网络的 S／M／L 三档和计算量统计 |
| [measurements/frames_information.py](../../research/measurements/frames_information.py) | 采样几何下 5 到 14 帧各能测到多少 |
| [measurements/burst_evidence.py](../../research/measurements/burst_evidence.py) | 四组实拍的配准、采样多样性、格点覆盖和亮窗的高光初值 |
| [measurements/network_cost.py](../../research/measurements/network_cost.py) · [unfold_cost.py](../../research/measurements/unfold_cost.py) · [conv_throughput.py](../../research/measurements/conv_throughput.py) | 网络、展开和卷积类型在本机的耗时 |
| [measurements/flat_noise.py](../../research/measurements/flat_noise.py) | 夜景平坦窗口的分频带残留噪声，三个基线和任意候选 |
| [measurements/heldout_bias.py](../../research/measurements/heldout_bias.py) | 合成检验：留帧检验在有配准误差时是否偏向模糊的结果 |
| [measurements/frame_gate.py](../../research/measurements/frame_gate.py) | 合成检验：看着样本值打分的可信度门在暗平场上的偏差和方差 |
| [measurements/loss_edges.py](../../research/measurements/loss_edges.py) | 合成检验：多尺度损失的三种归一化写法在明暗边界的行为 |

需要实拍输入的脚本读取冻结前端导出的逐帧证据。每景约 0.5GB，1.2 秒可重新导出，不随仓库保存：

```sh
cd ../GlassCam-SR-Context
"$SR_PY" -B tools/route_b/native/run.py --build tools/route_b/native/build export \
  --input research/evidence/f5-raw-fusion/night-1over17-fiveway-r1/night.spec \
  --protocol tools/benchmark/protocol.json --scene night --output /tmp/n7-evidence/night
```

日景把 `--input` 换成 `inputs/replay/scene-N_k7.spec`，`--scene` 换成 `scene-N`。

## 边界

- 四组实拍和 K7 输出只用于比较，不进入训练目标。
- 训练在 SCNet 进行，上机计时需要连接 iPhone；两者都要当次会话授权。
- 冻结前端、两个基线包和 K7 资料不因本设计改动。
