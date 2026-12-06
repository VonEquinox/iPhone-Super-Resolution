# N7 V5、K7 与 Lucky Image 实拍对比

四种方法固定为左上 **N7 V5**、右上 **K7 Stormer**、左下 **Lucky Image**、右下 **Lucky Image + 降噪 + 锐化**。4 张全图概览和原协议全部 **23 个固定局部**均已公开。局部来自 5656 × 4242 的共同输出网格，PNG 保留每个裁切像素。点击图片可以查看原尺寸。

## 方法与口径

| 方法 | 输入与处理 |
|---|---|
| N7 V5 | 第 8,624 步 EMA，Mac 的 PyTorch MPS FP32 近似分块结果。使用固定七帧。原次运行参数见 [`records/v5/infer`](../records/v5/infer)。 |
| K7 Stormer | 原评测中保留的官方 Stormer V15.3.5、step 540 去鬼影结果。本次复用已经显影的图像。日景 3 使用同一七帧集合与参考帧，辅助帧历史顺序为 `4,5,3,6,2,1,7`，N7 为 `4,1,2,3,5,6,7`。 |
| Lucky Image | 七选一单帧基线。将每帧的两种绿色 Bayer 位置平均，剔除删失区域，对平滑后的 Sobel 梯度能量扣除模型噪声底，再以 99.5% 分位数截尾并平均。选择分数最高的一帧，使用 Malvar–He–Cutler 5×5 解马赛克，按冻结 F5 位移映射到同一参考帧视角，双三次放到 2× 网格，最后使用共同显影。 |
| Lucky Image + 降噪 + 锐化 | 使用完全相同的选中帧和几何。在显示域以 OpenCV 彩色非局部均值降噪，日景亮度与颜色强度均为 3，夜景均为 6，模板 7、搜索窗口 21。再用亮度反遮罩锐化，Gaussian σ 为 1.15 输出像素，阈值 1/255，细节限幅 18/255，增益 0.65。+2 EV 局部先按同一曝光显影，再带 40 像素上下文运行滤镜。 |

全景概览使用 0 EV。固定局部按原协议取 0 或 +2 EV，四格使用同一坐标、同一显示曝光。夜景车辆另有一张同坐标的 +2 EV 版本。Lucky Image 在这里特指上述单帧选择实现。图像是开发用既有实拍，缺少独立清晰真值，人工验收仍待完成。

[生成脚本](build_comparisons.py)依赖冻结的 GlassCam 研究前端、固定连拍和原评测图。[来源清单](provenance.json)列出每景七帧顺序、参考帧、逐帧评分、预览身份及每张对照图的 SHA-256。仓库提供对照板及数值记录，源 RAW 连拍未随附。

| 场景 | ISO | 参考帧 | Lucky Image 选中帧 |
|---|---:|---:|---:|
| 夜景 | 2000 | 1 | 6 |
| 日景 1 | 80 | 8 | 6 |
| 日景 2 | 80 | 10 | 9 |
| 日景 3 | 80 | 4 | 4 |

## 夜景

[![夜景全图四方法对比](night/overview.png)](night/overview.png)

[屋顶天线与天空](night/roof-sky.png) · [未亮窗与防盗网](night/dark-window.png) · [亮窗与细栏杆](night/lit-window.png) · [墙面与窗框](night/flat-wall.png) · [近处树叶](night/foliage-left.png) · [暗部树叶 · 统一 +2 EV](night/foliage-dark.png) · [暗部绳索与枝叶 · 统一 +2 EV](night/ropes.png) · [地面车辆与遮布 · 0 EV](night/scooters.png) · [地面车辆与遮布 · +2 EV](night/scooters-plus2ev.png)

夜景车辆的 +2 EV 版由同一 N7 V5 检查点重跑，在共同线性输出上提亮。K7 使用冻结的 +2 EV 显影，两种 Lucky Image 仍使用原选帧。见[来源记录](night/scooters-plus2ev.json)和[生成脚本](build_bright_scooters.py)。

## 日景 1

[![日景 1全图四方法对比](scene-1/overview.png)](scene-1/overview.png)

[窗框与防盗网](scene-1/roi-01.png) · [亮部树叶](scene-1/roi-02.png) · [暗部树叶 · 统一 +2 EV](scene-1/roi-03.png) · [阴影中的车辆 · 统一 +2 EV](scene-1/roi-04.png) · [天空与屋顶边缘](scene-1/roi-05.png)

## 日景 2

[![日景 2全图四方法对比](scene-2/overview.png)](scene-2/overview.png)

[窗框与百叶窗](scene-2/roi-01.png) · [亮部树叶](scene-2/roi-02.png) · [暗部树叶 · 统一 +2 EV](scene-2/roi-03.png) · [道路行人 · 统一 +2 EV](scene-2/roi-04.png) · [受强光照射的外墙](scene-2/roi-05.png)

## 日景 3

[![日景 3全图四方法对比](scene-3/overview.png)](scene-3/overview.png)

[体育场看台与栏杆](scene-3/roi-01.png) · [树叶与细枝](scene-3/roi-02.png) · [路边行人 · 统一 +2 EV](scene-3/roi-03.png) · [卡车与围栏](scene-3/roi-04.png) · [阴云层次](scene-3/roi-05.png)
