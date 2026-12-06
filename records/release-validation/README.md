# 发布包验证

验证平台为 Apple Silicon Mac、macOS 27.3。权重以交付 ZIP 解包后的字节为准。`shasum -a 256 -c SHA256SUMS.txt` 检查了 ZIP 中的 73 个文件。`tools/verify_weights.py` 对 184 个 FP16 张量逐位核对同一 FP32 EMA 的 FP16 转换值。

| 合成输入 | 后端 | 输出 | 最大绝对 RGB 误差 |
|---|---|---|---:|
| 附带的 7×64×64 配准夹具 | Metal / MPSGraph FP16，tile 16，overlap 16 | 128×128 RGBA Float32 | 0.0010308921337127686，相对 `sample/out_tiled_fp16.f32` |
| 同一夹具 | PyTorch CPU FP32，tile 16，overlap 16 | 128×128 RGB Float32 | 0.0000002384185791015625，相对 `sample/out_fp32.f32` |

另以七张合成 Bayer DNG 验证从 RAW 解码到 F5 配准、Metal FP16、F5 显影和 JPEG 的完整命令行路径。2× 浮点结果和 JPEG 均为 2048×1536，浮点值均有限。

以下命令在 ZIP 解包目录执行。把本目录的 `make_synthetic_dng.py` 复制到当前目录，生成器另需 `tifffile`。

```sh
python3 -B make_synthetic_dng.py out-test-dng
python3 -B tools/prepare_raw.py --output out-test-raw out-test-dng/syn*.dng
python3 -B tools/n7v5.py evidence out-test-raw/burst.json out-test-evidence
python3 -B tools/n7v5.py fuse out-test-evidence out-test-metal --jpeg
python3 -B tools/n7v5.py render out-test-evidence/metadata.json out-test-metal/camera.f32 out-test-metal/linear-srgb.f32
```
