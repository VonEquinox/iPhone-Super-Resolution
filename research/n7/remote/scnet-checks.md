# N7 在 SCNet 运行检查

每个作业在 `hx1hdnormal` 占一张 `dcu:Hygon:1`。账号实测上限为同时 **1 张 DCU、16 个 CPU 核**，超过 16 的 `--cpus` 会在提交前报错。`--cpus`、`--mem`、`--walltime` 决定申请量。当前分区每核 3888 MiB。启动器按 Slurm 分配设置 OpenMP、MKL、OpenBLAS 和 Accelerate 的线程环境变量，`--threads N` 可调低。模拟检查从 `OMP_NUM_THREADS` 取 PyTorch 线程数，损失脚本和 pytest fixture 另有四线程上限。以下时间是选墙钟上限的估计，尚未在 SCNet 实测。

## 1. 安装附加库

在已有远端授权的情况下，在登录节点运行 `hostname`，必要时 `ssh zz-login01`。安装程序和 wheel 缓存放该机本地 `/tmp`，两台登录节点的 `/tmp` 互不相通。`runtime-extra/` 安装和回执在共享盘，所有计算节点均可读取。备用 DNS 和清华镜像的取法沿用 [数据准备第 1 节](scnet-data.md#1-登录节点设置路径建立本地-cpu-venv)。用镜像索引的**精确同名文件**核对并替换 `FILL_FROM_MIRROR`。SciPy 的哈希沿用数据准备中已核对的值。

将本节三个 Bash 块分别保存为脚本，在 `zz-login01` 用 `bash -ls < 文件` 整块执行，或从本机经已配置的 SSH 连接用 `ssh … 'bash -ls' < 文件` 送入。登录 shell 提供 DTK 的 `module` 函数。各块独立设置环境，主机、模块、版本、SHA 或安装核对失败时立即停止。安装脚本成功并通过导入冒烟后再使用它输出的清单 SHA。

损失脚本的色斑夹具用 OpenCV 做高斯低通和 Lanczos 缩放。tifffile 在读 TIFF 的分支才导入，全量 pytest 的边缘测试会执行该分支。`-m slow` 在收集测试后才筛选。OpenCV 选 4.11 的 headless 二进制包以配合已有 NumPy 1.26.4。Python 3.12 使用 pytest 8.3.5 的三项通用依赖。

```bash
set -euo pipefail
type module >/dev/null 2>&1 || { echo 'module unavailable. Run with bash -ls on zz-login01.' >&2; exit 1; }
test "$(hostname -s)" = zz-login01
umask 077
set +u
module load compiler/dtk/26.04
set -u
export PYTHONDONTWRITEBYTECODE=1
export N7_BASE=/public/home/vonequinox/glasscam-training
export N7_CHECK_INSTALL=/tmp/n7-check-install
mkdir -p "$N7_CHECK_INSTALL/wheels"
df -Pk "$N7_BASE"
python3 -B -I -c 'import platform, sys; assert sys.version_info[:2] == (3,12) and platform.machine() == "x86_64"'
cat > "$N7_CHECK_INSTALL/manifest.json" <<'JSON'
[
  ["scipy", "1.15.3", "scipy-1.15.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl", "271e3713e645149ea5ea3e97b57fdab61ce61333f97cfae392c28ba786f9bb49"],
  ["pytest", "8.3.5", "pytest-8.3.5-py3-none-any.whl", "c69214aa47deac29fad6c2a4f590b9c4a9fdb16a403176fe154b79c0b4d4d820"],
  ["iniconfig", "2.0.0", "iniconfig-2.0.0-py3-none-any.whl", "b6a85871a79d2e3b22d2d1b94ac2824226a63c6b741c88f7ae975f18b6778374"],
  ["pluggy", "1.5.0", "pluggy-1.5.0-py3-none-any.whl", "44e1ad92c8ca002de6377e165f3e0f1be63266ab4d554740532335b9d75ea669"],
  ["packaging", "24.2", "packaging-24.2-py3-none-any.whl", "09abb1bccd265c01f4a3aa3f7a7db064b36514d2cba19a2f694fe6150451a759"],
  ["opencv-python-headless", "4.11.0.86", "opencv_python_headless-4.11.0.86-cp37-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl", "0e0a27c19dd1f40ddff94976cfe43066fbbe9dfbb2ec1907d66c19caef42a57b"],
  ["tifffile", "2025.3.30", "tifffile-2025.3.30-py3-none-any.whl", "0ed6eee7b66771db2d1bfc42262a51b01887505d35539daef118f4ff8c0f629c"]
]
JSON
```

将以下程序保存为 `$N7_CHECK_INSTALL/install-extra.py`。清单 SHA 取 `manifest.json` 的原始字节，任何改动都产生新的安装路径。程序先验证清单和 wheel，再离线安装到共享盘的临时子目录，写逐文件回执，设为只读并重命名。完整清单及安装回执随目录保留。为一次安装预留约 512 MiB，实际空间用 `du -sh` 核对，wheel 只存登录节点。若同 SHA 目录已存在，程序会拒绝覆盖，可使用已有目录名提交，提交器会复核其内容。

```python
"""Install a wheel manifest into a separate immutable SCNet site."""

import argparse
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urljoin, urlsplit

MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve(name):
    labels = b"".join(bytes([len(part)]) + part.encode() for part in name.split("."))
    query = struct.pack(">HHHHHH", 0x4e37, 0x0100, 1, 0, 0, 0) + labels + b"\0\0\1\0\1"
    for server in ("223.6.6.6", "114.114.114.114", "180.76.76.76"):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(3)
            try:
                sock.connect((server, 53))
                sock.send(query)
                data = sock.recv(4096)
                if data[:2] != query[:2] or len(data) < len(query):
                    continue
                index = len(query)
                for _ in range(struct.unpack_from(">H", data, 6)[0]):
                    while data[index] and data[index] & 0xc0 != 0xc0:
                        index += data[index] + 1
                    index += 2 if data[index] & 0xc0 == 0xc0 else 1
                    kind, group, _, length = struct.unpack_from(">HHIH", data, index)
                    index += 10
                    if (kind, group, length) == (1, 1, 4):
                        return socket.inet_ntoa(data[index:index + length])
                    index += length
            except (OSError, IndexError, struct.error):
                continue
    raise ValueError("cannot resolve " + name)


def download(url, *options):
    host = urlsplit(url).hostname
    return subprocess.run(["curl", "-fsS", "--retry", "3", "-m", "600",
                           "--resolve", f"{host}:443:{resolve(host)}", *options, url],
                          check=True, stdout=subprocess.PIPE).stdout


class WheelLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href" and value)


def fetch_wheel(project, filename, sha256, target):
    index = urljoin(MIRROR, project + "/")
    links = WheelLinks()
    links.feed(download(index).decode())
    for link in links.links:
        address = urlsplit(urljoin(index, link))
        if (address.scheme == "https" and unquote(address.path.rsplit("/", 1)[-1]) == filename
                and address.fragment == "sha256=" + sha256):
            download(address._replace(fragment="").geturl(), "-o", str(target))
            return
    raise ValueError("mirror does not list the pinned wheel: " + filename)


def install(manifest, wheel_dir, base, offline=False):
    raw = manifest.read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("wheel manifest must be a nonempty list")
    projects = set()
    for project, version, filename, sha256 in rows:
        if (not re.fullmatch(r"[a-z0-9][a-z0-9-]*", project) or project in projects
                or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", version)
                or not filename.startswith(project.replace("-", "_") + "-" + version + "-")
                or not re.fullmatch(r"[A-Za-z0-9_.-]+\.whl", filename)
                or not re.fullmatch(r"[0-9a-f]{64}", sha256)):
            raise ValueError("invalid or unfilled wheel pin: " + project)
        projects.add(project)
    if projects.intersection({"numpy", "torch"}):
        raise ValueError("core packages belong to the training runtime")
    identity = hashlib.sha256(raw).hexdigest()
    parent = base / "runtime-extra"
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise ValueError("runtime-extra cannot be a symlink")
    destination = parent / identity
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    wheel_dir.mkdir(parents=True, exist_ok=True)
    wheels = []
    for project, _, filename, sha256 in rows:
        wheel = wheel_dir / filename
        if not wheel.exists() and not offline:
            with tempfile.TemporaryDirectory(prefix="wheel-", dir=wheel_dir) as work:
                staged = Path(work) / filename
                fetch_wheel(project, filename, sha256, staged)
                if digest(staged) != sha256:
                    raise ValueError("wheel SHA-256 differs: " + filename)
                staged.rename(wheel)
        if not wheel.is_file() or wheel.is_symlink() or digest(wheel) != sha256:
            raise ValueError("missing or invalid wheel: " + filename)
        wheels.append(str(wheel.resolve()))
    stage = Path(tempfile.mkdtemp(prefix=".install-", dir=parent))
    try:
        subprocess.run([sys.executable, "-B", "-I", "-m", "pip", "--disable-pip-version-check",
                        "install", "--no-compile", "--no-cache-dir", "--no-index", "--no-deps",
                        "--only-binary=:all:", "--target", str(stage), *wheels],
                       check=True, env=dict(os.environ, PIP_CONFIG_FILE=os.devnull))
        for path in stage.iterdir():
            name = path.name.casefold()
            if name.endswith(".pth") or name in {"sitecustomize.py", "usercustomize.py",
                                                 "sitecustomize", "usercustomize"}:
                raise ValueError("extra site contains a Python startup hook: " + path.name)
        (stage / "manifest.json").write_bytes(raw)
        files = {path.relative_to(stage).as_posix(): {"bytes": path.stat().st_size, "sha256": digest(path)}
                 for path in sorted(stage.rglob("*")) if path.is_file()}
        receipt = dict(schema="n7-scnet-extra-site-v1", manifest_sha256=identity, files=files)
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        for path in stage.rglob("*"):
            path.chmod(0o555 if path.is_dir() else 0o444)
        stage.chmod(0o555)
        stage.rename(destination)
    finally:
        if stage.exists():
            for path in [stage, *(path for path in stage.rglob("*") if path.is_dir())]:
                path.chmod(0o700)
            shutil.rmtree(stage)
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(install(args.manifest, args.wheel_dir, args.base, args.offline))
```

```bash
set -euo pipefail
type module >/dev/null 2>&1 || { echo 'module unavailable. Run with bash -ls on zz-login01.' >&2; exit 1; }
test "$(hostname -s)" = zz-login01
set +u
module load compiler/dtk/26.04
set -u
export PYTHONDONTWRITEBYTECODE=1
N7_CHECK_INSTALL=/tmp/n7-check-install
cd "$N7_CHECK_INSTALL"
python3 -B -I - <<'PY'
import json, runpy
from pathlib import Path
installer = runpy.run_path("install-extra.py")
for project, _, filename, digest in json.loads(Path("manifest.json").read_text()):
    if digest != "FILL_FROM_MIRROR":
        continue
    links = installer["WheelLinks"]()
    links.feed(installer["download"](installer["MIRROR"] + project + "/").decode())
    print(project, *(link.rsplit("#sha256=", 1)[-1] for link in links.links
                     if link.rsplit("/", 1)[-1].startswith(filename + "#sha256=")))
PY
```

逐项填入唯一的 64 位哈希后安装。

```bash
set -euo pipefail
type module >/dev/null 2>&1 || { echo 'module unavailable. Run with bash -ls on zz-login01.' >&2; exit 1; }
test "$(hostname -s)" = zz-login01
export PYTHONDONTWRITEBYTECODE=1
export N7_BASE=/public/home/vonequinox/glasscam-training
export N7_CHECK_INSTALL=/tmp/n7-check-install
set +u
module load compiler/dtk/26.04
set -u
CHECK_PY=$(command -v python3)
"$CHECK_PY" -B -I -c 'import platform, sys; assert sys.version_info[:2] == (3,12) and platform.machine() == "x86_64"'
cd "$N7_BASE"
sha256sum --strict --check SHA256SUMS
WORK=$(mktemp -d /tmp/n7-extra-smoke.XXXXXX)
trap 'rm -r -- "$WORK"' EXIT
EXTRA_SHA=$("$CHECK_PY" -B -I "$N7_CHECK_INSTALL/install-extra.py" \
  --manifest "$N7_CHECK_INSTALL/manifest.json" \
  --wheel-dir "$N7_CHECK_INSTALL/wheels" --base "$N7_BASE" | tail -n 1)
test "$EXTRA_SHA" = "$(sha256sum "$N7_CHECK_INSTALL/manifest.json" | cut -d ' ' -f 1)"
tar -xzf runtime-dtk2604.tar.gz -C "$WORK"
if test -f numpy-1.26.4.tar.gz; then
  tar -xzf numpy-1.26.4.tar.gz -C "$WORK"
fi
export LD_LIBRARY_PATH="$WORK/runtime-libs/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$CHECK_PY" -B -I -S - "$WORK" "$N7_BASE/runtime-extra/$EXTRA_SHA" <<'PY'
from pathlib import Path
import sys

runtime, extra = map(Path, sys.argv[1:])
sys.path.extend(map(str, (runtime / "numpy-overlay", runtime / "site-packages", extra)))
import numpy as np
import cv2, scipy, tifffile, pytest

assert np.__version__ == "1.26.4"
assert Path(np.__file__).resolve().is_relative_to(runtime.resolve())
for module in (cv2, scipy, tifffile, pytest):
    assert Path(module.__file__).resolve().is_relative_to(extra.resolve())
    print(module.__name__, module.__version__)
print("numpy", np.__version__)
source = np.arange(64, dtype=np.float32).reshape(8, 8)
blurred = cv2.GaussianBlur(source, (3, 3), 1)
resized = cv2.resize(blurred, (4, 4), interpolation=cv2.INTER_LANCZOS4)
assert blurred.shape == (8, 8) and resized.shape == (4, 4)
assert resized.dtype == np.float32 and np.isfinite(resized).all()
PY
printf 'extra-site verified for submission: %s\n' "$EXTRA_SHA"
```

记录最后一行的清单 SHA。已有同 SHA 的只读安装时，先核验该树，再用同一块中的解包和导入冒烟复核它。若 DTK 解释器缺 `pip`，可沿用 `scnet-data.md` 的 Python 3.12 venv 做安装驱动，冒烟块仍使用 DTK 下的 `python3`。

## 2. 同步和检查依赖

在 Mac 的 Context 根目录运行。同步回执用新文件名保存。真实同步和提交由 Claude 执行。加全局 `--dry-run` 可在本机生成回执或启动脚本。

```bash
set -euo pipefail
export SR_PY=/Volumes/GlassCam-research-60GB/GlassCam-SR-Context/research/runtime/sr-mps/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export TMPDIR=/tmp/n7-codex/work/scnet-checks
mkdir -p "$TMPDIR"
SOURCE_RECEIPT="$TMPDIR/check-source.json"
timeout 180 "$SR_PY" -B tools/route_b/scnet.py sync --with-checks > "$SOURCE_RECEIPT"
SOURCE_SHA=$(timeout 180 "$SR_PY" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_sha256"])' "$SOURCE_RECEIPT")
EXTRA_SHA='<填安装回执的 manifest_sha256>'
scnet() { timeout 180 "$SR_PY" -B tools/route_b/scnet.py "$@"; }
check() {
  local name="$1" cpus="$2" mem="$3" walltime="$4"
  shift 4
  scnet submit --snapshot "$SOURCE_SHA" --sync-receipt "$SOURCE_RECEIPT" \
    --extra-site "$EXTRA_SHA" --name "$name" --cpus "$cpus" --mem "$mem" --walltime "$walltime" --threads 4 "$@"
}
```

`sync --with-checks` 按固定 SHA 核验 `tools/benchmark/protocol.json`（104,063 字节）和 `tools/shadow_quality.py`（11,133 字节），并原样打入快照。提交和启动再次核验快照。损失和边缘检查通过 `measurements.frozen.frozen_file()` 读取这些文件。

可重复传 `--input /本机/summary.json`，单文件最多 5 MiB，文件名需唯一。调用时将这些选项放在 `--` 前。读取端使用 `Path(os.environ["N7_CHECK_INPUTS"]) / "summary.json"`，输出端使用 `N7_CHECK_OUTPUT`。运行 cwd 是检查输出目录，pytest 路径仍相对快照根。现有测量脚本中的硬编码依赖不会由 `--input` 自动重绑。pytest 支持 `-m`、`-k`、`-q`、`-v`、`-vv`、`-x`、`-rs`、`--collect-only` 和 `n7/tests` 内的节点选择。启动器设置 `N7_LOSS_SLOW=1`、禁用外部 pytest 配置和缓存，临时文件根置于作业私有目录。

## 3. 提交已有检查

损失和 pytest 使用含 OpenCV 与 tifffile 的附加清单。以下 `check` 示例接在第 2 节的设置块后，一并交给本机 `bash -s`。示例使用完整长选项。损失入口仍接受其 argparse 能唯一识别的缩写，如 `--d cpu`。所有命令均为检查作业，作业号由 Slurm 分配。

```bash
check loss-fp32        6 20G 04:00:00 -- measurements.loss_checks --device cpu
check loss-fp64        8 24G 08:00:00 -- measurements.loss_checks --device cpu --boundary-fp64
check loss-fp64-quick  4 12G 01:00:00 -- measurements.loss_checks --device cpu --boundary-fp64 --quick
check loss-slow        8 24G 08:00:00 -- pytest n7/tests/test_losses.py -m slow
check n7-slow          8 24G 08:00:00 -- pytest n7/tests -m slow
check n7-all           8 24G 08:00:00 -- pytest n7/tests
```

损失以退出码 0 和 `结果：全部通过` 为准。FP64 还要核对三起点自由有效像素终点最大差 `<1e-6`，完整档含大二维窗，quick 只覆盖代表条带。pytest 以退出码 0 为准并检查 skip 原因、选中数和 Slurm 状态。MPS 以及依赖本机原生夜景逐帧证据的用例预期会跳过。提交全量套件前，确认 `test_losses.py` 的 `frozen_display_module` 夹具已改用冻结文件解析器。部分旧夹具还使用自己定义的绝对 `/tmp`，其行为仍未在 SCNet 实测。

以下模拟检查无需逐帧实拍或真实前端。`camera` 读取上节的冻结协议 JSON。需要自然图的子命令显式使用共享盘上的 DIV2K 验证集。应先核对目录按 [数据准备](scnet-data.md) 已验证，现有 PNG 可以直接复用。`large` 在该命令下验容量。

```bash
DIV2K_VALID=/public/home/vonequinox/glasscam-training/data/DIV2K/DIV2K_valid_HR
check sim-camera      4  8G 00:10:00 -- measurements.simulation_checks camera
check sim-bias        6 16G 01:00:00 -- measurements.simulation_checks bias --device cpu
check sim-highlights  6 16G 01:00:00 -- measurements.simulation_checks highlights --device cpu
check sim-counts      4  8G 00:20:00 -- measurements.simulation_checks counts --count 10000
check sim-labels      4 12G 01:00:00 -- measurements.simulation_checks labels --device cpu
check sim-noise       6 16G 02:00:00 -- measurements.simulation_checks noise --device cpu
check sim-bench       8 24G 00:30:00 -- measurements.simulation_checks benchmark \
  --device cpu --batch 2 --repeats 3 --sources "$DIV2K_VALID"
check sim-bench-dcu   8 24G 00:30:00 -- measurements.simulation_checks benchmark \
  --device cuda --batch 2 --repeats 3 --sources "$DIV2K_VALID"
check sim-large      16 48G 02:00:00 -- measurements.simulation_checks large \
  --device cpu --size 2048 --sources "$DIV2K_VALID"
```

`distribution`、`sweep` 和 `attribute-censoring` 用同一份四景统计摘要做对比，只将小型 JSON 传入作业。`real-summary` 需读取本机四景逐帧证据，提取工作由 Claude 另行安排。输出文件名须为 `real-summary.json`，留在本机临时目录。四景统计仅用于比较。

```bash
# 由 Claude 单独安排的本机摘要提取，在 N7 根目录
timeout 180 "$SR_PY" -B -m measurements.simulation_checks real-summary \
  --evidence /tmp/n7-evidence --size 256 --write "$TMPDIR/real-summary.json"

# 在 Mac 的 Context 根目录提交，由作业从 N7_CHECK_INPUTS 读取 JSON
check sim-dist       8 24G 06:00:00 --input "$TMPDIR/real-summary.json" -- \
  measurements.simulation_checks distribution --sources "$DIV2K_VALID" --device cuda --ordinary-min 512
check sim-sweep      8 24G 08:00:00 --input "$TMPDIR/real-summary.json" -- \
  measurements.simulation_checks sweep --sources "$DIV2K_VALID" --device cuda --ordinary-min 512 \
  --set night_prototype_spatial_scale=1,2
check sim-censor     8 24G 08:00:00 --input "$TMPDIR/real-summary.json" -- \
  measurements.simulation_checks attribute-censoring --sources "$DIV2K_VALID" --device cuda --count 512
```

| 项目 | 首轮估计 | 通过或判读 |
|---|---|---|
| FP32／FP64 完整 | 30 分钟至数小时／1–8 小时 | 完整损失门槛，记录最差起点和失败项 |
| FP64 quick | 数分钟至 1 小时 | quick 门槛 |
| 三组 pytest | 数十分钟至数小时 | 退出码、实际通过／跳过／选中数 |
| camera / counts | 秒级至数分钟 | 相机矩阵包络只报告。counts 两配方独立色度均 ≥5% |
| labels | 分钟级估计 | 退出码和 `labels.json` 的分项结果，以入口实现的门槛为准 |
| bias / highlights | 分钟级至 1 小时 | 12 项 `|z|≤3.5`；每项连拍高光判据不低于参考帧 |
| noise | 分钟级至 2 小时 | 校准噪声的比较项落在脚本打印的区间 |
| benchmark | 分钟级 | 两种尺寸完成阶段计时及内存测量，回执和 JSON 中应无 OOM |
| large | 分钟级至 2 小时 | 四类案例完成容量检查，仅此一项 |
| distribution | 约 1–6 小时 | `distribution.json` 中 `passed=true`、`failures=0`，含噪声门槛 |
| sweep | 数小时 | `sweep.json` 的 `completed` 等于 `combinations`，逐组合读 `passed` 和 `acquisition_passed` |
| attribute-censoring | 数小时 | `attribute-censoring.json` 含分层、EV 桶和实拍区间，核对 `hdr_in_ordinary=0` |

所有命令写 `stdout.log`、`stderr.log` 和 `receipt.json`。模拟检查中有结构化报告的子命令另写 `<子命令>.json`，例如 `benchmark.json`、`large.json` 和 `bias.json`。可用 `--report result.json` 指定不同文件名。`motion`、`real-summary` 和 `noise --remeasure-noise` 需要四景逐帧证据。`large --frontend` 和 `--diagnostics` 使用真实 Mac/Metal 前端，`benchmark --device mps` 使用 Apple MPS。原生和 MPS 检查由 Claude 单独安排。`camera` 和 `motion` 的写标定选项在检查作业禁用。

### 三段式配准测量

先在 SCNet `generate`，再搬包到 Mac 跑 `frontend`，回传后在 SCNet `extract`。验证集用 `generate-valset` 和 `extract-valset`。四个阶段命令的交换与输出目录必须是 `/work1/share/vonequinox/` 下无 `..` 的绝对路径，目录选项使用全名。计算节点逐级检查符号链接。`--sources`、`--catalog`、`--parameters` 可读取训练共享盘上的绝对路径。`extract-valset --output` 指定验证集发布目录，作业日志、作业回执及 `fit`／`compare` 的报告仍在各自的 `runs/checks/` 作业目录。

先设置 `REG_TRAIN`、`REG_VALID` 为共享盘原始 DIV2K 的训练和验证目录，`N7_DIV2K_MANIFEST` 为可信的源文件索引。按阶段逐条提交，提取前先回传前端结果。先跑 36 例小样，正式生成时设 `REG_RUN="$REG_SC/full"` 并去掉 `--pilot`。验证集发布前设置 `REG_ACCEPTED` 和 `REG_ACCEPTED_SHA` 为正式 `compare` 通过后生成的 `registration-accepted.json` 的远端路径和 SHA-256。

```bash
REG_SC=/work1/share/vonequinox/n7-registration4
REG_RUN="$REG_SC/pilot"
REG_VAL="$REG_SC/valid"
REG_RECORDS="$REG_SC/full/records"

check reg-generate 9 32G 00:30:00 -- measurements.registration_error generate --device cuda --pilot \
  --sources "$REG_TRAIN" --catalog "$N7_DIV2K_MANIFEST" \
  --spool "$REG_RUN/spool" --captures "$REG_RUN/captures"
check reg-generate-valset 9 32G 01:00:00 -- measurements.registration_error generate-valset --device cuda \
  --sources "$REG_VALID" --catalog "$N7_DIV2K_MANIFEST" \
  --spool "$REG_VAL/spool" --captures "$REG_VAL/captures"

# Mac 前端结果回传后
check reg-extract 5 16G 00:15:00 -- measurements.registration_error extract \
  --captures "$REG_RUN/captures" --results "$REG_RUN/results" --records "$REG_RUN/records"

# 正式记录齐全后拟合。将 REG_PARAMETERS 设为 fit 产出的 registration.json 的远端路径。
REG_RESULTS="$REG_SC/full/results"
check reg-fit 12 40G 02:00:00 -- measurements.registration_error fit \
  --records "$REG_RECORDS" --results "$REG_RESULTS" --inset 64
# REG_REAL_SUMMARY 为本机 real-summary.json，REG_REAL_SUMMARY_SHA256 为已登记的独立摘要。
check reg-compare 16 48G 02:00:00 --input "$REG_REAL_SUMMARY" -- \
  measurements.registration_error compare --records "$REG_RECORDS" --results "$REG_RESULTS" --inset 64 \
  --parameters "$REG_PARAMETERS" --real-summary inputs/real-summary.json \
  --real-summary-sha256 "$REG_REAL_SUMMARY_SHA256"

# 验证集前端结果回传、正式 compare 通过后
check reg-extract-valset 9 32G 01:00:00 -- measurements.registration_error extract-valset \
  --captures "$REG_VAL/captures" --results "$REG_VAL/results" \
  --parameters "$REG_ACCEPTED" --parameters-sha256 "$REG_ACCEPTED_SHA" \
  --work "$REG_VAL/work" --output "$REG_VAL/valset"
```

将 `spool/` 的 `.npz` 和同名 `.sha256` 每次约 32 例复制到 Mac 的 `input/`。`REG_MAC` 指向本机交换根，`REG_MODE` 选 `pilot`、`full` 或 `valid`，`REG_BUILD` 指向本机构建的 Metal 前端。从 N7 源码根运行以下命令。小样加 `--boundary-probe`，其余批次省略。`--consume` 用于本机输入副本。将 `.npz`、`.sha256`、`.timing.json` 回传到 SCNet 对应阶段的 `results/`。`captures/` 和 `records/` 留在 SCNet。四景的配准 `real-summary.json` 由 Mac 的 `real` 子命令生成。`frontend`、`measure`、`valset`、`real` 均为 Mac 专用入口。

```bash
timeout 180 "$SR_PY" -B -m measurements.registration_error frontend \
  --input "$REG_MAC/$REG_MODE/input" --results "$REG_MAC/$REG_MODE/results" \
  --work "$REG_MAC/$REG_MODE/work" --build "$REG_BUILD" --limit 32 --consume
```

| 阶段 | 资源与验收 |
|---|---|
| 生成 | 生成阶段用 CUDA。每核 3888 MiB，申请 32G 时用 9 核，`check` 仍按每项 4 线程运行。正式 928 例先给 8 小时。核对 `spool/complete.json` 和 `captures/complete.json` 完整且包数为 36、100 或 928。 |
| 提取 | 记录提取用 CPU，16G 用 5 核，小样给 15 分钟，正式先给 1 小时。核对 `records/complete.json` 完整，小样另有 `pilot.json`。 |
| 拟合与验收 | `fit` 和 `compare` 用 SciPy，预估分钟至小时。核对 `fit-report.json`、`registration.json` 和 `comparison.json`，仅在验收通过时使用 `registration-accepted.json`。 |
| 验证集发布 | CPU、9 核、32G，先给 1 小时。核对 `valset/index.json` 分区为 `valid`、100 对齐全，并检查 `work/valid-staging/status.json`。完整发布依赖发布器支持 `source.family="generated"`。 |

### 开训前检查

以下命令共用同一份 `sync --with-checks` 快照、正式数据和已验收的 v2 配准标定。设置 `N7_DATA`、`N7_MIXED` 和 `N7_REG_SHA` 为数据根、混合清单和快照内配准标定的 SHA-256。先跑小样，再用 `pilot_estimates` 和实测吞吐选定正式的 `N7_FORMAL_STEPS`。正式 `loss.json` 要求活动项相对标准误严格小于 2%，且 `valid_for_gate=true`。

按顺序提交。正式标定完成后取回 `loss.json`，将 `LOSS_JSON` 指向该文件。把模拟分布用的四景摘要保存为 `REAL_SUMMARY`（文件名 `real-summary.json`），设置 `N7_REAL_SHA` 为其 SHA-256。两侧读取字节相同的 `loss.json` 和 `real-summary.json`。默认把九行和边界行合在一个 16 核作业中，各预算 8 核。设 `PREFLIGHT_SPLIT=1` 可分别演练或提交两条 8 核命令。单独提交边界行仍按分区要求申请一张卡，边界入口执行时屏蔽卡。

```bash
preflight_job() {
  local name="$1" cpus="$2" mem="$3" walltime="$4"
  shift 4
  scnet submit --snapshot "$SOURCE_SHA" --sync-receipt "$SOURCE_RECEIPT" \
    --name "$name" --cpus "$cpus" --mem "$mem" --walltime "$walltime" "$@"
}
n7_config=(--data "$N7_DATA" --mixed-manifest "$N7_MIXED" --size M --frame-check plain \
  --offset --registration-mix model:1.0 --registration-calibration-sha256 "$N7_REG_SHA")

preflight_job preflight-pilot 8 28G 00:30:00 -- \
  measurements.preflight calibrate-loss --device cuda "${n7_config[@]}" --samples 128 --pilot --seed 71053
preflight_job preflight-calibrate 8 28G 08:00:00 -- \
  measurements.preflight calibrate-loss --device cuda "${n7_config[@]}" --samples "$N7_FORMAL_STEPS" --seed 840521

run_config=("${n7_config[@]}" --seed 71053 --loss-calibration loss.json --real-summary-sha256 "$N7_REAL_SHA")
run_inputs=(--extra-site "$EXTRA_SHA" --input "$LOSS_JSON" --input "$REAL_SUMMARY")
gpu_rows=(measurements.preflight run --device cuda "${run_config[@]}" \
  --rows denoising,chroma,bias,highlights,confidence,distribution,labels,receptive,overfit)
cpu_rows=(measurements.preflight run --device cpu "${run_config[@]}" --contract-device cuda \
  --rows boundary --jobs 4 --threads 2)
if [[ "${PREFLIGHT_SPLIT:-0}" == 1 ]]; then
  preflight_job preflight-gpu 8 28G 02:00:00 "${run_inputs[@]}" -- "${gpu_rows[@]}"
  preflight_job preflight-boundary 8 28G 08:00:00 "${run_inputs[@]}" -- "${cpu_rows[@]}"
else
  preflight_job preflight-parts 16 56G 08:00:00 --threads 8 "${run_inputs[@]}" -- \
    "${gpu_rows[@]}" ++ "${cpu_rows[@]}"
fi

# 下载两份 preflight.json 后，分别保存为 gpu-preflight.json 和 cpu-preflight.json。
preflight_job preflight-merge 1 2G 00:10:00 \
  --input "$GPU_PREFLIGHT" --input "$CPU_PREFLIGHT" -- \
  measurements.preflight merge gpu-preflight.json cpu-preflight.json --output .
```

合并前检查两个部分报告的 `finished=true`、`complete=false` 和所选行均通过。并跑时从 `01-preflight/preflight.json` 和 `02-preflight/preflight.json` 取回，分别保存为 `gpu-preflight.json`、`cpu-preflight.json`，让 `GPU_PREFLIGHT`、`CPU_PREFLIGHT` 指向这两个本机文件。`merge` 的位置参数只能引用经 `--input` 上传的文件名。`--output .` 对应当前合并作业的结果目录。最终检查 `preflight.json` 的 `complete=true`、`passed=true`、`valid_for_gate=true` 和退出码 0。

两次标定使用基础运行库，九行和边界行使用同一 HIP 运行库与本手册的附加库。边界行按 `4 × 2` 计入 8 线程预算。小样预留 30 分钟，正式标定按小样吞吐和预算外推，九行首轮预留 2 小时，边界预留 8 小时，合并预计秒级。

### 把多项检查并成一个作业

用独立的 `++` 在 `--` 后分隔检查入口。每项都经过单项白名单和路径校验。`--parallel K` 同时最多启动 K 项，余下按提交顺序补位。省略时同时启动全部。提交选项 `--threads N` 设置每项默认线程数，省略时按 `--cpus` 除以实际并发数向下取整。预检 `run` 的子命令参数 `--jobs J --threads T` 按 `J × T` 计入该项预算，提交器核对并发项中最大的 K 项之和。单项命令沿用原目录及回执。

把下面的块接在第 2 节本机设置块后。大项用已经提取的四景摘要，上传一次供全部入口读取。

```bash
bundle() {
  local name="$1" cpus="$2" mem="$3" walltime="$4" threads="$5"
  shift 5
  scnet submit --snapshot "$SOURCE_SHA" --sync-receipt "$SOURCE_RECEIPT" \
    --extra-site "$EXTRA_SHA" --name "$name" --cpus "$cpus" --mem "$mem" \
    --walltime "$walltime" --threads "$threads" "$@"
}
DIV2K_VALID=/public/home/vonequinox/glasscam-training/data/DIV2K/DIV2K_valid_HR

bundle cpu-checks 16 56G 16:00:00 4 --parallel 4 -- \
  measurements.loss_checks --device cpu ++ \
  measurements.loss_checks --device cpu --boundary-fp64 ++ \
  pytest n7/tests/test_losses.py -m slow ++ \
  measurements.simulation_checks bias --device cpu ++ \
  measurements.simulation_checks highlights --device cpu ++ \
  measurements.simulation_checks noise --device cpu ++ \
  measurements.simulation_checks counts --count 10000

bundle dcu-small 16 56G 02:00:00 5 -- \
  pytest n7/tests/test_simulate.py ++ \
  measurements.simulation_checks labels --device cuda --size 64 --bursts 64 ++ \
  measurements.simulation_checks benchmark --device cuda --batch 2 --repeats 3 --sources "$DIV2K_VALID"

bundle dcu-large 16 56G 16:00:00 8 --parallel 2 --input "$TMPDIR/real-summary.json" -- \
  measurements.simulation_checks distribution --sources "$DIV2K_VALID" --device cuda --ordinary-min 512 ++ \
  measurements.simulation_checks sweep --sources "$DIV2K_VALID" --device cuda --ordinary-min 512 \
    --set night_prototype_spatial_scale=1,2 ++ \
  measurements.simulation_checks attribute-censoring --sources "$DIV2K_VALID" --device cuda --count 512
```

三组分别估计为小时级、分钟至约两小时、数小时，按第 3 节各入口的独立判据验收。三组都使用本手册的附加库清单，大项可沿用上面的单项命令。卡上并发共享同一份显存。提交者按已有的单项显存数据决定并发，显存预算有限时用 `--parallel 1`。互相争用的 benchmark 只反映并跑时的吞吐，独占性能用单项测。

每项的 `stdout.log`、`stderr.log`、`receipt.json` 和业务报告位于编号子目录，例如 `01-loss_checks/`。顶层保留启动日志及汇总 `receipt.json`。`inputs/` 对各项共享、只读。汇总退出码取各项最大值，若准备失败或整组提前终止也报告非零。单项失败后其余项照常执行，整组收到信号后回收正在运行的进程组，未启动的项记录为 `not_started`。每项记录最大 RSS 和收尾时的 `device_peak_reserved_bytes`，后者是该进程的 PyTorch 显存分配器保留峰值，无法采样时为 `null`。汇总的 `storage` 记录 `/work1/share/vonequinox` 的存在和可写结果，探测只创建并删除一个独占临时空文件。

### 训练旁边跑检查

第一个入口用 `n7.train` 或 `n7.smoke`，后面用 `++` 接纯 CPU 检查。用 `sync --with-checks` 的回执提交。`--primary-cpus` 分配主入口的线程预算，`--threads` 分配每项检查的默认线程预算。`--parallel` 只计检查项，默认并发跑完全部检查。这里申请 `8 + 2 × 4 = 16` 核和 `56G`。内存是作业总量，按主入口与同时运行的检查峰值合计估算。

接在第 2 节的本机设置块后执行。`REG_ACCEPTED_SHA` 必须对应快照内已验收的 `n7/calibration/registration.json`，`LOSS_CALIBRATION` 和 `PREFLIGHT_RECEIPT` 指向通过核验的共享盘文件。试训目录须是新的。

```bash
BASE=/public/home/vonequinox/glasscam-training
DATA="$BASE/data"
MIXED="$DATA/mixed-manifest-v2.json"
TRAIN_OUTPUT="$BASE/runs/n7-m-trial"
scnet submit --snapshot "$SOURCE_SHA" --sync-receipt "$SOURCE_RECEIPT" \
  --extra-site "$EXTRA_SHA" --name n7-m-trial-checks \
  --cpus 16 --primary-cpus 8 --threads 4 --mem 56G --walltime 08:00:00 -- \
  n7.train --size M --device cuda --steps 10 --checkpoint-every 5 --max-seconds 1800 \
    --data "$DATA" --mixed-manifest "$MIXED" --output "$TRAIN_OUTPUT" \
    --registration-calibration-sha256 "$REG_ACCEPTED_SHA" \
    --loss-calibration "$LOSS_CALIBRATION" --preflight "$PREFLIGHT_RECEIPT" ++ \
  measurements.loss_checks --device cpu --boundary-fp64 ++ \
  pytest n7/tests/test_losses.py -m slow
```

主入口和检查各自跑完。退出码优先采用主入口的非零值，再取检查端的非零值。混合作业在墙钟前申请 Slurm 向 batch shell 提前发送 `TERM`，启动器先通知主入口并留最多 90 秒收尾，随后结束检查。`receipt.json` 的 `primary` 段记录命令、起止时间、退出码、模型输出路径与 Slurm 日志路径。检查日志与报告仍在编号子目录，未启动的检查记为 `not_started`。

检查子进程继承空的 HIP、ROCr、CUDA 和设备序号可见性变量，并在执行入口前要求 HIP 枚举结果为零。主入口沿用 Slurm 分配的可见卡。线程预算通过环境变量传入，CPU 核与内存带宽仍由各进程共享。数据等待时间、吞吐、墙钟截断的训练步数及依赖时序的测量可能变化。需要独立计时或做确定性对照时单独提交主入口。

## 4. 查看和取回

```bash
JOB_ID='<提交返回的 job_id>'
NAME='<提交时的 --name>'
scnet status --job "$JOB_ID"
scnet logs --job "$JOB_ID" --lines 80
scnet fetch --directory "runs/checks/$NAME-$JOB_ID" --output "$TMPDIR/$NAME-$JOB_ID"
```

`logs` 在作业输出建立后同时查看两份顶层日志，启动前的诊断在 Slurm 日志。多项作业可单文件 `fetch` 查看编号子目录里的日志。`fetch --directory` 要求有顶层回执，递归核对整棵结果树的输出文件哈希。`receipt.json` 记录入口参数、快照 SHA、附加库清单和安装回执的 SHA、输入 SHA、退出码、墙钟、最大子进程 RSS、核数、线程数、主机名及实际 Python 路径与版本。`startup_error` 记录导入来源或启动核验失败。

批处理脚本在加载 DTK 前开始缓冲 `TERM`、`INT` 和 `HUP`，等监督器接管再转发。监督器接受信号直到工作目录清理结束。收到信号后先回收已启动的检查进程组，再发布 `terminated=true`、`signal` 和截至监督器收到信号的 `wall_seconds`。`forced_kill=true` 表示宽限期后发出了 `SIGKILL`。收到 `SIGTERM` 时退出码为 143。通过 `scnet status --job "$JOB_ID"` 查看 `sacct` 的 `State=TIMEOUT` 来确认超时。取消作业也可产生 `SIGTERM` 和同样的退出码。如果启动器直接收到 `SIGKILL`，或 Slurm 的宽限时间内来不及写回执，按 `sacct` 识别结果并用单文件 `fetch` 取现有的 `stdout.log` 和 `stderr.log`。

上传后、作业启动前，输入暂存在共享 `incoming/check-…`。可确认没有提交的失败会清理暂存，包括上传时按 Ctrl-C。发送提交请求后连接中断或按 Ctrl-C，若提交结果未知，终端给出保留的远端暂存和本机 `scnet-submit-unknown-*.json` 回执路径。先按作业名和 Slurm 记录确认是否已经提交，再处理暂存。作业启动时将暂存移到独有的结果目录。
