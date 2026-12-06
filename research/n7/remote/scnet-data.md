# N7 在 SCNet 准备大块数据

这份清单供 Claude 在获得远端授权后执行。默认在登录节点准备数据：一个解码进程、库线程上限 2，用 `nohup` 脱离 SSH，并保留日志和退出码。本地验收使用合成 ZIP，没有连接 SCNet 或提交作业。所有命令使用新路径，保留 v1、旧运行记录、运行库和已安装快照。

## 尺寸、可采样位置与去重

当前 `SimulatorConfig.source_side = 2 * (native_size + 2 * context) + 4 * render_margin`；`context=16`、`render_margin=16`，所以原生 256 需要 **640**，原生 512 需要 **1152**。统一缓存边长选 **1152**。设计文档里的 1024 未包含这些边界；若后续增大上下文，必须重新核对公式，不能从填充区取得所谓真值。

PixelShift v2 的每行是 `[4,1152,1152] uint16`。原图真实矩形放在左上角，其余为零填充，`xywh` 绑定原图位置及真实宽高。每行记录 640／1152 两个请求的完整起点集合。全有效网格只记录形状和数量，部分有效网格用按行展开、字节内低位在前的位图，JSON 中以 Base64 保存，`count=0` 表示不可用。读取器均匀抽取有效起点的序号，训练翻转／转置在读取之后执行。

每个实际请求窗口都要非全黑，任一通道达到 16383 的空间像素比例不超过 1%。中央 80×80 单通道饱和的 1152 方块只有一个有效的 1152 起点，640 起点数为零。校验程序从原图用独立的分轴窗口求和重算有效集合，逐位置比较，并调用与训练共用的 mmap 裁块函数验证可用行。

同一 MAT 成员的存储矩形两两 **IoU ≤ 0.5**。首块按 1152→640→288 尝试，每档最多 128 次，避开旧质量选择中按原成员 SHA 和坐标固定的四个区域。优先选覆盖更多请求尺寸的块，覆盖数相同时优先保住较小请求尺寸 640。train 每个成员至多三块，若首块没有覆盖某个原图可支持的请求尺寸，后续块先补最小的缺失尺寸，存储边长可以与首块不同；缺失尺寸补齐后才回到首块存储边长的规则。valid 和 test 每成员一块。128 次仍放不下就少存。同 seed 的坐标、位置表和像素确定性相同。一个 1152×1152 来源只存一次。饱和率按真实矩形计算，阈值固定为 1%，绿色 RMS 用于人工检查排序。

## 空间、覆盖与时间预算

固定归档共 251 个条目、220 个 RGGB MAT。seed=840521 保留 **178／22／20 成员、94／10／5 场景**的 v1 分区。每行载荷 `4 × 1152² × 2 = 10,616,832` 字节；每个 NPY 头为 128 字节。下表是成功完成构建时的容量范围，**不是保证写满的行数**。如果任何成员连首个合格回退块也找不到，构建直接失败，不写完成 manifest。

| 分区 | 每 MAT 最多／至少存储 | 总行数范围 | NPY 字节范围，含头 |
|---|---:|---:|---:|
| train，178 成员 | 3／1 | 178–534 | 1,889,796,224–5,669,388,416 |
| valid，22 成员 | 1／1 | 22 | 233,570,432 |
| test，20 成员 | 1／1 | 20 | 212,336,768 |
| 合计 | — | **220–576** | **2,335,703,424–6,115,295,616** |

每分区实际字节为 `实际行数 × 10,616,832 + 128`。NPY 最终原地缩短到实际行数，不保留空槽，也不生成第二份大数组。**6.115 GB 是严格容量上限，不能解释为 576 个不同区域**。按冻结审计的尺寸，有 5 个训练成员在首块保持完整 1152 上限矩形时不可能再容纳第二块；但它们若因质量回退到更小尺寸，块数可能变化，所以仍按 576 行作硬空间上界。

640 位图每行最多 `ceil(513²/8) = 32,897` 字节，Base64 为 43,864 字节。1152 网格最多一个起点，单点或空网格不需要非空位图。按全部 576 行计，原始位图上界为 18,948,672 字节，JSON 内的编码载荷上界为 **25,265,664 字节**，与 NPY 合计 **6,140,561,280 字节**。这是将旧起点表按零字节计时的保守增量，JSON 字段开销计入其他文件余量。

包含其他 JSON、日志、脚本和源码快照，共享盘计划仍为 **6,300,000,000 字节**，硬上限为 **8,000,000,000 字节**。venv 放登录节点本地 `/tmp`。流程直接读取原 ZIP 与 DIV2K PNG。预检要求 `df` 可用字节 **≥ 8,300,000,000**，包含 2 GB 余量。已核实该账号的挂载容量就是配额，`scnet.hx:/mnt/public 50G 34G 17G 68%`。`quota -s` 无输出且没有 `lfs`，因此用 `df -Pk` 的可用 KiB×1024，并在完成后再次报告。

以下覆盖只由原图尺寸推导，是质量筛选前的上限；实际回执会列可用行数、成员、场景、缺失场景和读取成功行数：

| 来源／请求尺寸 | train 成员或图片 | valid | test | PixelShift 可用存储行数上界 train／valid／test |
|---|---:|---:|---:|---:|
| PixelShift 640 | 177/178，94 场景 | 22/22，10 场景 | 20/20，5 场景 | 531／22／20 |
| PixelShift 1152 | 145/178，94 场景 | 17/22，10 场景 | **0/20** | **431／17／0** |
| DIV2K 640 | 800/800 | 50/50 | 50/50 | 不建缓存 |
| DIV2K 1152 | **768/800** | 48/50 | 49/50 | 不建缓存 |

431 的上界考虑了 IoU：145 个大训练成员中，2 个在最远两个角取 1152 块仍有 IoU>0.5，故至多 `143×3+2×1=431`。实际随机放置、饱和以及旧排除区域还可能减少行数。640 与 1152 的有效位置分别判定，不能用这个几何表宣称全部可读。manifest 始终保留原来源分区；尺寸或质量不可用的来源只在对应请求的读取器中排除。

DIV2K 训练／验证／测试最小短边为 648／816／1068；训练 **32/800** 张短边不足 1152。`DIV2KPatchDataset` 可以从足够大的 PNG 直接裁任意边长，默认小图仍报错；v2 混合清单显式指定 `small_source_policy='skip'`。按请求尺寸过滤，不放大、不补边，不改 900 张原清单。640 请求保留全部图片。PixelShift 官方测试全部 1024×1024，只能用于本配置的原生 256 回归，不能宣称完成原生 512 的 PixelShift 测试；它们已被路线 B 打开，不重新称盲测。

| 步骤 | 执行处／资源 | 预计耗时 | 新增共享盘 |
|---|---|---:|---:|
| venv 与版本回执 | `zz-login01`，2 线程 | 取 wheel 约十秒，离线安装约半分钟 | 几 KB；依赖留在本地 /tmp |
| 路径、分区、df 预检 | 登录节点，轻量 | 秒级至 1 分钟；只读 ZIP 目录，不散列整包 | 几 KB |
| SHA、MAT 解码、审计、裁块、位置表、NPY SHA | 登录节点，1 个解码进程／2 线程 | **15–40 分钟估计** | NPY 与位图载荷最多 6.141 GB，另加 JSON 字段 |
| 独立完整校验 | 同一后台流程，再解码一遍 ZIP，另核对 900 PNG | **15–35 分钟估计** | 小型 JSON |
| v2 混合绑定、占用与 df 回执 | 同一流程 | 秒级至 1 分钟 | 小于 1 MB |

时间依据已更新：v1 的目录 13:11 创建、manifest 13:21 完成，288 边长、16／8 块的登录节点构建约 **10 分钟**。本次仍要解码约 **20,215,307,872 字节**原图，但最多写 6.115 GB，生成两种尺寸的位置表；完整校验还要二次解码。总准备时间按 **30–75 分钟**估计，尚未在 SCNet 实测。最大解码数组 335,679,552 字节、最大 MAT 260,913,284 字节；逐成员释放解码数组和 mmap，预计峰值 **1–3 GiB**，按 8 GiB 内存预算保守准备。登录节点实测约 1 TB 共享内存，这不是本任务的独占额度。

下面的串行驱动器记录每一步墙钟和子进程累计峰值 RSS；`child_peak_rss_bytes_so_far` 是到该步为止的最大值，不误称每步独立峰值。Slurm 备选还查看 MaxRSS。估计不包含排队和 GPU 训练。mmap 子块保持视图，640／1152 四通道视图为 3,276,800／10,616,832 字节；转 Float32 RGB 才分配工作内存。读取占训练时间不到 5%、256／512 调度及显存稳定性仍由后续 GPU 冒烟验证。

## 1. 登录节点设置路径、建立本地 CPU venv

在获得远端授权后，在 Mac 的 Context 根目录先设置 `export SR_PY=/Volumes/GlassCam-research-60GB/GlassCam-SR-Context/research/runtime/sr-mps/bin/python PYTHONDONTWRITEBYTECODE=1`，再用 `"$SR_PY" -B tools/route_b/scnet.py sync --without-n7`，按[同步说明](../../../GlassCam-SR-Context/tools/route_b/learning/scnet.md#n7-源码与提交)保存实际 JSON 回执。`N7_SOURCE` 是纯路线 B 的数据准备快照，`N7_SOURCE_SHA` 填这份回执的 `snapshot_sha256`。训练另用包含 N7 的快照。缓存 manifest 和 mixed v2 都不记录整份源码快照 SHA，准备及验证回执记录该 SHA。以后修改 `pixelshift.py` 时，保留这份数据准备快照用于复核。

以下均为 **SCNet 登录节点 bash**，无需在本地执行连接命令。`python3` 已核实为 `/usr/local/python3.12` 的 3.12.6；系统 numpy 2.0.2、scipy 1.15.1、Pillow 11.0.0，缺 h5py。使用独立 venv 固定依赖，避免改变系统包和旧 GPU runtime。

两点是在登录节点上实测到的，决定了下面的做法：

- **登录地址后面有两台登录节点**（`zz-login01`、`zz-login02`），每次连接随机落到其中一台，`/tmp` 各自独立，共享盘相同。venv、wheel 和后台进程都在 `/tmp` 或单机进程表里，所以本清单的全部命令固定在 `zz-login01` 执行：连上任一台后再 `ssh zz-login01`（两台之间免密互通）。执行每段命令前先看 `hostname`。进度文件、退出码和锁都在共享盘上，从任一台都能读。
- **登录节点能访问外网，但默认的域名解析不通。** `/etc/resolv.conf` 指向的 `223.5.5.5` 没有应答，所以按域名的访问（pip、curl）全部失败；出站连接本身正常，`223.6.6.6`、`114.114.114.114`、`180.76.76.76` 的 UDP 解析都有应答，清华镜像实测 23 MB/s。下载都在登录节点上做：先用备用解析器查出地址，再用 `curl --resolve 主机:443:地址` 取文件。四个固定版本的 wheel 用这个办法从清华镜像取到 `zz-login01:/tmp/n7-data-v2-wheels/`，逐个核对下面的 SHA-256（与 PyPI 登记的一致），离线安装，禁止源码回退。首次安装时这四个文件是从 Mac 传上去的，哈希相同；之后的下载不再经过 Mac。

```text
675d61ffbfa78604709862923189bad94014bef562cc35cf61d3a07bba02a7ed  numpy-1.26.4-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
271e3713e645149ea5ea3e97b57fdab61ce61333f97cfae392c28ba786f9bb49  scipy-1.15.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
0cbd41f4e3761f150aa5b662df991868ca533872c95467216f2bec5fcad84882  h5py-3.14.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
f02541ef64077f22bf4924f225c0fd1248c168f86e4b7abdedd87d6ebaceab0f  pillow-11.0.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
```

```bash
set -euo pipefail
umask 077
export N7_BASE=/public/home/vonequinox/glasscam-training
export N7_SOURCE_SHA='<填写 sync --without-n7 回执的 64 位 snapshot_sha256>'
[[ "$N7_SOURCE_SHA" =~ ^[0-9a-f]{64}$ ]]
export N7_SOURCE="$N7_BASE/sources/$N7_SOURCE_SHA"
export N7_PREP="$N7_BASE/preparation/n7-data-v2"
export N7_CACHE="$N7_BASE/data/PixelShift200/cache-n7-native-1152-v2"
export N7_MIXED="$N7_BASE/data/mixed-manifest-v2.json"
export N7_OLD_CACHE="$N7_BASE/data/PixelShift200/cache-linear-v1"
export N7_DIV2K_MANIFEST="$N7_SOURCE/tools/route_b/data/div2k-sources.json"
export N7_VENV=/tmp/n7-data-v2-py312
export N7_DATA_PY="$N7_VENV/bin/python"
export N7_ATTEMPT=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python3 -B -I - <<'PY'
import os, stat
from pathlib import Path
base = Path('/public/home/vonequinox/glasscam-training')
source = base / 'sources' / os.environ['N7_SOURCE_SHA']
old = base / 'data/PixelShift200/cache-linear-v1'
fixed = dict(N7_BASE=base, N7_PREP=base / 'preparation/n7-data-v2',
    N7_CACHE=base / 'data/PixelShift200/cache-n7-native-1152-v2',
    N7_MIXED=base / 'data/mixed-manifest-v2.json', N7_SOURCE=source, N7_OLD_CACHE=old,
    N7_DIV2K_MANIFEST=source / 'tools/route_b/data/div2k-sources.json',
    N7_VENV=Path('/tmp/n7-data-v2-py312'))
for key, target in fixed.items():
    if os.environ.get(key) != str(target):
        raise SystemExit('unexpected fixed path: ' + key)
for target in (*fixed.values(), source / 'tools/route_b/scnet.py',
               old / 'manifest.json', old / 'quality-selection-v1.json', old / 'quality-audit.json',
               base / 'data/PixelShift200/PixelShift200.zip'):
    for prefix in (*reversed(target.parents), target):
        try:
            mode = prefix.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise SystemExit('controlled path is a symlink: ' + str(prefix))
PY
test -f "$N7_OLD_CACHE/quality-selection-v1.json"
test ! -e "$N7_PREP"
test ! -e "$N7_CACHE"
test ! -e "$N7_MIXED"
mkdir -p "$N7_PREP/logs"
set +u
module load compiler/dtk/26.04
set -u
python3 -B -I - <<'PY'
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit('requires Python 3.12')
print(sys.version)
PY
test "$(hostname)" = zz-login01
mkdir -p /tmp/n7-data-v2-wheels
python3 -B -I - <<'PY'
import hashlib, re, socket, struct, subprocess, urllib.parse
from pathlib import Path

def resolve(name, servers=('223.6.6.6', '114.114.114.114', '180.76.76.76')):
    query = (struct.pack('>HHHHHH', 0x4e37, 0x0100, 1, 0, 0, 0)
             + b''.join(bytes([len(part)]) + part.encode() for part in name.split('.')) + b'\0' + struct.pack('>HH', 1, 1))
    for server in servers:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(3)
            try:
                sock.sendto(query, (server, 53))
                data = sock.recvfrom(4096)[0]
            except OSError:
                continue
        index = len(query)
        for _ in range(struct.unpack('>H', data[6:8])[0]):
            if data[index] & 0xC0:
                index += 2
            else:
                while data[index]:
                    index += data[index] + 1
                index += 1
            kind, _, _, length = struct.unpack('>HHIH', data[index:index + 10])
            index += 10
            if kind == 1:
                return '.'.join(map(str, data[index:index + 4]))
            index += length
    raise SystemExit('cannot resolve ' + name)

def fetch(url, *arguments):
    host = urllib.parse.urlsplit(url).hostname
    return subprocess.run(['curl', '-sS', '-L', '--fail', '--retry', '3', '-m', '600',
                           '--resolve', f'{host}:443:{resolve(host)}', *arguments, url], check=True, capture_output=True).stdout

wheels = {
    'numpy-1.26.4-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl': '675d61ffbfa78604709862923189bad94014bef562cc35cf61d3a07bba02a7ed',
    'scipy-1.15.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl': '271e3713e645149ea5ea3e97b57fdab61ce61333f97cfae392c28ba786f9bb49',
    'h5py-3.14.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl': '0cbd41f4e3761f150aa5b662df991868ca533872c95467216f2bec5fcad84882',
    'pillow-11.0.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl': 'f02541ef64077f22bf4924f225c0fd1248c168f86e4b7abdedd87d6ebaceab0f',
}
root = Path('/tmp/n7-data-v2-wheels')
for name, digest in wheels.items():
    target = root / name
    if not target.exists():
        project = name.split('-')[0]
        index = 'https://pypi.tuna.tsinghua.edu.cn/simple/' + project + '/'
        match = re.search(r'href="([^"#]*' + re.escape(name) + r')#sha256=' + digest + '"', fetch(index).decode())
        if not match:
            raise SystemExit('mirror does not list the pinned file: ' + name)
        fetch(urllib.parse.urljoin(index, match.group(1)), '-o', str(target))
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise SystemExit('wheel SHA-256 differs: ' + name)
    print('verified', name)
PY
test -x "$N7_DATA_PY" || python3 -B -m venv "$N7_VENV"
"$N7_DATA_PY" -B -I -m pip install --no-compile --no-cache-dir \
  --no-index --find-links /tmp/n7-data-v2-wheels --only-binary=:all: \
  'numpy==1.26.4' 'scipy==1.15.3' 'h5py==3.14.0' 'Pillow==11.0.0'
set -o noclobber
"$N7_DATA_PY" -B -I - > "$N7_PREP/versions.json" <<'PY'
import json, sys, numpy, scipy, h5py, PIL
versions = dict(python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__,
                h5py=h5py.__version__, pillow=PIL.__version__)
print(json.dumps(versions, indent=2))
if (numpy.__version__, scipy.__version__, h5py.__version__, PIL.__version__) != ('1.26.4', '1.15.3', '3.14.0', '11.0.0'):
    raise SystemExit('imported dependency versions differ from pins')
PY
cat "$N7_PREP/versions.json"
df -h "$N7_BASE"
```

预期：新的准备目录、`zz-login01` 本地的 `/tmp/n7-data-v2-py312`（实测 222 MB）、固定版本回执；还没有大缓存。离线安装约半分钟。本地 venv 和 wheel 在节点重启后会消失，重跑本节即可按相同的校验值重建，身份看 wheel 的 SHA-256 和实际导入回执。中断后先核对已有目录，再仅重跑 venv/pip 部分；版本回执用新的名字保存，不能关闭 noclobber 覆盖它。wheel 校验失败就停止，不能移除 `--only-binary` 在两核节点编译。

## 2. 登录节点保存五个准备程序

以下仅写本次新准备目录，秒级、小于 40 KB。`noclobber` 拒绝覆盖已有脚本；中断后完整脚本复用，残缺脚本先核对本清单再处理，不重跑已完成的数据构建。所有安全校验都使用显式异常，优化模式不能消除检查。后面的恢复程序还主动拒绝 `PYTHONOPTIMIZE`。

```bash
set -o noclobber
cat > "$N7_PREP/preflight-data.py" <<'PY'
import json, os, re, subprocess, sys, zipfile
from collections import Counter
from pathlib import Path

base = Path('/public/home/vonequinox/glasscam-training')
expected = dict(N7_BASE=base, N7_PREP=base / 'preparation/n7-data-v2',
    N7_CACHE=base / 'data/PixelShift200/cache-n7-native-1152-v2',
    N7_MIXED=base / 'data/mixed-manifest-v2.json',
    N7_OLD_CACHE=base / 'data/PixelShift200/cache-linear-v1')
for key, value in expected.items():
    if os.environ.get(key) != str(value):
        raise SystemExit('unexpected fixed path: ' + key)
sha = os.environ['N7_SOURCE_SHA']
if not re.fullmatch('[0-9a-f]{64}', sha):
    raise SystemExit('invalid source snapshot SHA')
source = base / 'sources' / sha
if os.environ['N7_SOURCE'] != str(source):
    raise SystemExit('source path differs from snapshot SHA')
sys.path.insert(0, str(source / 'tools/route_b'))
import scnet
for path in [*expected.values(), source, Path(os.environ['N7_DIV2K_MANIFEST'])]:
    scnet.checked_path(base, path)
scnet.verify_snapshot(source, sha)
if expected['N7_CACHE'].exists() or expected['N7_MIXED'].exists():
    raise SystemExit('new cache or mixed manifest already exists')
sys.path.insert(0, str(source / 'tools/route_b/data'))
import pixelshift as ps
archive = base / 'data/PixelShift200/PixelShift200.zip'
scnet.checked_path(base, archive)
if archive.stat().st_size != ps.ARCHIVE_BYTES:
    raise SystemExit('official ZIP byte count differs')
with zipfile.ZipFile(archive) as packed:
    entries = ps.source_partitions(packed.namelist(), seed=840521)
old_root = expected['N7_OLD_CACHE']
for name in ('manifest.json', 'quality-selection-v1.json', 'quality-audit.json'):
    scnet.checked_path(base, old_root / name)
old = json.loads((old_root / 'manifest.json').read_text())
quality = json.loads((old_root / 'quality-selection-v1.json').read_text())
ps._quality_indexes(old, quality)
splits = {p: sorted({e['scene'] for e in entries if e['partition'] == p}) for p in ps.PARTITIONS}
if old['archive']['sha256'] != ps.ARCHIVE_SHA256 or old['split_seed'] != 840521 or old['splits'] != splits:
    raise SystemExit('legacy archive or scene split differs')
counts = Counter(e['partition'] for e in entries)
rows = sum(counts[p] * (3 if p == 'train' else 1) for p in ps.PARTITIONS)
maximum = rows * 10616832 + 3 * 128
maximum_origin_payload = rows * (4 * (((513**2 + 7) // 8 + 2) // 3))
div = json.loads(Path(os.environ['N7_DIV2K_MANIFEST']).read_text())
coverage = {str(s): {p: sum(e['partition'] == p and min(e['size']) >= s for e in div['entries'])
                    for p in ps.PARTITIONS} for s in (640, 1152)}
planned_new_bytes = 6300000000
if maximum + maximum_origin_payload + 100000000 > planned_new_bytes or planned_new_bytes > 8000000000:
    raise SystemExit('computed cache exceeds the planned budget')
df = subprocess.check_output(['df', '-Pk', str(base)], text=True)
available = int(df.splitlines()[-1].split()[3]) * 1024
if available < planned_new_bytes + 2000000000:
    raise SystemExit(f'insufficient quota: df available {available}, need {planned_new_bytes + 2000000000}')
print(json.dumps(dict(preflight=True, snapshot_sha256=sha, source_members=counts, scenes=splits,
    maximum_npy_bytes=maximum, maximum_origin_payload_bytes=maximum_origin_payload,
    planned_new_bytes=planned_new_bytes, df_available_bytes=available,
    div2k_images=len(div['entries']), div2k_coverage=coverage,
    archive_sha_checked_in_build=True), indent=2))
PY

cat > "$N7_PREP/verify-data.py" <<'PY'
import json, os, sys
from pathlib import Path
from PIL import Image

base = Path(os.environ['N7_BASE'])
source = Path(os.environ['N7_SOURCE'])
sys.path.insert(0, str(source / 'tools/route_b'))
import scnet
for key in ('N7_PREP', 'N7_CACHE', 'N7_MIXED', 'N7_OLD_CACHE', 'N7_SOURCE', 'N7_DIV2K_MANIFEST'):
    scnet.checked_path(base, os.environ[key])
scnet.verify_snapshot(source, os.environ['N7_SOURCE_SHA'])
sys.path.insert(0, str(source / 'tools/route_b/data'))
import pixelshift as ps
root = Path(os.environ['N7_CACHE'])
old = Path(os.environ['N7_OLD_CACHE'])
for target in (base / 'data/PixelShift200/PixelShift200.zip', root / 'manifest.json',
               *(old / name for name in ('manifest.json', 'quality-selection-v1.json', 'quality-audit.json'))):
    scnet.checked_path(base, target)
manifest = json.loads((root / 'manifest.json').read_text())
if (manifest['source_side'] != 1152 or manifest['sampling_source_sides'] != [640, 1152]
        or manifest['fallback_source_sides'] != [640, 288]
        or manifest['max_crops_per_member'] != dict(train=3, valid=1, test=1)
        or manifest['preparation']['adapter_sha256'] != ps.sha256_file(source / 'tools/route_b/data/pixelshift.py')):
    raise SystemExit('unexpected preparation contract or adapter SHA')
result = ps.verify_pixelshift_cache(base / 'data/PixelShift200/PixelShift200.zip', root,
                                    old_cache=old)
missing = {}
for partition, meta in result['partitions'].items():
    for side, coverage in meta['coverage'].items():
        coverage['missing_scenes'] = sorted(set(manifest['splits'][partition]) - set(coverage['scenes']))
        if (partition, side) == ('test', '1152'):
            coverage['coverage_exemption'] = 'PixelShift official test is 1024x1024'
        elif coverage['missing_scenes']:
            missing[f'{partition}/{side}'] = coverage['missing_scenes']
result['snapshot_sha256'] = os.environ['N7_SOURCE_SHA']
if missing:
    result.update(verified=False, missing_required_scenes=missing)
    print(json.dumps(result, indent=2))
    raise SystemExit('missing PixelShift scenes: ' + json.dumps(missing))

div = json.loads(Path(os.environ['N7_DIV2K_MANIFEST']).read_text())
div_root = base / 'data/DIV2K'
for entry in div['entries']:
    path = scnet.checked_path(div_root, div_root / entry['path'])
    if path.stat().st_size != entry['bytes'] or ps.sha256_file(path) != entry['sha256']:
        raise SystemExit('DIV2K file identity differs: ' + entry['path'])
    with Image.open(path) as image:
        if image.mode != 'RGB' or list(image.size) != entry['size']:
            raise SystemExit('DIV2K image header differs: ' + entry['path'])
        image.load()
coverage = {str(s): {p: sum(e['partition'] == p and min(e['size']) >= s for e in div['entries'])
                    for p in ps.PARTITIONS} for s in (640, 1152)}
result.update(div2k_manifest_sha256=ps.canonical_sha256(div), div2k_coverage=coverage,
    manual_motion_and_optical_quality_review=False)
print(json.dumps(result, indent=2))
PY

cat > "$N7_PREP/finish-data.py" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

base = Path(os.environ['N7_BASE'])
source = Path(os.environ['N7_SOURCE'])
sys.path.insert(0, str(source / 'tools/route_b'))
import scnet
scnet.verify_snapshot(source, os.environ['N7_SOURCE_SHA'])
sys.path.insert(0, str(source / 'tools/route_b/data'))
import pixelshift as ps
import mixed
path = Path(os.environ['N7_MIXED'])
cache = Path(os.environ['N7_CACHE'])
prep = Path(os.environ['N7_PREP'])
for target in (path, cache, prep, source):
    scnet.checked_path(base, target)
value = json.loads(path.read_text())
expected = mixed.build_mixed_manifest(base / 'data', Path(os.environ['N7_DIV2K_MANIFEST']), cache, source_side=1152)
if (value != expected or value['schema'] != 'route-b-mixed-sources-v2'
        or value['sources']['div2k']['caches'] or value['sources']['div2k']['small_source_policy'] != 'skip'
        or value['sources']['pixelshift200']['root'] != 'PixelShift200/cache-n7-native-1152-v2'
        or value['real_capture_targets'] is not False or value['k7_targets'] is not False):
    raise SystemExit('mixed manifest binding differs')
report, total = [], 0
for target in (cache, prep, path, source):
    files = [target] if target.is_file() else [p for p in target.rglob('*') if p.is_file()]
    for member in files:
        scnet.checked_path(base, member)
    size = sum(member.stat().st_size for member in files)
    total += size
    report.append(dict(path=str(target), files=len(files), logical_bytes=size))
if total > 8000000000:
    raise SystemExit(f'new shared files exceed 8 GB: {total}')
df = subprocess.check_output(['df', '-Pk', str(base)], text=True)
available = int(df.splitlines()[-1].split()[3]) * 1024
print(json.dumps(dict(mixed_manifest_sha256=ps.canonical_sha256(value), paths=report,
    total_new_logical_bytes=total, within_8GB=True, df_available_bytes=available), indent=2))
PY

cat > "$N7_PREP/run-data.py" <<'PY'
import fcntl, json, os, re, resource, stat, subprocess, sys, time
from pathlib import Path

base = Path('/public/home/vonequinox/glasscam-training')
prep = base / 'preparation/n7-data-v2'
cache = base / 'data/PixelShift200/cache-n7-native-1152-v2'
mixed = base / 'data/mixed-manifest-v2.json'
for key, value in dict(N7_BASE=base, N7_PREP=prep, N7_CACHE=cache, N7_MIXED=mixed).items():
    if os.environ.get(key) != str(value):
        raise SystemExit('unexpected fixed path: ' + key)
source = Path(os.environ['N7_SOURCE'])
sha = os.environ['N7_SOURCE_SHA']
if not re.fullmatch('[0-9a-f]{64}', sha) or source != base / 'sources' / sha:
    raise SystemExit('source path differs from snapshot SHA')
sys.path.insert(0, str(source / 'tools/route_b'))
import scnet
for path in (prep, cache, mixed, source, prep / 'build.lock', prep / 'logs'):
    scnet.checked_path(base, path)
scnet.verify_snapshot(source, sha)
attempt = os.environ['N7_ATTEMPT']
if not re.fullmatch('[1-9][0-9]*', attempt):
    raise SystemExit('attempt must be a positive integer')
attempt_dir = prep / ('attempt-' + attempt)
scnet.checked_path(base, attempt_dir)
lock_fd = os.open(prep / 'build.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
lock_stat = os.fstat(lock_fd)
if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_nlink != 1:
    raise SystemExit('invalid build lock identity')
try:
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit('another build or recovery holds build.lock')
attempt_dir.mkdir()
environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
    OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
environment.pop('PYTHONOPTIMIZE', None)
python = os.environ['N7_DATA_PY']
if Path(python).resolve() != Path(sys.executable).resolve():
    raise SystemExit('N7_DATA_PY differs from the running interpreter')
commands = [
    ('preflight', [python, '-B', '-I', str(prep / 'preflight-data.py')]),
    ('build', [python, '-B', '-I', str(source / 'tools/route_b/data/pixelshift.py'),
        str(base / 'data/PixelShift200/PixelShift200.zip'), str(cache),
        '--source-side', '1152', '--train-crops', '3', '--evaluation-crops', '1', '--seed', '840521',
        '--native-regions', '--max-saturated-fraction', '.01',
        '--fallback-source-side', '640', '--fallback-source-side', '288',
        '--sample-source-side', '640', '--sample-source-side', '1152',
        '--exclude-cache-manifest', str(Path(os.environ['N7_OLD_CACHE']) / 'manifest.json'),
        '--exclude-quality-selection', str(Path(os.environ['N7_OLD_CACHE']) / 'quality-selection-v1.json')]),
    ('verification', [python, '-B', '-I', str(prep / 'verify-data.py')]),
    ('mixed', [python, '-B', str(source / 'tools/route_b/data/mixed.py'), str(base / 'data'),
        os.environ['N7_DIV2K_MANIFEST'], str(cache), str(mixed), '--source-side', '1152']),
    ('finish', [python, '-B', '-I', str(prep / 'finish-data.py')]),
]
status = 1
started = time.monotonic()
try:
    for name, command in commands:
        output_path = attempt_dir / (name + ('.log' if name == 'build' else '.json'))
        step_start = time.monotonic()
        print(json.dumps(dict(event='start', step=name, command=command)), flush=True)
        with output_path.open('x') as out, (attempt_dir / (name + '.stderr')).open('x') as err:
            result = subprocess.run(command, stdout=out, stderr=err, env=environment)
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        receipt = dict(step=name, exit_code=result.returncode, wall_seconds=time.monotonic() - step_start,
            child_peak_rss_bytes_so_far=int(rss if sys.platform == 'darwin' else rss * 1024))
        with (attempt_dir / (name + '-time.json')).open('x') as stream:
            json.dump(receipt, stream, indent=2)
        print(json.dumps(receipt), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
    status = 0
except SystemExit as error:
    status = error.code if isinstance(error.code, int) else 1
    raise
finally:
    with (attempt_dir / 'exit.code').open('x') as stream:
        stream.write(str(status) + '\n')
    print(json.dumps(dict(event='finished', exit_code=status, wall_seconds=time.monotonic() - started)), flush=True)
    os.close(lock_fd)
PY

cat > "$N7_PREP/recover-data.py" <<'PY'
import fcntl, json, os, stat, subprocess
from pathlib import Path

base = Path('/public/home/vonequinox/glasscam-training')
root = Path('/public/home/vonequinox/glasscam-training/data/PixelShift200/cache-n7-native-1152-v2')
mixed = Path('/public/home/vonequinox/glasscam-training/data/mixed-manifest-v2.json')
prep = Path('/public/home/vonequinox/glasscam-training/preparation/n7-data-v2')
if os.environ.get('PYTHONOPTIMIZE', '') not in ('', '0'):
    raise SystemExit('recovery refuses PYTHONOPTIMIZE; unset it and inspect the failed attempt first')
for key, value in dict(N7_BASE=base, N7_CACHE=root, N7_MIXED=mixed, N7_PREP=prep).items():
    if os.environ.get(key) != str(value):
        raise SystemExit('recovery refuses a changed fixed path: ' + key)
for prefix in (*reversed(base.parents), base):
    if not stat.S_ISDIR(prefix.lstat().st_mode):
        raise SystemExit('research root ancestor is a symlink or not a directory: ' + str(prefix))
fds = []

def directory(relative):
    fd = anchor_fd
    for part in relative.parts:
        fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        fds.append(fd)
    return fd

def exists(name, fd):
    try:
        os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True

try:
    if hasattr(os, 'O_PATH'):
        anchor_fd = os.open('/', os.O_PATH | os.O_DIRECTORY)
        fds.append(anchor_fd)
        for component in base.parts[1:]:
            anchor_fd = os.open(component, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=anchor_fd)
            fds.append(anchor_fd)
    else:
        anchor_fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        fds.append(anchor_fd)
    prep_fd = directory(prep.relative_to(base))
    parent_fd = directory(root.parent.relative_to(base))
    mixed_fd = directory(mixed.parent.relative_to(base))
    lock_fd = os.open('build.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=prep_fd)
    fds.append(lock_fd)
    lock_stat = os.fstat(lock_fd)
    if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_nlink != 1:
        raise SystemExit('invalid build lock identity')
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('build lock is held; recovery refused')
    processes = subprocess.check_output(['ps', '-eo', 'pid=,args='], text=True)
    for line in processes.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2 or int(fields[0]) == os.getpid():
            continue
        command = fields[1]
        if (('pixelshift.py' in command and str(root) in command)
                or ('build-data.sh' in command and str(prep) in command)):
            raise SystemExit('matching build process is still present: ' + fields[0])
    cache_fd = os.open(root.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    fds.append(cache_fd)
    cache_stat = os.fstat(cache_fd)
    if exists('manifest.json', cache_fd) or exists(mixed.name, mixed_fd):
        raise SystemExit('completed manifest or mixed consumer exists; recovery refused')
    allowed = {'train.npy', 'valid.npy', 'test.npy', 'quality-audit.json'}
    identities = {}
    for name in os.listdir(cache_fd):
        st = os.stat(name, dir_fd=cache_fd, follow_symlinks=False)
        if name not in allowed or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise SystemExit('unexpected linked or non-file cache member: ' + name)
        identities[name] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    current = os.stat(root.name, dir_fd=parent_fd, follow_symlinks=False)
    if (current.st_dev, current.st_ino) != (cache_stat.st_dev, cache_stat.st_ino):
        raise SystemExit('cache directory identity changed')
    if set(os.listdir(cache_fd)) != set(identities):
        raise SystemExit('cache directory members changed')
    for name, identity in identities.items():
        st = os.stat(name, dir_fd=cache_fd, follow_symlinks=False)
        if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != identity or st.st_nlink != 1:
            raise SystemExit('cache member identity changed: ' + name)
    for name in identities:
        os.unlink(name, dir_fd=cache_fd)
    current = os.stat(root.name, dir_fd=parent_fd, follow_symlinks=False)
    if (current.st_dev, current.st_ino) != (cache_stat.st_dev, cache_stat.st_ino):
        raise SystemExit('cache directory moved during recovery')
    os.rmdir(root.name, dir_fd=parent_fd)
    print(json.dumps(dict(removed_incomplete_cache=str(root), removed_files=identities,
                         cache_inode=cache_stat.st_ino)))
finally:
    for fd in reversed(fds):
        os.close(fd)
PY
```

## 3. 登录节点预检并启动后台准备

先预检路径、快照、旧分区、ZIP 目录及 `df` 门槛，预期几秒到 1 分钟，输出 `preflight.json`。归档 SHA 留到后台构建和独立校验各做一次，不在登录交互会话重复读取 14.67 GB。预检拒绝已有新缓存／混合清单、符号链接和不足 8.3 GB 的可用空间；任何失败先诊断，不改旧数据。

```bash
"$N7_DATA_PY" -B -I "$N7_PREP/preflight-data.py" > "$N7_PREP/preflight.json"
cat "$N7_PREP/preflight.json"
set -o noclobber
nohup "$N7_DATA_PY" -B -I "$N7_PREP/run-data.py" \
  > "$N7_PREP/logs/launch-$N7_ATTEMPT.log" 2>&1 < /dev/null &
n7_prepare_pid=$!
printf '%s\n' "$n7_prepare_pid" > "$N7_PREP/logs/launch-$N7_ATTEMPT.pid"
```

预期出现 `attempt-1/`，依次生成 `preflight.json`、`build.log`、`verification.json`、`mixed.json`、`finish.json`，各步 `.stderr` 和 `*-time.json`，最后写 `exit.code`。每个 attempt 目录独占创建；所有阶段串行持有 `build.lock`，第二个构建或恢复进程会被拒绝。日志文件只创建一次，计时记录也用独占创建，不存在 `time -o` 绕过 noclobber 覆盖历史文件的问题。

默认流程预计 30–75 分钟，SSH 断开后继续运行。重连后先 `ssh zz-login01`（进程和 venv 只在这一台上），恢复第 1 步的环境变量，用以下命令查询，不再次启动：

```bash
ps -p "$(cat "$N7_PREP/logs/launch-$N7_ATTEMPT.pid")" -o pid,etime,args || true
tail -n 12 "$N7_PREP/logs/launch-$N7_ATTEMPT.log"
if test -f "$N7_PREP/attempt-$N7_ATTEMPT/build.log"; then
  tail -n 6 "$N7_PREP/attempt-$N7_ATTEMPT/build.log"
fi
if test -f "$N7_PREP/attempt-$N7_ATTEMPT/exit.code"; then
  cat "$N7_PREP/attempt-$N7_ATTEMPT/exit.code"
  test "$(cat "$N7_PREP/attempt-$N7_ATTEMPT/exit.code")" = 0
else
  if kill -0 "$(cat "$N7_PREP/logs/launch-$N7_ATTEMPT.pid")" 2>/dev/null; then
    printf '%s\n' '准备进程仍在运行；继续查看日志。'
  else
    printf '%s\n' '进程已结束但没有退出码：检查启动失败、节点重启或强制终止，不能当成完成。'
  fi
fi
```

`build.log` 每解码一个成员报告 `finished/total`。校验阶段会重新解码 220 个成员，但为让验证回执保持单一 JSON，不逐成员刷进度；此时看进程运行时间及 launch 日志中的阶段。成功必须同时满足 `exit.code=0` 和 `verification.json` 的 `verified=true`，不能只看进程消失。其数据回执独立核对 ZIP 的成员／场景分区、成员 SHA、实际解码尺寸、manifest／新旧 audit 尺寸、逐像素来源窗口、零填充和两种请求位置；新像素 SHA 自洽不足以过关。

## 4. 登录节点确认绑定、占用与剩余空间

约数秒到 1 分钟；这一步不再次解码 ZIP，重新核对混合清单绑定，并把计时及空间报告交给后续训练任务。完整像素校验已经由后台流程完成。

```bash
test "$(cat "$N7_PREP/attempt-$N7_ATTEMPT/exit.code")" = 0
cat "$N7_PREP/attempt-$N7_ATTEMPT/verification.json"
cat "$N7_PREP/attempt-$N7_ATTEMPT/"*-time.json
"$N7_DATA_PY" -B -I "$N7_PREP/finish-data.py"
du -sk "$N7_CACHE" "$N7_PREP" "$N7_MIXED" "$N7_SOURCE"
du -sh "$N7_CACHE" "$N7_PREP" "$N7_MIXED" "$N7_SOURCE"
df -Pk "$N7_BASE"
df -h "$N7_BASE"
```

预期：新缓存的三份 NPY、manifest、quality-audit，以及新的 `data/mixed-manifest-v2.json`；新增逻辑字节不超过 8 GB，NPY 字节与实际行数公式一致，`du` 给出分配空间，`df` 再给账号可用空间。N7 v2 绑定新的 PixelShift 缓存及原始 DIV2K PNG，`caches={}`，存储上限为 1152，实际请求仅使用已准备的 640/1152。自然训练来源按 PixelShift:DIV2K=2:1，验证／测试自然来源按 1:1；最终解析场景份额交给 N7 模拟器决定，不把这个比例误写成最终训练分布。

记录各尺寸的 `records/members/scenes/missing_scenes/read_records/unavailable_records`。PixelShift 的 train／valid 在 640 和 1152、test 在 640 都必须覆盖所有场景。任何缺失都会列出分区、尺寸和场景号，以非零退出并停止生成 mixed。PixelShift 1152 test 在验证回执的 `coverage_exemption` 中明确豁免。

## 5. 失败恢复，仅针对新的半成品

- **venv／预检失败：**修正依赖、路径、输入身份或空间；已有 v1 和原 ZIP 不修改。没有新缓存时可用新的 attempt 编号重试。
- **构建失败且没有 manifest：**先看 `.stderr`、`build.log`、`*-time.json` 和退出码。OOM／空间／读盘故障先处理原因；饱和或旧排除区域无法满足时不放宽 1% 标准。此构建器不支持从半个成员续写。
- **manifest 已存在、独立校验失败：**保留缓存，单独运行下方诊断命令，输出另存新文件。不能删除已完成的缓存来掩盖坏校验。如果只是 mixed 阶段未运行，用下方独占写入命令补齐；mixed 已存在时运行 finish 校验，不覆盖。
- **确需重建未完成的新缓存：**恢复程序同时核对 base/cache/mixed/prep 的固定字面路径，逐级用 `O_NOFOLLOW` 打开父目录，独占构建锁，确认没有匹配的构建进程，没有 manifest 或 mixed 消费者，成员白名单、inode 及单硬链接成立。删除基于已检查目录的文件描述符，不跟随路径链接。`PYTHONOPTIMIZE=1` 也会明确拒绝；清除该变量不能绕过其他条件。程序只涉及本任务的新半成品，不包含旧数据的删除命令。

登录节点诊断，耗时约 15–35 分钟，使用新的诊断编号并保持 noclobber：

```bash
export N7_DIAGNOSTIC=1
"$N7_DATA_PY" -B -I "$N7_PREP/verify-data.py" \
  > "$N7_PREP/logs/diagnostic-$N7_DIAGNOSTIC.json" \
  2> "$N7_PREP/logs/diagnostic-$N7_DIAGNOSTIC.stderr"
```

补齐 mixed 前重新执行独立校验及场景覆盖门槛。预计 15–35 分钟，新文件独占创建。

```bash
test ! -e "$N7_MIXED"
test ! -L "$N7_MIXED"
"$N7_DATA_PY" -B -I "$N7_PREP/verify-data.py"
env -u PYTHONOPTIMIZE "$N7_DATA_PY" -B "$N7_SOURCE/tools/route_b/data/mixed.py" \
  "$N7_BASE/data" "$N7_DIV2K_MANIFEST" "$N7_CACHE" "$N7_MIXED" --source-side 1152
"$N7_DATA_PY" -B -I "$N7_PREP/finish-data.py"
```

仅对缺少 manifest 的新半成品执行恢复；预期打印实际删除的 inode／成员，条件不符返回非零且保留目录：

```bash
"$N7_DATA_PY" -B -I "$N7_PREP/recover-data.py"
export N7_ATTEMPT=2
# 保留 attempt-1 的全部记录；重新执行第 3 步的 nohup 启动部分。
```

若 manifest 已存在但确认必须重建，停止此配方并由 Claude 核对消费者及新的容量方案；不能改恢复程序的固定路径或改名积存第二份 6 GB 缓存。

## 备选：Slurm 上准备，会占用一张卡

账号只有 `hx1hdnormal`，节点带 `dcu:Hygon:8`，**没有纯 CPU 分区**。默认用登录节点与 v1 一致；若转为 Slurm，申请 `--gres=dcu:Hygon:1` 会产生一张卡的计费，尽管程序只计算 CPU。按 `DefMemPerCPU=3888` 使用 4 CPU／12G，实际库线程仍为 2；时限 2 小时，小于分区 3 天上限。排队时间另计。

下面由 Claude 在登录节点执行，并且不要与 nohup 方式同时启动。登录节点 `/tmp` venv 不共享给计算节点，作业内按相同固定版本在节点 `/tmp` 重建。登录节点的默认域名解析不通，计算节点的网络没有核实，下面脚本里按域名的镜像安装很可能失败：用这个备选之前，先把 wheel 目录复制到共享盘，把安装命令改成与第 1 步相同的 `--no-index --find-links`。失败保留 Slurm 日志，改回登录节点方式，不能假设登录节点 venv 在计算节点存在。

```bash
sbatch --parsable --export=ALL --partition=hx1hdnormal --account=vonequinox \
  --nodes=1 --ntasks=1 --gres=dcu:Hygon:1 --cpus-per-task=4 --mem=12G --time=02:00:00 \
  --job-name=n7-data-v2 --output="$N7_PREP/logs/slurm-%j.log" <<'SH'
#!/bin/bash -l
set -eo pipefail
module load compiler/dtk/26.04
set -u
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export N7_VENV="/tmp/n7-data-v2-${SLURM_JOB_ID}"
export N7_DATA_PY="$N7_VENV/bin/python"
python3 -B -m venv "$N7_VENV"
"$N7_DATA_PY" -B -I -m pip install --no-compile --no-cache-dir \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --only-binary=:all: --retries 3 --timeout 40 \
  'numpy==1.26.4' 'scipy==1.15.3' 'h5py==3.14.0' 'Pillow==11.0.0'
"$N7_DATA_PY" -B -I - <<'PY'
import sys, numpy, scipy, h5py, PIL
if sys.version_info[:2] != (3, 12) or (numpy.__version__, scipy.__version__, h5py.__version__, PIL.__version__) != ('1.26.4', '1.15.3', '3.14.0', '11.0.0'):
    raise SystemExit('Slurm CPU environment differs from pins')
print(sys.version, numpy.__version__, scipy.__version__, h5py.__version__, PIL.__version__)
PY
exec "$N7_DATA_PY" -B -I "$N7_PREP/run-data.py"
SH
```

记录实际作业号后只查询；`COMPLETED / 0:0` 还须与本任务 `exit.code=0` 和验证 JSON 对上：

```bash
export N7_DATA_JOB='<填写返回的作业号>'
squeue -j "$N7_DATA_JOB"
sacct -j "$N7_DATA_JOB" --parsable2 --format=JobID,State,Elapsed,ExitCode,MaxRSS
tail -n 12 "$N7_PREP/logs/slurm-$N7_DATA_JOB.log"
```

最后交付缓存／mixed／源码 SHA、实际行数、两个尺寸的可读覆盖、缺失场景、回退数量、墙钟／RSS 和 df 剩余字节。源码及数据准备不等于通过 M1：`n7.train`／`n7.smoke`、每四步一次 512、HIP 数值、数据读取占比、长作业续训与模型画质由之后的任务负责。

## 补充 Flickr2K

先完成冻结快照 `d191f4a6776011847a83b195f6c066f21ece0459e03b0f0fef32874e2d917142` 的 v2 构建和验证。M 档继续使用 `data/mixed-manifest-v2.json`。同步包含 `flickr2k.py` 的新纯路线 B 快照，单独记为 `FLICKR_SOURCE_SHA`。以下流程复用 `zz-login01` 上的 `/tmp/n7-data-v2-py312`，并发布独立的 `mixed-manifest-v3-flickr-<train-count>.json`。预算扩大时生成新收据和新清单，之前发布的文件可继续供旧运行使用。

- 训练编号 `000001–002450`，验证 `002451–002550` 全取，测试 `002551–002650` 只登记。训练按 `sha256("flickr2k-v1/" + 六位文件名)` 排序取前缀。`--train-count` 决定选哪些图，`--max-new-bytes` 是实际新增 PNG 字节硬上限。每张入选 PNG 另有 64 MiB 上限。总预算超限时本次失败，可调小张数或在配额允许时提高上限。gzip 内的 tar 头在正文之间，获知全套大小也需要读完整流。
- 按 4.4 MB／张估算，训练 1000 张加验证 100 张约 4.84 GB。示例给 5.5 GB 新图上限、4 GB 检查点与运行余量，另外保留 64 MiB 文件与日志开销。先看账户配额和 `df`，再决定实际数字。上游流共 21,510,576,903 字节，按实测 43.6 MB/s 传输约 8.2 分钟。解压、逐图解码、`fsync` 和第二遍本地 PNG 校验计入总耗时，暂按 12–30 分钟安排。流和内层 tar 不落盘。提取与核验进程逐张解码，PNG 按 1 MiB 成批读取，峰值 RSS 暂按 64–160 MiB 估计，实际数值取决于最大图和解压缓冲区。
- 每种请求尺寸按 PNG 短边统计可用和跳过数量。竖幅短边达标即可使用。train／valid 在 640 和 1152 都必须有可用 Flickr2K 图。v3 的 PixelShift 槽位保持原比例，sRGB 槽位按两来源各自可用图数均匀交错，各自保持清单行序。每个完整 sRGB 周期中每张可用图恰好出现一次，清单配比按整周期成立。test／640 沿用 v2 来源。test／1152 缺少 PixelShift 覆盖，不能采样。

每个 Bash 段用 `bash -s` 在 `zz-login01` 整段执行（例如 `bash -s < 保存的段落.sh`），逐行粘贴会失去失败即退出的保护。先保存下列驱动器一次。它校验新源码快照、固定路径和剩余空间，在共享盘加锁，逐步记录退出结果。

```bash
set -euo pipefail
umask 077
test "$(hostname)" = zz-login01
export FLICKR_BASE=/public/home/vonequinox/glasscam-training
export FLICKR_PY=/tmp/n7-data-v2-py312/bin/python
export FLICKR_PREP="$FLICKR_BASE/preparation/flickr2k-v1"
test -x "$FLICKR_PY"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
"$FLICKR_PY" -B -I - <<'PY'
import os, stat
from pathlib import Path

target = Path('/public/home/vonequinox/glasscam-training/preparation/flickr2k-v1')
if Path(os.environ['FLICKR_PREP']) != target:
    raise SystemExit('unexpected Flickr2K preparation path')
for prefix in (*reversed(target.parents), target):
    try:
        mode = prefix.lstat().st_mode
    except FileNotFoundError:
        break
    if not stat.S_ISDIR(mode):
        raise SystemExit('expected real directory: ' + str(prefix))
target.mkdir(parents=True, exist_ok=True)
PY
set -o noclobber
cat > "$FLICKR_PREP/prepare-flickr.py" <<'PY'
import fcntl, hashlib, json, os, re, resource, socket, stat, struct, subprocess, sys, time
from pathlib import Path
from urllib.parse import urlsplit

base = Path('/public/home/vonequinox/glasscam-training')
prep = base / 'preparation/flickr2k-v1'
python = '/tmp/n7-data-v2-py312/bin/python'
if (Path(os.environ['FLICKR_BASE']) != base or Path(os.environ['FLICKR_PREP']) != prep
        or os.environ['FLICKR_PY'] != python or Path(sys.executable).resolve() != Path(python).resolve()
        or socket.gethostname().split('.')[0] != 'zz-login01'):
    raise SystemExit('unexpected Flickr2K paths, interpreter or host')
sha = os.environ['FLICKR_SOURCE_SHA']
if not re.fullmatch('[0-9a-f]{64}', sha):
    raise SystemExit('invalid Flickr2K snapshot SHA')
source = base / 'sources' / sha
for prefix in (*reversed(source.parents), source, source / 'tools', source / 'tools/route_b',
               source / 'tools/route_b/scnet.py'):
    if stat.S_ISLNK(prefix.lstat().st_mode):
        raise SystemExit('controlled path is a symlink: ' + str(prefix))
sys.path.insert(0, str(source / 'tools/route_b'))
import scnet
scnet.verify_snapshot(source, sha)
tools = source / 'tools/route_b/data'
sys.path.insert(0, str(tools))
import flickr2k

def resolve(name, servers=('223.6.6.6', '114.114.114.114', '180.76.76.76')):
    query = (struct.pack('>HHHHHH', 0x4e37, 0x0100, 1, 0, 0, 0)
             + b''.join(bytes([len(part)]) + part.encode() for part in name.split('.'))
             + b'\0' + struct.pack('>HH', 1, 1))
    for server in servers:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(3)
            try:
                sock.sendto(query, (server, 53))
                data = sock.recvfrom(4096)
            except OSError:
                continue
        if len(data) < len(query) or data[:2] != query[:2]:
            continue
        index = len(query)
        for _ in range(struct.unpack('>H', data[6:8])[0]):
            while index < len(data) and data[index] and not data[index] & 0xc0:
                index += 1 + data[index]
            if index >= len(data):
                break
            index += 2 if data[index] & 0xc0 else 1
            if index + 10 > len(data):
                break
            kind, family, _, length = struct.unpack('>HHIH', data[index:index + 10])
            index += 10
            if kind == 1 and family == 1 and length == 4 and index + 4 <= len(data):
                return socket.inet_ntoa(data[index:index + 4])
            index += length
    raise SystemExit('cannot resolve ' + name)

def available_bytes():
    df = subprocess.check_output(['df', '-Pk', str(base)], text=True)
    return int(df.splitlines()[-1].split()[3]) * 1024

def run(name, command):
    started = time.monotonic()
    completed = subprocess.run(command)
    print(json.dumps(dict(step=name, exit_code=completed.returncode, wall_seconds=time.monotonic() - started,
        child_peak_rss_bytes_so_far=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024)), flush=True)
    completed.check_returncode()

count = int(os.environ['FLICKR_TRAIN_COUNT'])
cap = int(os.environ['FLICKR_MAX_NEW_BYTES'])
reserve = int(os.environ['FLICKR_RESERVE_BYTES'])
if not 1 <= count <= 2450 or cap < 0 or reserve < 0:
    raise SystemExit('invalid Flickr2K count or space budget')
attempt = os.environ['FLICKR_ATTEMPT']
if not re.fullmatch('[1-9][0-9]*', attempt):
    raise SystemExit('invalid Flickr2K attempt')
attempt_dir = prep / ('attempt-' + attempt)
cache = base / 'data/PixelShift200/cache-n7-native-1152-v2'
old = base / 'data/mixed-manifest-v2.json'
div = source / 'tools/route_b/data/div2k-sources.json'
root = base / 'data/Flickr2K'
receipt = root / f'receipt-train-{count}.json'
output = base / 'data' / f'mixed-manifest-v3-flickr-{count}.json'
candidate = attempt_dir / 'mixed-v3.json'
lock_path = prep / 'build.lock'
for path in (prep, attempt_dir, cache / 'manifest.json', old, div, root / 'HR', receipt, output,
             candidate, lock_path):
    scnet.checked_path(base, path)
with os.fdopen(os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), 'rb') as lock:
    info = os.fstat(lock.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SystemExit('invalid Flickr2K preparation lock')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if json.loads(old.read_text()).get('schema') != 'route-b-mixed-sources-v2':
        raise SystemExit('expected completed v2 mixed manifest')
    v2_bytes = old.read_bytes()
    free = available_bytes()
    needed = (0 if receipt.exists() else cap) + reserve + 64 * 1024**2
    if free < needed:
        raise SystemExit(f'insufficient quota space: df available {free}, need {needed}')
    print(json.dumps(dict(snapshot_sha256=sha, train_count=count, max_new_bytes=cap,
                          reserve_bytes=reserve, df_available_bytes=free)), flush=True)
    if not receipt.exists():
        api = urlsplit(flickr2k.URL).hostname
        cdn = 'cdn-lfs-cn-1.modelscope.cn'
        pipeline = r'''
curl --fail --show-error --silent --location --proto '=https' --max-time 3600 \
  --resolve "$1" --resolve "$2" "$3" |
  "$4" -B -I "$5" extract "$6" --train-count "$7" --max-new-bytes "$8"
'''
        run('download-extract', ['bash', '-o', 'pipefail', '-c', pipeline, 'flickr-stream',
            f'{api}:443:{resolve(api)}', f'{cdn}:443:{resolve(cdn)}', flickr2k.URL,
            python, str(tools / 'flickr2k.py'), str(root), str(count), str(cap)])
    run('verify-pngs', [python, '-B', '-I', str(tools / 'flickr2k.py'), 'verify', str(receipt)])
    run('build-v3', [python, '-B', str(tools / 'mixed.py'), str(base / 'data'), str(div), str(cache),
                     str(candidate), '--source-side', '1152', '--flickr2k-receipt', str(receipt)])
    v2, v3 = json.loads(v2_bytes), json.loads(candidate.read_bytes())
    if (v3.get('schema') != 'route-b-mixed-sources-v3'
            or list(v3['sources']) != [*v2['sources'], 'flickr2k']
            or [v3['sources'][family] for family in v2['sources']] != list(v2['sources'].values())
            or v3['schedules'] != v2['schedules'] or old.read_bytes() != v2_bytes):
        raise SystemExit('v3 differs from the frozen v2 source rows or schedule')
    if available_bytes() < reserve:
        raise SystemExit('reserved space no longer available')
    if output.exists():
        if output.read_bytes() != candidate.read_bytes():
            raise SystemExit('existing v3 differs from this attempt')
    else:
        with candidate.open('rb') as stream:
            os.fsync(stream.fileno())
        os.link(candidate, output, follow_symlinks=False)
        candidate.unlink()
        fd = os.open(output.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    print(json.dumps(dict(verified=True, mixed=str(output), mixed_sha256=scnet.hash_file(output),
        v2_sha256=hashlib.sha256(v2_bytes).hexdigest(), df_available_bytes=available_bytes(),
        sampling=v3['sampling_by_partition_and_side'])), flush=True)
PY
```

每次启动选择新的 `FLICKR_ATTEMPT`。执行前查看 `quota -s` 和 `df -h`。本挂载已核实 `df` 反映账户配额，驱动器另用字节精度检查。下载后核对日志的 `verified`、SHA、分区覆盖和 `exit.code`。

```bash
set -euo pipefail
umask 077
test "$(hostname)" = zz-login01
export FLICKR_BASE=/public/home/vonequinox/glasscam-training
export FLICKR_PY=/tmp/n7-data-v2-py312/bin/python
export FLICKR_PREP="$FLICKR_BASE/preparation/flickr2k-v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export FLICKR_SOURCE_SHA='<填写新纯路线 B 快照 SHA>'
export FLICKR_TRAIN_COUNT=1000 FLICKR_MAX_NEW_BYTES=5500000000 FLICKR_RESERVE_BYTES=4000000000
export FLICKR_ATTEMPT=1
[[ "$FLICKR_SOURCE_SHA" =~ ^[0-9a-f]{64}$ ]]
[[ "$FLICKR_ATTEMPT" =~ ^[1-9][0-9]*$ ]]
for path in /public /public/home /public/home/vonequinox "$FLICKR_BASE" \
  "$FLICKR_BASE/preparation" "$FLICKR_PREP"; do
  test -d "$path"
  test ! -L "$path"
done
test -x "$FLICKR_PY"
test -f "$FLICKR_PREP/prepare-flickr.py"
test ! -L "$FLICKR_PREP/prepare-flickr.py"
attempt="$FLICKR_PREP/attempt-$FLICKR_ATTEMPT"
mkdir "$attempt"
quota -s || true
df -h "$FLICKR_BASE"
set -o noclobber
exec 3> "$attempt/run.pid"
exec 4> "$attempt/run.log"
nohup bash -c '
  set -euo pipefail
  code=0
  "$FLICKR_PY" -B -I "$FLICKR_PREP/prepare-flickr.py" || code=$?
  set -o noclobber
  printf "%s\n" "$code" > "$1/exit.code"
  exit "$code"
' flickr-prepare "$attempt" < /dev/null >&4 2>&1 3>&- 4>&- &
printf '%s\n' "$!" >&3
exec 3>&- 4>&-
```

流式提取中断后从头接收压缩包。整流的固定发布 SHA-256 绑定 gzip CRC／ISIZE 和 tar 结束块，这些字段没有独立校验。整流通过后用硬链接逐张发布 PNG，目的文件已存在时发布失败。共享盘必须支持同一文件系统内的硬链接，不支持时会明确报错。

- **无回执，已有部分合格 PNG。** 用新的 attempt 重跑。匹配归档大小、SHA-256、PNG 结构及解码检查的已有 PNG 会复用。若重启或强制终止留下 `.incoming`，先核对 `run.pid` 和日志，确认下载与提取已停止，再执行下方恢复段。恢复持有准备锁和提取锁，只清理 `.incoming` 中符合白名单的普通文件，也能处理已经链接到正式位置但尚未移除暂存名的文件。
- **已有 PNG 校验失败。** 工具停止并报告文件名，保留该文件供人工核对。先处理文件完整性再重跑。若收据已发布，驱动器从 PNG 校验接续。扩大训练前缀时调整 `FLICKR_TRAIN_COUNT` 和新增字节上限，再使用新的 attempt。

```bash
set -euo pipefail
umask 077
test "$(hostname)" = zz-login01
export FLICKR_BASE=/public/home/vonequinox/glasscam-training
export FLICKR_PY=/tmp/n7-data-v2-py312/bin/python
export FLICKR_PREP="$FLICKR_BASE/preparation/flickr2k-v1"
export PYTHONDONTWRITEBYTECODE=1
export FLICKR_SOURCE_SHA='<填写本次使用的纯路线 B 快照 SHA>'
export FLICKR_ATTEMPT=1
[[ "$FLICKR_SOURCE_SHA" =~ ^[0-9a-f]{64}$ ]]
[[ "$FLICKR_ATTEMPT" =~ ^[1-9][0-9]*$ ]]
test -x "$FLICKR_PY"
snapshot="$FLICKR_BASE/sources/$FLICKR_SOURCE_SHA"
"$FLICKR_PY" -B -I - "$snapshot" <<'PY'
import fcntl, os, stat, sys
from pathlib import Path

base = Path('/public/home/vonequinox/glasscam-training')
prep = base / 'preparation/flickr2k-v1'
source = base / 'sources' / os.environ['FLICKR_SOURCE_SHA']
if (source != Path(sys.argv[1]) or base != Path(os.environ['FLICKR_BASE'])
        or prep != Path(os.environ['FLICKR_PREP'])):
    raise SystemExit('unexpected Flickr2K recovery path')
module = source / 'tools/route_b/scnet.py'
for prefix in (*reversed(module.parents), module):
    if stat.S_ISLNK(prefix.lstat().st_mode):
        raise SystemExit('controlled path is a symlink: ' + str(prefix))
sys.path.insert(0, str(module.parent))
import scnet
scnet.verify_snapshot(source, source.name)
sys.path.insert(0, str(module.parent / 'data'))
import flickr2k
attempt = scnet.checked_path(base, prep / ('attempt-' + os.environ['FLICKR_ATTEMPT']))
if not attempt.is_dir():
    raise SystemExit('missing Flickr2K attempt directory')
lock_path = scnet.checked_path(base, prep / 'build.lock')
with os.fdopen(os.open(lock_path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600), 'rb') as lock:
    info = os.fstat(lock.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SystemExit('invalid Flickr2K preparation lock')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    flickr2k.recover(base / 'data/Flickr2K')
PY
```
