# Live2D-For-Agents 命令速查手册

> 适用于 **Windows PowerShell 5.1+**（Linux / macOS 将反斜杠与 `.exe` 替换即可）。所有命令默认在仓库根目录下执行。

---

## 1. 环境安装与 Rust 编译

```powershell
# 1. 安装 Python 数学算法与编译器依赖
pip install -e ./authoring

# 2. 运行 Rust 核心单元测试（贝塞尔求逆 / 参数总线隔离 / 平滑防跳变）
cargo test --manifest-path runtime/Cargo.toml --workspace --release

# 3. 编译发布版 GPU 守护程序
cargo build --manifest-path runtime/Cargo.toml --release
```

编译产物位于：`.\runtime\target\release\l2a-daemon.exe`

---

## 2. 启动模型窗口（`serve`）

### 2.1 单模型单窗口启动（默认优先核显，`0 MB` 独显占用）

```powershell
.\runtime\target\release\l2a-daemon.exe serve `
  --gpu low-power `
  --model avatar=build/my_avatar.l2a
```

### 2.2 多模型并发启动（一模型一独立窗口，共享同一份 GPU 图集）

```powershell
# 方式 A：命令行直接传多个 --model（自动并排弹出多个独立窗口）
.\runtime\target\release\l2a-daemon.exe serve `
  --gpu low-power `
  --model avatar_a=build/my_avatar.l2a `
  --model avatar_b=build/my_avatar.l2a

# 方式 B：通过场景 JSON 精确指定各窗口位置、背景色与独立参数源
.\runtime\target\release\l2a-daemon.exe serve `
  --gpu low-power `
  --scene examples/scene_dual_template.json
```

### 2.3 无头后台守护模式（不弹窗口，仅提供 JSON-RPC 与离屏 GPU 诊断渲染）

```powershell
.\runtime\target\release\l2a-daemon.exe serve `
  --headless `
  --gpu low-power `
  --rpc 127.0.0.1:23100
```

---

## 3. 窗口平滑交互操作（零跳变）

| 操作 | 效果 |
| :--- | :--- |
| **鼠标左键拖拽** | 平滑拖动当前窗口内的模型位置 |
| **鼠标滚轮** | 以鼠标指针为中心平滑缩放当前窗口内的模型 |
| **鼠标右键拖拽** | 平滑移动当前操作系统窗口位置 |
| **`Ctrl + 滚轮`** 或 **`Alt + 滚轮`** | 以当前窗口中心为基准平滑缩放窗口尺寸 |
| **`R` 键** | 将当前窗口内的模型平滑复位到初始位置与大小 |
| **`Esc` 键** 或 **点击关闭 `×`** | 仅关闭当前窗口并卸载其模型（关闭最后一个窗口时退出守护进程） |

---

## 4. Python Agent SDK 实时控制与多源驱动

```powershell
$env:PYTHONPATH = "$PWD/agent-sdk"
python -c @"
from l2a_client import L2aClient, TcpJsonlSender, UdpParamSender, OscParamSender

with L2aClient('127.0.0.1', 23100) as c:
    c.spawn(
        instance_id='avatar_new',
        model_path='build/my_avatar.l2a',
        window={'x': 120, 'y': 90, 'width': 560, 'height': 820, 'bg_rgba': [24, 26, 32, 255]},
        sources=[{'source_id': 'idle', 'kind': 'builtin_idle', 'priority': 10, 'seed': 42}],
    )
    c.set_params('avatar_new', {'ParamAngleX': -20.0, 'ParamAngleY': 12.0, 'ParamMouthForm': 0.9})
    c.set_expression('avatar_new', 'happy', weight=0.85, fade_ms=200)
    c.configure_window(window_id='avatar_new', x=260, width=640, smooth_tau_ms=80)
"@
```

---

## 5. PSD 质检与 `.l2a` 模型编译（Zero-GUI CLI）

```powershell
$env:PYTHONPATH = "$PWD/authoring"

# 1. PSD 图层品红底孤立质检与静止拼回校验
python .agents/skills/l2a-model-pipeline/scripts/audit_psd_layers.py `
  --psd psd/MyAvatar_Studio_v1_5760x8448.psd `
  --out-dir build/psd_audit

# 2. 初始化工程配置 project.l2a.json
python -m l2a_author.cli init `
  --model-id my_avatar `
  --psd psd/MyAvatar_Studio_v1_5760x8448.psd `
  --npz local_models/my_avatar/bezier_9keyforms.npz `
  --out local_models/my_avatar/project.l2a.json

# 3. 并行求解可微 C^∞ 贝塞尔 9 键网格（需在 project.l2a.json 配置 gt_targets）
python -m l2a_author.cli solve-gt `
  --project local_models/my_avatar/project.l2a.json `
  --workers 3

# 4. 编译生成独立 .l2a 模型包并校验完整性
python -m l2a_author.cli compile `
  --project local_models/my_avatar/project.l2a.json `
  --out build/my_avatar.l2a

python -m l2a_author.cli inspect-bundle build/my_avatar.l2a
```

---

## 6. 离屏诊断渲染与自动化测试

```powershell
# 单帧离屏诊断渲染（beauty | wireframe | layer_owner | magenta_stress | xray）
.\runtime\target\release\l2a-daemon.exe render `
  --m2d build/my_avatar.l2a `
  --out build/diag_wireframe.png `
  --mode wireframe --roi head --gpu low-power

# 全量 9 轴 + 6 姿态 GT 红青 X-Ray + 400% 放大验收套件
.\runtime\target\release\l2a-daemon.exe audit-parity `
  --m2d build/my_avatar.l2a `
  --gt-dir local_models/my_avatar/gt_frames `
  --out-dir build/gpu_audit `
  --gpu low-power

# 运行不依赖任何私有角色资产的合成几何测试套件
python authoring/tests/test_math_and_compiler.py
python tests/test_multimodel_isolation.py
```
