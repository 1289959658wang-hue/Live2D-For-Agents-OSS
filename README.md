# Live2D-For-Agents (`.l2a`)

> **License Notice (`PolyForm Noncommercial License 1.0.0`)**:  
> This repository is released **strictly for noncommercial learning, academic research, and personal reference**. **Any commercial use (including internal commercial company use, commercial VTuber/livestream monetization, or paid products/services) is strictly prohibited.** See [LICENSE](./LICENSE).  
> *(Note: No character illustrations or proprietary character model assets are included in this repository.)*

**An end-to-end, 100% Agent-native, zero-authoring-GUI 2D puppet mathematical rigging engine, `.l2a` compiler, and multi-window Rust + `wgpu` real-time GPU runtime.**

Designed from scratch for AI Agents rather than human GUI clicking — unifying adaptive mesh generation, analytical & differentiable $C^\infty$ Bernstein-Bézier deformation, pendulum physics, compilation, and ultra-low-VRAM multi-window GPU rendering without proprietary `.moc3` SDKs or authoring editors.

---

## Three Bundled Core Pillars

1. **Mathematical Rigging & Solver Engine (`authoring/l2a_math/`)**
   - **Stage 1 Adaptive ArtMesh (`mesh_topology_v2.py`)**: Constrained Delaunay triangulation tracking both outer alpha contours and internal high-gradient line-art strokes with protective guard rings.
   - **Stage 2 Part-Separated Facial Morphs (`face_morph_v2.py`)**: Independent parabolic eyelid blink × crescent smile, 9-way eyeball perspective + pupil shrink, and 5-layer clipped oral cavity (`interior`, `teeth`, `tongue`, `upper_lip`, `lower_lip`) with tapered corners & chin clamping.
   - **Stage 3 Differentiable $C^\infty$ Bézier + $C^2$ Crown-Stitch Solver (`bezier_warp_solver.py`, `bezier_rig_runner.py`, `head_body_morph_v2.py`)**: Multi-group 9-keyform Bernstein-Bézier warp solver with in-loop quintic $C^2$ crown stitching and analytical 2×2 Jacobian Newton inversion (`InvTri == 0`).
   - **Stage 4 Pendulum ODE & Secondary Mesh Physics (`physics3_gen.py`, `physics_morph_v2.py`)**: 14-group damped pendulum ODE generator/validator, cantilever hair/cloth sway, Fuwa bounce, relative-angle N-bone LBS braid skinning, and 2D similarity-transform rigid surface riders.

2. **Zero-GUI `.l2a` Authoring, Compiler & Agent Skill (`authoring/l2a_author/` + `.agents/skills/l2a-model-pipeline/`)**
   - Packs visible PSD layers into premultiplied RGBA sprite atlases (`10px` pure-transparent gutter -> zero dark halos or neighbor bleed) and bakes flat binary `meshes.bin` + `deformers.bin` into a standalone `.l2a` bundle.
   - Ships with the ready-to-use **`l2a-model-pipeline`** Agent Skill (`Illustration -> Natural Split & Full Occlusion -> PSD Audit -> Mesh/Physics -> Multi-Angle Target GT -> Bézier Solve & GPU X-Ray Tuning -> .l2a`).

3. **Multi-Window Rust + `wgpu` Real-Time GPU Renderer (`runtime/` + `agent-sdk/`)**
   - **1-Window-Per-Model Isolation**: Spawns `1..N` models simultaneously inside one daemon process, each in its own independent OS window sharing ONE `wgpu` (DX12/Vulkan) device and deduplicated `Arc` texture atlases (~`32 MB` total GPU RAM).
   - **`--gpu low-power` Integrated GPU Support**: Runs cleanly on integrated graphics (`0.0 MB` discrete GPU VRAM), leaving 100% of discrete GPU VRAM free for local LLMs / TTS / vision models.
   - **Per-Model Independent Parameter Sources**: Priority-layered `ParameterBus` supporting `builtin_idle`, `rpc_channel`, `tcp_jsonl`, `udp_stream`, and `osc_vmc` with zero cross-talk.
   - **Smooth Critically-Damped Viewports**: Zero-jump mouse pan, cursor-anchored wheel zoom, smooth right-drag window glide, and center-preserving `Ctrl + Wheel` window resize.

---

## Repository Structure

```text
Live2D-For-Agents/
├── LICENSE                             # PolyForm Noncommercial License 1.0.0
├── COMMANDS.md                         # CLI & JSON-RPC command reference
├── .agents/skills/l2a-model-pipeline/  # End-to-end Agent rigging workflow skill & PSD preflight auditor
├── psd/                                # Local directory for layered .psd source files (gitignored)
├── examples/                           # Generic project.l2a.json & dual-window scene templates
├── spec/
│   ├── l2a_format_v1.md                # Open .l2a v1.0 ZIP+JSON+Binary specification
│   └── runtime_rpc.schema.json         # JSON-RPC 2.0 control protocol schema
├── authoring/
│   ├── pyproject.toml
│   ├── l2a_math/                       # Pure mathematical mesh, morph, physics & Bezier solver engines
│   ├── l2a_author/                     # Zero-GUI project CLI, atlas packer, morph baker & .l2a compiler
│   └── tests/test_math_and_compiler.py # Character-free synthetic math & compiler test suite
├── runtime/                            # Pure Rust + wgpu + winit + tokio workspace
│   └── crates/
│       ├── l2a-core/                   # .l2a loader, ParameterBus, Stage 2/3A/3B/4 deformer + ODE physics
│       ├── l2a-gpu/                    # wgpu renderer, clipping masks, smooth transforms, X-Ray metrics
│       └── l2a-daemon/                 # Multi-window daemon, JSON-RPC 2.0, TCP/UDP/OSC sources, viewport
├── agent-sdk/
│   └── l2a_client.py                   # Zero-dependency Python client (JSON-RPC 2.0 + TCP/UDP/OSC senders)
└── tests/
    └── test_multimodel_isolation.py    # Character-free synthetic multi-window isolation & GPU test
```

---

## Quick Start

### 1. Install Python Authoring Dependencies & Build Rust Runtime
```powershell
pip install -e ./authoring
cargo build --manifest-path runtime/Cargo.toml --release
cargo test  --manifest-path runtime/Cargo.toml --workspace --release
```

### 2. Compile a Layered `.psd` into a `.l2a` Bundle
```powershell
$env:PYTHONPATH = "$PWD/authoring"
python -m l2a_author.cli init `
  --model-id my_avatar `
  --psd psd/MyAvatar_Studio_v1_5760x8448.psd `
  --npz local_models/my_avatar/bezier_9keyforms.npz `
  --out local_models/my_avatar/project.l2a.json

python -m l2a_author.cli compile `
  --project local_models/my_avatar/project.l2a.json `
  --out build/my_avatar.l2a
```

### 3. Launch Smooth Live Viewport(s)
```powershell
# Single model window on integrated GPU (0 MB discrete VRAM):
.\runtime\target\release\l2a-daemon.exe serve `
  --gpu low-power `
  --model avatar_a=build/my_avatar.l2a

# Multiple independent model windows simultaneously:
.\runtime\target\release\l2a-daemon.exe serve `
  --gpu low-power `
  --model avatar_a=build/my_avatar.l2a `
  --model avatar_b=build/my_avatar.l2a
```
