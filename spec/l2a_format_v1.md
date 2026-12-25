# Live2D-For-Agents (`.l2a`) Open Format Specification v1.0

## Overview

`.l2a` is an open, patent-unencumbered, Agent-native 2D puppet runtime bundle format engineered for:
- **Zero-GUI Agent authoring & compilation** from pure-RGBA PSDs + optional artist keyform references.
- **Ultra-low VRAM & sub-millisecond evaluation** in Rust + `wgpu` (supports `--gpu low-power` on Intel iGPU for `0 MB` discrete VRAM usage).
- **Multi-model concurrent execution** with per-instance isolated parameter buses and independent physics states.
- **Exact parity with `Math-For-Live2D v2.0`**: Stage 1 structural ArtMeshes, Stage 2 baked facial morphs, Stage 3 20-group $C^\infty$ Bernstein-Bézier Warp Deformers with in-loop $C^2$ crown-cap stitch, and Stage 4 pendulum ODE dynamics (`InvTri == 0`).

## Archive Layout (`.l2a` ZIP Container)

```text
model.l2a (standard ZIP archive)
├── manifest.json         # Format metadata, canvas dims, atlas list, ordered layer stack
├── textures/
│   └── atlas_0.png       # Premultiplied RGBA sprite atlas (MaxRects packed, 4px bleed padding)
├── meshes.bin            # Little-endian binary rest vertices, atlas UVs, triangle indices
├── rig.json              # Parameter registry, Stage 2 morph table, Stage 3 Bezier/HeadBody, Stage 4 physics bindings
├── deformers.bin         # Little-endian packed f32 payload for Stage 2 deltas & Stage 3 Bezier control grids
├── physics.json          # Cubism-5-compatible Version 3 pendulum chain ODE config
├── expressions.json      # Named parameter expression presets + fade durations
└── motions.json          # Procedural idle motion configuration
```

## Binary Layouts

### `meshes.bin`
| Offset | Type | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `[u8; 4]` | `magic` | ASCII `"L2AM"` |
| `4` | `u32` | `version` | `1` |
| `8` | `u32` | `total_verts` | Sum of `vertex_count` across all layers |
| `12` | `u32` | `total_indices` | Sum of `index_count` (`3 * tris`) across all layers |
| `16` | `f32[total_verts * 2]` | `rest_xy` | Interleaved `(x, y)` in canvas Y-down pixel space `[0..W, 0..H]` |
| `...` | `f32[total_verts * 2]` | `atlas_uv` | Interleaved `(u, v)` normalized `[0..1, 0..1]` in assigned atlas |
| `...` | `u32[total_indices]` | `indices` | Layer-local vertex indices `0..vertex_count-1`, positive Y-down winding |

### `deformers.bin`
| Offset | Type | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `[u8; 4]` | `magic` | ASCII `"L2AD"` |
| `4` | `u32` | `version` | `1` |
| `8` | `u32` | `total_floats` | Total number of `f32` scalars |
| `12` | `f32[total_floats]` | `payload` | Contiguous slices addressed by `(offset, count)` in `rig.json` |

## Runtime Evaluation Order (Per Model Instance, Per Frame)

1. **ParameterBus Resolution**: Merge per-instance priority-layered parameter sources (`builtin_idle`, `tcp_jsonl`, `udp_stream`, `osc_vmc`, `rpc_channel`, `expressions`) with exponential smoothing and TTL decay.
2. **Stage 4 Pendulum ODE Step**: Advance model's isolated pendulum chains (`dt`) -> physics output parameters (`ParamHairFront`, `ParamHairSideL/R`, `ParamHairAhoge`, `ParamBraid*`, `ParamSkirt`, `ParamRobe*`, `ParamAccessory1`, `ParamEyeJiggle*`).
3. **Stage 2 Baked Facial Morphs** (rest space): Apply Eye Open × Smile, 9-way Eyeball Gaze + Pupil Form, Brow Y, and Pro 5-Layer Mouth (3×3 `OpenY × Form` + 5 vowel channels).
4. **Stage 4 Mesh Physics** (rest space): Apply cantilever S-wave, asymmetric radial fuwa, 7-bone 2D LBS skinning, eye jiggle, and rigid cursor-host physics carry.
5. **Stage 3A Head X/Y ($C^\infty$ Bézier Warp)**: Evaluate 4-corner bilinear interpolation of 9 keyforms (`UL, U, UR, L, C, R, DL, D, DR`) in active `(ParamAngleX, ParamAngleY)` quadrant -> exact damped Newton forward inversion (`< 1e-6`) with in-loop $C^2$ crown-cap stitch.
6. **Stage 3B Head Z + Body XYZ + Breath + Rigid Riders + Anti-Fold (`InvTri == 0`)**: Apply Head Z roll, Body X/Y/Z, breathing lift, rigid snap-button similarity carry, and triangle orientation guard.
7. **GPU Render (`wgpu`)**: Upload deformed vertices, composite premultiplied RGBA layers in draw order with single-target clipping mask and exact `NORMAL / MULTIPLY / ADD` blend states.
