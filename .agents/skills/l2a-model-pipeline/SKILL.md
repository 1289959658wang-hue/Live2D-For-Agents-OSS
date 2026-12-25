---
name: l2a-model-pipeline
description: >-
  End-to-end Agent-native 2D character model production pipeline for Live2D-For-Agents (.l2a).
  Use this skill whenever the user wants to turn a character illustration into a rigged 2D puppet,
  split or repaint character layers into a PSD, assemble or audit a rigging PSD in psd/, compute
  part-specific ArtMesh topology and pendulum physics, generate Nano Banana multi-angle Ground Truth
  (GT) target frames, solve or tune C-infinity Bezier deformations via X-Ray / 400% visual comparison
  until strictly matching target GT, or compile and verify a .l2a bundle in l2a-daemon.
---

# Live2D-For-Agents (`.l2a`) End-to-End Model Production Pipeline

This skill codifies the complete, zero-GUI Agent workflow from a static character illustration to a GPU-verified `.l2a` puppet running on **`Live2D-For-Agents`**.

```text
Prepared Illustration
  └─► Stage 1: Natural Contour Layer Splitting & Full-Occlusion Repainting (Nano Banana)
  └─► Stage 2: Layered PSD Assembly in psd/ & Hostile #FF00FF Layer Audit
  └─► Stage 3: Part-Specific ArtMesh Topology + Stage 2 Facial Morphs + Stage 4 Pendulum Physics
  └─► Stage 4: Nano Banana 6-Pose Benchmark Target GT Generation (UL, UR, L, R, DL, DR)
  └─► Stage 5: Differentiable C^∞ Bézier + C^2 Crown-Stitch Solve & Rust GPU X-Ray Comparison
  └─► Stage 6: Adversarial Visual QA & Iterative Refinement Loop Until Strict GT Match
  └─► Stage 7: Final .l2a Bundle Freeze & Multi-Window Live Viewport Verification
```

---

## Core Non-Negotiable Principles

1. **Zero Hard Cuts & Complete Anatomical Occlusion**: Never slice parts with geometric boxes or paint "just enough not to show". Hidden surfaces (`face_base` forehead, `hair_back` from crown, `neck` cylinder into collar/chin, back collar) MUST be painted as complete shapes.
2. **Part-Specific Algorithms Over Generic Templates**: Hair locks, sclera/iris/lashes, 5-layer clipped mouth (with teeth & tongue), rigid accessories, and multi-layer clothing deform by distinct physical/geometric laws — never force one generic warp onto every part.
3. **Adversarial Multimodal Visual QA Over Blind Metrics**: Never declare "1%–2% numerical error is fine". A 1% numerical discrepancy on the jawline or cheek makes the face look pinched or scooped out. Always inspect **Anaglyph X-Ray overlays**, **400% extreme zooms**, **`layer_owner`**, and **`#FF00FF` `magenta_stress`** via `read_file` from a hostile critic's perspective.
4. **Integrated GPU VRAM Discipline**: Pass `--gpu low-power` to `l2a-daemon` so rendering runs on integrated graphics (`0.0 MB` discrete GPU VRAM).

---

## Step-by-Step Workflow

### Stage 1: Natural Layer Splitting & Full-Occlusion Repainting (`立绘 → 拆分补画`)

Read [01_splitting_and_psd_spec.md](./references/01_splitting_and_psd_spec.md) before splitting any new character.

1. Survey the prepared illustration (`read_file`) to map every natural silhouette & internal line-art boundary: hair locks (bangs C/L/R, inner/outer side hair, braids, ahoge, back hair), eyes (L/R sclera, iris, pupil, highlight, upper/lower lashes, crease, brows), 5-layer mouth, face base + ears + neck, and multi-layer outfit/accessories.
2. Delegate part extraction and occlusion completion in parallel batches to the `image-generator` (**Nano Banana**) subagent on solid chroma backgrounds (`#00FF00` or `#FF00FF`), following the full-occlusion rules in [01_splitting_and_psd_spec.md](./references/01_splitting_and_psd_spec.md).
3. Extract clean straight-alpha RGBA layers (despill chroma edges, remove floating pixel islands, preserve crisp line art).

### Stage 2: PSD Assembly in `psd/` & Hostile Layer Preflight (`→ psd/`)

1. Assemble all layers in canonical bottom-to-top painter's order (with `clipping` flags and `MULTIPLY` shadow layers `bangs_shadow_mul` / `neck_shadow`) and save to `psd/<ModelID>_Studio_v1_<WxH>.psd`.
2. Run the skill's PSD preflight auditor:
   ```powershell
   python .agents/skills/l2a-model-pipeline/scripts/audit_psd_layers.py `
     --psd psd/<ModelID>_Studio_v1_<WxH>.psd `
     --out-dir build/psd_audit_<ModelID> `
     --ref-image path/to/original_illustration.png
   ```
3. **Mandatory Visual Gate (`read_file`)**:
   - Inspect every `#FF00FF` isolated layer sheet: verify **zero** hard cuts, **zero** broken/dirty alpha fringes, and **complete** crown-to-tip / forehead / neck occlusion.
   - Inspect the rest-pose reassembly diff heatmap: reassembling the PSD at rest MUST match the original illustration (including hair & neck shadows!).

### Stage 3: ArtMesh Topology, Facial Morphs & Pendulum Physics (`→ 网格、物理计算`)

Read [02_mesh_morph_and_physics.md](./references/02_mesh_morph_and_physics.md) for mesh density, Stage 2 morphs, and Stage 4 physics laws.

1. Initialize the declarative project IR (`local_models/<model_id>/project.l2a.json`):
   ```powershell
   $env:PYTHONPATH = "$PWD/authoring"
   python -m l2a_author.cli init `
     --model-id <model_id> `
     --psd psd/<ModelID>_Studio_v1_<WxH>.psd `
     --npz local_models/<model_id>/<model_id>_bezier_9keyforms.npz `
     --out local_models/<model_id>/project.l2a.json
   ```
2. Build initial `.l2a` bundle and verify Stage 1 mesh & Stage 2/4 baked tables:
   - `inspect-bundle` must report `status: "VALID"`, single premultiplied atlas (`atlas_pad >= 10`), and stable 14-group pendulum ODE (`nan_count == 0`).
   - Render `wireframe` and facial expression previews via `l2a-daemon render` and visually inspect (`read_file`).

### Stage 4: Nano Banana Benchmark Target GT Generation (`→ nano banana 生成基准目标`)

Read [03_gt_generation_and_solver.md](./references/03_gt_generation_and_solver.md) for exact 3D perspective prompts and scaffold rules.

1. Render the clean `1024×1024` rest head crop (`roi_sq`) on white background as the identity reference.
2. Launch parallel `image-generator` (**Nano Banana**) subagents to generate the **6 canonical 3D-perspective target GT frames** (`1024×1024`): `UL (-30,+30)`, `UR (+30,+30)`, `L (-30,0)`, `R (+30,0)`, `DL (-30,-30)`, `DR (+30,-30)`.
3. **Mandatory GT Visual Audit (`read_file`)**: Verify consistent line weight, true 3D perspective foreshortening, and clean hair dome volume before registering `"gt_targets"` in `project.l2a.json`.

### Stage 5: Differentiable Bézier Solve & GPU X-Ray Comparison (`→ 对比`)

1. Solve the 20-group $C^\infty$ Bernstein-Bézier + in-loop $C^2$ crown-stitch 9-keyform table and compile `.l2a`:
   ```powershell
   $env:PYTHONPATH = "$PWD/authoring"
   python -m l2a_author.cli solve-gt --project local_models/<model_id>/project.l2a.json --workers 3
   python -m l2a_author.cli compile  --project local_models/<model_id>/project.l2a.json --out build/<model_id>.l2a
   ```
2. Run the full Rust + `wgpu` parity & diagnostic suite:
   ```powershell
   .\runtime\target\release\l2a-daemon.exe audit-parity `
     --m2d build/<model_id>.l2a `
     --gt-dir local_models/<model_id>/gt_frames `
     --out-dir build/audit_<model_id> `
     --gpu low-power
   ```
3. **Inspect ALL 5 diagnostic sheets via `read_file`**: `rust_gpu_6pose_xray.png`, `rust_gpu_9axis_grid.png`, `rust_gpu_400pct_zoom.png`, `rust_gpu_stage2_expr.png`, and `rust_gpu_diagnostics.png`.

### Stage 6: Iterative Refinement Until Strict GT Match (`→ 逐步调整直到和目标值匹配`)

Consult the symptom-to-fix table in [03_gt_generation_and_solver.md](./references/03_gt_generation_and_solver.md). Repeat **Diagnose → Fix Root Cause → Re-solve/Re-compile → Re-audit (`audit-parity` + `read_file`)** until EVERY gate passes:
1. `max_inverted_tris == 0` across all 9 head axes, Stage 2 expressions, and full-body poses.
2. 6-pose Artist GT `mean_rgb_mae <= 10.5` AND `mean_sil_iou_pct >= 92.5%`.
3. **Visual Zero-Defect Sign-off (`read_file` at 400% zoom & X-Ray)**: Clean Red/Cyan contour alignment, smooth $C^2$ crown dome, zero `#FF00FF` interior tear holes, and zero drift on previously passing poses.

### Stage 7: Final `.l2a` Freeze & Live Multi-Window Smoke Test

1. Run `python -m l2a_author.cli inspect-bundle build/<model_id>.l2a` (`status: "VALID"`).
2. Smoke-test the live smooth critically-damped viewport:
   ```powershell
   .\runtime\target\release\l2a-daemon.exe serve `
     --gpu low-power `
     --model <model_id>=build/<model_id>.l2a `
     --auto-exit-ms 2000
   ```
