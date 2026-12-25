# Stage 4, 5 & 6 Reference: Nano Banana GT Generation, Differentiable Bézier Solver & Hostile Tuning Loop

## 1. Generating 6-Pose Benchmark Target GT Frames with Nano Banana

Feed the clean `1024×1024` rest head crop (`Center (0, 0)` on pure white `#FFFFFF` background) as reference to `image-generator` (**Nano Banana**) in 6 parallel subagent calls:

| Key | `(AngleX, AngleY)` | 3D Perspective Prompt Essentials |
| :--- | :--- | :--- |
| **`UL`** | `(-30°, +30°)` | Head turned `30°` to viewer's left and tilted `30°` upward. Camera looks slightly from below: chin lifts, under-chin-to-neck plane opens slightly, viewer's right cheek shows fuller 3/4 curvature, viewer's left cheek foreshortens, hair crown shifts down-right in perspective. Keep torso/shoulders facing forward. Pure `#FFFFFF` background, exact line art & shading style. |
| **`UR`** | `(+30°, +30°)` | Mirror of `UL`: head turned `30°` to viewer's right and tilted `30°` upward. |
| **`L`** | `(-30°, 0°)` | Pure horizontal `30°` yaw to viewer's left. Far eye (viewer's left) foreshortens horizontally, nose dot shifts left of centerline, near ear (viewer's right) reveals naturally, far side-hair tucks behind cheek while near front/side locks cover rear hair shadow. Torso stays frontal. |
| **`R`** | `(+30°, 0°)` | Mirror of `L`: pure horizontal `30°` yaw to viewer's right. |
| **`DL`** | `(-30°, -30°)` | Head turned `30°` to viewer's left and pitched `30°` downward (high camera angle). Upper cranium/hair dome expands in view, bangs sweep lower over eyes, **lower cheeks and jawline taper/narrow naturally in 3D perspective** (never wide/squashed!), chin tucks over neck. |
| **`DR`** | `(+30°, -30°)` | Mirror of `DL`: head turned `30°` to viewer's right and pitched `30°` downward. |

> **Tip for Pitch-Down (`DL`/`DR`) Consistency**: If freehand generation drifts in head scale, render the initial analytic 3D-projected rig pose first as a structural pose scaffold for Nano Banana while instructing it to draw clean artist-grade perspective lines & occlusion!

---

## 2. Differentiable $C^\infty$ Bernstein-Bézier + In-Loop $C^2$ Crown-Stitch Solver

- **20 Part-Specific Bézier Control Grids** (`face_core`, `ear_L/R`, `hair_cap`, `hair_bangs_C/L/R`, `hair_side_L/R_*`, `hair_back_*`, `neck`, `collar_*`):
  - Bilinear quadrant interpolation across the 9 keyforms `(AngleX ∈ {-30, 0, +30}) × (AngleY ∈ {-30, 0, +30})`.
  - **In-Loop $C^2$ Crown Stitch**: `hair_bangs_*` and `hair_side_*` blend smoothly (`quintic smoothstep`) into `hair_cap`'s deformation field near the top crown (`lock_y_norm`), solved via exact 9-step 2×2 analytical Jacobian Newton inversion so hair roots NEVER detach or form a V-notch at the top of the head!
  - Multi-term loss: RGBA photometric L1 + Silhouette mask L2 + Sobel edge alignment + Laplacian smoothness + Jacobian determinant barrier (`det J > 0` -> guarantees `InvTri == 0`).

---

## 3. Hostile Visual QA Symptom → Root-Cause Tuning Table

When inspecting `rust_gpu_6pose_xray.png` and `rust_gpu_400pct_zoom.png`, apply targeted structural fixes:

| Observed Visual Defect | True Root Cause | Exact Structural Fix |
| :--- | :--- | :--- |
| **Lower face looks chubby/flat/pinched on Pitch-Down (`D`, `DL`, `DR`)** | Orthographic Y-compression without 3D perspective jaw taper (even a 1–2% pixel offset ruins anime facial appeal!). | Narrow lower-cheek/jaw Bézier control columns inward by a few pixels on `-30°` pitch keyforms; verify directly on Red/Cyan X-Ray overlay. |
| **Cheek looks "scooped out" / concave dent** | Excessive inward pull on mid-cheek control points or aggressive contour loss weight. | Increase Laplacian/membrane stiffness on `face_core` mid-rows and pull upper-cheek control points slightly outward (`2–5 px`). |
| **Rear hair dark base leaks out at side silhouette on Yaw (`L`, `R`)** | Front/side hair compressed too aggressively horizontally, exposing `hair_back` underneath. | Reduce horizontal compression / push near-side front & side hair outer control column slightly outward so it naturally covers `hair_back` shadow. |
| **Ear completely hidden behind cheek on Yaw** | Ear parallax X shift smaller than cheek shift. | Pull the visible ear outer rim `3–6 px` outward on the corresponding yaw keyform to match official Live2D reference reveal. |
| **Seam / cut edge visible at neck-collar or hair root on Pitch-Up (`UL`, `U`, `UR`)** | Incomplete occlusion painting in source PSD (`psd/`). | Repaint full extended neck cylinder / full crown-to-tip hair layer in the PSD and recompile — never over-stretch mesh triangles to cover missing art! |
| **Collar double-layer misalignment** | Front and back collar assigned incompatible deformer groups or static residual pixels left on torso layer. | Clean residual static pixels in PSD and bind `collar_front` / `collar_back` to coherent neck-base deformer weights. |
