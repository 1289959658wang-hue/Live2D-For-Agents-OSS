# Stage 3 Reference: Part-Specific ArtMesh Topology, Facial Morphs & Pendulum Physics

## 1. Stage 1 ArtMesh Topology Laws

- **Never triangulate only the outer silhouette**: An outer-contour-only mesh collapses internal line art (hair partings, clothing folds, collar seams) into straight chords that kink and dent during deformation.
- **Part-Adaptive Triangulation**:
  - Detect BOTH outer alpha boundary AND internal high-gradient line-art ridges; place Steiner vertices along internal strokes before Constrained Delaunay / quality triangulation.
  - Add a **4–6px external guard ring** around tight layer alpha bounds so anti-aliased outer pixels never clip.
  - **Atlas Padding Rule**: Pack premultiplied RGBA sprites with **`atlas_pad >= 10` px** pure `(0,0,0,0)` transparent gutter and clamp local pixel UVs strictly within `[-(pad-1), w+(pad-1)]` -> **zero neighbor bleed, zero dark halos**.
  - Target `min_layer_alpha_coverage >= 99.5%`.

---

## 2. Stage 2 Part-Separated Facial Morph Laws

Never apply a single generic 2D scale box to eyes or mouths!

### Eyes (Per-Subpart Adapted Formulas)
- `eye_*_lash_upper`: Drives along a smooth parabolic eyelid arch downward toward `lash_lower` as `EyeOpen: 1.0 -> 0.0`; bends upward into a crescent `^` curve as `EyeSmile: 0.0 -> 1.0` without crushing stroke thickness!
- `eye_*_sclera`: Upper boundary tracks `lash_upper` arch cleanly so zero white sclera leaks above the upper lash at any `(EyeOpen, EyeSmile)` combination.
- `eye_*_lash_lower` & `eyelid_crease`: Subtle upward follow-through on blink/smile (`15–30%` of upper lash travel), avoiding over-compression distortion.
- `eye_*_iris` & `pupil`: 9-way `(EyeBallX, EyeBallY)` perspective translation + mild foreshortening near sclera corners + radial `EyeBallForm` (`-1..0`) surprised pupil shrink.

### Pro 5-Layer Mouth (`3×3` `OpenY × Form` + 5 Vowels `A/I/U/E/O`)
- `mouth_upper_lip` & `mouth_lower_lip`: Separate into upper arch and lower U/V cup while keeping **left/right mouth corners sharp and tapered** (never rounded sausage corners!).
- `mouth_interior`: Expands smoothly behind the parted lip lines.
- `mouth_teeth`: Visible upper tooth row emerging cleanly inside `mouth_interior` on medium/wide open (`OpenY > 0.25`, `VowelA`, `VowelI`, `VowelE`).
- `mouth_tongue`: Rounded lower cavity fill clipped strictly inside `mouth_interior`.
- **Chin Clamp**: Clamp lower mouth/cavity vertices strictly above the deformed `face_base` chin contour so wide-open mouths on pitch-down NEVER poke below the chin!

---

## 3. Stage 4 Calibrated Pendulum ODE & Secondary Mesh Physics

- **14-Group Cubism-Calibrated Pendulum Chain (`physics3.json`)**:
  - Two-stage hair pendulums (`hair_front`, `hair_side`, `hair_back`) + vertical `fuwa` bounce pendulums + `ahoge` + `braid_l` (7-particle chain) + `robe` + `skirt` + `accessory_pendant` + `eye_jiggle`.
  - Validate stability (`ode_ok == true`, `nan_count == 0` over 4s @ 60Hz).
- **CRITICAL 7-Bone Braid Skinning Rule (`Param_Angle_Rotation_1..7_BraidL`)**:
  - Multi-bone `Angle` outputs in `physics3.json` already specify `Scale` in **degrees** (`10.0 .. 30.0`).
  - Each bone output MUST use the **relative angle between segment `i` and parent segment `i-1`** (`atan2(dx_i, dy_i) - atan2(dx_{i-1}, dy_{i-1})`), clamped to `±14°` per joint and `±24°` cumulative FK bend — NEVER multiply degree-scaled bone outputs by `18×` or use absolute angle from vertical, or rapid head turns will whip the braid horizontally across the face!
- **Rigid Surface Riders (`cursor` hairpin, `snap_button_L/R`)**:
  - Rigid accessories must NOT stretch like rubber under a soft Bézier grid! Fit a **2D Similarity Transform (rigid rotation + uniform scale + translation)** from the `K` nearest host vertices on the deformed parent layer so pixel-art hairpins and metal buttons stay geometrically crisp!
