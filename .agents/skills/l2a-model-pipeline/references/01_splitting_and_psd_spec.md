# Stage 1 & 2 Reference: Natural Layer Splitting, Full-Occlusion Repainting & PSD Spec

## 1. Fatal Splitting Mistakes to Avoid

1. **NEVER Hard-Cut by Bounding Box / Script Mask Alone**:
   - Script-only alpha cuts leave jagged staircase pixels, color halos from neighboring strokes, and truncated line endings.
   - Always split along **natural anatomical & strand contours** using `image-generator` (**Nano Banana**) on high-contrast solid chroma backgrounds (`#00FF00` green or `#FF00FF` magenta, choosing whichever color does not appear on the part!).
2. **NEVER Paint "Just Enough Not to Show at Rest"**:
   - Under `±30°` yaw/pitch + pendulum physics sway, any half-painted hidden region WILL expose a raw cut seam!
   - **Mandatory Full-Occlusion Repainting Targets**:
     - `hair_back_inner`, `hair_back_L`, `hair_back_R`: Must grow continuously **all the way from the top crown** down to the tips (forming a complete rear hair dome behind the head & neck).
     - `face_base`: Complete smooth skin oval up across the entire forehead (zero bang outlines baked into `face_base`!).
     - `neck`: Full vertical cylinder extending well up behind `face_base` (including under-chin transition!) and well down behind the inner shirt/collar.
     - `hoodie_hood_back` / `collar_back` vs `collar_front`: Continuous wrap-around back collar behind `neck`, separate from the front collar in front of `neck`, eliminating double-layer collar drift or gaps on head pitch-up.
     - `eye_L_sclera` / `eye_R_sclera`: Clean complete almond eye-white shapes without iris/lash baked in.

---

## 2. Canonical Bottom-to-Top Layer Stack (61-Layer Studio Reference)

Layers in the `.psd` are ordered bottom (drawn first / farthest back) to top (drawn last / closest to viewer):

1. **Rear Hair**: `hair_back_inner`, `hair_back_L`, `hair_back_R`
2. **Rear Outfit / Hood**: `hoodie_hood_back`, `jacket_back`
3. **Legs & Footwear**: `leg_L`, `leg_R`, `sock_L`, `sock_R`, `shoe_L`, `shoe_R`
4. **Lower Torso**: `skirt` (or pants/shorts), `pendant_accessory`
5. **Neck & Clipped Shadow**:
   - `neck` (base)
   - `neck_shadow` (`blend_mode = Multiply`, **`clipping = True`** -> clips strictly to `neck`!)
6. **Torso & Sleeves**:
   - `inner_shirt`, `hoodie_body`, `hoodie_pocket`, `hoodie_drawstring_L/R`
   - `jacket_sleeve_L/R`, `hand_L/R`, `jacket_panel_L/R`, `jacket_collar_L/R`, `snap_button_L/R` (rigid riders!)
   - `hoodie_collar_front`
7. **Ears**: `ear_L`, `ear_R` (tucked behind `face_base` with subtle outer rim reveal on yaw)
8. **Face Base & Clipped Face Overlays**:
   - `face_base` (base)
   - `blush_L`, `blush_R` (`Normal`, **`clipping = True`** -> clips to `face_base`)
   - `bangs_shadow_mul` (`blend_mode = Multiply`, **`clipping = True`** -> clips to `face_base`! Never bake static hair shadow onto `face_base`, or it won't sway with the bangs!)
   - `nose_dot`
9. **5-Layer Clipped Mouth**:
   - `mouth_interior` (base oral cavity)
   - `mouth_tongue` (**`clipping = True`** -> clips to `mouth_interior`)
   - `mouth_teeth` (**`clipping = True`** -> clips to `mouth_interior`)
   - `mouth_upper_lip`, `mouth_lower_lip` (crisp stroke lines with sharp anime corners)
10. **Left & Right Eyes (Symmetric Independent Stacks)**:
    - `eye_L_sclera` (base)
    - `eye_L_iris` (**`clipping = True`** -> clips to `eye_L_sclera`)
    - `eye_L_pupil` (**`clipping = True`** -> clips to `eye_L_sclera`)
    - `eye_L_highlight` (unclipped or clipped crisp specular highlight)
    - `eye_L_lash_lower`, `eye_L_lash_upper`, `eye_L_eyelid_crease`
    - *(Repeat identically for `eye_R_*`)*
11. **Brows**: `brow_L`, `brow_R`
12. **Side Hair & Braids**:
    - `hair_side_L_outer`, `hair_side_L_inner`, `hair_side_braid_L`
    - `hair_side_R_outer`, `hair_side_R_inner`
13. **Front Bangs, Crown & Hair Accessories**:
    - `hair_bangs_L`, `hair_bangs_R`, `hair_bangs_C`
    - `hair_accessory_cursor` (rigid surface rider anchored to host hair neighborhood!)
    - `hair_ahoge` (top antenna strand anchored at crown)

---

## 3. Chroma Despill & Rest-Pose Reassembly Gate

- After extracting a part from Nano Banana's solid `#00FF00` / `#FF00FF` background:
  - Estimate foreground alpha cleanly at anti-aliased stroke edges and neutralize green/magenta color spill (`g = min(g, max(r, b))` for green chroma) so premultiplied `(r*a, g*a, b*a, a)` has **zero neon fringe**.
  - Remove disconnected 1–4px dust islands (`scipy.ndimage.label`).
- **Rest Reassembly Parity**:
  - Compositing all visible PSD layers in exact bottom-to-top order at rest MUST match the master illustration without missing hair shadows, shifted accessories, or double-darkened seams.
