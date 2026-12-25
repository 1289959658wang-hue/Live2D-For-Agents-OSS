"""Stage 2 Facial Morph Baker, Stage 3 C^inf Bezier Packer & Stage 4 Physics Binder for `.l2a`.

Compiles all Math-For-Live2D v2.0 parametric deformations into a compact flat `f32` `deformers.bin`
buffer + JSON descriptor (`rig.json`) so the Rust runtime (`l2a-core`) evaluates EVERY stage
model-agnostically with pixel-level parity in < 0.3 ms/frame.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import numpy as np

from l2a_author.engine_bridge import bws, fm2, hb2, pm2, rr2


class FloatArena:
    """Append-only contiguous float32 arena returning `(offset, count)` handles into `deformers.bin`."""

    def __init__(self) -> None:
        self._chunks: List[np.ndarray] = []
        self._offset: int = 0

    def push(self, arr: np.ndarray) -> Tuple[int, int]:
        flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
        off = self._offset
        cnt = int(flat.size)
        self._chunks.append(flat)
        self._offset += cnt
        return off, cnt

    def build(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(self._chunks).astype(np.float32)


def bake_rig_data(
    layers: List[rr2.RigLayer],
    W: int,
    H: int,
    npz_path: str,
    *,
    hair_physics_gain: float = 1.0,
    hair_front_gain: float | None = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Bake Stage 2 morph deltas, Stage 3 Bezier 9-keyform grids & HeadBody specs, and Stage 4 physics bindings."""
    by_name = {L.name: L for L in layers}
    idx_by_name = {L.name: L.index for L in layers}
    arena = FloatArena()

    def to_yup(pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        out[:, 1] = H - pts[:, 1]
        return out

    # --- HeadBody anatomical frame ---
    grouped_yup: Dict[str, List[np.ndarray]] = {}
    for L in layers:
        if L.visible:
            grouped_yup.setdefault(L.role3, []).append(to_yup(L.pts_rest))
    hb_frame = hb2.extract_head_body_frame(grouped_yup)
    hb_spec = hb2.VTUBER_PRO_SPEC

    # --- Stage 2: Exact Baked Eye Blink/Smile + 9-Way Gaze + Brow + Pro 5-Layer Mouth Morphs ---
    eye_R_geom = fm2.extract_eye_geometry(
        "R", by_name["eye_R_sclera"].pts_rest, by_name["eye_R_lash_upper"].pts_rest,
        by_name["eye_R_iris_pupil"].pts_rest, by_name["eye_R_lash_lower"].pts_rest,
    )
    eye_L_geom = fm2.extract_eye_geometry(
        "L", by_name["eye_L_sclera"].pts_rest, by_name["eye_L_lash_upper"].pts_rest,
        by_name["eye_L_iris_pupil"].pts_rest, by_name["eye_L_lash_lower"].pts_rest,
    )
    eye_spec = fm2.VTUBER_PLUS_EYE_SPEC

    eye_role_map = {
        "sclera": "eyewhite", "iris_pupil": "iris", "highlight": "highlight",
        "lash_lower": "lower_lash", "lash_upper": "upper_lash", "eyelid_crease": "crease",
    }

    # Bake exact 2D blink(0.0, 0.5, 1.0) x smile(0.0, 1.0) AND 3x3 gaze(-1,0,1) x (-1,0,1) + pupil shrink(-1)
    eye_morphs: Dict[str, List[Dict[str, Any]]] = {"R": [], "L": []}
    for side, geom in (("R", eye_R_geom), ("L", eye_L_geom)):
        prefix = f"eye_{side}_"
        for L in layers:
            if not L.name.startswith(prefix):
                continue
            suffix = L.name[len(prefix):]
            if suffix not in eye_role_map:
                continue
            role = eye_role_map[suffix]
            pts0 = L.pts_rest

            # 6 blink x smile states (delta from rest): keys "o0_s0", "o5_s0", "o1_s0", "o0_s1", "o5_s1", "o1_s1"
            bs_offsets: Dict[str, int] = {}
            for ok, ov in (("o0", 0.0), ("o5", 0.5), ("o1", 1.0)):
                for sk, sv in (("s0", 0.0), ("s1", 1.0)):
                    p_def = fm2.eval_eye_blink_smile(geom, pts0, role, ov, sv, eye_spec)
                    off, _ = arena.push(p_def - pts0)
                    bs_offsets[f"{ok}_{sk}"] = off

            # 9 gaze states (-1, 0, +1) x (-1, 0, +1) + shrink state (eb_form = -1.0)
            gaze_offsets: Dict[str, int] = {}
            for yk, yv in (("ym", -1.0), ("y0", 0.0), ("yp", 1.0)):
                for xk, xv in (("xm", -1.0), ("x0", 0.0), ("xp", 1.0)):
                    p_def = fm2.eval_eyeball_9way(geom, pts0, role, xv, yv, 0.0, eye_spec)
                    off, _ = arena.push(p_def - pts0)
                    gaze_offsets[f"{xk}_{yk}"] = off
            p_sh = fm2.eval_eyeball_9way(geom, pts0, role, 0.0, 0.0, -1.0, eye_spec)
            shrink_off, _ = arena.push(p_sh - pts0)

            eye_morphs[side].append({
                "layer_index": L.index,
                "layer_name": L.name,
                "vertex_count": len(pts0),
                "blink_smile": bs_offsets,
                "gaze_9way": gaze_offsets,
                "pupil_shrink": shrink_off,
            })

    # Brow Y
    brow_morphs = []
    for bname in ("brow_R", "brow_L"):
        if bname in by_name:
            brow_morphs.append({
                "layer_index": idx_by_name[bname],
                "layer_name": bname,
                "dy_per_unit": float(-0.18 * eye_R_geom.ew_h),
            })

    # Mouth Pro 5-layer: bake BOTH 3x3 (OpenY: 0, 0.5, 1.0 x Form: -1, 0, +1) AND 5 vowels (A, I, U, E, O)!
    ul_L = by_name["mouth_lip_skin_upper"]
    lum = ul_L.rgba[:, :, :3].mean(axis=2)
    dark_lip = (ul_L.rgba[:, :, 3] > 120) & (lum < 155)
    ys_l, xs_l = np.where(dark_lip)
    vis_lip_xy = (
        np.column_stack([xs_l + ul_L.bbox[0], ys_l + ul_L.bbox[1]]).astype(np.float64)
        if len(xs_l) >= 4 else None
    )
    mouth_geom = fm2.extract_mouth_geometry(
        by_name["mouth_lip_skin_upper"].pts_rest,
        by_name["mouth_lip_skin_lower"].pts_rest,
        visible_lip_xy=vis_lip_xy, rest_is_closed=True,
    )
    mouth_geom.scale_h = max(mouth_geom.scale_h, 0.115 * hb_frame.FW)
    mouth_geom.half_w0 = max(mouth_geom.half_w0, 0.045 * hb_frame.FW)

    face_rest = by_name["face_skin_base_full"].pts_rest
    chin_y_ydown = float(face_rest[:, 1].max())
    y_max_safe = chin_y_ydown - 6.0

    def _eval_mouth_safe(L: rr2.RigLayer, mrole: str, mspec: Dict[str, Any]) -> np.ndarray:
        pts = fm2.eval_mouth_morph_v2(mouth_geom, L.pts_rest, mrole, mspec)
        if L.name == "mouth_lip_skin_lower":
            excess = pts[:, 1] - y_max_safe
            if np.any(excess > 0.0):
                pts[:, 1] = np.where(excess > 0.0, y_max_safe - 0.5 * np.exp(-excess), pts[:, 1])
        return pts - L.pts_rest

    mouth_role_map = {
        "mouth_inside": "inside", "mouth_tongue": "tongue", "mouth_teeth_upper": "teeth_upper",
        "mouth_lip_skin_lower": "lower_lip", "mouth_lip_skin_upper": "upper_lip",
    }
    grid_3x3_keys = {
        "o0_fm": "m_00_neg", "o0_f0": "m_00_mid", "o0_fp": "m_00_pos",
        "o5_fm": "m_05_neg", "o5_f0": "m_05_mid", "o5_fp": "m_05_pos",
        "o1_fm": "m_10_neg", "o1_f0": "m_10_mid", "o1_fp": "m_10_pos",
    }
    mouth_morphs = []
    for lname, mrole in mouth_role_map.items():
        if lname not in by_name:
            continue
        L = by_name[lname]
        m3x3: Dict[str, int] = {}
        for k_out, k_src in grid_3x3_keys.items():
            spec_m = fm2.MOUTH_3X3_DIMLESS.get(k_src, fm2.MOUTH_VOWEL_DIMLESS["rest"])
            off, _ = arena.push(_eval_mouth_safe(L, mrole, spec_m))
            m3x3[k_out] = off
        vowels: Dict[str, int] = {}
        for vk in ("A", "I", "U", "E", "O"):
            off, _ = arena.push(_eval_mouth_safe(L, mrole, fm2.MOUTH_VOWEL_DIMLESS[f"m_{vk}"]))
            vowels[vk] = off
        mouth_morphs.append({
            "layer_index": L.index,
            "layer_name": L.name,
            "vertex_count": len(L.pts_rest),
            "grid_3x3": m3x3,
            "vowels": vowels,
        })

    # --- Stage 3A: 20-Group C^inf Bezier 9-Keyform Grids + In-Loop C^2 Crown Stitch ---
    keyforms, domains, roi_sq = bws.load_keyform_table_npz(npz_path)
    bezier_groups: Dict[str, Any] = {}
    for gname, dom in domains.items():
        sample_g = keyforms["C"][gname]
        gy, gx = int(sample_g.shape[0]), int(sample_g.shape[1])
        kf_offs: Dict[str, int] = {}
        for kname in ("C", "L", "R", "U", "D", "UL", "UR", "DL", "DR"):
            off, _ = arena.push(keyforms[kname][gname])
            kf_offs[kname] = off
        bezier_groups[gname] = {
            "gy": gy,
            "gx": gx,
            "domain": [float(dom[0]), float(dom[1]), float(dom[2]), float(dom[3])],
            "keyform_offsets": kf_offs,
        }

    stage3_bezier = {
        "roi_sq": [int(roi_sq[0]), int(roi_sq[1]), int(roi_sq[2]), int(roi_sq[3])],
        "crown_stitch": {
            "parent_group": "hair_bangs",
            "child_groups": list(bws.STITCHED_CROWN_GROUPS),
            "lock_y_norm": float(bws.CROWN_LOCK_Y_NORM),
            "span_norm": float(bws.CROWN_SPAN_NORM),
        },
        "groups": bezier_groups,
    }

    # --- Stage 3B: Head Z + Body XYZ + Breath Frame & Spec ---
    lb_box = hb_frame.part_bboxes.get("lower_body")
    hb_frame_dict = {
        "fcx": float(hb_frame.fcx),
        "fcy": float(hb_frame.fcy),
        "FW": float(hb_frame.FW),
        "FH": float(hb_frame.FH),
        "face_top": float(hb_frame.face_top),
        "chin_y": float(hb_frame.chin_y),
        "eye_y": float(hb_frame.eye_y),
        "neck_top": float(hb_frame.neck_top),
        "neck_bot": float(hb_frame.neck_bot),
        "torso_w": float(hb_frame.torso_w),
        "torso_top": float(hb_frame.torso_top),
        "torso_bot": float(hb_frame.torso_bot),
        "body_bot": float(hb_frame.body_bot),
        "lower_body_top": float(lb_box[3]) if lb_box is not None else float(hb_frame.torso_bot),
    }
    hb_spec_dict = {
        "head_z_deg": float(hb_spec.head_z_deg),
        "head_z_pivot_y_rel_chin": -0.035,
        "hair_front_z_tip_lag": float(hb_spec.hair_front_z_tip_lag),
        "hair_back_z_tip_lag": float(hb_spec.hair_back_z_tip_lag),
        "neck_z_top_factor": 0.55,
        "body_x_head_dx": float(hb_spec.body_x_head_dx),
        "body_x_torso_base": float(hb_spec.body_x_torso_base),
        "body_x_torso_bulge": float(hb_spec.body_x_torso_bulge),
        "body_x_arm_near": float(hb_spec.body_x_arm_near),
        "body_x_arm_far": float(hb_spec.body_x_arm_far),
        "body_x_lower_dx": float(hb_spec.body_x_lower_dx),
        "body_y_up_dy": float(hb_spec.body_y_up_dy),
        "body_y_dn_dy": float(hb_spec.body_y_dn_dy),
        "body_z_deg": float(hb_spec.body_z_deg),
        "body_z_pivot_y_rel_chin": float(hb_spec.body_z_pivot_y_rel_chin),
        "body_z_hip_counter": float(hb_spec.body_z_hip_counter),
        "breath_head_dy": float(hb_spec.breath_head_dy),
        "breath_torso_expand": float(hb_spec.breath_torso_expand),
        "breath_arm_out_dx": float(hb_spec.breath_arm_out_dx),
    }

    # --- Stage 4: Physics Bindings + Rigid Riders ---
    phys_spec = pm2.build_vtuber_pro_phys_spec()
    phys_bindings = []
    for L in layers:
        if L.phys4 is None:
            continue
        b: Dict[str, Any] = {
            "layer_index": L.index,
            "layer_name": L.name,
            "phys_role": L.phys4,
            "is_outer_side": L.name in ("hair_side_R_outer", "hair_side_L_outer"),
        }
        if L.phys4 == "braid" and L.skin_pivots_yup is not None:
            b["skin_pivots_yup"] = [[float(x), float(y)] for x, y in L.skin_pivots_yup]
            if "braid" in phys_spec.skinning:
                sk = phys_spec.skinning["braid"]
                b["skinning"] = {
                    "n_bones": int(sk.n_bones),
                    "anchor": str(sk.anchor),
                    "max_angle_deg": float(sk.max_angle_deg),
                    "param_is_degrees": bool(sk.param_is_degrees),
                    "blend_width_ratio": float(sk.blend_width_ratio),
                }
        role_gain = (
            float(hair_front_gain if hair_front_gain is not None else hair_physics_gain)
            if L.phys4 in ("hair_front", "bangs_shadow")
            else (
                float(hair_physics_gain)
                if L.phys4 in ("hair_side_R", "hair_side_L", "hair_back", "ahoge")
                else 1.0
            )
        )
        if L.phys4 in phys_spec.parts:
            ps = phys_spec.parts[L.phys4]
            b["cantilever"] = {
                "anchor": str(ps.anchor),
                "amp_x": float(ps.amp_x) * role_gain,
                "amp_y": float(ps.amp_y) * role_gain,
                "alpha": float(ps.alpha),
                "arc_lift": float(ps.arc_lift) * role_gain,
                "arc_alpha": float(ps.arc_alpha),
                "tilt_rad": float(ps.tilt_rad) * role_gain,
                "tilt_alpha": float(ps.tilt_alpha),
                "neg_scale": float(ps.neg_scale),
                "rel_to_h": bool(ps.rel_to_h),
                "amp_x_s2": float(ps.amp_x_s2) * role_gain,
                "amp_y_s2": float(ps.amp_y_s2) * role_gain,
                "alpha_s2": float(ps.alpha_s2),
                "arc_lift_s2": float(ps.arc_lift_s2) * role_gain,
                "tilt_rad_s2": float(ps.tilt_rad_s2) * role_gain,
                "neg_scale_s2": float(ps.neg_scale_s2),
                "width_fan": float(ps.width_fan) * role_gain,
                "rigid_blend": float(ps.rigid_blend),
                "rigid_deg": float(ps.rigid_deg) * role_gain,
            }
        # Map phys_role -> fuwa spec key matching physics_morph_v2
        fuwa_key_map = {
            "hair_front": "hair_front_fuwa",
            "bangs_shadow": "hair_front_fuwa",
            "hair_side_R": "hair_side_fuwa",
            "hair_side_L": "hair_side_fuwa",
            "hair_back": "hair_back_fuwa",
            "robe_R": "robe_fuwa",
            "robe_L": "robe_fuwa",
            "skirt": "skirt_fuwa",
        }
        fk = fuwa_key_map.get(L.phys4)
        if fk and fk in phys_spec.fuwa:
            fs = phys_spec.fuwa[fk]
            b["fuwa"] = {
                "anchor": str(fs.anchor),
                "outward_x": float(fs.outward_x) * role_gain,
                "lift_y": float(fs.lift_y) * role_gain,
                "fan_x": float(fs.fan_x) * role_gain,
                "alpha_x": float(fs.alpha_x),
                "alpha_y": float(fs.alpha_y),
                "neg_inward_ratio": float(fs.neg_inward_ratio),
                "neg_drop_ratio": float(fs.neg_drop_ratio),
                "center_deadzone": float(fs.center_deadzone),
                "squash_x": float(fs.squash_x),
            }
        if L.phys4 in ("eye_iris", "eye_highlight"):
            ej = phys_spec.eye_jiggle
            b["eye_jiggle"] = {
                "iris_amp_x": float(ej.iris_amp_x),
                "iris_amp_y": float(ej.iris_amp_y),
                "iris_scale_amp": float(ej.iris_scale_amp),
                "hl_amp_x": float(ej.hl_amp_x),
                "hl_amp_y": float(ej.hl_amp_y),
            }
        phys_bindings.append(b)

    # Cursor host physics anchor & rigid PVC snap button anchors
    cursor_rider = None
    if "hair_bangs_L" in by_name and "hairpin_windows_cursor" in by_name:
        cc = by_name["hairpin_windows_cursor"].pts_rest.mean(axis=0)
        hp = by_name["hair_bangs_L"].pts_rest
        nn = np.argsort(np.sum((hp - cc[None, :]) ** 2, axis=1))[:min(14, len(hp))]
        cursor_rider = {
            "rider_index": idx_by_name["hairpin_windows_cursor"],
            "host_index": idx_by_name["hair_bangs_L"],
            "host_nn": [int(i) for i in nn],
        }

    rigid_riders = []
    for rname, hname in (("pvc_snap_button_R", "pvc_front_flap_R"), ("pvc_snap_button_L", "pvc_front_flap_L")):
        if rname in by_name and hname in by_name:
            rc = by_name[rname].pts_rest.mean(axis=0)
            hp = by_name[hname].pts_rest
            nn = np.argsort(np.sum((hp - rc[None, :]) ** 2, axis=1))[:min(6, len(hp))]
            rigid_riders.append({
                "rider_index": idx_by_name[rname],
                "host_index": idx_by_name[hname],
                "host_nn": [int(i) for i in nn],
            })

    # Standard parameter registry
    parameters = [
        {"id": "ParamAngleX", "min": -30.0, "default": 0.0, "max": 30.0, "group": "head"},
        {"id": "ParamAngleY", "min": -30.0, "default": 0.0, "max": 30.0, "group": "head"},
        {"id": "ParamAngleZ", "min": -30.0, "default": 0.0, "max": 30.0, "group": "head"},
        {"id": "ParamBodyAngleX", "min": -10.0, "default": 0.0, "max": 10.0, "group": "body"},
        {"id": "ParamBodyAngleY", "min": -10.0, "default": 0.0, "max": 10.0, "group": "body"},
        {"id": "ParamBodyAngleZ", "min": -10.0, "default": 0.0, "max": 10.0, "group": "body"},
        {"id": "ParamBreath", "min": 0.0, "default": 0.0, "max": 1.0, "group": "body"},
        {"id": "ParamEyeROpen", "min": 0.0, "default": 1.0, "max": 1.0, "group": "eye"},
        {"id": "ParamEyeLOpen", "min": 0.0, "default": 1.0, "max": 1.0, "group": "eye"},
        {"id": "ParamEyeRSmile", "min": 0.0, "default": 0.0, "max": 1.0, "group": "eye"},
        {"id": "ParamEyeLSmile", "min": 0.0, "default": 0.0, "max": 1.0, "group": "eye"},
        {"id": "ParamEyeBallX", "min": -1.0, "default": 0.0, "max": 1.0, "group": "eye"},
        {"id": "ParamEyeBallY", "min": -1.0, "default": 0.0, "max": 1.0, "group": "eye"},
        {"id": "ParamEyeBallForm", "min": -1.0, "default": 0.0, "max": 0.0, "group": "eye"},
        {"id": "ParamBrowY", "min": -1.0, "default": 0.0, "max": 1.0, "group": "eye"},
        {"id": "ParamMouthOpenY", "min": 0.0, "default": 0.0, "max": 1.0, "group": "mouth"},
        {"id": "ParamMouthForm", "min": -1.0, "default": 0.0, "max": 1.0, "group": "mouth"},
        {"id": "ParamVowelA", "min": 0.0, "default": 0.0, "max": 1.0, "group": "mouth"},
        {"id": "ParamVowelI", "min": 0.0, "default": 0.0, "max": 1.0, "group": "mouth"},
        {"id": "ParamVowelU", "min": 0.0, "default": 0.0, "max": 1.0, "group": "mouth"},
        {"id": "ParamVowelE", "min": 0.0, "default": 0.0, "max": 1.0, "group": "mouth"},
        {"id": "ParamVowelO", "min": 0.0, "default": 0.0, "max": 1.0, "group": "mouth"},
    ]

    rig_json = {
        "version": "1.0.0",
        "parameters": parameters,
        "stage2_morphs": {
            "eyes": eye_morphs,
            "brows": brow_morphs,
            "mouth": mouth_morphs,
        },
        "stage3_bezier": stage3_bezier,
        "stage3_head_body": {
            "frame": hb_frame_dict,
            "spec": hb_spec_dict,
        },
        "stage4_physics": {
            "fw": float(hb_frame.FW),
            "x_axis": float(hb_frame.fcx),
            "bindings": phys_bindings,
            "cursor_rider": cursor_rider,
            "rigid_riders": rigid_riders,
        },
    }

    return rig_json, arena.build()
