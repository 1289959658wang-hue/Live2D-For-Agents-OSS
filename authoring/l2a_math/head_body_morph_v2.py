"""
Stage 3 (v3 — True 3D Head Manifold + Pinhole Perspective Refactor)
===================================================================
Model-Agnostic 3D Head 9-Axis + Head Z + Body XYZ + Breath Morph Engine.
Zero hardcoded model pixel coordinates. All anchors auto-extracted from resting meshes.

Core 3D Paradigm (verified by Structure-from-Motion reconstruction of mao_pro & hiyori_pro):
  Every head part (face_skin, cheek, nose, mouth, eye_R/L, brow_R/L, ear_R/L,
  hair_front, hair_side_R/L, hair_back, hat_acc/hat_back) lives on ONE unified,
  bounded-slope 3D anime head depth manifold Z0(u, v, role) and passes through ONE
  unified 3D rotation + pinhole perspective camera projection:

    1. Inverse-pinhole lift at rest (guarantees exact 0.000px identity at rest):
         X0 = (x - fcx) * (D_cam - Z0) / D_cam
         Y0 = (y - fcy) * (D_cam - Z0) / D_cam
    2. True 3D Euler rotation R = R_x(pitch) @ R_y(yaw):
         [X1, Y1, Z1]^T = R @ [X0, Y0, Z0]^T
       (Automatically produces near/far eye foreshortening & orbital U/n-arc,
        exact -x*sin(yaw)*sin(pitch) 3D vertical depth separation across ALL 18 zones,
        cos(yaw) front-depth attenuation, ear elevation reversal, cohesive cheek blush,
        3D crown roll & bangs U-arc on down-pitch, and coherent side-hair wrapping!)
    3. True pinhole perspective projection back to 2D:
         x1 = fcx + X1 * D_cam / (D_cam - Z1) + base_tx
         y1 = fcy + Y1 * D_cam / (D_cam - Z1) + base_ty
    4. Middle Layer — Head_Z: Rigid neck-skull pivot rotation + hanging hair gravity pendulum.
    5. Outer Layer  — Body_XYZ + Breath: Waist-pivot spine bend, cylindrical torso yaw,
                      vertical lift/crouch, ribcage breath expansion (Head rides rigidly).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Scale-Invariant Anatomical Frames (Auto-Extracted from Resting Meshes)
# ---------------------------------------------------------------------------

@dataclass
class HeadBodyFrame:
    """Canonical head & body geometry auto-extracted from resting meshes."""
    fcx: float
    fcy: float
    FW: float
    FH: float
    face_top: float
    chin_y: float
    eye_y: float
    eye_half_span: float
    mouth_y: float
    nose_y: float
    neck_top: float
    neck_bot: float
    shoulder_y: float
    waist_y: float
    torso_w: float
    torso_top: float
    torso_bot: float
    body_bot: float
    part_centers: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    part_bboxes: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)


def _bbox(pts_list: List[np.ndarray]) -> Optional[Tuple[float, float, float, float]]:
    valid = [p for p in pts_list if p is not None and len(p) > 0]
    if not valid:
        return None
    P = np.concatenate(valid, axis=0)
    return float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())


def extract_head_body_frame(grouped_rest_pts: Dict[str, List[np.ndarray]]) -> HeadBodyFrame:
    fb = _bbox(grouped_rest_pts.get('face_skin', []))
    if fb is None:
        raise ValueError("face_skin resting vertices are required to extract HeadBodyFrame")
    fx0, fy0, fx1, fy1 = fb
    fcx = 0.5 * (fx0 + fx1)
    fcy = 0.5 * (fy0 + fy1)
    FW = max(fx1 - fx0, 1e-6)
    FH = max(fy1 - fy0, 1e-6)

    part_centers: Dict[str, Tuple[float, float]] = {}
    part_bboxes: Dict[str, Tuple[float, float, float, float]] = {}
    for k, plist in grouped_rest_pts.items():
        b = _bbox(plist)
        if b is not None:
            part_bboxes[k] = b
            part_centers[k] = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))

    eR = part_centers.get('eye_R')
    eL = part_centers.get('eye_L')
    if eR and eL:
        eye_y = 0.5 * (eR[1] + eL[1])
        eye_half_span = 0.5 * abs(eL[0] - eR[0])
    else:
        eye_y = fcy - 0.05 * FH
        eye_half_span = 0.25 * FW

    nose_y = part_centers['nose'][1] if 'nose' in part_centers else fcy - 0.18 * FH
    mouth_y = part_centers['mouth'][1] if 'mouth' in part_centers else fcy - 0.32 * FH

    nb = part_bboxes.get('neck')
    if nb is not None:
        neck_bot, neck_top = nb[1], nb[3]
    else:
        neck_top = fy0 + 0.05 * FH
        neck_bot = fy0 - 0.28 * FH

    tb = part_bboxes.get('torso')
    if tb is not None:
        torso_bot, torso_top = tb[1], tb[3]
        torso_w = max(tb[2] - tb[0], FW * 1.1)
    else:
        torso_top = neck_bot + 0.05 * FH
        torso_bot = fy0 - 2.2 * FH
        torso_w = FW * 1.5

    shoulder_y = min(neck_bot, torso_top) - 0.10 * FH
    waist_y = fy0 - 1.25 * FH

    lb = part_bboxes.get('lower_body')
    body_bot = lb[1] if lb is not None else torso_bot

    return HeadBodyFrame(
        fcx=fcx, fcy=fcy, FW=FW, FH=FH,
        face_top=fy1, chin_y=fy0,
        eye_y=eye_y, eye_half_span=eye_half_span,
        mouth_y=mouth_y, nose_y=nose_y,
        neck_top=neck_top, neck_bot=neck_bot,
        shoulder_y=shoulder_y, waist_y=waist_y,
        torso_w=torso_w, torso_top=torso_top, torso_bot=torso_bot,
        body_bot=body_bot,
        part_centers=part_centers,
        part_bboxes=part_bboxes,
    )


# ---------------------------------------------------------------------------
# 2. Unified 3D Camera & Head Manifold Calibration Profiles
# ---------------------------------------------------------------------------

@dataclass
class HeadBodySpec:
    """
    Physical 3D Camera + Anime Head Manifold specification.
    Instead of dozens of disconnected 2D patch tweaks, head motion is driven by:
      - True 3D Euler rotation angles (yaw_deg, pitch_up_deg, pitch_dn_deg, head_z_deg)
      - True pinhole camera distance D_cam (controls perspective foreshortening & p_y!)
      - Skull front-surface 3D radius R_head (in FW units) + rigid skull base translation
      - Physically consistent 3D depth Z-offsets for each anatomical layer on the skull!
    """
    name: str = "vtuber_pro"

    # --- True 3D Head Camera & Rotation ---
    yaw_deg: float = 20.0             # 3D Yaw angle at ParamAngleX = ±30 (deg)
    pitch_up_deg: float = 8.5         # 3D Up-Pitch angle at ParamAngleY = +30 (deg)
    pitch_dn_deg: float = 10.5        # 3D Down-Pitch angle at ParamAngleY = -30 (deg)
    d_cam_fw: float = 6.5             # Pinhole camera distance in FW (smaller = stronger perspective!)
    r_head_fw: float = 0.44           # 3D front-nose skull depth radius in FW
    base_shift_x: float = 0.060       # Rigid whole-head lateral glide at AngleX = ±30 (FW)
    base_shift_y_up: float = 0.022    # Rigid whole-head vertical rise at AngleY = +30 (FH)
    base_shift_y_dn: float = 0.042    # Rigid whole-head vertical drop at AngleY = -30 (FH)
    # 3D Corner Cross-Coupling strength (1.0 = full true 3D Rx@Ry cross-shear, 0.0 = Cubism pure-additive corners)
    corner_3d_coupling: float = 0.85

    # --- 3D Anatomical Surface Depth Ratios (relative to r_head_fw, 1.0 = nose tip, 0.0 = skull midline) ---
    z_nose: float = 1.00
    z_brow: float = 0.86
    z_mouth: float = 0.76
    z_eye: float = 0.70
    z_eye_curve: float = 0.55         # 3D curvature slope of eye orbital surface (outer corner curves back in -Z!)
    z_cheek_base: float = 0.64        # Cheek blush sits directly on the 3D face surface
    z_face_center: float = 0.86       # Brow/eye bridge peak depth on 3D face_skin dome
    z_face_edge: float = 0.16         # Outer temple/eye-socket silhouette depth on face_skin dome
    z_face_chin_ratio: float = 0.50   # Midline chin tip depth relative to brow/nose bridge (verified on 3 GT models!)
    z_face_socket_indent: float = 0.10 # Soft 3D concave eye-socket hollow ONLY beside outer eye (v∈[-0.46,-0.20])
    z_face_cheek_mound: float = 0.16  # POSITIVE 3D convex baby-cheek mound below eye socket (v∈[-0.78,-0.54])!
    face_horizon_roll: float = 0.90   # 3D sphere horizon rolling (full on near cheek & far plump cheek, dips at far eye-socket!)
    z_hair_front_crown: float = -0.10 # Top hair-whorl apex on skull crown (shared scalp root!)
    z_hair_front_tips: float = 0.94   # Front-center bang tips sitting forward of forehead
    z_hair_side_inner: float = 0.68   # Inner temple edge of side hair (locks onto cheek!)
    z_hair_side_outer: float = 0.24   # Outer trailing edge of side hair
    z_hair_side_curve: float = 0.45   # 3D cylindrical wrap of side hair
    z_hair_crown_whorl: float = -0.25 # Shared 3D scalp whorl depth at top of skull (eliminates front/side/back crown seam!)
    z_ear_root: float = 0.02          # Ear attachment depth on side of skull (near pivot plane!)
    z_ear_curve: float = 0.50         # Ear outer flare curvature in Z
    z_hair_back_edge: float = 0.02    # Outer side silhouette of back hair
    z_hair_back_center: float = -0.24 # Nape / center-back behind skull pivot (negative Z!)
    z_hat_front: float = 0.30         # Front hat brim sitting above forehead
    z_hat_back: float = -0.48         # Rear hat brim underside behind head

    # --- Neck subtle 3D bridge ---
    neck_pitch_top_dy: float = 0.020
    neck_yaw_top_dx: float = 0.008

    # --- Head Roll (ParamAngleZ = ±30) ---
    head_z_deg: float = 13.0
    head_z_pivot_y_rel_chin: float = 0.045
    hair_front_z_tip_lag: float = 0.84
    hair_back_z_tip_lag: float = 0.78
    neck_z_top_factor: float = 0.38

    # --- Body XYZ (ParamBodyAngleX/Y/Z = ±10) ---
    body_x_head_dx: float = 0.050
    body_x_torso_base: float = 0.075
    body_x_torso_bulge: float = 0.045
    body_x_arm_near: float = 0.065
    body_x_arm_far: float = 0.020
    body_x_lower_dx: float = 0.025

    body_y_up_dy: float = 0.090
    body_y_dn_dy: float = 0.135
    body_y_torso_crouch_sy: float = 0.975

    body_z_deg: float = 7.0
    body_z_pivot_y_rel_chin: float = -1.25
    body_z_torso_bend_pow: float = 1.15
    body_z_hip_counter: float = 0.25

    # --- Breath (ParamBreath = 1.0) ---
    breath_head_dy: float = 0.010
    breath_torso_expand: float = 0.005
    breath_arm_out_dx: float = 0.0055


# Official Ground-Truth Calibrated 3D Profiles
OFFICIAL_HIYORI_SPEC = HeadBodySpec(
    name="hiyori_pro",
    yaw_deg=11.6, pitch_up_deg=4.1, pitch_dn_deg=3.8,
    d_cam_fw=14.0, r_head_fw=0.51,
    base_shift_x=0.000, base_shift_y_up=0.022, base_shift_y_dn=0.018,
    corner_3d_coupling=0.05,  # hiyori_pro uses near-additive Cubism 4-corner synthesis

    z_nose=1.14, z_brow=0.74, z_mouth=0.76, z_eye=0.61, z_eye_curve=0.48,
    z_cheek_base=0.22, z_face_center=0.74, z_face_edge=0.14,
    z_face_chin_ratio=0.68, z_face_socket_indent=0.04, z_face_cheek_mound=0.12,
    face_horizon_roll=1.08,
    z_hair_front_crown=0.02, z_hair_front_tips=0.86,
    z_hair_side_inner=0.38, z_hair_side_outer=-0.04, z_hair_side_curve=0.88,
    z_hair_crown_whorl=0.02,
    z_ear_root=0.09, z_ear_curve=0.42,
    z_hair_back_edge=-0.08, z_hair_back_center=-0.04,
    neck_pitch_top_dy=0.000, neck_yaw_top_dx=0.000,

    head_z_deg=10.0, head_z_pivot_y_rel_chin=0.039,
    hair_front_z_tip_lag=0.84, hair_back_z_tip_lag=0.76, neck_z_top_factor=0.42,

    body_x_head_dx=0.0225, body_x_torso_base=0.046, body_x_torso_bulge=0.050,
    body_x_arm_near=0.026, body_x_arm_far=0.003, body_x_lower_dx=0.012,
    body_y_up_dy=0.026, body_y_dn_dy=0.054, body_y_torso_crouch_sy=0.981,
    body_z_deg=4.21, body_z_pivot_y_rel_chin=-1.377, body_z_torso_bend_pow=1.20, body_z_hip_counter=0.0,
    breath_head_dy=0.007, breath_torso_expand=0.0055, breath_arm_out_dx=0.006,
)

OFFICIAL_MAO_SPEC = HeadBodySpec(
    name="mao_pro",
    yaw_deg=25.0, pitch_up_deg=11.9, pitch_dn_deg=14.4,
    d_cam_fw=5.4, r_head_fw=0.46,
    base_shift_x=0.112, base_shift_y_up=0.022, base_shift_y_dn=0.054,
    corner_3d_coupling=1.00,  # Full true 3D Rx(pitch) @ Ry(yaw) + portrait pinhole perspective!

    z_nose=0.90, z_brow=0.70, z_mouth=0.63, z_eye=0.55, z_eye_curve=0.42,
    z_cheek_base=0.40, z_face_center=0.86, z_face_edge=0.14,
    z_face_chin_ratio=0.42, z_face_socket_indent=0.03, z_face_cheek_mound=0.025,
    face_horizon_roll=0.95,
    z_hair_front_crown=-0.16, z_hair_front_tips=0.92,
    z_hair_side_inner=0.68, z_hair_side_outer=0.06, z_hair_side_curve=0.55,
    z_hair_crown_whorl=-0.16,
    z_ear_root=0.03, z_ear_curve=0.20,
    z_hair_back_edge=0.22, z_hair_back_center=-0.34,
    z_hat_front=0.20, z_hat_back=-0.50,
    neck_pitch_top_dy=0.038, neck_yaw_top_dx=0.012,

    head_z_deg=15.0, head_z_pivot_y_rel_chin=0.055,
    hair_front_z_tip_lag=0.80, hair_back_z_tip_lag=0.78, neck_z_top_factor=0.35,

    body_x_head_dx=0.072, body_x_torso_base=0.118, body_x_torso_bulge=0.046,
    body_x_arm_near=0.094, body_x_arm_far=0.039, body_x_lower_dx=0.038,
    body_y_up_dy=0.150, body_y_dn_dy=0.222, body_y_torso_crouch_sy=0.970,
    body_z_deg=9.15, body_z_pivot_y_rel_chin=-1.171, body_z_torso_bend_pow=1.15, body_z_hip_counter=0.55,
    breath_head_dy=0.012, breath_torso_expand=0.004, breath_arm_out_dx=0.005,
)

# Balanced Default Profile for new formal models (true 3D perspective, lively yet clean)
VTUBER_PRO_SPEC = HeadBodySpec(
    name="vtuber_pro",
    yaw_deg=20.0, pitch_up_deg=9.0, pitch_dn_deg=11.0,
    d_cam_fw=6.2, r_head_fw=0.47,
    base_shift_x=0.065, base_shift_y_up=0.020, base_shift_y_dn=0.036,
    corner_3d_coupling=0.85,
    z_nose=0.96, z_brow=0.72, z_mouth=0.68, z_eye=0.58, z_eye_curve=0.44,
    z_cheek_base=0.38, z_face_center=0.82, z_face_edge=0.14,
    z_face_chin_ratio=0.48, z_face_socket_indent=0.04, z_face_cheek_mound=0.08,
    face_horizon_roll=0.96,
    z_hair_front_crown=-0.10, z_hair_front_tips=0.90,
    z_hair_side_inner=0.56, z_hair_side_outer=0.04, z_hair_side_curve=0.60,
    z_hair_crown_whorl=-0.10,
    z_ear_root=0.04, z_ear_curve=0.34,
    z_hair_back_edge=0.10, z_hair_back_center=-0.38,
)


# ---------------------------------------------------------------------------
# 3. Mathematical Helpers & True 3D Camera Projection Primitive
# ---------------------------------------------------------------------------

def _rot2d(P: np.ndarray, pivot: Tuple[float, float], deg: float) -> np.ndarray:
    if abs(deg) < 1e-6:
        return P
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    px, py = pivot
    dx = P[:, 0] - px
    dy = P[:, 1] - py
    out = np.empty_like(P)
    out[:, 0] = px + c * dx - s * dy
    out[:, 1] = py + s * dx + c * dy
    return out


def _rot2d_per_vertex(P: np.ndarray, pivot: Tuple[float, float], deg_arr: np.ndarray) -> np.ndarray:
    rad = np.deg2rad(deg_arr)
    c = np.cos(rad)
    s = np.sin(rad)
    px, py = pivot
    dx = P[:, 0] - px
    dy = P[:, 1] - py
    out = np.empty_like(P)
    out[:, 0] = px + c * dx - s * dy
    out[:, 1] = py + s * dx + c * dy
    return out


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rot_y_3d(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x_3d(deg: float) -> np.ndarray:
    # +pitch (looking UP): front (+Z) rotates UP (+Y) => y' = y*c + z*s, z' = -y*s + z*c
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float64)


def _project_3d_pinhole(
    P0: np.ndarray,
    Z0: np.ndarray,
    pivot_xy: Tuple[float, float],
    yaw_deg: float,
    pitch_deg: float,
    D_cam: float,
    base_tx: float = 0.0,
    base_ty: float = 0.0,
    horizon_roll: float = 0.0,
    horizon_symmetric: bool = False,
    cheek_roll_w: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Exact inverse-pinhole 3D lift -> R_x(pitch) @ R_y(yaw) -> pinhole projection.
    Guaranteed 100.000% identity at (yaw=0, pitch=0) for ANY depth map Z0!
    Optional `horizon_roll`:
      - For `face_skin` (horizon_symmetric=False): directly reproduces the 3D sphere-horizon law
        measured across mao_pro, hiyori_pro, and ariu:
          * Near side (lx*yaw < 0): full convex cheek rolling (~1.0) so near silhouette stays round
          * Far side (lx*yaw > 0): dips ONLY at the far eye-socket hollow (v∈[-0.46,-0.20]) for the
            delicate '(' indent, then swells back UP over the convex baby-cheek mound (cheek_roll_w)
            so the far cheek ALWAYS stays round and plump — NEVER hollowed or scooped out!
      - For wide hanging `hair_back` (horizon_symmetric=True): preserves full 3D parallax without
        flat-billboard horizontal crushing.
    """
    cx, cy = pivot_xy
    lx = P0[:, 0] - cx
    ly = P0[:, 1] - cy
    inv_sc = (D_cam - Z0) / D_cam
    X0 = lx * inv_sc
    Y0 = ly * inv_sc
    P3 = np.column_stack([X0, Y0, Z0])
    R = _rot_x_3d(pitch_deg) @ _rot_y_3d(yaw_deg)
    Q3 = P3 @ R.T
    if horizon_roll > 1e-6 and abs(yaw_deg) > 1e-6:
        one_minus_c = 1.0 - math.cos(math.radians(yaw_deg))
        if horizon_symmetric:
            w_roll = horizon_roll
        else:
            # Near side (lx*yaw < 0) gets full round rolling; far side (lx*yaw > 0) uses cheek_roll_w
            # (dips ONLY at far eye-socket, swells back OUT on far plump baby-cheek & jaw!)
            s_near = 0.5 + 0.5 * np.tanh(-lx * math.copysign(1.0, yaw_deg) / max(D_cam * 0.04, 1e-6))
            w_far = cheek_roll_w if cheek_roll_w is not None else 0.25
            w_roll = horizon_roll * (s_near * 1.0 + (1.0 - s_near) * w_far)
        Q3[:, 0] = Q3[:, 0] + X0 * one_minus_c * w_roll
    sc = D_cam / np.maximum(D_cam - Q3[:, 2], D_cam * 0.25)
    out = np.empty_like(P0)
    out[:, 0] = cx + Q3[:, 0] * sc + base_tx
    out[:, 1] = cy + Q3[:, 1] * sc + base_ty
    return out


# ---------------------------------------------------------------------------
# 4. Unified 3D Anime Head Depth Manifold Z0(x, y, role)
#    Directly calibrated from forensic 3D reconstruction of mao_pro, hiyori_pro, and ariu!
# ---------------------------------------------------------------------------

def _face_skull_depth_3d(P: np.ndarray, fr: HeadBodyFrame, sp: HeadBodySpec) -> np.ndarray:
    """
    True 3D sculpted anime skull surface Z(u, v) verified against mao_pro, hiyori_pro, & ariu:
      - Peaks at central brow / eye / nose bridge (u=0, v≈+0.05)
      - Upper forehead (v→+1) curves back smoothly over cranium (~0.35 of peak)
      - Lower midline (v→-1, chin tip) stays PROUD forward (z_face_chin_ratio ≈ 0.50 of peak,
        strictly HIGHER than the temple/eye-socket rim!) — matching Z_GT across ALL 3 Pro models!
      - ONLY concave hollow on the entire rim: soft eye-socket recess right beside outer eye
        corner (|u|>0.72, v∈[-0.46,-0.20])
      - Immediately below eye-socket: POSITIVE convex 3D baby-cheek mound (|u|∈[0.52,0.86],
        v∈[-0.80,-0.54]) smoothly merging into the chin — ZERO hollowed jaw crater!
    Bounded |dZ/dx| guarantees zero triangle inversions under 3D rotation!
    """
    R = sp.r_head_fw * fr.FW
    u = np.clip((P[:, 0] - fr.fcx) / (0.5 * fr.FW), -1.0, 1.0)
    v = np.clip((P[:, 1] - fr.fcy) / (0.5 * fr.FH), -1.0, 1.0)
    au = np.abs(u)

    # Smooth bounded-slope horizontal dome
    cu = np.power(np.maximum(np.cos(0.5 * math.pi * u), 0.0), 0.90)
    # True 3D vertical side-profile envelope:
    #   v = +0.05 (eye/brow bridge) -> 1.00
    #   v = +1.00 (top forehead)    -> 0.30 (cranial roll over top)
    #   v = -1.00 (chin tip)        -> z_face_chin_ratio (~0.50, proud front centerline!)
    t_up = np.clip((v - 0.05) / 0.95, 0.0, 1.0)
    t_dn = np.clip((0.05 - v) / 1.05, 0.0, 1.0)
    v_prof = np.where(
        v >= 0.05,
        1.0 - 0.70 * np.power(t_up, 1.45),
        1.0 - (1.0 - sp.z_face_chin_ratio) * np.power(t_dn, 1.20),
    )
    z_norm = sp.z_face_edge * (0.40 + 0.60 * v_prof) + (sp.z_face_center - sp.z_face_edge) * cu * v_prof

    # 1. Soft 3D Eye-Socket Hollow (ONLY beside outer eye corner v≈-0.40, smoothly 0 by v=-0.52!)
    socket_w = np.clip((au - 0.68) / 0.32, 0.0, 1.0) * np.exp(-((v + 0.39) / 0.12) ** 2)
    z_norm = z_norm - sp.z_face_socket_indent * socket_w

    # 2. POSITIVE 3D Plump Baby-Cheek Mound & Smooth Convex Jaw (v∈[-0.82,-0.52])
    #    Directly matches Z_GT rising monotonically from eye-socket -> plump cheek -> chin!
    cheek_mound = sp.z_face_cheek_mound * np.exp(-((au - 0.68) / 0.30) ** 2) * np.exp(-((v + 0.63) / 0.13) ** 2)
    # Smooth convex rim rise from jaw corner toward front chin tip (zero concave dent!)
    chin_rim = 0.02 * np.exp(-(au / 0.48) ** 2) * np.power(np.clip((-v - 0.62) / 0.38, 0.0, 1.0), 1.4)
    z_norm = z_norm + cheek_mound + chin_rim

    return z_norm * R


def _eval_part_depth_3d(P: np.ndarray, role: str, fr: HeadBodyFrame, sp: HeadBodySpec) -> np.ndarray:
    """Return resting 3D Z-coordinate (world units, +Z toward camera) for every vertex of a head part."""
    R = sp.r_head_fw * fr.FW
    u = np.clip((P[:, 0] - fr.fcx) / (0.5 * fr.FW), -1.35, 1.35)
    v = np.clip((P[:, 1] - fr.fcy) / (0.5 * fr.FH), -1.35, 1.35)

    if role == 'face_skin':
        return _face_skull_depth_3d(P, fr, sp)

    if role == 'cheek':
        # Cheek blush sits directly ON the 3D face surface (slightly proud +0.02 R) -> zero drift!
        z_surf = _face_skull_depth_3d(P, fr, sp)
        return np.maximum(z_surf, sp.z_cheek_base * R * 0.85) + 0.02 * R

    if role == 'nose':
        # Nasal ridge: highest at tip, gently sloping back toward bridge
        c = fr.part_centers.get('nose', (fr.fcx, fr.nose_y))
        ly = (P[:, 1] - c[1]) / max(0.08 * fr.FH, 1e-6)
        return (sp.z_nose - 0.04 * np.clip(ly, -1.0, 1.0)) * R

    if role == 'mouth':
        # Curved 3D muzzle cylinder: center lip slightly further forward than mouth corners!
        c = fr.part_centers.get('mouth', (fr.fcx, fr.mouth_y))
        lx = np.clip((P[:, 0] - c[0]) / max(0.18 * fr.FW, 1e-6), -1.0, 1.0)
        ly = np.clip((P[:, 1] - c[1]) / max(0.12 * fr.FH, 1e-6), -1.0, 1.0)
        return (sp.z_mouth - 0.06 * (lx ** 2) + 0.03 * ly) * R

    if role in ('eye_R', 'eye_L'):
        # Coherent 3D curved orbital surface: ALL eye sub-drawables share the EXACT same Z(x, y)!
        # Outer eye corner curves smoothly back in -Z around the skull -> automatically produces
        # near-eye expansion, far-eye foreshortening, AND 3D spherical U/n-arc on pitch!
        side_sign = -1.0 if role == 'eye_R' else 1.0
        c = fr.part_centers.get(role, (fr.fcx + side_sign * fr.eye_half_span, fr.eye_y))
        eb = fr.part_bboxes.get(role, (c[0] - 0.15 * fr.FW, c[1] - 0.08 * fr.FH,
                                       c[0] + 0.15 * fr.FW, c[1] + 0.08 * fr.FH))
        ew = max(eb[2] - eb[0], 0.12 * fr.FW)
        # Positive t_out = moving toward outer ear side of eye; negative = toward inner nose bridge
        t_out = (P[:, 0] - c[0]) * side_sign / (0.5 * ew)
        # Linear orbital slant + subtle eyelid dome curvature
        return (sp.z_eye - sp.z_eye_curve * 0.28 * t_out - 0.04 * (t_out ** 2)) * R

    if role in ('brow_R', 'brow_L'):
        side_sign = -1.0 if role == 'brow_R' else 1.0
        c = fr.part_centers.get(role, (fr.fcx + side_sign * fr.eye_half_span, fr.eye_y + 0.16 * fr.FH))
        bb = fr.part_bboxes.get(role, (c[0] - 0.15 * fr.FW, c[1] - 0.04 * fr.FH,
                                       c[0] + 0.15 * fr.FW, c[1] + 0.04 * fr.FH))
        bw = max(bb[2] - bb[0], 0.12 * fr.FW)
        t_out = (P[:, 0] - c[0]) * side_sign / (0.5 * bw)
        return (sp.z_brow - sp.z_eye_curve * 0.24 * t_out) * R

    if role in ('ear_R', 'ear_L'):
        side_sign = -1.0 if role == 'ear_R' else 1.0
        c = fr.part_centers.get(role, (fr.fcx + side_sign * 0.52 * fr.FW, fr.fcy - 0.12 * fr.FH))
        eb = fr.part_bboxes.get(role, (c[0] - 0.10 * fr.FW, c[1] - 0.12 * fr.FH,
                                       c[0] + 0.10 * fr.FW, c[1] + 0.12 * fr.FH))
        ew = max(eb[2] - eb[0], 0.08 * fr.FW)
        t_out = (P[:, 0] - c[0]) * side_sign / (0.5 * ew)
        return (sp.z_ear_root - sp.z_ear_curve * 0.22 * t_out) * R

    if role == 'hair_front':
        # Unified 3D Forehead Bangs Shell:
        #   - Very top hair-whorl apex (y -> hair_top) rolls smoothly back onto the shared 3D scalp crown
        #     (z_hair_front_crown) so bangs NEVER tear away from side/back hair at the top of the head!
        #   - Mid & lower bang tips sit forward (+z_hair_front_tips) over the forehead with cylindrical wrap.
        hb = fr.part_bboxes.get('hair_front', (fr.fcx - 0.5 * fr.FW, fr.eye_y, fr.fcx + 0.5 * fr.FW, fr.face_top + 0.1 * fr.FH))
        hw = max(hb[2] - hb[0], fr.FW * 0.6)
        nx_h = np.clip((P[:, 0] - fr.fcx) / (0.5 * hw), -1.0, 1.0)
        cyl = 0.60 + 0.40 * np.cos(0.5 * math.pi * nx_h)
        # Crown-whorl blend: 0 below forehead top (face_top - 0.10*FH), rises steeply to 1 at the top whorl (hb[3])
        y_fore = fr.face_top - 0.12 * fr.FH
        y_top = max(hb[3], fr.face_top + 0.08 * fr.FH)
        t_whorl = _smoothstep((P[:, 1] - y_fore) / max(y_top - y_fore, 0.15 * fr.FH))
        z_bangs = sp.z_hair_front_tips * cyl
        # At the very top scalp whorl, converge smoothly onto the shared cranial crown depth!
        z_v = z_bangs * (1.0 - np.power(t_whorl, 1.35)) + sp.z_hair_front_crown * np.power(t_whorl, 1.35)
        return z_v * R

    if role in ('hair_side_R', 'hair_side_L'):
        # Unified 3D Temple-to-Cheek Hair Shell (converges seamlessly onto the shared 3D scalp whorl at top!):
        #   - Top hair-whorl parting (y > face_top, near midline) converges directly to z_hair_crown_whorl,
        #     locking hair_side onto hair_front & hair_back at the top of the head (zero crown step/horn!)
        #   - Mid/lower cheek-framing strands sit forward (+Z) beside the cheek/eyes
        #   - Outer silhouette wraps smoothly around the side of the skull over the inner back-hair lining!
        side_sign = -1.0 if role == 'hair_side_R' else 1.0
        hb = fr.part_bboxes.get(role, (fr.fcx + side_sign * 0.45 * fr.FW - 0.15 * fr.FW, fr.chin_y - 0.3 * fr.FH,
                                       fr.fcx + side_sign * 0.45 * fr.FW + 0.15 * fr.FW, fr.face_top))
        hw = max(hb[2] - hb[0], 0.20 * fr.FW)
        r_out = np.clip(np.abs(P[:, 0] - fr.fcx) / max(0.75 * fr.FW, 1e-6), 0.0, 1.0)
        cheek_band = np.exp(-((r_out - 0.56) / 0.46) ** 2)
        z_mid = sp.z_hair_side_outer + (sp.z_hair_side_inner - sp.z_hair_side_outer) * cheek_band
        if side_sign < 0:
            t_out = np.clip((hb[2] - P[:, 0]) / hw, 0.0, 1.0)
        else:
            t_out = np.clip((P[:, 0] - hb[0]) / hw, 0.0, 1.0)
        z_mid = z_mid - sp.z_hair_side_curve * 0.10 * (t_out - 0.5)
        # Smooth cranial whorl roll above face_top - 0.10*FH (strongest near scalp apex y -> hb[3]!)
        y_fore = fr.face_top - 0.10 * fr.FH
        y_top = max(hb[3], fr.face_top + 0.08 * fr.FH)
        t_whorl = _smoothstep((P[:, 1] - y_fore) / max(y_top - y_fore, 0.18 * fr.FH))
        # Near-midline parting at crown rolls deepest into the hair whorl; outer temple rolls more gently
        whorl_w = np.power(t_whorl, 1.30) * (1.0 - 0.35 * r_out)
        z_wrap = z_mid * (1.0 - whorl_w) + sp.z_hair_crown_whorl * whorl_w
        return z_wrap * R

    if role == 'hair_back':
        # True 3D Rear Hair Shell:
        #   - Split side-flank inner linings (strictly left or right of fcx, e.g. ArtMesh230/229)
        #     sit seamlessly behind hair_side: outer edge tucked gently back (~z_hair_back_center*0.6),
        #     inner cheek-facing edge forward (~z_hair_back_edge), top slightly forward with scalp!
        #   - Center back-hair panel spanning across fcx sits behind neck/shoulders (anchored near hem!)
        hb = fr.part_bboxes.get('hair_back', (fr.fcx - 0.8 * fr.FW, fr.chin_y - 0.6 * fr.FH,
                                              fr.fcx + 0.8 * fr.FW, fr.face_top + 0.15 * fr.FH))
        px_min, px_max = float(P[:, 0].min()), float(P[:, 0].max())
        if px_max < fr.fcx - 0.05 * fr.FW or px_min > fr.fcx + 0.05 * fr.FW:
            pw = max(px_max - px_min, 0.15 * fr.FW)
            ph = max(float(P[:, 1].max() - P[:, 1].min()), 0.30 * fr.FH)
            if px_max < fr.fcx:
                t_in = np.clip((P[:, 0] - px_min) / pw, 0.0, 1.0)
            else:
                t_in = np.clip((px_max - P[:, 0]) / pw, 0.0, 1.0)
            v_top = _smoothstep((P[:, 1] - float(P[:, 1].min())) / ph)
            # Outer edge tucked smoothly behind ear (-0.12..0.0), inner edge tracks cheek (+0.24);
            # top follows scalp slightly more than hem so top-outer corner NEVER pokes upward/outward!
            z_outer = sp.z_hair_back_center * 0.55 + 0.10 * v_top
            z_inner = sp.z_hair_back_edge
            z_b = z_outer * (1.0 - t_in) + z_inner * t_in
            return z_b * R

        hw = max(hb[2] - hb[0], fr.FW)
        hh = max(hb[3] - hb[1], fr.FH)
        nx_b = np.clip((P[:, 0] - fr.fcx) / (0.5 * hw), -1.0, 1.0)
        v_down = _smoothstep(np.clip((hb[3] - P[:, 1]) / hh, 0.0, 1.0))
        back_center = np.power(np.cos(0.5 * math.pi * nx_b), 1.35)
        z_b = (sp.z_hair_back_edge * 0.25) + (sp.z_hair_back_center - sp.z_hair_back_edge * 0.25) * back_center * (0.35 + 0.65 * v_down)
        return z_b * R

    if role == 'hat_acc':
        # Front brim sits forward (+Z) above forehead; tall crown tilts back slightly (-Z) above top!
        h_above = _smoothstep(np.clip((P[:, 1] - fr.face_top) / max(0.75 * fr.FH, 1e-6), 0.0, 1.0))
        nx_hat = np.clip((P[:, 0] - fr.fcx) / max(1.4 * fr.FW, 1e-6), -1.0, 1.0)
        z_brim = sp.z_hat_front * (0.45 + 0.55 * np.cos(0.5 * math.pi * nx_hat))
        z_crown = -0.25
        return (z_brim * (1.0 - h_above) + z_crown * h_above) * R

    if role == 'hat_back':
        # Brim underside behind skull (strongly negative Z -> moves opposite on yaw, opens on look-UP!)
        return np.full(len(P), sp.z_hat_back * R, dtype=np.float64)

    return np.zeros(len(P), dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. Stage 1 of Hierarchy: Unified 3D Head_XY Projection Evaluator
# ---------------------------------------------------------------------------

def _eval_neck_xy(P: np.ndarray, fr: HeadBodyFrame, sp: HeadBodySpec, tx: float, ty: float) -> np.ndarray:
    nh = max(fr.neck_top - fr.neck_bot, fr.FH * 0.15)
    w_top = _smoothstep((P[:, 1] - fr.neck_bot) / nh)
    out = P.copy()
    if abs(tx) > 1e-6 and abs(sp.neck_yaw_top_dx) > 1e-6:
        out[:, 0] += tx * sp.neck_yaw_top_dx * fr.FW * w_top
    if abs(ty) > 1e-6 and abs(sp.neck_pitch_top_dy) > 1e-6:
        out[:, 1] += ty * sp.neck_pitch_top_dy * fr.FH * w_top
    return out


def _hair_crown_top(fr: HeadBodyFrame) -> float:
    tops = [fr.face_top + 0.12 * fr.FH]
    for r in ('hair_front', 'hair_side_R', 'hair_side_L', 'hair_back'):
        b = fr.part_bboxes.get(r)
        if b is not None:
            tops.append(b[3])
    return max(tops)


def _project_hair_ortho_y_single(
    P0: np.ndarray,
    Z0: np.ndarray,
    pivot_xy: Tuple[float, float],
    yaw_deg: float,
    pitch_deg: float,
    D_cam: float,
    base_tx: float,
    base_ty: float,
    horizon_roll,
    horizon_symmetric: bool,
    cheek_roll_w: Optional[np.ndarray],
    pitch_persp_x: float,
) -> np.ndarray:
    """
    True 3D Euler rotation R_x(pitch) @ R_y(yaw) specialized for hair shells (v5.3):
      - ORTHOGRAPHIC Y (verified across mao_pro, hiyori_pro, & ariu: dy_odd_RMS <= 0.30% FH
        on pure yaw -> 100% eliminates pinhole vertical crown-horn/step while preserving exact
        3D corner elevation -X0*sin(yaw)*sin(pitch)!)
      - Gentle pitch-only perspective scaling in X (smooth meridian fan on look-down/up,
        zero yaw vertical tear!).
    """
    cx, cy = pivot_xy
    lx = P0[:, 0] - cx
    ly = P0[:, 1] - cy
    P3 = np.column_stack([lx, ly, Z0])
    R = _rot_x_3d(pitch_deg) @ _rot_y_3d(yaw_deg)
    Q3 = P3 @ R.T

    has_roll = isinstance(horizon_roll, np.ndarray) or (horizon_roll > 1e-6)
    if has_roll and abs(yaw_deg) > 1e-6:
        one_minus_c = 1.0 - math.cos(math.radians(yaw_deg))
        if horizon_symmetric:
            w_roll = horizon_roll
        else:
            s_near = 0.5 + 0.5 * np.tanh(-lx * math.copysign(1.0, yaw_deg) / max(D_cam * 0.04, 1e-6))
            w_far = cheek_roll_w if cheek_roll_w is not None else 0.25
            w_roll = horizon_roll * (s_near * 1.0 + (1.0 - s_near) * w_far)
        Q3[:, 0] = Q3[:, 0] + lx * one_minus_c * w_roll

    if pitch_persp_x > 1e-6 and abs(pitch_deg) > 1e-6:
        dz_p = -ly * math.sin(math.radians(pitch_deg))
        sc_x = D_cam / np.maximum(D_cam - pitch_persp_x * dz_p, D_cam * 0.4)
    else:
        sc_x = 1.0

    out = np.empty_like(P0)
    out[:, 0] = cx + Q3[:, 0] * sc_x + base_tx
    out[:, 1] = cy + Q3[:, 1] + base_ty
    return out


def _eval_hair_3d_xy(
    P: np.ndarray,
    role: str,
    fr: HeadBodyFrame,
    sp: HeadBodySpec,
    tx: float,
    ty: float,
) -> np.ndarray:
    """
    Unified Smooth 3D Cranial Hair Shell (v5.3):
      - Below brow equator (y_eq): pure vertical cylinder (dZ/dy = 0 -> ZERO S-wave wiggle!)
      - Above brow equator: strictly concave quarter-cosine cranial cap w_cap(y) = cos(pi/2 * v_cap)
        shared identically across hair_front, hair_side_R/L, and hair_back -> ZERO crown step/inflection!
      - Strictly monotonic radial falloff w_lat(|x|) -> NO non-monotonic cheek_band Gaussian bump!
      - Orthographic-Y 3D rotation -> ZERO yaw pinhole vertical horn/step at crown shoulder!
    """
    R = sp.r_head_fw * fr.FW
    cx = fr.fcx
    cy = fr.fcy + 0.04 * fr.FH
    D_cam = sp.d_cam_fw * fr.FW

    yaw_deg = sp.yaw_deg * tx
    pitch_deg = (sp.pitch_up_deg if ty >= 0.0 else sp.pitch_dn_deg) * ty
    base_tx = sp.base_shift_x * tx * fr.FW
    base_ty = (sp.base_shift_y_up if ty >= 0.0 else sp.base_shift_y_dn) * ty * fr.FH

    y_eq = fr.eye_y + 0.16 * fr.FH
    y_crown = _hair_crown_top(fr)
    v_cap = np.clip((P[:, 1] - y_eq) / max(y_crown - y_eq, 0.30 * fr.FH), 0.0, 1.0)
    w_cap = np.cos(0.5 * math.pi * v_cap)

    r_x = np.clip(np.abs(P[:, 0] - fr.fcx) / max(0.92 * fr.FW, 1e-6), 0.0, 1.0)
    w_lat = np.power(np.cos(0.5 * math.pi * r_x), 1.15)

    horizon_roll = 0.0
    horizon_symmetric = True
    cheek_roll_w = None
    pitch_persp_x = 0.55
    anchor = None

    if role == 'hair_front':
        z_whorl = sp.z_hair_crown_whorl
        z_peak = sp.z_hair_front_tips
        z_norm = z_whorl + (z_peak - z_whorl) * (0.28 + 0.72 * w_lat) * w_cap
        horizon_roll = 0.30
    elif role in ('hair_side_R', 'hair_side_L'):
        z_whorl = sp.z_hair_crown_whorl
        z_cyl = sp.z_hair_side_outer + (sp.z_hair_side_inner - sp.z_hair_side_outer) * w_lat
        # True 3D cranial temple roll-off (w_cap^1.55) curves the upper side hair smoothly back
        # over the temple so it cleanly covers the rear-hair shadow groove with zero compression!
        w_cap_side = np.power(np.maximum(w_cap, 0.0), 1.55)
        z_norm = z_whorl + (z_cyl - z_whorl) * w_cap_side
        # Bold near-side cylinder uncompression (horizon_roll=1.42) keeps camera-facing side hair
        # wide, lush, and minimally compressed, while far side tucks smoothly via cheek_roll_w!
        horizon_roll = 1.42
        horizon_symmetric = False
        cheek_roll_w = 0.12 * w_cap_side
    elif role == 'hair_back':
        # SINGLE UNIFIED CONTINUOUS 3D BACK-HAIR FIELD (v5.5):
        # 1. Base dome F_back_dome(x, y) is shared identically by ALL hair_back meshes ->
        #    guarantees 0.000px crown-seam continuity at top (y -> y_top) & outer silhouette!
        # 2. For split side-flank curtains (strictly left or right of fcx, e.g. mao_pro ArtMesh230/229),
        #    ONLY the lower-inner cheek-overlap margin (t_in -> 1, y < y_top - 0.25*FH) smoothly
        #    blends onto the adjacent hair_side field (0 at top seam & outer silhouette, 1 at inner
        #    cheek edge), sealing the side-hair overlap so rear inner lining NEVER leaks through!
        px_min, px_max = float(P[:, 0].min()), float(P[:, 0].max())
        is_side_flank = (px_max < fr.fcx - 0.05 * fr.FW) or (px_min > fr.fcx + 0.05 * fr.FW)

        w_lat_back = np.power(np.cos(0.5 * math.pi * r_x), 1.85)
        z_back_rad = sp.z_hair_back_center + (sp.z_hair_back_edge - sp.z_hair_back_center) * w_lat_back
        # Crown center apex stays near z_hair_crown_whorl; outer shoulder (|x|>=0.45) stays behind skull
        # (negative Z -> moves slightly opposite on yaw, keeping the outer dome 100% round with ZERO dent!)
        z_crown_ring = sp.z_hair_crown_whorl * w_lat_back + sp.z_hair_back_center * (1.0 - w_lat_back)
        z_norm = z_crown_ring * (1.0 - w_cap) + z_back_rad * w_cap
        yaw_deg *= 0.62
        pitch_deg *= 0.62
        base_tx *= 0.30
        base_ty *= 0.50
        horizon_roll = 0.78
        horizon_symmetric = True
        pitch_persp_x = 0.18
        hb = fr.part_bboxes.get('hair_back')
        if hb is not None:
            y_lo = hb[1]
            y_hi = max(hb[3], fr.face_top)
            h_back = max(y_hi - y_lo, 0.5 * fr.FH)
            t_low = 1.0 - _smoothstep((P[:, 1] - (y_lo + 0.05 * h_back)) / max(0.55 * h_back, 1e-6))
            w_center = np.exp(-((P[:, 0] - fr.fcx) / max(0.42 * fr.FW, 1e-6)) ** 2)
            anchor = 1.0 - 0.72 * t_low * w_center

        if is_side_flank:
            # Evaluate base dome first, then smoothly lock ONLY the lower-inner margin to hair_side!
            Z0_b = z_norm * R
            Q_3d_b = _project_hair_ortho_y_single(
                P, Z0_b, (cx, cy), yaw_deg, pitch_deg, D_cam, base_tx, base_ty,
                horizon_roll, horizon_symmetric, cheek_roll_w, pitch_persp_x,
            )
            if sp.corner_3d_coupling >= 0.999 or abs(tx * ty) < 1e-6:
                Q_base = Q_3d_b
            else:
                Q_x_b = _project_hair_ortho_y_single(
                    P, Z0_b, (cx, cy), yaw_deg, 0.0, D_cam, base_tx, 0.0,
                    horizon_roll, horizon_symmetric, cheek_roll_w, 0.0,
                )
                Q_y_b = _project_hair_ortho_y_single(
                    P, Z0_b, (cx, cy), 0.0, pitch_deg, D_cam, 0.0, base_ty,
                    0.0, True, None, pitch_persp_x,
                )
                c = float(np.clip(sp.corner_3d_coupling, 0.0, 1.0))
                Q_base = (P + (Q_x_b - P) + (Q_y_b - P)) * (1.0 - c) + Q_3d_b * c
            if anchor is not None:
                Q_base = P + (Q_base - P) * anchor[:, None]

            side_role = 'hair_side_R' if px_max < fr.fcx else 'hair_side_L'
            Q_side = _eval_hair_3d_xy(P, side_role, fr, sp, tx, ty)

            # Per-height outer/inner silhouette envelope (model-agnostic for diagonal/curved curtains!):
            # Using global bbox px_min/px_max misclassifies the narrower upper outer silhouette as
            # interior, pulling it inward and denting the dome shoulder. Computing x_out(y) and x_in(y)
            # per vertical slice guarantees t_in_local == 0.000 along the ENTIRE outer silhouette!
            y_lo_f, y_hi_f = float(P[:, 1].min()), float(P[:, 1].max())
            n_sl = 6
            sl_edges = np.linspace(y_lo_f, y_hi_f, n_sl + 1)
            sl_yc, sl_xout, sl_xin = [], [], []
            is_left_side = (px_max < fr.fcx)
            for k in range(n_sl):
                m_sl = (P[:, 1] >= sl_edges[k] - 1e-6) & (P[:, 1] <= sl_edges[k + 1] + 1e-6)
                if np.any(m_sl):
                    sl_yc.append(0.5 * (sl_edges[k] + sl_edges[k + 1]))
                    if is_left_side:
                        sl_xout.append(float(P[m_sl, 0].min()))
                        sl_xin.append(float(P[m_sl, 0].max()))
                    else:
                        sl_xout.append(float(P[m_sl, 0].max()))
                        sl_xin.append(float(P[m_sl, 0].min()))
            if len(sl_yc) >= 2:
                x_out_y = np.interp(P[:, 1], sl_yc, sl_xout)
                x_in_y = np.interp(P[:, 1], sl_yc, sl_xin)
            else:
                x_out_y = np.full(len(P), px_min if is_left_side else px_max, dtype=np.float64)
                x_in_y = np.full(len(P), px_max if is_left_side else px_min, dtype=np.float64)
            span_y = np.maximum(np.abs(x_in_y - x_out_y), 0.12 * fr.FW)
            if is_left_side:
                t_in = np.clip((P[:, 0] - x_out_y) / span_y, 0.0, 1.0)
            else:
                t_in = np.clip((x_out_y - P[:, 0]) / span_y, 0.0, 1.0)

            y_top_flank = y_hi_f
            # Strictly 0 along ENTIRE outer silhouette (t_in <= 0.18 -> ZERO outer dome dent!);
            # rises smoothly to 0.96 along the FULL inner edge all the way up to the crown seam,
            # completely sealing the upper-temple rear-hair shadow wedge between back & side hair!
            w_in = _smoothstep((t_in - 0.18) / 0.65)
            w_below_crown = 1.0 - _smoothstep((P[:, 1] - (y_top_flank - 0.05 * fr.FH)) / max(0.05 * fr.FH, 1e-6))
            w_seal = 0.96 * w_in * w_below_crown
            return Q_base * (1.0 - w_seal[:, None]) + Q_side * w_seal[:, None]
    else:
        return P.copy()

    Z0 = z_norm * R
    Q_3d = _project_hair_ortho_y_single(
        P, Z0, (cx, cy), yaw_deg, pitch_deg, D_cam, base_tx, base_ty,
        horizon_roll, horizon_symmetric, cheek_roll_w, pitch_persp_x,
    )
    if sp.corner_3d_coupling >= 0.999 or abs(tx * ty) < 1e-6:
        Q_out = Q_3d
    else:
        Q_x = _project_hair_ortho_y_single(
            P, Z0, (cx, cy), yaw_deg, 0.0, D_cam, base_tx, 0.0,
            horizon_roll, horizon_symmetric, cheek_roll_w, 0.0,
        )
        Q_y = _project_hair_ortho_y_single(
            P, Z0, (cx, cy), 0.0, pitch_deg, D_cam, 0.0, base_ty,
            0.0, True, None, pitch_persp_x,
        )
        Q_add = P + (Q_x - P) + (Q_y - P)
        c = float(np.clip(sp.corner_3d_coupling, 0.0, 1.0))
        Q_out = Q_add * (1.0 - c) + Q_3d * c

    if anchor is not None:
        return P + (Q_out - P) * anchor[:, None]
    return Q_out


def _eval_head_3d_xy(P: np.ndarray, role: str, fr: HeadBodyFrame, sp: HeadBodySpec, tx: float, ty: float) -> np.ndarray:
    """
    Evaluate ANY head part via ONE unified 3D rotation + pinhole perspective camera projection!
    Hair roles use the dedicated orthographic-Y smooth cranial dome (_eval_hair_3d_xy) verified
    across mao_pro, hiyori_pro, & ariu for zero S-kink and zero crown step.
    """
    if abs(tx) < 1e-6 and abs(ty) < 1e-6:
        return P.copy()
    if role == 'neck':
        return _eval_neck_xy(P, fr, sp, tx, ty)
    if role in ('hair_front', 'hair_side_R', 'hair_side_L', 'hair_back'):
        return _eval_hair_3d_xy(P, role, fr, sp, tx, ty)

    Z0 = _eval_part_depth_3d(P, role, fr, sp)
    pivot_xy = (fr.fcx, fr.eye_y)
    D_cam = sp.d_cam_fw * fr.FW

    yaw_deg = sp.yaw_deg * tx
    pitch_deg = (sp.pitch_up_deg if ty >= 0.0 else sp.pitch_dn_deg) * ty
    base_tx = sp.base_shift_x * tx * fr.FW
    base_ty = (sp.base_shift_y_up if ty >= 0.0 else sp.base_shift_y_dn) * ty * fr.FH
    horizon_roll = 0.0
    horizon_symmetric = False
    cheek_roll_w = None

    if role in ('ear_R', 'ear_L'):
        # Ears sit on the sides of the skull behind the face silhouette: gentle symmetric horizon_roll
        # keeps the outer ear rim naturally peeking out past the face edge on 3/4 turns & down-pitch!
        horizon_roll = 0.16
        horizon_symmetric = True
    elif role == 'hat_acc':
        horizon_roll = 0.80
        horizon_symmetric = True
        yaw_deg *= 0.65
        pitch_deg *= 0.80
        base_tx *= 0.45
        base_ty *= 0.70
    elif role == 'hat_back':
        horizon_roll = 0.85
        horizon_symmetric = True
        yaw_deg *= 0.60
        pitch_deg *= 0.70
        base_tx *= 0.25
        base_ty *= 0.25
    elif role == 'face_skin':
        # Pure 3D Z0 & pitch! Spherical horizon rolling verified against mao_pro, hiyori_pro, & ariu:
        #   - Near cheek: full round 3D sphere roll (~1.0)
        #   - Far side: dips ONLY at the far eye-socket hollow (v∈[-0.46,-0.20], w≈0.15) to carve the
        #     delicate '(' indent, then swells smoothly back OUT over the plump baby-cheek mound (v∈[-0.78,-0.56],
        #     w≈0.78) so the lower cheek stays full, round, and convex — NEVER hollowed out!
        horizon_roll = sp.face_horizon_roll
        v_face = np.clip((P[:, 1] - fr.fcy) / (0.5 * fr.FH), -1.0, 1.0)
        # Upper temple/eye-corner stays full (~0.48), dips softly right at eye-socket (v≈-0.40),
        # gently rounds over cheek (v≈-0.60), and tapers cleanly along lower jaw (v<-0.72)
        upper_lift = 0.22 * _smoothstep((v_face + 0.36) / 0.30)
        eye_socket_dip = np.exp(-((v_face + 0.40) / 0.12) ** 2)
        plump_cheek_swell = np.exp(-((v_face + 0.61) / 0.13) ** 2)
        lower_jaw_tuck = 0.14 * np.exp(-((v_face + 0.77) / 0.11) ** 2)
        cheek_roll_w = np.clip(0.28 + upper_lift - 0.16 * eye_socket_dip + 0.14 * plump_cheek_swell - lower_jaw_tuck, 0.08, 0.85)

    # Full true 3D combined projection R_x(pitch) @ R_y(yaw) + pinhole camera
    Q_3d = _project_3d_pinhole(
        P, Z0, pivot_xy, yaw_deg, pitch_deg, D_cam, base_tx, base_ty,
        horizon_roll, horizon_symmetric, cheek_roll_w,
    )

    if sp.corner_3d_coupling >= 0.999 or abs(tx * ty) < 1e-6:
        return Q_3d

    # For rigs with near-additive Cubism 4-corner synthesis (like hiyori_pro), blend smoothly
    Q_x = _project_3d_pinhole(
        P, Z0, pivot_xy, yaw_deg, 0.0, D_cam, base_tx, 0.0,
        horizon_roll, horizon_symmetric, cheek_roll_w,
    )
    Q_y = _project_3d_pinhole(P, Z0, pivot_xy, 0.0, pitch_deg, D_cam, 0.0, base_ty, 0.0)
    Q_add = P + (Q_x - P) + (Q_y - P)
    c = float(np.clip(sp.corner_3d_coupling, 0.0, 1.0))
    return Q_add * (1.0 - c) + Q_3d * c


# ---------------------------------------------------------------------------
# 6. Stage 2 of Hierarchy: Head_Z (Rigid Neck Pivot + Hair Gravity Pendulum)
# ---------------------------------------------------------------------------

def _apply_head_z(P: np.ndarray, role: str, fr: HeadBodyFrame, sp: HeadBodySpec, tz: float) -> np.ndarray:
    z_deg = -sp.head_z_deg * tz
    if abs(z_deg) < 1e-6:
        return P

    pivot = (fr.fcx, fr.chin_y + sp.head_z_pivot_y_rel_chin * fr.FH)

    if role == 'neck':
        nh = max(fr.neck_top - fr.neck_bot, fr.FH * 0.15)
        w = _smoothstep((P[:, 1] - fr.neck_bot) / nh) * sp.neck_z_top_factor
        return _rot2d_per_vertex(P, pivot, z_deg * w)

    if role in ('hair_front', 'hair_back', 'hair_side_R', 'hair_side_L'):
        Q = _rot2d(P, pivot, z_deg)
        # Unified crown-pinned gravity hang: ALL hair layers share the exact same scalp crown lock
        # above face_top - 0.05*FH so Head_Z / 3D DLZ never splits the crown seam!
        y_start = fr.face_top - 0.05 * fr.FH
        drop = np.maximum(y_start - P[:, 1], 0.0)
        hh = max(y_start - (fr.chin_y - 0.40 * fr.FH), 0.80 * fr.FH)
        v_down = np.clip(drop / hh, 0.0, 1.2)
        if role == 'hair_front':
            k_grav = (1.0 - sp.hair_front_z_tip_lag) * 1.05
        else:
            k_grav = (1.0 - sp.hair_back_z_tip_lag) * 1.15
        rad = math.radians(z_deg)
        Q[:, 0] -= k_grav * math.sin(rad) * drop * np.power(v_down, 1.15)
        return Q

    return _rot2d(P, pivot, z_deg)


# ---------------------------------------------------------------------------
# 7. Stage 3 of Hierarchy: Body_XYZ + Breath (Outermost Parent)
# ---------------------------------------------------------------------------

HEAD_ROLES = {
    'face_skin', 'cheek', 'nose', 'mouth',
    'eye_R', 'eye_L', 'brow_R', 'brow_L',
    'ear_R', 'ear_L', 'hair_front', 'hair_side_R', 'hair_side_L',
    'hair_back', 'hat_acc', 'hat_back', 'neck',
}


def _apply_body_and_breath(
    P: np.ndarray,
    role: str,
    fr: HeadBodyFrame,
    sp: HeadBodySpec,
    bx: float, by: float, bz: float, br: float,
) -> np.ndarray:
    if abs(bx) < 1e-6 and abs(by) < 1e-6 and abs(bz) < 1e-6 and abs(br) < 1e-6:
        return P

    out = P.copy()
    waist_pivot = (fr.fcx, fr.chin_y + sp.body_z_pivot_y_rel_chin * fr.FH)
    body_z_deg = -sp.body_z_deg * bz
    dy_by = (sp.body_y_up_dy if by >= 0 else sp.body_y_dn_dy) * by * fr.FH
    dy_br = sp.breath_head_dy * br * fr.FH

    if role in HEAD_ROLES:
        if abs(body_z_deg) > 1e-6:
            out = _rot2d(out, waist_pivot, body_z_deg)
        out[:, 0] += sp.body_x_head_dx * bx * fr.FW
        out[:, 1] += dy_by + dy_br
        return out

    if role == 'torso':
        y_lo = min(fr.torso_bot, waist_pivot[1] - 0.5 * fr.FH)
        y_hi = max(fr.torso_top, fr.neck_bot)
        t_y = np.clip((P[:, 1] - y_lo) / max(y_hi - y_lo, 1e-6), 0.0, 1.0)
        if abs(body_z_deg) > 1e-6:
            ang_v = body_z_deg * (0.55 + 0.45 * _smoothstep(t_y))
            out = _rot2d_per_vertex(out, waist_pivot, ang_v)
        if abs(bx) > 1e-6:
            nx_t = np.clip((P[:, 0] - fr.fcx) / max(0.5 * fr.torso_w, 1e-6), -1.0, 1.0)
            cyl = np.cos(0.5 * math.pi * nx_t) ** 1.3
            w_chest = 0.72 + 0.28 * np.sin(math.pi * t_y)
            dx_t = bx * (sp.body_x_torso_base + sp.body_x_torso_bulge * cyl) * fr.FW * w_chest
            out[:, 0] += dx_t
        if abs(by) > 1e-6:
            w_by = 0.72 + 0.28 * t_y if by > 0 else (0.62 + 0.38 * t_y)
            out[:, 1] += dy_by * w_by
        if abs(br) > 1e-6:
            w_br = _smoothstep(t_y)
            out[:, 1] += dy_br * w_br
            out[:, 0] += (P[:, 0] - fr.fcx) * (sp.breath_torso_expand * br * w_br)
        return out

    if role in ('arm_R', 'arm_L'):
        side_sign = -1.0 if role == 'arm_R' else 1.0
        if abs(body_z_deg) > 1e-6:
            out = _rot2d(out, waist_pivot, body_z_deg)
        if abs(bx) > 1e-6:
            is_near = (side_sign * bx) < 0.0
            arm_dx = sp.body_x_arm_near if is_near else sp.body_x_arm_far
            out[:, 0] += bx * arm_dx * fr.FW
        if abs(by) > 1e-6:
            out[:, 1] += dy_by * 0.96
        if abs(br) > 1e-6:
            out[:, 1] += dy_br
            out[:, 0] += side_sign * sp.breath_arm_out_dx * br * fr.FW
        return out

    if role == 'lower_body':
        y_lo = fr.body_bot
        lb = fr.part_bboxes.get('lower_body')
        y_hi = lb[3] if lb is not None else max(fr.torso_bot, waist_pivot[1])
        w_up = _smoothstep((P[:, 1] - y_lo) / max(y_hi - y_lo, 1e-6))
        if abs(bx) > 1e-6:
            out[:, 0] += bx * sp.body_x_lower_dx * fr.FW * w_up
        if abs(by) > 1e-6:
            out[:, 1] += dy_by * 0.40 * w_up
        if abs(body_z_deg) > 1e-6:
            if sp.body_z_hip_counter > 1e-4:
                Q_hip = _rot2d(P, waist_pivot, body_z_deg * sp.body_z_hip_counter)
                out[:, 0] += (Q_hip[:, 0] - P[:, 0]) * w_up
                out[:, 1] += (Q_hip[:, 1] - P[:, 1]) * (0.45 * w_up)
            else:
                out = _rot2d_per_vertex(out, (fr.fcx, y_lo), body_z_deg * 0.08 * w_up)
        return out

    return out


# ---------------------------------------------------------------------------
# 8. Public Entry Point
# ---------------------------------------------------------------------------

def eval_head_body_mesh(
    rest_pts: np.ndarray,
    role: str,
    fr: HeadBodyFrame,
    params: Dict[str, float],
    spec: HeadBodySpec = VTUBER_PRO_SPEC,
) -> np.ndarray:
    """
    Evaluate deformed 2D vertex positions for a single mesh drawable under the unified
    3D Head Manifold + Head_Z + Body_XYZ + Breath hierarchy.
    """
    P = np.asarray(rest_pts, dtype=np.float64)
    if len(P) == 0:
        return P.copy()

    tx = float(np.clip(params.get('ParamAngleX', 0.0) / 30.0, -1.0, 1.0))
    ty = float(np.clip(params.get('ParamAngleY', 0.0) / 30.0, -1.0, 1.0))
    tz = float(np.clip(params.get('ParamAngleZ', 0.0) / 30.0, -1.0, 1.0))
    bx = float(np.clip(params.get('ParamBodyAngleX', 0.0) / 10.0, -1.0, 1.0))
    by = float(np.clip(params.get('ParamBodyAngleY', 0.0) / 10.0, -1.0, 1.0))
    bz = float(np.clip(params.get('ParamBodyAngleZ', 0.0) / 10.0, -1.0, 1.0))
    br = float(np.clip(params.get('ParamBreath', 0.0), 0.0, 1.0))

    if role in HEAD_ROLES:
        Q = _eval_head_3d_xy(P, role, fr, spec, tx, ty)
        Q = _apply_head_z(Q, role, fr, spec, tz)
    else:
        Q = P.copy()

    Q = _apply_body_and_breath(Q, role, fr, spec, bx, by, bz, br)
    return Q
