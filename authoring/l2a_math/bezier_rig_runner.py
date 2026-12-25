"""Production Live2D C^inf Bezier Warp Deformer Rigging Engine & CLI Pipeline (v2.0).

Combines all 4 frozen `l2a_math` mathematical engines (`mesh_topology_v2`, `face_morph_v2`,
`head_body_morph_v2`, `physics_morph_v2`) with our differentiable 20-group C^inf Bernstein-Bezier
Warp Deformer 9-keyform engine (`bezier_warp_solver.py`) and zero-halo premultiplied rasterizer
(`rig_renderer_v2.py`).

Supports two production workflows via CLI or Python API:
  1. `solve`: Fit all 6 Artist Ground-Truth extreme keyforms (`UL, UR, L, R, DL, DR`) in parallel,
     derive pure `Up (0,+30)` & `Down (0,-30)` via symmetric pitch extraction, and save `.npz`.
  2. `verify`: Load a PSD + solved `.npz` keyform table and run full Stages 1-4 verification
     (Stage 1 ArtMeshes, Stage 2 Face/Mouth Matrix, Stage 3A 9-Axis Head, Stage 3B Full-Body Magenta
     XYZ Stress, 400% Extreme Zoom, optional 6-pose GT X-Ray Overlay, and 216-frame HD Physics Demo).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace as dc_replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

import bezier_warp_solver as bws
import face_morph_v2 as fm2
import head_body_morph_v2 as hb2
import physics_morph_v2 as pm2
import rig_renderer_v2 as rr2


class BezierLive2DRig:
    """Production Live2D Cubism-Native C^inf Bezier Warp Deformer Rig (Stages 1-4, `InvTri == 0`)."""

    def __init__(
        self,
        layers: List[rr2.RigLayer],
        W: int,
        H: int,
        npz_path: str,
        anti_fold: bool = True,
    ):
        self.layers = layers
        self.by_name = {L.name: L for L in layers}
        self.W = W
        self.H = H
        self.anti_fold = anti_fold

        self.keyforms, self.domains, self.roi_sq = bws.load_keyform_table_npz(npz_path)

        # Stage 2, Stage 3B & Stage 4 anatomical frames (frozen v1.0.0 engines)
        self.eye_R_geom = fm2.extract_eye_geometry(
            "R", self.by_name["eye_R_sclera"].pts_rest, self.by_name["eye_R_lash_upper"].pts_rest,
            self.by_name["eye_R_iris_pupil"].pts_rest, self.by_name["eye_R_lash_lower"].pts_rest,
        )
        self.eye_L_geom = fm2.extract_eye_geometry(
            "L", self.by_name["eye_L_sclera"].pts_rest, self.by_name["eye_L_lash_upper"].pts_rest,
            self.by_name["eye_L_iris_pupil"].pts_rest, self.by_name["eye_L_lash_lower"].pts_rest,
        )
        self.eye_spec = fm2.VTUBER_PLUS_EYE_SPEC

        ul_L = self.by_name["mouth_lip_skin_upper"]
        lum = ul_L.rgba[:, :, :3].mean(axis=2)
        dark_lip = (ul_L.rgba[:, :, 3] > 120) & (lum < 155)
        ys_l, xs_l = np.where(dark_lip)
        vis_lip_xy = (
            np.column_stack([xs_l + ul_L.bbox[0], ys_l + ul_L.bbox[1]]).astype(np.float64)
            if len(xs_l) >= 4 else None
        )
        self.mouth_geom = fm2.extract_mouth_geometry(
            self.by_name["mouth_lip_skin_upper"].pts_rest,
            self.by_name["mouth_lip_skin_lower"].pts_rest,
            visible_lip_xy=vis_lip_xy, rest_is_closed=True,
        )

        grouped_yup: Dict[str, List[np.ndarray]] = {}
        for L in layers:
            if L.visible:
                grouped_yup.setdefault(L.role3, []).append(self._to_yup(L.pts_rest))
        self.hb_frame = hb2.extract_head_body_frame(grouped_yup)
        self.hb_spec = dc_replace(
            hb2.VTUBER_PRO_SPEC,
            head_z_pivot_y_rel_chin=-0.035,
            neck_z_top_factor=0.55,
        )
        self.phys_spec = pm2.build_vtuber_pro_phys_spec()

        self.mouth_geom.scale_h = max(self.mouth_geom.scale_h, 0.115 * self.hb_frame.FW)
        self.mouth_geom.half_w0 = max(self.mouth_geom.half_w0, 0.045 * self.hb_frame.FW)

        face_rest = self.by_name["face_skin_base_full"].pts_rest
        self.chin_vidx = int(np.argmax(face_rest[:, 1]))

        self.button_anchors: Dict[str, Tuple[str, np.ndarray]] = {}
        for rider, host in [("pvc_snap_button_R", "pvc_front_flap_R"), ("pvc_snap_button_L", "pvc_front_flap_L")]:
            if rider in self.by_name and host in self.by_name:
                rc = self.by_name[rider].pts_rest.mean(axis=0)
                hp = self.by_name[host].pts_rest
                self.button_anchors[rider] = (host, np.argsort(np.sum((hp - rc[None, :]) ** 2, axis=1))[:min(6, len(hp))])

        self.cursor_host = "hair_bangs_L" if "hair_bangs_L" in self.by_name else None
        self.cursor_host_nn: Optional[np.ndarray] = None
        if self.cursor_host and "hairpin_windows_cursor" in self.by_name:
            cc = self.by_name["hairpin_windows_cursor"].pts_rest.mean(axis=0)
            hp = self.by_name[self.cursor_host].pts_rest
            self.cursor_host_nn = np.argsort(np.sum((hp - cc[None, :]) ** 2, axis=1))[:min(14, len(hp))]

    def _to_yup(self, pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        out[:, 1] = self.H - pts[:, 1]
        return out

    def _to_ydown(self, pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        out[:, 1] = self.H - pts[:, 1]
        return out

    def _physics_params_for_layer(self, layer_name: str, phys_p: Dict[str, float]) -> Dict[str, float]:
        if layer_name == "hair_side_R_outer":
            out_p = dict(phys_p)
            if "ParamHairSideROuter" in phys_p:
                v = float(phys_p["ParamHairSideROuter"])
                out_p["ParamHairSideR"] = v
                out_p["ParamHairSideR2"] = float(phys_p.get("ParamHairSideROuter2", v * 0.88))
            elif "ParamHairSideR" in phys_p:
                out_p["ParamHairSideR"] = float(np.clip(phys_p["ParamHairSideR"] * 1.12, -1.25, 1.25))
            if "ParamHairSideFuwaOuter" in phys_p:
                out_p["ParamHairSideFuwa"] = float(phys_p["ParamHairSideFuwaOuter"])
            return out_p
        if layer_name == "hair_side_L_outer":
            out_p = dict(phys_p)
            if "ParamHairSideLOuter" in phys_p:
                v = float(phys_p["ParamHairSideLOuter"])
                out_p["ParamHairSideL"] = v
                out_p["ParamHairSideL2"] = float(phys_p.get("ParamHairSideLOuter2", v * 0.88))
            elif "ParamHairSideL" in phys_p:
                out_p["ParamHairSideL"] = float(np.clip(phys_p["ParamHairSideL"] * 1.12, -1.25, 1.25))
            if "ParamHairSideFuwaOuter" in phys_p:
                out_p["ParamHairSideFuwa"] = float(phys_p["ParamHairSideFuwaOuter"])
            return out_p
        return phys_p

    def evaluate_all(
        self,
        params: Dict[str, float],
        mouth_spec: Optional[Dict[str, Any]] = None,
        physics_params: Optional[Dict[str, float]] = None,
        braid_angles: Optional[Sequence[float]] = None,
    ) -> Tuple[Dict[str, np.ndarray], int]:
        """Evaluate exact Live2D Cubism parent-child deformation hierarchy across all layers (`InvTri == 0`)."""
        eye_open_R = float(params.get("ParamEyeROpen", 1.0))
        eye_open_L = float(params.get("ParamEyeLOpen", 1.0))
        eye_smile_R = float(params.get("ParamEyeRSmile", 0.0))
        eye_smile_L = float(params.get("ParamEyeLSmile", 0.0))
        eb_x = float(params.get("ParamEyeBallX", 0.0))
        eb_y = float(params.get("ParamEyeBallY", 0.0))
        eb_form = float(params.get("ParamEyeBallForm", 0.0))
        brow_y = float(params.get("ParamBrowY", 0.0))
        phys_p = physics_params or {}

        ax = float(np.clip(params.get("ParamAngleX", 0.0), -30.0, 30.0))
        ay = float(np.clip(params.get("ParamAngleY", 0.0), -30.0, 30.0))
        tz = float(np.clip(params.get("ParamAngleZ", 0.0) / 30.0, -1.0, 1.0))
        bx = float(np.clip(params.get("ParamBodyAngleX", 0.0) / 10.0, -1.0, 1.0))
        by = float(np.clip(params.get("ParamBodyAngleY", 0.0) / 10.0, -1.0, 1.0))
        bz = float(np.clip(params.get("ParamBodyAngleZ", 0.0) / 10.0, -1.0, 1.0))
        br = float(np.clip(params.get("ParamBreath", 0.0), 0.0, 1.0))

        # Step A: Rest-space Stage 2 Expressions + Stage 4 Dynamics
        local_s2_s4_yup: Dict[str, np.ndarray] = {}
        eye_role_map = {
            "sclera": "eyewhite", "iris_pupil": "iris", "highlight": "highlight",
            "lash_lower": "lower_lash", "lash_upper": "upper_lash", "eyelid_crease": "crease",
        }
        mouth_role_map = {
            "mouth_inside": "inside", "mouth_tongue": "tongue", "mouth_teeth_upper": "teeth_upper",
            "mouth_lip_skin_lower": "lower_lip", "mouth_lip_skin_upper": "upper_lip",
        }

        for L in self.layers:
            pts = L.pts_rest.copy()
            if L.name.startswith("eye_R_") or L.name.startswith("eye_L_"):
                side = "R" if L.name.startswith("eye_R_") else "L"
                suffix = L.name[6:]
                if suffix in eye_role_map:
                    geom = self.eye_R_geom if side == "R" else self.eye_L_geom
                    op = eye_open_R if side == "R" else eye_open_L
                    sm = eye_smile_R if side == "R" else eye_smile_L
                    pts = fm2.eval_eyeball_9way(geom, pts, eye_role_map[suffix], eb_x, eb_y, eb_form, self.eye_spec)
                    pts = fm2.eval_eye_blink_smile(geom, pts, eye_role_map[suffix], op, sm, self.eye_spec)
            elif L.name in ("brow_R", "brow_L") and abs(brow_y) > 1e-5:
                pts[:, 1] -= brow_y * (0.18 * self.eye_R_geom.ew_h)
            elif L.name in mouth_role_map and mouth_spec is not None:
                pts = fm2.eval_mouth_morph_v2(self.mouth_geom, pts, mouth_role_map[L.name], mouth_spec)
                if L.name == "mouth_lip_skin_lower":
                    chin_y_ydown = float(self.by_name["face_skin_base_full"].pts_rest[self.chin_vidx, 1])
                    y_max_safe = chin_y_ydown - 6.0
                    excess = pts[:, 1] - y_max_safe
                    if np.any(excess > 0.0):
                        pts[:, 1] = np.where(excess > 0.0, y_max_safe - 0.5 * np.exp(-excess), pts[:, 1])

            pts_yup = self._to_yup(pts)
            if L.phys4 is not None and (phys_p or braid_angles is not None):
                layer_phys = self._physics_params_for_layer(L.name, phys_p)
                if L.phys4 == "braid" and braid_angles is not None:
                    pts_yup = pm2.apply_part_physics(
                        pts_yup, "braid", layer_phys, fw=self.hb_frame.FW,
                        spec=self.phys_spec, x_axis=self.hb_frame.fcx,
                        tris=L.tris, bone_angles=braid_angles, skin_pivots=L.skin_pivots_yup,
                    )
                elif L.phys4 != "braid":
                    pts_yup = pm2.apply_part_physics(
                        pts_yup, L.phys4, layer_phys, fw=self.hb_frame.FW,
                        spec=self.phys_spec, x_axis=self.hb_frame.fcx, tris=L.tris,
                    )
            local_s2_s4_yup[L.name] = pts_yup

        if self.cursor_host and self.cursor_host_nn is not None and "hairpin_windows_cursor" in local_s2_s4_yup:
            hr = self._to_yup(self.by_name[self.cursor_host].pts_rest)
            hd = local_s2_s4_yup[self.cursor_host]
            d_phys = (hd[self.cursor_host_nn] - hr[self.cursor_host_nn]).mean(axis=0)
            local_s2_s4_yup["hairpin_windows_cursor"] = local_s2_s4_yup["hairpin_windows_cursor"] + d_phys[None, :]

        # Step B: Native Live2D 4-Corner Bilinear C^inf Bezier Warp Deformers -> Head Z -> Body XYZ + Breath
        has_head_xy = (abs(ax) > 1e-4) or (abs(ay) > 1e-4)
        grids_xy = bws.eval_bilinear_keyform_grids(self.keyforms, ax, ay) if has_head_xy else None

        out_ydown: Dict[str, np.ndarray] = {}
        inv_total = 0

        for L in self.layers:
            if L.name in self.button_anchors:
                continue

            grp = bws.get_deformer_group(L.name)
            pts_yup = local_s2_s4_yup[L.name]

            if grp is not None:
                if has_head_xy:
                    pts_yd = self._to_ydown(pts_yup)
                    pts_yd = bws.invert_group_warp_to_forward_mesh_pts(
                        pts_yd, grp, grids_xy, self.domains, n_iters=9, roi_sq=self.roi_sq
                    )
                    pts_xy_yup = self._to_yup(pts_yd)
                else:
                    pts_xy_yup = pts_yup
                q_z = hb2._apply_head_z(pts_xy_yup, L.role3, self.hb_frame, self.hb_spec, tz)
                pts_s3_yup = hb2._apply_body_and_breath(q_z, L.role3, self.hb_frame, self.hb_spec, bx, by, bz, br)
            else:
                pts_s3_yup = hb2.eval_head_body_mesh(pts_yup, L.role3, self.hb_frame, params, self.hb_spec)

            pts_final = self._to_ydown(pts_s3_yup)
            if self.anti_fold:
                pts_final = rr2.enforce_zero_inversions(L.pts_rest, pts_final, L.tris, max_iters=12)
            if L.visible:
                inv_total += fm2.count_inverted_tris(L.pts_rest, pts_final, L.tris)
            out_ydown[L.name] = pts_final

        # Step C: Rigid Snap Button Carry
        for rider, (host, nn) in self.button_anchors.items():
            L_r = self.by_name[rider]
            a_s, b_s, c0, c1 = rr2._fit_2d_similarity(self.by_name[host].pts_rest[nn], out_ydown[host][nn])
            pts_final = rr2._apply_2d_similarity_pts(L_r.pts_rest, a_s, b_s, c0, c1)
            if self.anti_fold:
                pts_final = rr2.enforce_zero_inversions(L_r.pts_rest, pts_final, L_r.tris, max_iters=12)
            if L_r.visible:
                inv_total += fm2.count_inverted_tris(L_r.pts_rest, pts_final, L_r.tris)
            out_ydown[rider] = pts_final

        return out_ydown, inv_total


# ---------------------------------------------------------------------------
# Parallel 6-GT Keyform Solver & X-Ray Proof Helpers
# ---------------------------------------------------------------------------

def _worker_solve_one(task: Tuple[str, str, str, float, float, str, Tuple[int, int, int, int]]):
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    cv2.setNumThreads(2)

    psd_path, key, label, ax, ay, gt_path, roi_sq = task
    layers, _, _ = rr2.load_and_build_stage1(psd_path)
    gt_bgr = cv2.imread(gt_path)
    assert gt_bgr is not None, f"Failed to read GT image: {gt_path}"
    gt_rgb = cv2.resize(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB), (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
    grids, doms, _, mae384 = bws.solve_keyform_deformers(layers, gt_rgb, ax, ay, label=label, roi_sq=roi_sq)
    return key, grids, doms, mae384


def solve_all_gt_keyforms(
    psd_path: str,
    gt_specs: List[Tuple[str, str, float, float, str]],
    npz_out: str,
    max_workers: int = 3,
    roi_sq: Tuple[int, int, int, int] = bws.DEFAULT_ROI_SQ,
) -> str:
    """Solve all 6 GT keyforms in parallel, derive pure Up/Down, and write `.npz`."""
    t0 = time.time()
    solved: Dict[str, Dict[str, np.ndarray]] = {}
    domains: Dict[str, Tuple[float, float, float, float]] = {}
    tasks = [(psd_path, k, lbl, ax, ay, gp, roi_sq) for (k, lbl, ax, ay, gp) in gt_specs]

    with ProcessPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        futs = {ex.submit(_worker_solve_one, tk): tk[1] for tk in tasks}
        for f in as_completed(futs):
            key, grids, doms, mae384 = f.result()
            solved[key] = grids
            if not domains:
                domains = doms
            print(f"  >>> Finished keyform [{key}] (384px MAE={mae384:.2f})", flush=True)

    keyforms = bws.derive_pure_pitch_keyforms(solved)
    os.makedirs(os.path.dirname(os.path.abspath(npz_out)), exist_ok=True)
    bws.save_keyform_table_npz(npz_out, keyforms, domains, roi_sq=roi_sq)
    print(f"Saved 9-keyform Live2D Bezier table -> {npz_out} ({time.time() - t0:.1f}s)", flush=True)
    return npz_out


def render_gt_xray_proof(
    rig: BezierLive2DRig,
    gt_specs: List[Tuple[str, str, float, float, str]],
    out_dir: str,
    tile: int = 420,
) -> Tuple[Dict[str, Any], str]:
    cols = []
    per_pose = {}
    maes, ious, coss = [], [], []
    max_inv = 0
    roi_w = rig.roi_sq[2] - rig.roi_sq[0]

    for key, label, ax, ay, gt_path in gt_specs:
        gt_rgb = cv2.resize(cv2.cvtColor(cv2.imread(gt_path), cv2.COLOR_BGR2RGB), (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
        pts_map, inv = rig.evaluate_all({"ParamAngleX": ax, "ParamAngleY": ay})
        max_inv = max(max_inv, inv)
        rig_rgb = rr2.render_deformed_frame(rig.layers, pts_map, rig.roi_sq, out_scale=1024.0 / roi_w, bg_rgb=(255, 255, 255))
        rig_rgb = cv2.resize(rig_rgb, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
        mae, iou, cos = bws.compute_alignment_metrics(rig_rgb, gt_rgb)
        maes.append(mae); ious.append(iou); coss.append(cos)
        per_pose[key] = {"label": label, "mae": round(mae, 2), "sil_iou_pct": round(iou, 2), "edge_cos_pct": round(cos, 2), "inv": inv}
        cols.append((label, gt_rgb, rig_rgb, f"MAE={mae:.2f} | IoU={iou:.1f}% | Edge={cos:.1f}% | Inv={inv}"))

    n, pad, hdr = len(cols), 10, 34
    sheet = Image.new("RGB", (n * tile + (n + 1) * pad, 3 * tile + 3 * hdr + 4 * pad), (18, 20, 24))
    dr = ImageDraw.Draw(sheet)
    row_y = [pad, pad * 2 + hdr + tile, pad * 3 + 2 * hdr + 2 * tile]
    for ci, (label, gt_im, rig_im, sub_txt) in enumerate(cols):
        x = pad + ci * (tile + pad)
        ana_im = bws.make_anaglyph(gt_im, rig_im)
        dr.text((x + 4, row_y[0] + 6), f"GT: {label}", fill=(120, 235, 255))
        sheet.paste(Image.fromarray(gt_im).resize((tile, tile), Image.Resampling.LANCZOS), (x, row_y[0] + hdr))
        dr.text((x + 4, row_y[1] + 6), f"Bezier Rig v2: {sub_txt}", fill=(140, 250, 175))
        sheet.paste(Image.fromarray(rig_im).resize((tile, tile), Image.Resampling.LANCZOS), (x, row_y[1] + hdr))
        dr.text((x + 4, row_y[2] + 6), f"X-Ray (Cyan=GT, Red=Rig) | {label}", fill=(255, 195, 130))
        sheet.paste(Image.fromarray(ana_im).resize((tile, tile), Image.Resampling.LANCZOS), (x, row_y[2] + hdr))

    p_xray = os.path.join(out_dir, "proof_stage3_gt_xray_6poses.jpg")
    sheet.save(p_xray, quality=94)
    summary = {
        "mean_mae": round(float(np.mean(maes)), 2),
        "mean_sil_iou_pct": round(float(np.mean(ious)), 2),
        "mean_edge_cos_pct": round(float(np.mean(coss)), 2),
        "max_inv": max_inv,
        "per_pose": per_pose,
    }
    return summary, p_xray


def run_stage4_physics_and_video(
    rig: BezierLive2DRig,
    out_dir: str,
    ffmpeg_bin: Optional[str] = None,
    skip_video: bool = False,
) -> Tuple[int, Optional[str], Optional[str]]:
    """Run 216-frame (9.0s @ 24fps) HD split-screen Stage 1-4 dynamic physics verification & MP4 render."""
    fps, n_frames = 24, 216
    dt = 1.0 / fps

    class Pendulum:
        def __init__(self, omega: float, zeta: float, gain: float):
            self.omega = omega; self.zeta = zeta; self.gain = gain; self.x = 0.0; self.v = 0.0
        def step(self, force: float, dt_s: float) -> float:
            a = -2.0 * self.zeta * self.omega * self.v - (self.omega ** 2) * self.x + self.gain * force
            self.v += a * dt_s
            self.x = float(np.clip(self.x + self.v * dt_s, -1.25, 1.25))
            return self.x

    p_hair_f = Pendulum(11.5, 0.32, 14.0)
    p_hair_s_front = Pendulum(9.6, 0.30, 14.4)
    p_hair_s_outer = Pendulum(8.1, 0.25, 15.6)
    p_hair_b = Pendulum(7.5, 0.26, 13.5)
    p_ahoge = Pendulum(13.5, 0.20, 20.0)
    p_fuwa = Pendulum(10.5, 0.30, 14.0)
    p_fuwa_outer = Pendulum(9.3, 0.27, 14.6)
    p_coat = Pendulum(6.8, 0.34, 12.0)
    p_skirt = Pendulum(8.0, 0.30, 13.0)
    p_charm = Pendulum(8.8, 0.22, 18.0)
    p_eye_j = Pendulum(16.0, 0.25, 18.0)

    roi_full = (150, 45, 1290, 2085)
    roi_head = (430, 80, 1010, 740)

    ff_exec = ffmpeg_bin or shutil.which("ffmpeg")
    mp4_path = os.path.join(out_dir, "BezierRig_v2_Stage1to4_Demo.mp4")
    use_ffmpeg = (not skip_video) and bool(ff_exec and os.path.exists(ff_exec))
    proc = None
    out_w, out_h = 1280, 960
    if use_ffmpeg:
        cmd = [
            ff_exec, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast", mp4_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    keyframe_indices = set(np.linspace(6, n_frames - 6, 12).round().astype(int).tolist())
    keyframes: List[Tuple[str, np.ndarray]] = []
    prev_ax = prev_ay = prev_az = prev_bx = 0.0
    prev_open = 1.0
    max_inv_s4 = 0
    t_start = time.time()

    for f in range(n_frames):
        t = f * dt
        if t < 7.2:
            env = min(1.0, t / 0.4)
            ax = 29.0 * math.sin(2.0 * math.pi * 0.36 * t) * env
            ay = 26.0 * math.sin(2.0 * math.pi * 0.24 * t - 0.6) * env
            az = 20.0 * math.sin(2.0 * math.pi * 0.36 * t + 0.5) * env
            bx = 8.5 * math.sin(2.0 * math.pi * 0.36 * t - 0.25) * env
            by = 7.0 * math.sin(2.0 * math.pi * 0.48 * t) * env
            bz = 7.5 * math.sin(2.0 * math.pi * 0.36 * t + 0.2) * env
        else:
            decay = max(0.0, 1.0 - (t - 7.2) / 0.45)
            decay = decay * decay * (3.0 - 2.0 * decay)
            ax = 29.0 * math.sin(2.0 * math.pi * 0.36 * 7.2) * decay
            ay = 26.0 * math.sin(2.0 * math.pi * 0.24 * 7.2 - 0.6) * decay
            az = 20.0 * math.sin(2.0 * math.pi * 0.36 * 7.2 + 0.5) * decay
            bx = 8.5 * math.sin(2.0 * math.pi * 0.36 * 7.2 - 0.25) * decay
            by = 7.0 * math.sin(2.0 * math.pi * 0.48 * 7.2) * decay
            bz = 7.5 * math.sin(2.0 * math.pi * 0.36 * 7.2 + 0.2) * decay

        br = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.33 * t)
        eye_open_R = eye_open_L = 1.0
        eye_smile = 0.0
        for bt, is_smile in [(1.8, False), (4.3, True), (6.8, False)]:
            d = abs(t - bt)
            if d < 0.16:
                op = max(0.0, 1.0 - math.sin(math.pi * max(0.0, 1.0 - d / 0.16)))
                eye_open_R = min(eye_open_R, op)
                eye_open_L = min(eye_open_L, op)
                if is_smile:
                    eye_smile = 1.0

        eb_x = 0.75 * math.sin(2.0 * math.pi * 0.42 * t + 0.3)
        eb_y = 0.55 * math.cos(2.0 * math.pi * 0.30 * t)
        mspec = fm2.MOUTH_VOWEL_DIMLESS["rest"]
        v_lbl = "Rest"
        if 4.6 <= t <= 7.1:
            vkey = ["m_A", "m_I", "m_U", "m_E", "m_O"][int((t - 4.6) / 0.42) % 5]
            mspec = fm2.MOUTH_VOWEL_DIMLESS[vkey]
            v_lbl = vkey

        vax = (ax - prev_ax) / dt / 30.0
        vay = (ay - prev_ay) / dt / 30.0
        vaz = (az - prev_az) / dt / 30.0
        vbx = (bx - prev_bx) / dt / 10.0
        v_blink = (eye_open_R - prev_open) / dt
        prev_ax, prev_ay, prev_az, prev_bx, prev_open = ax, ay, az, bx, eye_open_R

        lat_head = -(0.55 * vax + 0.45 * vaz)
        vert_head = -vay - 0.5 * (by / 10.0)
        lat_body = -(0.65 * vbx + 0.35 * vaz)

        hf = p_hair_f.step(lat_head, dt)
        hs_f = p_hair_s_front.step(lat_head, dt)
        hs_o = p_hair_s_outer.step(lat_head, dt)
        hb = p_hair_b.step(lat_head * 0.9, dt)
        ah = p_ahoge.step(lat_head * 1.15, dt)
        fw_v = p_fuwa.step(vert_head, dt)
        fw_o = p_fuwa_outer.step(vert_head, dt)
        ct = p_coat.step(lat_body, dt)
        sk = p_skirt.step(lat_body * 1.1, dt)
        ch = p_charm.step(lat_body * 1.3, dt)
        ej = p_eye_j.step(v_blink * 0.25, dt)

        params = {
            "ParamAngleX": ax, "ParamAngleY": ay, "ParamAngleZ": az,
            "ParamBodyAngleX": bx, "ParamBodyAngleY": by, "ParamBodyAngleZ": bz,
            "ParamBreath": br, "ParamEyeROpen": eye_open_R, "ParamEyeLOpen": eye_open_L,
            "ParamEyeRSmile": eye_smile, "ParamEyeLSmile": eye_smile,
            "ParamEyeBallX": eb_x, "ParamEyeBallY": eb_y,
        }
        phys_p = {
            "ParamHairFront": hf, "ParamHairFront2": hf * 0.8, "ParamHairFrontFuwa": fw_v * 0.7,
            "ParamHairSideL": hs_f, "ParamHairSideL2": hs_f * 0.85,
            "ParamHairSideR": hs_f, "ParamHairSideR2": hs_f * 0.85,
            "ParamHairSideLOuter": hs_o, "ParamHairSideLOuter2": hs_o * 0.88,
            "ParamHairSideROuter": hs_o, "ParamHairSideROuter2": hs_o * 0.88,
            "ParamHairSideFuwa": fw_v * 0.8, "ParamHairSideFuwaOuter": fw_o * 0.85,
            "ParamHairBack": hb, "ParamHairBack2": hb * 0.75, "ParamHairBackFuwa": fw_v * 0.7,
            "ParamHairAhoge": ah,
            "ParamRobeL": ct, "ParamRobeR": ct, "ParamRobeFuwa": fw_v * 0.6,
            "ParamSkirt": sk, "ParamSkirt2": fw_v * 0.5, "ParamAccessory1": ch,
            "ParamEyeJiggleX": hs_f * 0.35, "ParamEyeJiggleY": ej * 0.6,
            "ParamEyeHighlightX": hs_f * 0.5, "ParamEyeHighlightY": ej * 0.8,
        }
        braid_ang = [float(np.clip(hs_o * (4.0 + 3.2 * k), -32.0, 32.0)) for k in range(7)]
        pts_map, inv = rig.evaluate_all(params, mouth_spec=mspec, physics_params=phys_p, braid_angles=braid_ang)
        max_inv_s4 = max(max_inv_s4, inv)
        if skip_video:
            continue

        img_full = rr2.render_deformed_frame(rig.layers, pts_map, roi_full, out_scale=0.45, bg_rgb=(246, 247, 251))
        img_head = rr2.render_deformed_frame(rig.layers, pts_map, roi_head, out_scale=1.18, bg_rgb=(246, 247, 251))
        frame = np.full((out_h, out_w, 3), (22, 24, 29), dtype=np.uint8)
        frame[36:36 + 912, 16:16 + 510] = cv2.resize(img_full, (510, 912), interpolation=cv2.INTER_AREA)
        frame[82:82 + 820, 544:544 + 720] = cv2.resize(img_head, (720, 820), interpolation=cv2.INTER_AREA)
        hud = (
            f"Math-For-Live2D v2.0 (GT-Locked C^inf Bezier) | t={t:.2f}s | Head({ax:+.0f},{ay:+.0f},{az:+.0f}) "
            f"Body({bx:+.0f},{by:+.0f},{bz:+.0f}) | Phys(F={hs_f:+.2f},O={hs_o:+.2f},Ah={ah:+.2f}) | Mouth={v_lbl} | InvTri={inv}"
        )
        cv2.putText(frame, hud, (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 238, 245), 1, cv2.LINE_AA)
        if proc is not None and proc.stdin is not None:
            proc.stdin.write(frame.tobytes())
        if f in keyframe_indices:
            keyframes.append((f"t={t:.2f}s H({ax:+.0f},{ay:+.0f},{az:+.0f}) P={hs_f:+.2f} {v_lbl}", frame.copy()))

    if proc is not None:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait()

    if skip_video:
        print(f"STAGE 4 FAST VERIFY COMPLETE in {time.time() - t_start:.2f}s: {n_frames}f | max_inv={max_inv_s4}", flush=True)
        return max_inv_s4, None, None

    kw, kh, pad, hdr = 460, 345, 10, 24
    sheet = Image.new("RGB", (4 * kw + 5 * pad, 3 * (kh + hdr) + 4 * pad), (20, 22, 26))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, fr) in enumerate(keyframes[:12]):
        r, c = divmod(idx, 4)
        x, y = pad + c * (kw + pad), pad + r * (kh + hdr + pad)
        dr.text((x + 4, y + 4), lbl, fill=(238, 240, 246))
        sheet.paste(Image.fromarray(fr).resize((kw, kh), Image.Resampling.LANCZOS), (x, y + hdr))
    p_kf = os.path.join(out_dir, "proof_stage4_physics_keyframes.jpg")
    sheet.save(p_kf, quality=92)
    return max_inv_s4, p_kf, (mp4_path if use_ffmpeg else None)


def run_full_verification(
    psd_path: str,
    npz_path: str,
    out_dir: str,
    gt_specs: Optional[List[Tuple[str, str, float, float, str]]] = None,
    ffmpeg_bin: Optional[str] = None,
    skip_video: bool = False,
) -> Dict[str, Any]:
    t_all = time.time()
    os.makedirs(out_dir, exist_ok=True)
    layers, W, H = rr2.load_and_build_stage1(psd_path)
    p_s1 = rr2.render_stage1_wireframe_sheet(layers, W, H, out_dir)
    rig = BezierLive2DRig(layers, W, H, npz_path=npz_path, anti_fold=True)

    max_inv_s2, p_s2 = rr2.render_stage2_face_sheet(rig, out_dir)
    max_inv_s3a, max_inv_s3b, p_s3a, p_s3b = rr2.render_stage3_sheets(rig, out_dir)
    max_inv_s3z, p_s3z = rr2.render_stage3_400pct_extreme_zoom(rig, out_dir, roi_sq=rig.roi_sq)
    gt_summary, p_xray = (render_gt_xray_proof(rig, gt_specs, out_dir) if gt_specs else (None, None))
    max_inv_s4, p_s4_kf, p_mp4 = run_stage4_physics_and_video(rig, out_dir, ffmpeg_bin=ffmpeg_bin, skip_video=skip_video)

    gt_inv = gt_summary["max_inv"] if gt_summary else 0
    metrics = {
        "engine": "Math-For-Live2D v2.0 (20-Group C^inf Bezier Warp Deformer + In-Loop C^2 Crown Stitch)",
        "psd_path": psd_path,
        "npz_path": npz_path,
        "out_dir": out_dir,
        "layer_count": len(layers),
        "total_verts": sum(len(L.pts_rest) for L in layers),
        "total_tris": sum(len(L.tris) for L in layers),
        "min_alpha_cov": round(min(L.alpha_cov for L in layers), 4),
        "gt_alignment_6poses": gt_summary,
        "max_inverted_tris": {
            "stage2": max_inv_s2,
            "stage3a_9axis": max_inv_s3a,
            "stage3b_stress": max_inv_s3b,
            "stage3_zoom": max_inv_s3z,
            "stage3_gt_xray": gt_inv,
            "stage4_216f": max_inv_s4,
            "overall_max": max(max_inv_s2, max_inv_s3a, max_inv_s3b, max_inv_s3z, gt_inv, max_inv_s4),
        },
        "outputs": {
            "stage1_wireframes": p_s1,
            "stage2_face": p_s2,
            "stage3a_9axis": p_s3a,
            "stage3b_stress": p_s3b,
            "stage3_400pct_zoom": p_s3z,
            "stage3_gt_xray_6poses": p_xray,
            "stage4_keyframes": p_s4_kf,
            "stage4_mp4": p_mp4,
        },
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    with open(os.path.join(out_dir, "bezier_rig_v2_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def _load_gt_specs_json(path: str) -> List[Tuple[str, str, float, float, str]]:
    raw = json.loads(open(path, "r", encoding="utf-8").read())
    return [(item["key"], item["label"], float(item["ax"]), float(item["ay"]), item["path"]) for item in raw]


def main() -> None:
    ap = argparse.ArgumentParser(description="Math-For-Live2D v2.0 C^inf Bezier Warp Deformer Pipeline")
    ap.add_argument("--mode", choices=["solve", "verify"], required=True)
    ap.add_argument("--psd", required=True, help="Path to pure-RGBA Live2D PSD")
    ap.add_argument("--npz", required=True, help="Path to 9-keyform .npz table (output for solve, input for verify)")
    ap.add_argument("--gt-json", default=None, help="JSON list of 6 GT specs [{key,label,ax,ay,path}]")
    ap.add_argument("--out", default=None, help="Output directory for verify proofs")
    ap.add_argument("--ffmpeg", default=None, help="Optional ffmpeg executable path")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()

    gt_specs = _load_gt_specs_json(args.gt_json) if args.gt_json else None
    if args.mode == "solve":
        assert gt_specs, "--gt-json is required in solve mode"
        solve_all_gt_keyforms(args.psd, gt_specs, args.npz, max_workers=args.workers)
    else:
        out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.psd)), "_bezier_rig_verify")
        m = run_full_verification(args.psd, args.npz, out_dir, gt_specs=gt_specs, ffmpeg_bin=args.ffmpeg, skip_video=args.skip_video)
        print(json.dumps(m["max_inverted_tris"], indent=2))


if __name__ == "__main__":
    main()
