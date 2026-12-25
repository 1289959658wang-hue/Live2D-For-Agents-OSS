"""Premultiplied Live2D ArtMesh Renderer, Stage 1 Loader, Anti-Fold Guard & Proof Generators (v2.0).

Clean reusable rendering & verification infrastructure shared by `bezier_warp_solver.py` and
`bezier_rig_runner.py`, built on top of frozen `v1.0.0` engines (`mesh_topology_v2`, `face_morph_v2`,
`head_body_morph_v2`, `physics_morph_v2`):
  - Premultiplied RGBA textured-triangle rasterization (`rasterize_layer_mesh_premul`, ZERO edge halos)
  - Exact PSD clipping masks & `MULTIPLY` blend mode compositing (`render_deformed_frame`)
  - Local Jacobian anti-fold projection guaranteeing `InvTri == 0` (`enforce_zero_inversions`)
  - Standard Stage 1 / Stage 2 / Stage 3A / Stage 3B / 400% Zoom proof sheet generators
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage
from psd_tools.constants import BlendMode

import face_morph_v2 as fm2
import head_body_morph_v2 as hb2
import mesh_topology_v2 as mt2
import physics_morph_v2 as pm2

WORK_SCALE = 0.25


# ---------------------------------------------------------------------------
# Local Jacobian Anti-Fold Guarantee (`InvTri == 0`)
# ---------------------------------------------------------------------------

def _tri_areas2(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p0 = pts[tris[:, 0]]
    p1 = pts[tris[:, 1]]
    p2 = pts[tris[:, 2]]
    return (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])


def _fit_2d_similarity(p_src: np.ndarray, p_dst: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray]:
    c0 = p_src.mean(axis=0)
    c1 = p_dst.mean(axis=0)
    q = p_src - c0
    r = p_dst - c1
    denom = float(np.sum(q * q))
    if denom < 1e-10:
        return 1.0, 0.0, c0, c1
    a = float(np.sum(q[:, 0] * r[:, 0] + q[:, 1] * r[:, 1])) / denom
    b = float(np.sum(q[:, 0] * r[:, 1] - q[:, 1] * r[:, 0])) / denom
    s2 = a * a + b * b
    if s2 < 1e-12:
        return 1.0, 0.0, c0, c1
    if s2 < 0.04:
        inv_s = 0.20 / math.sqrt(s2)
        a *= inv_s
        b *= inv_s
    return a, b, c0, c1


def _apply_2d_similarity_pts(pts: np.ndarray, a: float, b: float, c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
    d = pts - c0[None, :]
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = c1[0] + a * d[:, 0] - b * d[:, 1]
    out[:, 1] = c1[1] + b * d[:, 0] + a * d[:, 1]
    return out


def enforce_zero_inversions(
    pts_rest: np.ndarray,
    pts_def: np.ndarray,
    tris: np.ndarray,
    max_iters: int = 12,
) -> np.ndarray:
    """Project any folded triangles back to strictly positive orientation (`InvTri == 0`)."""
    if len(tris) == 0 or len(pts_rest) < 3:
        return pts_def

    a_rest = _tri_areas2(pts_rest, tris)
    abs_rest = np.abs(a_rest)
    valid = abs_rest > 1e-4
    if not np.any(valid):
        return pts_def

    sgn = np.where(a_rest >= 0.0, 1.0, -1.0)
    min_pos_area = 1e-4 * abs_rest

    a_def = _tri_areas2(pts_def, tris)
    bad_mask = valid & ((sgn * a_def) <= min_pos_area)
    if not np.any(bad_mask):
        return pts_def

    pts = np.array(pts_def, dtype=np.float64, copy=True)
    n_verts = len(pts)

    adj: List[set] = [set() for _ in range(n_verts)]
    for t in tris:
        v0, v1, v2 = int(t[0]), int(t[1]), int(t[2])
        adj[v0].add(v1); adj[v0].add(v2)
        adj[v1].add(v0); adj[v1].add(v2)
        adj[v2].add(v0); adj[v2].add(v1)

    for it in range(max(1, int(max_iters))):
        a_def = _tri_areas2(pts, tris)
        bad_tris = np.where(valid & ((sgn * a_def) <= min_pos_area))[0]
        if len(bad_tris) == 0:
            return pts

        disp_sum = np.zeros((n_verts, 2), dtype=np.float64)
        disp_cnt = np.zeros(n_verts, dtype=np.float64)
        for ti in bad_tris:
            i0, i1, i2 = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
            p0, p1, p2 = pts[i0], pts[i1], pts[i2]
            s = float(sgn[ti])
            cur_a = s * float(a_def[ti])
            tgt_a = max(0.08 * float(abs_rest[ti]), 2.5e-3)
            deficit = tgt_a - cur_a
            if deficit <= 0.0:
                continue
            g0 = np.array([s * (p1[1] - p2[1]), s * (p2[0] - p1[0])], dtype=np.float64)
            g1 = np.array([s * (p2[1] - p0[1]), s * (p0[0] - p2[0])], dtype=np.float64)
            g2 = np.array([s * (p0[1] - p1[1]), s * (p1[0] - p0[0])], dtype=np.float64)
            gnorm2 = float(np.dot(g0, g0) + np.dot(g1, g1) + np.dot(g2, g2))
            if gnorm2 < 1e-10:
                continue
            step_scale = 1.05 * deficit / gnorm2
            disp_sum[i0] += step_scale * g0; disp_cnt[i0] += 1.0
            disp_sum[i1] += step_scale * g1; disp_cnt[i1] += 1.0
            disp_sum[i2] += step_scale * g2; disp_cnt[i2] += 1.0

        moved = disp_cnt > 0.0
        if np.any(moved):
            pts[moved] += disp_sum[moved] / disp_cnt[moved, None]

        a_def = _tri_areas2(pts, tris)
        bad_tris = np.where(valid & ((sgn * a_def) <= min_pos_area))[0]
        if len(bad_tris) == 0:
            return pts

        if it >= max(6, max_iters // 2):
            bad_verts = np.unique(tris[bad_tris])
            bad_set = set(int(v) for v in bad_verts)
            updates: Dict[int, np.ndarray] = {}
            for v_np in bad_verts:
                v = int(v_np)
                nbrs_all = list(adj[v])
                if len(nbrs_all) < 2:
                    continue
                nbrs_clean = [u for u in nbrs_all if u not in bad_set]
                use_nbrs = nbrs_clean if len(nbrs_clean) >= 2 else nbrs_all
                idx_u = np.array(use_nbrs, dtype=np.int32)
                a_s, b_s, c0, c1 = _fit_2d_similarity(pts_rest[idx_u], pts[idx_u])
                d = pts_rest[v] - c0
                p_pred = np.array([c1[0] + a_s * d[0] - b_s * d[1], c1[1] + b_s * d[0] + a_s * d[1]], dtype=np.float64)
                updates[v] = 0.75 * pts[v] + 0.25 * p_pred
            for v, p_new in updates.items():
                pts[v] = p_new

    a_def = _tri_areas2(pts, tris)
    bad_tris = np.where(valid & ((sgn * a_def) <= min_pos_area))[0]
    if len(bad_tris) == 0:
        return pts

    a_g, b_g, c0_g, c1_g = _fit_2d_similarity(pts_rest, pts_def)
    p_sim = _apply_2d_similarity_pts(pts_rest, a_g, b_g, c0_g, c1_g)
    patch = set(int(v) for v in np.unique(tris[bad_tris]))
    for ring in range(4):
        if ring > 0:
            next_ring = set(patch)
            for v in patch:
                next_ring.update(adj[v])
            patch = next_ring
        patch_idx = np.array(sorted(patch), dtype=np.int32)
        cand_full = pts.copy()
        cand_full[patch_idx] = p_sim[patch_idx]
        if not np.any(valid & ((sgn * _tri_areas2(cand_full, tris)) <= min_pos_area)):
            lo, hi = 0.0, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                cand = pts.copy()
                cand[patch_idx] = (1.0 - mid) * pts[patch_idx] + mid * p_sim[patch_idx]
                if not np.any(valid & ((sgn * _tri_areas2(cand, tris)) <= min_pos_area)):
                    hi = mid
                else:
                    lo = mid
            pts[patch_idx] = (1.0 - hi) * pts[patch_idx] + hi * p_sim[patch_idx]
            return pts

    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        cand = (1.0 - mid) * pts + mid * p_sim
        if not np.any(valid & ((sgn * _tri_areas2(cand, tris)) <= min_pos_area)):
            hi = mid
        else:
            lo = mid
    return (1.0 - hi) * pts + hi * p_sim


# ---------------------------------------------------------------------------
# Anatomical Role Maps & Stage 1 Loader
# ---------------------------------------------------------------------------

def get_stage1_category(name: str) -> str:
    if name == "face_skin_base_full":
        return "face_base"
    if "lash_upper" in name or "lash_lower" in name or "eyelid_crease" in name or "closed_blink" in name:
        return "eyelash"
    if "sclera" in name:
        return "eyewhite"
    if "iris_pupil" in name or "highlight" in name or "snap_button" in name:
        return "iris"
    if name.startswith("brow_"):
        return "eyebrow"
    if name.startswith("mouth_lip_skin"):
        return "mouth_lip"
    if name in ("mouth_inside", "mouth_tongue", "mouth_teeth_upper", "nose_dot"):
        return "body_cloth"
    if name.startswith("hair_bangs_") or name == "bangs_shadow_mul":
        return "front_bangs"
    if (
        name.startswith("hair_side_R")
        or name.startswith("hair_side_L")
        or name in ("hair_side_braid_L", "hair_side_braid_R", "hair_ahoge", "charm_cursor_hip")
    ):
        return "hair_ribbon"
    if name.startswith("hair_back"):
        return "back_hair"
    return "body_cloth"


def get_stage3_role(name: str) -> str:
    if name == "face_skin_base_full":
        return "face_skin"
    if "cheek" in name or "blush" in name:
        return "cheek"
    if name == "ear_R":
        return "ear_R"
    if name == "ear_L":
        return "ear_L"
    if name in ("neck", "neck_shadow"):
        return "neck"
    if name == "nose_dot":
        return "nose"
    if name.startswith("mouth_"):
        return "mouth"
    if name.startswith("eye_R_"):
        return "eye_R"
    if name.startswith("eye_L_"):
        return "eye_L"
    if name == "brow_R":
        return "brow_R"
    if name == "brow_L":
        return "brow_L"
    if name.startswith("hair_bangs_") or name == "bangs_shadow_mul":
        return "hair_front"
    if name in ("hair_ahoge", "hairpin_windows_cursor"):
        return "hat_acc"
    if name.startswith("hair_side_R") or name == "hair_side_braid_R":
        return "hair_side_R"
    if name.startswith("hair_side_L") or name == "hair_side_braid_L":
        return "hair_side_L"
    if name.startswith("hair_back"):
        return "hair_back"
    if name in ("arm_R_skin_bleed", "hoodie_sleeve_R_complete", "hand_R", "pvc_sleeve_R"):
        return "arm_R"
    if name in ("arm_L_skin_bleed", "hoodie_sleeve_L_complete", "hand_L", "pvc_sleeve_L"):
        return "arm_L"
    if name in (
        "leg_R_complete", "leg_L_complete", "sock_R", "sock_L", "shoe_R", "shoe_L",
        "skirt_pleated_complete", "charm_cursor_hip",
    ):
        return "lower_body"
    return "torso"


def get_stage4_phys_role(name: str) -> Optional[str]:
    if name.startswith("hair_bangs_"):
        return "hair_front"
    if name == "bangs_shadow_mul":
        return "bangs_shadow"
    if "braid" in name:
        return "braid"
    if name in ("hair_side_R", "hair_side_R_outer", "hair_side_R_front"):
        return "hair_side_R"
    if name in ("hair_side_L", "hair_side_L_outer", "hair_side_L_front"):
        return "hair_side_L"
    if name.startswith("hair_back"):
        return "hair_back"
    if name == "hair_ahoge":
        return "ahoge"
    if name == "pvc_front_flap_R":
        return "robe_R"
    if name == "pvc_front_flap_L":
        return "robe_L"
    if name == "skirt_pleated_complete":
        return "skirt"
    if name == "charm_cursor_hip":
        return "accessory_pendant"
    if name in ("eye_R_iris_pupil", "eye_L_iris_pupil"):
        return "eye_iris"
    if name in ("eye_R_highlight", "eye_L_highlight"):
        return "eye_highlight"
    return None


@dataclass
class RigLayer:
    index: int
    name: str
    visible: bool
    clipping: bool
    blend_mode: Any
    opacity: float
    rgba: np.ndarray
    pm_rgba: np.ndarray
    bbox: Tuple[int, int, int, int]
    cat1: str
    role3: str
    phys4: Optional[str]
    pts_rest: np.ndarray
    uv_local: np.ndarray
    tris: np.ndarray
    alpha_cov: float
    skin_pivots_yup: Optional[np.ndarray] = None


def load_and_build_stage1(psd_path: str, work_scale: float = WORK_SCALE) -> Tuple[List[RigLayer], int, int]:
    """Parse a pure-RGBA Live2D PSD and build Stage 1 structural ArtMeshes for every layer."""
    psd = PSDImage.open(psd_path)
    W0, H0 = psd.size
    W, H = int(round(W0 * work_scale)), int(round(H0 * work_scale))

    raw_leaves = []

    def walk(node, vis_p=True):
        for l in node:
            v = vis_p and l.visible
            if l.is_group():
                walk(l, v)
            else:
                assert l.mask is None, f"Unexpected layer mask on {l.name}"
                raw_leaves.append((l, v))

    walk(psd)

    layers: List[RigLayer] = []
    t0 = time.time()
    for idx, (l, vis) in enumerate(raw_leaves):
        x0, y0, x1, y1 = l.bbox
        sx0 = max(0, int(round(x0 * work_scale)))
        sy0 = max(0, int(round(y0 * work_scale)))
        sx1 = min(W, max(sx0 + 2, int(round(x1 * work_scale))))
        sy1 = min(H, max(sy0 + 2, int(round(y1 * work_scale))))
        src_rgba = np.asarray(l.topil().convert("RGBA"), dtype=np.float32) / 255.0
        src_pm = np.concatenate([src_rgba[:, :, :3] * src_rgba[:, :, 3:4], src_rgba[:, :, 3:4]], axis=2)
        tw, th = sx1 - sx0, sy1 - sy0
        pm_res = np.clip(cv2.resize(src_pm, (tw, th), interpolation=cv2.INTER_AREA), 0.0, 1.0)
        a_res = pm_res[:, :, 3:4]
        rgb_res = np.where(a_res > 1e-4, np.clip(pm_res[:, :, :3] / np.maximum(a_res, 1e-4), 0.0, 1.0), 0.0)
        arr = np.clip(np.round(np.concatenate([rgb_res, a_res], axis=2) * 255.0), 0, 255).astype(np.uint8)

        bbox = (sx0, sy0, sx1, sy1)
        cat1 = get_stage1_category(l.name)
        role3 = get_stage3_role(l.name)
        phys4 = get_stage4_phys_role(l.name)

        plan = mt2.plan_for_category_v2(cat1, arr, bbox)
        pts = np.asarray(plan["points"], dtype=np.float64)
        tris = np.asarray(plan["triangles"], dtype=np.int32)

        if len(tris) == 0 or len(pts) < 3:
            pts = np.array(
                [[sx0 - 1, sy0 - 1], [sx1 + 1, sy0 - 1], [sx1 + 1, sy1 + 1], [sx0 - 1, sy1 + 1]],
                dtype=np.float64,
            )
            tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

        cov_mask = np.zeros((arr.shape[0], arr.shape[1]), dtype=np.uint8)
        uv_local = np.column_stack([pts[:, 0] - sx0, pts[:, 1] - sy0]).astype(np.float32)
        for tri in tris:
            cv2.fillConvexPoly(cov_mask, np.round(uv_local[tri]).astype(np.int32), 255)
        op = arr[:, :, 3] > 20
        cov = float((cov_mask[op] > 0).mean()) if op.any() else 1.0

        if cov < 0.992:
            gx = np.linspace(sx0 - 2, sx1 + 2, 9)
            gy = np.linspace(sy0 - 2, sy1 + 2, 11)
            XX, YY = np.meshgrid(gx, gy)
            pts = np.column_stack([XX.ravel(), YY.ravel()]).astype(np.float64)
            tri_list = []
            nr, nc = len(gy), len(gx)
            for r in range(nr - 1):
                for c in range(nc - 1):
                    v00 = r * nc + c; v01 = v00 + 1; v10 = v00 + nc; v11 = v10 + 1
                    tri_list.append([v00, v01, v11])
                    tri_list.append([v00, v11, v10])
            tris = np.array(tri_list, dtype=np.int32)
            uv_local = np.column_stack([pts[:, 0] - sx0, pts[:, 1] - sy0]).astype(np.float32)
            cov = 1.0

        area2 = _tri_areas2(pts, tris)
        flip = area2 < 0
        if np.any(flip):
            tris[flip] = tris[flip][:, [0, 2, 1]]
        tris = tris[np.abs(area2) > 1e-4]

        skin_piv = None
        if phys4 == "braid":
            pts_yup = np.column_stack([pts[:, 0], H - pts[:, 1]])
            skin_piv = pm2.extract_spine_pivots(pts_yup, n_bones=7, anchor="top")

        layers.append(
            RigLayer(
                index=idx, name=l.name, visible=vis,
                clipping=bool(getattr(l, "clipping", False)),
                blend_mode=l.blend_mode, opacity=float(l.opacity) / 255.0,
                rgba=arr, pm_rgba=pm_res.astype(np.float32), bbox=bbox,
                cat1=cat1, role3=role3, phys4=phys4,
                pts_rest=pts, uv_local=uv_local, tris=tris,
                alpha_cov=cov, skin_pivots_yup=skin_piv,
            )
        )

    dt = time.time() - t0
    print(
        f"STAGE 1 COMPLETE in {dt:.2f}s: {len(layers)} layers | total_verts={sum(len(L.pts_rest) for L in layers)} "
        f"| total_tris={sum(len(L.tris) for L in layers)} | min_alpha_cov={min(L.alpha_cov for L in layers) * 100:.2f}%",
        flush=True,
    )
    return layers, W, H


# ---------------------------------------------------------------------------
# Premultiplied RGBA Textured-Triangle Rasterizer (ZERO Halos!)
# ---------------------------------------------------------------------------

def rasterize_layer_mesh_premul(
    pm_rgba: np.ndarray,
    uv_local: np.ndarray,
    def_pts: np.ndarray,
    tris: np.ndarray,
    roi: Tuple[int, int, int, int],
    out_scale: float = 1.0,
) -> Optional[Tuple[np.ndarray, int, int, int, int]]:
    rx0, ry0, rx1, ry1 = roi
    ow = int(round((rx1 - rx0) * out_scale))
    oh = int(round((ry1 - ry0) * out_scale))

    dp = np.empty_like(def_pts, dtype=np.float32)
    dp[:, 0] = (def_pts[:, 0] - rx0) * out_scale
    dp[:, 1] = (def_pts[:, 1] - ry0) * out_scale

    bx0 = max(0, int(math.floor(float(dp[:, 0].min()))) - 1)
    by0 = max(0, int(math.floor(float(dp[:, 1].min()))) - 1)
    bx1 = min(ow, int(math.ceil(float(dp[:, 0].max()))) + 2)
    by1 = min(oh, int(math.ceil(float(dp[:, 1].max()))) + 2)
    if bx1 <= bx0 or by1 <= by0:
        return None

    bw, bh = bx1 - bx0, by1 - by0
    buf_pm = np.zeros((bh, bw, 4), dtype=np.float32)
    src_h, src_w = pm_rgba.shape[:2]

    dp_loc = dp.copy()
    dp_loc[:, 0] -= bx0
    dp_loc[:, 1] -= by0

    for t in tris:
        st = uv_local[t]
        dt = dp_loc[t]
        dx0 = max(0, int(math.floor(float(dt[:, 0].min()))))
        dy0 = max(0, int(math.floor(float(dt[:, 1].min()))))
        dx1 = min(bw, int(math.ceil(float(dt[:, 0].max()))) + 1)
        dy1 = min(bh, int(math.ceil(float(dt[:, 1].max()))) + 1)
        tw, th = dx1 - dx0, dy1 - dy0
        if tw <= 0 or th <= 0:
            continue

        sx0 = max(0, int(math.floor(float(st[:, 0].min()))) - 1)
        sy0 = max(0, int(math.floor(float(st[:, 1].min()))) - 1)
        sx1 = min(src_w, int(math.ceil(float(st[:, 0].max()))) + 2)
        sy1 = min(src_h, int(math.ceil(float(st[:, 1].max()))) + 2)
        sw, sh = sx1 - sx0, sy1 - sy0
        if sw <= 1 or sh <= 1:
            continue

        st_r = st - np.array([sx0, sy0], dtype=np.float32)
        dt_r = dt - np.array([dx0, dy0], dtype=np.float32)

        area = abs((dt_r[1, 0] - dt_r[0, 0]) * (dt_r[2, 1] - dt_r[0, 1]) - (dt_r[1, 1] - dt_r[0, 1]) * (dt_r[2, 0] - dt_r[0, 0]))
        if area < 0.05:
            continue
        area_s = abs((st_r[1, 0] - st_r[0, 0]) * (st_r[2, 1] - st_r[0, 1]) - (st_r[1, 1] - st_r[0, 1]) * (st_r[2, 0] - st_r[0, 0]))
        if area_s < 0.05:
            continue

        M = cv2.getAffineTransform(st_r, dt_r)
        warped = cv2.warpAffine(
            pm_rgba[sy0:sy1, sx0:sx1], M, (tw, th),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0, 0.0),
        )
        tmask = np.zeros((th, tw), dtype=np.uint8)
        cv2.fillConvexPoly(tmask, np.round(dt_r).astype(np.int32), 255)
        m_bool = (tmask > 0) & (warped[:, :, 3] > 1e-4)
        if np.any(m_bool):
            patch = buf_pm[dy0:dy1, dx0:dx1]
            upd = m_bool & (warped[:, :, 3] >= patch[:, :, 3])
            patch[upd] = warped[upd]

    out = np.zeros_like(buf_pm)
    a = np.clip(buf_pm[:, :, 3], 0.0, 1.0)
    valid = a > 1e-4
    if np.any(valid):
        out[valid, :3] = np.clip(buf_pm[valid, :3] / a[valid, None], 0.0, 1.0)
        out[valid, 3] = a[valid]
    return out, bx0, by0, bx1, by1


def render_deformed_frame(
    layers: List[RigLayer],
    deformed_pts_map: Dict[str, np.ndarray],
    roi: Tuple[int, int, int, int],
    out_scale: float = 1.0,
    bg_rgb: Tuple[int, int, int] = (248, 248, 250),
    visible_override: Optional[Dict[str, bool]] = None,
) -> np.ndarray:
    """Composite all visible deformed ArtMesh layers with exact clipping masks & MULTIPLY shadows."""
    rx0, ry0, rx1, ry1 = roi
    ow = int(round((rx1 - rx0) * out_scale))
    oh = int(round((ry1 - ry0) * out_scale))
    canvas = np.zeros((oh, ow, 4), dtype=np.float32)
    base_bbox = None
    base_alpha_roi = None

    for L in layers:
        vis = visible_override.get(L.name, L.visible) if visible_override else L.visible
        if not vis:
            if not L.clipping:
                base_bbox = None; base_alpha_roi = None
            continue
        pts_d = deformed_pts_map.get(L.name, L.pts_rest)
        res = rasterize_layer_mesh_premul(L.pm_rgba, L.uv_local, pts_d, L.tris, roi, out_scale)
        if res is None:
            if not L.clipping:
                base_bbox = None; base_alpha_roi = None
            continue
        arr, cx0, cy0, cx1, cy1 = res
        if L.opacity < 0.999:
            arr[:, :, 3] *= L.opacity
        sa = arr[:, :, 3:4]

        if L.clipping:
            if base_bbox is None or base_alpha_roi is None:
                continue
            bx0, by0, bx1, by1 = base_bbox
            ix0, iy0 = max(cx0, bx0), max(cy0, by0)
            ix1, iy1 = min(cx1, bx1), min(cy1, by1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            sa_clip = np.zeros_like(sa)
            sa_clip[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0, 0] = (
                sa[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0, 0]
                * base_alpha_roi[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
            )
            sa = sa_clip

        dst = canvas[cy0:cy1, cx0:cx1]
        d_rgb, da, s_rgb = dst[:, :, :3], dst[:, :, 3:4], arr[:, :, :3]
        blended = (d_rgb * s_rgb) if L.blend_mode == BlendMode.MULTIPLY else s_rgb
        if L.clipping:
            dst[:, :, :3] = blended * sa + d_rgb * (1.0 - sa)
        else:
            out_a = sa + da * (1.0 - sa)
            safe_a = np.maximum(out_a, 1e-6)
            if L.blend_mode == BlendMode.NORMAL:
                out_rgb = (s_rgb * sa + d_rgb * da * (1.0 - sa)) / safe_a
            else:
                out_rgb = (blended * sa * da + s_rgb * sa * (1.0 - da) + d_rgb * da * (1.0 - sa)) / safe_a
            dst[:, :, :3] = np.clip(out_rgb, 0.0, 1.0)
            dst[:, :, 3:4] = np.clip(out_a, 0.0, 1.0)
            base_bbox = (cx0, cy0, cx1, cy1)
            base_alpha_roi = arr[:, :, 3].copy()

    bg = np.array(bg_rgb, dtype=np.float32)[None, None, :] / 255.0
    rgb = canvas[:, :, :3] * canvas[:, :, 3:4] + bg * (1.0 - canvas[:, :, 3:4])
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Proof Sheet Generators (Stages 1, 2, 3A, 3B, 3-Zoom)
# ---------------------------------------------------------------------------

def render_stage1_wireframe_sheet(layers: List[RigLayer], W: int, H: int, out_dir: str) -> str:
    by_name = {L.name: L for L in layers}
    rest_map = {L.name: L.pts_rest for L in layers}
    full_rest = render_deformed_frame(layers, rest_map, (0, 0, W, H), out_scale=1.0, bg_rgb=(244, 245, 248))
    specs = [
        ("1. Head, Face & Front Bangs Meshes", (450, 90, 990, 630), [
            ("face_skin_base_full", (220, 140, 40)), ("hair_bangs_R", (40, 150, 230)),
            ("hair_bangs_C", (20, 200, 120)), ("hair_bangs_L", (40, 150, 230)), ("hair_ahoge", (220, 60, 180)),
        ]),
        ("2. Eyes (Sclera, Iris Wheel, 3-Rail Lashes) & Brows", (555, 315, 885, 510), [
            ("eye_R_sclera", (120, 120, 240)), ("eye_L_sclera", (120, 120, 240)),
            ("eye_R_iris_pupil", (0, 190, 220)), ("eye_L_iris_pupil", (0, 190, 220)),
            ("eye_R_lash_upper", (240, 40, 60)), ("eye_L_lash_upper", (240, 40, 60)),
            ("eye_R_lash_lower", (240, 140, 40)), ("eye_L_lash_lower", (240, 140, 40)),
            ("brow_R", (40, 190, 60)), ("brow_L", (40, 190, 60)),
        ]),
        ("3. Pro 5-Layer Mouth + Symmetrical Side Hair / Braid / Cursor", (480, 175, 960, 610), [
            ("mouth_lip_skin_upper", (255, 50, 80)), ("mouth_lip_skin_lower", (40, 200, 90)),
            ("mouth_inside", (180, 70, 220)), ("hair_side_R_outer", (30, 140, 240)),
            ("hair_side_R_front", (0, 210, 180)), ("hair_side_L_outer", (30, 140, 240)),
            ("hair_side_L_front", (0, 210, 180)), ("hair_side_braid_L", (255, 160, 20)),
            ("hairpin_windows_cursor", (220, 30, 200)),
        ]),
        ("4. Upper PVC, Hoodie, Skirt & Hip Charm Meshes", (280, 560, 1160, 1420), [
            ("hoodie_torso_front_complete", (80, 170, 80)), ("pvc_front_flap_R", (40, 150, 240)),
            ("pvc_front_flap_L", (40, 150, 240)), ("pvc_sleeve_R", (180, 100, 240)),
            ("pvc_sleeve_L", (180, 100, 240)), ("skirt_pleated_complete", (240, 130, 30)),
            ("charm_cursor_hip", (240, 40, 140)),
        ]),
    ]
    pw, ph = 640, 640
    out = Image.new("RGB", (2 * pw + 36, 2 * (ph + 30) + 36), (22, 24, 28))
    dr = ImageDraw.Draw(out)
    for idx, (title, (x0, y0, x1, y1), overlays) in enumerate(specs):
        crop = full_rest[y0:y1, x0:x1].copy()
        sc = min(pw / (x1 - x0), ph / (y1 - y0))
        nw, nh = int(round((x1 - x0) * sc)), int(round((y1 - y0) * sc))
        panel = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        panel = np.clip(panel.astype(np.float32) * 0.72 + 255 * 0.28, 0, 255).astype(np.uint8)
        for lname, col in overlays:
            if lname not in by_name:
                continue
            L = by_name[lname]
            pts_p = np.column_stack([(L.pts_rest[:, 0] - x0) * sc, (L.pts_rest[:, 1] - y0) * sc])
            for tri in L.tris:
                cv2.polylines(panel, [np.round(pts_p[tri]).astype(np.int32)], True, col, 1, cv2.LINE_AA)
            for p in pts_p:
                cv2.circle(panel, (int(round(p[0])), int(round(p[1]))), 2, col, -1, cv2.LINE_AA)
        r, c = divmod(idx, 2)
        ox = 12 + c * (pw + 12) + (pw - nw) // 2
        oy = 12 + r * (ph + 30) + 26 + (ph - nh) // 2
        dr.text((12 + c * (pw + 12) + 4, 12 + r * (ph + 30) + 4), title, fill=(240, 242, 248))
        out.paste(Image.fromarray(panel), (ox, oy))
    p_out = os.path.join(out_dir, "proof_stage1_artmeshes.jpg")
    out.save(p_out, quality=93)
    return p_out


def render_stage2_face_sheet(rig: Any, out_dir: str) -> Tuple[int, str]:
    roi_eye = (510, 270, 930, 585)
    roi_mth = (560, 350, 880, 590)
    row1_cases = [
        ("Rest (Open=1.0)", {"ParamEyeROpen": 1.0, "ParamEyeLOpen": 1.0}),
        ("Half Blink (0.5)", {"ParamEyeROpen": 0.5, "ParamEyeLOpen": 0.5}),
        ("Full Blink (0.0)", {"ParamEyeROpen": 0.0, "ParamEyeLOpen": 0.0}),
        ("Closed Smile", {"ParamEyeROpen": 0.0, "ParamEyeLOpen": 0.0, "ParamEyeRSmile": 1.0, "ParamEyeLSmile": 1.0}),
        ("Wink R (R=0,L=1)", {"ParamEyeROpen": 0.0, "ParamEyeLOpen": 1.0, "ParamEyeRSmile": 1.0}),
        ("Gaze L+Up (-1,+1)", {"ParamEyeBallX": -1.0, "ParamEyeBallY": 1.0}),
        ("Gaze R+Dn+Shrink", {"ParamEyeBallX": 1.0, "ParamEyeBallY": -1.0, "ParamEyeBallForm": -1.0}),
    ]
    row2_cases = [
        ("Mouth Rest", fm2.MOUTH_VOWEL_DIMLESS["rest"]),
        ("Vowel A", fm2.MOUTH_VOWEL_DIMLESS["m_A"]),
        ("Vowel I (Teeth)", fm2.MOUTH_VOWEL_DIMLESS["m_I"]),
        ("Vowel U", fm2.MOUTH_VOWEL_DIMLESS["m_U"]),
        ("Vowel E", fm2.MOUTH_VOWEL_DIMLESS["m_E"]),
        ("Vowel O", fm2.MOUTH_VOWEL_DIMLESS["m_O"]),
        ("3x3 Wide Happy", fm2.MOUTH_3X3_DIMLESS["m_10_pos"]),
    ]
    tw, th, pad, hdr = 270, 210, 10, 26
    out = Image.new("RGB", (7 * tw + 8 * pad, 2 * (th + hdr) + 3 * pad), (24, 24, 28))
    dr = ImageDraw.Draw(out)
    max_inv = 0
    for i, (lbl, prm) in enumerate(row1_cases):
        pts_map, inv = rig.evaluate_all(prm)
        max_inv = max(max_inv, inv)
        img = render_deformed_frame(rig.layers, pts_map, roi_eye, out_scale=0.85, bg_rgb=(248, 248, 250))
        x, y = pad + i * (tw + pad), pad
        dr.text((x + 2, y + 4), f"{lbl} (inv={inv})", fill=(240, 240, 245))
        out.paste(Image.fromarray(img).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hdr))
    for i, (lbl, mspec) in enumerate(row2_cases):
        pts_map, inv = rig.evaluate_all({}, mouth_spec=mspec)
        max_inv = max(max_inv, inv)
        img = render_deformed_frame(rig.layers, pts_map, roi_mth, out_scale=1.0, bg_rgb=(248, 248, 250))
        x, y = pad + i * (tw + pad), pad + (th + hdr + pad)
        dr.text((x + 2, y + 4), f"{lbl} (inv={inv})", fill=(240, 240, 245))
        out.paste(Image.fromarray(img).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hdr))
    p_out = os.path.join(out_dir, "proof_stage2_face_expressions.jpg")
    out.save(p_out, quality=93)
    print(f"STAGE 2 COMPLETE: max_inverted_tris={max_inv} | Saved {p_out}", flush=True)
    return max_inv, p_out


def render_stage3_sheets(rig: Any, out_dir: str) -> Tuple[int, int, str, str]:
    roi_head = (410, 75, 1030, 725)
    grid_vals = [
        ("Up-Left (-30,+30)", -30, +30), ("Up (0,+30)", 0, +30), ("Up-Right (+30,+30)", +30, +30),
        ("Left (-30,0)", -30, 0),        ("Center (0,0)", 0, 0), ("Right (+30,0)", +30, 0),
        ("Dn-Left (-30,-30)", -30, -30), ("Down (0,-30)", 0, -30), ("Dn-Right (+30,-30)", +30, -30),
    ]
    tw, th, pad, hdr = 390, 410, 12, 26
    out_a = Image.new("RGB", (3 * tw + 4 * pad, 3 * (th + hdr) + 4 * pad), (24, 24, 28))
    dr_a = ImageDraw.Draw(out_a)
    max_inv_3a = 0
    for idx, (lbl, ax, ay) in enumerate(grid_vals):
        r, c = divmod(idx, 3)
        pts_map, inv = rig.evaluate_all({"ParamAngleX": ax, "ParamAngleY": ay})
        max_inv_3a = max(max_inv_3a, inv)
        img = render_deformed_frame(rig.layers, pts_map, roi_head, out_scale=0.68, bg_rgb=(248, 248, 250))
        x, y = pad + c * (tw + pad), pad + r * (th + hdr + pad)
        dr_a.text((x + 4, y + 4), f"{lbl} | inv={inv}", fill=(240, 240, 245))
        out_a.paste(Image.fromarray(img).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hdr))
    pa = os.path.join(out_dir, "proof_stage3a_head_9axis.jpg")
    out_a.save(pa, quality=93)
    print(f"STAGE 3A COMPLETE: max_inverted_tris={max_inv_3a} | Saved {pa}", flush=True)

    roi_full = (150, 40, 1290, 2090)
    stress_cases = [
        ("Rest (Magenta #FF00FF)", {}, None, (255, 0, 255)),
        ("HeadZ+30 + BodyZ+10 + Breath", {"ParamAngleZ": 30, "ParamBodyAngleZ": 10, "ParamBreath": 1.0}, None, (255, 0, 255)),
        ("Head(-30,-30,-25)+Body(-10,-10)", {"ParamAngleX": -30, "ParamAngleY": -30, "ParamAngleZ": -25, "ParamBodyAngleX": -10, "ParamBodyAngleY": -10, "ParamBodyAngleZ": -8}, fm2.MOUTH_VOWEL_DIMLESS["m_A"], (255, 0, 255)),
        ("Head(+30,+25,+25)+Body(+10,+10)+Phys", {"ParamAngleX": 30, "ParamAngleY": 25, "ParamAngleZ": 25, "ParamBodyAngleX": 10, "ParamBodyAngleY": 10, "ParamBodyAngleZ": 8, "ParamEyeROpen": 0.0, "ParamEyeRSmile": 1.0}, fm2.MOUTH_3X3_DIMLESS["m_10_pos"], (255, 0, 255)),
        ("Clean Studio Pose (3D+Smile)", {"ParamAngleX": 24, "ParamAngleY": -16, "ParamAngleZ": 18, "ParamBodyAngleX": 7, "ParamBodyAngleZ": 6, "ParamBreath": 0.8, "ParamEyeBallX": -0.5, "ParamEyeBallY": 0.3}, fm2.MOUTH_VOWEL_DIMLESS["m_E"], (246, 247, 251)),
    ]
    fw_p, fh_p = 360, 650
    out_b = Image.new("RGB", (5 * fw_p + 6 * pad, fh_p + hdr + 2 * pad), (24, 24, 28))
    dr_b = ImageDraw.Draw(out_b)
    max_inv_3b = 0
    for idx, (lbl, prm, mspec, bg) in enumerate(stress_cases):
        phys = (
            {
                "ParamHairFront": 0.9, "ParamHairSideL": 1.0, "ParamHairSideR": 1.0,
                "ParamHairSideLOuter": 1.10, "ParamHairSideROuter": 1.10,
                "ParamHairBack": 0.85, "ParamHairAhoge": 1.0,
                "ParamRobeL": 0.9, "ParamRobeR": 0.9, "ParamSkirt": 0.9, "ParamAccessory1": 1.0,
            }
            if "Phys" in lbl else {}
        )
        bang = [6, 10, 14, 18, 22, 26, 30] if "Phys" in lbl else None
        pts_map, inv = rig.evaluate_all(prm, mouth_spec=mspec, physics_params=phys, braid_angles=bang)
        max_inv_3b = max(max_inv_3b, inv)
        img = render_deformed_frame(rig.layers, pts_map, roi_full, out_scale=0.35, bg_rgb=bg)
        x = pad + idx * (fw_p + pad)
        dr_b.text((x + 4, pad + 4), f"{lbl} (inv={inv})", fill=(240, 240, 245))
        out_b.paste(Image.fromarray(img).resize((fw_p, fh_p), Image.Resampling.LANCZOS), (x, pad + hdr))
    pb = os.path.join(out_dir, "proof_stage3b_body_xyz_stress.jpg")
    out_b.save(pb, quality=93)
    print(f"STAGE 3B COMPLETE: max_inverted_tris={max_inv_3b} | Saved {pb}", flush=True)
    return max_inv_3a, max_inv_3b, pa, pb


def render_stage3_400pct_extreme_zoom(rig: Any, out_dir: str, roi_sq: Tuple[int, int, int, int] = (460, 100, 980, 620)) -> Tuple[int, str]:
    cases = [
        ("Up-Left (-30,+30)", {"ParamAngleX": -30.0, "ParamAngleY": 30.0}),
        ("Up-Right (+30,+30)", {"ParamAngleX": 30.0, "ParamAngleY": 30.0}),
        ("Left (-30, 0)", {"ParamAngleX": -30.0, "ParamAngleY": 0.0}),
        ("Right (+30, 0)", {"ParamAngleX": 30.0, "ParamAngleY": 0.0}),
        ("Dn-Left (-30,-30)", {"ParamAngleX": -30.0, "ParamAngleY": -30.0}),
        ("Dn-Right (+30,-30)", {"ParamAngleX": 30.0, "ParamAngleY": -30.0}),
    ]
    cw, ch, hdr, pad = 640, 640, 32, 10
    sheet = Image.new("RGB", (3 * cw + 4 * pad, 2 * (ch + hdr) + 3 * pad), (20, 22, 26))
    dr = ImageDraw.Draw(sheet)
    max_inv_z = 0
    for idx, (lbl, prm) in enumerate(cases):
        pts_map, inv = rig.evaluate_all(prm)
        max_inv_z = max(max_inv_z, inv)
        im = render_deformed_frame(rig.layers, pts_map, roi_sq, out_scale=1.4, bg_rgb=(255, 255, 255))
        r, c = divmod(idx, 3)
        ox, oy = pad + c * (cw + pad), pad + r * (ch + hdr + pad)
        dr.text((ox + 8, oy + 6), f"Bezier Rig v2 | {lbl} | InvTri={inv}", fill=(135, 245, 175))
        sheet.paste(Image.fromarray(im).resize((cw, ch), Image.Resampling.LANCZOS), (ox, oy + hdr))
    p_z = os.path.join(out_dir, "proof_stage3_400pct_extreme_zoom.jpg")
    sheet.save(p_z, quality=94)
    print(f"STAGE 3 HOSTILE 400% ZOOM SAVED (max_inv={max_inv_z}): {p_z}", flush=True)
    return max_inv_z, p_z
