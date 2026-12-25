"""v2 Part-Specific, Feature-Line & Flow-Guided Live2D Topology Mesh Planner.

Built directly from multimodal visual & geometric dissection of official Live2D Pro models
(`mao_pro`, `hiyori_pro`, `ariu`). Unlike alpha-only isotropic Delaunay meshing, each
anatomical category uses its own dedicated Live2D deformation-aware topology + RGB internal
feature extraction + constrained edge-flipping triangulation (CDT):

  1. face_base     : Dense jawline/cheek rim + center symmetry spine + sparse flat interior
  2. eyelash       : 3-rail curved bending ladder (outer + dark-core center spine + inner)
  3. eyewhite      : Horizontal 3-band + vertical ribs aligned to RGB upper-eyelid shadow arc
  4. iris          : True painted pupil-center radial wheel (2 concentric rings x 12 spokes)
  5. eyebrow       : Lightweight 2-rail curved strip + explicit tapered tip envelope (100% cov)
  6. mouth_lip     : Dual-density RGB lip-line topology (ultra-dense double row on dark lip
                     stroke + coarse fan over lip-skin flap; or 18-seg 3-rail for pure stroke)
  7. front_bangs   : RGB parting-seam & lock-centerline fanning topology + 100% hair-tip lock
  8. hair_ribbon   : Anisotropic longitudinal 3-rail flow ribbon (side_hair / ahoge / ribbon)
  9. back_hair     : Vertical flow-column grid + internal RGB color-band seam + bottom tip lock
 10. body_cloth    : Center-symmetric structured column grid (neck / torso / skirt)

All step sizes and padding scale automatically to each layer's own resolution (model-agnostic).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay


# ---------------------------------------------------------------------------
# 1. Scale-Invariant Mask, Tip-Preserving Contour & RGB Feature Extraction
# ---------------------------------------------------------------------------

def _build_envelope(
    rgba: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad_px: int | None = None,
    alpha_thresh: int = 8,
    close_gaps: bool = False,
) -> tuple[np.ndarray, int, int, np.ndarray, int]:
    """Build tight dilated silhouette mask guaranteeing 100% opaque coverage including sharp tips.

    Set close_gaps=False (default) so narrow V-notches between hair tips are NEVER bridged!
    """
    h, w = rgba.shape[:2]
    max_dim = max(h, w)
    if pad_px is None:
        pad_px = int(np.clip(round(max_dim * 0.015), 3, 12))
    pad_px = max(2, int(pad_px))
    border = pad_px + 6

    alpha = rgba[:, :, 3]
    bin_m = (alpha > alpha_thresh).astype(np.uint8) * 255
    padded = cv2.copyMakeBorder(bin_m, border, border, border, border, cv2.BORDER_CONSTANT, value=0)
    k = 2 * pad_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dil = cv2.dilate(padded, kernel, iterations=1)
    if close_gaps:
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dil = cv2.morphologyEx(dil, cv2.MORPH_CLOSE, close_k)

    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        ox, oy = bbox[0] - border, bbox[1] - border
        rect = np.array([[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]], dtype=np.float64)
        return dil, ox, oy, rect, pad_px

    main_cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    ox, oy = bbox[0] - border, bbox[1] - border
    main_cnt[:, 0] += ox
    main_cnt[:, 1] += oy
    return dil, ox, oy, main_cnt, pad_px


def _inpaint_transparent_lab(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (lab_filled float32, inner_mask uint8) with transparent exterior seamlessly inpainted."""
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    opaque = (alpha > 140).astype(np.uint8)
    k_er = max(3, int(round(min(h, w) * 0.022)) | 1)
    k_er = min(k_er, 7)
    inner = cv2.erode(opaque, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)))
    if inner.sum() < 10:
        inner = opaque.copy()

    lab = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    inv = (opaque == 0).astype(np.uint8)
    if np.any(inv) and np.any(opaque):
        lab_f = np.empty_like(lab)
        for c in range(3):
            ch_u8 = np.clip(lab[:, :, c], 0, 255).astype(np.uint8)
            lab_f[:, :, c] = cv2.inpaint(ch_u8, inv, 5, cv2.INPAINT_TELEA).astype(np.float32)
    else:
        lab_f = lab
    return lab_f, inner


def extract_rgb_features(rgba: np.ndarray) -> dict[str, np.ndarray]:
    """Extract multi-scale dark lineart valley map & LAB color/shadow boundary map."""
    h, w = rgba.shape[:2]
    max_dim = max(h, w)
    lab_f, inner = _inpaint_transparent_lab(rgba)
    L = lab_f[:, :, 0]

    # 1. Dark-line valley response (lip line, hair parting seams, painted strokes)
    valley = np.zeros((h, w), dtype=np.float32)
    for frac in (0.008, 0.016, 0.030):
        sig = max(1.2, max_dim * frac)
        blur = cv2.GaussianBlur(L, (0, 0), sigmaX=sig)
        valley = np.maximum(valley, np.maximum(0.0, blur - L))
    valley *= inner.astype(np.float32)

    # 2. LAB color/shadow boundary response (eyewhite shadow arc, iris ring, back_hair color band)
    sm = np.empty_like(lab_f)
    for c in range(3):
        sm[:, :, c] = cv2.bilateralFilter(lab_f[:, :, c], d=7, sigmaColor=18, sigmaSpace=7)
    gx = sum(cv2.Sobel(sm[:, :, c], cv2.CV_32F, 1, 0, ksize=3) ** 2 for c in range(3))
    gy = sum(cv2.Sobel(sm[:, :, c], cv2.CV_32F, 0, 1, ksize=3) ** 2 for c in range(3))
    color_edge = np.sqrt(gx + gy) * inner.astype(np.float32)

    return {"L": L, "valley": valley, "color_edge": color_edge, "inner": inner}


def _thin_binary(mask_u8: np.ndarray) -> np.ndarray:
    """Thin binary uint8 (0/255) mask to 1-px skeleton."""
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(mask_u8)
    skel = np.zeros_like(mask_u8)
    img = mask_u8.copy()
    el = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, el)
        temp = cv2.subtract(img, cv2.dilate(eroded, el))
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def _resample_polyline(pts: np.ndarray, n_pts: int) -> np.ndarray:
    """Uniform arc-length resample of an open polyline to n_pts points."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 1 or n_pts <= 1:
        return pts[:1].copy()
    diffs = np.diff(pts, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], n_pts, axis=0)
    targets = np.linspace(0.0, total, n_pts)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.column_stack([xs, ys])


def _resample_closed_weighted(
    cnt: np.ndarray,
    n_pts: int,
    weight_fn=None,
) -> np.ndarray:
    """Resample a closed contour using optional per-point density weights while preserving sharp peaks."""
    n = len(cnt)
    if n <= n_pts:
        return cnt.copy()
    diffs = np.diff(np.vstack([cnt, cnt[:1]]), axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    if weight_fn is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.maximum(0.15, np.asarray(weight_fn(cnt), dtype=np.float64))
    # Weighted arc length
    dw = seg_len * w
    cum = np.concatenate([[0.0], np.cumsum(dw)])
    total = float(cum[-1])
    targets = np.linspace(0.0, total, n_pts, endpoint=False)
    closed_x = np.concatenate([cnt[:, 0], [cnt[0, 0]]])
    closed_y = np.concatenate([cnt[:, 1], [cnt[0, 1]]])
    xs = np.interp(targets, cum, closed_x)
    ys = np.interp(targets, cum, closed_y)
    return np.column_stack([xs, ys])


def _dedupe_points_and_remap(
    pts: np.ndarray,
    constraints: list[tuple[int, int]],
    min_dist: float,
    protect_prefix: int = 0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Merge near-duplicate points while preserving exact order of `0..protect_prefix-1` rim vertices."""
    if len(pts) == 0:
        return pts, []
    kept: list[np.ndarray] = []
    remap = np.full(len(pts), -1, dtype=np.int32)
    min_d2 = min_dist * min_dist
    for i in range(min(protect_prefix, len(pts))):
        remap[i] = len(kept)
        kept.append(pts[i])
    for i in range(min(protect_prefix, len(pts)), len(pts)):
        p = pts[i]
        found = -1
        for j, kp in enumerate(kept):
            dx, dy = p[0] - kp[0], p[1] - kp[1]
            if dx * dx + dy * dy < min_d2:
                found = j
                break
        if found >= 0:
            remap[i] = found
        else:
            remap[i] = len(kept)
            kept.append(p)
    new_cons_set: set[tuple[int, int]] = set()
    for a, b in constraints:
        if 0 <= a < len(pts) and 0 <= b < len(pts):
            na, nb = int(remap[a]), int(remap[b])
            if na != nb:
                new_cons_set.add((min(na, nb), max(na, nb)))
    return np.array(kept, dtype=np.float64), sorted(new_cons_set)


# ---------------------------------------------------------------------------
# 2. Constrained Edge-Flipping Triangulation (CDT) + Polygon Filtering
# ---------------------------------------------------------------------------

def _orient2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _segments_strictly_intersect(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> bool:
    o1 = _orient2d(p1, p2, q1)
    o2 = _orient2d(p1, p2, q2)
    o3 = _orient2d(q1, q2, p1)
    o4 = _orient2d(q1, q2, p2)
    return (o1 * o2 < -1e-6) and (o3 * o4 < -1e-6)


def _enforce_constrained_edges(
    pts: np.ndarray,
    tris: list[tuple[int, int, int]],
    constraints: list[tuple[int, int]],
) -> list[tuple[int, int, int]]:
    """Enforce required internal feature edges via iterative convex-quad diagonal flipping."""
    if not constraints or not tris:
        return tris

    # Ensure every triangle is CCW
    tri_list: list[list[int]] = []
    for a, b, c in tris:
        if _orient2d(pts[a], pts[b], pts[c]) < 0:
            tri_list.append([a, c, b])
        else:
            tri_list.append([a, b, c])

    def build_edge_map():
        emap: dict[tuple[int, int], list[int]] = {}
        for ti, (a, b, c) in enumerate(tri_list):
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                emap.setdefault(k, []).append(ti)
        return emap

    for u_c, v_c in constraints:
        edge_key = (min(u_c, v_c), max(u_c, v_c))
        for _pass in range(18):
            emap = build_edge_map()
            if edge_key in emap:
                break
            # Find all interior edges strictly crossing (u_c, v_c)
            flipped_any = False
            for ek, adj in list(emap.items()):
                if len(adj) != 2:
                    continue
                e0, e1 = ek
                if e0 in edge_key or e1 in edge_key:
                    continue
                if not _segments_strictly_intersect(pts[u_c], pts[v_c], pts[e0], pts[e1]):
                    continue
                t1_i, t2_i = adj[0], adj[1]
                t1, t2 = tri_list[t1_i], tri_list[t2_i]
                opp1 = [x for x in t1 if x not in ek]
                opp2 = [x for x in t2 if x not in ek]
                if len(opp1) != 1 or len(opp2) != 1:
                    continue
                o1, o2 = opp1[0], opp2[0]
                if o1 == o2:
                    continue
                # Check strict convexity of quad (o1, e0, o2, e1)
                if _segments_strictly_intersect(pts[o1], pts[o2], pts[e0], pts[e1]):
                    # Flip diagonal (e0, e1) -> (o1, o2)
                    nt1 = [o1, o2, e0] if _orient2d(pts[o1], pts[o2], pts[e0]) > 0 else [o1, e0, o2]
                    nt2 = [o1, o2, e1] if _orient2d(pts[o1], pts[o2], pts[e1]) > 0 else [o1, e1, o2]
                    if abs(_orient2d(pts[nt1[0]], pts[nt1[1]], pts[nt1[2]])) > 1e-4 and abs(_orient2d(pts[nt2[0]], pts[nt2[1]], pts[nt2[2]])) > 1e-4:
                        tri_list[t1_i] = nt1
                        tri_list[t2_i] = nt2
                        flipped_any = True
                        break
            if not flipped_any:
                break

    return [(t[0], t[1], t[2]) for t in tri_list]


def build_constrained_mesh(
    pts: np.ndarray,
    contour_poly: np.ndarray,
    constraints: list[tuple[int, int]] | None = None,
    dil_mask: np.ndarray | None = None,
    ox: int = 0,
    oy: int = 0,
    keep_all_hull: bool = False,
    strict_poly_clip: bool = True,
) -> np.ndarray:
    """Simulate Cubism Editor's exact `Draw Boundary + Feature Chains + Auto-Connect (Ctrl+R)`:
    1. Pure Delaunay triangulation on all vertices.
    2. Lock clicked boundary loop & internal feature-chain edges via CDT flipping.
    3. Clip strictly to the closed outer boundary polygon (centroid + edge midpoints inside)
       so triangles NEVER bridge across transparent concave hair V-notches!
    """
    if len(pts) < 3:
        return np.zeros((0, 3), dtype=np.int32)
    tri_obj = Delaunay(pts)
    raw_tris = [tuple(int(i) for i in t) for t in tri_obj.simplices]
    if constraints:
        raw_tris = _enforce_constrained_edges(pts, raw_tris, constraints)

    if keep_all_hull:
        return np.array(raw_tris, dtype=np.int32)

    poly32 = contour_poly.astype(np.float32)
    kept = []
    for a, b, c in raw_tris:
        pa, pb, pc = pts[a], pts[b], pts[c]
        g = (pa + pb + pc) / 3.0
        if strict_poly_clip:
            m1 = 0.5 * (pa + pb)
            m2 = 0.5 * (pb + pc)
            m3 = 0.5 * (pc + pa)
            if (
                cv2.pointPolygonTest(poly32, (float(g[0]), float(g[1])), False) >= -0.5
                and cv2.pointPolygonTest(poly32, (float(m1[0]), float(m1[1])), False) >= -1.5
                and cv2.pointPolygonTest(poly32, (float(m2[0]), float(m2[1])), False) >= -1.5
                and cv2.pointPolygonTest(poly32, (float(m3[0]), float(m3[1])), False) >= -1.5
            ):
                kept.append((a, b, c))
        else:
            if dil_mask is not None:
                gx, gy = int(round(g[0] - ox)), int(round(g[1] - oy))
                if 0 <= gy < dil_mask.shape[0] and 0 <= gx < dil_mask.shape[1] and dil_mask[gy, gx] > 0:
                    kept.append((a, b, c))
                    continue
            if cv2.pointPolygonTest(poly32, (float(g[0]), float(g[1])), False) >= -2.0:
                kept.append((a, b, c))
    return np.array(kept, dtype=np.int32) if kept else np.array(raw_tris, dtype=np.int32)


def simulate_cubism_autoconnect(plan: dict[str, Any]) -> np.ndarray:
    """Independent Cubism Editor `Auto-Connect (Ctrl+R)` simulator.

    Takes ONLY what the clicker actually clicks in Cubism (`points`, closed `boundary_loops`,
    and optional clicked `constraint_edges` from `feature_chains`) and reconstructs the mesh
    purely via Cubism-equivalent constrained Delaunay + boundary polygon clip!
    """
    pts = np.array(plan["points"], dtype=np.float64)
    b_loops = plan.get("boundary_loops") or []
    poly = np.array(b_loops[0], dtype=np.float64) if (b_loops and len(b_loops[0]) >= 3) else np.array(plan["contour_poly"], dtype=np.float64)
    # Build constraints strictly from clicked boundary loop + clicked internal feature chains
    cons_set: set[tuple[int, int]] = set()
    if b_loops and len(b_loops[0]) >= 3:
        b_len = len(b_loops[0])
        for i in range(b_len):
            a, b = i, (i + 1) % b_len
            if a < len(pts) and b < len(pts):
                cons_set.add((min(a, b), max(a, b)))
    for e in plan.get("constraint_edges") or []:
        a, b = int(e[0]), int(e[1])
        if 0 <= a < len(pts) and 0 <= b < len(pts) and a != b:
            cons_set.add((min(a, b), max(a, b)))
    return build_constrained_mesh(pts, poly, sorted(cons_set), strict_poly_clip=True)


def _pack_plan(
    strategy: str,
    pts: np.ndarray,
    tris: np.ndarray,
    contour_poly: np.ndarray,
    boundary_count: int,
    constraints: list[tuple[int, int]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pts_list = [[round(float(x), 1), round(float(y), 1)] for x, y in pts]
    poly_list = [[round(float(x), 1), round(float(y), 1)] for x, y in contour_poly]
    b_loop = pts_list[:boundary_count] if boundary_count >= 3 else []
    inter = pts_list[boundary_count:]
    out: dict[str, Any] = {
        "strategy": strategy,
        "points": pts_list,
        "triangles": tris.tolist(),
        "constraint_edges": [[int(a), int(b)] for a, b in constraints],
        "boundary_loops": [b_loop] if b_loop else [],
        "interior_points": inter,
        "contour_poly": poly_list,
    }
    if extra:
        out.update(extra)
    return out


def _add_chain_constraints(start_idx: int, length: int, closed: bool = False) -> list[tuple[int, int]]:
    edges = [(start_idx + i, start_idx + i + 1) for i in range(length - 1)]
    if closed and length >= 3:
        edges.append((start_idx + length - 1, start_idx))
    return edges


# ---------------------------------------------------------------------------
# 3. The 10 Part-Specific Live2D Topology Generators
# ---------------------------------------------------------------------------

def plan_face_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    """1. Face Base: Dense jawline/cheek rim + vertical center spine + sparse flat interior."""
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(5, int(round(max(w, h) * 0.015))))
    x_mid = 0.5 * (bbox[0] + bbox[2])
    y_min, y_max = float(cnt[:, 1].min()), float(cnt[:, 1].max())
    y_span = max(1.0, y_max - y_min)

    # Weight outer contour: 2.3x denser on lower cheeks & jawline (y > 48%) where AngleX/Y bends silhouette!
    def face_weight(pts_c: np.ndarray) -> np.ndarray:
        yn = (pts_c[:, 1] - y_min) / y_span
        return np.where(yn > 0.48, 1.0 + 1.5 * ((yn - 0.48) / 0.52), 0.72)

    n_rim = 48
    rim = _resample_closed_weighted(cnt, n_rim, weight_fn=face_weight)

    pts_list: list[np.ndarray] = [rim]
    constraints: list[tuple[int, int]] = _add_chain_constraints(0, len(rim), closed=True)

    # Sparse vertical symmetry spine (4 interior nodes along nose bridge -> mouth -> chin support)
    ys_center = np.linspace(y_min + 0.16 * y_span, y_max - 0.16 * y_span, 4)
    spine_idx_start = len(rim)
    spine_pts = np.column_stack([np.full(len(ys_center), x_mid), ys_center])
    pts_list.append(spine_pts)
    constraints.extend(_add_chain_constraints(spine_idx_start, len(spine_pts), closed=False))

    # Sparse symmetric cheek support ring (just 3 rows x 2 sides = 6 pts inside flat skin, like mao_pro!)
    dist_in = cv2.distanceTransform(dil, cv2.DIST_L2, 5)
    cheek_pts = []
    for fy, fx in [(0.26, 0.25), (0.48, 0.28), (0.70, 0.23)]:
        gy = y_min + fy * y_span
        for sgn in (-1.0, 1.0):
            gx = x_mid + sgn * fx * w
            lx, ly = int(round(gx - ox)), int(round(gy - oy))
            if 0 <= ly < dil.shape[0] and 0 <= lx < dil.shape[1] and dist_in[ly, lx] > max(12.0, 0.08 * w):
                cheek_pts.append([gx, gy])
    if cheek_pts:
        pts_list.append(np.array(cheek_pts, dtype=np.float64))

    all_pts = np.vstack(pts_list)
    all_pts, constraints = _dedupe_points_and_remap(all_pts, constraints, min_dist=max(6.0, 0.025 * w), protect_prefix=len(rim))
    tris = build_constrained_mesh(all_pts, rim, constraints, strict_poly_clip=True)
    return _pack_plan("face_v2_jawline_sparse", all_pts, tris, rim, len(rim), constraints)


def plan_eyelash_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int], n_segs: int = 16) -> dict[str, Any]:
    """2. Upper/Lower Eyelash: 3-rail curved bending ladder (outer + dark-core center spine + inner)."""
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(4, int(round(max(w, h) * 0.028))))
    alpha = rgba[:, :, 3]
    L = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float64)
    # Darkness weight for locating the true dark eyelash core
    dark_w = ((255.0 - L) * (alpha.astype(np.float64) / 255.0)) ** 2

    ys_o, xs_o = np.where(alpha > 15)
    x_min_l, x_max_l = int(xs_o.min()), int(xs_o.max())
    # Sample along X with dense vertical dark-core spine
    x_samples = np.linspace(x_min_l, x_max_l, n_segs + 1)
    top_rail, mid_rail, bot_rail = [], [], []

    for x_f in x_samples:
        xi = int(np.clip(round(x_f), 0, w - 1))
        col_x0, col_x1 = max(0, xi - 2), min(w, xi + 3)
        sub_a = alpha[:, col_x0:col_x1]
        sub_w = dark_w[:, col_x0:col_x1]
        ys_c = np.where(sub_a.max(axis=1) > 12)[0]
        if len(ys_c) == 0:
            continue
        yt = float(ys_c.min()) - pad_px
        yb = float(ys_c.max()) + pad_px
        w_col = sub_w.sum(axis=1)
        if w_col.sum() > 1e-3:
            ym = float(np.sum(np.arange(h) * w_col) / w_col.sum())
        else:
            ym = 0.5 * (yt + yb)
        gx = float(bbox[0] + x_f)
        top_rail.append([gx, bbox[1] + yt])
        mid_rail.append([gx, bbox[1] + ym])
        bot_rail.append([gx, bbox[1] + yb])

    top_arr = np.array(top_rail, dtype=np.float64)
    mid_arr = np.array(mid_rail, dtype=np.float64)
    bot_arr = np.array(bot_rail, dtype=np.float64)

    # Smooth rails slightly along arch while keeping tips outside opaque alpha!
    if len(top_arr) >= 5:
        mid_arr[:, 1] = gaussian_filter1d(mid_arr[:, 1], sigma=1.0, mode="nearest")
        top_arr[:, 1] = np.minimum(top_arr[:, 1], gaussian_filter1d(top_arr[:, 1], sigma=0.9, mode="nearest"))
        bot_arr[:, 1] = np.maximum(bot_arr[:, 1], gaussian_filter1d(bot_arr[:, 1], sigma=0.9, mode="nearest"))

    # Add explicit left & right outer tip caps past alpha tips so coverage is 100.00%
    left_cap = np.array([[top_arr[0, 0] - pad_px, mid_arr[0, 1]]])
    right_cap = np.array([[top_arr[-1, 0] + pad_px, mid_arr[-1, 1]]])

    # Build clean structured 3-rail quad strip triangulated directly (zero Delaunay bleed across arch!)
    m = len(top_arr)
    # Vertex order: [left_cap, top_0..m-1, right_cap, bot_m-1..0 (boundary loop), mid_0..m-1 (interior spine)]
    boundary = np.vstack([left_cap, top_arr, right_cap, bot_arr[::-1]])
    all_pts = np.vstack([boundary, mid_arr])

    idx_l = 0
    idx_t = lambda k: 1 + k
    idx_r = 1 + m
    idx_b = lambda k: (2 + m) + (m - 1 - k)
    idx_m = lambda k: len(boundary) + k

    tris = []
    # Left end fan
    tris.append((idx_l, idx_t(0), idx_m(0)))
    tris.append((idx_l, idx_m(0), idx_b(0)))
    # Ribbon quads along arch
    for k in range(m - 1):
        # Upper band
        tris.append((idx_t(k), idx_t(k + 1), idx_m(k + 1)))
        tris.append((idx_t(k), idx_m(k + 1), idx_m(k)))
        # Lower band
        tris.append((idx_m(k), idx_m(k + 1), idx_b(k + 1)))
        tris.append((idx_m(k), idx_b(k + 1), idx_b(k)))
    # Right end fan
    tris.append((idx_t(m - 1), idx_r, idx_m(m - 1)))
    tris.append((idx_m(m - 1), idx_r, idx_b(m - 1)))

    constraints = _add_chain_constraints(len(boundary), m, closed=False)
    tris_arr = np.array(tris, dtype=np.int32)
    return _pack_plan("eyelash_v2_3rail_ladder", all_pts, tris_arr, boundary, len(boundary), constraints)


def plan_eyewhite_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int], n_cols: int = 10) -> dict[str, Any]:
    """3. Eyewhite: Horizontal 3-band + vertical ribs aligned to RGB upper-eyelid shadow arc (NOT radial!)."""
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(4, int(round(max(w, h) * 0.032))))
    alpha = rgba[:, :, 3]
    feats = extract_rgb_features(rgba)
    ce = feats["color_edge"]

    ys_o, xs_o = np.where(alpha > 10)
    x0_l, x1_l = int(xs_o.min()), int(xs_o.max())
    span_x = max(1, x1_l - x0_l)

    # Detect internal upper-eyelid shadow boundary arc y_shd(x) from LAB color_edge
    shd_xs, shd_ys, shd_ws = [], [], []
    for xi in range(x0_l + int(0.08 * span_x), x1_l - int(0.08 * span_x)):
        ys_c = np.where(alpha[:, xi] > 100)[0]
        if len(ys_c) < 10:
            continue
        yt_c, yb_c = int(ys_c.min()), int(ys_c.max())
        ch_c = yb_c - yt_c
        y_lo, y_hi = yt_c + int(0.14 * ch_c), yt_c + int(0.72 * ch_c)
        col_ce = ce[y_lo:y_hi, xi]
        if len(col_ce) > 0 and float(col_ce.max()) > 16.0:
            best_y = y_lo + int(np.argmax(col_ce))
            shd_xs.append(float(xi))
            shd_ys.append(float(best_y))
            shd_ws.append(float(col_ce.max()))

    has_shadow_arc = len(shd_xs) >= max(8, int(0.22 * span_x))
    shd_poly = None
    if has_shadow_arc:
        shd_poly = np.polyfit(np.array(shd_xs), np.array(shd_ys), deg=2, w=np.array(shd_ws))

    # Sample n_cols paired vertical columns from left corner to right corner
    x_grid = np.linspace(x0_l, x1_l, n_cols)
    top_pts, mid_pts, bot_pts = [], [], []
    for xf in x_grid:
        xi = int(np.clip(round(xf), 0, w - 1))
        c0, c1 = max(0, xi - 3), min(w, xi + 4)
        ys_c = np.where(alpha[:, c0:c1].max(axis=1) > 8)[0]
        if len(ys_c) == 0:
            continue
        yt = float(ys_c.min()) - pad_px
        yb = float(ys_c.max()) + pad_px
        if shd_poly is not None:
            ym = float(np.polyval(shd_poly, xf))
            # Clamp smoothly inside (yt + 15%, yb - 15%)
            ym = float(np.clip(ym, yt + 0.16 * (yb - yt), yb - 0.18 * (yb - yt)))
        else:
            ym = yt + 0.42 * (yb - yt)
        gx = float(bbox[0] + xf)
        top_pts.append([gx, bbox[1] + yt])
        mid_pts.append([gx, bbox[1] + ym])
        bot_pts.append([gx, bbox[1] + yb])

    top_arr = np.array(top_pts, dtype=np.float64)
    mid_arr = np.array(mid_pts, dtype=np.float64)
    bot_arr = np.array(bot_pts, dtype=np.float64)

    # Explicit padded left & right eye-corner tips so coverage is 100.00%
    left_tip = np.array([[bbox[0] + x0_l - pad_px, mid_arr[0, 1]]])
    right_tip = np.array([[bbox[0] + x1_l + pad_px, mid_arr[-1, 1]]])

    m = len(top_arr)
    boundary = np.vstack([left_tip, top_arr, right_tip, bot_arr[::-1]])
    all_pts = np.vstack([boundary, mid_arr])

    idx_l = 0
    idx_t = lambda k: 1 + k
    idx_r = 1 + m
    idx_b = lambda k: (2 + m) + (m - 1 - k)
    idx_m = lambda k: len(boundary) + k

    tris = []
    tris.append((idx_l, idx_t(0), idx_m(0)))
    tris.append((idx_l, idx_m(0), idx_b(0)))
    for k in range(m - 1):
        tris.append((idx_t(k), idx_t(k + 1), idx_m(k + 1)))
        tris.append((idx_t(k), idx_m(k + 1), idx_m(k)))
        tris.append((idx_m(k), idx_m(k + 1), idx_b(k + 1)))
        tris.append((idx_m(k), idx_b(k + 1), idx_b(k)))
    tris.append((idx_t(m - 1), idx_r, idx_m(m - 1)))
    tris.append((idx_m(m - 1), idx_r, idx_b(m - 1)))

    constraints = _add_chain_constraints(len(boundary), m, closed=False)
    return _pack_plan(
        "eyewhite_v2_shadow_bands", all_pts, np.array(tris, dtype=np.int32),
        boundary, len(boundary), constraints,
        extra={"shadow_arc_detected": has_shadow_arc},
    )


def plan_iris_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int], num_spokes: int = 12) -> dict[str, Any]:
    """4. Iris: True painted pupil-center radial wheel (2 concentric rings x 12 spokes)."""
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(4, int(round(max(w, h) * 0.032))))
    alpha = rgba[:, :, 3]
    L = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float64)

    # Locate TRUE painted pupil center inside central 55% of iris
    ys_o, xs_o = np.where(alpha > 120)
    cx_geo = float(xs_o.mean()) if len(xs_o) else w * 0.5
    cy_geo = float(ys_o.mean()) if len(ys_o) else h * 0.5
    rx_geo = max(4.0, 0.5 * (xs_o.max() - xs_o.min())) if len(xs_o) else w * 0.5
    ry_geo = max(4.0, 0.5 * (ys_o.max() - ys_o.min())) if len(ys_o) else h * 0.5

    yy, xx = np.mgrid[0:h, 0:w]
    in_core = (((xx - cx_geo) / (0.55 * rx_geo)) ** 2 + ((yy - cy_geo) / (0.55 * ry_geo)) ** 2) <= 1.0
    in_core &= (alpha > 180)
    if np.any(in_core):
        # Smooth L slightly so specular white highlights inside pupil don't repel center
        L_sm = cv2.GaussianBlur(L, (0, 0), sigmaX=max(2.0, 0.06 * min(w, h)))
        dark_score = np.maximum(0.0, (255.0 - L_sm)) ** 3
        w_core = dark_score * in_core.astype(np.float64)
        if w_core.sum() > 1e-3:
            cx_p = float(np.sum(xx * w_core) / w_core.sum())
            cy_p = float(np.sum(yy * w_core) / w_core.sum())
        else:
            cx_p, cy_p = cx_geo, cy_geo
    else:
        cx_p, cy_p = cx_geo, cy_geo

    # Ray-cast from true pupil center to exact dilated silhouette per spoke angle (100% coverage!)
    cx_g, cy_g = bbox[0] + cx_p, bbox[1] + cy_p
    c_local_x, c_local_y = cx_g - ox, cy_g - oy
    max_r = math.hypot(dil.shape[1], dil.shape[0])

    outer_ring = []
    inner_ring = []
    angles = np.linspace(0.0, 2.0 * math.pi, num_spokes, endpoint=False)
    for ang in angles:
        ca, sa = math.cos(ang), math.sin(ang)
        r_hit = min(rx_geo, ry_geo)
        # Walk outward along ray to find farthest dilated foreground pixel
        for r in np.linspace(max_r, 2.0, int(max_r) + 1):
            px_i = int(round(c_local_x + r * ca))
            py_i = int(round(c_local_y + r * sa))
            if 0 <= py_i < dil.shape[0] and 0 <= px_i < dil.shape[1] and dil[py_i, px_i] > 0:
                r_hit = r + 1.5
                break
        outer_ring.append([cx_g + r_hit * ca, cy_g + r_hit * sa])
        inner_ring.append([cx_g + 0.44 * r_hit * ca, cy_g + 0.44 * r_hit * sa])

    outer_arr = np.array(outer_ring, dtype=np.float64)
    inner_arr = np.array(inner_ring, dtype=np.float64)
    center_arr = np.array([[cx_g, cy_g]], dtype=np.float64)
    # Vertex order: [outer_0..S-1 (boundary), inner_0..S-1, center]
    all_pts = np.vstack([outer_arr, inner_arr, center_arr])

    S = num_spokes
    idx_c = 2 * S
    tris = []
    for k in range(S):
        kn = (k + 1) % S
        # Inner wheel
        tris.append((idx_c, S + k, S + kn))
        # Outer ring quads
        tris.append((S + k, k, kn))
        tris.append((S + k, kn, S + kn))

    constraints = _add_chain_constraints(S, S, closed=True)
    return _pack_plan(
        "iris_v2_pupil_radial", all_pts, np.array(tris, dtype=np.int32),
        outer_arr, S, constraints,
        extra={"pupil_center_psd": [round(cx_g, 1), round(cy_g, 1)]},
    )


def plan_eyebrow_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int], n_segs: int = 10) -> dict[str, Any]:
    """5. Eyebrow: Lightweight 2-rail curved strip (NO middle row!) + explicit sharp tip envelope."""
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(5, int(round(max(w, h) * 0.038))))
    alpha = rgba[:, :, 3]
    ys_o, xs_o = np.where(alpha > 10)
    x0_l, x1_l = int(xs_o.min()), int(xs_o.max())

    x_samples = np.linspace(x0_l, x1_l, n_segs + 1)
    top_rail, bot_rail = [], []
    for xf in x_samples:
        xi = int(np.clip(round(xf), 0, w - 1))
        c0, c1 = max(0, xi - 3), min(w, xi + 4)
        ys_c = np.where(alpha[:, c0:c1].max(axis=1) > 8)[0]
        if len(ys_c) == 0:
            continue
        yt = float(ys_c.min()) - pad_px
        yb = float(ys_c.max()) + pad_px
        gx = float(bbox[0] + xf)
        top_rail.append([gx, bbox[1] + yt])
        bot_rail.append([gx, bbox[1] + yb])

    top_arr = np.array(top_rail, dtype=np.float64)
    bot_arr = np.array(bot_rail, dtype=np.float64)

    # Extend outermost tips strictly past both tapered brow tips along local tangent (100.00% cov!)
    l_mid = 0.5 * (top_arr[0] + bot_arr[0])
    r_mid = 0.5 * (top_arr[-1] + bot_arr[-1])
    t_l = top_arr[0] - top_arr[min(2, len(top_arr) - 1)]
    t_r = top_arr[-1] - top_arr[max(0, len(top_arr) - 3)]
    t_l = t_l / max(1e-6, float(np.linalg.norm(t_l)))
    t_r = t_r / max(1e-6, float(np.linalg.norm(t_r)))
    left_tip = (l_mid + t_l * (pad_px * 1.45))[None, :]
    right_tip = (r_mid + t_r * (pad_px * 1.45))[None, :]

    m = len(top_arr)
    boundary = np.vstack([left_tip, top_arr, right_tip, bot_arr[::-1]])
    idx_l = 0
    idx_t = lambda k: 1 + k
    idx_r = 1 + m
    idx_b = lambda k: (2 + m) + (m - 1 - k)

    tris = [(idx_l, idx_t(0), idx_b(0))]
    for k in range(m - 1):
        tris.append((idx_t(k), idx_t(k + 1), idx_b(k + 1)))
        tris.append((idx_t(k), idx_b(k + 1), idx_b(k)))
    tris.append((idx_t(m - 1), idx_r, idx_b(m - 1)))

    return _pack_plan("eyebrow_v2_2rail_strip", boundary, np.array(tris, dtype=np.int32), boundary, len(boundary), [])


def plan_mouth_lip_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    """6. Mouth Lip: Dual-Density RGB Lip-Line Topology!
    - Detects whether sprite is a Lip-Line + Lip-Skin Flap (mao_pro / hiyori_pro / ariu) or Pure Lip Stroke (Echo v1).
    - For Lip+Skin: places ultra-dense double-row vertex chain (24-28 pts per side) tightly straddling the
      dark painted lip stroke + coarse outer skin boundary (10-14 pts) + CDT edge locks along the lip curve!
    - For Pure Lip Stroke: places 18-segment 3-rail curved ribbon (no 7-col hexagon facets on O/U!).
    """
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(3, int(round(max(w, h) * 0.028))))
    alpha = rgba[:, :, 3]
    feats = extract_rgb_features(rgba)
    valley = feats["valley"]

    # Detect dark OR chromatic painted lip ridge inside sprite (captures soft light-brown lip centers too!)
    ce = feats["color_edge"]
    ridge_score = valley + 0.35 * ce
    r_max = float(ridge_score.max())
    opaque_px = int((alpha > 80).sum())
    lip_bin = ((ridge_score > max(8.0, 0.24 * r_max)) & (alpha > 100)).astype(np.uint8) * 255
    # Bridge tiny low-contrast middle gaps along the horizontal lip stroke before component filtering
    lip_bin = cv2.morphologyEx(lip_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(w * 0.06)) | 1), 3)))
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(lip_bin, connectivity=8)
    lip_mask = np.zeros_like(lip_bin)
    if n_lab > 1:
        areas = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, n_lab)]
        areas.sort(reverse=True)
        best_a = areas[0][0]
        for a_val, lb in areas:
            if a_val >= max(10, 0.20 * best_a):
                lip_mask[labels == lb] = 255

    lip_area_ratio = float((lip_mask > 0).sum()) / max(1, opaque_px)
    ys_lip, xs_lip = np.where(lip_mask > 0)
    is_skin_flap = (len(xs_lip) >= max(12, int(0.30 * w))) and (lip_area_ratio < 0.42) and (h >= 0.22 * w)

    if not is_skin_flap:
        # Pure lip stroke without skin flap -> high-density 18-segment 3-rail ladder!
        return plan_eyelash_v2(rgba, bbox, n_segs=18)

    # Dual-Density Lip-Line + Skin Flap Topology with GUARANTEED continuous sampling (zero center gap!)
    lx0, lx1 = int(xs_lip.min()), int(xs_lip.max())
    n_lip = 24  # 24 continuous stations x 2 rows = 48 dense vertices hugging entire lip line incl. center!
    x_lip_grid = np.linspace(lx0, lx1, n_lip)
    obs_x, obs_y = [], []
    for xf in x_lip_grid:
        xi = int(np.clip(round(xf), 0, w - 1))
        c0, c1 = max(0, xi - 2), min(w, xi + 3)
        sub_v = ridge_score[:, c0:c1] * (lip_mask[:, c0:c1] > 0)
        col_sum = sub_v.sum(axis=1)
        if col_sum.sum() > 1e-3:
            yc = float(np.sum(np.arange(h) * col_sum) / col_sum.sum())
            obs_x.append(float(xf))
            obs_y.append(yc)

    if len(obs_x) < 6:
        return plan_eyelash_v2(rgba, bbox, n_segs=18)

    # Interpolate smoothly across EVERY station on x_lip_grid so soft center strokes NEVER leave a vertex gap!
    y_interp = np.interp(x_lip_grid, np.array(obs_x), np.array(obs_y))
    y_interp = gaussian_filter1d(y_interp, sigma=1.0, mode="nearest")
    lip_c = np.column_stack([bbox[0] + x_lip_grid, bbox[1] + y_interp])

    # Compute smooth normals along painted lip curve
    tang = np.gradient(lip_c, axis=0)
    tnorm = np.maximum(1e-6, np.hypot(tang[:, 0], tang[:, 1]))
    nx = -tang[:, 1] / tnorm
    ny = tang[:, 0] / tnorm
    off = max(2.2, min(6.5, 0.045 * h))

    # Double-row dense ridge straddling BOTH sides of the dark painted lip line!
    row_a = np.column_stack([lip_c[:, 0] - off * nx, lip_c[:, 1] - off * ny])
    row_b = np.column_stack([lip_c[:, 0] + off * nx, lip_c[:, 1] + off * ny])

    # Outer skin flap contour: keep 100% coverage on outer skin fade while staying sparser than lip ridge
    def skin_weight(pts_c: np.ndarray) -> np.ndarray:
        d2 = np.min((pts_c[:, 0:1] - lip_c[None, :, 0]) ** 2 + (pts_c[:, 1:2] - lip_c[None, :, 1]) ** 2, axis=1)
        d = np.sqrt(d2)
        return np.where(d < max(12.0, 0.22 * h), 2.0, 0.85)

    # Use tip-preserving outer envelope + weighted rim so 100.00% of skin fade pixels are covered!
    rim = _resample_closed_weighted(cnt, 30, weight_fn=skin_weight)

    # Clamp row_a / row_b strictly inside dilated envelope so outer rim stays outermost boundary
    def _clamp_in_dil(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        for i in range(len(out)):
            lx, ly = int(round(out[i, 0] - ox)), int(round(out[i, 1] - oy))
            if not (0 <= ly < dil.shape[0] and 0 <= lx < dil.shape[1] and dil[ly, lx] > 0):
                out[i] = lip_c[i]
        return out

    row_a = _clamp_in_dil(row_a)
    row_b = _clamp_in_dil(row_b)

    # Combine [rim, row_a, row_b] with tight min_dist so dense lip ridge keeps all ~44 pts + 30 rim = ~72 pts!
    idx_a0 = len(rim)
    idx_b0 = len(rim) + len(row_a)
    all_pts = np.vstack([rim, row_a, row_b])
    constraints = (
        _add_chain_constraints(0, len(rim), closed=True)
        + _add_chain_constraints(idx_a0, len(row_a), closed=False)
        + _add_chain_constraints(idx_b0, len(row_b), closed=False)
        + [(idx_a0 + i, idx_b0 + i) for i in range(len(row_a))]
    )
    all_pts, constraints = _dedupe_points_and_remap(all_pts, constraints, min_dist=max(1.8, 0.008 * w), protect_prefix=len(rim))
    tris = build_constrained_mesh(all_pts, rim, constraints, strict_poly_clip=True)
    return _pack_plan(
        "mouth_lip_v2_dual_density", all_pts, tris, rim, len(rim), constraints,
        extra={"lip_curve_pts": len(lip_c), "skin_flap_mode": True},
    )


def _trace_vertical_feature_chains(
    valley: np.ndarray,
    inner: np.ndarray,
    bbox: tuple[int, int, int, int],
    min_len_ratio: float = 0.22,
    max_chains: int = 8,
) -> list[np.ndarray]:
    """Extract clean long directional hair-parting chains from RGB dark-line valley map."""
    h, w = valley.shape[:2]
    if float(valley.max()) < 6.0:
        return []
    thr = max(7.0, float(np.percentile(valley[inner > 0], 86)) if np.any(inner > 0) else 10.0)
    bmask = ((valley >= thr) & (inner > 0)).astype(np.uint8) * 255
    # Gently connect tiny breaks along vertical hair flow
    bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5)))
    skel = _thin_binary(bmask)

    # Extract connected skeleton components and trace principal top-to-bottom path of each long seam
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(skel, connectivity=8)
    chains: list[tuple[float, np.ndarray]] = []
    min_h = max(14.0, h * min_len_ratio)

    for lb in range(1, n_lab):
        sh_c = stats[lb, cv2.CC_STAT_HEIGHT]
        if sh_c < min_h:
            continue
        ys, xs = np.where(labels == lb)
        # Group by vertical bins to trace a clean single-valued top-to-bottom ridge curve
        y0_c, y1_c = int(ys.min()), int(ys.max())
        n_bins = max(4, min(7, int(round((y1_c - y0_c) / max(15.0, h * 0.14)))))
        edges = np.linspace(y0_c, y1_c + 1, n_bins + 1)
        poly = []
        for bi in range(n_bins):
            sel = (ys >= edges[bi]) & (ys < edges[bi + 1])
            if np.any(sel):
                poly.append([bbox[0] + float(np.median(xs[sel])), bbox[1] + float(np.mean(ys[sel]))])
        if len(poly) >= 3:
            arr = np.array(poly, dtype=np.float64)
            # Score by vertical span * average valley strength
            score = float(sh_c) * float(valley[ys, xs].mean())
            chains.append((score, arr))

    chains.sort(key=lambda z: -z[0])
    # Suppress chains too close horizontally to an already kept stronger seam
    kept: list[np.ndarray] = []
    min_sep = max(10.0, w * 0.055)
    for _, arr in chains:
        xm = float(arr[:, 0].mean())
        if all(abs(xm - float(k[:, 0].mean())) >= min_sep for k in kept):
            kept.append(arr)
        if len(kept) >= max_chains:
            break
    return kept


def _extract_tip_preserving_contour(cnt: np.ndarray, target_n: int, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Resample closed hair contour while STRICTLY preserving every sharp hair tip & cleft vertex."""
    h = bbox[3] - bbox[1]
    w = bbox[2] - bbox[0]
    # Tight polygon simplification preserves all sharp hair tips with zero rounding
    eps = max(1.8, 0.004 * max(w, h))
    approx = cv2.approxPolyDP(cnt.astype(np.float32), eps, closed=True)[:, 0, :].astype(np.float64)

    # Identify sharp corner/tip peaks (turning angle > 28 deg) -> mandatory keep!
    n = len(approx)
    mandatory = np.zeros(n, dtype=bool)
    for i in range(n):
        p0, p1, p2 = approx[(i - 1) % n], approx[i], approx[(i + 1) % n]
        v1, v2 = p1 - p0, p2 - p1
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1e-3 and n2 > 1e-3:
            cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
            if math.degrees(math.acos(cos_a)) >= 26.0:
                mandatory[i] = True

    # Walk around approx: always emit mandatory tips, subdivide smooth spans (like top crown!) evenly
    perim = float(sum(np.linalg.norm(approx[(i + 1) % n] - approx[i]) for i in range(n)))
    max_seg = min(max(12.0, perim / max(12, target_n)), max(16.0, 0.085 * max(w, h)))
    min_seg = max(5.0, perim / max(24, target_n * 2.2))

    out = [approx[0]]
    for i in range(1, n):
        p = approx[i]
        d = float(np.linalg.norm(p - out[-1]))
        if mandatory[i]:
            if d > max_seg * 1.15:
                steps = int(math.ceil(d / max_seg))
                for s in range(1, steps):
                    out.append(out[-1] + (p - out[-1]) * (s / steps))
            out.append(p)
        elif d >= max_seg:
            steps = int(math.ceil(d / max_seg))
            for s in range(1, steps + 1):
                out.append(out[-1] + (p - out[-1]) * (s / steps))
        elif d >= min_seg and i == n - 1:
            out.append(p)
    # Close-segment subdivision (last vertex -> approx[0]) so the closing edge never stays an overlong flat chord!
    d_close = float(np.linalg.norm(approx[0] - out[-1]))
    if d_close > max_seg * 1.15:
        steps = int(math.ceil(d_close / max_seg))
        p_last = out[-1]
        for s in range(1, steps):
            out.append(p_last + (approx[0] - p_last) * (s / steps))
    return np.array(out, dtype=np.float64)


def plan_front_bangs_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    """7. Front Bangs: Crisp V-notch-preserving hair contour + clean internal RGB parting-seam chains.

    - Uses tight pad without MORPH_CLOSE so V-notches between individual hair tips stay open!
    - Keeps interior parting chains cleanly separated from bottom tips (zero jammed tip slivers!).
    - Clips triangulation strictly to the exact clicked outer rim (100% matching Cubism Auto-Connect!).
    """
    h, w = rgba.shape[:2]
    max_dim = max(w, h)
    # Tight pad + NO morphological closing -> preserves sharp V-notches between adjacent hair locks!
    dil, ox, oy, cnt, pad_px = _build_envelope(
        rgba, bbox, pad_px=max(3, int(round(max_dim * 0.0085))), close_gaps=False
    )
    feats = extract_rgb_features(rgba)

    rim = _extract_tip_preserving_contour(cnt, target_n=48, bbox=bbox)
    chains = _trace_vertical_feature_chains(feats["valley"], feats["inner"], bbox, min_len_ratio=0.16, max_chains=9)

    dist_in = cv2.distanceTransform(dil, cv2.DIST_L2, 5)
    # Strong safety clearance from outer rim so interior chains stop cleanly ABOVE sharp hair tips!
    tip_clearance = max(14.0, 0.045 * max_dim)

    n_cols_min = max(4, min(6, int(round(w / max(1.0, h * 0.25)))))
    xs_existing = [float(c[:, 0].mean()) for c in chains]
    for fx in np.linspace(0.18, 0.82, n_cols_min):
        gx = bbox[0] + fx * w
        if all(abs(gx - xe) > 0.12 * w for xe in xs_existing):
            lx = int(np.clip(round(gx - ox), 0, dil.shape[1] - 1))
            ys_c = np.where(dist_in[:, lx] > tip_clearance)[0]
            if len(ys_c) > 20:
                y0_c, y1_c = ys_c.min() + oy, ys_c.max() + oy
                n_r = 4
                col_pts = np.column_stack([np.full(n_r, gx), np.linspace(y0_c, y1_c, n_r)])
                chains.append(col_pts)
                xs_existing.append(gx)

    pts_list = [rim]
    constraints = _add_chain_constraints(0, len(rim), closed=True)
    cur = len(rim)
    kept_chains = []
    y_top_zone = bbox[1] + 0.38 * h
    for ch in chains:
        valid = []
        for px, py in ch:
            lx, ly = int(round(px - ox)), int(round(py - oy))
            # Apply strong tip_clearance ONLY on bottom tips; allow parting seams to reach close to top crown!
            req_clr = (tip_clearance * 0.35) if (py < y_top_zone) else tip_clearance
            if 0 <= ly < dil.shape[0] and 0 <= lx < dil.shape[1] and dist_in[ly, lx] >= req_clr:
                valid.append([px, py])
        if len(valid) >= 2:
            arr = np.array(valid, dtype=np.float64)
            # Connect top endpoint of parting seam directly to its nearest top-crown rim vertex (eliminates crown V-kink!)
            top_pt = arr[0]
            top_rim_idx = int(np.argmin(np.hypot(rim[:, 0] - top_pt[0], rim[:, 1] - top_pt[1])))
            if top_pt[1] < bbox[1] + 0.42 * h and float(np.hypot(rim[top_rim_idx, 0] - top_pt[0], rim[top_rim_idx, 1] - top_pt[1])) < 0.16 * max_dim:
                constraints.append((top_rim_idx, cur))
            pts_list.append(arr)
            constraints.extend(_add_chain_constraints(cur, len(arr), closed=False))
            cur += len(arr)
            kept_chains.append(arr)

    all_pts = np.vstack(pts_list)
    # Dedupe ONLY interior points against rim/each other, preserving exact rim index order 0..len(rim)-1!
    rim_len = len(rim)
    min_d = max(8.0, 0.032 * max_dim)
    kept_pts = list(rim)
    remap = {i: i for i in range(rim_len)}
    min_d2 = min_d * min_d
    for i in range(rim_len, len(all_pts)):
        p = all_pts[i]
        found = -1
        for j, kp in enumerate(kept_pts):
            dx, dy = p[0] - kp[0], p[1] - kp[1]
            if dx * dx + dy * dy < min_d2:
                found = j
                break
        if found >= 0:
            remap[i] = found
        else:
            remap[i] = len(kept_pts)
            kept_pts.append(p)
    new_pts = np.array(kept_pts, dtype=np.float64)
    new_cons_set = set()
    for a, b in constraints:
        na, nb = remap[a], remap[b]
        if na != nb:
            new_cons_set.add((min(na, nb), max(na, nb)))
    new_cons = sorted(new_cons_set)

    # Strict boundary-polygon clip -> ZERO triangles bridging across transparent hair V-notches!
    tris = build_constrained_mesh(new_pts, rim, new_cons, strict_poly_clip=True)
    return _pack_plan(
        "front_bangs_v2_seam_flow", new_pts, tris, rim, rim_len, new_cons,
        extra={"parting_chains": len(kept_chains)},
    )


def plan_hair_ribbon_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int], n_rows: int | None = None) -> dict[str, Any]:
    """8. Side Hair / Ribbon / Ahoge: Anisotropic longitudinal 3-rail flow ribbon aligned to RGB strand seam."""
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(5, int(round(max(w, h) * 0.018))))
    alpha = rgba[:, :, 3]
    feats = extract_rgb_features(rgba)
    valley = feats["valley"]

    ys_o, xs_o = np.where(alpha > 10)
    y0_l, y1_l = int(ys_o.min()), int(ys_o.max())
    span_y = max(1, y1_l - y0_l)

    widths, mids_x = [], []
    for yi in range(y0_l, y1_l + 1, max(1, span_y // 24)):
        xs_r = np.where(alpha[yi, :] > 12)[0]
        if len(xs_r) >= 2:
            widths.append(float(xs_r.max() - xs_r.min()))
            mids_x.append(0.5 * float(xs_r.min() + xs_r.max()))
    med_w = float(np.median(widths)) if widths else float(w)
    # Adaptive row count: curved or tall strands get 16-20 longitudinal rows (still ~55-70 pts vs GT 84!)
    bend_span = (max(mids_x) - min(mids_x)) if len(mids_x) >= 3 else 0.0
    if n_rows is None:
        n_rows = 20 if (bend_span > 0.14 * span_y or span_y > 800) else 14
    use_3rail = (med_w >= 0.080 * span_y)

    y_samples = np.linspace(y0_l, y1_l, n_rows + 1)
    left_rail, mid_rail, right_rail = [], [], []
    for yf in y_samples:
        yi = int(np.clip(round(yf), 0, h - 1))
        r0, r1 = max(0, yi - 4), min(h, yi + 5)
        xs_r = np.where(alpha[r0:r1, :].max(axis=0) > 8)[0]
        if len(xs_r) == 0:
            continue
        xl = float(xs_r.min()) - pad_px
        xr = float(xs_r.max()) + pad_px
        xm = 0.5 * (xl + xr)
        # Snap center rail gently toward strongest internal dark hair parting seam if inside middle 50%!
        x_lo_i = int(max(0, round(xl + 0.25 * (xr - xl))))
        x_hi_i = int(min(w, round(xr - 0.25 * (xr - xl))))
        if x_hi_i > x_lo_i + 2:
            sub_v = valley[r0:r1, x_lo_i:x_hi_i].mean(axis=0)
            if float(sub_v.max()) > 7.5:
                xm = float(x_lo_i + int(np.argmax(sub_v)))
        gy = float(bbox[1] + yf)
        left_rail.append([bbox[0] + xl, gy])
        mid_rail.append([bbox[0] + xm, gy])
        right_rail.append([bbox[0] + xr, gy])

    l_arr = np.array(left_rail, dtype=np.float64)
    m_arr = np.array(mid_rail, dtype=np.float64)
    r_arr = np.array(right_rail, dtype=np.float64)

    if len(l_arr) >= 5:
        m_arr[:, 0] = gaussian_filter1d(m_arr[:, 0], sigma=1.1, mode="nearest")
        # Outward-only smoothing guarantees ZERO convex chord clipping -> 100.00% coverage!
        l_arr[:, 0] = np.minimum(l_arr[:, 0], gaussian_filter1d(l_arr[:, 0], sigma=0.8, mode="nearest"))
        r_arr[:, 0] = np.maximum(r_arr[:, 0], gaussian_filter1d(r_arr[:, 0], sigma=0.8, mode="nearest"))
        m_arr[:, 0] = np.clip(m_arr[:, 0], l_arr[:, 0] + 0.18 * (r_arr[:, 0] - l_arr[:, 0]), r_arr[:, 0] - 0.18 * (r_arr[:, 0] - l_arr[:, 0]))

    top_cap = np.array([[m_arr[0, 0], bbox[1] + y0_l - pad_px * 1.35]])
    bot_cap = np.array([[m_arr[-1, 0], bbox[1] + y1_l + pad_px * 1.45]])

    k_m = len(l_arr)
    boundary = np.vstack([top_cap, r_arr, bot_cap, l_arr[::-1]])
    idx_top = 0
    idx_r = lambda k: 1 + k
    idx_bot = 1 + k_m
    idx_l = lambda k: (2 + k_m) + (k_m - 1 - k)

    tris = []
    if use_3rail:
        all_pts = np.vstack([boundary, m_arr])
        idx_c = lambda k: len(boundary) + k
        tris.append((idx_top, idx_r(0), idx_c(0)))
        tris.append((idx_top, idx_c(0), idx_l(0)))
        for k in range(k_m - 1):
            tris.append((idx_l(k), idx_c(k), idx_c(k + 1)))
            tris.append((idx_l(k), idx_c(k + 1), idx_l(k + 1)))
            tris.append((idx_c(k), idx_r(k), idx_r(k + 1)))
            tris.append((idx_c(k), idx_r(k + 1), idx_c(k + 1)))
        tris.append((idx_l(k_m - 1), idx_c(k_m - 1), idx_bot))
        tris.append((idx_c(k_m - 1), idx_r(k_m - 1), idx_bot))
        constraints = _add_chain_constraints(len(boundary), k_m, closed=False)
    else:
        all_pts = boundary
        tris.append((idx_top, idx_r(0), idx_l(0)))
        for k in range(k_m - 1):
            tris.append((idx_l(k), idx_r(k), idx_r(k + 1)))
            tris.append((idx_l(k), idx_r(k + 1), idx_l(k + 1)))
        tris.append((idx_l(k_m - 1), idx_r(k_m - 1), idx_bot))
        constraints = []

    return _pack_plan("hair_ribbon_v2_longitudinal", all_pts, np.array(tris, dtype=np.int32), boundary, len(boundary), constraints)


def plan_back_hair_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int], n_cols: int = 8, n_rows: int = 8) -> dict[str, Any]:
    """9. Back Hair: Vertical flow-column grid + internal RGB color-band seam + bottom wavy tip lock."""
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(5, int(round(max(w, h) * 0.014))))
    feats = extract_rgb_features(rgba)

    rim = _extract_tip_preserving_contour(cnt, target_n=46, bbox=bbox)
    dist_in = cv2.distanceTransform(dil, cv2.DIST_L2, 5)
    min_margin = max(10.0, 0.03 * max(w, h))

    # Build clean longitudinal flow columns (n_cols-2 interior vertical columns x n_rows)
    pts_list = [rim]
    constraints = _add_chain_constraints(0, len(rim), closed=True)
    cur = len(rim)

    y_min_d, y_max_d = float(cnt[:, 1].min()), float(cnt[:, 1].max())
    # Row-wise left/right bounds for proportional flow columns
    y_stations = np.linspace(y_min_d + 0.09 * (y_max_d - y_min_d), y_max_d - 0.08 * (y_max_d - y_min_d), n_rows)
    col_fracs = np.linspace(0.14, 0.86, max(4, n_cols - 2))

    # Precompute flow column curves so each column bends smoothly with the hair silhouette!
    col_chains: list[list[list[float]]] = [[] for _ in range(len(col_fracs))]
    for gy in y_stations:
        ly = int(np.clip(round(gy - oy), 0, dil.shape[0] - 1))
        xs_r = np.where(dil[ly, :] > 0)[0]
        if len(xs_r) < 10:
            continue
        xl_g, xr_g = float(xs_r.min() + ox), float(xs_r.max() + ox)
        for ci_k, fr in enumerate(col_fracs):
            gx = xl_g + fr * (xr_g - xl_g)
            lx = int(np.clip(round(gx - ox), 0, dil.shape[1] - 1))
            if dist_in[ly, lx] > min_margin:
                col_chains[ci_k].append([gx, gy])

    for ch in col_chains:
        if len(ch) >= 2:
            arr = np.array(ch, dtype=np.float64)
            pts_list.append(arr)
            constraints.extend(_add_chain_constraints(cur, len(arr), closed=False))
            cur += len(arr)

    # Also detect strong internal color-band arc (like mao_pro's orange->blue arch!) from LAB color_edge
    ce = feats["color_edge"]
    if float(ce.max()) > 26.0:
        band_pts = []
        for fx in np.linspace(0.18, 0.82, 7):
            xi = int(np.clip(round(fx * w), 0, w - 1))
            col_ce = ce[int(0.15 * h) : int(0.80 * h), xi]
            if len(col_ce) and float(col_ce.max()) > 28.0:
                yi = int(0.15 * h) + int(np.argmax(col_ce))
                gx, gy = bbox[0] + float(xi), bbox[1] + float(yi)
                lx, ly = int(round(gx - ox)), int(round(gy - oy))
                if 0 <= ly < dil.shape[0] and 0 <= lx < dil.shape[1] and dist_in[ly, lx] > min_margin:
                    band_pts.append([gx, gy])
        if len(band_pts) >= 4:
            arr = np.array(band_pts, dtype=np.float64)
            arr[:, 1] = gaussian_filter1d(arr[:, 1], sigma=1.0, mode="nearest")
            pts_list.append(arr)
            constraints.extend(_add_chain_constraints(cur, len(arr), closed=False))

    all_pts = np.vstack(pts_list)
    all_pts, constraints = _dedupe_points_and_remap(all_pts, constraints, min_dist=max(8.0, 0.035 * max(w, h)), protect_prefix=len(rim))
    tris = build_constrained_mesh(all_pts, rim, constraints, strict_poly_clip=True)
    return _pack_plan("back_hair_v2_flow_grid", all_pts, tris, rim, len(rim), constraints)


def plan_body_cloth_v2(rgba: np.ndarray, bbox: tuple[int, int, int, int], n_cols: int = 5, n_rows: int = 6) -> dict[str, Any]:
    """10. Neck / Torso / Skirt: Center-symmetric structured column grid aligned to symmetry spine."""
    h, w = rgba.shape[:2]
    dil, ox, oy, cnt, pad_px = _build_envelope(rgba, bbox, pad_px=max(5, int(round(max(w, h) * 0.016))))
    rim = _extract_tip_preserving_contour(cnt, target_n=max(20, 2 * (n_cols + n_rows)), bbox=bbox)
    dist_in = cv2.distanceTransform(dil, cv2.DIST_L2, 5)
    min_margin = max(8.0, 0.03 * max(w, h))

    x_mid = 0.5 * (bbox[0] + bbox[2])
    y0, y1 = float(cnt[:, 1].min()), float(cnt[:, 1].max())
    y_st = np.linspace(y0 + 0.12 * (y1 - y0), y1 - 0.12 * (y1 - y0), n_rows)

    pts_list = [rim]
    constraints = _add_chain_constraints(0, len(rim), closed=True)
    cur = len(rim)

    # Center symmetry axis + symmetric left/right column offsets
    offsets = [0.0]
    for k in range(1, (n_cols // 2) + 1):
        f = 0.36 * (k / max(1, n_cols // 2))
        offsets.extend([-f * w, f * w])

    for dx in offsets:
        col = []
        gx = x_mid + dx
        lx = int(np.clip(round(gx - ox), 0, dil.shape[1] - 1))
        for gy in y_st:
            ly = int(np.clip(round(gy - oy), 0, dil.shape[0] - 1))
            if dist_in[ly, lx] > min_margin:
                col.append([gx, gy])
        if len(col) >= 2:
            arr = np.array(col, dtype=np.float64)
            pts_list.append(arr)
            constraints.extend(_add_chain_constraints(cur, len(arr), closed=False))
            cur += len(arr)

    all_pts = np.vstack(pts_list)
    all_pts, constraints = _dedupe_points_and_remap(all_pts, constraints, min_dist=max(8.0, 0.035 * min(w, h)))
    tris = build_constrained_mesh(all_pts, cnt, constraints, dil, ox, oy, keep_all_hull=False)
    return _pack_plan("body_cloth_v2_symmetric", all_pts, tris, cnt, min(len(rim), len(all_pts)), constraints)


def plan_for_category_v2(cat: str, rgba: np.ndarray, bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    """Scale-invariant router to the 10 specialized v2 topology generators."""
    c = cat.lower()
    if "face" in c:
        return plan_face_v2(rgba, bbox)
    if "eyelash" in c or "eyelid" in c:
        return plan_eyelash_v2(rgba, bbox)
    if "eyewhite" in c or "sclera" in c:
        return plan_eyewhite_v2(rgba, bbox)
    if "iris" in c:
        return plan_iris_v2(rgba, bbox)
    if "eyebrow" in c or "brow" in c:
        return plan_eyebrow_v2(rgba, bbox)
    if "mouth_lip" in c or ("mouth" in c and "inside" not in c):
        return plan_mouth_lip_v2(rgba, bbox)
    if "front_bangs" in c or "bangs" in c:
        return plan_front_bangs_v2(rgba, bbox)
    if "side_hair" in c or "ribbon" in c or "ahoge" in c:
        return plan_hair_ribbon_v2(rgba, bbox)
    if "back_hair" in c:
        return plan_back_hair_v2(rgba, bbox)
    return plan_body_cloth_v2(rgba, bbox)
