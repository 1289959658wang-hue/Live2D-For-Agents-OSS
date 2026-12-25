"""Character-asset-free unit & integration tests for `l2a_math` and `l2a_author`.

Builds a 100% procedural geometric multi-layer `.l2a` puppet in temporary storage
to verify adaptive meshing, pendulum ODE stability, atlas packing, binary serialization,
and `inspect_bundle` validation without requiring any proprietary character PSD.
"""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "authoring"))

from l2a_author.atlas_packer import pack_premultiplied_atlases  # noqa: E402
from l2a_author.compiler import _pack_deformers_bin, _pack_meshes_bin, inspect_bundle  # noqa: E402
from l2a_author.engine_bridge import bws, mt2, p3g  # noqa: E402


def build_synthetic_l2a_bundle(out_l2a: Path) -> Path:
    """Create a valid procedural geometric 3-layer `.l2a` bundle (base oval + clipped blush + clipped multiply shadow)."""
    W, H = 512, 512

    def make_disk_pm_rgba(w: int, h: int, color_rgb: tuple[int, int, int]) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.5, h * 0.5
        rx, ry = w * 0.42, h * 0.42
        dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        alpha = np.clip((1.0 - dist) * 12.0, 0.0, 1.0)
        pm = np.zeros((h, w, 4), dtype=np.uint8)
        for c in range(3):
            pm[:, :, c] = np.round(color_rgb[c] * alpha).astype(np.uint8)
        pm[:, :, 3] = np.round(255.0 * alpha).astype(np.uint8)
        return pm

    def quad_mesh(x0: float, y0: float, w: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        uv_local = np.array([[0, 0], [w, 0], [w, h], [0, h], [w * 0.5, h * 0.5]], dtype=np.float32)
        pts_rest = uv_local + np.array([x0, y0], dtype=np.float32)
        tris = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
        return pts_rest, uv_local, tris

    pm_base = make_disk_pm_rgba(180, 200, (245, 224, 210))
    pm_clip = make_disk_pm_rgba(70, 44, (255, 150, 165))
    pm_mul = make_disk_pm_rgba(160, 70, (195, 185, 210))

    p0, u0, t0 = quad_mesh(166, 150, 180, 200)
    p1, u1, t1 = quad_mesh(185, 255, 70, 44)
    p2, u2, t2 = quad_mesh(176, 155, 160, 70)

    layers = [
        SimpleNamespace(
            index=0, name="synthetic_base", visible=True, clipping=False, blend_mode="normal",
            opacity=1.0, bbox=(166, 150, 346, 350), role3="face", phys4=None,
            pm_rgba=pm_base, pts_rest=p0, uv_local=u0, tris=t0,
        ),
        SimpleNamespace(
            index=1, name="synthetic_blush", visible=True, clipping=True, blend_mode="normal",
            opacity=0.85, bbox=(185, 255, 255, 299), role3="face", phys4=None,
            pm_rgba=pm_clip, pts_rest=p1, uv_local=u1, tris=t1,
        ),
        SimpleNamespace(
            index=2, name="synthetic_shadow_mul", visible=True, clipping=True, blend_mode="multiply",
            opacity=0.75, bbox=(176, 155, 336, 225), role3="face", phys4=None,
            pm_rgba=pm_mul, pts_rest=p2, uv_local=u2, tris=t2,
        ),
    ]

    tex_items = [(L.index, L.pm_rgba) for L in layers]
    atlases, slots = pack_premultiplied_atlases(tex_items, atlas_size=512, pad=10)
    meshes_bytes, layer_entries = _pack_meshes_bin(layers, slots, atlases, atlas_pad=10)

    # Build a minimal identity 3x3 Bezier grid for `face_core` in deformers.bin
    gy, gx = 3, 3
    ys = np.linspace(0.0, 1.0, gy, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, gx, dtype=np.float32)
    grid_xy = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)  # (9, 2)
    key_names = ["C", "L", "R", "U", "D", "UL", "UR", "DL", "DR"]
    arena_chunks = []
    keyform_offsets = {}
    cursor = 0
    for kn in key_names:
        g = grid_xy.copy()
        if "L" in kn:
            g[:, 0] -= 0.06
        if "R" in kn:
            g[:, 0] += 0.06
        if "U" in kn:
            g[:, 1] -= 0.05
        if "D" in kn:
            g[:, 1] += 0.05
        keyform_offsets[kn] = cursor
        flat = g.ravel()
        arena_chunks.append(flat)
        cursor += int(flat.size)

    def_bytes = _pack_deformers_bin(np.concatenate(arena_chunks))
    for le in layer_entries:
        le["deformer_group"] = "face_core"

    params = [
        {"id": "ParamAngleX", "min": -30.0, "default": 0.0, "max": 30.0, "group": "Head"},
        {"id": "ParamAngleY", "min": -30.0, "default": 0.0, "max": 30.0, "group": "Head"},
        {"id": "ParamAngleZ", "min": -30.0, "default": 0.0, "max": 30.0, "group": "Head"},
        {"id": "ParamBodyAngleX", "min": -10.0, "default": 0.0, "max": 10.0, "group": "Body"},
        {"id": "ParamBodyAngleY", "min": -10.0, "default": 0.0, "max": 10.0, "group": "Body"},
        {"id": "ParamBodyAngleZ", "min": -10.0, "default": 0.0, "max": 10.0, "group": "Body"},
        {"id": "ParamBreath", "min": 0.0, "default": 0.0, "max": 1.0, "group": "Body"},
        {"id": "ParamEyeLOpen", "min": 0.0, "default": 1.0, "max": 1.0, "group": "Eyes"},
        {"id": "ParamEyeROpen", "min": 0.0, "default": 1.0, "max": 1.0, "group": "Eyes"},
        {"id": "ParamEyeLSmile", "min": 0.0, "default": 0.0, "max": 1.0, "group": "Eyes"},
        {"id": "ParamEyeRSmile", "min": 0.0, "default": 0.0, "max": 1.0, "group": "Eyes"},
        {"id": "ParamMouthOpenY", "min": 0.0, "default": 0.0, "max": 1.0, "group": "Mouth"},
        {"id": "ParamMouthForm", "min": -1.0, "default": 0.0, "max": 1.0, "group": "Mouth"},
        {"id": "ParamVowelA", "min": 0.0, "default": 0.0, "max": 1.0, "group": "Mouth"},
    ]

    rig_json = {
        "version": "1.0.0",
        "parameters": params,
        "stage2_morphs": {"eyes": {}, "brows": [], "mouth": []},
        "stage3_bezier": {
            "roi_sq": [64, 64, 448, 448],
            "crown_stitch": {
                "parent_group": "face_core",
                "child_groups": [],
                "lock_y_norm": 0.16,
                "span_norm": 0.22,
            },
            "groups": {
                "face_core": {
                    "gy": gy,
                    "gx": gx,
                    "domain": [0.0, 0.0, 1.0, 1.0],
                    "keyform_offsets": keyform_offsets,
                }
            },
        },
        "stage3_head_body": {
            "frame": {
                "fcx": 256.0, "fcy": 250.0, "FW": 180.0, "FH": 200.0,
                "face_top": 150.0, "chin_y": 350.0, "eye_y": 250.0,
                "neck_top": 340.0, "neck_bot": 400.0, "torso_w": 220.0,
                "torso_top": 380.0, "torso_bot": 490.0, "body_bot": 500.0, "lower_body_top": 460.0,
            },
            "spec": {
                "head_z_deg": 13.0,
                "head_z_pivot_y_rel_chin": -0.035,
                "hair_front_z_tip_lag": 0.16,
                "hair_back_z_tip_lag": 0.26,
                "neck_z_top_factor": 0.55,
                "body_x_head_dx": 0.18,
                "body_x_torso_base": 0.02,
                "body_x_torso_bulge": 0.14,
                "body_x_arm_near": 0.16,
                "body_x_arm_far": 0.11,
                "body_x_lower_dx": 0.04,
                "body_y_up_dy": 0.08,
                "body_y_dn_dy": -0.08,
                "body_z_deg": 5.5,
                "body_z_pivot_y_rel_chin": -1.2,
                "body_z_hip_counter": 0.22,
                "breath_head_dy": 0.018,
                "breath_torso_expand": 0.016,
                "breath_arm_out_dx": 0.014,
            },
        },
        "stage4_physics": {
            "fw": 180.0, "x_axis": 256.0, "bindings": [], "cursor_rider": None, "rigid_riders": [],
        },
    }

    physics_doc = p3g.generate_default_vtuber_physics3(
        ["hair_front", "hair_side", "hair_back", "ahoge"], two_stage_hair=True, fps=60
    )
    expressions_doc = {
        "happy": {"fade_ms": 150, "params": {"ParamEyeRSmile": 1.0, "ParamEyeLSmile": 1.0, "ParamMouthForm": 1.0}},
    }
    motions_doc = {
        "idle_default": {
            "breath_hz": 0.28, "blink_interval_sec": [2.8, 5.6], "blink_duration_sec": 0.14,
            "head_sway_x_deg": 4.5, "head_sway_y_deg": 2.8, "head_sway_z_deg": 3.0, "body_sway_z_deg": 1.8,
        }
    }
    manifest = {
        "format": "l2a",
        "version": "1.0.0",
        "model_id": "synthetic_geometric_puppet",
        "canvas": {"width": W, "height": H, "work_scale": 1.0, "roi_sq": [64, 64, 448, 448]},
        "atlases": [{"index": 0, "path": "textures/atlas_0.png", "width": 512, "height": 512, "premultiplied": True}],
        "layers": layer_entries,
    }

    from PIL import Image
    import io
    png_buf = io.BytesIO()
    Image.fromarray(atlases[0], mode="RGBA").save(png_buf, format="PNG")

    out_l2a.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_l2a, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("rig.json", json.dumps(rig_json, indent=2))
        zf.writestr("physics.json", json.dumps(physics_doc, indent=2))
        zf.writestr("expressions.json", json.dumps(expressions_doc, indent=2))
        zf.writestr("motions.json", json.dumps(motions_doc, indent=2))
        zf.writestr("meshes.bin", meshes_bytes)
        zf.writestr("deformers.bin", def_bytes)
        zf.writestr("textures/atlas_0.png", png_buf.getvalue())
    return out_l2a


def test_bundled_math_and_synthetic_bundle() -> None:
    # 1. Verify bundled physics3_gen ODE stability
    pdoc = p3g.generate_default_vtuber_physics3(
        ["hair_front", "hair_side", "hair_back", "ahoge", "braid_l", "robe", "skirt"],
        two_stage_hair=True,
        fps=60,
    )
    ode = p3g.validate_physics3_stability(pdoc, fps=60, duration_sec=4.0)
    assert ode["ok"] and ode["nan_count"] == 0, f"Pendulum ODE failed: {ode}"

    # 2. Verify bundled Stage 1 adaptive ArtMesh generator on a procedural disk with internal stroke
    rgba = np.zeros((160, 160, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:160, 0:160]
    mask = ((xx - 80) ** 2 + (yy - 80) ** 2) <= 56 ** 2
    rgba[mask] = [235, 240, 250, 255]
    rgba[40:120, 78:82] = [40, 45, 65, 255]  # internal vertical stroke ridge
    plan = mt2.plan_for_category_v2("front_bangs", rgba, (0, 0, 160, 160))
    assert len(plan["points"]) >= 16 and len(plan["triangles"]) >= 16

    # 3. Verify bundled Bernstein-Bezier partition of unity
    bx, _ = bws._bernstein_1d_and_deriv(np.linspace(0.0, 1.0, 11), 5)
    assert np.allclose(bx.sum(axis=1), 1.0, atol=1e-6)

    # 4. Build & validate synthetic character-free .l2a bundle
    with tempfile.TemporaryDirectory() as td:
        bundle = build_synthetic_l2a_bundle(Path(td) / "synthetic.l2a")
        rep = inspect_bundle(str(bundle))
        assert rep["status"] == "VALID", rep
        assert rep["layers"] == 3
        assert rep["total_verts"] == 15
        assert rep["total_tris"] == 12
        print("[PASS] Bundled l2a_math + synthetic .l2a compiler validation:", json.dumps(rep, indent=2))


if __name__ == "__main__":
    test_bundled_math_and_synthetic_bundle()
