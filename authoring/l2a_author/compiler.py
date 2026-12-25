"""Compiler: `project.l2a.json` -> portable `.l2a` ZIP runtime bundle + integrity verification."""
from __future__ import annotations

import io
import json
import os
import struct
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from psd_tools.constants import BlendMode

from l2a_author.atlas_packer import pack_premultiplied_atlases
from l2a_author.engine_bridge import bws, p3g, rr2
from l2a_author.morph_baker import bake_rig_data


def _blend_mode_str(bm: Any) -> str:
    if bm == BlendMode.MULTIPLY:
        return "multiply"
    if bm in (BlendMode.LINEAR_DODGE, BlendMode.SCREEN):
        return "add"
    return "normal"


def _pack_meshes_bin(
    layers: List[rr2.RigLayer],
    slots: Dict[int, Any],
    atlases: List[np.ndarray],
    atlas_pad: int = 10,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    rest_xy_list: List[np.ndarray] = []
    atlas_uv_list: List[np.ndarray] = []
    indices_list: List[np.ndarray] = []
    layer_entries: List[Dict[str, Any]] = []

    v_off = 0
    i_off = 0
    last_non_clip_idx = -1

    for L in layers:
        if L.clipping:
            clip_parent = last_non_clip_idx
        else:
            clip_parent = -1
            if L.visible:
                last_non_clip_idx = L.index

        slot = slots.get(L.index)
        if slot is not None:
            atlas_h, atlas_w = atlases[slot.atlas_index].shape[:2]
            # Clamp local pixel UVs safely inside this layer's own transparent padding gutter (ZERO neighbor bleed!)
            margin = float(max(atlas_pad - 1, 1))
            ux_px = np.clip(L.uv_local[:, 0], -margin, float(slot.w) + margin)
            uy_px = np.clip(L.uv_local[:, 1], -margin, float(slot.h) + margin)
            u = (slot.x + ux_px) / float(atlas_w)
            v = (slot.y + uy_px) / float(atlas_h)
            uv = np.column_stack([u, v]).astype(np.float32)
            atlas_idx = int(slot.atlas_index)
        else:
            uv = np.zeros((len(L.pts_rest), 2), dtype=np.float32)
            atlas_idx = -1

        pts_f32 = np.ascontiguousarray(L.pts_rest, dtype=np.float32)
        idx_u32 = np.ascontiguousarray(L.tris.ravel(), dtype=np.uint32)

        rest_xy_list.append(pts_f32)
        atlas_uv_list.append(uv)
        indices_list.append(idx_u32)

        layer_entries.append({
            "index": int(L.index),
            "name": L.name,
            "visible": bool(L.visible),
            "clipping": bool(L.clipping),
            "clip_parent": int(clip_parent),
            "blend_mode": _blend_mode_str(L.blend_mode),
            "opacity": round(float(L.opacity), 5),
            "atlas_index": atlas_idx,
            "bbox": [int(x) for x in L.bbox],
            "role3": L.role3,
            "deformer_group": bws.get_deformer_group(L.name),
            "phys_role": L.phys4,
            "vertex_offset": int(v_off),
            "vertex_count": int(len(pts_f32)),
            "index_offset": int(i_off),
            "index_count": int(len(idx_u32)),
        })
        v_off += len(pts_f32)
        i_off += len(idx_u32)

    rest_xy = np.concatenate(rest_xy_list, axis=0) if rest_xy_list else np.zeros((0, 2), dtype=np.float32)
    atlas_uv = np.concatenate(atlas_uv_list, axis=0) if atlas_uv_list else np.zeros((0, 2), dtype=np.float32)
    indices = np.concatenate(indices_list, axis=0) if indices_list else np.zeros((0,), dtype=np.uint32)

    buf = io.BytesIO()
    buf.write(struct.pack("<4sIII", b"L2AM", 1, int(v_off), int(i_off)))
    buf.write(np.ascontiguousarray(rest_xy, dtype="<f4").tobytes())
    buf.write(np.ascontiguousarray(atlas_uv, dtype="<f4").tobytes())
    buf.write(np.ascontiguousarray(indices, dtype="<u4").tobytes())
    return buf.getvalue(), layer_entries


def _pack_deformers_bin(payload: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(payload, dtype="<f4").ravel()
    header = struct.pack("<4sII", b"L2AD", 1, int(arr.size))
    return header + arr.tobytes()


def compile_project(project_path: str, out_l2a: str) -> Dict[str, Any]:
    """Compile declarative `project.l2a.json` -> standalone `.l2a` ZIP bundle + JSON report."""
    t0 = time.time()
    proj_file = Path(project_path).resolve()
    proj = json.loads(proj_file.read_text(encoding="utf-8"))

    psd_path = proj["source_psd"]
    npz_path = proj["bezier_npz"]
    work_scale = float(proj.get("work_scale", rr2.WORK_SCALE))
    atlas_size = int(proj.get("atlas_size", 4096))
    atlas_pad = max(10, int(proj.get("atlas_pad", 10)))

    # 1. Build Stage 1 ArtMeshes
    layers, W, H = rr2.load_and_build_stage1(psd_path, work_scale=work_scale)

    # Apply any declarative Agent layer overrides (visibility, opacity, blend_mode)
    overrides = proj.get("layer_overrides", {})
    for L in layers:
        if L.name in overrides:
            ov = overrides[L.name]
            if "visible" in ov:
                L.visible = bool(ov["visible"])
            if "opacity" in ov:
                L.opacity = float(ov["opacity"])

    # 2. Pack premultiplied RGBA sprite atlas(es)
    tex_items = [(L.index, L.pm_rgba) for L in layers if L.visible]
    atlases, slots = pack_premultiplied_atlases(tex_items, atlas_size=atlas_size, pad=atlas_pad)

    # 3. Pack meshes.bin + manifest layer stack
    meshes_bytes, layer_entries = _pack_meshes_bin(layers, slots, atlases, atlas_pad=atlas_pad)

    # 4. Bake Stage 2 morphs, Stage 3 C^inf Bezier grids, Stage 4 physics bindings
    rig_json, def_payload = bake_rig_data(
        layers,
        W,
        H,
        npz_path,
        hair_physics_gain=float(proj.get("hair_physics_gain", 1.0)),
        hair_front_gain=(float(proj["hair_front_gain"]) if "hair_front_gain" in proj else None),
    )
    deformers_bytes = _pack_deformers_bin(def_payload)

    # 5. Load or generate physics.json (ODE-verified!)
    phys_path = proj.get("physics_json")
    if phys_path and os.path.exists(phys_path):
        physics_doc = json.loads(Path(phys_path).read_text(encoding="utf-8"))
    else:
        parts = proj.get(
            "physics_parts",
            ["hair_front", "hair_side", "hair_back", "ahoge", "braid_l", "robe", "skirt", "accessory_pendant", "eye_jiggle"],
        )
        physics_doc = p3g.generate_default_vtuber_physics3(parts, two_stage_hair=True, fps=60)
    ode_rep = p3g.validate_physics3_stability(physics_doc, fps=60, duration_sec=4.0)
    assert ode_rep["ok"] and ode_rep["nan_count"] == 0, f"Physics ODE check failed: {ode_rep}"

    # 6. Expressions & procedural idle motions
    expressions_doc = proj.get("expressions", {
        "happy": {"fade_ms": 180, "params": {"ParamEyeRSmile": 1.0, "ParamEyeLSmile": 1.0, "ParamMouthForm": 1.0, "ParamMouthOpenY": 0.45}},
        "smile_closed": {"fade_ms": 150, "params": {"ParamEyeROpen": 0.0, "ParamEyeLOpen": 0.0, "ParamEyeRSmile": 1.0, "ParamEyeLSmile": 1.0, "ParamMouthForm": 0.85}},
        "surprised": {"fade_ms": 120, "params": {"ParamBrowY": 0.85, "ParamEyeBallForm": -0.75, "ParamMouthOpenY": 0.85, "ParamMouthForm": -0.2}},
        "sleepy": {"fade_ms": 300, "params": {"ParamEyeROpen": 0.45, "ParamEyeLOpen": 0.45, "ParamBrowY": -0.35}},
        "wink_r": {"fade_ms": 140, "params": {"ParamEyeROpen": 0.0, "ParamEyeRSmile": 1.0, "ParamMouthForm": 0.6}},
    })
    motions_doc = proj.get("motions", {
        "idle_default": {
            "breath_hz": 0.28,
            "blink_interval_sec": [2.8, 5.6],
            "blink_duration_sec": 0.14,
            "head_sway_x_deg": 4.5,
            "head_sway_y_deg": 2.8,
            "head_sway_z_deg": 3.0,
            "body_sway_z_deg": 1.8,
        }
    })

    # 7. Assemble manifest.json & write portable .l2a ZIP bundle
    atlas_meta = []
    for ai, a_img in enumerate(atlases):
        atlas_meta.append({
            "index": ai,
            "path": f"textures/atlas_{ai}.png",
            "width": int(a_img.shape[1]),
            "height": int(a_img.shape[0]),
            "premultiplied": True,
        })

    manifest = {
        "format": "l2a",
        "version": "1.0.0",
        "model_id": proj.get("model_id", Path(out_l2a).stem),
        "canvas": {
            "width": int(W),
            "height": int(H),
            "work_scale": work_scale,
            "roi_sq": rig_json["stage3_bezier"]["roi_sq"],
        },
        "atlases": atlas_meta,
        "layers": layer_entries,
    }

    out_path = Path(out_l2a).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        zf.writestr("rig.json", json.dumps(rig_json, ensure_ascii=False, indent=2))
        zf.writestr("physics.json", json.dumps(physics_doc, ensure_ascii=False, indent=2))
        zf.writestr("expressions.json", json.dumps(expressions_doc, ensure_ascii=False, indent=2))
        zf.writestr("motions.json", json.dumps(motions_doc, ensure_ascii=False, indent=2))
        zf.writestr("meshes.bin", meshes_bytes)
        zf.writestr("deformers.bin", deformers_bytes)
        for ai, a_img in enumerate(atlases):
            png_buf = io.BytesIO()
            Image.fromarray(a_img, mode="RGBA").save(png_buf, format="PNG", compress_level=6)
            zf.writestr(f"textures/atlas_{ai}.png", png_buf.getvalue(), compress_type=zipfile.ZIP_STORED)

    est_vram_mb = sum(a.shape[0] * a.shape[1] * 4 for a in atlases) / (1024.0 * 1024.0)
    report = {
        "status": "OK",
        "bundle_path": str(out_path),
        "bundle_size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
        "layer_count": len(layers),
        "visible_layers": sum(1 for L in layers if L.visible),
        "total_verts": sum(len(L.pts_rest) for L in layers),
        "total_tris": sum(len(L.tris) for L in layers),
        "min_alpha_cov_pct": round(min(L.alpha_cov for L in layers) * 100.0, 2),
        "atlases": atlas_meta,
        "estimated_atlas_vram_mb": round(est_vram_mb, 2),
        "meshes_bin_kb": round(len(meshes_bytes) / 1024.0, 1),
        "deformers_bin_kb": round(len(deformers_bytes) / 1024.0, 1),
        "physics_ode_ok": ode_rep["ok"],
        "physics_outputs": ode_rep["n_outputs"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return report


def inspect_bundle(l2a_path: str) -> Dict[str, Any]:
    """Read & structurally verify any `.l2a` ZIP bundle (binary headers, slice bounds, UV range)."""
    with zipfile.ZipFile(l2a_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        rig = json.loads(zf.read("rig.json"))
        physics = json.loads(zf.read("physics.json"))
        mb = zf.read("meshes.bin")
        db = zf.read("deformers.bin")

        m_magic, m_ver, n_verts, n_idx = struct.unpack_from("<4sIII", mb, 0)
        assert m_magic == b"L2AM" and m_ver == 1
        expected_mb = 16 + n_verts * 2 * 4 + n_verts * 2 * 4 + n_idx * 4
        assert len(mb) == expected_mb, f"meshes.bin size mismatch: {len(mb)} != {expected_mb}"

        d_magic, d_ver, n_fl = struct.unpack_from("<4sII", db, 0)
        assert d_magic == b"L2AD" and d_ver == 1
        assert len(db) == 12 + n_fl * 4, f"deformers.bin size mismatch"

        # Validate UV bounds [0..1]
        uv = np.frombuffer(mb, dtype="<f4", count=n_verts * 2, offset=16 + n_verts * 2 * 4)
        assert float(uv.min()) >= -1e-4 and float(uv.max()) <= 1.0001, f"UV out of range: {uv.min()}..{uv.max()}"

        return {
            "status": "VALID",
            "format": manifest["format"],
            "version": manifest["version"],
            "model_id": manifest["model_id"],
            "canvas": manifest["canvas"],
            "atlases": manifest["atlases"],
            "layers": len(manifest["layers"]),
            "total_verts": n_verts,
            "total_tris": n_idx // 3,
            "deformer_floats": n_fl,
            "bezier_groups": len(rig["stage3_bezier"]["groups"]),
            "physics_groups": physics["Meta"]["PhysicsSettingCount"],
        }
