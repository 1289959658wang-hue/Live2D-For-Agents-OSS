"""Zero-GUI PSD Preflight & Hostile Layer Auditor for `l2a-model-pipeline`.

Generates:
1. `#FF00FF` hot-magenta isolated layer contact sheets (exposes dirty edges, hard cuts, & incomplete occlusion)
2. Rest-pose reassembled PSD composite PNG
3. Optional 5x amplified diff heatmap against the original master illustration (`--ref-image`)
4. Structured JSON audit report (`psd_audit_report.json`) checking clipping chains, MULTIPLY shadows,
   tiny disconnected pixel debris islands, and layer dimensions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage
from scipy import ndimage


def _extract_flat_layers(psd: PSDImage) -> List[Any]:
    out = []

    def walk(node: Any) -> None:
        if node.is_group():
            for child in node:
                walk(child)
        else:
            out.append(node)

    for item in psd:
        walk(item)
    return out


def audit_psd(psd_path: Path, out_dir: Path, ref_image_path: Path | None = None, preview_scale: float = 0.25) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    psd = PSDImage.open(psd_path)
    W, H = psd.width, psd.height
    pw, ph = max(1, int(round(W * preview_scale))), max(1, int(round(H * preview_scale)))

    raw_layers = _extract_flat_layers(psd)
    layer_reports: List[Dict[str, Any]] = []
    isolated_thumbs: List[Tuple[str, Image.Image]] = []

    # Premultiplied float32 canvas at preview resolution for fast rest-pose reassembly check
    canvas_rgb = np.ones((ph, pw, 3), dtype=np.float32)  # white studio backdrop
    last_base_alpha: np.ndarray | None = None

    clipping_orphans: List[str] = []
    debris_warnings: List[str] = []
    multiply_layers: List[str] = []

    for idx, layer in enumerate(raw_layers):
        name = layer.name.strip()
        visible = bool(layer.is_visible())
        clipping = bool(getattr(layer, "clipping", False))
        bmode = str(getattr(layer, "blend_mode", "normal")).lower()
        opacity = float(getattr(layer, "opacity", 255)) / 255.0
        left, top, right, bottom = layer.bbox
        bw, bh = max(0, right - left), max(0, bottom - top)

        if "multiply" in bmode:
            multiply_layers.append(name)

        if bw == 0 or bh == 0:
            layer_reports.append({
                "index": idx, "name": name, "visible": visible, "empty": True,
                "clipping": clipping, "blend_mode": bmode,
            })
            continue

        pil_rgba = layer.composite().convert("RGBA")
        arr = np.asarray(pil_rgba, dtype=np.uint8)
        alpha = arr[:, :, 3]

        # Connected-component check on alpha > 8 to catch stray uncleaned pixel dust!
        labeled, n_comp = ndimage.label(alpha > 8)
        tiny_islands = 0
        if n_comp > 1:
            counts = np.bincount(labeled.ravel())[1:]
            tiny_islands = int(np.sum(counts < 18))
            if tiny_islands >= 5 and visible:
                debris_warnings.append(f"{name} (tiny_islands={tiny_islands}, total_comp={n_comp})")

        # Render isolated card on #FF00FF hot magenta to expose hard cuts & white/green fringes!
        cell = 280
        card = Image.new("RGBA", (cell, cell), (255, 0, 255, 255))
        scale_fit = min((cell - 24) / max(bw, 1), (cell - 36) / max(bh, 1))
        tw = max(1, int(round(bw * scale_fit)))
        th = max(1, int(round(bh * scale_fit)))
        thumb = pil_rgba.resize((tw, th), Image.Resampling.LANCZOS)
        card.alpha_composite(thumb, ((cell - tw) // 2, 24 + (cell - 36 - th) // 2))
        draw = ImageDraw.Draw(card)
        draw.rectangle([0, 0, cell, 20], fill=(20, 22, 28, 255))
        tag = f"{idx:02d}:{name[:24]}" + (" [CLIP]" if clipping else "") + (" [MUL]" if "multiply" in bmode else "")
        draw.text((6, 4), tag, fill=(240, 245, 255, 255))
        if visible:
            isolated_thumbs.append((name, card.convert("RGB")))

        # Composite onto preview rest canvas
        if visible:
            sx0 = int(round(left * preview_scale))
            sy0 = int(round(top * preview_scale))
            sw = max(1, int(round(bw * preview_scale)))
            sh = max(1, int(round(bh * preview_scale)))
            sm = np.asarray(pil_rgba.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

            x1, y1 = min(pw, sx0 + sw), min(ph, sy0 + sh)
            cx0, cy0 = max(0, sx0), max(0, sy0)
            if x1 > cx0 and y1 > cy0:
                sub = sm[cy0 - sy0 : y1 - sy0, cx0 - sx0 : x1 - sx0]
                sa = sub[:, :, 3:4] * opacity
                srgb = sub[:, :, :3]

                if clipping:
                    if last_base_alpha is None:
                        clipping_orphans.append(name)
                        mask = np.ones_like(sa)
                    else:
                        mask = last_base_alpha[cy0:y1, cx0:x1]
                    eff_a = sa * mask
                else:
                    full_a = np.zeros((ph, pw, 1), dtype=np.float32)
                    full_a[cy0:y1, cx0:x1] = sa
                    last_base_alpha = full_a
                    eff_a = sa

                dst = canvas_rgb[cy0:y1, cx0:x1]
                if "multiply" in bmode:
                    canvas_rgb[cy0:y1, cx0:x1] = dst * (srgb * eff_a + (1.0 - eff_a))
                else:
                    canvas_rgb[cy0:y1, cx0:x1] = srgb * eff_a + dst * (1.0 - eff_a)

        layer_reports.append({
            "index": idx,
            "name": name,
            "visible": visible,
            "clipping": clipping,
            "blend_mode": bmode,
            "opacity": round(opacity, 3),
            "bbox": [int(left), int(top), int(right), int(bottom)],
            "components": int(n_comp),
            "tiny_debris_islands": tiny_islands,
        })

    # Save isolated #FF00FF contact sheets (max 25 cards per sheet for crisp multimodal reading!)
    sheet_paths: List[str] = []
    per_sheet = 25
    cols = 5
    cell = 280
    for s_idx in range(0, len(isolated_thumbs), per_sheet):
        chunk = isolated_thumbs[s_idx : s_idx + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * cell, rows * cell), (18, 20, 24))
        for k, (_, cimg) in enumerate(chunk):
            sheet.paste(cimg, ((k % cols) * cell, (k // cols) * cell))
        sp = out_dir / f"isolated_magenta_sheet_{s_idx // per_sheet + 1:02d}.jpg"
        sheet.save(sp, quality=93)
        sheet_paths.append(str(sp))

    rest_img = Image.fromarray(np.clip(canvas_rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    rest_path = out_dir / "rest_reassembled_composite.png"
    rest_img.save(rest_path)

    ref_mae = None
    diff_heatmap_path = None
    if ref_image_path is not None and ref_image_path.exists():
        ref_rgba = Image.open(ref_image_path).convert("RGBA").resize((pw, ph), Image.Resampling.LANCZOS)
        white = Image.new("RGBA", (pw, ph), (255, 255, 255, 255))
        white.alpha_composite(ref_rgba)
        ref_arr = np.asarray(white.convert("RGB"), dtype=np.float32)
        rig_arr = np.asarray(rest_img, dtype=np.float32)
        diff = np.abs(rig_arr - ref_arr).mean(axis=2)
        ref_mae = round(float(np.abs(rig_arr - ref_arr).mean()), 3)
        heat = np.clip(diff * 5.0, 0, 255).astype(np.uint8)
        heat_rgb = np.stack([heat, np.clip(heat * 0.6, 0, 255).astype(np.uint8), np.full_like(heat, 32)], axis=2)
        hp = out_dir / "rest_vs_ref_5x_diff_heatmap.png"
        Image.fromarray(heat_rgb, mode="RGB").save(hp)
        diff_heatmap_path = str(hp)

    summary = {
        "psd_path": str(psd_path),
        "canvas_size": [W, H],
        "total_layers": len(raw_layers),
        "visible_layers": sum(1 for r in layer_reports if r["visible"]),
        "multiply_shadow_layers": multiply_layers,
        "clipping_orphans": clipping_orphans,
        "debris_warnings": debris_warnings,
        "rest_vs_ref_rgb_mae": ref_mae,
        "outputs": {
            "rest_composite": str(rest_path),
            "isolated_magenta_sheets": sheet_paths,
            "diff_heatmap": diff_heatmap_path,
        },
        "layers": layer_reports,
    }
    (out_dir / "psd_audit_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Preflight & Hostile Layer Auditor for Rigging PSDs")
    ap.add_argument("--psd", required=True, help="Path to layered .psd file")
    ap.add_argument("--out-dir", required=True, help="Output directory for #FF00FF sheets & audit JSON")
    ap.add_argument("--ref-image", default=None, help="Optional master illustration for rest parity diff")
    ap.add_argument("--preview-scale", type=float, default=0.25)
    args = ap.parse_args()

    rep = audit_psd(
        Path(args.psd),
        Path(args.out_dir),
        Path(args.ref_image) if args.ref_image else None,
        preview_scale=args.preview_scale,
    )
    # Print concise top-level report (without dumping 60-item layer list to stdout)
    concise = {k: v for k, v in rep.items() if k != "layers"}
    print(json.dumps(concise, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
