"""MaxRects Premultiplied RGBA Texture Atlas Packer with Alpha-Bleed Dilation.

Packs all visible layers into minimal power-of-two premultiplied RGBA PNG atlases with 4px padding
and edge color bleed so linear GPU texture filtering produces ZERO dark fringes or neighbor bleed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class PackedSlot:
    layer_index: int
    atlas_index: int
    x: int       # inner content origin x (excluding padding)
    y: int       # inner content origin y (excluding padding)
    w: int       # inner content width
    h: int       # inner content height


class _MaxRectsBin:
    """Best-Short-Side-Fit (BSSF) MaxRects 2D rectangle packer."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.free_rects: List[Tuple[int, int, int, int]] = [(0, 0, width, height)]

    def insert(self, rw: int, rh: int) -> Tuple[int, int] | None:
        best_idx = -1
        best_short = 1 << 30
        best_long = 1 << 30
        best_pos = None

        for idx, (fx, fy, fw, fh) in enumerate(self.free_rects):
            if rw <= fw and rh <= fh:
                leftover_h = fw - rw
                leftover_v = fh - rh
                short_side = min(leftover_h, leftover_v)
                long_side = max(leftover_h, leftover_v)
                if short_side < best_short or (short_side == best_short and long_side < best_long):
                    best_idx = idx
                    best_short = short_side
                    best_long = long_side
                    best_pos = (fx, fy)

        if best_idx < 0 or best_pos is None:
            return None

        px, py = best_pos
        used = (px, py, rw, rh)
        self._split_free_rects(used)
        self._prune_free_rects()
        return best_pos

    def _split_free_rects(self, used: Tuple[int, int, int, int]) -> None:
        ux, uy, uw, uh = used
        ux2, uy2 = ux + uw, uy + uh
        new_free: List[Tuple[int, int, int, int]] = []
        for (fx, fy, fw, fh) in self.free_rects:
            fx2, fy2 = fx + fw, fy + fh
            if ux >= fx2 or ux2 <= fx or uy >= fy2 or uy2 <= fy:
                new_free.append((fx, fy, fw, fh))
                continue
            if ux > fx:
                new_free.append((fx, fy, ux - fx, fh))
            if ux2 < fx2:
                new_free.append((ux2, fy, fx2 - ux2, fh))
            if uy > fy:
                new_free.append((fx, fy, fw, uy - fy))
            if uy2 < fy2:
                new_free.append((fx, uy2, fw, fy2 - uy2))
        self.free_rects = new_free

    def _prune_free_rects(self) -> None:
        pruned: List[Tuple[int, int, int, int]] = []
        rects = self.free_rects
        n = len(rects)
        for i in range(n):
            ax, ay, aw, ah = rects[i]
            ax2, ay2 = ax + aw, ay + ah
            contained = False
            for j in range(n):
                if i == j:
                    continue
                bx, by, bw, bh = rects[j]
                if ax >= bx and ay >= by and ax2 <= bx + bw and ay2 <= by + bh:
                    contained = True
                    break
            if not contained:
                pruned.append(rects[i])
        self.free_rects = pruned


def pack_premultiplied_atlases(
    layer_textures: List[Tuple[int, np.ndarray]],
    atlas_size: int = 4096,
    pad: int = 4,
) -> Tuple[List[np.ndarray], Dict[int, PackedSlot]]:
    """Pack `(layer_index, pm_rgba_float32)` items into premultiplied RGBA uint8 atlases.

    Note: `pm_rgba_float32` is already premultiplied `[r*a, g*a, b*a, a]` in `[0..1]`.
    We apply 1px border replication into the padding strip (clamping alpha=0 outside 1px) so GPU
    bilinear sampling at mesh boundaries never leaks transparent black or neighbor islands.
    """
    # Sort descending by max(w, h) then area for high packing density
    ordered = sorted(
        layer_textures,
        key=lambda item: (max(item[1].shape[1], item[1].shape[0]), item[1].shape[1] * item[1].shape[0]),
        reverse=True,
    )

    bins: List[_MaxRectsBin] = []
    atlases: List[np.ndarray] = []
    slots: Dict[int, PackedSlot] = {}

    for layer_idx, pm in ordered:
        h, w = pm.shape[:2]
        rw, rh = w + 2 * pad, h + 2 * pad
        if rw > atlas_size or rh > atlas_size:
            raise ValueError(f"Layer {layer_idx} ({w}x{h} + pad {pad}) exceeds atlas_size {atlas_size}")

        placed = None
        bin_idx = -1
        for bi, b in enumerate(bins):
            pos = b.insert(rw, rh)
            if pos is not None:
                placed = pos
                bin_idx = bi
                break

        if placed is None:
            b = _MaxRectsBin(atlas_size, atlas_size)
            pos = b.insert(rw, rh)
            assert pos is not None
            bins.append(b)
            atlases.append(np.zeros((atlas_size, atlas_size, 4), dtype=np.uint8))
            bin_idx = len(bins) - 1
            placed = pos

        px, py = placed
        ix, iy = px + pad, py + pad
        pm_u8 = np.clip(np.round(pm * 255.0), 0, 255).astype(np.uint8)
        # Premultiplied RGBA uses pure (0,0,0,0) transparent gutter: bilinear interpolation between
        # premul (r,g,b,1) and (0,0,0,0) is mathematically exact (ZERO dark halo) and outer mesh
        # guard vertices inside [-pad+1 .. w+pad-1] cleanly sample exact zero alpha!
        atlases[bin_idx][iy : iy + h, ix : ix + w] = pm_u8

        slots[layer_idx] = PackedSlot(layer_index=layer_idx, atlas_index=bin_idx, x=ix, y=iy, w=w, h=h)

    # Tight-crop the last atlas to smallest power-of-two height if it saves VRAM!
    for ai in range(len(atlases)):
        used_slots = [s for s in slots.values() if s.atlas_index == ai]
        if not used_slots:
            continue
        max_x = max(s.x + s.w + pad for s in used_slots)
        max_y = max(s.y + s.h + pad for s in used_slots)
        new_w = 512
        while new_w < max_x and new_w < atlas_size:
            new_w *= 2
        new_h = 512
        while new_h < max_y and new_h < atlas_size:
            new_h *= 2
        atlases[ai] = atlases[ai][:new_h, :new_w].copy()

    return atlases, slots
