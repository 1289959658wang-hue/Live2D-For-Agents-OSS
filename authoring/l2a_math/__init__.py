"""Bundled Math-For-Live2D v2.0 Pure Mathematical Rigging Engines (`l2a_math`).

Modules:
- `mesh_topology_v2`: Contour + internal line-art adaptive Constrained Delaunay triangulation
- `face_morph_v2`: Part-separated eye blink/smile/gaze/pupil-shrink + 5-layer clipped mouth morphs
- `head_body_morph_v2`: 2.5D Head Z, Body XYZ, and Breath geometric warps
- `physics_morph_v2`: Cantilever hair/cloth sway, Fuwa bounce, N-bone LBS braid skinning, rigid surface riders
- `physics3_gen`: 14-group calibrated pendulum chain generator & ODE stability validator
- `bezier_warp_solver`: Differentiable C^inf Bernstein-Bezier + in-loop C^2 crown-stitch deformer solver
- `bezier_rig_runner`: Multi-process parallel GT keyform solver runner
- `rig_renderer_v2`: Stage 1 PSD loader & Python reference premultiplied RGBA compositor
"""

from __future__ import annotations

import sys
from pathlib import Path

_MATH_DIR = str(Path(__file__).resolve().parent)
if _MATH_DIR not in sys.path:
    sys.path.insert(0, _MATH_DIR)

import bezier_rig_runner  # noqa: E402
import bezier_warp_solver  # noqa: E402
import face_morph_v2  # noqa: E402
import head_body_morph_v2  # noqa: E402
import mesh_topology_v2  # noqa: E402
import physics3_gen  # noqa: E402
import physics_morph_v2  # noqa: E402
import rig_renderer_v2  # noqa: E402

__all__ = [
    "bezier_rig_runner",
    "bezier_warp_solver",
    "face_morph_v2",
    "head_body_morph_v2",
    "mesh_topology_v2",
    "physics3_gen",
    "physics_morph_v2",
    "rig_renderer_v2",
]
