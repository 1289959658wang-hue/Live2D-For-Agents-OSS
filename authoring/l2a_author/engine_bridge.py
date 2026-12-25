"""Self-contained bridge importing bundled `l2a_math` mathematical rigging engines."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_BUNDLED_MATH_DIR = str((Path(__file__).resolve().parents[1] / "l2a_math").resolve())


def ensure_engine_on_path() -> str:
    eng_dir = os.environ.get("L2A_MATH_ENGINE_DIR", _BUNDLED_MATH_DIR)
    if eng_dir not in sys.path:
        sys.path.insert(0, eng_dir)
    return eng_dir


ensure_engine_on_path()

import bezier_rig_runner as brr  # noqa: E402
import bezier_warp_solver as bws  # noqa: E402
import face_morph_v2 as fm2  # noqa: E402
import head_body_morph_v2 as hb2  # noqa: E402
import mesh_topology_v2 as mt2  # noqa: E402
import physics3_gen as p3g  # noqa: E402
import physics_morph_v2 as pm2  # noqa: E402
import rig_renderer_v2 as rr2  # noqa: E402

__all__ = ["brr", "bws", "fm2", "hb2", "mt2", "p3g", "pm2", "rr2", "ensure_engine_on_path"]
