"""Zero-GUI Agent-Native CLI for `.l2a` Project Authoring, Patching, GT Solving & Compilation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from l2a_author.compiler import compile_project, inspect_bundle
from l2a_author.engine_bridge import brr


def _apply_patch_ops(doc: Dict[str, Any], ops: list) -> Dict[str, Any]:
    """Apply simple declarative Agent patch ops: {op: 'set'|'delete', path: 'a.b.c', value: ...}."""
    for item in ops:
        op = item["op"]
        keys = item["path"].split(".")
        cur = doc
        for k in keys[:-1]:
            if k not in cur or not isinstance(cur[k], dict):
                cur[k] = {}
            cur = cur[k]
        if op == "set":
            cur[keys[-1]] = item["value"]
        elif op == "delete":
            cur.pop(keys[-1], None)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Live2D-For-Agents Zero-GUI Authoring & Compiler CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create a declarative project.l2a.json IR from PSD + Bezier table")
    p_init.add_argument("--model-id", required=True)
    p_init.add_argument("--psd", required=True)
    p_init.add_argument("--npz", required=True)
    p_init.add_argument("--physics", default=None)
    p_init.add_argument("--out", required=True)

    p_patch = sub.add_parser("patch", help="Apply structured JSON patch operations to project.l2a.json")
    p_patch.add_argument("--project", required=True)
    p_patch.add_argument("--ops-json", required=True, help="JSON string or file path of patch ops")

    p_solve = sub.add_parser("solve-gt", help="Run parallel differentiable C^inf Bezier solver on GT specs")
    p_solve.add_argument("--project", required=True)
    p_solve.add_argument("--workers", type=int, default=3)

    p_comp = sub.add_parser("compile", help="Compile project.l2a.json into portable .l2a runtime bundle")
    p_comp.add_argument("--project", required=True)
    p_comp.add_argument("--out", required=True)

    p_insp = sub.add_parser("inspect-bundle", help="Validate & inspect binary integrity of a .l2a bundle")
    p_insp.add_argument("bundle", type=str)

    args = ap.parse_args()
    if args.cmd == "init":
        proj = {
            "schema": "l2a-project/1.0",
            "model_id": args.model_id,
            "source_psd": args.psd,
            "bezier_npz": args.npz,
            "physics_json": args.physics,
            "work_scale": 0.25,
            "atlas_size": 4096,
            "atlas_pad": 10,
            "layer_overrides": {},
        }
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": "OK", "project": str(p.resolve())}, ensure_ascii=False, indent=2))
    elif args.cmd == "patch":
        p = Path(args.project)
        doc = json.loads(p.read_text(encoding="utf-8"))
        ops_path = Path(args.ops_json)
        ops = json.loads(ops_path.read_text(encoding="utf-8")) if ops_path.exists() else json.loads(args.ops_json)
        doc = _apply_patch_ops(doc, ops)
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": "OK", "applied_ops": len(ops), "project": str(p.resolve())}, ensure_ascii=False, indent=2))
    elif args.cmd == "solve-gt":
        doc = json.loads(Path(args.project).read_text(encoding="utf-8"))
        gt_raw = doc.get("gt_targets")
        assert gt_raw, "project.l2a.json missing gt_targets list"
        gt_specs = [(g["key"], g["label"], float(g["ax"]), float(g["ay"]), g["path"]) for g in gt_raw]
        out_npz = brr.solve_all_gt_keyforms(doc["source_psd"], gt_specs, doc["bezier_npz"], max_workers=args.workers)
        print(json.dumps({"status": "OK", "bezier_npz": out_npz}, ensure_ascii=False, indent=2))
    elif args.cmd == "compile":
        rep = compile_project(args.project, args.out)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    elif args.cmd == "inspect-bundle":
        rep = inspect_bundle(args.bundle)
        print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
