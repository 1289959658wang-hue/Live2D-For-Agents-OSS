"""Character-asset-free Multi-Window Concurrent Isolation, Per-Model Parameter Source Routing,
Smooth Zero-Jump Transform Gliding, and Per-Window GPU Render Test!

Generates a procedural geometric `.l2a` bundle on the fly so zero proprietary character
files are required to test the full Rust + `wgpu` runtime.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent-sdk"))
sys.path.insert(0, str(ROOT / "authoring"))
sys.path.insert(0, str(ROOT / "authoring" / "tests"))

from l2a_client import L2aClient, OscParamSender, TcpJsonlSender, UdpParamSender  # noqa: E402
from test_math_and_compiler import build_synthetic_l2a_bundle  # noqa: E402


def wait_for_rpc(port: int, timeout: float = 15.0) -> L2aClient:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            c = L2aClient("127.0.0.1", port, timeout=5.0)
            c.connect()
            c.stats()
            return c
        except Exception as e:
            last_err = e
            time.sleep(0.15)
    raise RuntimeError(f"l2a-daemon did not become ready on port {port}: {last_err}")


def run_multimodel_test() -> dict:
    exe = ROOT / "runtime" / "target" / "release" / "l2a-daemon.exe"
    if not exe.exists():
        exe = ROOT / "runtime" / "target" / "release" / "l2a-daemon"
    assert exe.exists(), f"missing compiled binary: {exe} (run `cargo build --manifest-path runtime/Cargo.toml --release` first)"

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        bundle = build_synthetic_l2a_bundle(tmp_dir / "synthetic_avatar.l2a")

        rpc_port = 23194
        tcp_port = 23195
        udp_port = 23196
        osc_port = 23197

        proc = subprocess.Popen(
            [
                str(exe),
                "serve",
                "--headless",
                "--gpu",
                "low-power",
                "--rpc",
                f"127.0.0.1:{rpc_port}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            with wait_for_rpc(rpc_port) as client:
                r1 = client.spawn(
                    instance_id="avatar_left",
                    model_path=str(bundle),
                    window={"x": 100, "y": 70, "width": 520, "height": 640, "bg_rgba": [24, 26, 32, 255]},
                    sources=[
                        {"source_id": "idle_l", "kind": "builtin_idle", "priority": 10, "seed": 101},
                        {
                            "source_id": "tcp_left",
                            "kind": "tcp_jsonl",
                            "bind_addr": f"127.0.0.1:{tcp_port}",
                            "priority": 90,
                            "smoothing_ms": 12.0,
                        },
                    ],
                )
                r2 = client.spawn(
                    instance_id="avatar_right",
                    model_path=str(bundle),
                    window={"x": 660, "y": 70, "width": 520, "height": 640, "bg_rgba": [32, 26, 40, 255]},
                    sources=[
                        {"source_id": "idle_r", "kind": "builtin_idle", "priority": 10, "seed": 999},
                        {
                            "source_id": "udp_right",
                            "kind": "udp_stream",
                            "bind_addr": f"127.0.0.1:{udp_port}",
                            "priority": 80,
                            "smoothing_ms": 12.0,
                        },
                        {
                            "source_id": "osc_right",
                            "kind": "osc_vmc",
                            "bind_addr": f"127.0.0.1:{osc_port}",
                            "priority": 95,
                            "smoothing_ms": 12.0,
                        },
                    ],
                )
                assert r1["window_id"] == "avatar_left"
                assert r2["window_id"] == "avatar_right"

                with TcpJsonlSender("127.0.0.1", tcp_port) as tcp_tx:
                    tcp_tx.send(params={"ParamAngleX": -28.0, "ParamAngleY": 24.0, "ParamVowelA": 1.0})
                    time.sleep(0.05)

                with UdpParamSender("127.0.0.1", udp_port) as udp_tx, OscParamSender(
                    "127.0.0.1", osc_port
                ) as osc_tx:
                    udp_tx.send(params={"ParamAngleX": 28.0, "ParamAngleY": -22.0})
                    osc_tx.send_vmc_blend("Blink", 1.0)
                    osc_tx.send_vmc_blend("Joy", 1.0)
                    time.sleep(0.05)

                time.sleep(0.45)

                instances = {item["instance_id"]: item for item in client.list_scene()}
                lp = instances["avatar_left"]["key_params"]
                rp = instances["avatar_right"]["key_params"]
                assert lp["ParamAngleX"] < -22.0 and lp["ParamVowelA"] > 0.85 and lp["ParamEyeLOpen"] > 0.6
                assert rp["ParamAngleX"] > 22.0 and rp["ParamEyeLOpen"] < 0.15 and rp["ParamMouthForm"] > 0.85
                assert rp["ParamVowelA"] < 0.05

                client.configure_window(window_id="avatar_right", x=780.0, width=620.0, smooth_tau_ms=110.0)
                time.sleep(0.03)
                wins_mid = {w["window_id"]: w for w in client.list_windows()}
                assert wins_mid["avatar_left"]["current"][0] == 100.0
                assert 660.0 < wins_mid["avatar_right"]["current"][0] < 775.0

                res_l = client.inspect_render(
                    out_png=str(tmp_dir / "win_left.png"), window_id="avatar_left", width=512, height=512
                )
                res_r = client.inspect_render(
                    out_png=str(tmp_dir / "win_right.png"), window_id="avatar_right", width=512, height=512
                )
                assert res_l["metrics"]["inverted_tris"] == 0
                assert res_r["metrics"]["inverted_tris"] == 0

                stats = client.stats()
                client.despawn("avatar_right")
                assert [w["window_id"] for w in client.list_windows()] == ["avatar_left"]

                summary = {
                    "status": "PASS",
                    "gpu_adapter": stats["gpu_adapter"],
                    "gpu_backend": stats["gpu_backend"],
                    "active_windows_tested": 2,
                    "estimated_vram_mb": round(stats["estimated_vram_mb"], 2),
                }
                print("[PASS] Character-free multi-window GPU isolation test:", json.dumps(summary, indent=2))
                return summary
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    run_multimodel_test()
