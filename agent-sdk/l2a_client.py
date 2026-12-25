"""Zero-dependency Python Agent SDK for `Live2D-For-Agents` (`l2a-daemon`).

Provides:
- `L2aClient`: synchronous JSON-RPC 2.0 client over TCP (default `127.0.0.1:23100`)
- `TcpJsonlSender`: high-frequency per-model TCP JSONL parameter stream writer
- `UdpParamSender`: ultra-low-latency per-model UDP JSON parameter sender
- `OscParamSender`: pure-Python zero-dependency OSC / VMC UDP sender (`/l2a/param/<Name>`, `/VMC/Ext/Blend/Val`)

Designed for AI Agents and real-time multimodal applications to drive 1..N live models simultaneously
with isolated per-model parameter sources and zero GUI interaction.
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, Dict, List, Optional, Tuple


class L2aRpcError(RuntimeError):
    """Raised when `l2a-daemon` returns a JSON-RPC 2.0 error object."""


class L2aClient:
    """Thin JSON-RPC 2.0 TCP client for `l2a-daemon`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 23100, timeout: float = 15.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._file = None
        self._req_id = 0

    def connect(self) -> "L2aClient":
        if self._sock is None:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            sock.settimeout(self.timeout)
            self._sock = sock
            self._file = sock.makefile("r", encoding="utf-8", newline="\n")
        return self

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> "L2aClient":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        self.connect()
        assert self._sock is not None and self._file is not None
        self._req_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or {},
        }
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        self._sock.sendall(line.encode("utf-8"))
        resp_line = self._file.readline()
        if not resp_line:
            raise ConnectionError("l2a-daemon closed RPC connection")
        resp = json.loads(resp_line)
        if "error" in resp and resp["error"] is not None:
            raise L2aRpcError(f"RPC `{method}` failed: {resp['error']}")
        return resp.get("result")

    # ---- High-level typed helpers ----

    def spawn(
        self,
        instance_id: str,
        model_path: str,
        window_id: Optional[str] = None,
        window: Optional[Dict[str, Any]] = None,
        transform: Optional[Dict[str, Any]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "instance_id": instance_id,
            "model_path": model_path,
            "transform": transform or {},
            "sources": sources or [],
        }
        if window_id is not None:
            req["window_id"] = window_id
        if window is not None:
            req["window"] = window
        return self.call("scene.spawn", req)

    def despawn(self, instance_id: str) -> Dict[str, Any]:
        return self.call("scene.despawn", {"instance_id": instance_id})

    def reload(self, instance_id: str, model_path: Optional[str] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {"instance_id": instance_id}
        if model_path is not None:
            params["model_path"] = model_path
        return self.call("scene.reload", params)

    def set_transform(
        self,
        instance_id: str,
        x: Optional[float] = None,
        y: Optional[float] = None,
        scale: Optional[float] = None,
        rotation_deg: Optional[float] = None,
        z_order: Optional[int] = None,
        smooth_tau_ms: Optional[float] = None,
        snap: bool = False,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"instance_id": instance_id, "snap": snap}
        for k, v in [
            ("x", x),
            ("y", y),
            ("scale", scale),
            ("rotation_deg", rotation_deg),
            ("z_order", z_order),
            ("smooth_tau_ms", smooth_tau_ms),
        ]:
            if v is not None:
                params[k] = v
        return self.call("scene.set_transform", params)

    def list_scene(self) -> List[Dict[str, Any]]:
        return self.call("scene.list")["instances"]

    def list_windows(self) -> List[Dict[str, Any]]:
        return self.call("window.list")["windows"]

    def configure_window(
        self,
        window_id: Optional[str] = None,
        x: Optional[float] = None,
        y: Optional[float] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
        bg_rgba: Optional[Tuple[int, int, int, int]] = None,
        title: Optional[str] = None,
        smooth_tau_ms: Optional[float] = None,
        snap: bool = False,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"snap": snap}
        for k, v in [
            ("window_id", window_id),
            ("x", x),
            ("y", y),
            ("width", width),
            ("height", height),
            ("title", title),
            ("smooth_tau_ms", smooth_tau_ms),
        ]:
            if v is not None:
                params[k] = v
        if bg_rgba is not None:
            params["bg_rgba"] = list(bg_rgba)
        return self.call("window.configure", params)

    def bind_source(self, instance_id: str, source_spec: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(source_spec)
        payload["instance_id"] = instance_id
        return self.call("source.bind", payload)

    def unbind_source(self, instance_id: str, source_id: str) -> Dict[str, Any]:
        return self.call("source.unbind", {"instance_id": instance_id, "source_id": source_id})

    def list_sources(self, instance_id: str) -> List[Dict[str, Any]]:
        return self.call("source.list", {"instance_id": instance_id})["sources"]

    def set_params(
        self,
        instance_id: str,
        params: Dict[str, float],
        source_id: str = "agent_rpc",
        ttl_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "instance_id": instance_id,
            "source_id": source_id,
            "params": params,
        }
        if ttl_ms is not None:
            req["ttl_ms"] = ttl_ms
        return self.call("param.set", req)

    def set_expression(
        self,
        instance_id: str,
        name: str,
        weight: float,
        fade_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {"instance_id": instance_id, "name": name, "weight": weight}
        if fade_ms is not None:
            req["fade_ms"] = fade_ms
        return self.call("expr.set", req)

    def inspect_render(
        self,
        out_png: str,
        instance_id: Optional[str] = None,
        window_id: Optional[str] = None,
        pose_params: Optional[Dict[str, float]] = None,
        mode: str = "beauty",
        gt_image_path: Optional[str] = None,
        width: int = 1024,
        height: int = 1024,
        bg_rgba: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "out_png": out_png,
            "mode": mode,
            "width": width,
            "height": height,
        }
        if instance_id is not None:
            req["instance_id"] = instance_id
        if window_id is not None:
            req["window_id"] = window_id
        if pose_params is not None:
            req["pose_params"] = pose_params
        if gt_image_path is not None:
            req["gt_image_path"] = gt_image_path
        if bg_rgba is not None:
            req["bg_rgba"] = list(bg_rgba)
        return self.call("inspect.render", req)

    def stats(self) -> Dict[str, Any]:
        return self.call("daemon.stats")


class TcpJsonlSender:
    """High-frequency newline-JSON parameter sender for a `tcp_jsonl` bound source."""

    def __init__(self, host: str, port: int, timeout: float = 5.0) -> None:
        self._sock = socket.create_connection((host, port), timeout=timeout)

    def send(
        self,
        params: Optional[Dict[str, float]] = None,
        expr: Optional[Dict[str, float]] = None,
        ttl_ms: Optional[int] = None,
    ) -> None:
        payload: Dict[str, Any] = {}
        if params is not None:
            payload["params"] = params
        if expr is not None:
            payload["expr"] = expr
        if ttl_ms is not None:
            payload["ttl_ms"] = ttl_ms
        self._sock.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> "TcpJsonlSender":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class UdpParamSender:
    """Fire-and-forget UDP JSON parameter sender for a `udp_stream` bound source."""

    def __init__(self, host: str, port: int) -> None:
        self.addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(
        self,
        params: Dict[str, float],
        expr: Optional[Dict[str, float]] = None,
        ttl_ms: Optional[int] = None,
    ) -> None:
        payload: Dict[str, Any] = {"params": params}
        if expr is not None:
            payload["expr"] = expr
        if ttl_ms is not None:
            payload["ttl_ms"] = ttl_ms
        self._sock.sendto(json.dumps(payload, separators=(",", ":")).encode("utf-8"), self.addr)

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> "UdpParamSender":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _osc_pad_str(s: str) -> bytes:
    raw = s.encode("utf-8") + b"\x00"
    rem = len(raw) % 4
    if rem:
        raw += b"\x00" * (4 - rem)
    return raw


class OscParamSender:
    """Pure-Python minimal OSC / VMC UDP sender for an `osc_vmc` bound source."""

    def __init__(self, host: str, port: int) -> None:
        self.addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_param(self, param_name: str, value: float) -> None:
        pkt = _osc_pad_str(f"/l2a/param/{param_name}") + _osc_pad_str(",f") + struct.pack(">f", float(value))
        self._sock.sendto(pkt, self.addr)

    def send_vmc_blend(self, name: str, value: float) -> None:
        pkt = (
            _osc_pad_str("/VMC/Ext/Blend/Val")
            + _osc_pad_str(",sf")
            + _osc_pad_str(name)
            + struct.pack(">f", float(value))
        )
        self._sock.sendto(pkt, self.addr)

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> "OscParamSender":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
