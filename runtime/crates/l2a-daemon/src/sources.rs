//! Per-model isolated async network parameter source adapters (`tcp_jsonl`, `udp_stream`, `osc_vmc`).
//! Every socket/task is strictly scoped to ONE `(instance_id, source_id)` and cleanly aborted on unbind/despawn.

use crate::scene::SharedScene;
use anyhow::{anyhow, Result};
use l2a_core::{SourceBinding, SourceKind};
use rosc::{OscMessage, OscPacket, OscType};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::{TcpListener, UdpSocket};
use tokio::runtime::Handle;
use tokio::task::JoinHandle;

pub struct SourceTaskManager {
    rt: Handle,
    tasks: Mutex<HashMap<(String, String), JoinHandle<()>>>,
}

pub type SharedSourceManager = Arc<SourceTaskManager>;

impl SourceTaskManager {
    pub fn new(rt: Handle) -> Arc<Self> {
        Arc::new(Self {
            rt,
            tasks: Mutex::new(HashMap::new()),
        })
    }

    /// Spawn a network listener if `binding.kind` requires one; replaces any prior task for `(instance_id, source_id)`.
    pub fn start_source(&self, scene: SharedScene, instance_id: &str, binding: &SourceBinding) -> Result<()> {
        self.stop_source(instance_id, &binding.source_id);

        match binding.kind {
            SourceKind::BuiltinIdle | SourceKind::RpcChannel => Ok(()),
            SourceKind::TcpJsonl => {
                let addr = binding
                    .bind_addr
                    .clone()
                    .ok_or_else(|| anyhow!("tcp_jsonl source requires `bind_addr`"))?;
                let inst_id = instance_id.to_string();
                let src_id = binding.source_id.clone();
                let ttl_ms = binding.ttl_ms;

                let std_listener = std::net::TcpListener::bind(&addr)
                    .map_err(|e| anyhow!("tcp_jsonl failed to bind `{addr}`: {e}"))?;
                std_listener.set_nonblocking(true)?;
                let _enter = self.rt.enter();
                let listener = TcpListener::from_std(std_listener)?;

                let handle = self.rt.spawn(async move {
                    loop {
                        let Ok((stream, _peer)) = listener.accept().await else {
                            break;
                        };
                        let scene_c = Arc::clone(&scene);
                        let inst_c = inst_id.clone();
                        let src_c = src_id.clone();
                        tokio::spawn(async move {
                            let mut reader = BufReader::new(stream);
                            let mut line = String::new();
                            while let Ok(n) = reader.read_line(&mut line).await {
                                if n == 0 {
                                    break;
                                }
                                if let Ok(val) = serde_json::from_str::<Value>(line.trim()) {
                                    apply_json_payload(&scene_c, &inst_c, &src_c, ttl_ms, &val);
                                }
                                line.clear();
                            }
                        });
                    }
                });
                self.tasks
                    .lock()
                    .unwrap()
                    .insert((instance_id.to_string(), binding.source_id.clone()), handle);
                Ok(())
            }
            SourceKind::UdpStream => {
                let addr = binding
                    .bind_addr
                    .clone()
                    .ok_or_else(|| anyhow!("udp_stream source requires `bind_addr`"))?;
                let inst_id = instance_id.to_string();
                let src_id = binding.source_id.clone();
                let ttl_ms = binding.ttl_ms;

                let std_sock = std::net::UdpSocket::bind(&addr)
                    .map_err(|e| anyhow!("udp_stream failed to bind `{addr}`: {e}"))?;
                std_sock.set_nonblocking(true)?;
                let _enter = self.rt.enter();
                let socket = UdpSocket::from_std(std_sock)?;

                let handle = self.rt.spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    loop {
                        let Ok((n, _peer)) = socket.recv_from(&mut buf).await else {
                            break;
                        };
                        if let Ok(text) = std::str::from_utf8(&buf[..n]) {
                            if let Ok(val) = serde_json::from_str::<Value>(text.trim()) {
                                apply_json_payload(&scene, &inst_id, &src_id, ttl_ms, &val);
                            }
                        }
                    }
                });
                self.tasks
                    .lock()
                    .unwrap()
                    .insert((instance_id.to_string(), binding.source_id.clone()), handle);
                Ok(())
            }
            SourceKind::OscVmc => {
                let addr = binding
                    .bind_addr
                    .clone()
                    .ok_or_else(|| anyhow!("osc_vmc source requires `bind_addr`"))?;
                let inst_id = instance_id.to_string();
                let src_id = binding.source_id.clone();
                let ttl_ms = binding.ttl_ms;

                let std_sock = std::net::UdpSocket::bind(&addr)
                    .map_err(|e| anyhow!("osc_vmc failed to bind `{addr}`: {e}"))?;
                std_sock.set_nonblocking(true)?;
                let _enter = self.rt.enter();
                let socket = UdpSocket::from_std(std_sock)?;

                let handle = self.rt.spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    loop {
                        let Ok((n, _peer)) = socket.recv_from(&mut buf).await else {
                            break;
                        };
                        if let Ok((_, pkt)) = rosc::decoder::decode_udp(&buf[..n]) {
                            let mut params = HashMap::new();
                            collect_osc_params(&pkt, &mut params);
                            if !params.is_empty() {
                                if let Ok(mut guard) = scene.lock() {
                                    if let Some(inst) = guard.models.get_mut(&inst_id) {
                                        inst.runtime.bus.push_params(&src_id, &params, ttl_ms);
                                    }
                                }
                            }
                        }
                    }
                });
                self.tasks
                    .lock()
                    .unwrap()
                    .insert((instance_id.to_string(), binding.source_id.clone()), handle);
                Ok(())
            }
        }
    }

    pub fn stop_source(&self, instance_id: &str, source_id: &str) {
        if let Some(h) = self
            .tasks
            .lock()
            .unwrap()
            .remove(&(instance_id.to_string(), source_id.to_string()))
        {
            h.abort();
        }
    }

    pub fn stop_all_for_instance(&self, instance_id: &str) {
        let mut guard = self.tasks.lock().unwrap();
        let keys: Vec<(String, String)> = guard
            .keys()
            .filter(|(iid, _)| iid == instance_id)
            .cloned()
            .collect();
        for k in keys {
            if let Some(h) = guard.remove(&k) {
                h.abort();
            }
        }
    }
}

fn apply_json_payload(
    scene: &SharedScene,
    instance_id: &str,
    source_id: &str,
    default_ttl: Option<u64>,
    val: &Value,
) {
    let mut params = HashMap::new();
    let mut ttl_override = default_ttl;
    let mut exprs: Vec<(String, f32)> = Vec::new();

    if let Some(obj) = val.as_object() {
        if let Some(t) = obj.get("ttl_ms").and_then(|v| v.as_u64()) {
            ttl_override = Some(t);
        }
        if let Some(pobj) = obj.get("params").and_then(|v| v.as_object()) {
            for (k, v) in pobj {
                if let Some(f) = v.as_f64() {
                    params.insert(k.clone(), f as f32);
                }
            }
        } else {
            // Also accept flat `{ "ParamAngleX": 15.0, ... }` packets for ultra-compact UDP streams!
            for (k, v) in obj {
                if let Some(f) = v.as_f64() {
                    if k != "ttl_ms" && k != "ts" {
                        params.insert(k.clone(), f as f32);
                    }
                }
            }
        }
        if let Some(eobj) = obj.get("expr").and_then(|v| v.as_object()) {
            for (k, v) in eobj {
                if let Some(f) = v.as_f64() {
                    exprs.push((k.clone(), f as f32));
                }
            }
        }
    }

    if params.is_empty() && exprs.is_empty() {
        return;
    }
    if let Ok(mut guard) = scene.lock() {
        if let Some(inst) = guard.models.get_mut(instance_id) {
            if !params.is_empty() {
                inst.runtime.bus.push_params(source_id, &params, ttl_override);
            }
            for (ename, w) in exprs {
                inst.runtime.bus.set_expression(&ename, w, None);
            }
        }
    }
}

fn osc_as_f32(arg: &OscType) -> Option<f32> {
    match arg {
        OscType::Float(f) => Some(*f),
        OscType::Double(d) => Some(*d as f32),
        OscType::Int(i) => Some(*i as f32),
        _ => None,
    }
}

fn collect_osc_params(pkt: &OscPacket, out: &mut HashMap<String, f32>) {
    match pkt {
        OscPacket::Bundle(b) => {
            for sub in &b.content {
                collect_osc_params(sub, out);
            }
        }
        OscPacket::Message(OscMessage { addr, args }) => {
            if let Some(name) = addr
                .strip_prefix("/l2a/param/")
                .or_else(|| addr.strip_prefix("/m2d/param/"))
            {
                if let Some(v) = args.first().and_then(osc_as_f32) {
                    out.insert(name.to_string(), v);
                }
            } else if addr == "/VMC/Ext/Blend/Val" && args.len() >= 2 {
                if let (OscType::String(name), Some(v)) = (&args[0], osc_as_f32(&args[1])) {
                    match name.as_str() {
                        "A" => {
                            out.insert("ParamVowelA".into(), v);
                        }
                        "I" => {
                            out.insert("ParamVowelI".into(), v);
                        }
                        "U" => {
                            out.insert("ParamVowelU".into(), v);
                        }
                        "E" => {
                            out.insert("ParamVowelE".into(), v);
                        }
                        "O" => {
                            out.insert("ParamVowelO".into(), v);
                        }
                        "Blink_L" => {
                            out.insert("ParamEyeLOpen".into(), (1.0 - v).clamp(0.0, 1.0));
                        }
                        "Blink_R" => {
                            out.insert("ParamEyeROpen".into(), (1.0 - v).clamp(0.0, 1.0));
                        }
                        "Blink" => {
                            let op = (1.0 - v).clamp(0.0, 1.0);
                            out.insert("ParamEyeLOpen".into(), op);
                            out.insert("ParamEyeROpen".into(), op);
                        }
                        "Joy" | "Fun" => {
                            out.insert("ParamEyeLSmile".into(), v);
                            out.insert("ParamEyeRSmile".into(), v);
                            out.insert("ParamMouthForm".into(), v);
                        }
                        other => {
                            if other.starts_with("Param") {
                                out.insert(other.to_string(), v);
                            }
                        }
                    }
                }
            } else if addr == "/VMC/Ext/Bone/Pos" && args.len() >= 8 {
                if let OscType::String(bone) = &args[0] {
                    if bone == "Head" {
                        if let (Some(qx), Some(qy), Some(qz), Some(qw)) = (
                            osc_as_f32(&args[4]),
                            osc_as_f32(&args[5]),
                            osc_as_f32(&args[6]),
                            osc_as_f32(&args[7]),
                        ) {
                            let sinp = 2.0 * (qw * qx - qy * qz);
                            let pitch = sinp.clamp(-1.0, 1.0).asin().to_degrees();
                            let yaw = (2.0 * (qw * qy + qx * qz))
                                .atan2(1.0 - 2.0 * (qx * qx + qy * qy))
                                .to_degrees();
                            let roll = (2.0 * (qw * qz + qx * qy))
                                .atan2(1.0 - 2.0 * (qx * qx + qz * qz))
                                .to_degrees();
                            out.insert("ParamAngleX".into(), yaw.clamp(-30.0, 30.0));
                            out.insert("ParamAngleY".into(), pitch.clamp(-30.0, 30.0));
                            out.insert("ParamAngleZ".into(), roll.clamp(-30.0, 30.0));
                        }
                    }
                }
            }
        }
    }
}
