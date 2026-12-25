//! Agent-Native JSON-RPC 2.0 Control Server (TCP newline-delimited + optional stdio).
//! Supports 1-window-per-model dynamic multi-window spawning, configuration, and inspection!

use crate::scene::{InspectJob, InspectRequest, SharedScene, TransformSpec, WindowSpec};
use crate::sources::SharedSourceManager;
use anyhow::{anyhow, Result};
use l2a_core::SourceBinding;
use l2a_gpu::RenderMode;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

pub fn spawn_tcp_rpc_server(
    rt: &tokio::runtime::Handle,
    bind_addr: String,
    scene: SharedScene,
    sources: SharedSourceManager,
) -> Result<()> {
    let std_listener = std::net::TcpListener::bind(&bind_addr)
        .map_err(|e| anyhow!("JSON-RPC failed to bind `{bind_addr}`: {e}"))?;
    std_listener.set_nonblocking(true)?;
    let _enter = rt.enter();
    let listener = TcpListener::from_std(std_listener)?;

    rt.spawn(async move {
        loop {
            let Ok((stream, _peer)) = listener.accept().await else {
                break;
            };
            let scene_c = Arc::clone(&scene);
            let sources_c = Arc::clone(&sources);
            tokio::spawn(async move {
                let (read_half, mut write_half) = stream.into_split();
                let mut reader = BufReader::new(read_half);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line).await {
                    if n == 0 {
                        break;
                    }
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        let resp = handle_rpc_line(trimmed, &scene_c, &sources_c).await;
                        let mut out = serde_json::to_string(&resp).unwrap_or_default();
                        out.push('\n');
                        if write_half.write_all(out.as_bytes()).await.is_err() {
                            break;
                        }
                    }
                    line.clear();
                }
            });
        }
    });
    Ok(())
}

pub fn spawn_stdio_rpc_server(
    rt: &tokio::runtime::Handle,
    scene: SharedScene,
    sources: SharedSourceManager,
) {
    rt.spawn(async move {
        let stdin = tokio::io::stdin();
        let mut stdout = tokio::io::stdout();
        let mut reader = BufReader::new(stdin);
        let mut line = String::new();
        while let Ok(n) = reader.read_line(&mut line).await {
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                let resp = handle_rpc_line(trimmed, &scene, &sources).await;
                let mut out = serde_json::to_string(&resp).unwrap_or_default();
                out.push('\n');
                if stdout.write_all(out.as_bytes()).await.is_err() {
                    break;
                }
                let _ = stdout.flush().await;
            }
            line.clear();
        }
    });
}

async fn handle_rpc_line(
    line: &str,
    scene: &SharedScene,
    sources: &SharedSourceManager,
) -> Value {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            return json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("parse error: {e}") }
            });
        }
    };
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let Some(method) = req.get("method").and_then(|v| v.as_str()) else {
        return json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32600, "message": "missing `method`" }
        });
    };
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    match dispatch_method(method, params, scene, sources).await {
        Ok(result) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result
        }),
        Err(e) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32000, "message": e.to_string() }
        }),
    }
}

async fn dispatch_method(
    method: &str,
    params: Value,
    scene: &SharedScene,
    sources: &SharedSourceManager,
) -> Result<Value> {
    match method {
        "scene.spawn" => {
            let instance_id = req_str(&params, "instance_id")?;
            let model_path = req_str(&params, "model_path")?;
            let window_id = params
                .get("window_id")
                .and_then(|v| v.as_str())
                .map(String::from);
            let window_spec: Option<WindowSpec> = params
                .get("window")
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()?;
            let transform: TransformSpec = params
                .get("transform")
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()?
                .unwrap_or_default();
            let src_list: Vec<SourceBinding> = params
                .get("sources")
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()?
                .unwrap_or_default();

            let actual_wid = {
                let mut guard = scene.lock().unwrap();
                guard.spawn_model(
                    instance_id.clone(),
                    model_path.clone(),
                    window_id,
                    window_spec,
                    transform,
                    src_list.clone(),
                )?
            };
            for s in &src_list {
                sources.start_source(Arc::clone(scene), &instance_id, s)?;
            }
            Ok(json!({
                "status": "spawned",
                "instance_id": instance_id,
                "window_id": actual_wid,
                "model_path": model_path,
                "sources_bound": src_list.len()
            }))
        }
        "scene.despawn" => {
            let instance_id = req_str(&params, "instance_id")?;
            sources.stop_all_for_instance(&instance_id);
            let removed = scene.lock().unwrap().despawn_model(&instance_id);
            Ok(json!({ "removed": removed, "instance_id": instance_id }))
        }
        "scene.reload" => {
            let instance_id = req_str(&params, "instance_id")?;
            let model_path = params
                .get("model_path")
                .and_then(|v| v.as_str())
                .map(String::from);
            scene.lock().unwrap().reload_model(&instance_id, model_path)?;
            Ok(json!({ "status": "reloaded", "instance_id": instance_id }))
        }
        "scene.set_transform" => {
            let instance_id = req_str(&params, "instance_id")?;
            let smooth_tau_sec = params
                .get("smooth_tau_ms")
                .and_then(|v| v.as_f64())
                .map(|ms| (ms as f32 * 0.001).max(0.005));
            let snap = params.get("snap").and_then(|v| v.as_bool()).unwrap_or(false);

            let mut guard = scene.lock().unwrap();
            let inst = guard
                .models
                .get_mut(&instance_id)
                .ok_or_else(|| anyhow!("unknown instance `{instance_id}`"))?;
            if let Some(tau) = smooth_tau_sec {
                inst.transform.x.tau_sec = tau;
                inst.transform.y.tau_sec = tau;
                inst.transform.scale.tau_sec = tau;
                inst.transform.rotation_deg.tau_sec = tau;
            }
            if let Some(x) = params.get("x").and_then(|v| v.as_f64()) {
                if snap { inst.transform.x.snap(x as f32); } else { inst.transform.x.set_target(x as f32); }
            }
            if let Some(y) = params.get("y").and_then(|v| v.as_f64()) {
                if snap { inst.transform.y.snap(y as f32); } else { inst.transform.y.set_target(y as f32); }
            }
            if let Some(s) = params.get("scale").and_then(|v| v.as_f64()) {
                let sc = (s as f32).clamp(0.12, 8.0);
                if snap { inst.transform.scale.snap(sc); } else { inst.transform.scale.set_target(sc); }
            }
            if let Some(r) = params.get("rotation_deg").and_then(|v| v.as_f64()) {
                if snap { inst.transform.rotation_deg.snap(r as f32); } else { inst.transform.rotation_deg.set_target(r as f32); }
            }
            if let Some(z) = params.get("z_order").and_then(|v| v.as_i64()) {
                inst.transform.z_order = z as i32;
            }
            Ok(json!({ "status": "ok", "instance_id": instance_id }))
        }
        "scene.list" => {
            let guard = scene.lock().unwrap();
            Ok(json!({
                "instances": guard.summaries(),
                "windows": guard.window_summaries()
            }))
        }
        "window.list" => {
            let wins = scene.lock().unwrap().window_summaries();
            Ok(json!({ "windows": wins }))
        }
        "window.configure" => {
            let mut guard = scene.lock().unwrap();
            let target_wid = if let Some(w) = params.get("window_id").and_then(|v| v.as_str()) {
                w.to_string()
            } else if let Some(iid) = params.get("instance_id").and_then(|v| v.as_str()) {
                guard
                    .models
                    .get(iid)
                    .map(|m| m.window_id.clone())
                    .ok_or_else(|| anyhow!("unknown instance `{iid}`"))?
            } else if guard.window_order.len() == 1 {
                guard.window_order[0].clone()
            } else {
                return Err(anyhow!(
                    "multiple windows active; specify `window_id` (or `instance_id`) in window.configure"
                ));
            };

            let win = guard
                .windows
                .get_mut(&target_wid)
                .ok_or_else(|| anyhow!("unknown window_id `{target_wid}`"))?;

            let smooth_tau_sec = params
                .get("smooth_tau_ms")
                .and_then(|v| v.as_f64())
                .map(|ms| (ms as f32 * 0.001).max(0.005));
            let snap = params.get("snap").and_then(|v| v.as_bool()).unwrap_or(false);
            if let Some(tau) = smooth_tau_sec {
                win.transform.x.tau_sec = tau;
                win.transform.y.tau_sec = tau;
                win.transform.width.tau_sec = tau;
                win.transform.height.tau_sec = tau;
            }
            let mut moved = false;
            if let Some(x) = params.get("x").and_then(|v| v.as_f64()) {
                if snap { win.transform.x.snap(x as f32); } else { win.transform.x.set_target(x as f32); }
                moved = true;
            }
            if let Some(y) = params.get("y").and_then(|v| v.as_f64()) {
                if snap { win.transform.y.snap(y as f32); } else { win.transform.y.set_target(y as f32); }
                moved = true;
            }
            if let Some(w) = params.get("width").and_then(|v| v.as_f64()) {
                let ww = (w as f32).clamp(240.0, 3840.0);
                if snap { win.transform.width.snap(ww); } else { win.transform.width.set_target(ww); }
                moved = true;
            }
            if let Some(h) = params.get("height").and_then(|v| v.as_f64()) {
                let hh = (h as f32).clamp(240.0, 2160.0);
                if snap { win.transform.height.snap(hh); } else { win.transform.height.set_target(hh); }
                moved = true;
            }
            if moved {
                win.rpc_window_dirty = true;
            }
            if let Some(arr) = params.get("bg_rgba").and_then(|v| v.as_array()) {
                if arr.len() == 4 {
                    win.bg_rgba = [
                        arr[0].as_u64().unwrap_or(24) as u8,
                        arr[1].as_u64().unwrap_or(26) as u8,
                        arr[2].as_u64().unwrap_or(32) as u8,
                        arr[3].as_u64().unwrap_or(255) as u8,
                    ];
                }
            }
            if let Some(title) = params.get("title").and_then(|v| v.as_str()) {
                win.title = title.to_string();
                win.title_dirty = true;
            }
            Ok(json!({ "status": "ok", "window_id": target_wid }))
        }
        "source.bind" => {
            let instance_id = req_str(&params, "instance_id")?;
            let binding: SourceBinding = serde_json::from_value(params)?;
            {
                let mut guard = scene.lock().unwrap();
                let inst = guard
                    .models
                    .get_mut(&instance_id)
                    .ok_or_else(|| anyhow!("unknown instance `{instance_id}`"))?;
                inst.runtime.bus.bind_source(binding.clone());
            }
            sources.start_source(Arc::clone(scene), &instance_id, &binding)?;
            Ok(json!({
                "status": "bound",
                "instance_id": instance_id,
                "source_id": binding.source_id,
                "kind": binding.kind,
                "bind_addr": binding.bind_addr
            }))
        }
        "source.unbind" => {
            let instance_id = req_str(&params, "instance_id")?;
            let source_id = req_str(&params, "source_id")?;
            sources.stop_source(&instance_id, &source_id);
            let mut guard = scene.lock().unwrap();
            let inst = guard
                .models
                .get_mut(&instance_id)
                .ok_or_else(|| anyhow!("unknown instance `{instance_id}`"))?;
            let removed = inst.runtime.bus.unbind_source(&source_id);
            Ok(json!({ "removed": removed, "instance_id": instance_id, "source_id": source_id }))
        }
        "source.list" => {
            let instance_id = req_str(&params, "instance_id")?;
            let guard = scene.lock().unwrap();
            let inst = guard
                .models
                .get(&instance_id)
                .ok_or_else(|| anyhow!("unknown instance `{instance_id}`"))?;
            Ok(json!({ "instance_id": instance_id, "sources": inst.runtime.bus.list_sources() }))
        }
        "param.set" => {
            let instance_id = req_str(&params, "instance_id")?;
            let source_id = params
                .get("source_id")
                .and_then(|v| v.as_str())
                .unwrap_or("agent_rpc");
            let ttl_ms = params.get("ttl_ms").and_then(|v| v.as_u64());
            let mut pmap = HashMap::new();
            if let Some(obj) = params.get("params").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(f) = v.as_f64() {
                        pmap.insert(k.clone(), f as f32);
                    }
                }
            }
            let mut guard = scene.lock().unwrap();
            let inst = guard
                .models
                .get_mut(&instance_id)
                .ok_or_else(|| anyhow!("unknown instance `{instance_id}`"))?;
            inst.runtime.bus.push_params(source_id, &pmap, ttl_ms);
            Ok(json!({ "status": "ok", "updated": pmap.len() }))
        }
        "expr.set" => {
            let instance_id = req_str(&params, "instance_id")?;
            let name = req_str(&params, "name")?;
            let weight = params
                .get("weight")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| anyhow!("missing numeric `weight`"))? as f32;
            let fade_ms = params
                .get("fade_ms")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32);
            let mut guard = scene.lock().unwrap();
            let inst = guard
                .models
                .get_mut(&instance_id)
                .ok_or_else(|| anyhow!("unknown instance `{instance_id}`"))?;
            let found = inst.runtime.bus.set_expression(&name, weight, fade_ms);
            if !found {
                return Err(anyhow!("unknown expression `{name}` on `{instance_id}`"));
            }
            Ok(json!({ "status": "ok", "instance_id": instance_id, "expression": name, "weight": weight }))
        }
        "inspect.render" => {
            let instance_id = params
                .get("instance_id")
                .and_then(|v| v.as_str())
                .map(String::from);
            let window_id = params
                .get("window_id")
                .and_then(|v| v.as_str())
                .map(String::from);
            let out_png = PathBuf::from(req_str(&params, "out_png")?);
            let width = params
                .get("width")
                .and_then(|v| v.as_u64())
                .unwrap_or(1024)
                .clamp(64, 4096) as u32;
            let height = params
                .get("height")
                .and_then(|v| v.as_u64())
                .unwrap_or(1024)
                .clamp(64, 4096) as u32;
            let mode_str = params
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("beauty");
            let (mode, zoom_400) = if mode_str == "400pct_zoom" {
                (RenderMode::Beauty, true)
            } else {
                (mode_str.parse::<RenderMode>()?, false)
            };
            let gt_image_path = params
                .get("gt_image_path")
                .and_then(|v| v.as_str())
                .map(String::from);
            let pose_params: Option<HashMap<String, f32>> = params
                .get("pose_params")
                .and_then(|v| v.as_object())
                .map(|obj| {
                    obj.iter()
                        .filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f as f32)))
                        .collect()
                });
            let bg_rgba = params
                .get("bg_rgba")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 4)
                .map(|a| {
                    [
                        a[0].as_u64().unwrap_or(255) as u8,
                        a[1].as_u64().unwrap_or(255) as u8,
                        a[2].as_u64().unwrap_or(255) as u8,
                        a[3].as_u64().unwrap_or(255) as u8,
                    ]
                });

            let (tx, rx) = oneshot::channel();
            {
                let mut guard = scene.lock().unwrap();
                guard.pending_inspects.push_back(InspectJob {
                    req: InspectRequest {
                        instance_id,
                        window_id,
                        pose_params,
                        mode,
                        zoom_400,
                        gt_image_path,
                        width,
                        height,
                        out_png,
                        bg_rgba,
                    },
                    reply: tx,
                });
            }
            let res = tokio::time::timeout(std::time::Duration::from_secs(15), rx)
                .await
                .map_err(|_| anyhow!("inspect.render timed out waiting for GPU thread"))?
                .map_err(|_| anyhow!("GPU thread dropped inspect channel"))??;
            Ok(serde_json::to_value(res)?)
        }
        "daemon.stats" => {
            let stats = scene.lock().unwrap().stats.clone();
            Ok(serde_json::to_value(stats)?)
        }
        other => Err(anyhow!("unknown RPC method `{other}`")),
    }
}

fn req_str(params: &Value, key: &str) -> Result<String> {
    params
        .get(key)
        .and_then(|v| v.as_str())
        .map(String::from)
        .ok_or_else(|| anyhow!("missing string parameter `{key}`"))
}
