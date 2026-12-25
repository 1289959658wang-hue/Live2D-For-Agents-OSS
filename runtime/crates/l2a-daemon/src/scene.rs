//! Multi-window, multi-model isolated scene state (1 window per model by default!).
//! Every model has its own isolated ParameterBus + PhysicsState + SmoothModelTransform,
//! and every window has its own independent SmoothWindowTransform, background, and live OS Surface.

use anyhow::{anyhow, Result};
use l2a_core::{L2aModel, ModelRuntime, SourceBinding};
use l2a_gpu::{HeadlessMetrics, RenderMode, SmoothModelTransform, SmoothWindowTransform};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TransformSpec {
    #[serde(default)]
    pub x: f32,
    #[serde(default)]
    pub y: f32,
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default)]
    pub rotation_deg: f32,
    #[serde(default)]
    pub z_order: i32,
}

fn default_scale() -> f32 {
    0.96
}

impl Default for TransformSpec {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            scale: 0.96,
            rotation_deg: 0.0,
            z_order: 0,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct WindowSpec {
    pub x: Option<f32>,
    pub y: Option<f32>,
    pub width: Option<f32>,
    pub height: Option<f32>,
    pub bg_rgba: Option<[u8; 4]>,
    pub title: Option<String>,
}

pub struct WindowConfigState {
    pub window_id: String,
    pub title: String,
    pub bg_rgba: [u8; 4],
    pub transform: SmoothWindowTransform,
    pub rpc_window_dirty: bool,
    pub title_dirty: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct WindowSummary {
    pub window_id: String,
    pub title: String,
    pub bg_rgba: [u8; 4],
    pub current: [f32; 4], // [x, y, width, height]
    pub target: [f32; 4],
    pub models: Vec<String>,
}

pub struct ModelInstance {
    pub instance_id: String,
    pub window_id: String,
    pub model_path: String,
    pub runtime: ModelRuntime,
    pub transform: SmoothModelTransform,
    pub default_transform: TransformSpec,
    pub gpu_generation: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstanceSummary {
    pub instance_id: String,
    pub window_id: String,
    pub model_path: String,
    pub model_id: String,
    pub transform_current: TransformSpec,
    pub transform_target: TransformSpec,
    pub sources: Vec<SourceBinding>,
    pub inverted_tris: usize,
    pub last_eval_us: u64,
    pub key_params: HashMap<String, f32>,
}

#[derive(Debug, Clone)]
pub struct InspectRequest {
    pub instance_id: Option<String>,
    pub window_id: Option<String>,
    pub pose_params: Option<HashMap<String, f32>>,
    pub mode: RenderMode,
    pub zoom_400: bool,
    pub gt_image_path: Option<String>,
    pub width: u32,
    pub height: u32,
    pub out_png: PathBuf,
    pub bg_rgba: Option<[u8; 4]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectResponse {
    pub out_png: String,
    pub metrics: HeadlessMetrics,
}

pub struct InspectJob {
    pub req: InspectRequest,
    pub reply: oneshot::Sender<Result<InspectResponse>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DaemonStats {
    pub gpu_adapter: String,
    pub gpu_backend: String,
    pub gpu_device_type: String,
    pub headless: bool,
    pub active_models: usize,
    pub active_windows: usize,
    pub fps: f32,
    pub avg_cpu_deform_ms: f32,
    pub avg_gpu_render_ms: f32,
    pub estimated_vram_mb: f32,
    pub frame_count: u64,
}

pub struct SceneState {
    pub models: HashMap<String, ModelInstance>,
    pub windows: HashMap<String, WindowConfigState>,
    pub window_order: Vec<String>,
    pub default_window_size: (f32, f32),
    pub default_bg_rgba: [u8; 4],
    pub asset_cache: HashMap<String, Arc<L2aModel>>,
    pub pending_inspects: VecDeque<InspectJob>,
    pub stats: DaemonStats,
    pub next_gpu_gen: u64,
}

pub type SharedScene = Arc<Mutex<SceneState>>;

impl SceneState {
    pub fn new(default_width: f32, default_height: f32, headless: bool) -> Self {
        Self {
            models: HashMap::new(),
            windows: HashMap::new(),
            window_order: Vec::new(),
            default_window_size: (default_width, default_height),
            default_bg_rgba: [24, 26, 32, 255],
            asset_cache: HashMap::new(),
            pending_inspects: VecDeque::new(),
            stats: DaemonStats {
                gpu_adapter: String::new(),
                gpu_backend: String::new(),
                gpu_device_type: String::new(),
                headless,
                active_models: 0,
                active_windows: 0,
                fps: 0.0,
                avg_cpu_deform_ms: 0.0,
                avg_gpu_render_ms: 0.0,
                estimated_vram_mb: 0.0,
                frame_count: 0,
            },
            next_gpu_gen: 1,
        }
    }

    pub fn load_or_cached_model(&mut self, path: &str, force_reload: bool) -> Result<Arc<L2aModel>> {
        let key = std::fs::canonicalize(path)
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|_| path.to_string());
        if !force_reload {
            if let Some(cached) = self.asset_cache.get(&key) {
                return Ok(Arc::clone(cached));
            }
        }
        let loaded = Arc::new(L2aModel::load(path)?);
        self.asset_cache.insert(key, Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Ensure a logical window exists (staggering initial positions cleanly side-by-side).
    pub fn ensure_window(&mut self, window_id: &str, spec: Option<&WindowSpec>) {
        if let Some(existing) = self.windows.get_mut(window_id) {
            if let Some(s) = spec {
                let mut moved = false;
                if let Some(x) = s.x {
                    existing.transform.x.set_target(x);
                    moved = true;
                }
                if let Some(y) = s.y {
                    existing.transform.y.set_target(y);
                    moved = true;
                }
                if let Some(w) = s.width {
                    existing.transform.width.set_target(w.clamp(240.0, 3840.0));
                    moved = true;
                }
                if let Some(h) = s.height {
                    existing.transform.height.set_target(h.clamp(240.0, 2160.0));
                    moved = true;
                }
                if moved {
                    existing.rpc_window_dirty = true;
                }
                if let Some(bg) = s.bg_rgba {
                    existing.bg_rgba = bg;
                }
                if let Some(ref title) = s.title {
                    existing.title = title.clone();
                    existing.title_dirty = true;
                }
            }
            return;
        }

        let idx = self.window_order.len() as f32;
        let w = spec
            .and_then(|s| s.width)
            .unwrap_or(self.default_window_size.0)
            .clamp(240.0, 3840.0);
        let h = spec
            .and_then(|s| s.height)
            .unwrap_or(self.default_window_size.1)
            .clamp(240.0, 2160.0);
        let x = spec.and_then(|s| s.x).unwrap_or(90.0 + idx * (w + 36.0));
        let y = spec.and_then(|s| s.y).unwrap_or(70.0);
        let bg = spec.and_then(|s| s.bg_rgba).unwrap_or(self.default_bg_rgba);
        let title = spec
            .and_then(|s| s.title.clone())
            .unwrap_or_else(|| format!("Live2D-For-Agents — {window_id}"));

        self.windows.insert(
            window_id.to_string(),
            WindowConfigState {
                window_id: window_id.to_string(),
                title,
                bg_rgba: bg,
                transform: SmoothWindowTransform::new(x, y, w, h),
                rpc_window_dirty: false,
                title_dirty: false,
            },
        );
        self.window_order.push(window_id.to_string());
        self.stats.active_windows = self.windows.len();
    }

    /// Spawn a model instance. Defaults to **1 independent window per model** (`window_id = instance_id`)!
    pub fn spawn_model(
        &mut self,
        instance_id: String,
        model_path: String,
        window_id: Option<String>,
        window_spec: Option<WindowSpec>,
        transform_spec: TransformSpec,
        sources: Vec<SourceBinding>,
    ) -> Result<String> {
        if self.models.contains_key(&instance_id) {
            return Err(anyhow!("instance `{instance_id}` already exists"));
        }
        let wid = window_id.unwrap_or_else(|| instance_id.clone());
        let model = self.load_or_cached_model(&model_path, false)?;
        let mut runtime = ModelRuntime::new(model);
        for s in sources {
            runtime.bus.bind_source(s);
        }
        self.ensure_window(&wid, window_spec.as_ref());

        let transform = SmoothModelTransform::new(
            transform_spec.x,
            transform_spec.y,
            transform_spec.scale,
            transform_spec.rotation_deg,
            transform_spec.z_order,
        );
        let gen = self.next_gpu_gen;
        self.next_gpu_gen += 1;
        self.models.insert(
            instance_id.clone(),
            ModelInstance {
                instance_id,
                window_id: wid.clone(),
                model_path,
                runtime,
                transform,
                default_transform: transform_spec,
                gpu_generation: gen,
            },
        );
        self.stats.active_models = self.models.len();
        self.stats.active_windows = self.windows.len();
        Ok(wid)
    }

    pub fn reload_model(&mut self, instance_id: &str, new_path: Option<String>) -> Result<()> {
        let path = {
            let inst = self
                .models
                .get(instance_id)
                .ok_or_else(|| anyhow!("unknown instance `{instance_id}`"))?;
            new_path.unwrap_or_else(|| inst.model_path.clone())
        };
        let model = self.load_or_cached_model(&path, true)?;
        let gen = self.next_gpu_gen;
        self.next_gpu_gen += 1;
        let inst = self
            .models
            .get_mut(instance_id)
            .ok_or_else(|| anyhow!("unknown instance `{instance_id}`"))?;
        let old_sources = inst.runtime.bus.list_sources();
        let mut rt = ModelRuntime::new(model);
        for s in old_sources {
            rt.bus.bind_source(s);
        }
        inst.model_path = path;
        inst.runtime = rt;
        inst.gpu_generation = gen;
        Ok(())
    }

    /// Despawn a model instance and automatically close its window if no other model shares that `window_id`.
    pub fn despawn_model(&mut self, instance_id: &str) -> bool {
        let Some(removed) = self.models.remove(instance_id) else {
            return false;
        };
        let wid = removed.window_id;
        let still_used = self.models.values().any(|m| m.window_id == wid);
        if !still_used {
            self.windows.remove(&wid);
            self.window_order.retain(|x| x != &wid);
        }
        self.stats.active_models = self.models.len();
        self.stats.active_windows = self.windows.len();
        true
    }

    /// Close a specific OS window and return all `instance_id`s that belonged to it (so their sources can be stopped).
    pub fn close_window(&mut self, window_id: &str) -> Vec<String> {
        let ids: Vec<String> = self
            .models
            .values()
            .filter(|m| m.window_id == window_id)
            .map(|m| m.instance_id.clone())
            .collect();
        for id in &ids {
            self.models.remove(id);
        }
        self.windows.remove(window_id);
        self.window_order.retain(|x| x != window_id);
        self.stats.active_models = self.models.len();
        self.stats.active_windows = self.windows.len();
        ids
    }

    pub fn step_all(&mut self, dt_sec: f32) -> f32 {
        let mut total_eval_us = 0u64;
        for inst in self.models.values_mut() {
            inst.transform.step(dt_sec);
            let pose = inst.runtime.step(dt_sec);
            total_eval_us += pose.eval_us;
        }
        total_eval_us as f32 / 1000.0
    }

    /// Hit-test cursor in NDC `[-1..1]` strictly among models assigned to `window_id`.
    pub fn pick_model_in_window(
        &self,
        window_id: &str,
        ndc_x: f32,
        ndc_y: f32,
        viewport_aspect: f32,
    ) -> Option<String> {
        let mut ordered: Vec<&ModelInstance> = self
            .models
            .values()
            .filter(|m| m.window_id == window_id)
            .collect();
        if ordered.is_empty() {
            return None;
        }
        // Fast path for the 1-window-1-model standard case: always pan/zoom this window's model smoothly!
        if ordered.len() == 1 {
            return Some(ordered[0].instance_id.clone());
        }
        ordered.sort_by_key(|m| m.transform.z_order);

        for inst in ordered.iter().rev() {
            let cw = inst.runtime.model.manifest.canvas.width as f32;
            let ch = inst.runtime.model.manifest.canvas.height as f32;
            let s = inst.transform.scale.current.max(1e-4);
            let rot = -inst.transform.rotation_deg.current.to_radians();
            let (sr, cr) = rot.sin_cos();

            let dx = (ndc_x - inst.transform.x.current) * viewport_aspect.max(0.05);
            let dy = ndc_y - inst.transform.y.current;
            let rel_x = (cr * dx - sr * dy) / s;
            let rel_y = (sr * dx + cr * dy) / s;
            let px = rel_x * (ch * 0.5) + cw * 0.5;
            let py = ch * 0.5 - rel_y * (ch * 0.5);

            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for &[vx, vy] in &inst.runtime.pose.xy {
                if vx < min_x { min_x = vx; }
                if vx > max_x { max_x = vx; }
                if vy < min_y { min_y = vy; }
                if vy > max_y { max_y = vy; }
            }
            if px >= min_x && px <= max_x && py >= min_y && py <= max_y {
                return Some(inst.instance_id.clone());
            }
        }

        let mut best: Option<(f32, String)> = None;
        for inst in &ordered {
            let d2 = (ndc_x - inst.transform.x.current).powi(2)
                + (ndc_y - inst.transform.y.current).powi(2);
            if best.as_ref().map_or(true, |(bd, _)| d2 < *bd) {
                best = Some((d2, inst.instance_id.clone()));
            }
        }
        best.map(|(_, id)| id)
    }

    pub fn summaries(&self) -> Vec<InstanceSummary> {
        let mut out: Vec<InstanceSummary> = self
            .models
            .values()
            .map(|m| {
                let mut key_params = HashMap::new();
                for k in [
                    "ParamAngleX",
                    "ParamAngleY",
                    "ParamAngleZ",
                    "ParamEyeLOpen",
                    "ParamEyeROpen",
                    "ParamMouthOpenY",
                    "ParamMouthForm",
                    "ParamVowelA",
                    "ParamBreath",
                ] {
                    if let Some(&v) = m.runtime.bus.resolved().get(k) {
                        key_params.insert(k.to_string(), v);
                    }
                }
                InstanceSummary {
                    instance_id: m.instance_id.clone(),
                    window_id: m.window_id.clone(),
                    model_path: m.model_path.clone(),
                    model_id: m.runtime.model.manifest.model_id.clone(),
                    transform_current: TransformSpec {
                        x: m.transform.x.current,
                        y: m.transform.y.current,
                        scale: m.transform.scale.current,
                        rotation_deg: m.transform.rotation_deg.current,
                        z_order: m.transform.z_order,
                    },
                    transform_target: TransformSpec {
                        x: m.transform.x.target,
                        y: m.transform.y.target,
                        scale: m.transform.scale.target,
                        rotation_deg: m.transform.rotation_deg.target,
                        z_order: m.transform.z_order,
                    },
                    sources: m.runtime.bus.list_sources(),
                    inverted_tris: m.runtime.pose.inverted_tris,
                    last_eval_us: m.runtime.pose.eval_us,
                    key_params,
                }
            })
            .collect();
        out.sort_by(|a, b| a.instance_id.cmp(&b.instance_id));
        out
    }

    pub fn window_summaries(&self) -> Vec<WindowSummary> {
        self.window_order
            .iter()
            .filter_map(|wid| self.windows.get(wid))
            .map(|w| {
                let mut models: Vec<String> = self
                    .models
                    .values()
                    .filter(|m| m.window_id == w.window_id)
                    .map(|m| m.instance_id.clone())
                    .collect();
                models.sort();
                WindowSummary {
                    window_id: w.window_id.clone(),
                    title: w.title.clone(),
                    bg_rgba: w.bg_rgba,
                    current: [
                        w.transform.x.current,
                        w.transform.y.current,
                        w.transform.width.current,
                        w.transform.height.current,
                    ],
                    target: [
                        w.transform.x.target,
                        w.transform.y.target,
                        w.transform.width.target,
                        w.transform.height.target,
                    ],
                    models,
                }
            })
            .collect()
    }
}
