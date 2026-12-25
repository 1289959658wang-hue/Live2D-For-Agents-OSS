//! Zero-Authoring-GUI True Multi-Window Smooth Critically-Damped Viewport (`winit 0.30` + `wgpu 24`)
//! AND Headless GPU Daemon Loop.
//!
//! Architecture: **1 independent OS window per model by default** (sharing ONE `GpuContext`,
//! ONE `SceneRenderer`, and ONE deduplicated `Arc<ModelSharedGpu>` atlas -> 32 MB total VRAM even
//! with 2+ live Echo windows simultaneously on Intel iGPU!).
//!
//! Per-window smooth critically-damped controls (ZERO instant jumps!):
//! - Left-drag: smoothly pan the model inside that window
//! - Scroll wheel: smoothly zoom the model anchored to the cursor point
//! - Right-drag: smoothly glide that OS window's position (raw DeviceEvent::MouseMotion -> zero feedback jitter!)
//! - Ctrl + Scroll (or Alt + Scroll): smoothly resize that OS window centered on itself
//! - R key: smoothly glide that window's model back to default framing
//! - Esc / Close button: close that window cleanly (exits daemon when the last window closes)

use crate::scene::{InspectResponse, SceneState, SharedScene};
use crate::sources::SharedSourceManager;
use anyhow::{anyhow, Context, Result};
use l2a_core::ModelRuntime;
use l2a_gpu::renderer::ModelSharedGpu;
use l2a_gpu::{GpuContext, GpuPreference, ModelGpuResources, ModelRenderItem, RenderMode, SceneRenderer};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

/// Maintains GPU resources for all spawned instances, deduplicating 32MB atlases across identical `.l2a` models!
struct GpuSceneCache {
    instances: HashMap<String, (u64, ModelGpuResources)>,
    shared_by_ptr: HashMap<usize, Arc<ModelSharedGpu>>,
}

impl GpuSceneCache {
    fn new() -> Self {
        Self {
            instances: HashMap::new(),
            shared_by_ptr: HashMap::new(),
        }
    }

    fn sync(&mut self, gpu: &GpuContext, renderer: &SceneRenderer, scene: &SceneState) -> f32 {
        self.instances.retain(|id, _| scene.models.contains_key(id));

        for (id, inst) in &scene.models {
            let needs_upload = match self.instances.get(id) {
                Some((gen, _)) => *gen != inst.gpu_generation,
                None => true,
            };
            if needs_upload {
                let ptr_key = Arc::as_ptr(&inst.runtime.model) as usize;
                let res = if let Some(shared) = self.shared_by_ptr.get(&ptr_key) {
                    Ok(ModelGpuResources::from_shared(
                        gpu,
                        Arc::clone(shared),
                        &inst.runtime.model.rest_xy,
                    ))
                } else {
                    ModelGpuResources::upload_new(gpu, renderer, &inst.runtime.model).map(|r| {
                        self.shared_by_ptr.insert(ptr_key, Arc::clone(&r.shared));
                        r
                    })
                };
                if let Ok(r) = res {
                    self.instances.insert(id.clone(), (inst.gpu_generation, r));
                }
            }
        }

        let active_ptrs: HashSet<usize> = scene
            .models
            .values()
            .map(|m| Arc::as_ptr(&m.runtime.model) as usize)
            .collect();
        self.shared_by_ptr.retain(|k, _| active_ptrs.contains(k));

        let total_bytes: u64 = self
            .shared_by_ptr
            .values()
            .map(|s| s.estimated_vram_bytes)
            .sum::<u64>()
            + (self.instances.len() as u64) * 32 * 1024;
        (total_bytes as f64 / (1024.0 * 1024.0)) as f32
    }

    fn drain_inspects(
        &mut self,
        gpu: &GpuContext,
        renderer: &mut SceneRenderer,
        scene: &mut SceneState,
    ) {
        while let Some(job) = scene.pending_inspects.pop_front() {
            let res = self.execute_inspect(gpu, renderer, scene, &job.req);
            let _ = job.reply.send(res);
        }
    }

    fn execute_inspect(
        &mut self,
        gpu: &GpuContext,
        renderer: &mut SceneRenderer,
        scene: &SceneState,
        req: &crate::scene::InspectRequest,
    ) -> Result<InspectResponse> {
        let gt_img = if let Some(ref p) = req.gt_image_path {
            Some(
                image::open(p)
                    .with_context(|| format!("failed to open gt_image_path `{p}`"))?
                    .to_rgba8(),
            )
        } else {
            None
        };

        let default_bg = req
            .window_id
            .as_ref()
            .and_then(|wid| scene.windows.get(wid))
            .map(|w| w.bg_rgba)
            .or_else(|| {
                req.instance_id
                    .as_ref()
                    .and_then(|iid| scene.models.get(iid))
                    .and_then(|m| scene.windows.get(&m.window_id))
                    .map(|w| w.bg_rgba)
            })
            .unwrap_or(scene.default_bg_rgba);

        let bg = req.bg_rgba.unwrap_or_else(|| {
            if req.instance_id.is_some() && req.pose_params.is_some() {
                [255, 255, 255, 255]
            } else {
                default_bg
            }
        });

        let (img, metrics) = if let Some(ref target_id) = req.instance_id {
            let inst = scene
                .models
                .get(target_id)
                .ok_or_else(|| anyhow!("unknown instance `{target_id}`"))?;
            let (_, gpu_res) = self
                .instances
                .get(target_id)
                .ok_or_else(|| anyhow!("GPU resources not ready for `{target_id}`"))?;

            let temp_pose;
            let pose_ref = if let Some(ref pp) = req.pose_params {
                let mut rt = ModelRuntime::new(Arc::clone(&inst.runtime.model));
                temp_pose = rt.evaluate_explicit(pp, &HashMap::new()).clone();
                &temp_pose
            } else {
                &inst.runtime.pose
            };

            let roi_px = if req.zoom_400 {
                let r = inst.runtime.model.manifest.canvas.roi_sq;
                let rw = (r[2] - r[0]) as f32;
                let rh = (r[3] - r[1]) as f32;
                Some([
                    r[0] as f32 + rw * 0.14,
                    r[1] as f32 + rh * 0.08,
                    r[2] as f32 - rw * 0.14,
                    r[3] as f32 - rh * 0.22,
                ])
            } else if req.pose_params.is_some() || req.gt_image_path.is_some() {
                let r = inst.runtime.model.manifest.canvas.roi_sq;
                Some([r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32])
            } else {
                None
            };

            let item = ModelRenderItem {
                model: &inst.runtime.model,
                pose: pose_ref,
                gpu: gpu_res,
                offset_ndc: [inst.transform.x.current, inst.transform.y.current],
                scale: inst.transform.scale.current,
                rotation_deg: inst.transform.rotation_deg.current,
                z_order: inst.transform.z_order,
                roi_px,
            };
            renderer.render_headless_rgba(
                gpu,
                req.width,
                req.height,
                bg,
                req.mode,
                &[item],
                gt_img.as_ref(),
            )?
        } else {
            // Render either all models in a specific `window_id` OR all models across the scene!
            let mut items = Vec::with_capacity(scene.models.len());
            for (id, inst) in &scene.models {
                if let Some(ref wid) = req.window_id {
                    if &inst.window_id != wid {
                        continue;
                    }
                }
                if let Some((_, gpu_res)) = self.instances.get(id) {
                    items.push(ModelRenderItem {
                        model: &inst.runtime.model,
                        pose: &inst.runtime.pose,
                        gpu: gpu_res,
                        offset_ndc: [inst.transform.x.current, inst.transform.y.current],
                        scale: inst.transform.scale.current,
                        rotation_deg: inst.transform.rotation_deg.current,
                        z_order: inst.transform.z_order,
                        roi_px: None,
                    });
                }
            }
            renderer.render_headless_rgba(
                gpu,
                req.width,
                req.height,
                bg,
                req.mode,
                &items,
                gt_img.as_ref(),
            )?
        };

        if let Some(parent) = req.out_png.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        img.save(&req.out_png)
            .with_context(|| format!("failed to save inspect PNG `{}`", req.out_png.display()))?;

        Ok(InspectResponse {
            out_png: req.out_png.to_string_lossy().to_string(),
            metrics,
        })
    }
}

/// Run in headless daemon mode (no OS windows; full 60Hz ParameterBus + Physics + smooth window state + GPU `inspect.render`).
pub fn run_headless_loop(
    gpu_pref: GpuPreference,
    scene: SharedScene,
    auto_exit_ms: Option<u64>,
) -> Result<()> {
    let gpu = GpuContext::new(gpu_pref, None)?;
    eprintln!(
        "[l2a-daemon] headless GPU ready: {} ({} / {})",
        gpu.adapter_name, gpu.backend_name, gpu.device_type
    );
    let mut renderer = SceneRenderer::new(&gpu);
    let mut cache = GpuSceneCache::new();
    {
        let mut guard = scene.lock().unwrap();
        guard.stats.gpu_adapter = gpu.adapter_name.clone();
        guard.stats.gpu_backend = gpu.backend_name.clone();
        guard.stats.gpu_device_type = gpu.device_type.clone();
    }

    let start = Instant::now();
    let mut last_tick = Instant::now();
    let mut fps_ema = 60.0f32;
    let mut cpu_ema = 0.0f32;

    loop {
        if let Some(ms) = auto_exit_ms {
            if start.elapsed() >= Duration::from_millis(ms) {
                break;
            }
        }
        let now = Instant::now();
        let dt = now.duration_since(last_tick).as_secs_f32().clamp(0.001, 0.05);
        last_tick = now;

        {
            let mut guard = scene.lock().unwrap();
            for win in guard.windows.values_mut() {
                win.transform.step(dt);
                win.rpc_window_dirty = false;
            }
            let cpu_ms = guard.step_all(dt);
            let vram_mb = cache.sync(&gpu, &renderer, &guard);
            cache.drain_inspects(&gpu, &mut renderer, &mut guard);

            fps_ema = fps_ema * 0.92 + (1.0 / dt) * 0.08;
            cpu_ema = cpu_ema * 0.90 + cpu_ms * 0.10;
            guard.stats.fps = fps_ema;
            guard.stats.avg_cpu_deform_ms = cpu_ema;
            guard.stats.estimated_vram_mb = vram_mb;
            guard.stats.frame_count += 1;
        }

        std::thread::sleep(Duration::from_millis(12));
    }
    Ok(())
}

struct LiveWindow {
    window_id: String,
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    cursor_px: [f32; 2],
    modifiers: ModifiersState,
    left_dragging_model: Option<String>,
    right_dragging_window: bool,
    window_animating: bool,
    last_applied_win_pos: [i32; 2],
    last_applied_win_size: [u32; 2],
}

impl LiveWindow {
    fn cursor_ndc(&self) -> ([f32; 2], f32) {
        let w = self.surface_config.width.max(1) as f32;
        let h = self.surface_config.height.max(1) as f32;
        let nx = (self.cursor_px[0] / w) * 2.0 - 1.0;
        let ny = 1.0 - (self.cursor_px[1] / h) * 2.0;
        ([nx, ny], w / h)
    }

    fn sync_transform_from_os(&mut self, scene: &SharedScene) {
        let size = self.window.inner_size();
        let pos = self
            .window
            .outer_position()
            .unwrap_or(PhysicalPosition::new(100, 80));
        let mut guard = scene.lock().unwrap();
        if let Some(w) = guard.windows.get_mut(&self.window_id) {
            w.transform.x.snap(pos.x as f32);
            w.transform.y.snap(pos.y as f32);
            w.transform.width.snap(size.width.max(240) as f32);
            w.transform.height.snap(size.height.max(240) as f32);
        }
        self.last_applied_win_pos = [pos.x, pos.y];
        self.last_applied_win_size = [size.width, size.height];
    }
}

/// True Multi-Window Live Smooth Critically-Damped Viewport (`winit 0.30` + `wgpu 24`).
struct MultiViewportApp {
    gpu_pref: GpuPreference,
    scene: SharedScene,
    sources: SharedSourceManager,
    auto_exit_ms: Option<u64>,
    start_time: Instant,

    gpu: Option<GpuContext>,
    renderer: Option<SceneRenderer>,
    cache: GpuSceneCache,

    windows: HashMap<String, LiveWindow>,
    id_to_logical: HashMap<WindowId, String>,

    last_sim_tick: Instant,
    fps_ema: f32,
    cpu_ema: f32,
    gpu_ema: f32,
}

impl MultiViewportApp {
    fn new(
        gpu_pref: GpuPreference,
        scene: SharedScene,
        sources: SharedSourceManager,
        auto_exit_ms: Option<u64>,
    ) -> Self {
        Self {
            gpu_pref,
            scene,
            sources,
            auto_exit_ms,
            start_time: Instant::now(),
            gpu: None,
            renderer: None,
            cache: GpuSceneCache::new(),
            windows: HashMap::new(),
            id_to_logical: HashMap::new(),
            last_sim_tick: Instant::now(),
            fps_ema: 60.0,
            cpu_ema: 0.0,
            gpu_ema: 0.0,
        }
    }

    fn create_live_window(
        &mut self,
        event_loop: &ActiveEventLoop,
        wid: &str,
        title: String,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    ) -> Result<()> {
        let attrs = Window::default_attributes()
            .with_title(title)
            .with_inner_size(PhysicalSize::new(w.max(240), h.max(240)))
            .with_position(PhysicalPosition::new(x, y))
            .with_transparent(false)
            .with_resizable(true);
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .with_context(|| format!("failed to create OS window `{wid}`"))?,
        );
        let os_id = window.id();

        let surface = if let Some(ref gpu) = self.gpu {
            gpu.instance
                .create_surface(Arc::clone(&window))
                .with_context(|| format!("failed to create wgpu surface for `{wid}`"))?
        } else {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
                ..Default::default()
            });
            let surf = instance
                .create_surface(Arc::clone(&window))
                .with_context(|| format!("failed to create primary wgpu surface for `{wid}`"))?;
            let gpu = GpuContext::from_instance(instance, self.gpu_pref, Some(&surf))?;
            eprintln!(
                "[l2a-daemon] shared multi-window GPU ready: {} ({} / {})",
                gpu.adapter_name, gpu.backend_name, gpu.device_type
            );
            {
                let mut g = self.scene.lock().unwrap();
                g.stats.gpu_adapter = gpu.adapter_name.clone();
                g.stats.gpu_backend = gpu.backend_name.clone();
                g.stats.gpu_device_type = gpu.device_type.clone();
            }
            let renderer = SceneRenderer::new(&gpu);
            self.gpu = Some(gpu);
            self.renderer = Some(renderer);
            surf
        };

        let gpu = self.gpu.as_ref().unwrap();
        let renderer = self.renderer.as_mut().unwrap();
        let caps = surface.get_capabilities(&gpu.adapter);

        // Non-sRGB surface preserves exact premultiplied sRGB atlas color parity!
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .or_else(|| caps.formats.iter().copied().find(|f| !f.is_srgb()))
            .unwrap_or(caps.formats[0]);

        // Mailbox avoids multi-window VSync lockstep halving while keeping tear-free presentation!
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };

        let sz = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: sz.width.max(1),
            height: sz.height.max(1),
            present_mode,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &config);
        renderer.ensure_format_pipelines(&gpu.device, format);

        let pos = window
            .outer_position()
            .unwrap_or(PhysicalPosition::new(x, y));

        let lw = LiveWindow {
            window_id: wid.to_string(),
            window,
            surface,
            surface_config: config,
            cursor_px: [0.0, 0.0],
            modifiers: ModifiersState::empty(),
            left_dragging_model: None,
            right_dragging_window: false,
            window_animating: false,
            last_applied_win_pos: [pos.x, pos.y],
            last_applied_win_size: [sz.width, sz.height],
        };
        eprintln!(
            "[l2a-daemon] opened live window `{wid}` ({}x{} @ {},{}) [present={:?}]",
            sz.width, sz.height, pos.x, pos.y, present_mode
        );
        self.id_to_logical.insert(os_id, wid.to_string());
        self.windows.insert(wid.to_string(), lw);
        Ok(())
    }

    /// Reconcile OS windows against `scene.windows` (supports dynamic runtime spawn/despawn via RPC!).
    fn sync_os_windows(&mut self, event_loop: &ActiveEventLoop) {
        let (desired_ids, to_create): (HashSet<String>, Vec<(String, String, i32, i32, u32, u32)>) = {
            let g = self.scene.lock().unwrap();
            let desired: HashSet<String> = g.windows.keys().cloned().collect();
            let mut create = Vec::new();
            for wid in &g.window_order {
                if !self.windows.contains_key(wid) {
                    if let Some(w) = g.windows.get(wid) {
                        create.push((
                            wid.clone(),
                            w.title.clone(),
                            w.transform.x.current.round() as i32,
                            w.transform.y.current.round() as i32,
                            w.transform.width.current.round().max(240.0) as u32,
                            w.transform.height.current.round().max(240.0) as u32,
                        ));
                    }
                }
            }
            (desired, create)
        };

        // Close OS windows whose logical window_id was despawned
        let to_remove: Vec<String> = self
            .windows
            .keys()
            .filter(|wid| !desired_ids.contains(*wid))
            .cloned()
            .collect();
        for wid in to_remove {
            if let Some(lw) = self.windows.remove(&wid) {
                self.id_to_logical.remove(&lw.window.id());
                eprintln!("[l2a-daemon] closed live window `{wid}`");
            }
        }

        // Open new OS windows for newly spawned models
        for (wid, title, x, y, w, h) in to_create {
            if let Err(e) = self.create_live_window(event_loop, &wid, title, x, y, w, h) {
                eprintln!("[l2a-daemon] error creating window `{wid}`: {e:#}");
            }
        }
    }

    /// Advance simulation ONCE per frame tick (across all models & all smooth windows), then request redraw on every live window.
    fn tick_simulation_once(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(ms) = self.auto_exit_ms {
            if self.start_time.elapsed() >= Duration::from_millis(ms) {
                event_loop.exit();
                return;
            }
        }

        self.sync_os_windows(event_loop);

        let now = Instant::now();
        let dt = now
            .duration_since(self.last_sim_tick)
            .as_secs_f32()
            .clamp(0.001, 0.05);
        if dt < 0.004 {
            return;
        }
        self.last_sim_tick = now;

        // Collect per-window OS move/resize/title updates without holding scene lock across winit calls!
        let mut os_updates: Vec<(
            String,
            Option<PhysicalSize<u32>>,
            Option<PhysicalPosition<i32>>,
            Option<String>,
        )> = Vec::new();

        {
            let mut guard = self.scene.lock().unwrap();
            for (wid, lw) in self.windows.iter_mut() {
                if let Some(wc) = guard.windows.get_mut(wid) {
                    if wc.rpc_window_dirty {
                        lw.window_animating = true;
                        wc.rpc_window_dirty = false;
                    }
                    let mut size_opt = None;
                    let mut pos_opt = None;
                    if lw.window_animating || lw.right_dragging_window {
                        let moving = wc.transform.step(dt);
                        let px = wc.transform.x.current.round() as i32;
                        let py = wc.transform.y.current.round() as i32;
                        let pw = wc.transform.width.current.round().clamp(240.0, 3840.0) as u32;
                        let ph = wc.transform.height.current.round().clamp(240.0, 2160.0) as u32;
                        if [px, py] != lw.last_applied_win_pos {
                            lw.last_applied_win_pos = [px, py];
                            pos_opt = Some(PhysicalPosition::new(px, py));
                        }
                        if [pw, ph] != lw.last_applied_win_size {
                            lw.last_applied_win_size = [pw, ph];
                            size_opt = Some(PhysicalSize::new(pw, ph));
                        }
                        if !moving && !lw.right_dragging_window {
                            lw.window_animating = false;
                        }
                    }
                    let title_opt = if wc.title_dirty {
                        wc.title_dirty = false;
                        Some(wc.title.clone())
                    } else {
                        None
                    };
                    if size_opt.is_some() || pos_opt.is_some() || title_opt.is_some() {
                        os_updates.push((wid.clone(), size_opt, pos_opt, title_opt));
                    }
                }
            }

            let cpu_ms = guard.step_all(dt);
            if let (Some(gpu), Some(renderer)) = (self.gpu.as_ref(), self.renderer.as_mut()) {
                let vram_mb = self.cache.sync(gpu, renderer, &guard);
                self.cache.drain_inspects(gpu, renderer, &mut guard);
                guard.stats.estimated_vram_mb = vram_mb;
            }

            self.fps_ema = self.fps_ema * 0.92 + (1.0 / dt) * 0.08;
            self.cpu_ema = self.cpu_ema * 0.90 + cpu_ms * 0.10;
            guard.stats.fps = self.fps_ema;
            guard.stats.avg_cpu_deform_ms = self.cpu_ema;
            guard.stats.avg_gpu_render_ms = self.gpu_ema;
            guard.stats.active_windows = self.windows.len();
            guard.stats.frame_count += 1;
        }

        for (wid, sz_opt, pos_opt, title_opt) in os_updates {
            if let Some(lw) = self.windows.get(&wid) {
                if let Some(title) = title_opt {
                    lw.window.set_title(&title);
                }
                if let Some(sz) = sz_opt {
                    let _ = lw.window.request_inner_size(sz);
                }
                if let Some(pos) = pos_opt {
                    lw.window.set_outer_position(pos);
                }
            }
        }

        for lw in self.windows.values() {
            lw.window.request_redraw();
        }
    }

    fn render_window(&mut self, wid: &str) {
        let (Some(gpu), Some(renderer)) = (self.gpu.as_ref(), self.renderer.as_mut()) else {
            return;
        };
        let Some(lw) = self.windows.get_mut(wid) else {
            return;
        };
        if lw.surface_config.width == 0 || lw.surface_config.height == 0 {
            return;
        }

        let t_gpu = Instant::now();
        let frame = match lw.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                lw.surface.configure(&gpu.device, &lw.surface_config);
                return;
            }
            Err(wgpu::SurfaceError::Timeout) => return,
            Err(e) => {
                eprintln!("[l2a-daemon] surface error on `{wid}`: {e:?}");
                return;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        {
            let guard = self.scene.lock().unwrap();
            let bg_rgba = guard
                .windows
                .get(wid)
                .map(|w| w.bg_rgba)
                .unwrap_or(guard.default_bg_rgba);
            let mut items = Vec::new();
            for (id, inst) in &guard.models {
                if inst.window_id != wid {
                    continue;
                }
                if let Some((_, gpu_res)) = self.cache.instances.get(id) {
                    items.push(ModelRenderItem {
                        model: &inst.runtime.model,
                        pose: &inst.runtime.pose,
                        gpu: gpu_res,
                        offset_ndc: [inst.transform.x.current, inst.transform.y.current],
                        scale: inst.transform.scale.current,
                        rotation_deg: inst.transform.rotation_deg.current,
                        z_order: inst.transform.z_order,
                        roi_px: None,
                    });
                }
            }
            renderer.render_models_to_view(
                gpu,
                &view,
                lw.surface_config.format,
                lw.surface_config.width,
                lw.surface_config.height,
                bg_rgba,
                RenderMode::Beauty,
                &items,
            );
        }
        frame.present();
        let gpu_ms = t_gpu.elapsed().as_secs_f32() * 1000.0;
        self.gpu_ema = self.gpu_ema * 0.90 + gpu_ms * 0.10;
    }

    fn close_logical_window(&mut self, event_loop: &ActiveEventLoop, wid: &str) {
        let removed_instances = {
            let mut g = self.scene.lock().unwrap();
            g.close_window(wid)
        };
        for iid in removed_instances {
            self.sources.stop_all_for_instance(&iid);
        }
        if let Some(lw) = self.windows.remove(wid) {
            self.id_to_logical.remove(&lw.window.id());
            eprintln!("[l2a-daemon] user closed window `{wid}`");
        }
        if self.windows.is_empty() {
            event_loop.exit();
        }
    }
}

impl ApplicationHandler for MultiViewportApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        // If daemon started with zero initial models, create one default standby window so GPU initializes immediately
        {
            let mut g = self.scene.lock().unwrap();
            if g.windows.is_empty() {
                g.ensure_window("main", None);
            }
        }
        self.sync_os_windows(event_loop);
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            // Only whichever window is currently right-dragged glides smoothly!
            let dragging_wid = self
                .windows
                .values()
                .find(|lw| lw.right_dragging_window)
                .map(|lw| lw.window_id.clone());
            if let Some(wid) = dragging_wid {
                if let Some(lw) = self.windows.get_mut(&wid) {
                    lw.window_animating = true;
                }
                let mut g = self.scene.lock().unwrap();
                if let Some(w) = g.windows.get_mut(&wid) {
                    w.transform.move_by(dx as f32, dy as f32);
                }
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(wid) = self.id_to_logical.get(&window_id).cloned() else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => {
                self.close_logical_window(event_loop, &wid);
            }
            WindowEvent::ModifiersChanged(m) => {
                if let Some(lw) = self.windows.get_mut(&wid) {
                    lw.modifiers = m.state();
                }
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    let animating = if let Some(lw) = self.windows.get_mut(&wid) {
                        if let Some(gpu) = self.gpu.as_ref() {
                            lw.surface_config.width = new_size.width;
                            lw.surface_config.height = new_size.height;
                            lw.surface.configure(&gpu.device, &lw.surface_config);
                        }
                        if !lw.window_animating {
                            lw.last_applied_win_size = [new_size.width, new_size.height];
                        }
                        lw.window_animating
                    } else {
                        false
                    };
                    if !animating {
                        let mut g = self.scene.lock().unwrap();
                        if let Some(w) = g.windows.get_mut(&wid) {
                            w.transform.width.snap(new_size.width as f32);
                            w.transform.height.snap(new_size.height as f32);
                        }
                    }
                }
            }
            WindowEvent::Moved(pos) => {
                let ignore = self
                    .windows
                    .get(&wid)
                    .map(|lw| lw.window_animating || lw.right_dragging_window)
                    .unwrap_or(false);
                if !ignore {
                    if let Some(lw) = self.windows.get_mut(&wid) {
                        lw.last_applied_win_pos = [pos.x, pos.y];
                    }
                    let mut g = self.scene.lock().unwrap();
                    if let Some(w) = g.windows.get_mut(&wid) {
                        w.transform.x.snap(pos.x as f32);
                        w.transform.y.snap(pos.y as f32);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let mut pan_req: Option<(String, f32, f32)> = None;
                if let Some(lw) = self.windows.get_mut(&wid) {
                    let nx = position.x as f32;
                    let ny = position.y as f32;
                    let dx = nx - lw.cursor_px[0];
                    let dy = ny - lw.cursor_px[1];
                    lw.cursor_px = [nx, ny];
                    if let Some(ref mid) = lw.left_dragging_model {
                        let w = lw.surface_config.width.max(1) as f32;
                        let h = lw.surface_config.height.max(1) as f32;
                        pan_req = Some((mid.clone(), (dx / w) * 2.0, -(dy / h) * 2.0));
                    }
                }
                if let Some((mid, dx_ndc, dy_ndc)) = pan_req {
                    let mut g = self.scene.lock().unwrap();
                    if let Some(inst) = g.models.get_mut(&mid) {
                        inst.transform.pan_by(dx_ndc, dy_ndc);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => match (button, state) {
                (MouseButton::Left, ElementState::Pressed) => {
                    if let Some(lw) = self.windows.get_mut(&wid) {
                        let ([nx, ny], aspect) = lw.cursor_ndc();
                        let g = self.scene.lock().unwrap();
                        lw.left_dragging_model = g.pick_model_in_window(&wid, nx, ny, aspect);
                    }
                }
                (MouseButton::Left, ElementState::Released) => {
                    if let Some(lw) = self.windows.get_mut(&wid) {
                        lw.left_dragging_model = None;
                    }
                }
                (MouseButton::Right, ElementState::Pressed) => {
                    if let Some(lw) = self.windows.get_mut(&wid) {
                        if !lw.window_animating {
                            lw.sync_transform_from_os(&self.scene);
                        }
                        lw.right_dragging_window = true;
                    }
                }
                (MouseButton::Right, ElementState::Released) => {
                    if let Some(lw) = self.windows.get_mut(&wid) {
                        lw.right_dragging_window = false;
                    }
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) / 48.0,
                };
                if lines.abs() < 1e-4 {
                    return;
                }
                let is_win_resize = self
                    .windows
                    .get(&wid)
                    .map(|lw| lw.modifiers.control_key() || lw.modifiers.alt_key())
                    .unwrap_or(false);

                if is_win_resize {
                    if let Some(lw) = self.windows.get_mut(&wid) {
                        if !lw.window_animating {
                            lw.sync_transform_from_os(&self.scene);
                        }
                        lw.window_animating = true;
                    }
                    let mut g = self.scene.lock().unwrap();
                    if let Some(w) = g.windows.get_mut(&wid) {
                        w.transform.resize_by_factor(1.09f32.powf(lines));
                    }
                } else if let Some(lw) = self.windows.get(&wid) {
                    let ([nx, ny], aspect) = lw.cursor_ndc();
                    let mut g = self.scene.lock().unwrap();
                    if let Some(mid) = g.pick_model_in_window(&wid, nx, ny, aspect) {
                        if let Some(inst) = g.models.get_mut(&mid) {
                            inst.transform.zoom_around(nx, ny, 1.12f32.powf(lines));
                        }
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::Escape) => {
                            self.close_logical_window(event_loop, &wid);
                        }
                        PhysicalKey::Code(KeyCode::KeyR) => {
                            let mut g = self.scene.lock().unwrap();
                            for inst in g.models.values_mut() {
                                if inst.window_id == wid {
                                    let d = inst.default_transform.clone();
                                    inst.transform.x.set_target(d.x);
                                    inst.transform.y.set_target(d.y);
                                    inst.transform.scale.set_target(d.scale);
                                    inst.transform.rotation_deg.set_target(d.rotation_deg);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_window(&wid);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.tick_simulation_once(event_loop);
        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_millis(16),
        ));
    }
}

pub fn run_window_loop(
    gpu_pref: GpuPreference,
    scene: SharedScene,
    sources: SharedSourceManager,
    auto_exit_ms: Option<u64>,
) -> Result<()> {
    let event_loop = EventLoop::new().context("failed to create winit EventLoop")?;
    let mut app = MultiViewportApp::new(gpu_pref, scene, sources, auto_exit_ms);
    event_loop
        .run_app(&mut app)
        .context("winit multi-window viewport event loop exited with error")?;
    Ok(())
}
