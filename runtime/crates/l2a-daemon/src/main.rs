//! `l2a-daemon`: Zero-Authoring-GUI Multi-Model Rust + wgpu Runtime, JSON-RPC 2.0 Server,
//! Smooth Critically-Damped Live Viewport, and GPU Parity Auditor for `.l2a` open puppets.

mod rpc;
mod scene;
mod sources;
mod viewport;

use anyhow::{anyhow, Context, Result};
use image::{imageops, Rgba, RgbaImage};
use l2a_core::{BlendMode, L2aModel, ModelRuntime, SourceBinding, SourceKind};
use l2a_gpu::{GpuContext, GpuPreference, ModelGpuResources, ModelRenderItem, RenderMode, SceneRenderer};
use scene::{SceneState, TransformSpec, WindowSpec};
use serde::Deserialize;
use serde_json::json;
use sources::SourceTaskManager;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Deserialize)]
struct SceneManifestFile {
    #[serde(default)]
    windows: HashMap<String, WindowSpec>,
    #[serde(default)]
    window: Option<WindowSpec>,
    #[serde(default)]
    models: Vec<ModelManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelManifestEntry {
    instance_id: String,
    model_path: String,
    #[serde(default)]
    window_id: Option<String>,
    #[serde(default)]
    window: Option<WindowSpec>,
    #[serde(default)]
    transform: TransformSpec,
    #[serde(default)]
    sources: Vec<SourceBinding>,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }
    match args[0].as_str() {
        "serve" => cmd_serve(&args[1..]),
        "render" => cmd_render(&args[1..]),
        "audit-parity" => cmd_audit_parity(&args[1..]),
        other => Err(anyhow!("unknown subcommand `{other}` (expected serve | render | audit-parity)")),
    }
}

fn print_usage() {
    eprintln!(
        "l2a-daemon — Live2D-For-Agents (Agent-Native Rust + wgpu Multi-Model Runtime)\n\
         \n\
         SUBCOMMANDS:\n\
           serve        Run live smooth-damped viewport (or --headless) + JSON-RPC 2.0 + multi-model sources\n\
                        Flags: [--gpu low-power|high-performance|auto] [--headless] [--rpc 127.0.0.1:23100]\n\
                               [--stdio] [--model id=path ...] [--scene scene.json]\n\
                               [--width 900] [--height 1080] [--bg 24,26,32,255] [--auto-exit-ms N]\n\
           render       Single headless GPU diagnostic render (beauty|wireframe|layer_owner|magenta_stress|xray)\n\
                        Flags: --m2d <file.l2a> --out <out.png> [--mode beauty] [--gt <img.jpg>]\n\
                               [--params-json '{{...}}'] [--roi head|zoom400|x0,y0,x1,y1]\n\
                               [--width 1024] [--height 1024] [--bg 255,255,255,255] [--gpu low-power]\n\
           audit-parity Full Rust GPU 9-axis + 6-pose GT X-Ray + 400% zoom + Stage 2 + Diagnostics suite\n\
                        Flags: --m2d <file.l2a> --gt-dir <dir> --out-dir <dir> [--gpu low-power]"
    );
}

fn parse_rgba(s: &str) -> Result<[u8; 4]> {
    let parts: Vec<u8> = s
        .split(',')
        .map(|p| p.trim().parse::<u8>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("expected r,g,b,a byte tuple")?;
    if parts.len() != 4 {
        return Err(anyhow!("expected 4 comma-separated bytes for --bg"));
    }
    Ok([parts[0], parts[1], parts[2], parts[3]])
}

fn cmd_serve(args: &[String]) -> Result<()> {
    let mut gpu_pref = GpuPreference::LowPower;
    let mut headless = false;
    let mut rpc_addr = Some("127.0.0.1:23100".to_string());
    let mut enable_stdio = false;
    let mut width = 580.0f32;
    let mut height = 840.0f32;
    let mut bg_rgba = [24u8, 26, 32, 255];
    let mut scene_file: Option<String> = None;
    let mut cli_models: Vec<(String, String)> = Vec::new();
    let mut auto_exit_ms: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gpu" => {
                i += 1;
                gpu_pref = args.get(i).ok_or_else(|| anyhow!("missing value for --gpu"))?.parse()?;
            }
            "--headless" => headless = true,
            "--stdio" => enable_stdio = true,
            "--rpc" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| anyhow!("missing value for --rpc"))?;
                rpc_addr = if v.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(v.clone())
                };
            }
            "--scene" => {
                i += 1;
                scene_file = Some(args.get(i).ok_or_else(|| anyhow!("missing value for --scene"))?.clone());
            }
            "--model" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| anyhow!("missing value for --model"))?;
                if let Some((id, p)) = v.split_once('=') {
                    cli_models.push((id.to_string(), p.to_string()));
                } else {
                    let id = format!("model_{}", cli_models.len() + 1);
                    cli_models.push((id, v.clone()));
                }
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or_else(|| anyhow!("missing --width"))?.parse()?;
            }
            "--height" => {
                i += 1;
                height = args.get(i).ok_or_else(|| anyhow!("missing --height"))?.parse()?;
            }
            "--bg" => {
                i += 1;
                bg_rgba = parse_rgba(args.get(i).ok_or_else(|| anyhow!("missing --bg"))?)?;
            }
            "--auto-exit-ms" => {
                i += 1;
                auto_exit_ms = Some(args.get(i).ok_or_else(|| anyhow!("missing --auto-exit-ms"))?.parse()?);
            }
            other => return Err(anyhow!("unknown flag for serve: `{other}`")),
        }
        i += 1;
    }

    let tokio_rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;

    let scene = Arc::new(Mutex::new(SceneState::new(width, height, headless)));
    scene.lock().unwrap().default_bg_rgba = bg_rgba;
    let source_mgr = SourceTaskManager::new(tokio_rt.handle().clone());

    // Optional declarative scene.json startup (supports 1 window per model!)
    if let Some(ref spath) = scene_file {
        let text = std::fs::read_to_string(spath)
            .with_context(|| format!("failed to read scene file `{spath}`"))?;
        let manifest: SceneManifestFile = serde_json::from_str(&text)?;
        {
            let mut g = scene.lock().unwrap();
            if let Some(ref wdef) = manifest.window {
                if let (Some(ww), Some(wh)) = (wdef.width, wdef.height) {
                    g.default_window_size = (ww, wh);
                }
                if let Some(bg) = wdef.bg_rgba {
                    g.default_bg_rgba = bg;
                }
            }
            for (wid, wspec) in &manifest.windows {
                g.ensure_window(wid, Some(wspec));
            }
        }
        for entry in manifest.models {
            {
                let mut g = scene.lock().unwrap();
                g.spawn_model(
                    entry.instance_id.clone(),
                    entry.model_path.clone(),
                    entry.window_id.clone(),
                    entry.window.clone(),
                    entry.transform,
                    entry.sources.clone(),
                )?;
            }
            for s in &entry.sources {
                source_mgr.start_source(Arc::clone(&scene), &entry.instance_id, s)?;
            }
        }
    }

    // Optional CLI `--model id=path` shortcuts: EACH model opens in its OWN independent window!
    for (idx, (id, mpath)) in cli_models.into_iter().enumerate() {
        let idle = SourceBinding {
            source_id: "idle".to_string(),
            kind: SourceKind::BuiltinIdle,
            bind_addr: None,
            priority: 10,
            mode: BlendMode::Override,
            weight: 1.0,
            smoothing_ms: 80.0,
            ttl_ms: None,
            param_filter: None,
            seed: Some((idx as u64 + 1) * 1337),
        };
        scene.lock().unwrap().spawn_model(
            id.clone(),
            mpath,
            Some(id), // 1 window per model!
            None,
            TransformSpec {
                x: 0.0,
                y: 0.0,
                scale: 0.96,
                rotation_deg: 0.0,
                z_order: 0,
            },
            vec![idle],
        )?;
    }

    if let Some(addr) = rpc_addr {
        rpc::spawn_tcp_rpc_server(
            tokio_rt.handle(),
            addr.clone(),
            Arc::clone(&scene),
            Arc::clone(&source_mgr),
        )?;
        eprintln!("[l2a-daemon] JSON-RPC 2.0 listening on tcp://{addr}");
    }
    if enable_stdio {
        rpc::spawn_stdio_rpc_server(
            tokio_rt.handle(),
            Arc::clone(&scene),
            Arc::clone(&source_mgr),
        );
        eprintln!("[l2a-daemon] JSON-RPC 2.0 listening on stdio");
    }

    if headless {
        viewport::run_headless_loop(gpu_pref, scene, auto_exit_ms)?;
    } else {
        viewport::run_window_loop(gpu_pref, scene, source_mgr, auto_exit_ms)?;
    }
    Ok(())
}

fn cmd_render(args: &[String]) -> Result<()> {
    let mut m2d_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut mode = RenderMode::Beauty;
    let mut gt_path: Option<String> = None;
    let mut params_json: Option<String> = None;
    let mut roi_str: Option<String> = None;
    let mut width = 1024u32;
    let mut height = 1024u32;
    let mut bg = [255u8, 255, 255, 255];
    let mut gpu_pref = GpuPreference::LowPower;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--m2d" | "--l2a" | "--model" => {
                i += 1;
                m2d_path = Some(args.get(i).ok_or_else(|| anyhow!("missing --m2d"))?.clone());
            }
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).ok_or_else(|| anyhow!("missing --out"))?.clone());
            }
            "--mode" => {
                i += 1;
                mode = args.get(i).ok_or_else(|| anyhow!("missing --mode"))?.parse()?;
            }
            "--gt" => {
                i += 1;
                gt_path = Some(args.get(i).ok_or_else(|| anyhow!("missing --gt"))?.clone());
            }
            "--params-json" => {
                i += 1;
                params_json = Some(args.get(i).ok_or_else(|| anyhow!("missing --params-json"))?.clone());
            }
            "--roi" => {
                i += 1;
                roi_str = Some(args.get(i).ok_or_else(|| anyhow!("missing --roi"))?.clone());
            }
            "--width" => {
                i += 1;
                width = args.get(i).ok_or_else(|| anyhow!("missing --width"))?.parse()?;
            }
            "--height" => {
                i += 1;
                height = args.get(i).ok_or_else(|| anyhow!("missing --height"))?.parse()?;
            }
            "--bg" => {
                i += 1;
                bg = parse_rgba(args.get(i).ok_or_else(|| anyhow!("missing --bg"))?)?;
            }
            "--gpu" => {
                i += 1;
                gpu_pref = args.get(i).ok_or_else(|| anyhow!("missing --gpu"))?.parse()?;
            }
            other => return Err(anyhow!("unknown flag for render: `{other}`")),
        }
        i += 1;
    }

    let m2d = m2d_path.ok_or_else(|| anyhow!("--m2d is required"))?;
    let out = out_path.ok_or_else(|| anyhow!("--out is required"))?;

    let model = Arc::new(L2aModel::load(&m2d)?);
    let mut runtime = ModelRuntime::new(Arc::clone(&model));
    let params: HashMap<String, f32> = if let Some(pj) = params_json {
        serde_json::from_str(&pj).context("invalid --params-json")?
    } else {
        HashMap::new()
    };
    let pose = runtime.evaluate_explicit(&params, &HashMap::new()).clone();

    let roi_px = match roi_str.as_deref() {
        Some("head") => {
            let r = model.manifest.canvas.roi_sq;
            Some([r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32])
        }
        Some("zoom400") => {
            let r = model.manifest.canvas.roi_sq;
            let rw = (r[2] - r[0]) as f32;
            let rh = (r[3] - r[1]) as f32;
            Some([
                r[0] as f32 + rw * 0.14,
                r[1] as f32 + rh * 0.08,
                r[2] as f32 - rw * 0.14,
                r[3] as f32 - rh * 0.22,
            ])
        }
        Some(raw) => {
            let v: Vec<f32> = raw
                .split(',')
                .map(|s| s.trim().parse::<f32>())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if v.len() != 4 {
                return Err(anyhow!("--roi expects 4 floats x0,y0,x1,y1"));
            }
            Some([v[0], v[1], v[2], v[3]])
        }
        None => None,
    };

    let gt_img = if let Some(ref gp) = gt_path {
        Some(image::open(gp)?.to_rgba8())
    } else {
        None
    };

    let gpu = GpuContext::new(gpu_pref, None)?;
    let mut renderer = SceneRenderer::new(&gpu);
    let model_gpu = ModelGpuResources::upload_new(&gpu, &renderer, &model)?;
    let item = ModelRenderItem {
        model: &model,
        pose: &pose,
        gpu: &model_gpu,
        offset_ndc: [0.0, 0.0],
        scale: 0.96,
        rotation_deg: 0.0,
        z_order: 0,
        roi_px,
    };
    let (img, metrics) =
        renderer.render_headless_rgba(&gpu, width, height, bg, mode, &[item], gt_img.as_ref())?;

    if let Some(p) = Path::new(&out).parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    img.save(&out)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "out_png": out,
            "cpu_deform_us": pose.eval_us,
            "vram_mb": (model_gpu.shared.estimated_vram_bytes as f64) / (1024.0 * 1024.0),
            "metrics": metrics
        }))?
    );
    Ok(())
}

fn blit_cell(dst: &mut RgbaImage, src: &RgbaImage, ox: u32, oy: u32) {
    imageops::overlay(dst, src, ox as i64, oy as i64);
}

fn cmd_audit_parity(args: &[String]) -> Result<()> {
    let mut m2d_path: Option<String> = None;
    let mut gt_dir: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut gpu_pref = GpuPreference::LowPower;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--m2d" | "--l2a" => {
                i += 1;
                m2d_path = Some(args.get(i).ok_or_else(|| anyhow!("missing --m2d"))?.clone());
            }
            "--gt-dir" => {
                i += 1;
                gt_dir = Some(args.get(i).ok_or_else(|| anyhow!("missing --gt-dir"))?.clone());
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(args.get(i).ok_or_else(|| anyhow!("missing --out-dir"))?.clone());
            }
            "--gpu" => {
                i += 1;
                gpu_pref = args.get(i).ok_or_else(|| anyhow!("missing --gpu"))?.parse()?;
            }
            other => return Err(anyhow!("unknown flag for audit-parity: `{other}`")),
        }
        i += 1;
    }

    let m2d = m2d_path.ok_or_else(|| anyhow!("--m2d is required"))?;
    let out_dir = PathBuf::from(out_dir.ok_or_else(|| anyhow!("--out-dir is required"))?);
    std::fs::create_dir_all(&out_dir)?;

    let model = Arc::new(L2aModel::load(&m2d)?);
    let mut runtime = ModelRuntime::new(Arc::clone(&model));
    let gpu = GpuContext::new(gpu_pref, None)?;
    let mut renderer = SceneRenderer::new(&gpu);
    let model_gpu = ModelGpuResources::upload_new(&gpu, &renderer, &model)?;
    let r = model.manifest.canvas.roi_sq;
    let roi_head = [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32];
    let rw = roi_head[2] - roi_head[0];
    let rh = roi_head[3] - roi_head[1];
    let roi_zoom = [
        roi_head[0] + rw * 0.14,
        roi_head[1] + rh * 0.08,
        roi_head[2] - rw * 0.14,
        roi_head[3] - rh * 0.22,
    ];

    // Warm up 1 frame so shader/pipeline JIT doesn't skew GPU timing
    let warm_pose = runtime.evaluate_explicit(&HashMap::new(), &HashMap::new()).clone();
    let _ = renderer.render_headless_rgba(
        &gpu,
        512,
        512,
        [255, 255, 255, 255],
        RenderMode::Beauty,
        &[ModelRenderItem {
            model: &model,
            pose: &warm_pose,
            gpu: &model_gpu,
            offset_ndc: [0.0, 0.0],
            scale: 1.0,
            rotation_deg: 0.0,
            z_order: 0,
            roi_px: Some(roi_head),
        }],
        None,
    )?;

    // 1. 9-Axis Head Grid (3x3 @ 512px -> 1536x1536)
    let poses_9: [(&str, f32, f32); 9] = [
        ("UL", -30.0, 30.0),
        ("U", 0.0, 30.0),
        ("UR", 30.0, 30.0),
        ("L", -30.0, 0.0),
        ("C", 0.0, 0.0),
        ("R", 30.0, 0.0),
        ("DL", -30.0, -30.0),
        ("D", 0.0, -30.0),
        ("DR", 30.0, -30.0),
    ];
    let cell = 512u32;
    let pad = 6u32;
    let mut grid9 = RgbaImage::from_pixel(
        cell * 3 + pad * 4,
        cell * 3 + pad * 4,
        Rgba([28, 30, 36, 255]),
    );
    let mut eval_us_list = Vec::new();
    let mut gpu_ms_list = Vec::new();
    let mut max_inv_tris = 0usize;
    let mut per_pose_imgs: HashMap<String, RgbaImage> = HashMap::new();

    for (idx, (tag, ax, ay)) in poses_9.iter().enumerate() {
        let mut p = HashMap::new();
        p.insert("ParamAngleX".into(), *ax);
        p.insert("ParamAngleY".into(), *ay);
        let pose = runtime.evaluate_explicit(&p, &HashMap::new()).clone();
        eval_us_list.push(pose.eval_us);
        max_inv_tris = max_inv_tris.max(pose.inverted_tris);

        let (img, met) = renderer.render_headless_rgba(
            &gpu,
            cell,
            cell,
            [255, 255, 255, 255],
            RenderMode::Beauty,
            &[ModelRenderItem {
                model: &model,
                pose: &pose,
                gpu: &model_gpu,
                offset_ndc: [0.0, 0.0],
                scale: 1.0,
                rotation_deg: 0.0,
                z_order: 0,
                roi_px: Some(roi_head),
            }],
            None,
        )?;
        gpu_ms_list.push(met.gpu_render_ms);
        let gx = (idx % 3) as u32;
        let gy = (idx / 3) as u32;
        blit_cell(
            &mut grid9,
            &img,
            pad + gx * (cell + pad),
            pad + gy * (cell + pad),
        );
        per_pose_imgs.insert((*tag).to_string(), img);
    }
    let grid9_path = out_dir.join("rust_gpu_9axis_grid.png");
    grid9.save(&grid9_path)?;

    // 2. 6-Pose Artist GT X-Ray Contact Sheet & Exact Metrics
    let gt_map: [(&str, f32, f32); 6] = [
        ("UL", -30.0, 30.0),
        ("UR", 30.0, 30.0),
        ("L", -30.0, 0.0),
        ("R", 30.0, 0.0),
        ("DL", -30.0, -30.0),
        ("DR", 30.0, -30.0),
    ];
    let mut gt_reports = Vec::new();
    let mut mae_sum = 0.0;
    let mut iou_sum = 0.0;
    let mut ecos_sum = 0.0;
    let mut gt_count = 0usize;

    let xcell = 384u32;
    let mut xray_sheet = RgbaImage::from_pixel(
        xcell * 3 + pad * 4,
        xcell * 6 + pad * 7,
        Rgba([24, 26, 32, 255]),
    );
    let mut zoom_sheet = RgbaImage::from_pixel(
        xcell * 3 + pad * 4,
        xcell * 2 + pad * 3,
        Rgba([24, 26, 32, 255]),
    );

    for (row, (tag, ax, ay)) in gt_map.iter().enumerate() {
        let mut p = HashMap::new();
        p.insert("ParamAngleX".into(), *ax);
        p.insert("ParamAngleY".into(), *ay);
        let pose = runtime.evaluate_explicit(&p, &HashMap::new()).clone();

        // Render 400% zoom cell
        let (zimg, _) = renderer.render_headless_rgba(
            &gpu,
            xcell,
            xcell,
            [255, 255, 255, 255],
            RenderMode::Beauty,
            &[ModelRenderItem {
                model: &model,
                pose: &pose,
                gpu: &model_gpu,
                offset_ndc: [0.0, 0.0],
                scale: 1.0,
                rotation_deg: 0.0,
                z_order: 0,
                roi_px: Some(roi_zoom),
            }],
            None,
        )?;
        let zx = (row % 3) as u32;
        let zy = (row / 3) as u32;
        blit_cell(
            &mut zoom_sheet,
            &zimg,
            pad + zx * (xcell + pad),
            pad + zy * (xcell + pad),
        );

        if let Some(ref gd) = gt_dir {
            let candidates = [
                format!("{tag}.png"),
                format!("{tag}.jpg"),
                format!("gt_{tag}.png"),
                format!("gt_{tag}.jpg"),
            ];
            let found_gt = candidates
                .iter()
                .map(|c| Path::new(gd).join(c))
                .find(|p| p.exists());
            if let Some(gp) = found_gt {
                let gt_full = image::open(&gp)?.to_rgba8();
                // Evaluate exact 1024x1024 parity matching Math-For-Live2D v2.0!
                let (rig_1024, met_1024) = renderer.render_headless_rgba(
                    &gpu,
                    1024,
                    1024,
                    [255, 255, 255, 255],
                    RenderMode::Beauty,
                    &[ModelRenderItem {
                        model: &model,
                        pose: &pose,
                        gpu: &model_gpu,
                        offset_ndc: [0.0, 0.0],
                        scale: 1.0,
                        rotation_deg: 0.0,
                        z_order: 0,
                        roi_px: Some(roi_head),
                    }],
                    Some(&gt_full),
                )?;
                let (xray_1024, _) = renderer.render_headless_rgba(
                    &gpu,
                    1024,
                    1024,
                    [255, 255, 255, 255],
                    RenderMode::Xray,
                    &[ModelRenderItem {
                        model: &model,
                        pose: &pose,
                        gpu: &model_gpu,
                        offset_ndc: [0.0, 0.0],
                        scale: 1.0,
                        rotation_deg: 0.0,
                        z_order: 0,
                        roi_px: Some(roi_head),
                    }],
                    Some(&gt_full),
                )?;

                let r_sm = imageops::resize(&rig_1024, xcell, xcell, imageops::FilterType::Triangle);
                let g_sm = imageops::resize(&gt_full, xcell, xcell, imageops::FilterType::Triangle);
                let x_sm = imageops::resize(&xray_1024, xcell, xcell, imageops::FilterType::Triangle);
                let y0 = pad + (row as u32) * (xcell + pad);
                blit_cell(&mut xray_sheet, &r_sm, pad, y0);
                blit_cell(&mut xray_sheet, &g_sm, pad + (xcell + pad), y0);
                blit_cell(&mut xray_sheet, &x_sm, pad + 2 * (xcell + pad), y0);

                let mae = met_1024.rgb_mae.unwrap_or(0.0);
                let iou = met_1024.sil_iou_pct.unwrap_or(0.0);
                let ecos = met_1024.edge_cos_pct.unwrap_or(0.0);
                mae_sum += mae;
                iou_sum += iou;
                ecos_sum += ecos;
                gt_count += 1;
                gt_reports.push(json!({
                    "pose": tag,
                    "rgb_mae": (mae * 100.0).round() / 100.0,
                    "sil_iou_pct": (iou * 100.0).round() / 100.0,
                    "edge_cos_pct": (ecos * 100.0).round() / 100.0,
                    "inverted_tris": pose.inverted_tris
                }));
            }
        }
    }
    let zoom_path = out_dir.join("rust_gpu_400pct_zoom.png");
    zoom_sheet.save(&zoom_path)?;
    let xray_path = out_dir.join("rust_gpu_6pose_xray.png");
    if gt_count > 0 {
        xray_sheet.save(&xray_path)?;
    }

    // 3. Stage 2 Expressions + Stage 3B Body + Physics Stress Sheet (2x3 @ 512px)
    let expr_cases: Vec<(&str, HashMap<String, f32>, Option<[f32; 4]>)> = vec![
        (
            "HappySmile",
            HashMap::from([
                ("ParamEyeLOpen".into(), 0.0),
                ("ParamEyeROpen".into(), 0.0),
                ("ParamEyeLSmile".into(), 1.0),
                ("ParamEyeRSmile".into(), 1.0),
                ("ParamMouthOpenY".into(), 0.35),
                ("ParamMouthForm".into(), 1.0),
                ("ParamAngleZ".into(), 10.0),
            ]),
            Some(roi_head),
        ),
        (
            "GazeLeftShrink",
            HashMap::from([
                ("ParamEyeBallX".into(), -1.0),
                ("ParamEyeBallY".into(), 0.5),
                ("ParamEyeBallForm".into(), -0.6),
                ("ParamBrowY".into(), 0.8),
                ("ParamAngleX".into(), -18.0),
            ]),
            Some(roi_head),
        ),
        (
            "VowelA",
            HashMap::from([
                ("ParamVowelA".into(), 1.0),
                ("ParamMouthForm".into(), 0.4),
                ("ParamAngleY".into(), 12.0),
            ]),
            Some(roi_head),
        ),
        (
            "VowelO",
            HashMap::from([
                ("ParamVowelO".into(), 1.0),
                ("ParamEyeBallX".into(), 0.8),
                ("ParamAngleX".into(), 20.0),
                ("ParamAngleY".into(), -10.0),
            ]),
            Some(roi_head),
        ),
        (
            "WinkBodyTilt",
            HashMap::from([
                ("ParamEyeROpen".into(), 0.0),
                ("ParamEyeRSmile".into(), 1.0),
                ("ParamMouthOpenY".into(), 0.55),
                ("ParamMouthForm".into(), 0.9),
                ("ParamAngleX".into(), 22.0),
                ("ParamAngleZ".into(), 18.0),
                ("ParamBodyAngleX".into(), 8.0),
                ("ParamBodyAngleZ".into(), 8.0),
                ("ParamBreath".into(), 1.0),
            ]),
            None,
        ),
        (
            "FullBodyRest",
            HashMap::from([("ParamBreath".into(), 0.5)]),
            None,
        ),
    ];

    let mut expr_sheet = RgbaImage::from_pixel(
        cell * 3 + pad * 4,
        cell * 2 + pad * 3,
        Rgba([28, 30, 36, 255]),
    );
    for (idx, (_name, pm, roi_opt)) in expr_cases.iter().enumerate() {
        let pose = runtime.evaluate_explicit(pm, &HashMap::new()).clone();
        max_inv_tris = max_inv_tris.max(pose.inverted_tris);
        let (img, _) = renderer.render_headless_rgba(
            &gpu,
            cell,
            cell,
            [255, 255, 255, 255],
            RenderMode::Beauty,
            &[ModelRenderItem {
                model: &model,
                pose: &pose,
                gpu: &model_gpu,
                offset_ndc: [0.0, 0.0],
                scale: 0.96,
                rotation_deg: 0.0,
                z_order: 0,
                roi_px: *roi_opt,
            }],
            None,
        )?;
        let ex = (idx % 3) as u32;
        let ey = (idx / 3) as u32;
        blit_cell(
            &mut expr_sheet,
            &img,
            pad + ex * (cell + pad),
            pad + ey * (cell + pad),
        );
    }
    let expr_path = out_dir.join("rust_gpu_stage2_expr.png");
    expr_sheet.save(&expr_path)?;

    // 4. Diagnostics 3-Panel: Wireframe | LayerOwner | MagentaStress on extreme pose (-30, +30)
    let diag_p = HashMap::from([
        ("ParamAngleX".into(), -30.0),
        ("ParamAngleY".into(), 30.0),
        ("ParamAngleZ".into(), -15.0),
    ]);
    let diag_pose = runtime.evaluate_explicit(&diag_p, &HashMap::new()).clone();
    let mut diag_sheet = RgbaImage::from_pixel(
        cell * 3 + pad * 4,
        cell + pad * 2,
        Rgba([20, 22, 26, 255]),
    );
    let mut magenta_holes = 0usize;
    for (k, dmode) in [
        RenderMode::Wireframe,
        RenderMode::LayerOwner,
        RenderMode::MagentaStress,
    ]
    .iter()
    .enumerate()
    {
        let (dimg, dmet) = renderer.render_headless_rgba(
            &gpu,
            cell,
            cell,
            [255, 255, 255, 255],
            *dmode,
            &[ModelRenderItem {
                model: &model,
                pose: &diag_pose,
                gpu: &model_gpu,
                offset_ndc: [0.0, 0.0],
                scale: 1.0,
                rotation_deg: 0.0,
                z_order: 0,
                roi_px: Some(roi_head),
            }],
            None,
        )?;
        if *dmode == RenderMode::MagentaStress {
            magenta_holes = dmet.magenta_interior_holes;
        }
        blit_cell(&mut diag_sheet, &dimg, pad + (k as u32) * (cell + pad), pad);
    }
    let diag_path = out_dir.join("rust_gpu_diagnostics.png");
    diag_sheet.save(&diag_path)?;

    let mean_eval_us = eval_us_list.iter().sum::<u64>() as f64 / eval_us_list.len().max(1) as f64;
    let mean_gpu_ms = gpu_ms_list.iter().sum::<f64>() / gpu_ms_list.len().max(1) as f64;

    let report = json!({
        "model_id": model.manifest.model_id,
        "gpu_adapter": gpu.adapter_name,
        "gpu_backend": gpu.backend_name,
        "gpu_device_type": gpu.device_type,
        "estimated_vram_mb": ((model_gpu.shared.estimated_vram_bytes as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0,
        "mean_cpu_deform_us": (mean_eval_us * 10.0).round() / 10.0,
        "mean_gpu_render_ms_512": (mean_gpu_ms * 100.0).round() / 100.0,
        "max_inverted_tris": max_inv_tris,
        "magenta_interior_holes_extreme_pose": magenta_holes,
        "gt_pose_count": gt_count,
        "mean_rgb_mae": if gt_count > 0 { Some(((mae_sum / gt_count as f64) * 100.0).round() / 100.0) } else { None },
        "mean_sil_iou_pct": if gt_count > 0 { Some(((iou_sum / gt_count as f64) * 100.0).round() / 100.0) } else { None },
        "mean_edge_cos_pct": if gt_count > 0 { Some(((ecos_sum / gt_count as f64) * 100.0).round() / 100.0) } else { None },
        "gt_poses": gt_reports,
        "outputs": {
            "grid_9axis": grid9_path.to_string_lossy(),
            "xray_6pose": if gt_count > 0 { Some(xray_path.to_string_lossy().to_string()) } else { None },
            "zoom_400pct": zoom_path.to_string_lossy(),
            "stage2_expr": expr_path.to_string_lossy(),
            "diagnostics": diag_path.to_string_lossy()
        }
    });

    let report_path = out_dir.join("audit_report.json");
    std::fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
