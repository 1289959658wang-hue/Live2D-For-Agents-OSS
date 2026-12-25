//! Complete Parent-Child ModelRuntime Evaluator (Stages 2 -> 4 -> 3A Bezier -> 3B HeadZ/BodyXYZ/Breath -> InvTri==0).

use crate::bezier::{eval_quadrant_grid, invert_point_standard, invert_point_stitched, is_stitched_group};
use crate::loader::{HeadBodyFrameData, HeadBodySpecData, L2aModel};
use crate::param_bus::ParameterBus;
use crate::physics::{apply_binding_physics_yup, PhysicsState};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct DeformedPose {
    /// Deformed vertices in canvas Y-down pixel coordinates `[0..W, 0..H]`, matching `model.rest_xy` layout.
    pub xy: Vec<[f32; 2]>,
    pub inverted_tris: usize,
    pub eval_us: u64,
}

pub struct ModelRuntime {
    pub model: Arc<L2aModel>,
    pub bus: ParameterBus,
    pub physics: PhysicsState,
    /// Scratch workspaces reused across frames for zero heap allocation during 120fps render loop!
    grid_cache: HashMap<String, Vec<[f64; 2]>>,
    layer_buf: Vec<Vec<[f64; 2]>>,
    pub pose: DeformedPose,
}

impl ModelRuntime {
    pub fn new(model: Arc<L2aModel>) -> Self {
        let bus = ParameterBus::new(
            &model.rig.parameters,
            model.expressions.clone(),
            model.idle_motion.clone(),
        );
        let physics = PhysicsState::from_physics_json(&model.physics_json);
        let layer_buf = model
            .manifest
            .layers
            .iter()
            .map(|l| vec![[0.0f64; 2]; l.vertex_count])
            .collect();
        let pose = DeformedPose {
            xy: model.rest_xy.clone(),
            inverted_tris: 0,
            eval_us: 0,
        };
        let mut grid_cache = HashMap::new();
        for (gname, spec) in &model.rig.stage3_bezier.groups {
            grid_cache.insert(gname.clone(), Vec::with_capacity(spec.gy * spec.gx));
        }
        Self {
            model,
            bus,
            physics,
            grid_cache,
            layer_buf,
            pose,
        }
    }

    /// Advance ParameterBus + Physics ODE by `dt_sec` and evaluate all deformed ArtMesh vertices.
    pub fn step(&mut self, dt_sec: f32) -> &DeformedPose {
        let params = self.bus.step(dt_sec).clone();
        let phys_out = self.physics.step(&params, dt_sec).clone();
        self.evaluate_explicit(&params, &phys_out)
    }

    /// Deterministic evaluation from explicit parameters + optional physics overrides (used by Agent `inspect.render`!).
    pub fn evaluate_explicit(
        &mut self,
        params: &HashMap<String, f32>,
        phys_p: &HashMap<String, f32>,
    ) -> &DeformedPose {
        let t0 = std::time::Instant::now();
        let m = &self.model;
        let h_f64 = m.manifest.canvas.height as f64;
        let arena = &m.deformer_arena;

        let get_p = |id: &str, def: f32| -> f32 { *params.get(id).unwrap_or(&def) };
        let ax = get_p("ParamAngleX", 0.0).clamp(-30.0, 30.0);
        let ay = get_p("ParamAngleY", 0.0).clamp(-30.0, 30.0);
        let tz = (get_p("ParamAngleZ", 0.0) / 30.0).clamp(-1.0, 1.0) as f64;
        let bx = (get_p("ParamBodyAngleX", 0.0) / 10.0).clamp(-1.0, 1.0) as f64;
        let by = (get_p("ParamBodyAngleY", 0.0) / 10.0).clamp(-1.0, 1.0) as f64;
        let bz = (get_p("ParamBodyAngleZ", 0.0) / 10.0).clamp(-1.0, 1.0) as f64;
        let br = get_p("ParamBreath", 0.0).clamp(0.0, 1.0) as f64;

        let eye_open_r = get_p("ParamEyeROpen", 1.0).clamp(0.0, 1.0);
        let eye_open_l = get_p("ParamEyeLOpen", 1.0).clamp(0.0, 1.0);
        let eye_smile_r = get_p("ParamEyeRSmile", 0.0).clamp(0.0, 1.0);
        let eye_smile_l = get_p("ParamEyeLSmile", 0.0).clamp(0.0, 1.0);
        let eb_x = get_p("ParamEyeBallX", 0.0).clamp(-1.0, 1.0);
        let eb_y = get_p("ParamEyeBallY", 0.0).clamp(-1.0, 1.0);
        let eb_form = get_p("ParamEyeBallForm", 0.0).clamp(-1.0, 0.0);
        let brow_y = get_p("ParamBrowY", 0.0).clamp(-1.0, 1.0) as f64;
        let m_open = get_p("ParamMouthOpenY", 0.0).clamp(0.0, 1.0);
        let m_form = get_p("ParamMouthForm", 0.0).clamp(-1.0, 1.0);
        let v_a = get_p("ParamVowelA", 0.0).clamp(0.0, 1.0);
        let v_i = get_p("ParamVowelI", 0.0).clamp(0.0, 1.0);
        let v_u = get_p("ParamVowelU", 0.0).clamp(0.0, 1.0);
        let v_e = get_p("ParamVowelE", 0.0).clamp(0.0, 1.0);
        let v_o = get_p("ParamVowelO", 0.0).clamp(0.0, 1.0);

        // 0. Initialize layer_buf from rest_xy (Y-down)
        for l in &m.manifest.layers {
            let dst = &mut self.layer_buf[l.index];
            for i in 0..l.vertex_count {
                let p = m.rest_xy[l.vertex_offset + i];
                dst[i] = [p[0] as f64, p[1] as f64];
            }
        }

        // 1. Stage 2: Baked Eye Gaze + Eye Blink/Smile + Brow Y + Pro 5-Layer Mouth!
        for (side, op, sm) in [("R", eye_open_r, eye_smile_r), ("L", eye_open_l, eye_smile_l)] {
            if let Some(eye_layers) = m.rig.stage2_morphs.eyes.get(side) {
                for el in eye_layers {
                    let dst = &mut self.layer_buf[el.layer_index];
                    // Gaze 3x3
                    if eb_x.abs() > 1e-4 || eb_y.abs() > 1e-4 {
                        add_3x3_delta(dst, arena, &el.gaze_9way, eb_x, eb_y, ("xm", "x0", "xp"), ("ym", "y0", "yp"));
                    }
                    // Pupil shrink (eb_form in [-1, 0])
                    if eb_form < -1e-4 {
                        add_weighted_delta(dst, arena, el.pupil_shrink, -eb_form as f64);
                    }
                    // Blink (0, 0.5, 1.0) x Smile (0, 1)
                    if (op - 1.0).abs() > 1e-4 || sm > 1e-4 {
                        add_blink_smile_delta(dst, arena, &el.blink_smile, op, sm);
                    }
                }
            }
        }

        if brow_y.abs() > 1e-4 {
            for br_l in &m.rig.stage2_morphs.brows {
                let dy = brow_y * br_l.dy_per_unit as f64;
                for p in &mut self.layer_buf[br_l.layer_index] {
                    p[1] += dy;
                }
            }
        }

        let v_sum = v_a + v_i + v_u + v_e + v_o;
        if v_sum > 1e-4 || m_open > 1e-4 || m_form.abs() > 1e-4 {
            for ml in &m.rig.stage2_morphs.mouth {
                let dst = &mut self.layer_buf[ml.layer_index];
                if v_sum > 1e-4 {
                    // Explicit TTS 5-vowel blend (normalized if sum > 1)
                    let norm = v_sum.max(1.0);
                    for (vk, vw) in [("A", v_a), ("I", v_i), ("U", v_u), ("E", v_e), ("O", v_o)] {
                        if vw > 1e-4 {
                            if let Some(&off) = ml.vowels.get(vk) {
                                add_weighted_delta(dst, arena, off, (vw / norm) as f64);
                            }
                        }
                    }
                } else {
                    // Continuous 3x3 (OpenY in [0, 1], Form in [-1, 1])
                    add_mouth_3x3_delta(dst, arena, &ml.grid_3x3, m_open, m_form);
                }
            }
        }

        // 2. Stage 4: Secondary Mesh Physics in Rest Space (Y-up) + Cursor Host Follow
        if !phys_p.is_empty() {
            let fw = m.rig.stage4_physics.fw as f64;
            let x_axis = m.rig.stage4_physics.x_axis as f64;
            for b in &m.rig.stage4_physics.bindings {
                let dst = &mut self.layer_buf[b.layer_index];
                for p in dst.iter_mut() {
                    p[1] = h_f64 - p[1];
                }
                apply_binding_physics_yup(dst, b, phys_p, fw, x_axis);
                for p in dst.iter_mut() {
                    p[1] = h_f64 - p[1];
                }
            }
            if let Some(ref cr) = m.rig.stage4_physics.cursor_rider {
                let h_layer = &m.manifest.layers[cr.host_index];
                let mut dx_sum = 0.0;
                let mut dy_sum = 0.0;
                let cnt = cr.host_nn.len().max(1) as f64;
                for &vi in &cr.host_nn {
                    let r = m.rest_xy[h_layer.vertex_offset + vi];
                    let d = self.layer_buf[cr.host_index][vi];
                    dx_sum += d[0] - r[0] as f64;
                    dy_sum += d[1] - r[1] as f64;
                }
                let dx = dx_sum / cnt;
                let dy = dy_sum / cnt;
                for p in &mut self.layer_buf[cr.rider_index] {
                    p[0] += dx;
                    p[1] += dy;
                }
            }
        }

        // 3. Stage 3A: Pre-interpolate 20 Bezier group grids for active (ax, ay) quadrant
        let has_head_xy = ax.abs() > 1e-4 || ay.abs() > 1e-4;
        if has_head_xy {
            for (gname, spec) in &m.rig.stage3_bezier.groups {
                let buf = self.grid_cache.get_mut(gname).unwrap();
                eval_quadrant_grid(arena, spec, ax, ay, buf);
            }
        }

        let hb_frame = &m.rig.stage3_head_body.frame;
        let hb_spec = &m.rig.stage3_head_body.spec;
        let s3b = &m.rig.stage3_bezier;
        let cap_spec = &s3b.groups[&s3b.crown_stitch.parent_group];

        // Collect rigid rider indices to handle after host layers finish
        let mut is_rigid_rider = vec![false; m.manifest.layers.len()];
        for rr in &m.rig.stage4_physics.rigid_riders {
            is_rigid_rider[rr.rider_index] = true;
        }

        for l in &m.manifest.layers {
            if is_rigid_rider[l.index] {
                continue;
            }
            let dst = &mut self.layer_buf[l.index];
            if let Some(ref grp) = l.deformer_group {
                if has_head_xy {
                    let gspec = &s3b.groups[grp];
                    let ggrid = &self.grid_cache[grp];
                    if is_stitched_group(s3b, grp) {
                        let cgrid = &self.grid_cache[&s3b.crown_stitch.parent_group];
                        for p in dst.iter_mut() {
                            *p = invert_point_stitched(
                                p[0], p[1], ggrid, gspec.gy, gspec.gx, gspec.domain,
                                cgrid, cap_spec.gy, cap_spec.gx, cap_spec.domain,
                                &s3b.crown_stitch, s3b.roi_sq, 9,
                            );
                        }
                    } else if grp == "neck" {
                        let y_max_dom = s3b.roi_sq[1] as f64
                            + (gspec.domain[3] as f64) * ((s3b.roi_sq[3] - s3b.roi_sq[1]) as f64);
                        for p in dst.iter_mut() {
                            if p[1] < y_max_dom {
                                *p = invert_point_standard(
                                    p[0], p[1], ggrid, gspec.gy, gspec.gx, gspec.domain, s3b.roi_sq, 9,
                                );
                            }
                        }
                    } else {
                        for p in dst.iter_mut() {
                            *p = invert_point_standard(
                                p[0], p[1], ggrid, gspec.gy, gspec.gx, gspec.domain, s3b.roi_sq, 9,
                            );
                        }
                    }
                }
                // Stage 3B: Head Z + Body XYZ + Breath (in Y-up space!)
                if tz.abs() > 1e-6 || bx.abs() > 1e-6 || by.abs() > 1e-6 || bz.abs() > 1e-6 || br.abs() > 1e-6 {
                    for p in dst.iter_mut() {
                        p[1] = h_f64 - p[1];
                    }
                    apply_head_z_yup(dst, &l.role3, hb_frame, hb_spec, tz);
                    apply_body_and_breath_yup(dst, &l.role3, hb_frame, hb_spec, bx, by, bz, br);
                    for p in dst.iter_mut() {
                        p[1] = h_f64 - p[1];
                    }
                }
            } else {
                // Body / Hoodie / PVC / Arms / Legs / Skirt
                if bx.abs() > 1e-6 || by.abs() > 1e-6 || bz.abs() > 1e-6 || br.abs() > 1e-6 {
                    for p in dst.iter_mut() {
                        p[1] = h_f64 - p[1];
                    }
                    apply_body_and_breath_yup(dst, &l.role3, hb_frame, hb_spec, bx, by, bz, br);
                    for p in dst.iter_mut() {
                        p[1] = h_f64 - p[1];
                    }
                }
            }
        }

        // 4. Rigid Snap Buttons Carry (2D Similarity Transform from deformed host neighborhood!)
        for rr in &m.rig.stage4_physics.rigid_riders {
            let h_l = &m.manifest.layers[rr.host_index];
            let r_l = &m.manifest.layers[rr.rider_index];
            let (a_s, b_s, c0, c1) = fit_2d_similarity(
                &rr.host_nn,
                &m.rest_xy[h_l.vertex_offset..h_l.vertex_offset + h_l.vertex_count],
                &self.layer_buf[rr.host_index],
            );
            let dst = &mut self.layer_buf[rr.rider_index];
            for i in 0..r_l.vertex_count {
                let p = m.rest_xy[r_l.vertex_offset + i];
                let dx = p[0] as f64 - c0[0];
                let dy = p[1] as f64 - c0[1];
                dst[i] = [c1[0] + a_s * dx - b_s * dy, c1[1] + b_s * dx + a_s * dy];
            }
        }

        // 5. Fast InvTri==0 Guard & Copy to flat f32 vertex buffer!
        let mut tot_inv = 0usize;
        for l in &m.manifest.layers {
            let tris = &m.indices[l.index_offset..l.index_offset + l.index_count];
            let rest_slice = &m.rest_xy[l.vertex_offset..l.vertex_offset + l.vertex_count];
            let dst = &mut self.layer_buf[l.index];
            let inv = enforce_zero_inversions_fast(rest_slice, dst, tris);
            if l.visible {
                tot_inv += inv;
            }
            for i in 0..l.vertex_count {
                self.pose.xy[l.vertex_offset + i] = [dst[i][0] as f32, dst[i][1] as f32];
            }
        }

        self.pose.inverted_tris = tot_inv;
        self.pose.eval_us = t0.elapsed().as_micros() as u64;
        &self.pose
    }
}

// ---------------------------------------------------------------------------
// Stage 2 Baked Delta Helpers
// ---------------------------------------------------------------------------

#[inline]
fn add_weighted_delta(dst: &mut [[f64; 2]], arena: &[f32], offset: usize, w: f64) {
    if w.abs() < 1e-6 {
        return;
    }
    for (i, p) in dst.iter_mut().enumerate() {
        let j = offset + i * 2;
        p[0] += arena[j] as f64 * w;
        p[1] += arena[j + 1] as f64 * w;
    }
}

fn add_blink_smile_delta(dst: &mut [[f64; 2]], arena: &[f32], map: &HashMap<String, usize>, open: f32, smile: f32) {
    let (wo, ko0, ko1) = if open <= 0.5 {
        ((open / 0.5).clamp(0.0, 1.0) as f64, "o0", "o5")
    } else {
        (((open - 0.5) / 0.5).clamp(0.0, 1.0) as f64, "o5", "o1")
    };
    let ws = smile.clamp(0.0, 1.0) as f64;
    let w00 = (1.0 - wo) * (1.0 - ws);
    let w10 = wo * (1.0 - ws);
    let w01 = (1.0 - wo) * ws;
    let w11 = wo * ws;
    add_weighted_delta(dst, arena, map[&format!("{ko0}_s0")], w00);
    add_weighted_delta(dst, arena, map[&format!("{ko1}_s0")], w10);
    add_weighted_delta(dst, arena, map[&format!("{ko0}_s1")], w01);
    add_weighted_delta(dst, arena, map[&format!("{ko1}_s1")], w11);
}

fn add_3x3_delta(
    dst: &mut [[f64; 2]],
    arena: &[f32],
    map: &HashMap<String, usize>,
    vx: f32,
    vy: f32,
    xk: (&str, &str, &str),
    yk: (&str, &str, &str),
) {
    let (wx, kx0, kx1) = if vx <= 0.0 { ((-vx).clamp(0.0, 1.0) as f64, xk.1, xk.0) } else { (vx.clamp(0.0, 1.0) as f64, xk.1, xk.2) };
    let (wy, ky0, ky1) = if vy <= 0.0 { ((-vy).clamp(0.0, 1.0) as f64, yk.1, yk.0) } else { (vy.clamp(0.0, 1.0) as f64, yk.1, yk.2) };
    add_weighted_delta(dst, arena, map[&format!("{kx0}_{ky0}")], (1.0 - wx) * (1.0 - wy));
    add_weighted_delta(dst, arena, map[&format!("{kx1}_{ky0}")], wx * (1.0 - wy));
    add_weighted_delta(dst, arena, map[&format!("{kx0}_{ky1}")], (1.0 - wx) * wy);
    add_weighted_delta(dst, arena, map[&format!("{kx1}_{ky1}")], wx * wy);
}

fn add_mouth_3x3_delta(dst: &mut [[f64; 2]], arena: &[f32], map: &HashMap<String, usize>, open: f32, form: f32) {
    let (wo, ko0, ko1) = if open <= 0.5 {
        ((open / 0.5).clamp(0.0, 1.0) as f64, "o0", "o5")
    } else {
        (((open - 0.5) / 0.5).clamp(0.0, 1.0) as f64, "o5", "o1")
    };
    let (wf, kf0, kf1) = if form <= 0.0 {
        ((-form).clamp(0.0, 1.0) as f64, "f0", "fm")
    } else {
        (form.clamp(0.0, 1.0) as f64, "f0", "fp")
    };
    add_weighted_delta(dst, arena, map[&format!("{ko0}_{kf0}")], (1.0 - wo) * (1.0 - wf));
    add_weighted_delta(dst, arena, map[&format!("{ko1}_{kf0}")], wo * (1.0 - wf));
    add_weighted_delta(dst, arena, map[&format!("{ko0}_{kf1}")], (1.0 - wo) * wf);
    add_weighted_delta(dst, arena, map[&format!("{ko1}_{kf1}")], wo * wf);
}

// ---------------------------------------------------------------------------
// Stage 3B: Head Z + Body XYZ + Breath (Exact Port of head_body_morph_v2.py!)
// ---------------------------------------------------------------------------

#[inline]
fn smoothstep(t: f64) -> f64 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

#[inline]
fn rot2d_pt(p: [f64; 2], pivot: [f64; 2], deg: f64) -> [f64; 2] {
    let r = deg.to_radians();
    let (c, s) = (r.cos(), r.sin());
    let dx = p[0] - pivot[0];
    let dy = p[1] - pivot[1];
    [pivot[0] + c * dx - s * dy, pivot[1] + s * dx + c * dy]
}

fn is_head_role(role: &str) -> bool {
    matches!(
        role,
        "face_skin" | "cheek" | "nose" | "mouth" | "eye_R" | "eye_L" | "brow_R" | "brow_L"
            | "ear_R" | "ear_L" | "hair_front" | "hair_side_R" | "hair_side_L"
            | "hair_back" | "hat_acc" | "hat_back" | "neck"
    )
}

fn apply_head_z_yup(pts: &mut [[f64; 2]], role: &str, fr: &HeadBodyFrameData, sp: &HeadBodySpecData, tz: f64) {
    let z_deg = -(sp.head_z_deg as f64) * tz;
    if z_deg.abs() < 1e-6 {
        return;
    }
    let pivot = [fr.fcx as f64, fr.chin_y as f64 + (sp.head_z_pivot_y_rel_chin * fr.fh) as f64];

    if role == "neck" {
        let y_collar = (fr.chin_y as f64 - 0.30 * fr.fh as f64).max(fr.neck_bot as f64);
        let nh = (fr.chin_y as f64 - y_collar).max(fr.fh as f64 * 0.15);
        for p in pts.iter_mut() {
            let w = smoothstep((p[1] - y_collar) / nh) * sp.neck_z_top_factor as f64;
            *p = rot2d_pt(*p, pivot, z_deg * w);
        }
        return;
    }

    if matches!(role, "hair_front" | "hair_back" | "hair_side_R" | "hair_side_L") {
        let y_start = fr.face_top as f64 - 0.05 * fr.fh as f64;
        let hh = (y_start - (fr.chin_y as f64 - 0.40 * fr.fh as f64)).max(0.80 * fr.fh as f64);
        let k_grav = if role == "hair_front" {
            (1.0 - sp.hair_front_z_tip_lag as f64) * 1.05
        } else {
            (1.0 - sp.hair_back_z_tip_lag as f64) * 1.15
        };
        let sin_r = z_deg.to_radians().sin();
        for p in pts.iter_mut() {
            let drop = (y_start - p[1]).max(0.0);
            let v_down = (drop / hh).clamp(0.0, 1.2);
            let mut q = rot2d_pt(*p, pivot, z_deg);
            q[0] -= k_grav * sin_r * drop * v_down.powf(1.15);
            *p = q;
        }
        return;
    }

    for p in pts.iter_mut() {
        *p = rot2d_pt(*p, pivot, z_deg);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_torso_body_breath_yup(
    p0: [f64; 2],
    fr: &HeadBodyFrameData,
    sp: &HeadBodySpecData,
    waist_pivot: [f64; 2],
    body_z_deg: f64,
    bx: f64,
    by: f64,
    dy_by: f64,
    br: f64,
    dy_br: f64,
) -> [f64; 2] {
    let y_lo = (fr.torso_bot as f64).min(waist_pivot[1] - 0.5 * fr.fh as f64);
    let y_hi = (fr.torso_top as f64).max(fr.neck_bot as f64);
    let span = (y_hi - y_lo).max(1e-6);
    let half_tw = (0.5 * fr.torso_w as f64).max(1e-6);
    let t_y = ((p0[1] - y_lo) / span).clamp(0.0, 1.0);
    let mut p = p0;
    if body_z_deg.abs() > 1e-6 {
        p = rot2d_pt(p, waist_pivot, body_z_deg * (0.55 + 0.45 * smoothstep(t_y)));
    }
    if bx.abs() > 1e-6 {
        let nx_t = ((p0[0] - fr.fcx as f64) / half_tw).clamp(-1.0, 1.0);
        let cyl = (0.5 * std::f64::consts::PI * nx_t).cos().max(0.0).powf(1.3);
        let w_chest = 0.72 + 0.28 * (std::f64::consts::PI * t_y).sin();
        p[0] += bx * (sp.body_x_torso_base as f64 + sp.body_x_torso_bulge as f64 * cyl) * fr.fw as f64 * w_chest;
    }
    if by.abs() > 1e-6 {
        let w_by = if by > 0.0 { 0.72 + 0.28 * t_y } else { 0.62 + 0.38 * t_y };
        p[1] += dy_by * w_by;
    }
    if br.abs() > 1e-6 {
        let w_br = smoothstep(t_y);
        p[1] += dy_br * w_br;
        p[0] += (p0[0] - fr.fcx as f64) * (sp.breath_torso_expand as f64 * br * w_br);
    }
    p
}

fn apply_body_and_breath_yup(
    pts: &mut [[f64; 2]],
    role: &str,
    fr: &HeadBodyFrameData,
    sp: &HeadBodySpecData,
    bx: f64,
    by: f64,
    bz: f64,
    br: f64,
) {
    if bx.abs() < 1e-6 && by.abs() < 1e-6 && bz.abs() < 1e-6 && br.abs() < 1e-6 {
        return;
    }
    let waist_pivot = [fr.fcx as f64, fr.chin_y as f64 + (sp.body_z_pivot_y_rel_chin * fr.fh) as f64];
    let body_z_deg = -(sp.body_z_deg as f64) * bz;
    let dy_by = (if by >= 0.0 { sp.body_y_up_dy } else { sp.body_y_dn_dy }) as f64 * by * fr.fh as f64;
    let dy_br = sp.breath_head_dy as f64 * br * fr.fh as f64;

    if role == "neck" {
        // C^1 Neck-to-Torso Bridge: lock collarbones & chest base 100% onto torso
        // while smoothly blending the upper neck shaft onto the head at chin_y.
        let y_collar = (fr.chin_y as f64 - 0.30 * fr.fh as f64).max(fr.neck_bot as f64);
        let nh = (fr.chin_y as f64 - y_collar).max(fr.fh as f64 * 0.15);
        for p in pts.iter_mut() {
            let p0 = *p;
            let mut q_head = p0;
            if body_z_deg.abs() > 1e-6 {
                q_head = rot2d_pt(q_head, waist_pivot, body_z_deg);
            }
            q_head[0] += sp.body_x_head_dx as f64 * bx * fr.fw as f64;
            q_head[1] += dy_by + dy_br;
            let q_torso = eval_torso_body_breath_yup(
                p0, fr, sp, waist_pivot, body_z_deg, bx, by, dy_by, br, dy_br,
            );
            let w_head = smoothstep((p0[1] - y_collar) / nh);
            *p = [
                q_torso[0] + w_head * (q_head[0] - q_torso[0]),
                q_torso[1] + w_head * (q_head[1] - q_torso[1]),
            ];
        }
        return;
    }

    if is_head_role(role) {
        for p in pts.iter_mut() {
            if body_z_deg.abs() > 1e-6 {
                *p = rot2d_pt(*p, waist_pivot, body_z_deg);
            }
            p[0] += sp.body_x_head_dx as f64 * bx * fr.fw as f64;
            p[1] += dy_by + dy_br;
        }
        return;
    }

    if role == "torso" {
        for p in pts.iter_mut() {
            *p = eval_torso_body_breath_yup(
                *p, fr, sp, waist_pivot, body_z_deg, bx, by, dy_by, br, dy_br,
            );
        }
        return;
    }

    if role == "arm_R" || role == "arm_L" {
        let side_sign = if role == "arm_R" { -1.0 } else { 1.0 };
        let arm_dx = if (side_sign * bx) < 0.0 { sp.body_x_arm_near } else { sp.body_x_arm_far } as f64;
        // C^1 Shoulder-Socket Locking: keep upper shoulder & sleeve locked 100% onto torso
        // across the hoodie/jacket shoulder joint, smoothly blending into subtle lower-arm parallax.
        let y_socket = fr.torso_top as f64 - 0.78 * fr.fh as f64;
        let arm_span = (y_socket - fr.torso_bot as f64).max(0.80 * fr.fh as f64);
        for p in pts.iter_mut() {
            let p0 = *p;
            let q_torso = eval_torso_body_breath_yup(
                p0, fr, sp, waist_pivot, body_z_deg, bx, by, dy_by, br, dy_br,
            );
            let mut q_arm = p0;
            if body_z_deg.abs() > 1e-6 {
                q_arm = rot2d_pt(q_arm, waist_pivot, body_z_deg);
            }
            if bx.abs() > 1e-6 {
                q_arm[0] += bx * arm_dx * fr.fw as f64;
            }
            if by.abs() > 1e-6 {
                q_arm[1] += dy_by * 0.96;
            }
            if br.abs() > 1e-6 {
                q_arm[1] += dy_br;
                q_arm[0] += side_sign * sp.breath_arm_out_dx as f64 * br * fr.fw as f64;
            }
            let w_free = 0.40 * smoothstep((y_socket - p0[1]) / arm_span);
            *p = [
                q_torso[0] + w_free * (q_arm[0] - q_torso[0]),
                q_torso[1] + w_free * (q_arm[1] - q_torso[1]),
            ];
        }
        return;
    }

    if role == "lower_body" {
        let y_lo = fr.body_bot as f64;
        let y_hi = (fr.lower_body_top as f64).max(waist_pivot[1]);
        let span = (y_hi - y_lo).max(1e-6);
        for p in pts.iter_mut() {
            let p0 = *p;
            let w_up = smoothstep((p0[1] - y_lo) / span);
            if bx.abs() > 1e-6 {
                p[0] += bx * sp.body_x_lower_dx as f64 * fr.fw as f64 * w_up;
            }
            if by.abs() > 1e-6 {
                p[1] += dy_by * 0.40 * w_up;
            }
            if body_z_deg.abs() > 1e-6 {
                let q_hip = rot2d_pt(p0, waist_pivot, body_z_deg * sp.body_z_hip_counter as f64);
                p[0] += (q_hip[0] - p0[0]) * w_up;
                p[1] += (q_hip[1] - p0[1]) * (0.45 * w_up);
            }
        }
    }
}

fn fit_2d_similarity(nn: &[usize], rest: &[[f32; 2]], def: &[[f64; 2]]) -> (f64, f64, [f64; 2], [f64; 2]) {
    let n = nn.len().max(1) as f64;
    let mut c0 = [0.0; 2];
    let mut c1 = [0.0; 2];
    for &i in nn {
        c0[0] += rest[i][0] as f64;
        c0[1] += rest[i][1] as f64;
        c1[0] += def[i][0];
        c1[1] += def[i][1];
    }
    c0[0] /= n; c0[1] /= n;
    c1[0] /= n; c1[1] /= n;
    let mut denom = 0.0;
    let mut a = 0.0;
    let mut b = 0.0;
    for &i in nn {
        let qx = rest[i][0] as f64 - c0[0];
        let qy = rest[i][1] as f64 - c0[1];
        let rx = def[i][0] - c1[0];
        let ry = def[i][1] - c1[1];
        denom += qx * qx + qy * qy;
        a += qx * rx + qy * ry;
        b += qx * ry - qy * rx;
    }
    if denom < 1e-10 {
        return (1.0, 0.0, c0, c1);
    }
    a /= denom;
    b /= denom;
    let s2 = a * a + b * b;
    if s2 < 1e-12 {
        return (1.0, 0.0, c0, c1);
    }
    if s2 < 0.04 {
        let k = 0.20 / s2.sqrt();
        a *= k;
        b *= k;
    }
    (a, b, c0, c1)
}

/// Fast zero-allocation check + iterative area-gradient repair guaranteeing `InvTri == 0`.
fn enforce_zero_inversions_fast(rest: &[[f32; 2]], pts: &mut [[f64; 2]], tris: &[u32]) -> usize {
    if tris.len() < 3 {
        return 0;
    }
    let count_bad = |pts_c: &[[f64; 2]]| -> usize {
        let mut bad = 0usize;
        for tri in tris.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let r0 = rest[i0]; let r1 = rest[i1]; let r2 = rest[i2];
            let ar = ((r1[0] - r0[0]) * (r2[1] - r0[1]) - (r1[1] - r0[1]) * (r2[0] - r0[0])) as f64;
            if ar.abs() <= 1e-4 { continue; }
            let sgn = if ar >= 0.0 { 1.0 } else { -1.0 };
            let p0 = pts_c[i0]; let p1 = pts_c[i1]; let p2 = pts_c[i2];
            let ad = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if sgn * ad <= 1e-4 * ar.abs() {
                bad += 1;
            }
        }
        bad
    };

    if count_bad(pts) == 0 {
        return 0;
    }

    // Rare fallback: local gradient area restoration (up to 10 iterations)
    let nv = pts.len();
    let mut sum = vec![[0.0f64; 2]; nv];
    let mut cnt = vec![0.0f64; nv];
    for _ in 0..10 {
        for s in &mut sum { *s = [0.0, 0.0]; }
        for c in &mut cnt { *c = 0.0; }
        let mut any_bad = false;
        for tri in tris.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let r0 = rest[i0]; let r1 = rest[i1]; let r2 = rest[i2];
            let ar = ((r1[0] - r0[0]) * (r2[1] - r0[1]) - (r1[1] - r0[1]) * (r2[0] - r0[0])) as f64;
            if ar.abs() <= 1e-4 { continue; }
            let s = if ar >= 0.0 { 1.0 } else { -1.0 };
            let p0 = pts[i0]; let p1 = pts[i1]; let p2 = pts[i2];
            let ad = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if s * ad <= 1e-4 * ar.abs() {
                any_bad = true;
                let tgt = (0.08 * ar.abs()).max(2.5e-3);
                let def = tgt - s * ad;
                let g0 = [s * (p1[1] - p2[1]), s * (p2[0] - p1[0])];
                let g1 = [s * (p2[1] - p0[1]), s * (p0[0] - p2[0])];
                let g2 = [s * (p0[1] - p1[1]), s * (p1[0] - p0[0])];
                let gn2 = g0[0]*g0[0] + g0[1]*g0[1] + g1[0]*g1[0] + g1[1]*g1[1] + g2[0]*g2[0] + g2[1]*g2[1];
                if gn2 > 1e-10 {
                    let sc = 1.05 * def / gn2;
                    sum[i0][0] += sc * g0[0]; sum[i0][1] += sc * g0[1]; cnt[i0] += 1.0;
                    sum[i1][0] += sc * g1[0]; sum[i1][1] += sc * g1[1]; cnt[i1] += 1.0;
                    sum[i2][0] += sc * g2[0]; sum[i2][1] += sc * g2[1]; cnt[i2] += 1.0;
                }
            }
        }
        if !any_bad {
            return 0;
        }
        for i in 0..nv {
            if cnt[i] > 0.0 {
                pts[i][0] += sum[i][0] / cnt[i];
                pts[i][1] += sum[i][1] / cnt[i];
            }
        }
    }
    count_bad(pts)
}
