//! Native Rust Cubism-5-Calibrated Pendulum ODE Simulator & Secondary Mesh Physics (`eval_cantilever_sway`,
//! `eval_fuwa_bounce`, `eval_skinning_chain`, `eval_eye_jiggle`).

use crate::loader::{CantileverData, EyeJiggleData, FuwaData, PhysicsBinding};
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct PendulumInput {
    param_id: String,
    weight: f32,
    input_type: String,
    reflect: bool,
}

#[derive(Debug, Clone)]
struct PendulumOutput {
    param_id: String,
    vertex_index: usize,
    scale: f32,
    weight: f32,
    output_type: String,
    reflect: bool,
}

#[derive(Debug, Clone)]
struct PendulumParticle {
    pos: [f32; 2],
    last_pos: [f32; 2],
    vel: [f32; 2],
    mobility: f32,
    delay: f32,
    acceleration: f32,
    radius: f32,
}

#[derive(Debug, Clone)]
struct PendulumGroup {
    inputs: Vec<PendulumInput>,
    outputs: Vec<PendulumOutput>,
    particles: Vec<PendulumParticle>,
    norm_pos: [f32; 3],
    norm_ang: [f32; 3],
    last_in_angle: f32,
}

#[derive(Debug, Clone)]
pub struct PhysicsState {
    gravity: [f32; 2],
    wind: [f32; 2],
    groups: Vec<PendulumGroup>,
    outputs: HashMap<String, f32>,
}

fn std_param_range(id: &str) -> (f32, f32, f32) {
    match id {
        "ParamAngleX" | "ParamAngleY" | "ParamAngleZ" => (-30.0, 0.0, 30.0),
        "ParamBodyAngleX" | "ParamBodyAngleY" | "ParamBodyAngleZ" => (-10.0, 0.0, 10.0),
        "ParamBreath" | "ParamEyeLOpen" | "ParamEyeROpen" | "ParamMouthOpenY" => (0.0, 0.0, 1.0),
        _ => (-1.0, 0.0, 1.0),
    }
}

fn normalize_param(val: f32, p_min: f32, p_def: f32, p_max: f32, n_min: f32, n_def: f32, n_max: f32, reflect: bool) -> f32 {
    let v = val.clamp(p_min, p_max);
    let mut t = if v >= p_def {
        let d = (p_max - p_def).max(1e-6);
        n_def + (v - p_def) / d * (n_max - n_def)
    } else {
        let d = (p_def - p_min).max(1e-6);
        n_def - (p_def - v) / d * (n_def - n_min)
    };
    if reflect {
        t = -t;
    }
    t
}

impl PhysicsState {
    pub fn from_physics_json(doc: &serde_json::Value) -> Self {
        let grav = &doc["Meta"]["EffectiveForces"]["Gravity"];
        let wind = &doc["Meta"]["EffectiveForces"]["Wind"];
        let gravity = [
            grav["X"].as_f64().unwrap_or(0.0) as f32,
            grav["Y"].as_f64().unwrap_or(-1.0) as f32,
        ];
        let wind_v = [
            wind["X"].as_f64().unwrap_or(0.0) as f32,
            wind["Y"].as_f64().unwrap_or(0.0) as f32,
        ];

        let mut groups = Vec::new();
        if let Some(arr) = doc["PhysicsSettings"].as_array() {
            for item in arr {
                let mut inputs = Vec::new();
                if let Some(in_arr) = item["Input"].as_array() {
                    for inp in in_arr {
                        inputs.push(PendulumInput {
                            param_id: inp["Source"]["Id"].as_str().unwrap_or("").to_string(),
                            weight: inp["Weight"].as_f64().unwrap_or(0.0) as f32,
                            input_type: inp["Type"].as_str().unwrap_or("X").to_string(),
                            reflect: inp["Reflect"].as_bool().unwrap_or(false),
                        });
                    }
                }
                let mut outputs = Vec::new();
                if let Some(out_arr) = item["Output"].as_array() {
                    for outp in out_arr {
                        outputs.push(PendulumOutput {
                            param_id: outp["Destination"]["Id"].as_str().unwrap_or("").to_string(),
                            vertex_index: outp["VertexIndex"].as_u64().unwrap_or(1) as usize,
                            scale: outp["Scale"].as_f64().unwrap_or(1.0) as f32,
                            weight: outp["Weight"].as_f64().unwrap_or(100.0) as f32,
                            output_type: outp["Type"].as_str().unwrap_or("Angle").to_string(),
                            reflect: outp["Reflect"].as_bool().unwrap_or(false),
                        });
                    }
                }
                let mut particles = Vec::new();
                if let Some(v_arr) = item["Vertices"].as_array() {
                    for v in v_arr {
                        let px = v["Position"]["X"].as_f64().unwrap_or(0.0) as f32;
                        let py = v["Position"]["Y"].as_f64().unwrap_or(0.0) as f32;
                        particles.push(PendulumParticle {
                            pos: [px, py],
                            last_pos: [px, py],
                            vel: [0.0, 0.0],
                            mobility: v["Mobility"].as_f64().unwrap_or(0.95) as f32,
                            delay: v["Delay"].as_f64().unwrap_or(0.8) as f32,
                            acceleration: v["Acceleration"].as_f64().unwrap_or(1.2) as f32,
                            radius: v["Radius"].as_f64().unwrap_or(10.0) as f32,
                        });
                    }
                }
                let np = &item["Normalization"]["Position"];
                let na = &item["Normalization"]["Angle"];
                let norm_pos = [
                    np["Minimum"].as_f64().unwrap_or(-10.0) as f32,
                    np["Default"].as_f64().unwrap_or(0.0) as f32,
                    np["Maximum"].as_f64().unwrap_or(10.0) as f32,
                ];
                let norm_ang = [
                    na["Minimum"].as_f64().unwrap_or(-10.0) as f32,
                    na["Default"].as_f64().unwrap_or(0.0) as f32,
                    na["Maximum"].as_f64().unwrap_or(10.0) as f32,
                ];
                groups.push(PendulumGroup {
                    inputs,
                    outputs,
                    particles,
                    norm_pos,
                    norm_ang,
                    last_in_angle: 0.0,
                });
            }
        }

        Self {
            gravity,
            wind: wind_v,
            groups,
            outputs: HashMap::new(),
        }
    }

    pub fn reset(&mut self) {
        for g in &mut self.groups {
            let mut acc_y = 0.0f32;
            for (i, p) in g.particles.iter_mut().enumerate() {
                if i > 0 {
                    acc_y += p.radius;
                }
                p.pos = [0.0, acc_y];
                p.last_pos = [0.0, acc_y];
                p.vel = [0.0, 0.0];
            }
            g.last_in_angle = 0.0;
        }
        self.outputs.clear();
    }

    /// Advance all pendulum chains by `dt_sec` using exact Cubism Version 3 damped integration.
    pub fn step(&mut self, params: &HashMap<String, f32>, dt_sec: f32) -> &HashMap<String, f32> {
        let dt = dt_sec.clamp(1.0 / 240.0, 1.0 / 20.0);
        let air_res = 5.0f32;
        self.outputs.clear();

        for g in &mut self.groups {
            if g.particles.len() < 2 {
                continue;
            }
            let mut total_tx = 0.0f32;
            let mut total_ty = 0.0f32;
            let mut total_ang = 0.0f32;

            for inp in &g.inputs {
                let (pmin, pdef, pmax) = std_param_range(&inp.param_id);
                let val = *params.get(&inp.param_id).unwrap_or(&pdef);
                let w = inp.weight * 0.01;
                match inp.input_type.as_str() {
                    "X" => {
                        total_tx += normalize_param(
                            val, pmin, pdef, pmax, g.norm_pos[0], g.norm_pos[1], g.norm_pos[2], inp.reflect,
                        ) * w;
                    }
                    "Y" => {
                        total_ty += normalize_param(
                            val, pmin, pdef, pmax, g.norm_pos[0], g.norm_pos[1], g.norm_pos[2], inp.reflect,
                        ) * w;
                    }
                    _ => {
                        total_ang += normalize_param(
                            val, pmin, pdef, pmax, g.norm_ang[0], g.norm_ang[1], g.norm_ang[2], inp.reflect,
                        ) * w;
                    }
                }
            }

            let ang_rad = total_ang.to_radians();
            let c = ang_rad.cos();
            let s = ang_rad.sin();
            let gx = self.gravity[0] * c - self.gravity[1] * s + self.wind[0];
            let gy = self.gravity[0] * s + self.gravity[1] * c + self.wind[1];

            // Root particle (index 0) tracks total translation
            g.particles[0].last_pos = g.particles[0].pos;
            g.particles[0].pos = [total_tx, total_ty];

            for i in 1..g.particles.len() {
                let prev_pos = g.particles[i - 1].pos;
                let p = &mut g.particles[i];
                let delay = p.delay.max(0.05) * dt * 30.0;
                let accel_force = [gx * p.acceleration, -gy * p.acceleration];
                p.last_pos = p.pos;
                // Predicted position from velocity + gravity/wind force
                let fx = p.pos[0] + p.vel[0] * delay + accel_force[0] * delay * delay;
                let fy = p.pos[1] + p.vel[1] * delay + accel_force[1] * delay * delay;

                // Constrain strictly onto radius circle around parent particle
                let dx = fx - prev_pos[0];
                let dy = fy - prev_pos[1];
                let dist = (dx * dx + dy * dy).sqrt().max(1e-6);
                let nx = dx / dist;
                let ny = dy / dist;
                let new_pos = [prev_pos[0] + nx * p.radius, prev_pos[1] + ny * p.radius];

                // Update velocity with exact Cubism SDK mobility * air-resistance damping
                let vx = (new_pos[0] - p.last_pos[0]) / delay.max(1e-4);
                let vy = (new_pos[1] - p.last_pos[1]) / delay.max(1e-4);
                let damp = (1.0 - air_res * dt * (1.0 - p.mobility * 0.55)).clamp(0.0, 0.999);
                let gain = p.mobility * damp;
                p.vel = [(vx * gain).clamp(-60.0, 60.0), (vy * gain).clamp(-60.0, 60.0)];
                p.pos = new_pos;
            }
            g.last_in_angle = total_ang;

            // Emit normalized output parameters (exact Cubism relative segment angle for multi-bone chains!)
            for outp in &g.outputs {
                let vi = outp.vertex_index.min(g.particles.len() - 1).max(1);
                let par = g.particles[vi - 1].pos;
                let cur = g.particles[vi].pos;
                let dx = cur[0] - par[0];
                let dy = cur[1] - par[1];
                let raw = match outp.output_type.as_str() {
                    "X" => dx / g.particles[vi].radius.max(1e-4),
                    "Y" => (dy - g.particles[vi].radius) / g.particles[vi].radius.max(1e-4),
                    _ => {
                        let cur_ang = dx.atan2(dy.max(1e-4));
                        let par_ang = if vi >= 2 {
                            let gp = g.particles[vi - 2].pos;
                            (par[0] - gp[0]).atan2((par[1] - gp[1]).max(1e-4))
                        } else {
                            0.0
                        };
                        let mut rel = cur_ang - par_ang;
                        while rel > std::f32::consts::PI { rel -= std::f32::consts::TAU; }
                        while rel < -std::f32::consts::PI { rel += std::f32::consts::TAU; }
                        rel
                    }
                };
                let sign = if outp.reflect { -1.0 } else { 1.0 };
                let is_deg_bone = outp.param_id.contains("Rotation");
                // `outp.scale` for Rotation bones is ALREADY in degrees (10..30 in physics3.json)!
                let mut v = raw * outp.scale * (outp.weight * 0.01) * sign;
                if is_deg_bone {
                    v = v.clamp(-18.0, 18.0);
                } else {
                    v = v.clamp(-1.40, 1.40);
                }
                self.outputs.insert(outp.param_id.clone(), v);
            }
        }
        &self.outputs
    }

    pub fn outputs(&self) -> &HashMap<String, f32> {
        &self.outputs
    }
}

// ---------------------------------------------------------------------------
// Stage 4 Secondary Mesh Physics Deformers (Y-up space, matching physics_morph_v2.py!)
// ---------------------------------------------------------------------------

pub fn apply_binding_physics_yup(
    pts_yup: &mut [[f64; 2]],
    binding: &PhysicsBinding,
    phys_p: &HashMap<String, f32>,
    fw: f64,
    x_axis: f64,
) {
    if pts_yup.is_empty() {
        return;
    }

    // Extract primary/secondary/fuwa parameter values matching standard VTuber & physics3_gen naming
    let get = |k: &str| -> f64 { *phys_p.get(k).unwrap_or(&0.0) as f64 };
    let (p1, p2, p_fuwa) = match binding.phys_role.as_str() {
        "hair_front" | "bangs_shadow" => (get("ParamHairFront"), get("ParamHairFront2"), get("ParamHairFrontFuwa")),
        "hair_side_R" => {
            let mut s1 = get("ParamHairSideR");
            let mut s2 = get("ParamHairSideR2");
            if s1.abs() < 1e-6 { s1 = get("ParamHairSideL"); }
            if binding.is_outer_side { s1 = (s1 * 1.15).clamp(-1.45, 1.45); s2 = (s2 * 1.15).clamp(-1.45, 1.45); }
            (s1, s2, get("ParamHairSideFuwa"))
        }
        "hair_side_L" => {
            let mut s1 = get("ParamHairSideL");
            let mut s2 = get("ParamHairSideL2");
            if s2.abs() < 1e-6 { s2 = get("ParamHairSideR2"); }
            if binding.is_outer_side { s1 = (s1 * 1.15).clamp(-1.45, 1.45); s2 = (s2 * 1.15).clamp(-1.45, 1.45); }
            (s1, s2, get("ParamHairSideFuwa"))
        }
        "hair_back" => (get("ParamHairBack"), get("ParamHairBack2"), get("ParamHairBackFuwa")),
        "ahoge" => (get("ParamHairAhoge"), 0.0, 0.0),
        "robe_R" => (get("ParamRobeR"), 0.0, get("ParamRobeFuwa")),
        "robe_L" => (get("ParamRobeL"), 0.0, get("ParamRobeFuwa")),
        "skirt" => (get("ParamSkirt"), 0.0, get("ParamSkirt2")),
        "accessory_pendant" => (get("ParamAccessory1"), get("ParamAccessory2"), 0.0),
        "braid" => {
            if let Some(ref pivots) = binding.skin_pivots_yup {
                let n = pivots.len();
                let mut angles = Vec::with_capacity(n);
                let mut has_any = false;
                for k in 0..n {
                    let key = format!("Param_Angle_Rotation_{}_BraidL", k + 1);
                    let mut a = get(&key);
                    if a.abs() < 1e-6 {
                        let hs = get("ParamHairSideL");
                        a = (hs * (4.0 + 3.2 * k as f64)).clamp(-32.0, 32.0);
                    }
                    if a.abs() > 1e-5 { has_any = true; }
                    angles.push(a);
                }
                if has_any {
                    apply_skinning_chain_yup(pts_yup, pivots, &angles);
                }
            }
            return;
        }
        "eye_iris" | "eye_highlight" => {
            if let Some(ref ej) = binding.eye_jiggle {
                apply_eye_jiggle_yup(pts_yup, binding.phys_role == "eye_highlight", ej, phys_p, fw);
            }
            return;
        }
        _ => (0.0, 0.0, 0.0),
    };

    if let Some(ref cspec) = binding.cantilever {
        if p1.abs() > 1e-6 || p2.abs() > 1e-6 {
            apply_cantilever_sway_yup(pts_yup, p1, p2, cspec, fw);
        }
    }
    if let Some(ref fspec) = binding.fuwa {
        if p_fuwa.abs() > 1e-6 {
            apply_fuwa_bounce_yup(pts_yup, p_fuwa, fspec, fw, x_axis);
        }
    }
}

fn apply_cantilever_sway_yup(pts: &mut [[f64; 2]], p1: f64, p2: f64, spec: &CantileverData, fw: f64) {
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for p in pts.iter() {
        x0 = x0.min(p[0]); x1 = x1.max(p[0]);
        y0 = y0.min(p[1]); y1 = y1.max(p[1]);
    }
    let w = (x1 - x0).max(1e-6);
    let h = (y1 - y0).max(1e-6);
    let cx = 0.5 * (x0 + x1);

    if spec.rigid_blend >= 0.999 && spec.rigid_deg.abs() > 1e-6 {
        let py = if spec.anchor == "top" { y1 } else { y0 };
        let rad = ((spec.rigid_deg as f64) * p1).to_radians();
        let (cs, sn) = (rad.cos(), rad.sin());
        for p in pts.iter_mut() {
            let rx = p[0] - cx;
            let ry = p[1] - py;
            p[0] = cx + cs * rx - sn * ry;
            p[1] = py + sn * rx + cs * ry;
        }
        return;
    }

    let half_lat = 0.5 * w;
    let sign_anc = if spec.anchor == "bottom" { -1.0 } else { 1.0 };
    let scale = if spec.rel_to_h { h } else { fw };

    for p in pts.iter_mut() {
        let s = if spec.anchor == "bottom" {
            ((p[1] - y0) / h).clamp(0.0, 1.0)
        } else {
            ((y1 - p[1]) / h).clamp(0.0, 1.0)
        };
        let lat = p[0] - cx;
        let mut dx = 0.0;
        let mut dy = 0.0;

        if p1.abs() > 1e-8 {
            let eff = if p1 >= 0.0 { p1 } else { p1 * spec.neg_scale as f64 };
            let ab = eff.abs();
            let w1 = s.powf(spec.alpha as f64);
            let w1_arc = s.powf(spec.arc_alpha as f64);
            let w1_tilt = s.powf(spec.tilt_alpha as f64);
            dx += (spec.amp_x as f64 * scale) * eff * w1;
            dy += (spec.amp_y as f64 * scale) * eff * w1;
            dy += sign_anc * (spec.arc_lift as f64 * scale) * ab * w1_arc;
            if spec.tilt_rad.abs() > 1e-8 {
                let u_lat = (lat / half_lat.max(1e-6)).clamp(-1.25, 1.25);
                let lever = u_lat * half_lat.min(0.85 * fw);
                dy += sign_anc * (spec.tilt_rad as f64 * eff) * w1_tilt * lever;
            }
            if spec.width_fan.abs() > 1e-8 {
                dx += (spec.width_fan as f64 * scale) * ab * w1 * (lat / half_lat.max(1e-6));
            }
        }

        if p2.abs() > 1e-8 && (spec.amp_x_s2.abs() > 1e-8 || spec.amp_y_s2.abs() > 1e-8) {
            let eff = if p2 >= 0.0 { p2 } else { p2 * spec.neg_scale_s2 as f64 };
            let ab = eff.abs();
            let w2 = s.powf(spec.alpha_s2 as f64);
            let w2_arc = s.powf((spec.alpha_s2 as f64 - 0.4).max(1.2));
            dx += (spec.amp_x_s2 as f64 * scale) * eff * w2;
            dy += (spec.amp_y_s2 as f64 * scale) * eff * w2;
            dy += sign_anc * (spec.arc_lift_s2 as f64 * scale) * ab * w2_arc;
            if spec.tilt_rad_s2.abs() > 1e-8 {
                let u_lat = (lat / half_lat.max(1e-6)).clamp(-1.25, 1.25);
                let lever = u_lat * half_lat.min(0.85 * fw);
                dy += sign_anc * (spec.tilt_rad_s2 as f64 * eff) * w2 * lever;
            }
        }

        p[0] += dx;
        p[1] += dy;
    }
}

fn apply_fuwa_bounce_yup(pts: &mut [[f64; 2]], p_fuwa: f64, spec: &FuwaData, fw: f64, x_axis: f64) {
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for p in pts.iter() {
        x0 = x0.min(p[0]); x1 = x1.max(p[0]);
        y0 = y0.min(p[1]); y1 = y1.max(p[1]);
    }
    let w = (x1 - x0).max(1e-6);
    let h = (y1 - y0).max(1e-6);
    let cx = 0.5 * (x0 + x1);
    let half_lat = 0.5 * w;
    let rel_c = (cx - x_axis) / fw.max(1e-6);
    let dz = (spec.center_deadzone as f64).max(1e-4);
    let side_blend = (rel_c / dz).clamp(-1.0, 1.0);
    let centered_blend = 1.0 - side_blend.abs();
    let gain_x = if p_fuwa >= 0.0 { p_fuwa } else { p_fuwa * spec.neg_inward_ratio as f64 };
    let gain_y = if p_fuwa >= 0.0 { p_fuwa } else { p_fuwa * spec.neg_drop_ratio as f64 };
    let spans_both = x0 < x_axis - 0.05 * fw && x1 > x_axis + 0.05 * fw;

    for p in pts.iter_mut() {
        let s = if spec.anchor == "bottom" {
            ((p[1] - y0) / h).clamp(0.0, 1.0)
        } else {
            ((y1 - p[1]) / h).clamp(0.0, 1.0)
        };
        let wx = s.powf(spec.alpha_x as f64);
        let wy = s.powf(spec.alpha_y as f64);
        let u_axis = ((p[0] - x_axis) / half_lat.max(0.35 * fw)).clamp(-1.35, 1.35);
        let dx = if spans_both {
            (spec.fan_x as f64 * fw) * gain_x * wx * u_axis
        } else {
            side_blend * (spec.outward_x as f64 * fw) * gain_x * wx
                + centered_blend * (spec.fan_x as f64 * fw) * gain_x * wx * u_axis
        };
        let dy = (spec.lift_y as f64 * fw) * gain_y * wy;
        p[0] += dx;
        p[1] += dy;
    }
}

fn apply_skinning_chain_yup(pts: &mut [[f64; 2]], pivots: &[[f32; 2]], angles_deg: &[f64]) {
    let n = pivots.len();
    if n < 2 {
        return;
    }
    // Exact 2D Forward-Kinematic rigid transforms matching physics_morph_v2.py (with smooth angle envelope)
    let mut cur_piv = vec![[0.0f64; 2]; n];
    let mut cum_ang = vec![0.0f64; n];
    cur_piv[0] = [pivots[0][0] as f64, pivots[0][1] as f64];
    let max_cum_rad = 24.0f64.to_radians();
    cum_ang[0] = (angles_deg[0].clamp(-12.0, 12.0).to_radians()).clamp(-max_cum_rad, max_cum_rad);

    for k in 1..n {
        let seg_x = pivots[k][0] as f64 - pivots[k - 1][0] as f64;
        let seg_y = pivots[k][1] as f64 - pivots[k - 1][1] as f64;
        let (c, s) = (cum_ang[k - 1].cos(), cum_ang[k - 1].sin());
        cur_piv[k] = [
            cur_piv[k - 1][0] + c * seg_x - s * seg_y,
            cur_piv[k - 1][1] + s * seg_x + c * seg_y,
        ];
        let step_rad = angles_deg[k].clamp(-10.0, 10.0).to_radians() * 0.55;
        cum_ang[k] = (cum_ang[k - 1] + step_rad).clamp(-max_cum_rad, max_cum_rad);
    }

    let y_top = pivots[0][1] as f64;
    let y_bot = pivots[n - 1][1] as f64;
    let span = (y_top - y_bot).abs().max(1e-6);

    for p in pts.iter_mut() {
        let s = ((y_top - p[1]) / span).clamp(0.0, 1.0) * ((n - 1) as f64);
        let k0 = (s.floor() as usize).min(n - 2);
        let k1 = k0 + 1;
        let f = (s - k0 as f64).clamp(0.0, 1.0);
        let w1 = f * f * (3.0 - 2.0 * f);
        let w0 = 1.0 - w1;

        let transform = |k: usize, pt: [f64; 2]| -> [f64; 2] {
            let rx = pt[0] - pivots[k][0] as f64;
            let ry = pt[1] - pivots[k][1] as f64;
            let (c, s) = (cum_ang[k].cos(), cum_ang[k].sin());
            [cur_piv[k][0] + c * rx - s * ry, cur_piv[k][1] + s * rx + c * ry]
        };
        let q0 = transform(k0, *p);
        let q1 = transform(k1, *p);
        p[0] = w0 * q0[0] + w1 * q1[0];
        p[1] = w0 * q0[1] + w1 * q1[1];
    }
}

fn apply_eye_jiggle_yup(
    pts: &mut [[f64; 2]],
    is_hl: bool,
    ej: &EyeJiggleData,
    phys_p: &HashMap<String, f32>,
    fw: f64,
) {
    let (px, py) = if is_hl {
        (
            *phys_p.get("ParamEyeHighlightX").unwrap_or(&0.0) as f64,
            *phys_p.get("ParamEyeHighlightY").unwrap_or(&0.0) as f64,
        )
    } else {
        (
            *phys_p.get("ParamEyeJiggleX").unwrap_or(&0.0) as f64,
            *phys_p.get("ParamEyeJiggleY").unwrap_or(&0.0) as f64,
        )
    };
    if px.abs() < 1e-6 && py.abs() < 1e-6 {
        return;
    }
    let dx = (if is_hl { ej.hl_amp_x } else { ej.iris_amp_x }) as f64 * fw * px;
    let dy = (if is_hl { ej.hl_amp_y } else { ej.iris_amp_y }) as f64 * fw * py;
    for p in pts.iter_mut() {
        p[0] += dx;
        p[1] += dy;
    }
}
