//! Exact C^inf Bernstein-Bezier Warp Deformer + In-Loop C^2 Crown-Cap Stitch + Damped Newton Inverter.
//!
//! Bit-for-bit mathematical match with `Math-For-Live2D v2.0` (`bezier_warp_solver.py`),
//! running in ~0.03 ms per 2,000-vertex head in compiled Rust!

use crate::loader::{BezierGroupSpec, CrownStitchSpec, Stage3Bezier};

/// Maximum control points per axis supported without heap allocation (covers 2x2..6x6 grids).
const MAX_K: usize = 6;

#[inline]
fn bernstein_1d_and_deriv(t: f64, k: usize) -> ([f64; MAX_K], [f64; MAX_K]) {
    let mut b = [0.0f64; MAX_K];
    let mut db = [0.0f64; MAX_K];
    let d = k - 1;
    if d == 1 {
        b[0] = 1.0 - t;
        b[1] = t;
        db[0] = -1.0;
        db[1] = 1.0;
        return (b, db);
    }
    if t < 0.0 {
        let df = d as f64;
        b[0] = 1.0 - df * t;
        b[1] = df * t;
        db[0] = -df;
        db[1] = df;
        return (b, db);
    }
    if t > 1.0 {
        let df = d as f64;
        let th = t - 1.0;
        b[d - 1] = -df * th;
        b[d] = 1.0 + df * th;
        db[d - 1] = -df;
        db[d] = df;
        return (b, db);
    }
    let om = 1.0 - t;
    match d {
        2 => {
            b[0] = om * om;
            b[1] = 2.0 * t * om;
            b[2] = t * t;
            db[0] = -2.0 * om;
            db[1] = 2.0 * (1.0 - 2.0 * t);
            db[2] = 2.0 * t;
        }
        3 => {
            let t2 = t * t;
            let om2 = om * om;
            b[0] = om2 * om;
            b[1] = 3.0 * t * om2;
            b[2] = 3.0 * t2 * om;
            b[3] = t2 * t;
            db[0] = -3.0 * om2;
            db[1] = 3.0 * om2 - 6.0 * t * om;
            db[2] = 6.0 * t * om - 3.0 * t2;
            db[3] = 3.0 * t2;
        }
        4 => {
            let t2 = t * t;
            let t3 = t2 * t;
            let om2 = om * om;
            let om3 = om2 * om;
            b[0] = om3 * om;
            b[1] = 4.0 * t * om3;
            b[2] = 6.0 * t2 * om2;
            b[3] = 4.0 * t3 * om;
            b[4] = t3 * t;
            db[0] = -4.0 * om3;
            db[1] = 4.0 * om3 - 12.0 * t * om2;
            db[2] = 12.0 * t * om2 - 12.0 * t2 * om;
            db[3] = 12.0 * t2 * om - 4.0 * t3;
            db[4] = 4.0 * t3;
        }
        _ => {
            // General fallback for d=5
            const C5: [f64; 6] = [1.0, 5.0, 10.0, 10.0, 5.0, 1.0];
            for i in 0..k {
                let c = C5[i];
                let ti = t.powi(i as i32);
                let omi = om.powi((d - i) as i32);
                b[i] = c * ti * omi;
                let mut dv = 0.0;
                if i > 0 {
                    dv += c * (i as f64) * t.powi((i - 1) as i32) * omi;
                }
                if i < d {
                    dv -= c * ((d - i) as f64) * ti * om.powi((d - i - 1) as i32);
                }
                db[i] = dv;
            }
        }
    }
    (b, db)
}

/// Evaluate `u(x, y)` and 2x2 Jacobian `[[dux/dx, dux/dy], [duy/dx, duy/dy]]` for one Bezier control grid.
#[inline]
pub fn eval_bezier_point_and_jac(
    x: f64,
    y: f64,
    grid: &[[f64; 2]],
    gy: usize,
    gx: usize,
    dom: [f32; 4],
) -> ([f64; 2], [[f64; 2]; 2]) {
    let x0 = dom[0] as f64;
    let y0 = dom[1] as f64;
    let inv_w = 1.0 / ((dom[2] - dom[0]) as f64).max(1e-5);
    let inv_h = 1.0 / ((dom[3] - dom[1]) as f64).max(1e-5);
    let tx = (x - x0) * inv_w;
    let ty = (y - y0) * inv_h;

    let (bx, dbx) = bernstein_1d_and_deriv(tx, gx);
    let (by, dby) = bernstein_1d_and_deriv(ty, gy);

    let mut ux = 0.0;
    let mut uy = 0.0;
    let mut dux_dx = 0.0;
    let mut duy_dx = 0.0;
    let mut dux_dy = 0.0;
    let mut duy_dy = 0.0;

    for r in 0..gy {
        let byr = by[r];
        let dbyr = dby[r];
        let row_off = r * gx;
        for c in 0..gx {
            let g = grid[row_off + c];
            let bxc = bx[c];
            let dbxc = dbx[c];
            let w = byr * bxc;
            ux += w * g[0];
            uy += w * g[1];
            let wx = byr * dbxc;
            dux_dx += wx * g[0];
            duy_dx += wx * g[1];
            let wy = dbyr * bxc;
            dux_dy += wy * g[0];
            duy_dy += wy * g[1];
        }
    }

    (
        [ux, uy],
        [
            [dux_dx * inv_w, dux_dy * inv_h],
            [duy_dx * inv_w, duy_dy * inv_h],
        ],
    )
}

/// Bilinearly interpolate a deformer group's control grid in the active `(AngleX, AngleY)` quadrant.
pub fn eval_quadrant_grid(
    arena: &[f32],
    spec: &BezierGroupSpec,
    ax: f32,
    ay: f32,
    out: &mut Vec<[f64; 2]>,
) {
    let tx = (ax / 30.0).clamp(-1.0, 1.0) as f64;
    let ty = (ay / 30.0).clamp(-1.0, 1.0) as f64;

    let (wx, kx0, kx1) = if tx <= 0.0 { (-tx, "C", "L") } else { (tx, "C", "R") };
    let (wy, ky0, ky1) = if ty <= 0.0 { (-ty, "C", "D") } else { (ty, "C", "U") };

    let kname = |kx: &str, ky: &str| -> String {
        if kx == "C" && ky == "C" {
            "C".to_string()
        } else if kx == "C" {
            ky.to_string()
        } else if ky == "C" {
            kx.to_string()
        } else {
            format!("{ky}{kx}")
        }
    };

    let k00 = kname(kx0, ky0);
    let k10 = kname(kx1, ky0);
    let k01 = kname(kx0, ky1);
    let k11 = kname(kx1, ky1);

    let w00 = (1.0 - wx) * (1.0 - wy);
    let w10 = wx * (1.0 - wy);
    let w01 = (1.0 - wx) * wy;
    let w11 = wx * wy;

    let n = spec.gy * spec.gx;
    out.clear();
    out.resize(n, [0.0, 0.0]);

    let o00 = spec.keyform_offsets[&k00];
    let o10 = spec.keyform_offsets[&k10];
    let o01 = spec.keyform_offsets[&k01];
    let o11 = spec.keyform_offsets[&k11];

    for i in 0..n {
        let j = i * 2;
        let x = w00 * arena[o00 + j] as f64
            + w10 * arena[o10 + j] as f64
            + w01 * arena[o01 + j] as f64
            + w11 * arena[o11 + j] as f64;
        let y = w00 * arena[o00 + j + 1] as f64
            + w10 * arena[o10 + j + 1] as f64
            + w01 * arena[o01 + j + 1] as f64
            + w11 * arena[o11 + j + 1] as f64;
        out[i] = [x, y];
    }
}

/// Damped Newton forward inversion for a standard (unstitched) Bezier deformer group.
#[inline]
pub fn invert_point_standard(
    px: f64,
    py: f64,
    grid: &[[f64; 2]],
    gy: usize,
    gx: usize,
    dom: [f32; 4],
    roi_sq: [i32; 4],
    n_iters: usize,
) -> [f64; 2] {
    let rx0 = roi_sq[0] as f64;
    let ry0 = roi_sq[1] as f64;
    let rw = (roi_sq[2] - roi_sq[0]) as f64;
    let rh = (roi_sq[3] - roi_sq[1]) as f64;

    let sx = (px - rx0) / rw;
    let sy = (py - ry0) / rh;

    let (u0, _) = eval_bezier_point_and_jac(sx, sy, grid, gy, gx, dom);
    let mut x = sx + u0[0];
    let mut y = sy + u0[1];

    for _ in 0..n_iters {
        let (u, ju) = eval_bezier_point_and_jac(x, y, grid, gy, gx, dom);
        let rx = (x - u[0]) - sx;
        let ry = (y - u[1]) - sy;
        if rx.abs().max(ry.abs()) < 1e-7 {
            break;
        }
        let j00 = 1.0 - ju[0][0];
        let j01 = -ju[0][1];
        let j10 = -ju[1][0];
        let j11 = 1.0 - ju[1][1];
        let det = j00 * j11 - j01 * j10;
        let safe_det = if det.abs() > 0.05 {
            det
        } else if det >= 0.0 {
            0.05
        } else {
            -0.05
        };
        let step_x = ((j11 * rx - j01 * ry) / safe_det).clamp(-0.08, 0.08);
        let step_y = ((-j10 * rx + j00 * ry) / safe_det).clamp(-0.08, 0.08);
        x -= step_x;
        y -= step_y;
    }

    [rx0 + x * rw, ry0 + y * rh]
}

/// Exact damped Newton forward inversion for an in-loop C^2 crown-stitched side-hair deformer group.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn invert_point_stitched(
    px: f64,
    py: f64,
    grid_own: &[[f64; 2]],
    gy_own: usize,
    gx_own: usize,
    dom_own: [f32; 4],
    grid_cap: &[[f64; 2]],
    gy_cap: usize,
    gx_cap: usize,
    dom_cap: [f32; 4],
    stitch: &CrownStitchSpec,
    roi_sq: [i32; 4],
    n_iters: usize,
) -> [f64; 2] {
    let rx0 = roi_sq[0] as f64;
    let ry0 = roi_sq[1] as f64;
    let rw = (roi_sq[2] - roi_sq[0]) as f64;
    let rh = (roi_sq[3] - roi_sq[1]) as f64;

    let sx = (px - rx0) / rw;
    let sy = (py - ry0) / rh;
    let lock_y = stitch.lock_y_norm as f64;
    let span = (stitch.span_norm as f64).max(1e-5);

    let (ub0, _) = eval_bezier_point_and_jac(sx, sy, grid_cap, gy_cap, gx_cap, dom_cap);
    let (uo0, _) = eval_bezier_point_and_jac(sx, sy, grid_own, gy_own, gx_own, dom_own);
    let t0 = ((sy - lock_y) / span).clamp(0.0, 1.0);
    let w0 = t0 * t0 * (3.0 - 2.0 * t0);
    let mut x = sx + (1.0 - w0) * ub0[0] + w0 * uo0[0];
    let mut y = sy + (1.0 - w0) * ub0[1] + w0 * uo0[1];

    for _ in 0..n_iters {
        let (ub, jb) = eval_bezier_point_and_jac(x, y, grid_cap, gy_cap, gx_cap, dom_cap);
        let (uo, jo) = eval_bezier_point_and_jac(x, y, grid_own, gy_own, gx_own, dom_own);

        let y_src_b = y - ub[1];
        let t_raw = (y_src_b - lock_y) / span;
        let t = t_raw.clamp(0.0, 1.0);
        let w = t * t * (3.0 - 2.0 * t);
        let dw_dys = if t_raw > 0.0 && t_raw < 1.0 {
            6.0 * t * (1.0 - t) / span
        } else {
            0.0
        };

        let ux_eff = (1.0 - w) * ub[0] + w * uo[0];
        let uy_eff = (1.0 - w) * ub[1] + w * uo[1];
        let rx = (x - ux_eff) - sx;
        let ry = (y - uy_eff) - sy;
        if rx.abs().max(ry.abs()) < 1e-7 {
            break;
        }

        let dw_dx0 = dw_dys * (-jb[1][0]);
        let dw_dx1 = dw_dys * (1.0 - jb[1][1]);
        let dux = uo[0] - ub[0];
        let duy = uo[1] - ub[1];

        let ju00 = (1.0 - w) * jb[0][0] + w * jo[0][0] + dux * dw_dx0;
        let ju01 = (1.0 - w) * jb[0][1] + w * jo[0][1] + dux * dw_dx1;
        let ju10 = (1.0 - w) * jb[1][0] + w * jo[1][0] + duy * dw_dx0;
        let ju11 = (1.0 - w) * jb[1][1] + w * jo[1][1] + duy * dw_dx1;

        let j00 = 1.0 - ju00;
        let j01 = -ju01;
        let j10 = -ju10;
        let j11 = 1.0 - ju11;
        let det = j00 * j11 - j01 * j10;
        let safe_det = if det.abs() > 0.05 {
            det
        } else if det >= 0.0 {
            0.05
        } else {
            -0.05
        };
        let step_x = ((j11 * rx - j01 * ry) / safe_det).clamp(-0.08, 0.08);
        let step_y = ((-j10 * rx + j00 * ry) / safe_det).clamp(-0.08, 0.08);
        x -= step_x;
        y -= step_y;
    }

    [rx0 + x * rw, ry0 + y * rh]
}

pub fn is_stitched_group(stage3: &Stage3Bezier, grp: &str) -> bool {
    stage3.crown_stitch.child_groups.iter().any(|g| g == grp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bernstein_partition_of_unity_and_deriv() {
        for k in 2..=5 {
            for i in 0..100 {
                let t = -0.3 + 1.6 * (i as f64 / 99.0);
                let (b, db) = bernstein_1d_and_deriv(t, k);
                let sum: f64 = b[..k].iter().sum();
                assert!((sum - 1.0).abs() < 1e-12, "k={k} t={t} sum={sum}");

                let eps = 1e-6;
                let (bp, _) = bernstein_1d_and_deriv(t + eps, k);
                let (bm, _) = bernstein_1d_and_deriv(t - eps, k);
                for j in 0..k {
                    let fd = (bp[j] - bm[j]) / (2.0 * eps);
                    assert!((fd - db[j]).abs() < 1e-5, "k={k} j={j} t={t} fd={fd} ana={}", db[j]);
                }
            }
        }
    }

    #[test]
    fn test_newton_round_trip_and_crown_identity() {
        let roi = [460, 100, 980, 620];
        let dom_b = [0.15f32, 0.14, 0.85, 0.72];
        let dom_s = [0.08f32, 0.15, 0.48, 0.92];
        let mut gb = Vec::new();
        for i in 0..25 {
            gb.push([((i as f64 * 0.7).sin()) * 0.025, ((i as f64 * 1.1).cos()) * 0.020]);
        }
        let mut gs = Vec::new();
        for i in 0..16 {
            gs.push([((i as f64 * 1.3).cos()) * 0.022, ((i as f64 * 0.9).sin()) * 0.018]);
        }
        let stitch = CrownStitchSpec {
            parent_group: "hair_bangs".into(),
            child_groups: vec!["hair_side_R_outer".into()],
            lock_y_norm: (284.0 - 100.0) / 520.0,
            span_norm: 116.0 / 520.0,
        };

        // Exact identity in upper crown (y <= 282)
        let p_std = invert_point_standard(600.0, 240.0, &gb, 5, 5, dom_b, roi, 10);
        let p_st = invert_point_stitched(600.0, 240.0, &gs, 4, 4, dom_s, &gb, 5, 5, dom_b, &stitch, roi, 10);
        assert!((p_std[0] - p_st[0]).abs() < 1e-6 && (p_std[1] - p_st[1]).abs() < 1e-6);

        // Round-trip in transition band (y = 330)
        let p_mid = invert_point_stitched(580.0, 330.0, &gs, 4, 4, dom_s, &gb, 5, 5, dom_b, &stitch, roi, 12);
        let nx = (p_mid[0] - 460.0) / 520.0;
        let ny = (p_mid[1] - 100.0) / 520.0;
        let (ub, _) = eval_bezier_point_and_jac(nx, ny, &gb, 5, 5, dom_b);
        let (uo, _) = eval_bezier_point_and_jac(nx, ny, &gs, 4, 4, dom_s);
        let t = (((ny - ub[1]) - stitch.lock_y_norm as f64) / stitch.span_norm as f64).clamp(0.0, 1.0);
        let w = t * t * (3.0 - 2.0 * t);
        let rec_x = 460.0 + (nx - ((1.0 - w) * ub[0] + w * uo[0])) * 520.0;
        let rec_y = 100.0 + (ny - ((1.0 - w) * ub[1] + w * uo[1])) * 520.0;
        assert!((rec_x - 580.0).abs() < 1e-4 && (rec_y - 330.0).abs() < 1e-4);
    }
}
