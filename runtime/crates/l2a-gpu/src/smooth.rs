//! Critically-damped exponential smooth transforms guaranteeing ZERO position or size jumps
//! for both OS window move/resize and per-model pan/zoom inside the viewport.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SmoothF32 {
    pub current: f32,
    pub target: f32,
    pub tau_sec: f32,
}

impl SmoothF32 {
    pub fn new(value: f32, tau_sec: f32) -> Self {
        Self {
            current: value,
            target: value,
            tau_sec: tau_sec.max(0.005),
        }
    }

    pub fn set_target(&mut self, tgt: f32) {
        self.target = tgt;
    }

    pub fn snap(&mut self, val: f32) {
        self.current = val;
        self.target = val;
    }

    /// Advance exponential smoothing by `dt_sec`. Returns true if still moving.
    pub fn step(&mut self, dt_sec: f32) -> bool {
        let diff = self.target - self.current;
        if diff.abs() < 1e-4 {
            self.current = self.target;
            return false;
        }
        let a = 1.0 - (-dt_sec.clamp(1e-4, 0.1) / self.tau_sec.max(0.005)).exp();
        self.current += diff * a;
        true
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SmoothModelTransform {
    pub x: SmoothF32,
    pub y: SmoothF32,
    pub scale: SmoothF32,
    pub rotation_deg: SmoothF32,
    pub z_order: i32,
}

impl SmoothModelTransform {
    pub fn new(x: f32, y: f32, scale: f32, rotation_deg: f32, z_order: i32) -> Self {
        Self {
            x: SmoothF32::new(x, 0.055),
            y: SmoothF32::new(y, 0.055),
            scale: SmoothF32::new(scale.clamp(0.12, 8.0), 0.060),
            rotation_deg: SmoothF32::new(rotation_deg, 0.055),
            z_order,
        }
    }

    pub fn step(&mut self, dt_sec: f32) -> bool {
        let a = self.x.step(dt_sec);
        let b = self.y.step(dt_sec);
        let c = self.scale.step(dt_sec);
        let d = self.rotation_deg.step(dt_sec);
        a || b || c || d
    }

    /// Smoothly zoom around a viewport cursor point `(cursor_ndc_x, cursor_ndc_y)` without jump!
    pub fn zoom_around(&mut self, cursor_ndc_x: f32, cursor_ndc_y: f32, factor: f32) {
        let old_s = self.scale.target;
        let new_s = (old_s * factor).clamp(0.12, 8.0);
        let ratio = new_s / old_s.max(1e-4);
        self.x.target = cursor_ndc_x + (self.x.target - cursor_ndc_x) * ratio;
        self.y.target = cursor_ndc_y + (self.y.target - cursor_ndc_y) * ratio;
        self.scale.target = new_s;
    }

    pub fn pan_by(&mut self, dx_ndc: f32, dy_ndc: f32) {
        self.x.target += dx_ndc;
        self.y.target += dy_ndc;
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SmoothWindowTransform {
    pub x: SmoothF32,
    pub y: SmoothF32,
    pub width: SmoothF32,
    pub height: SmoothF32,
}

impl SmoothWindowTransform {
    pub fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x: SmoothF32::new(x, 0.045),
            y: SmoothF32::new(y, 0.045),
            width: SmoothF32::new(width.clamp(240.0, 3840.0), 0.055),
            height: SmoothF32::new(height.clamp(240.0, 2160.0), 0.055),
        }
    }

    pub fn step(&mut self, dt_sec: f32) -> bool {
        let a = self.x.step(dt_sec);
        let b = self.y.step(dt_sec);
        let c = self.width.step(dt_sec);
        let d = self.height.step(dt_sec);
        a || b || c || d
    }

    pub fn move_by(&mut self, dx_px: f32, dy_px: f32) {
        self.x.target += dx_px;
        self.y.target += dy_px;
    }

    /// Smoothly resize window centered on its current center (maintains aspect ratio, zero jump!).
    pub fn resize_by_factor(&mut self, factor: f32) {
        let old_w = self.width.target;
        let old_h = self.height.target;
        let aspect = old_w / old_h.max(1.0);
        let new_h = (old_h * factor).clamp(280.0, 2000.0);
        let new_w = (new_h * aspect).clamp(240.0, 3600.0);
        self.x.target -= 0.5 * (new_w - old_w);
        self.y.target -= 0.5 * (new_h - old_h);
        self.width.target = new_w;
        self.height.target = new_h;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smooth_model_zero_jump_and_cursor_anchor() {
        let mut tr = SmoothModelTransform::new(0.0, 0.0, 1.0, 0.0, 0);
        tr.zoom_around(0.4, -0.2, 1.5);
        // Immediate step at 60fps must be strictly monotonic and much smaller than full jump
        let mut prev_s = tr.scale.current;
        for i in 0..40 {
            tr.step(1.0 / 60.0);
            assert!(tr.scale.current >= prev_s - 1e-6);
            if i == 0 {
                // First frame moves smoothly (<35% of total delta), never instant jump!
                assert!(tr.scale.current < 1.20);
            }
            prev_s = tr.scale.current;
        }
        assert!((tr.scale.current - 1.5).abs() < 0.01);
        // Cursor anchor invariance: point at (0.4, -0.2) stays fixed
        let expected_x = 0.4 + (0.0 - 0.4) * 1.5;
        let expected_y = -0.2 + (0.0 - (-0.2)) * 1.5;
        assert!((tr.x.target - expected_x).abs() < 1e-5);
        assert!((tr.y.target - expected_y).abs() < 1e-5);
    }

    #[test]
    fn test_smooth_window_resize_preserves_center() {
        let mut win = SmoothWindowTransform::new(100.0, 200.0, 800.0, 1000.0);
        let cx0 = win.x.target + win.width.target * 0.5;
        let cy0 = win.y.target + win.height.target * 0.5;
        win.resize_by_factor(1.25);
        let cx1 = win.x.target + win.width.target * 0.5;
        let cy1 = win.y.target + win.height.target * 0.5;
        assert!((cx1 - cx0).abs() < 1e-3);
        assert!((cy1 - cy0).abs() < 1e-3);
        win.step(1.0 / 60.0);
        assert!(win.height.current > 1000.0 && win.height.current < 1100.0);
    }
}
