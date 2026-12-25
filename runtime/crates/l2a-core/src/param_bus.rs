//! Per-Model Isolated Priority-Layered ParameterBus + Expression Mixer + Procedural Idle Generator.
//!
//! Guarantees zero cross-contamination between concurrent model instances while supporting arbitrary
//! per-model parameter source routing (`builtin_idle`, `tcp_jsonl`, `udp_stream`, `osc_vmc`, `rpc_channel`).

use crate::loader::{ExpressionPreset, IdleMotionConfig, ParamDef};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    Override,
    Add,
    Multiply,
}

impl Default for BlendMode {
    fn default() -> Self {
        Self::Override
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    BuiltinIdle,
    RpcChannel,
    TcpJsonl,
    UdpStream,
    OscVmc,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SourceBinding {
    pub source_id: String,
    pub kind: SourceKind,
    #[serde(default)]
    pub bind_addr: Option<String>,
    #[serde(default = "default_priority")]
    pub priority: i32,
    #[serde(default)]
    pub mode: BlendMode,
    #[serde(default = "default_weight")]
    pub weight: f32,
    #[serde(default = "default_smoothing")]
    pub smoothing_ms: f32,
    #[serde(default)]
    pub ttl_ms: Option<u64>,
    #[serde(default)]
    pub param_filter: Option<Vec<String>>,
    #[serde(default)]
    pub seed: Option<u64>,
}

fn default_priority() -> i32 {
    50
}
fn default_weight() -> f32 {
    1.0
}
fn default_smoothing() -> f32 {
    40.0
}

#[derive(Debug, Clone)]
struct SourceChannelState {
    binding: SourceBinding,
    filter_set: Option<HashSet<String>>,
    target_values: HashMap<String, f32>,
    smoothed_values: HashMap<String, f32>,
    last_update: Instant,
    idle_t: f64,
    next_blink_t: f64,
    rng_state: u64,
}

impl SourceChannelState {
    fn new(binding: SourceBinding) -> Self {
        let filter_set = binding
            .param_filter
            .as_ref()
            .map(|v| v.iter().cloned().collect());
        let seed = binding.seed.unwrap_or(0x9E3779B97F4A7C15).max(1);
        Self {
            binding,
            filter_set,
            target_values: HashMap::new(),
            smoothed_values: HashMap::new(),
            last_update: Instant::now(),
            idle_t: 0.0,
            next_blink_t: 1.5 + ((seed % 1000) as f64) * 0.0025,
            rng_state: seed,
        }
    }

    fn next_rand01(&mut self) -> f64 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn step_idle(&mut self, dt: f64, cfg: &IdleMotionConfig) {
        self.idle_t += dt;
        let t = self.idle_t;
        let phase = ((self.binding.seed.unwrap_or(1) % 628) as f64) * 0.01;

        let breath = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * cfg.breath_hz as f64 * t + phase).sin();
        let ax = cfg.head_sway_x_deg as f64 * (0.55 * t + phase).sin();
        let ay = cfg.head_sway_y_deg as f64 * (0.41 * t + phase * 1.3).sin();
        let az = cfg.head_sway_z_deg as f64 * (0.48 * t + phase * 0.7).cos();
        let bz = cfg.body_sway_z_deg as f64 * (0.48 * t + phase * 0.7 - 0.3).cos();

        let mut eye_open = 1.0f64;
        let d_blink = t - self.next_blink_t;
        let dur = cfg.blink_duration_sec.max(0.06) as f64;
        if d_blink >= 0.0 && d_blink < dur {
            eye_open = (1.0 - (std::f64::consts::PI * d_blink / dur).sin()).clamp(0.0, 1.0);
        } else if d_blink >= dur {
            let lo = cfg.blink_interval_sec[0].max(0.8) as f64;
            let hi = (cfg.blink_interval_sec[1] as f64).max(lo + 0.5);
            self.next_blink_t = t + lo + self.next_rand01() * (hi - lo);
        }

        self.target_values.insert("ParamBreath".into(), breath as f32);
        self.target_values.insert("ParamAngleX".into(), ax as f32);
        self.target_values.insert("ParamAngleY".into(), ay as f32);
        self.target_values.insert("ParamAngleZ".into(), az as f32);
        self.target_values.insert("ParamBodyAngleZ".into(), bz as f32);
        self.target_values.insert("ParamEyeROpen".into(), eye_open as f32);
        self.target_values.insert("ParamEyeLOpen".into(), eye_open as f32);
        self.last_update = Instant::now();
    }
}

#[derive(Debug, Clone)]
struct ActiveExpression {
    target_weight: f32,
    current_weight: f32,
    fade_ms: f32,
}

#[derive(Debug, Clone)]
pub struct ParameterBus {
    defs: HashMap<String, ParamDef>,
    channels: HashMap<String, SourceChannelState>,
    expressions: HashMap<String, ExpressionPreset>,
    active_exprs: HashMap<String, ActiveExpression>,
    idle_cfg: IdleMotionConfig,
    resolved: HashMap<String, f32>,
}

impl ParameterBus {
    pub fn new(
        defs: &[ParamDef],
        expressions: HashMap<String, ExpressionPreset>,
        idle_cfg: IdleMotionConfig,
    ) -> Self {
        let mut def_map = HashMap::new();
        let mut resolved = HashMap::new();
        for d in defs {
            def_map.insert(d.id.clone(), d.clone());
            resolved.insert(d.id.clone(), d.default);
        }
        Self {
            defs: def_map,
            channels: HashMap::new(),
            expressions,
            active_exprs: HashMap::new(),
            idle_cfg,
            resolved,
        }
    }

    pub fn bind_source(&mut self, binding: SourceBinding) {
        let id = binding.source_id.clone();
        self.channels.insert(id, SourceChannelState::new(binding));
    }

    pub fn unbind_source(&mut self, source_id: &str) -> bool {
        self.channels.remove(source_id).is_some()
    }

    pub fn list_sources(&self) -> Vec<SourceBinding> {
        let mut v: Vec<SourceBinding> = self.channels.values().map(|c| c.binding.clone()).collect();
        v.sort_by_key(|b| b.priority);
        v
    }

    pub fn resolved(&self) -> &HashMap<String, f32> {
        &self.resolved
    }

    pub fn push_params(&mut self, source_id: &str, params: &HashMap<String, f32>, ttl_ms: Option<u64>) {
        if !self.channels.contains_key(source_id) {
            self.bind_source(SourceBinding {
                source_id: source_id.to_string(),
                kind: SourceKind::RpcChannel,
                bind_addr: None,
                priority: 90,
                mode: BlendMode::Override,
                weight: 1.0,
                smoothing_ms: 35.0,
                ttl_ms,
                param_filter: None,
                seed: None,
            });
        }
        if let Some(ch) = self.channels.get_mut(source_id) {
            if let Some(ttl) = ttl_ms {
                ch.binding.ttl_ms = Some(ttl);
            }
            for (k, v) in params {
                if let Some(ref fset) = ch.filter_set {
                    if !fset.contains(k) {
                        continue;
                    }
                }
                ch.target_values.insert(k.clone(), *v);
            }
            ch.last_update = Instant::now();
        }
    }

    pub fn set_expression(&mut self, name: &str, weight: f32, fade_ms: Option<f32>) -> bool {
        let Some(preset) = self.expressions.get(name) else {
            return false;
        };
        let fms = fade_ms.unwrap_or(preset.fade_ms).max(1.0);
        let entry = self
            .active_exprs
            .entry(name.to_string())
            .or_insert(ActiveExpression {
                target_weight: 0.0,
                current_weight: 0.0,
                fade_ms: fms,
            });
        entry.target_weight = weight.clamp(0.0, 1.0);
        entry.fade_ms = fms;
        true
    }

    /// Advance smoothing, idle animations, TTL expiration, and resolve final clamped parameters.
    pub fn step(&mut self, dt_sec: f32) -> &HashMap<String, f32> {
        let dt = dt_sec.clamp(1e-4, 0.1) as f64;
        let now = Instant::now();

        // 1. Reset resolved to defaults
        for (id, def) in &self.defs {
            self.resolved.insert(id.clone(), def.default);
        }

        // 2. Step each channel (idle + exponential smoothing) and sort by ascending priority
        let mut order: Vec<(i32, String)> = self
            .channels
            .iter()
            .map(|(id, ch)| (ch.binding.priority, id.clone()))
            .collect();
        order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for (_, cid) in order {
            let ch = self.channels.get_mut(&cid).unwrap();
            if ch.binding.kind == SourceKind::BuiltinIdle {
                ch.step_idle(dt, &self.idle_cfg);
            }

            // TTL decay factor (smoothly fades out stale remote packets!)
            let ttl_scale = if let Some(ttl_ms) = ch.binding.ttl_ms {
                let elapsed = now.saturating_duration_since(ch.last_update);
                if elapsed > Duration::from_millis(ttl_ms) {
                    0.0
                } else {
                    1.0
                }
            } else {
                1.0
            };

            let tau = (ch.binding.smoothing_ms.max(0.0) as f64) * 0.001;
            let alpha = if tau <= 1e-4 {
                1.0
            } else {
                (1.0 - (-dt / tau).exp()) as f32
            };
            let w_eff = (ch.binding.weight * ttl_scale).clamp(0.0, 1.0);
            if w_eff <= 1e-5 {
                continue;
            }

            for (pid, &tgt) in &ch.target_values {
                let def_v = self.defs.get(pid).map(|d| d.default).unwrap_or(0.0);
                let cur = ch.smoothed_values.entry(pid.clone()).or_insert(def_v);
                *cur += (tgt - *cur) * alpha;
                let val = *cur;

                let slot = self.resolved.entry(pid.clone()).or_insert(def_v);
                match ch.binding.mode {
                    BlendMode::Override => {
                        *slot = *slot * (1.0 - w_eff) + val * w_eff;
                    }
                    BlendMode::Add => {
                        *slot += (val - def_v) * w_eff;
                    }
                    BlendMode::Multiply => {
                        *slot *= 1.0 + (val - 1.0) * w_eff;
                    }
                }
            }
        }

        // 3. Apply active smooth expression presets
        for (ename, st) in &mut self.active_exprs {
            let tau = (st.fade_ms.max(1.0) as f64) * 0.001 * 0.35;
            let a = (1.0 - (-dt / tau).exp()) as f32;
            st.current_weight += (st.target_weight - st.current_weight) * a;
            if st.current_weight > 1e-4 {
                if let Some(preset) = self.expressions.get(ename) {
                    let w = st.current_weight;
                    for (pid, &pval) in &preset.params {
                        let def_v = self.defs.get(pid).map(|d| d.default).unwrap_or(0.0);
                        let slot = self.resolved.entry(pid.clone()).or_insert(def_v);
                        *slot = *slot * (1.0 - w) + pval * w;
                    }
                }
            }
        }

        // 4. Clamp to parameter bounds
        for (id, def) in &self.defs {
            if let Some(v) = self.resolved.get_mut(id) {
                *v = v.clamp(def.min, def.max);
            }
        }
        &self.resolved
    }

    pub fn current(&self) -> &HashMap<String, f32> {
        &self.resolved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_per_model_bus_priority_and_isolation() {
        let defs = vec![
            ParamDef { id: "ParamAngleX".into(), min: -30.0, default: 0.0, max: 30.0, group: "head".into() },
            ParamDef { id: "ParamMouthOpenY".into(), min: 0.0, default: 0.0, max: 1.0, group: "mouth".into() },
        ];
        let idle = IdleMotionConfig {
            breath_hz: 0.3,
            blink_interval_sec: [3.0, 5.0],
            blink_duration_sec: 0.14,
            head_sway_x_deg: 5.0,
            head_sway_y_deg: 3.0,
            head_sway_z_deg: 2.0,
            body_sway_z_deg: 1.0,
        };
        let mut bus_a = ParameterBus::new(&defs, HashMap::new(), idle.clone());
        let mut bus_b = ParameterBus::new(&defs, HashMap::new(), idle);

        bus_a.bind_source(SourceBinding {
            source_id: "mira".into(),
            kind: SourceKind::TcpJsonl,
            bind_addr: None,
            priority: 50,
            mode: BlendMode::Override,
            weight: 1.0,
            smoothing_ms: 0.0,
            ttl_ms: None,
            param_filter: None,
            seed: None,
        });
        bus_a.bind_source(SourceBinding {
            source_id: "agent".into(),
            kind: SourceKind::RpcChannel,
            bind_addr: None,
            priority: 90,
            mode: BlendMode::Override,
            weight: 1.0,
            smoothing_ms: 0.0,
            ttl_ms: None,
            param_filter: Some(vec!["ParamMouthOpenY".into()]),
            seed: None,
        });

        let mut p1 = HashMap::new();
        p1.insert("ParamAngleX".into(), -25.0);
        p1.insert("ParamMouthOpenY".into(), 0.2);
        bus_a.push_params("mira", &p1, None);

        let mut p2 = HashMap::new();
        p2.insert("ParamAngleX".into(), 30.0); // filtered out by param_filter!
        p2.insert("ParamMouthOpenY".into(), 0.9); // overrides mira!
        bus_a.push_params("agent", &p2, None);

        let out_a = bus_a.step(0.016);
        let out_b = bus_b.step(0.016);
        assert!((out_a["ParamAngleX"] - (-25.0)).abs() < 1e-4);
        assert!((out_a["ParamMouthOpenY"] - 0.9).abs() < 1e-4);
        assert!((out_b["ParamAngleX"] - 0.0).abs() < 1e-4);
        assert!((out_b["ParamMouthOpenY"] - 0.0).abs() < 1e-4);
    }
}
