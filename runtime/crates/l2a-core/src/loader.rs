//! `.l2a` v1.0 ZIP bundle loader (zero external dependencies, strict binary validation).

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CanvasMeta {
    pub width: u32,
    pub height: u32,
    pub work_scale: f32,
    pub roi_sq: [i32; 4],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AtlasMeta {
    pub index: usize,
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub premultiplied: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LayerBlend {
    Normal,
    Multiply,
    Add,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LayerMeta {
    pub index: usize,
    pub name: String,
    pub visible: bool,
    pub clipping: bool,
    pub clip_parent: i32,
    pub blend_mode: LayerBlend,
    pub opacity: f32,
    pub atlas_index: i32,
    pub bbox: [i32; 4],
    pub role3: String,
    pub deformer_group: Option<String>,
    pub phys_role: Option<String>,
    pub vertex_offset: usize,
    pub vertex_count: usize,
    pub index_offset: usize,
    pub index_count: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Manifest {
    pub format: String,
    pub version: String,
    pub model_id: String,
    pub canvas: CanvasMeta,
    pub atlases: Vec<AtlasMeta>,
    pub layers: Vec<LayerMeta>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ParamDef {
    pub id: String,
    pub min: f32,
    pub default: f32,
    pub max: f32,
    pub group: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EyeMorphLayer {
    pub layer_index: usize,
    pub layer_name: String,
    pub vertex_count: usize,
    pub blink_smile: HashMap<String, usize>,
    pub gaze_9way: HashMap<String, usize>,
    pub pupil_shrink: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BrowMorphLayer {
    pub layer_index: usize,
    pub layer_name: String,
    pub dy_per_unit: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MouthMorphLayer {
    pub layer_index: usize,
    pub layer_name: String,
    pub vertex_count: usize,
    pub grid_3x3: HashMap<String, usize>,
    pub vowels: HashMap<String, usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Stage2Morphs {
    pub eyes: HashMap<String, Vec<EyeMorphLayer>>,
    pub brows: Vec<BrowMorphLayer>,
    pub mouth: Vec<MouthMorphLayer>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CrownStitchSpec {
    pub parent_group: String,
    pub child_groups: Vec<String>,
    pub lock_y_norm: f32,
    pub span_norm: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BezierGroupSpec {
    pub gy: usize,
    pub gx: usize,
    pub domain: [f32; 4],
    pub keyform_offsets: HashMap<String, usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Stage3Bezier {
    pub roi_sq: [i32; 4],
    pub crown_stitch: CrownStitchSpec,
    pub groups: HashMap<String, BezierGroupSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HeadBodyFrameData {
    pub fcx: f32,
    pub fcy: f32,
    #[serde(rename = "FW")]
    pub fw: f32,
    #[serde(rename = "FH")]
    pub fh: f32,
    pub face_top: f32,
    pub chin_y: f32,
    pub eye_y: f32,
    pub neck_top: f32,
    pub neck_bot: f32,
    pub torso_w: f32,
    pub torso_top: f32,
    pub torso_bot: f32,
    pub body_bot: f32,
    pub lower_body_top: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HeadBodySpecData {
    pub head_z_deg: f32,
    pub head_z_pivot_y_rel_chin: f32,
    pub hair_front_z_tip_lag: f32,
    pub hair_back_z_tip_lag: f32,
    pub neck_z_top_factor: f32,
    pub body_x_head_dx: f32,
    pub body_x_torso_base: f32,
    pub body_x_torso_bulge: f32,
    pub body_x_arm_near: f32,
    pub body_x_arm_far: f32,
    pub body_x_lower_dx: f32,
    pub body_y_up_dy: f32,
    pub body_y_dn_dy: f32,
    pub body_z_deg: f32,
    pub body_z_pivot_y_rel_chin: f32,
    pub body_z_hip_counter: f32,
    pub breath_head_dy: f32,
    pub breath_torso_expand: f32,
    pub breath_arm_out_dx: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Stage3HeadBody {
    pub frame: HeadBodyFrameData,
    pub spec: HeadBodySpecData,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CantileverData {
    pub anchor: String,
    pub amp_x: f32,
    pub amp_y: f32,
    pub alpha: f32,
    pub arc_lift: f32,
    pub arc_alpha: f32,
    pub tilt_rad: f32,
    pub tilt_alpha: f32,
    pub neg_scale: f32,
    pub rel_to_h: bool,
    pub amp_x_s2: f32,
    pub amp_y_s2: f32,
    pub alpha_s2: f32,
    pub arc_lift_s2: f32,
    pub tilt_rad_s2: f32,
    pub neg_scale_s2: f32,
    pub width_fan: f32,
    pub rigid_blend: f32,
    pub rigid_deg: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FuwaData {
    pub anchor: String,
    pub outward_x: f32,
    pub lift_y: f32,
    pub fan_x: f32,
    pub alpha_x: f32,
    pub alpha_y: f32,
    pub neg_inward_ratio: f32,
    pub neg_drop_ratio: f32,
    pub center_deadzone: f32,
    pub squash_x: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SkinningData {
    pub n_bones: usize,
    pub anchor: String,
    pub max_angle_deg: f32,
    pub param_is_degrees: bool,
    pub blend_width_ratio: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EyeJiggleData {
    pub iris_amp_x: f32,
    pub iris_amp_y: f32,
    pub iris_scale_amp: f32,
    pub hl_amp_x: f32,
    pub hl_amp_y: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PhysicsBinding {
    pub layer_index: usize,
    pub layer_name: String,
    pub phys_role: String,
    pub is_outer_side: bool,
    pub cantilever: Option<CantileverData>,
    pub fuwa: Option<FuwaData>,
    pub skinning: Option<SkinningData>,
    pub skin_pivots_yup: Option<Vec<[f32; 2]>>,
    pub eye_jiggle: Option<EyeJiggleData>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RiderAnchor {
    pub rider_index: usize,
    pub host_index: usize,
    pub host_nn: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Stage4Physics {
    pub fw: f32,
    pub x_axis: f32,
    pub bindings: Vec<PhysicsBinding>,
    pub cursor_rider: Option<RiderAnchor>,
    pub rigid_riders: Vec<RiderAnchor>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RigData {
    pub version: String,
    pub parameters: Vec<ParamDef>,
    pub stage2_morphs: Stage2Morphs,
    pub stage3_bezier: Stage3Bezier,
    pub stage3_head_body: Stage3HeadBody,
    pub stage4_physics: Stage4Physics,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ExpressionPreset {
    pub fade_ms: f32,
    pub params: HashMap<String, f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct IdleMotionConfig {
    pub breath_hz: f32,
    pub blink_interval_sec: [f32; 2],
    pub blink_duration_sec: f32,
    pub head_sway_x_deg: f32,
    pub head_sway_y_deg: f32,
    pub head_sway_z_deg: f32,
    pub body_sway_z_deg: f32,
}

#[derive(Debug, Clone)]
pub struct AtlasImage {
    pub width: u32,
    pub height: u32,
    pub rgba_premul: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct L2aModel {
    pub manifest: Manifest,
    pub rig: RigData,
    pub physics_json: serde_json::Value,
    pub expressions: HashMap<String, ExpressionPreset>,
    pub idle_motion: IdleMotionConfig,
    pub rest_xy: Vec<[f32; 2]>,
    pub atlas_uv: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub deformer_arena: Vec<f32>,
    pub atlases: Vec<AtlasImage>,
    /// Precomputed flag per layer: does ANY later visible layer clip to this layer?
    pub layer_is_clip_base: Vec<bool>,
}

fn read_zip_bytes(archive: &mut ZipArchive<File>, name: &str) -> Result<Vec<u8>> {
    let mut f = archive
        .by_name(name)
        .with_context(|| format!("missing entry `{name}` in .l2a bundle"))?;
    let mut buf = Vec::with_capacity(f.size() as usize);
    f.read_to_end(&mut buf)?;
    Ok(buf)
}

impl L2aModel {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("failed to open .l2a bundle: {}", path.as_ref().display()))?;
        let mut archive = ZipArchive::new(file)?;

        let manifest: Manifest = serde_json::from_slice(&read_zip_bytes(&mut archive, "manifest.json")?)?;
        if manifest.format != "l2a" {
            bail!("unsupported bundle format: {}", manifest.format);
        }
        let rig: RigData = serde_json::from_slice(&read_zip_bytes(&mut archive, "rig.json")?)?;
        let physics_json: serde_json::Value =
            serde_json::from_slice(&read_zip_bytes(&mut archive, "physics.json")?)?;
        let expressions: HashMap<String, ExpressionPreset> =
            serde_json::from_slice(&read_zip_bytes(&mut archive, "expressions.json")?)?;
        let motions_map: HashMap<String, IdleMotionConfig> =
            serde_json::from_slice(&read_zip_bytes(&mut archive, "motions.json")?)?;
        let idle_motion = motions_map
            .get("idle_default")
            .cloned()
            .unwrap_or(IdleMotionConfig {
                breath_hz: 0.28,
                blink_interval_sec: [2.8, 5.6],
                blink_duration_sec: 0.14,
                head_sway_x_deg: 4.5,
                head_sway_y_deg: 2.8,
                head_sway_z_deg: 3.0,
                body_sway_z_deg: 1.8,
            });

        // Parse meshes.bin ("L2AM")
        let mb = read_zip_bytes(&mut archive, "meshes.bin")?;
        if mb.len() < 16 || &mb[0..4] != b"L2AM" {
            bail!("invalid meshes.bin header");
        }
        let m_ver = u32::from_le_bytes(mb[4..8].try_into()?);
        let n_verts = u32::from_le_bytes(mb[8..12].try_into()?) as usize;
        let n_idx = u32::from_le_bytes(mb[12..16].try_into()?) as usize;
        if m_ver != 1 {
            bail!("unsupported meshes.bin version {m_ver}");
        }
        let xy_bytes = n_verts * 8;
        let uv_bytes = n_verts * 8;
        let idx_bytes = n_idx * 4;
        if mb.len() != 16 + xy_bytes + uv_bytes + idx_bytes {
            bail!("meshes.bin truncated/corrupt");
        }

        let rest_f32: &[f32] = bytemuck::cast_slice(&mb[16..16 + xy_bytes]);
        let uv_f32: &[f32] = bytemuck::cast_slice(&mb[16 + xy_bytes..16 + xy_bytes + uv_bytes]);
        let idx_u32: &[u32] = bytemuck::cast_slice(&mb[16 + xy_bytes + uv_bytes..]);

        let rest_xy: Vec<[f32; 2]> = rest_f32.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        let atlas_uv: Vec<[f32; 2]> = uv_f32.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        let indices = idx_u32.to_vec();

        // Parse deformers.bin ("L2AD")
        let db = read_zip_bytes(&mut archive, "deformers.bin")?;
        if db.len() < 12 || &db[0..4] != b"L2AD" {
            bail!("invalid deformers.bin header");
        }
        let d_ver = u32::from_le_bytes(db[4..8].try_into()?);
        let n_fl = u32::from_le_bytes(db[8..12].try_into()?) as usize;
        if d_ver != 1 || db.len() != 12 + n_fl * 4 {
            bail!("deformers.bin version/size mismatch");
        }
        let deformer_arena: Vec<f32> = bytemuck::cast_slice(&db[12..]).to_vec();

        // Decode premultiplied PNG atlases
        let mut atlases = Vec::with_capacity(manifest.atlases.len());
        for am in &manifest.atlases {
            let png_bytes = read_zip_bytes(&mut archive, &am.path)?;
            let img = image::load_from_memory(&png_bytes)?.to_rgba8();
            atlases.push(AtlasImage {
                width: img.width(),
                height: img.height(),
                rgba_premul: img.into_raw(),
            });
        }

        let mut layer_is_clip_base = vec![false; manifest.layers.len()];
        for l in &manifest.layers {
            if l.visible && l.clipping && l.clip_parent >= 0 {
                let p = l.clip_parent as usize;
                if p < layer_is_clip_base.len() {
                    layer_is_clip_base[p] = true;
                }
            }
        }

        Ok(Self {
            manifest,
            rig,
            physics_json,
            expressions,
            idle_motion,
            rest_xy,
            atlas_uv,
            indices,
            deformer_arena,
            atlases,
            layer_is_clip_base,
        })
    }
}
