struct DrawUniforms {
    canvas_size: vec2<f32>,
    viewport_size: vec2<f32>,
    model_offset: vec2<f32>,
    model_scale: f32,
    model_rot_rad: f32,
    roi_min: vec2<f32>,
    roi_max: vec2<f32>,
    layer_opacity: f32,
    use_clip_mask: f32,
    render_mode: u32,      // 0=normal, 1=multiply, 2=mask_write, 3=layer_owner, 4=wireframe
    owner_color_packed: u32,
};

@group(0) @binding(0) var<uniform> u: DrawUniforms;
@group(1) @binding(0) var atlas_tex: texture_2d<f32>;
@group(1) @binding(1) var atlas_smp: sampler;
@group(2) @binding(0) var clip_mask_tex: texture_2d<f32>;
@group(2) @binding(1) var clip_mask_smp: sampler;

struct VsIn {
    @location(0) pos_px: vec2<f32>,
    @location(1) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) ndc: vec2<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var ndc: vec2<f32>;
    if (u.roi_max.x > u.roi_min.x && u.roi_max.y > u.roi_min.y) {
        let nx = (in.pos_px.x - u.roi_min.x) / (u.roi_max.x - u.roi_min.x) * 2.0 - 1.0;
        let ny = 1.0 - (in.pos_px.y - u.roi_min.y) / (u.roi_max.y - u.roi_min.y) * 2.0;
        ndc = vec2<f32>(nx, ny);
    } else {
        // Aspect-correct normalized space centered on canvas center -> resizing window NEVER squashes model!
        let half_h = max(u.canvas_size.y * 0.5, 1.0);
        let rel_x = (in.pos_px.x - u.canvas_size.x * 0.5) / half_h;
        let rel_y = (u.canvas_size.y * 0.5 - in.pos_px.y) / half_h;
        let c = cos(u.model_rot_rad);
        let s = sin(u.model_rot_rad);
        let rx = (c * rel_x - s * rel_y) * u.model_scale;
        let ry = (s * rel_x + c * rel_y) * u.model_scale;
        let aspect = max(u.viewport_size.x / max(u.viewport_size.y, 1.0), 0.05);
        ndc = vec2<f32>(rx / aspect + u.model_offset.x, ry + u.model_offset.y);
    }

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = in.uv;
    out.ndc = ndc;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (u.render_mode == 4u) {
        // Wireframe diagnostic mode
        return vec4<f32>(0.15, 0.92, 0.65, 0.85);
    }

    let s = textureSample(atlas_tex, atlas_smp, in.uv);

    if (u.render_mode == 2u) {
        // Write base layer alpha directly into single-channel/RGBA clipping mask target
        return vec4<f32>(s.a * u.layer_opacity, 0.0, 0.0, 1.0);
    }

    var mask = 1.0;
    if (u.use_clip_mask > 0.5) {
        let clip_uv = vec2<f32>(in.ndc.x * 0.5 + 0.5, 0.5 - in.ndc.y * 0.5);
        mask = textureSample(clip_mask_tex, clip_mask_smp, clip_uv).r;
    }

    let k = u.layer_opacity * mask;
    let a = s.a * k;

    if (u.render_mode == 3u) {
        // Layer ownership diagnostic map (flat bright ID color, darkened on dark outlines)
        if (a < 0.25) {
            discard;
        }
        let r = f32((u.owner_color_packed >> 16u) & 255u) / 255.0;
        let g = f32((u.owner_color_packed >> 8u) & 255u) / 255.0;
        let b = f32(u.owner_color_packed & 255u) / 255.0;
        let straight_lum = (s.r + s.g + s.b) / max(3.0 * s.a, 1e-4);
        let shade = select(0.95, 0.45, straight_lum < 0.55);
        return vec4<f32>(r * shade, g * shade, b * shade, 1.0);
    }

    if (u.render_mode == 1u) {
        // Exact premultiplied MULTIPLY: output (s_straight * a + (1 - a)) = (s_pm * k + (1 - a))
        // Hardware blend Dst * Src multiplies destination RGB identically to Photoshop / Live2D MULTIPLY!
        let mul_rgb = s.rgb * k + vec3<f32>(1.0 - a);
        return vec4<f32>(mul_rgb, 1.0);
    }

    // Mode 0: Exact premultiplied NORMAL / ADD
    return vec4<f32>(s.rgb * k, a);
}
