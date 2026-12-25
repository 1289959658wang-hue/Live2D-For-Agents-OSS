//! wgpu (DX12/Vulkan) premultiplied RGBA + clipping-mask + MULTIPLY multi-model GPU renderer,
//! plus headless offscreen Agent diagnostic inspector (`beauty`, `wireframe`, `layer_owner`,
//! `magenta_stress`, `xray`) and exact parity metrics.

use anyhow::{anyhow, Context, Result};
use bytemuck::{Pod, Zeroable};
use image::{ImageBuffer, Rgba, RgbaImage};
use l2a_core::loader::{L2aModel, LayerBlend};
use l2a_core::DeformedPose;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_WGSL: &str = include_str!("shader.wgsl");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuPreference {
    LowPower,
    HighPerformance,
    Auto,
}

impl Default for GpuPreference {
    fn default() -> Self {
        Self::LowPower
    }
}

impl std::str::FromStr for GpuPreference {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "low-power" | "low_power" | "igpu" | "low" => Ok(Self::LowPower),
            "high-performance" | "high_performance" | "dgpu" | "high" => Ok(Self::HighPerformance),
            "auto" | "none" => Ok(Self::Auto),
            other => Err(anyhow!(
                "unknown gpu preference `{other}` (expected low-power | high-performance | auto)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderMode {
    Beauty,
    Wireframe,
    LayerOwner,
    MagentaStress,
    Xray,
}

impl Default for RenderMode {
    fn default() -> Self {
        Self::Beauty
    }
}

impl std::str::FromStr for RenderMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "beauty" | "normal" => Ok(Self::Beauty),
            "wireframe" | "wire" => Ok(Self::Wireframe),
            "layer_owner" | "owner" => Ok(Self::LayerOwner),
            "magenta_stress" | "magenta" => Ok(Self::MagentaStress),
            "xray" | "x-ray" => Ok(Self::Xray),
            other => Err(anyhow!(
                "unknown render mode `{other}` (expected beauty|wireframe|layer_owner|magenta_stress|xray)"
            )),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DrawUniforms {
    canvas_size: [f32; 2],
    viewport_size: [f32; 2],
    model_offset: [f32; 2],
    model_scale: f32,
    model_rot_rad: f32,
    roi_min: [f32; 2],
    roi_max: [f32; 2],
    layer_opacity: f32,
    use_clip_mask: f32,
    render_mode: u32,
    owner_color_packed: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadlessMetrics {
    pub width: u32,
    pub height: u32,
    pub gpu_adapter: String,
    pub gpu_backend: String,
    pub gpu_render_ms: f64,
    pub inverted_tris: usize,
    pub magenta_interior_holes: usize,
    pub rgb_mae: Option<f64>,
    pub sil_iou_pct: Option<f64>,
    pub edge_cos_pct: Option<f64>,
}

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend_name: String,
    pub device_type: String,
    pub uniform_align: u32,
}

impl GpuContext {
    /// Initialize wgpu headless or compatible with an optional `Surface`.
    pub fn new(
        pref: GpuPreference,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
            ..Default::default()
        });
        Self::from_instance(instance, pref, compatible_surface)
    }

    pub fn from_instance(
        instance: wgpu::Instance,
        pref: GpuPreference,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self> {
        let power_preference = match pref {
            GpuPreference::LowPower => wgpu::PowerPreference::LowPower,
            GpuPreference::HighPerformance => wgpu::PowerPreference::HighPerformance,
            GpuPreference::Auto => wgpu::PowerPreference::None,
        };

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            compatible_surface,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::None,
                compatible_surface,
                force_fallback_adapter: false,
            }))
        })
        .ok_or_else(|| anyhow!("no compatible DX12/Vulkan GPU adapter found"))?;

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_name = format!("{:?}", info.backend);
        let device_type = format!("{:?}", info.device_type);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("l2a-gpu-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))
        .context("failed to request wgpu device")?;

        let uniform_align = device.limits().min_uniform_buffer_offset_alignment.max(256);

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            adapter_name,
            backend_name,
            device_type,
            uniform_align,
        })
    }
}

/// Shared static GPU assets for a `.l2a` model (atlases, UVs, indices).
/// Multiple instances of the same `.l2a` share ONE copy of the 32MB atlas!
pub struct ModelSharedGpu {
    pub atlas_bind_groups: Vec<wgpu::BindGroup>,
    pub _atlas_textures: Vec<wgpu::Texture>,
    pub uv_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub wire_index_buf: wgpu::Buffer,
    pub vertex_count: usize,
    pub estimated_vram_bytes: u64,
}

/// Per-instance GPU resources: shares `ModelSharedGpu` + owns a tiny dynamic `pos_buf` (~27 KB).
pub struct ModelGpuResources {
    pub shared: Arc<ModelSharedGpu>,
    pub pos_buf: wgpu::Buffer,
}

impl ModelGpuResources {
    pub fn upload_new(
        gpu: &GpuContext,
        renderer: &SceneRenderer,
        model: &L2aModel,
    ) -> Result<Self> {
        let mut atlas_textures = Vec::with_capacity(model.atlases.len());
        let mut atlas_bind_groups = Vec::with_capacity(model.atlases.len());
        let mut estimated_vram_bytes: u64 = 0;

        for (i, atlas) in model.atlases.iter().enumerate() {
            let size = wgpu::Extent3d {
                width: atlas.width,
                height: atlas.height,
                depth_or_array_layers: 1,
            };
            let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("l2a-atlas-{i}")),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &atlas.rgba_premul,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * atlas.width),
                    rows_per_image: Some(atlas.height),
                },
                size,
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("l2a-atlas-bg-{i}")),
                layout: &renderer.tex_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&renderer.linear_sampler),
                    },
                ],
            });
            estimated_vram_bytes += (atlas.width as u64) * (atlas.height as u64) * 4;
            atlas_textures.push(tex);
            atlas_bind_groups.push(bg);
        }

        let uv_bytes = bytemuck::cast_slice(&model.atlas_uv);
        let uv_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("l2a-uv-buf"),
                contents: uv_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            });
        let idx_bytes = bytemuck::cast_slice(&model.indices);
        let index_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("l2a-idx-buf"),
                contents: idx_bytes,
                usage: wgpu::BufferUsages::INDEX,
            });

        // Build LineList indices for feature-free wireframe rendering on all GPUs
        let mut wire_indices: Vec<u32> = Vec::with_capacity(model.indices.len() * 2);
        for tri in model.indices.chunks_exact(3) {
            wire_indices.push(tri[0]);
            wire_indices.push(tri[1]);
            wire_indices.push(tri[1]);
            wire_indices.push(tri[2]);
            wire_indices.push(tri[2]);
            wire_indices.push(tri[0]);
        }
        let wire_index_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("l2a-wire-idx-buf"),
                contents: bytemuck::cast_slice(&wire_indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        estimated_vram_bytes +=
            (uv_bytes.len() + idx_bytes.len() + wire_indices.len() * 4) as u64;

        let shared = Arc::new(ModelSharedGpu {
            atlas_bind_groups,
            _atlas_textures: atlas_textures,
            uv_buf,
            index_buf,
            wire_index_buf,
            vertex_count: model.rest_xy.len(),
            estimated_vram_bytes,
        });

        Ok(Self::from_shared(gpu, shared, &model.rest_xy))
    }

    pub fn from_shared(
        gpu: &GpuContext,
        shared: Arc<ModelSharedGpu>,
        initial_xy: &[[f32; 2]],
    ) -> Self {
        let pos_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("l2a-pos-buf"),
                contents: bytemuck::cast_slice(initial_xy),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
        Self { shared, pos_buf }
    }

    pub fn update_positions(&self, queue: &wgpu::Queue, xy: &[[f32; 2]]) {
        if xy.len() == self.shared.vertex_count {
            queue.write_buffer(&self.pos_buf, 0, bytemuck::cast_slice(xy));
        }
    }
}

pub struct ModelRenderItem<'a> {
    pub model: &'a L2aModel,
    pub pose: &'a DeformedPose,
    pub gpu: &'a ModelGpuResources,
    pub offset_ndc: [f32; 2],
    pub scale: f32,
    pub rotation_deg: f32,
    pub z_order: i32,
    pub roi_px: Option<[f32; 4]>,
}

struct FormatPipelines {
    normal_unclipped: wgpu::RenderPipeline,
    normal_clipped: wgpu::RenderPipeline,
    multiply_clipped: wgpu::RenderPipeline,
    add_unclipped: wgpu::RenderPipeline,
    add_clipped: wgpu::RenderPipeline,
    layer_owner: wgpu::RenderPipeline,
    wireframe: wgpu::RenderPipeline,
}

struct ClipMaskTarget {
    width: u32,
    height: u32,
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

pub struct SceneRenderer {
    shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    uniform_bgl: wgpu::BindGroupLayout,
    pub tex_bgl: wgpu::BindGroupLayout,
    pub linear_sampler: wgpu::Sampler,
    mask_sampler: wgpu::Sampler,
    mask_write_pipeline: wgpu::RenderPipeline,
    format_pipelines: HashMap<wgpu::TextureFormat, FormatPipelines>,
    uniform_stride: u32,
    uniform_capacity: usize,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    uniform_staging: Vec<u8>,
    _dummy_tex: wgpu::Texture,
    dummy_mask_bg: wgpu::BindGroup,
    clip_mask: Option<ClipMaskTarget>,
}

impl SceneRenderer {
    pub fn new(gpu: &GpuContext) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("l2a-shader-wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
            });

        let uniform_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("l2a-uniform-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<DrawUniforms>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let tex_bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("l2a-tex-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("l2a-pipeline-layout"),
                bind_group_layouts: &[&uniform_bgl, &tex_bgl, &tex_bgl],
                push_constant_ranges: &[],
            });

        let linear_sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("l2a-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let mask_sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("l2a-mask-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let mask_write_pipeline = Self::make_pipeline(
            &gpu.device,
            &pipeline_layout,
            &shader,
            "l2a-mask-write",
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::BlendState::REPLACE),
        );

        let uniform_stride = gpu.uniform_align.max(256);
        let uniform_capacity = 2048usize;
        let uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("l2a-uniform-ring"),
            size: (uniform_stride as u64) * (uniform_capacity as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("l2a-uniform-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniforms>() as u64),
                }),
            }],
        });

        // 1x1 dummy mask texture used during mask-write pass to prevent read/write texture hazard
        let dummy_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("l2a-dummy-mask"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_mask_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("l2a-dummy-mask-bg"),
            layout: &tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&dummy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&mask_sampler),
                },
            ],
        });

        let mut this = Self {
            shader,
            pipeline_layout,
            uniform_bgl,
            tex_bgl,
            linear_sampler,
            mask_sampler,
            mask_write_pipeline,
            format_pipelines: HashMap::new(),
            uniform_stride,
            uniform_capacity,
            uniform_buf,
            uniform_bg,
            uniform_staging: Vec::new(),
            _dummy_tex: dummy_tex,
            dummy_mask_bg,
            clip_mask: None,
        };
        this.ensure_format_pipelines(&gpu.device, wgpu::TextureFormat::Rgba8Unorm);
        this
    }

    fn vertex_buffers() -> [wgpu::VertexBufferLayout<'static>; 2] {
        [
            wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                }],
            },
            wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 1,
                }],
            },
        ]
    }

    fn make_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        label: &str,
        format: wgpu::TextureFormat,
        topology: wgpu::PrimitiveTopology,
        blend: Option<wgpu::BlendState>,
    ) -> wgpu::RenderPipeline {
        let vbs = Self::vertex_buffers();
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_main"),
                buffers: &vbs,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }

    pub fn ensure_format_pipelines(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) {
        if self.format_pipelines.contains_key(&format) {
            return;
        }
        let normal_unclipped = Self::make_pipeline(
            device,
            &self.pipeline_layout,
            &self.shader,
            "l2a-normal-unclipped",
            format,
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let normal_clipped = Self::make_pipeline(
            device,
            &self.pipeline_layout,
            &self.shader,
            "l2a-normal-clipped",
            format,
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        );
        let multiply_clipped = Self::make_pipeline(
            device,
            &self.pipeline_layout,
            &self.shader,
            "l2a-multiply-clipped",
            format,
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::Src,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        );
        let add_unclipped = Self::make_pipeline(
            device,
            &self.pipeline_layout,
            &self.shader,
            "l2a-add-unclipped",
            format,
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        );
        let add_clipped = Self::make_pipeline(
            device,
            &self.pipeline_layout,
            &self.shader,
            "l2a-add-clipped",
            format,
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        );
        let layer_owner = Self::make_pipeline(
            device,
            &self.pipeline_layout,
            &self.shader,
            "l2a-layer-owner",
            format,
            wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::BlendState::REPLACE),
        );
        let wireframe = Self::make_pipeline(
            device,
            &self.pipeline_layout,
            &self.shader,
            "l2a-wireframe",
            format,
            wgpu::PrimitiveTopology::LineList,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );

        self.format_pipelines.insert(
            format,
            FormatPipelines {
                normal_unclipped,
                normal_clipped,
                multiply_clipped,
                add_unclipped,
                add_clipped,
                layer_owner,
                wireframe,
            },
        );
    }

    fn ensure_clip_mask(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let need = match &self.clip_mask {
            Some(cm) => cm.width != width || cm.height != height,
            None => true,
        };
        if !need {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("l2a-clip-mask"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("l2a-clip-mask-bg"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.mask_sampler),
                },
            ],
        });
        self.clip_mask = Some(ClipMaskTarget {
            width,
            height,
            _tex: tex,
            view,
            bind_group,
        });
    }

    fn ensure_uniform_capacity(&mut self, device: &wgpu::Device, needed_slots: usize) {
        if needed_slots <= self.uniform_capacity {
            return;
        }
        let new_cap = (needed_slots * 2).max(2048);
        self.uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("l2a-uniform-ring"),
            size: (self.uniform_stride as u64) * (new_cap as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("l2a-uniform-bg"),
            layout: &self.uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.uniform_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniforms>() as u64),
                }),
            }],
        });
        self.uniform_capacity = new_cap;
    }

    /// Render 1..N models into `target_view` (used identically by BOTH live window AND headless offscreen).
    pub fn render_models_to_view(
        &mut self,
        gpu: &GpuContext,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        viewport_w: u32,
        viewport_h: u32,
        bg_rgba: [u8; 4],
        mode: RenderMode,
        items: &[ModelRenderItem<'_>],
    ) {
        self.ensure_format_pipelines(&gpu.device, target_format);
        self.ensure_clip_mask(&gpu.device, viewport_w, viewport_h);

        // Sort model items by z_order ascending (painter's order)
        let mut order: Vec<usize> = (0..items.len()).collect();
        order.sort_by_key(|&i| items[i].z_order);

        // Upload deformed vertex positions for every model instance first
        for &idx in &order {
            let item = &items[idx];
            item.gpu.update_positions(&gpu.queue, &item.pose.xy);
        }

        #[derive(Clone, Copy)]
        enum DrawCmd {
            WriteMask {
                item_idx: usize,
                layer_idx: usize,
                atlas_idx: usize,
                uniform_offset: u32,
            },
            DrawLayer {
                item_idx: usize,
                layer_idx: usize,
                atlas_idx: usize,
                uniform_offset: u32,
                pipe_kind: u8, // 0=norm_unclip, 1=norm_clip, 2=mul_clip, 3=add_unclip, 4=add_clip, 5=owner, 6=wire
            },
        }

        let mut cmds: Vec<DrawCmd> = Vec::with_capacity(items.len() * 80);
        let mut uniforms: Vec<DrawUniforms> = Vec::with_capacity(items.len() * 80);
        let stride = self.uniform_stride;

        let push_u = |uniforms: &mut Vec<DrawUniforms>, u: DrawUniforms| -> u32 {
            let slot = uniforms.len() as u32;
            uniforms.push(u);
            slot * stride
        };

        let effective_bg = match mode {
            RenderMode::MagentaStress => [255u8, 0, 255, 255],
            RenderMode::LayerOwner => [24, 24, 28, 255],
            RenderMode::Wireframe => [18, 20, 26, 255],
            _ => bg_rgba,
        };

        for &item_idx in &order {
            let item = &items[item_idx];
            let m = item.model;
            let cw = m.manifest.canvas.width as f32;
            let ch = m.manifest.canvas.height as f32;
            let (roi_min, roi_max) = match item.roi_px {
                Some([x0, y0, x1, y1]) => ([x0, y0], [x1, y1]),
                None => ([0.0, 0.0], [0.0, 0.0]),
            };

            let mut active_clip_base: Option<usize> = None;

            for layer in &m.manifest.layers {
                if !layer.visible || layer.index_count == 0 || layer.atlas_index < 0 {
                    continue;
                }
                let atlas_idx = layer.atlas_index as usize;
                if atlas_idx >= item.gpu.shared.atlas_bind_groups.len() {
                    continue;
                }

                if mode == RenderMode::Wireframe {
                    let u_off = push_u(
                        &mut uniforms,
                        DrawUniforms {
                            canvas_size: [cw, ch],
                            viewport_size: [viewport_w as f32, viewport_h as f32],
                            model_offset: item.offset_ndc,
                            model_scale: item.scale,
                            model_rot_rad: item.rotation_deg.to_radians(),
                            roi_min,
                            roi_max,
                            layer_opacity: layer.opacity,
                            use_clip_mask: 0.0,
                            render_mode: 4,
                            owner_color_packed: 0,
                        },
                    );
                    cmds.push(DrawCmd::DrawLayer {
                        item_idx,
                        layer_idx: layer.index,
                        atlas_idx,
                        uniform_offset: u_off,
                        pipe_kind: 6,
                    });
                    continue;
                }

                let is_clipped = layer.clipping && layer.clip_parent >= 0;
                if is_clipped {
                    let base_idx = layer.clip_parent as usize;
                    if active_clip_base != Some(base_idx) {
                        if let Some(base_layer) = m.manifest.layers.get(base_idx) {
                            if base_layer.atlas_index >= 0 && base_layer.index_count > 0 {
                                let u_off = push_u(
                                    &mut uniforms,
                                    DrawUniforms {
                                        canvas_size: [cw, ch],
                                        viewport_size: [viewport_w as f32, viewport_h as f32],
                                        model_offset: item.offset_ndc,
                                        model_scale: item.scale,
                                        model_rot_rad: item.rotation_deg.to_radians(),
                                        roi_min,
                                        roi_max,
                                        layer_opacity: base_layer.opacity,
                                        use_clip_mask: 0.0,
                                        render_mode: 2, // mask_write
                                        owner_color_packed: 0,
                                    },
                                );
                                cmds.push(DrawCmd::WriteMask {
                                    item_idx,
                                    layer_idx: base_layer.index,
                                    atlas_idx: base_layer.atlas_index as usize,
                                    uniform_offset: u_off,
                                });
                                active_clip_base = Some(base_idx);
                            }
                        }
                    }
                }

                let (render_mode_u32, pipe_kind) = if mode == RenderMode::LayerOwner {
                    (3u32, 5u8)
                } else {
                    match (layer.blend_mode, is_clipped) {
                        (LayerBlend::Normal, false) => (0u32, 0u8),
                        (LayerBlend::Normal, true) => (0u32, 1u8),
                        (LayerBlend::Multiply, _) => (1u32, 2u8),
                        (LayerBlend::Add, false) => (0u32, 3u8),
                        (LayerBlend::Add, true) => (0u32, 4u8),
                    }
                };

                let u_off = push_u(
                    &mut uniforms,
                    DrawUniforms {
                        canvas_size: [cw, ch],
                        viewport_size: [viewport_w as f32, viewport_h as f32],
                        model_offset: item.offset_ndc,
                        model_scale: item.scale,
                        model_rot_rad: item.rotation_deg.to_radians(),
                        roi_min,
                        roi_max,
                        layer_opacity: layer.opacity,
                        use_clip_mask: if is_clipped { 1.0 } else { 0.0 },
                        render_mode: render_mode_u32,
                        owner_color_packed: owner_color_for_layer(layer.index),
                    },
                );
                cmds.push(DrawCmd::DrawLayer {
                    item_idx,
                    layer_idx: layer.index,
                    atlas_idx,
                    uniform_offset: u_off,
                    pipe_kind,
                });
            }
        }

        // Upload all uniforms in a single batched write_buffer call
        self.ensure_uniform_capacity(&gpu.device, uniforms.len().max(1));
        let total_bytes = uniforms.len() * (stride as usize);
        self.uniform_staging.resize(total_bytes.max(stride as usize), 0);
        for (i, u) in uniforms.iter().enumerate() {
            let off = i * (stride as usize);
            let bytes = bytemuck::bytes_of(u);
            self.uniform_staging[off..off + bytes.len()].copy_from_slice(bytes);
        }
        if !uniforms.is_empty() {
            gpu.queue
                .write_buffer(&self.uniform_buf, 0, &self.uniform_staging[..total_bytes]);
        }

        let pipes = &self.format_pipelines[&target_format];
        let clip_mask = self.clip_mask.as_ref().unwrap();

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("l2a-render-encoder"),
            });

        // Clear target first (premultiplied RGBA)
        let bg_a = effective_bg[3] as f64 / 255.0;
        let clear_color = wgpu::Color {
            r: (effective_bg[0] as f64 / 255.0) * bg_a,
            g: (effective_bg[1] as f64 / 255.0) * bg_a,
            b: (effective_bg[2] as f64 / 255.0) * bg_a,
            a: bg_a,
        };

        // Group commands into alternating MaskWrite passes and ColorDraw passes!
        let mut cursor = 0usize;
        let mut target_cleared = false;

        if cmds.is_empty() {
            let _rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("l2a-clear-empty"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        while cursor < cmds.len() {
            match cmds[cursor] {
                DrawCmd::WriteMask {
                    item_idx,
                    layer_idx,
                    atlas_idx,
                    uniform_offset,
                } => {
                    let item = &items[item_idx];
                    let layer = &item.model.manifest.layers[layer_idx];
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("l2a-mask-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &clip_mask.view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rp.set_pipeline(&self.mask_write_pipeline);
                    rp.set_bind_group(0, &self.uniform_bg, &[uniform_offset]);
                    rp.set_bind_group(1, &item.gpu.shared.atlas_bind_groups[atlas_idx], &[]);
                    rp.set_bind_group(2, &self.dummy_mask_bg, &[]);
                    rp.set_vertex_buffer(0, item.gpu.pos_buf.slice(..));
                    rp.set_vertex_buffer(1, item.gpu.shared.uv_buf.slice(..));
                    rp.set_index_buffer(
                        item.gpu.shared.index_buf.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    let start = layer.index_offset as u32;
                    let end = start + layer.index_count as u32;
                    rp.draw_indexed(start..end, layer.vertex_offset as i32, 0..1);
                    cursor += 1;
                }
                DrawCmd::DrawLayer { .. } => {
                    let load = if !target_cleared {
                        target_cleared = true;
                        wgpu::LoadOp::Clear(clear_color)
                    } else {
                        wgpu::LoadOp::Load
                    };
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("l2a-color-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rp.set_bind_group(2, &clip_mask.bind_group, &[]);

                    while cursor < cmds.len() {
                        if let DrawCmd::DrawLayer {
                            item_idx,
                            layer_idx,
                            atlas_idx,
                            uniform_offset,
                            pipe_kind,
                        } = cmds[cursor]
                        {
                            let item = &items[item_idx];
                            let layer = &item.model.manifest.layers[layer_idx];
                            let pipe = match pipe_kind {
                                0 => &pipes.normal_unclipped,
                                1 => &pipes.normal_clipped,
                                2 => &pipes.multiply_clipped,
                                3 => &pipes.add_unclipped,
                                4 => &pipes.add_clipped,
                                5 => &pipes.layer_owner,
                                _ => &pipes.wireframe,
                            };
                            rp.set_pipeline(pipe);
                            rp.set_bind_group(0, &self.uniform_bg, &[uniform_offset]);
                            rp.set_bind_group(
                                1,
                                &item.gpu.shared.atlas_bind_groups[atlas_idx],
                                &[],
                            );
                            rp.set_vertex_buffer(0, item.gpu.pos_buf.slice(..));
                            rp.set_vertex_buffer(1, item.gpu.shared.uv_buf.slice(..));
                            if pipe_kind == 6 {
                                rp.set_index_buffer(
                                    item.gpu.shared.wire_index_buf.slice(..),
                                    wgpu::IndexFormat::Uint32,
                                );
                                let start = (layer.index_offset * 2) as u32;
                                let end = start + (layer.index_count * 2) as u32;
                                rp.draw_indexed(start..end, layer.vertex_offset as i32, 0..1);
                            } else {
                                rp.set_index_buffer(
                                    item.gpu.shared.index_buf.slice(..),
                                    wgpu::IndexFormat::Uint32,
                                );
                                let start = layer.index_offset as u32;
                                let end = start + layer.index_count as u32;
                                rp.draw_indexed(start..end, layer.vertex_offset as i32, 0..1);
                            }
                            cursor += 1;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        gpu.queue.submit(Some(encoder.finish()));
    }

    /// Render offscreen to RGBA8 image on GPU and read back to CPU (used by Agent `inspect.render` & `audit-parity`).
    pub fn render_headless_rgba(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        bg_rgba: [u8; 4],
        mode: RenderMode,
        items: &[ModelRenderItem<'_>],
        gt_image_opt: Option<&RgbaImage>,
    ) -> Result<(RgbaImage, HeadlessMetrics)> {
        let t0 = std::time::Instant::now();
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("l2a-headless-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let effective_mode = if mode == RenderMode::Xray {
            RenderMode::Beauty
        } else {
            mode
        };
        self.render_models_to_view(
            gpu,
            &view,
            format,
            width,
            height,
            bg_rgba,
            effective_mode,
            items,
        );

        let bytes_per_pixel = 4u32;
        let unpadded_bpr = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded_bpr + align - 1) / align) * align;

        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("l2a-readback-buf"),
            size: (padded_bpr as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("l2a-readback-enc"),
            });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("readback channel closed")?
            .context("failed to map GPU readback buffer")?;

        let data = slice.get_mapped_range();
        let mut rgba_pixels = vec![0u8; (width * height * 4) as usize];
        for y in 0..height as usize {
            let src_start = y * (padded_bpr as usize);
            let dst_start = y * (unpadded_bpr as usize);
            rgba_pixels[dst_start..dst_start + (unpadded_bpr as usize)]
                .copy_from_slice(&data[src_start..src_start + (unpadded_bpr as usize)]);
        }
        drop(data);
        readback.unmap();

        // Unpremultiply when background had transparency so PNG encodes standard straight RGBA
        if bg_rgba[3] < 255 {
            for px in rgba_pixels.chunks_exact_mut(4) {
                let a = px[3] as f32;
                if a > 0.0 && a < 255.0 {
                    let inv = 255.0 / a;
                    px[0] = (px[0] as f32 * inv).min(255.0) as u8;
                    px[1] = (px[1] as f32 * inv).min(255.0) as u8;
                    px[2] = (px[2] as f32 * inv).min(255.0) as u8;
                }
            }
        }

        let gpu_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut img: RgbaImage = ImageBuffer::from_raw(width, height, rgba_pixels)
            .ok_or_else(|| anyhow!("failed to build RgbaImage"))?;

        let inverted_tris: usize = items.iter().map(|it| it.pose.inverted_tris).sum();
        let magenta_interior_holes = if mode == RenderMode::MagentaStress {
            count_magenta_interior_holes(&img)
        } else {
            0
        };

        let mut rgb_mae = None;
        let mut sil_iou_pct = None;
        let mut edge_cos_pct = None;

        if let Some(gt_raw) = gt_image_opt {
            let gt_resized: RgbaImage = if gt_raw.width() != width || gt_raw.height() != height {
                image::imageops::resize(
                    gt_raw,
                    width,
                    height,
                    image::imageops::FilterType::CatmullRom,
                )
            } else {
                gt_raw.clone()
            };
            let (mae, iou, ecos) = compute_parity_metrics(&img, &gt_resized);
            rgb_mae = Some(mae);
            sil_iou_pct = Some(iou);
            edge_cos_pct = Some(ecos);

            if mode == RenderMode::Xray {
                img = build_anaglyph_xray(&img, &gt_resized);
            }
        }

        let metrics = HeadlessMetrics {
            width,
            height,
            gpu_adapter: gpu.adapter_name.clone(),
            gpu_backend: gpu.backend_name.clone(),
            gpu_render_ms,
            inverted_tris,
            magenta_interior_holes,
            rgb_mae,
            sil_iou_pct,
            edge_cos_pct,
        };

        Ok((img, metrics))
    }
}

/// Deterministic vivid RGB color per layer index for `layer_owner` inspection.
fn owner_color_for_layer(idx: usize) -> u32 {
    let hue = ((idx as f32 * 0.61803398875) % 1.0) * 6.0;
    let x = 1.0 - (hue % 2.0 - 1.0).abs();
    let (r, g, b) = match hue as u32 {
        0 => (1.0, x, 0.15),
        1 => (x, 1.0, 0.15),
        2 => (0.15, 1.0, x),
        3 => (0.15, x, 1.0),
        4 => (x, 0.15, 1.0),
        _ => (1.0, 0.15, x),
    };
    (((r * 255.0) as u32) << 16) | (((g * 255.0) as u32) << 8) | ((b * 255.0) as u32)
}

/// Flood-fill from image border to separate exterior `#FF00FF` background from true interior tear holes.
pub fn count_magenta_interior_holes(img: &RgbaImage) -> usize {
    let w = img.width() as usize;
    let h = img.height() as usize;
    if w == 0 || h == 0 {
        return 0;
    }
    let is_mag = |x: usize, y: usize| -> bool {
        let p = img.get_pixel(x as u32, y as u32).0;
        p[0] > 235 && p[1] < 20 && p[2] > 235
    };
    let mut visited = vec![false; w * h];
    let mut q = VecDeque::new();
    for x in 0..w {
        for y in [0, h - 1] {
            if is_mag(x, y) && !visited[y * w + x] {
                visited[y * w + x] = true;
                q.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for x in [0, w - 1] {
            if is_mag(x, y) && !visited[y * w + x] {
                visited[y * w + x] = true;
                q.push_back((x, y));
            }
        }
    }
    while let Some((cx, cy)) = q.pop_front() {
        for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as i32 + dx;
            let ny = cy as i32 + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                let ux = nx as usize;
                let uy = ny as usize;
                let k = uy * w + ux;
                if !visited[k] && is_mag(ux, uy) {
                    visited[k] = true;
                    q.push_back((ux, uy));
                }
            }
        }
    }
    let mut holes = 0usize;
    for y in 0..h {
        for x in 0..w {
            if !visited[y * w + x] && is_mag(x, y) {
                holes += 1;
            }
        }
    }
    holes
}

/// Compute exact `(RGB MAE, Silhouette IoU %, Sobel Edge Cos %)` matching `Math-For-Live2D v2.0` audits!
pub fn compute_parity_metrics(rig: &RgbaImage, gt: &RgbaImage) -> (f64, f64, f64) {
    let w = rig.width().min(gt.width()) as usize;
    let h = rig.height().min(gt.height()) as usize;
    let n = (w * h).max(1);

    let mut abs_sum = 0.0f64;
    let mut inter = 0u64;
    let mut uni = 0u64;
    let mut g_rig = vec![0.0f64; w * h];
    let mut g_gt = vec![0.0f64; w * h];

    for y in 0..h {
        for x in 0..w {
            let pr = rig.get_pixel(x as u32, y as u32).0;
            let pg = gt.get_pixel(x as u32, y as u32).0;
            abs_sum += (pr[0] as f64 - pg[0] as f64).abs()
                + (pr[1] as f64 - pg[1] as f64).abs()
                + (pr[2] as f64 - pg[2] as f64).abs();

            let fg_r = (255 - pr[0]).max(255 - pr[1]).max(255 - pr[2]) > 12;
            let fg_g = (255 - pg[0]).max(255 - pg[1]).max(255 - pg[2]) > 12;
            if fg_r && fg_g {
                inter += 1;
            }
            if fg_r || fg_g {
                uni += 1;
            }
            g_rig[y * w + x] = 0.299 * pr[0] as f64 + 0.587 * pr[1] as f64 + 0.114 * pr[2] as f64;
            g_gt[y * w + x] = 0.299 * pg[0] as f64 + 0.587 * pg[1] as f64 + 0.114 * pg[2] as f64;
        }
    }

    let mae = abs_sum / (3.0 * n as f64);
    let iou = if uni > 0 {
        100.0 * (inter as f64) / (uni as f64)
    } else {
        100.0
    };

    // Sobel edge gradient cosine similarity
    let mut dot = 0.0f64;
    let mut n1 = 0.0f64;
    let mut n2 = 0.0f64;
    if w >= 3 && h >= 3 {
        let sobel = |buf: &[f64], x: usize, y: usize| -> f64 {
            let a = buf[(y - 1) * w + (x - 1)];
            let b = buf[(y - 1) * w + x];
            let c = buf[(y - 1) * w + (x + 1)];
            let d = buf[y * w + (x - 1)];
            let f = buf[y * w + (x + 1)];
            let g = buf[(y + 1) * w + (x - 1)];
            let h0 = buf[(y + 1) * w + x];
            let i = buf[(y + 1) * w + (x + 1)];
            let gx = -a + c - 2.0 * d + 2.0 * f - g + i;
            let gy = -a - 2.0 * b - c + g + 2.0 * h0 + i;
            (gx * gx + gy * gy).sqrt()
        };
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let e1 = sobel(&g_rig, x, y);
                let e2 = sobel(&g_gt, x, y);
                dot += e1 * e2;
                n1 += e1 * e1;
                n2 += e2 * e2;
            }
        }
    }
    let edge_cos = if n1 > 1e-9 && n2 > 1e-9 {
        100.0 * dot / (n1.sqrt() * n2.sqrt())
    } else {
        100.0
    };
    (mae, iou, edge_cos)
}

/// Red = Rig grayscale, Cyan (G+B) = GT grayscale -> perfect overlap looks neutral gray/white!
pub fn build_anaglyph_xray(rig: &RgbaImage, gt: &RgbaImage) -> RgbaImage {
    let w = rig.width().min(gt.width());
    let h = rig.height().min(gt.height());
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let pr = rig.get_pixel(x, y).0;
            let pg = gt.get_pixel(x, y).0;
            let lr = (0.299 * pr[0] as f32 + 0.587 * pr[1] as f32 + 0.114 * pr[2] as f32) as u8;
            let lg = (0.299 * pg[0] as f32 + 0.587 * pg[1] as f32 + 0.114 * pg[2] as f32) as u8;
            out.put_pixel(x, y, Rgba([lr, lg, lg, 255]));
        }
    }
    out
}
