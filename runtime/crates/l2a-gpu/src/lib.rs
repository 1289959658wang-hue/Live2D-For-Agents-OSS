//! `l2a-gpu`: wgpu (DX12/Vulkan) premultiplied RGBA + clipping-mask + MULTIPLY multi-model GPU renderer,
//! headless offscreen Agent diagnostic inspector (`beauty`, `wireframe`, `layer_owner`, `magenta_stress`, `xray`),
//! and smooth critically-damped interactive live viewport!

pub mod renderer;
pub mod smooth;

pub use renderer::{
    GpuContext, GpuPreference, HeadlessMetrics, ModelGpuResources, ModelRenderItem, RenderMode,
    SceneRenderer,
};
pub use smooth::{SmoothF32, SmoothModelTransform, SmoothWindowTransform};
