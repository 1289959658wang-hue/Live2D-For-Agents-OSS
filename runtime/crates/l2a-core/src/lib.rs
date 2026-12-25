//! `l2a-core`: Zero-copy `.l2a` bundle loader, per-model ParameterBus, Stage 2 baked morphs,
//! Stage 3 C^inf Bernstein-Bezier + in-loop C^2 crown-stitch exact Newton deformer, Stage 3B
//! Head Z / Body XYZ / Breath, Stage 4 Cubism-calibrated pendulum ODE & mesh physics, and InvTri==0 guard.

pub mod bezier;
pub mod deformer;
pub mod loader;
pub mod param_bus;
pub mod physics;

pub use deformer::{DeformedPose, ModelRuntime};
pub use loader::L2aModel;
pub use param_bus::{BlendMode, ParameterBus, SourceBinding, SourceKind};
pub use physics::PhysicsState;
