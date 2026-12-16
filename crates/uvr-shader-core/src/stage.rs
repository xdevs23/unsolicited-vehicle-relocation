// SPDX-License-Identifier: MIT

pub use uvr_gfx_core::ShaderStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaveSize {
    Wave32,
    Wave64,
}

impl WaveSize {
    #[must_use]
    pub const fn lanes(self) -> u32 {
        match self {
            Self::Wave32 => 32,
            Self::Wave64 => 64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterpolationMode {
    Smooth,
    Flat,
    NoPerspective,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VertexInputSemantic {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub register: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterContract {
    pub user_sgpr_count: u8,
    pub input_vgpr_count: u8,
    pub wave_size: WaveSize,
    pub workgroup_size: [u32; 3],
    pub interpolants: Vec<(u32, InterpolationMode)>,
    pub vertex_inputs: Vec<VertexInputSemantic>,
    pub fragment_attr_locations: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    UniformBuffer,
    RootConstants { num_32bit_values: u32 },
    SampledTexture,
    StorageTexture,
    StorageBuffer,
    Sampler,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindingCount {
    Fixed(u32),
    Unbounded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceBinding {
    pub set: u32,
    pub binding: u32,
    pub kind: ResourceKind,
    pub count: BindingCount,
}
