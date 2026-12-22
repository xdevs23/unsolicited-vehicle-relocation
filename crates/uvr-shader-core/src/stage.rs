// SPDX-License-Identifier: MIT

pub use uvr_gfx_core::{
    CompareOp, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter, ShaderStage,
};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshOutputTopology {
    Lines,
    Triangles,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshOutputParam {
    pub param: u8,
    pub row: u8,
    pub per_primitive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshContract {
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub topology: MeshOutputTopology,
    pub lds_bytes: u32,
    pub mesh_stride: u32,
    pub outputs: Vec<MeshOutputParam>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterContract {
    pub user_sgpr_count: u8,
    pub input_vgpr_count: u8,
    pub wave_size: WaveSize,
    pub workgroup_size: [u32; 3],
    pub workgroup_id_enables: [bool; 3],
    pub interpolants: Vec<(u32, InterpolationMode)>,
    pub vertex_inputs: Vec<VertexInputSemantic>,
    pub fragment_attr_locations: Vec<u32>,
    pub mesh: Option<MeshContract>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    UniformBuffer,
    RootConstants { num_32bit_values: u32 },
    SampledTexture,
    StorageTexture,
    StorageBuffer,
    Sampler,
    InlineSampler(SamplerDesc),
    SamplerHeap,
    GlobalVaTable,
    BufferStrideTable,
    ResourceHeapBuffers,
    ResourceHeapSampledImages,
    ResourceHeapStorageImages,
    ResourceHeapStrideTable,
}

impl ResourceKind {
    #[must_use]
    pub const fn is_sampler(self) -> bool {
        matches!(self, Self::Sampler | Self::InlineSampler(_))
    }

    #[must_use]
    pub const fn is_sampler_heap(self) -> bool {
        matches!(self, Self::SamplerHeap)
    }

    #[must_use]
    pub const fn is_global_va_table(self) -> bool {
        matches!(self, Self::GlobalVaTable)
    }

    #[must_use]
    pub const fn is_buffer_stride_table(self) -> bool {
        matches!(self, Self::BufferStrideTable)
    }

    #[must_use]
    pub const fn is_resource_heap_buffers(self) -> bool {
        matches!(self, Self::ResourceHeapBuffers)
    }

    #[must_use]
    pub const fn is_resource_heap_sampled_images(self) -> bool {
        matches!(self, Self::ResourceHeapSampledImages)
    }

    #[must_use]
    pub const fn is_resource_heap_storage_images(self) -> bool {
        matches!(self, Self::ResourceHeapStorageImages)
    }

    #[must_use]
    pub const fn is_resource_heap_stride_table(self) -> bool {
        matches!(self, Self::ResourceHeapStrideTable)
    }

    #[must_use]
    pub const fn is_resource_heap_array(self) -> bool {
        matches!(
            self,
            Self::ResourceHeapBuffers
                | Self::ResourceHeapSampledImages
                | Self::ResourceHeapStorageImages
        )
    }

    #[must_use]
    pub const fn inline_sampler(self) -> Option<SamplerDesc> {
        match self {
            Self::InlineSampler(desc) => Some(desc),
            _ => None,
        }
    }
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

impl ResourceBinding {
    #[must_use]
    pub const fn new(set: u32, binding: u32, kind: ResourceKind, count: BindingCount) -> Self {
        Self {
            set,
            binding,
            kind,
            count,
        }
    }
}
