// SPDX-License-Identifier: MIT

pub use uvr_gfx_core::{
    CompareOp, PixelFormat, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter,
    ShaderStage,
};

use crate::ir::ScalarType;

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
    SmoothCentroid,
    SmoothSample,
    NoPerspectiveCentroid,
    NoPerspectiveSample,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PsInterpolantDesc {
    pub usage: u8,
    pub row: u8,
    pub channel_mask: u8,
    pub attr: u8,
    pub second_row: u8,
    pub flags: u8,
}

impl PsInterpolantDesc {
    #[must_use]
    pub const fn is_flat(self) -> bool {
        (self.flags & 0x01) != 0
    }

    #[must_use]
    pub const fn is_interpolated(self) -> bool {
        (self.flags & 0x02) != 0
    }

    #[must_use]
    pub const fn is_fp16(self) -> bool {
        (self.flags & 0x08) != 0
    }

    #[must_use]
    pub const fn is_packed_pair(self) -> bool {
        (self.flags & 0x10) != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PsConservativeZ {
    #[default]
    Any,
    DepthLess,
    DepthGreater,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FragmentExecutionControl {
    pub early_fragment_tests: bool,
    pub conservative_z: PsConservativeZ,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PsStageContract {
    pub interpolants: Vec<PsInterpolantDesc>,
    pub spi_ps_input_addr: u32,
    pub db_shader_control: u32,
    pub cb_shader_mask: u32,
}

impl PsStageContract {
    #[must_use]
    pub const fn exports_depth(&self) -> bool {
        (self.db_shader_control & (1 << 0)) != 0
    }

    #[must_use]
    pub const fn early_fragment_tests(&self) -> bool {
        (self.db_shader_control & (1 << 12)) != 0
            && (self.db_shader_control & ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 8))) == 0
    }

    #[must_use]
    pub const fn conservative_z(&self) -> PsConservativeZ {
        match (self.db_shader_control >> 13) & 3 {
            1 => PsConservativeZ::DepthLess,
            2 => PsConservativeZ::DepthGreater,
            _ => PsConservativeZ::Any,
        }
    }

    #[must_use]
    pub const fn execution_control(&self) -> FragmentExecutionControl {
        FragmentExecutionControl {
            early_fragment_tests: self.early_fragment_tests(),
            conservative_z: self.conservative_z(),
        }
    }

    #[must_use]
    pub fn map_mrt_export_location(&self, export_slot: u8) -> Option<u32> {
        if self.cb_shader_mask == 0 {
            return Some(u32::from(export_slot));
        }
        let mut seen = 0u8;
        for rt in 0..8u32 {
            if ((self.cb_shader_mask >> (rt * 4)) & 0xF) != 0 {
                if seen == export_slot {
                    return Some(rt);
                }
                seen = seen.saturating_add(1);
            }
        }
        None
    }

    #[must_use]
    pub fn find_interpolant(&self, attr: u8) -> Option<PsInterpolantDesc> {
        self.interpolants.iter().copied().find(|d| d.attr == attr)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VsInputAttr {
    pub usage: u8,
    pub row: u8,
    pub channel_mask: u8,
    pub base_vgpr: u8,
    pub max_channel: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VsOutputAttr {
    pub usage: u8,
    pub row: u8,
    pub param: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RectListVaryingDesc {
    pub location: u32,
    pub scalar: ScalarType,
    pub flat: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VsStageContract {
    pub has_fetch_subroutine: bool,
    pub fetch_sgpr: Option<u8>,
    pub inputs: Vec<VsInputAttr>,
    pub outputs: Vec<VsOutputAttr>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FragmentOutputScalar {
    #[default]
    Float,
    Uint,
    Sint,
}

impl FragmentOutputScalar {
    #[must_use]
    pub const fn from_pixel_format(format: PixelFormat) -> Self {
        if format.is_uint() {
            Self::Uint
        } else if format.is_sint() {
            Self::Sint
        } else {
            Self::Float
        }
    }

    #[must_use]
    pub const fn to_scalar_type(self) -> ScalarType {
        match self {
            Self::Float => ScalarType::F32,
            Self::Uint => ScalarType::U32,
            Self::Sint => ScalarType::I32,
        }
    }

    #[must_use]
    const fn tag(self) -> u16 {
        match self {
            Self::Float => 0,
            Self::Uint => 1,
            Self::Sint => 2,
        }
    }

    #[must_use]
    const fn from_tag(tag: u16) -> Option<Self> {
        match tag {
            0 => Some(Self::Float),
            1 => Some(Self::Uint),
            2 => Some(Self::Sint),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FragmentOutputTypes(pub [FragmentOutputScalar; 8]);

impl FragmentOutputTypes {
    #[must_use]
    pub const fn all_float() -> Self {
        Self([FragmentOutputScalar::Float; 8])
    }

    #[must_use]
    pub fn from_pixel_formats(formats: &[PixelFormat]) -> Self {
        let mut slots = [FragmentOutputScalar::Float; 8];
        for (slot, &fmt) in slots.iter_mut().zip(formats.iter().take(8)) {
            *slot = FragmentOutputScalar::from_pixel_format(fmt);
        }
        Self(slots)
    }

    #[must_use]
    pub const fn for_location(self, location: u32) -> FragmentOutputScalar {
        if location < 8 {
            self.0[location as usize]
        } else {
            FragmentOutputScalar::Float
        }
    }

    #[must_use]
    pub const fn to_bits(self) -> u16 {
        let mut bits = 0u16;
        let mut idx = 0usize;
        while idx < 8 {
            bits |= self.0[idx].tag() << (idx * 2);
            idx += 1;
        }
        bits
    }

    #[must_use]
    pub const fn from_bits(bits: u16) -> Option<Self> {
        let mut slots = [FragmentOutputScalar::Float; 8];
        let mut idx = 0usize;
        while idx < 8 {
            let Some(scalar) = FragmentOutputScalar::from_tag((bits >> (idx * 2)) & 0x3) else {
                return None;
            };
            slots[idx] = scalar;
            idx += 1;
        }
        Some(Self(slots))
    }

    #[must_use]
    pub const fn is_all_float(self) -> bool {
        self.to_bits() == 0
    }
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
    pub ps_stage: Option<PsStageContract>,
    pub vs_stage: Option<VsStageContract>,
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
