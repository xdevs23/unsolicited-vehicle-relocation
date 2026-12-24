// SPDX-License-Identifier: MIT

pub use uvr_gfx_core::{
    BUFFER_ELEMENT_STRIDE_BITS, BUFFER_FORMAT_NUMERIC_BITS, BUFFER_STRIDE_TABLE_BINDING,
    BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD,
    BUFFER_STRIDE_TABLE_GUEST_ADDRESS_DWORDS, BUFFER_STRIDE_TABLE_HEADER_BYTES,
    BUFFER_STRIDE_TABLE_HEADER_DWORDS, BUFFER_STRIDE_TABLE_LANE_BASE_DWORD,
    BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD, BUFFER_STRIDE_TABLE_LANE_DWORDS,
    BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD, BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD,
    BUFFER_STRIDE_TABLE_ZERO_DWORD, BufferComponentField, BufferElement, BufferFormat,
    BufferFormatLayout, BufferNumericFormat, BufferStrideTableEntry, D3D12_MAX_ROOT_COST,
    DESCRIPTOR_BINDING_PARAM_STRIDE, GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET,
    GLOBAL_VA_TABLE_ENTRY_BYTES, GLOBAL_VA_TABLE_ENTRY_DWORDS,
    GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD, GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD,
    GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD, GLOBAL_VA_TABLE_HEADER_BYTES,
    GLOBAL_VA_TABLE_HEADER_DWORDS, GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD,
    GLOBAL_VA_TABLE_HEADER_HEAP_SLOT_COUNT_DWORD, GlobalVaTableEntry, GlobalVaTableHeader,
    HEAP_SLOT_KEY_BASE, HEAP_SLOT_KEY_STRIDE, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_META_STRIDE_BYTES, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    RESOURCE_HEAP_STRIDE_BINDING, RootArgumentKind, RootArgumentLayout, SAMPLER_HEAP_BINDING,
    SAMPLER_HEAP_DESCRIPTOR_SET, decode_resource_binding, pack_buffer_stride_table,
};

pub const COMPUTE_SPILL_TABLE_FIRST_SGPR: u8 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UserSgprContent {
    RootConstants {
        parameter: u32,
        dword_offset: u32,
        count_dwords: u32,
    },
    DescriptorTable {
        parameter: u32,
        max_dword_offset: u32,
    },
    RootDescriptor {
        parameter: u32,
    },
    ResourceHeapBase,
    SamplerHeapBase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UserSgprSlot {
    pub first_sgpr: u8,
    pub content: UserSgprContent,
}

impl UserSgprSlot {
    #[must_use]
    pub const fn sgpr_count(&self) -> u32 {
        match self.content {
            UserSgprContent::RootConstants { count_dwords, .. } => count_dwords,
            UserSgprContent::RootDescriptor { .. } => 2,
            UserSgprContent::DescriptorTable { .. }
            | UserSgprContent::ResourceHeapBase
            | UserSgprContent::SamplerHeapBase => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UserSgprLayout {
    pub slots: Vec<UserSgprSlot>,
    pub spilled_slots: Vec<UserSgprSlot>,
}
