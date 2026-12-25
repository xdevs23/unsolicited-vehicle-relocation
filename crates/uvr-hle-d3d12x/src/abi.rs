// SPDX-License-Identifier: MIT

pub use crate::abi::rtv_dsv_decode::*;
pub(crate) use crate::abi::view_limits::*;
pub use crate::abi_cmd::*;

#[path = "rtv_dsv_decode.rs"]
pub mod rtv_dsv_decode;
#[path = "abi_view_limits.rs"]
mod view_limits;

pub const D3D_ROOT_SIGNATURE_VERSION_1_0: u32 = 1;
pub const D3D_ROOT_SIGNATURE_VERSION_1_1: u32 = 2;

pub const D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER: u32 = 3;
pub const D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE: u32 = 0x1;
pub const D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE: u32 = 0x2;
pub const D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE: u32 = 0x2;

pub const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
pub const D3D12_HEAP_TYPE_UPLOAD: u32 = 2;
pub const D3D12_HEAP_TYPE_READBACK: u32 = 3;
pub const D3D12_HEAP_TYPE_CUSTOM: u32 = 4;

pub const D3D12_CPU_PAGE_PROPERTY_UNKNOWN: u32 = 0;
pub const D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE: u32 = 1;
pub const D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE: u32 = 2;
pub const D3D12_CPU_PAGE_PROPERTY_WRITE_BACK: u32 = 3;

pub const D3D12_MEMORY_POOL_UNKNOWN: u32 = 0;
pub const D3D12_MEMORY_POOL_L0: u32 = 1;
pub const D3D12_MEMORY_POOL_L1: u32 = 2;

pub const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;

pub const D3D12_COMMAND_LIST_TYPE_DIRECT: u32 = 0;
pub const D3D12_COMMAND_LIST_TYPE_BUNDLE: u32 = 1;
pub const D3D12_COMMAND_LIST_TYPE_COMPUTE: u32 = 2;
pub const D3D12_COMMAND_LIST_TYPE_COPY: u32 = 3;

pub const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: u32 = 2;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_DSV: u32 = 3;
pub const D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE: u32 = 1;

pub const XALLOC_OBJECT_TYPE_SHIFT: u32 = 16;
pub const XALLOC_OBJECT_TYPE_D3D: u64 = 128;
pub const XALLOC_MEM_TYPE_DESCRIPTOR_HEAP: u64 = 0x0004;
pub const XALLOC_MEM_TYPE_GRAPHICS_RESOURCE: u64 = 0x8000;
pub const XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS: u64 =
    (XALLOC_OBJECT_TYPE_D3D << XALLOC_OBJECT_TYPE_SHIFT) | XALLOC_MEM_TYPE_DESCRIPTOR_HEAP;
pub const XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS: u64 =
    (XALLOC_OBJECT_TYPE_D3D << XALLOC_OBJECT_TYPE_SHIFT) | XALLOC_MEM_TYPE_GRAPHICS_RESOURCE;

pub const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;

pub const D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER: u32 = 0x1;
pub const D3D12_RESOURCE_STATE_INDEX_BUFFER: u32 = 0x2;
pub const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x4;
pub const D3D12_RESOURCE_STATE_UNORDERED_ACCESS: u32 = 0x8;
pub const D3D12_RESOURCE_STATE_DEPTH_WRITE: u32 = 0x10;
pub const D3D12_RESOURCE_STATE_DEPTH_READ: u32 = 0x20;
pub const D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
pub const D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE: u32 = 0x80;
pub const D3D12_RESOURCE_STATE_STREAM_OUT: u32 = 0x100;
pub const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
pub const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;
pub const D3D12_RESOURCE_STATE_RESOLVE_DEST: u32 = 0x1000;
pub const D3D12_RESOURCE_STATE_RESOLVE_SOURCE: u32 = 0x2000;

pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: u32 = 0;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: u32 = 1;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: u32 = 2;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW: u32 = 3;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW: u32 = 4;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT: u32 = 5;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW: u32 = 6;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW: u32 = 7;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW: u32 = 8;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS: u32 = 9;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: u32 = 10;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT: u32 = 11;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_EXTENDED_FIRST: u32 = 100;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_DISPATCH_SINGLE: u32 = 105;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_EXTENDED_LAST: u32 = 127;

pub const D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT: u64 = 4_096;
pub const D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT: u64 = 65_536;
pub const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u64 = 256;
pub const D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: u64 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12Luid {
    pub low_part: u32,
    pub high_part: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12HeapProperties {
    pub heap_type: u32,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12HeapDesc {
    pub size_in_bytes: u64,
    pub properties: D3D12HeapProperties,
    pub pad0: u32,
    pub alignment: u64,
    pub flags: u32,
    pub pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12ResourceDesc {
    pub dimension: u32,
    pub pad0: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub layout: u32,
    pub flags: u32,
    pub pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12MipRegion {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12ResourceDesc1 {
    pub dimension: u32,
    pub pad0: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub layout: u32,
    pub flags: u32,
    pub sampler_feedback_mip_region: D3D12MipRegion,
}

impl D3D12ResourceDesc1 {
    #[must_use]
    pub const fn from_desc(desc: D3D12ResourceDesc) -> Self {
        Self {
            dimension: desc.dimension,
            pad0: 0,
            alignment: desc.alignment,
            width: desc.width,
            height: desc.height,
            depth_or_array_size: desc.depth_or_array_size,
            mip_levels: desc.mip_levels,
            format: desc.format,
            sample_desc: desc.sample_desc,
            layout: desc.layout,
            flags: desc.flags,
            sampler_feedback_mip_region: D3D12MipRegion {
                width: 0,
                height: 0,
                depth: 0,
            },
        }
    }

    #[must_use]
    pub const fn to_desc(self) -> D3D12ResourceDesc {
        D3D12ResourceDesc {
            dimension: self.dimension,
            pad0: 0,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_desc: self.sample_desc,
            layout: self.layout,
            flags: self.flags,
            pad1: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12ResourceAllocationInfo {
    pub size_in_bytes: u64,
    pub alignment: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12DescriptorHeapDesc {
    pub heap_type: u32,
    pub num_descriptors: u32,
    pub flags: u32,
    pub node_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12CommandQueueDesc {
    pub queue_type: u32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12QueryHeapDesc {
    pub heap_type: u32,
    pub count: u32,
    pub node_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12IndirectArgumentDescRaw {
    pub arg_type: u32,
    pub data: [u32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12CommandSignatureDesc {
    pub byte_stride: u32,
    pub num_argument_descs: u32,
    pub argument_descs_ptr: u64,
    pub node_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12Range {
    pub begin: u64,
    pub end: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12ResourceBarrierRaw {
    pub barrier_type: u32,
    pub flags: u32,
    pub payload: [u64; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12SubresourceFootprint {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: D3D12SubresourceFootprint,
    pub pad0: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12VertexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub stride_in_bytes: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12IndexBufferView {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub format: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12RootSignatureDescRaw {
    pub num_parameters: u32,
    pub pad0: u32,
    pub parameters_ptr: u64,
    pub num_static_samplers: u32,
    pub pad1: u32,
    pub static_samplers_ptr: u64,
    pub flags: u32,
    pub pad2: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12VersionedRootSignatureDescRaw {
    pub version: u32,
    pub pad0: u32,
    pub desc: D3D12RootSignatureDescRaw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12RootParameterRaw {
    pub parameter_type: u32,
    pub pad0: u32,
    pub data0: u64,
    pub data1: u64,
    pub shader_visibility: u32,
    pub pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12DescriptorRangeRaw {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12DescriptorRange1Raw {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12StaticSamplerDescRaw {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias_bits: u32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod_bits: u32,
    pub max_lod_bits: u32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

#[must_use]
pub const fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

#[must_use]
pub const fn descriptor_increment_size(heap_type: u32) -> u32 {
    match heap_type {
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        | D3D12_DESCRIPTOR_HEAP_TYPE_RTV
        | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => 16,
        _ => 32,
    }
}

#[must_use]
pub const fn custom_heap_properties(heap_type: u32, node_mask: u32) -> D3D12HeapProperties {
    let mask = if node_mask == 0 { 1 } else { node_mask };
    match heap_type {
        D3D12_HEAP_TYPE_DEFAULT => D3D12HeapProperties {
            heap_type: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
            memory_pool_preference: D3D12_MEMORY_POOL_L1,
            creation_node_mask: mask,
            visible_node_mask: mask,
        },
        D3D12_HEAP_TYPE_UPLOAD => D3D12HeapProperties {
            heap_type: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
            memory_pool_preference: D3D12_MEMORY_POOL_L0,
            creation_node_mask: mask,
            visible_node_mask: mask,
        },
        D3D12_HEAP_TYPE_READBACK => D3D12HeapProperties {
            heap_type: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            memory_pool_preference: D3D12_MEMORY_POOL_L0,
            creation_node_mask: mask,
            visible_node_mask: mask,
        },
        _ => D3D12HeapProperties {
            heap_type: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            memory_pool_preference: D3D12_MEMORY_POOL_UNKNOWN,
            creation_node_mask: mask,
            visible_node_mask: mask,
        },
    }
}

#[must_use]
pub const fn format_block_extent(dxgi_format: u32) -> (u64, u64) {
    match dxgi_format {
        70..=84 | 94..=99 => (4, 4),
        68 | 69 | 107 => (2, 1),
        _ => (1, 1),
    }
}

#[must_use]
pub const fn format_block_dim(dxgi_format: u32) -> u64 {
    format_block_extent(dxgi_format).0
}

#[must_use]
pub const fn format_has_stencil_plane(dxgi_format: u32) -> bool {
    matches!(dxgi_format, 19 | 20 | 44 | 45 | 118)
}

#[must_use]
pub const fn format_bytes_per_element(dxgi_format: u32) -> u64 {
    match dxgi_format {
        1..=4 | 73..=78 | 82..=84 | 94..=99 => 16,
        5..=8 => 12,
        9..=18 | 70..=72 | 79..=81 | 102 => 8,
        48..=59 | 85 | 86 | 114 | 115 | 118 | 119 | 191 => 2,
        22 | 47 | 60..=65 | 111..=113 | 120 | 190 => 1,
        _ => 4,
    }
}

#[must_use]
pub(crate) fn effective_mip_levels(desc: &D3D12ResourceDesc) -> u32 {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return 1;
    }
    if desc.mip_levels > 0 {
        return u32::from(desc.mip_levels);
    }
    let depth = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    let max_dim = desc.width.max(u64::from(desc.height)).max(depth).max(1);
    max_dim.bit_width().max(1)
}
