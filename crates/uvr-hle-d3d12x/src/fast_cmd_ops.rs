// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BarrierStage, ImageSubresourceRange, PipelineStateDescriptor, PixelFormat, PrimitiveTopology,
    SamplerDesc, ScissorOp, ViewportOp,
};

use crate::abi::{D3D12IndexBufferView, D3D12VertexBufferView};
use crate::memory_value::{MemoryWait, RecordedWriteValue};
use crate::state::{CbvSrvUavDescriptor, RecordedCmdOp};

const INLINE_ROOT_CONSTANTS: usize = 4;
const INLINE_DESCRIPTOR_HEAPS: usize = 2;

pub(crate) enum RootConstantValues {
    Inline {
        values: [u32; INLINE_ROOT_CONSTANTS],
        len: u8,
    },
    Heap(Vec<u32>),
}

impl RootConstantValues {
    pub(crate) const fn single(value: u32) -> Self {
        Self::Inline {
            values: [value, 0, 0, 0],
            len: 1,
        }
    }

    pub(crate) fn from_slice(src: &[u32]) -> Self {
        if let Ok(len) = u8::try_from(src.len())
            && src.len() <= INLINE_ROOT_CONSTANTS
        {
            let mut values = [0u32; INLINE_ROOT_CONSTANTS];
            values[..src.len()].copy_from_slice(src);
            Self::Inline { values, len }
        } else {
            Self::Heap(src.to_vec())
        }
    }

    pub(crate) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { values, len } => &values[..usize::from(*len)],
            Self::Heap(values) => values.as_slice(),
        }
    }
}

pub(crate) enum BoundDescriptorHeaps {
    Inline {
        handles: [u64; INLINE_DESCRIPTOR_HEAPS],
        len: u8,
    },
    Heap(Vec<u64>),
}

impl BoundDescriptorHeaps {
    pub(crate) fn from_vec(src: Vec<u64>) -> Self {
        if let Ok(len) = u8::try_from(src.len())
            && src.len() <= INLINE_DESCRIPTOR_HEAPS
        {
            let mut handles = [0u64; INLINE_DESCRIPTOR_HEAPS];
            handles[..src.len()].copy_from_slice(&src);
            Self::Inline { handles, len }
        } else {
            Self::Heap(src)
        }
    }

    pub(crate) fn into_vec(self) -> Vec<u64> {
        match self {
            Self::Inline { handles, len } => handles[..usize::from(len)].to_vec(),
            Self::Heap(handles) => handles,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DecodedIndirectArgs {
    pub(crate) command_signature: u64,
    pub(crate) max_command_count: u32,
    pub(crate) arg_buffer_resource: u64,
    pub(crate) arg_buffer_offset: u64,
    pub(crate) count_buffer_resource: Option<u64>,
    pub(crate) count_buffer_offset: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct CopyBufferRegionOp {
    pub(crate) dst_resource: u64,
    pub(crate) dst_offset: u64,
    pub(crate) src_resource: u64,
    pub(crate) src_offset: u64,
    pub(crate) num_bytes: u64,
}

pub(crate) struct ClearDepthStencilOp {
    pub(crate) target: Option<(u64, Option<ImageSubresourceRange>)>,
    pub(crate) flags: u32,
    pub(crate) depth: f32,
    pub(crate) stencil: u8,
    pub(crate) rects: Option<Vec<ScissorOp>>,
}

pub(crate) struct DecodedVertexBuffers {
    pub(crate) start_slot: usize,
    pub(crate) end_slot: usize,
    pub(crate) views: Option<Vec<D3D12VertexBufferView>>,
}

pub(crate) struct PipelinedCopyTexture {
    pub(crate) dst_res: u64,
    pub(crate) src_res: u64,
    pub(crate) op: Option<RecordedCmdOp>,
}

pub(crate) struct PipelinedRenderTargets {
    pub(crate) rtv_formats: Vec<PixelFormat>,
    pub(crate) rtv_resources: Vec<Option<u64>>,
    pub(crate) rtv_subresources: Vec<Option<ImageSubresourceRange>>,
    pub(crate) dsv_format: PixelFormat,
    pub(crate) dsv_resource: Option<u64>,
    pub(crate) dsv_subresource: Option<ImageSubresourceRange>,
}

pub(crate) struct PipelinedClearRtv {
    pub(crate) target: Option<(u64, PixelFormat, Option<ImageSubresourceRange>)>,
    pub(crate) color: [f32; 4],
    pub(crate) rects: Option<Vec<ScissorOp>>,
}

#[derive(Clone, Copy)]
pub(crate) enum PipelinedDrawOp {
    DrawInstanced {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexedInstanced {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: u32,
        first_instance: u32,
    },
    Dispatch {
        groups: [u32; 3],
        use_thread_dimensions: bool,
    },
    DispatchMesh {
        group_x: u32,
        group_y: u32,
        group_z: u32,
    },
}

pub(crate) enum PipelinedCmdOp {
    ClearState {
        bound_pso: Option<Arc<PipelineStateDescriptor>>,
    },
    Draw(PipelinedDrawOp),
    CopyBufferRegion(CopyBufferRegionOp),
    CopyTextureRegion(Box<PipelinedCopyTexture>),
    CopyResource {
        dst_resource: u64,
        src_resource: u64,
    },
    SetPrimitiveTopology(PrimitiveTopology),
    SetViewports(Vec<ViewportOp>),
    SetScissorRects(Vec<ScissorOp>),
    SetBlendFactor([f32; 4]),
    SetStencilRef(u32),
    SetPipelineState(Option<Arc<PipelineStateDescriptor>>),
    MemoryBarrier {
        src_stage: BarrierStage,
        dst_stage: BarrierStage,
    },
    MemoryBarriers(Vec<(BarrierStage, BarrierStage)>),
    SetDescriptorHeaps(BoundDescriptorHeaps),
    SetRootSignature {
        graphics: bool,
        rs_handle: Option<u64>,
    },
    SetRootDescriptorTable {
        graphics: bool,
        param_index: u32,
        base_gpu_handle: u64,
    },
    SetRoot32BitConstants {
        graphics: bool,
        root_param_index: u32,
        dest_offset: u32,
        values: RootConstantValues,
    },
    BindRootViewVa {
        slot: u16,
        param_index: u32,
        gpu_va: u64,
    },
    SetIndexBuffer(Option<D3D12IndexBufferView>),
    SetVertexBuffers {
        start_slot: usize,
        end_slot: usize,
        views: Option<Vec<D3D12VertexBufferView>>,
    },
    SetRenderTargets(Box<PipelinedRenderTargets>),
    ClearDepthStencilView(Box<ClearDepthStencilOp>),
    ClearRenderTargetView(Box<PipelinedClearRtv>),
    ExecuteIndirect(Box<DecodedIndirectArgs>),
    SetDepthBounds {
        min_bits: u32,
        max_bits: u32,
    },
    WriteValue {
        address: u64,
        kind: RecordedWriteValue,
    },
    WaitMemory(MemoryWait),
}

#[derive(Clone, Copy)]
pub(crate) enum PipelinedDeviceOp {
    MarkAttachmentUsage {
        resource_handle: u64,
        is_dsv: bool,
    },
    CbvSrvUav {
        device_handle: u64,
        dest_cpu_handle: u64,
        view: Option<CbvSrvUavDescriptor>,
    },
    Sampler {
        device_handle: u64,
        dest_cpu_handle: u64,
        sampler: Option<SamplerDesc>,
    },
}
