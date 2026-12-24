// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    IndexUniformity, IrOp, LoweringFeatureFlags, ResourceRef, ShaderError, ValueId,
};

use crate::emit_buffer_format::BufferFormatFn;
use crate::policy_scan::{
    BufferAccessMode, BufferStrideUsage, ModuleUsage, ScanCtx, require_int32_heap_index,
};

fn scan_resource_heap_buffer(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    index: ValueId,
    uniformity: IndexUniformity,
    access: BufferAccessMode,
) -> Result<(), ShaderError> {
    require_int32_heap_index(ctx, index)?;
    usage
        .feature_needs
        .insert(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
    usage.resource_heap_buffers.record(uniformity);
    usage.resource_heap_stride_table = BufferStrideUsage::Used;
    if access == BufferAccessMode::ReadWrite {
        usage.resource_heap_buffer_access = access;
    }
    Ok(())
}

fn scan_buffer_access(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    buffer: ResourceRef,
    access: BufferAccessMode,
) -> Result<(), ShaderError> {
    match buffer {
        ResourceRef::Binding(binding_index) => {
            let buffers = match access {
                BufferAccessMode::ReadOnly => &mut usage.read_buffers,
                BufferAccessMode::ReadWrite => &mut usage.write_buffers,
            };
            buffers.extend([binding_index]);
            Ok(())
        }
        ResourceRef::Heap { index, uniformity } => {
            scan_resource_heap_buffer(ctx, usage, index, uniformity, access)
        }
    }
}

fn scan_element_lookup(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    buffer: ResourceRef,
) -> Result<(), ShaderError> {
    match buffer {
        ResourceRef::Binding(_) => usage.buffer_stride_table = BufferStrideUsage::Used,
        ResourceRef::Heap { index, .. } => {
            require_int32_heap_index(ctx, index)?;
            usage
                .feature_needs
                .insert(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING);
            usage.resource_heap_stride_table = BufferStrideUsage::Used;
        }
    }
    Ok(())
}

fn scan_guest_address_lookup(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    buffer: ResourceRef,
) -> Result<(), ShaderError> {
    usage.uses_global_memory = true;
    usage.feature_needs |=
        LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS | LoweringFeatureFlags::INT64;
    match buffer {
        ResourceRef::Binding(_) => usage.buffer_stride_table = BufferStrideUsage::Used,
        ResourceRef::Heap { index, .. } => require_int32_heap_index(ctx, index)?,
    }
    Ok(())
}

pub(crate) fn scan_buffer_op(
    ctx: &ScanCtx<'_>,
    usage: &mut ModuleUsage,
    op: &IrOp,
) -> Result<bool, ShaderError> {
    match *op {
        IrOp::BufferLoad { buffer, .. } => {
            scan_buffer_access(ctx, usage, buffer, BufferAccessMode::ReadOnly)?;
        }
        IrOp::BufferByteLength { buffer } => {
            scan_buffer_access(ctx, usage, buffer, BufferAccessMode::ReadOnly)?;
            if let ResourceRef::Binding(binding_index) = buffer {
                usage.byte_length_buffers.extend([binding_index]);
            }
        }
        IrOp::BufferStride { buffer, .. } => scan_element_lookup(ctx, usage, buffer)?,
        IrOp::BufferGuestAddress { buffer } => scan_guest_address_lookup(ctx, usage, buffer)?,
        IrOp::BufferFormatLoad { buffer, access, .. } => {
            scan_buffer_access(ctx, usage, buffer, BufferAccessMode::ReadOnly)?;
            scan_element_lookup(ctx, usage, buffer)?;
            usage
                .buffer_format_fns
                .extend([BufferFormatFn::Decode(access)]);
        }
        IrOp::BufferFormatStore { buffer, access, .. } => {
            scan_buffer_access(ctx, usage, buffer, BufferAccessMode::ReadWrite)?;
            scan_element_lookup(ctx, usage, buffer)?;
            usage.buffer_format_fns.extend([
                BufferFormatFn::Encode(access),
                BufferFormatFn::WordMasks(access),
            ]);
        }
        IrOp::BufferStore { buffer, .. }
        | IrOp::BufferMaskedStore { buffer, .. }
        | IrOp::BufferAtomic { buffer, .. }
        | IrOp::BufferAtomicCompareExchange { buffer, .. } => {
            scan_buffer_access(ctx, usage, buffer, BufferAccessMode::ReadWrite)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}
