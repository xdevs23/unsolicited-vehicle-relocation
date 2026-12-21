// SPDX-License-Identifier: MIT

use std::mem::size_of;

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, BufferUsageFlags, DispatchIndirectOp, DrawIndexedIndirectOp, DrawIndirectOp,
    DrawMeshTasksIndirectOp, DrawMeshTasksOp, GfxError, GpuFeatureFlags,
};

use crate::command_record::{RecordState, reject_if_transfer_only};
use crate::error::VulkanError;

const INDIRECT_OFFSET_ALIGN: u64 = 4;
const MAX_MESH_GROUPS_PER_AXIS: u32 = 65_535;
const MAX_MESH_GROUPS_TOTAL: u64 = 1 << 22;
const COUNT_VALUE_BYTES: u64 = size_of::<u32>() as u64;
const DRAW_INDIRECT_CMD_BYTES: u64 = size_of::<vk::DrawIndirectCommand>() as u64;
const DRAW_INDEXED_INDIRECT_CMD_BYTES: u64 = size_of::<vk::DrawIndexedIndirectCommand>() as u64;
const DISPATCH_INDIRECT_CMD_BYTES: u64 = size_of::<vk::DispatchIndirectCommand>() as u64;
const MESH_TASKS_INDIRECT_CMD_BYTES: u64 = size_of::<vk::DrawMeshTasksIndirectCommandEXT>() as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndirectDrawDispatch {
    Single {
        offset: u64,
    },
    Multi {
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    SplitLoop {
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    Counted {
        offset: u64,
        max_draw_count: u32,
        stride: u32,
        count_offset: u64,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct IndirectDrawParams {
    pub buffer_usage: BufferUsageFlags,
    pub buffer_size: u64,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
    pub cmd_size: u64,
    pub count_buffer: Option<(BufferUsageFlags, u64, u64)>,
}

pub(crate) fn plan_indirect_draw(
    params: IndirectDrawParams,
    features: GpuFeatureFlags,
) -> Result<Option<IndirectDrawDispatch>, GfxError> {
    if params.draw_count == 0 {
        return Ok(None);
    }
    if !params.buffer_usage.contains(BufferUsageFlags::INDIRECT) {
        return Err(GfxError::InvalidBufferUsage);
    }
    if !params.offset.is_multiple_of(INDIRECT_OFFSET_ALIGN) {
        return Err(GfxError::InvalidAlignment {
            value: params.offset,
        });
    }
    if params.draw_count > 1 || params.count_buffer.is_some() {
        let stride_u64 = u64::from(params.stride);
        if !stride_u64.is_multiple_of(INDIRECT_OFFSET_ALIGN) {
            return Err(GfxError::InvalidAlignment { value: stride_u64 });
        }
        if stride_u64 < params.cmd_size {
            return Err(GfxError::UploadOutOfBounds {
                offset: params.offset,
                len: params.cmd_size,
                buffer_size: stride_u64,
            });
        }
    }
    let span = u64::from(params.draw_count - 1)
        .checked_mul(u64::from(params.stride))
        .and_then(|s| s.checked_add(params.cmd_size))
        .ok_or(GfxError::UploadOutOfBounds {
            offset: params.offset,
            len: u64::MAX,
            buffer_size: params.buffer_size,
        })?;
    let end = params
        .offset
        .checked_add(span)
        .ok_or(GfxError::UploadOutOfBounds {
            offset: params.offset,
            len: span,
            buffer_size: params.buffer_size,
        })?;
    if end > params.buffer_size {
        return Err(GfxError::UploadOutOfBounds {
            offset: params.offset,
            len: span,
            buffer_size: params.buffer_size,
        });
    }

    if let Some((count_usage, count_size, count_offset)) = params.count_buffer {
        if !features.contains(GpuFeatureFlags::DRAW_INDIRECT_COUNT) {
            return Err(GfxError::UnsupportedFeature {
                missing: GpuFeatureFlags::DRAW_INDIRECT_COUNT,
            });
        }
        if !count_usage.contains(BufferUsageFlags::INDIRECT) {
            return Err(GfxError::InvalidBufferUsage);
        }
        if !count_offset.is_multiple_of(INDIRECT_OFFSET_ALIGN) {
            return Err(GfxError::InvalidAlignment {
                value: count_offset,
            });
        }
        let count_end =
            count_offset
                .checked_add(COUNT_VALUE_BYTES)
                .ok_or(GfxError::UploadOutOfBounds {
                    offset: count_offset,
                    len: COUNT_VALUE_BYTES,
                    buffer_size: count_size,
                })?;
        if count_end > count_size {
            return Err(GfxError::UploadOutOfBounds {
                offset: count_offset,
                len: COUNT_VALUE_BYTES,
                buffer_size: count_size,
            });
        }
        return Ok(Some(IndirectDrawDispatch::Counted {
            offset: params.offset,
            max_draw_count: params.draw_count,
            stride: params.stride,
            count_offset,
        }));
    }

    if params.draw_count == 1 {
        Ok(Some(IndirectDrawDispatch::Single {
            offset: params.offset,
        }))
    } else if features.contains(GpuFeatureFlags::MULTI_DRAW_INDIRECT) {
        Ok(Some(IndirectDrawDispatch::Multi {
            offset: params.offset,
            draw_count: params.draw_count,
            stride: params.stride,
        }))
    } else {
        Ok(Some(IndirectDrawDispatch::SplitLoop {
            offset: params.offset,
            draw_count: params.draw_count,
            stride: params.stride,
        }))
    }
}

pub(crate) fn validate_dispatch_indirect(
    buffer_usage: BufferUsageFlags,
    buffer_size: u64,
    offset: u64,
) -> Result<(), GfxError> {
    plan_indirect_draw(
        IndirectDrawParams {
            buffer_usage,
            buffer_size,
            offset,
            draw_count: 1,
            stride: 0,
            cmd_size: DISPATCH_INDIRECT_CMD_BYTES,
            count_buffer: None,
        },
        GpuFeatureFlags::empty(),
    )
    .map(|_| ())
}

enum PreparedDispatch {
    Single(u64),
    Multi(u64, u32, u32),
    SplitLoop(u64, u32, u32),
    Counted {
        offset: u64,
        count_vk: vk::Buffer,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    },
}

struct PreparedIndirectDraw {
    arg_vk: vk::Buffer,
    arg_size: u64,
    dispatch: PreparedDispatch,
}

fn prepare_indirect_draw(
    rec: &mut RecordState<'_>,
    buffer: BufferHandle,
    offset: u64,
    draw_count: u32,
    stride: u32,
    cmd_size: u64,
    count_buffer: Option<(BufferHandle, u64)>,
) -> Result<Option<PreparedIndirectDraw>, VulkanError> {
    let arg_rec = rec.buffers.get(buffer)?;
    let (arg_vk, arg_usage, arg_size, arg_tickets) =
        (arg_rec.buffer, arg_rec.usage, arg_rec.size, arg_rec.tickets);
    let count_info = match count_buffer {
        Some((cbuf, coff)) => {
            let crec = rec.buffers.get(cbuf)?;
            Some((cbuf, crec.buffer, crec.usage, crec.size, crec.tickets, coff))
        }
        None => None,
    };
    let Some(plan) = plan_indirect_draw(
        IndirectDrawParams {
            buffer_usage: arg_usage,
            buffer_size: arg_size,
            offset,
            draw_count,
            stride,
            cmd_size,
            count_buffer: count_info.map(|(_, _, usage, size, _, coff)| (usage, size, coff)),
        },
        rec.capabilities.features,
    )?
    else {
        return Ok(None);
    };
    rec.note_tickets(arg_tickets)?;
    rec.touched_buffers.push(buffer);
    let dispatch = match plan {
        IndirectDrawDispatch::Single { offset } => PreparedDispatch::Single(offset),
        IndirectDrawDispatch::Multi {
            offset,
            draw_count,
            stride,
        } => PreparedDispatch::Multi(offset, draw_count, stride),
        IndirectDrawDispatch::SplitLoop {
            offset,
            draw_count,
            stride,
        } => PreparedDispatch::SplitLoop(offset, draw_count, stride),
        IndirectDrawDispatch::Counted {
            offset,
            max_draw_count,
            stride,
            count_offset,
        } => {
            let Some((cbuf, count_vk, _, _, ctickets, _)) = count_info else {
                return Ok(None);
            };
            rec.note_tickets(ctickets)?;
            rec.touched_buffers.push(cbuf);
            PreparedDispatch::Counted {
                offset,
                count_vk,
                count_offset,
                max_draw_count,
                stride,
            }
        }
    };
    Ok(Some(PreparedIndirectDraw {
        arg_vk,
        arg_size,
        dispatch,
    }))
}

fn checked_slot_offset(
    base: u64,
    index: u32,
    stride: u32,
    buffer_size: u64,
) -> Result<u64, GfxError> {
    u64::from(index)
        .checked_mul(u64::from(stride))
        .and_then(|delta| base.checked_add(delta))
        .ok_or(GfxError::UploadOutOfBounds {
            offset: base,
            len: u64::from(stride),
            buffer_size,
        })
}

fn emit_indirect_draw(
    prepared: &PreparedIndirectDraw,
    mut emit_direct: impl FnMut(vk::Buffer, u64, u32, u32),
    mut emit_counted: impl FnMut(vk::Buffer, u64, vk::Buffer, u64, u32, u32),
) -> Result<(), VulkanError> {
    match prepared.dispatch {
        PreparedDispatch::Single(offset) => emit_direct(prepared.arg_vk, offset, 1, 0),
        PreparedDispatch::Multi(offset, draw_count, stride) => {
            emit_direct(prepared.arg_vk, offset, draw_count, stride);
        }
        PreparedDispatch::SplitLoop(offset, draw_count, stride) => {
            for idx in 0..draw_count {
                let slot_off = checked_slot_offset(offset, idx, stride, prepared.arg_size)?;
                emit_direct(prepared.arg_vk, slot_off, 1, 0);
            }
        }
        PreparedDispatch::Counted {
            offset,
            count_vk,
            count_offset,
            max_draw_count,
            stride,
        } => emit_counted(
            prepared.arg_vk,
            offset,
            count_vk,
            count_offset,
            max_draw_count,
            stride,
        ),
    }
    Ok(())
}

pub fn record_draw_indirect(
    rec: &mut RecordState<'_>,
    op: DrawIndirectOp,
) -> Result<(), VulkanError> {
    reject_if_transfer_only(rec.transfer_only)?;
    let Some(prepared) = prepare_indirect_draw(
        rec,
        op.buffer,
        op.offset,
        op.draw_count,
        op.stride,
        DRAW_INDIRECT_CMD_BYTES,
        op.count_buffer,
    )?
    else {
        return Ok(());
    };
    let (device, cmd_buf) = (rec.device, rec.cmd_buf);
    emit_indirect_draw(
        &prepared,
        |buf, off, count, stride| {
            // SAFETY: `cmd_buf` is recording, `buf` is a live `INDIRECT_BUFFER`, and `off`/`count`/`stride` were validated against device features and buffer bounds.
            unsafe { device.cmd_draw_indirect(cmd_buf, buf, off, count, stride) };
        },
        |buf, off, cbuf, coff, max_count, stride| {
            // SAFETY: `cmd_buf` is recording, `drawIndirectCount` is enabled, and both indirect buffers with offsets and stride were validated.
            unsafe {
                device.cmd_draw_indirect_count(cmd_buf, buf, off, cbuf, coff, max_count, stride);
            }
        },
    )
}

pub fn record_draw_indexed_indirect(
    rec: &mut RecordState<'_>,
    op: DrawIndexedIndirectOp,
) -> Result<(), VulkanError> {
    reject_if_transfer_only(rec.transfer_only)?;
    let Some(prepared) = prepare_indirect_draw(
        rec,
        op.buffer,
        op.offset,
        op.draw_count,
        op.stride,
        DRAW_INDEXED_INDIRECT_CMD_BYTES,
        op.count_buffer,
    )?
    else {
        return Ok(());
    };
    let (device, cmd_buf) = (rec.device, rec.cmd_buf);
    emit_indirect_draw(
        &prepared,
        |buf, off, count, stride| {
            // SAFETY: `cmd_buf` is recording, `buf` is a live `INDIRECT_BUFFER`, and `off`/`count`/`stride` were validated against device features and buffer bounds.
            unsafe { device.cmd_draw_indexed_indirect(cmd_buf, buf, off, count, stride) };
        },
        |buf, off, cbuf, coff, max_count, stride| {
            // SAFETY: `cmd_buf` is recording, `drawIndirectCount` is enabled, and both indirect buffers with offsets and stride were validated.
            unsafe {
                device.cmd_draw_indexed_indirect_count(
                    cmd_buf, buf, off, cbuf, coff, max_count, stride,
                );
            }
        },
    )
}

pub fn record_dispatch_indirect(
    rec: &mut RecordState<'_>,
    op: DispatchIndirectOp,
) -> Result<(), VulkanError> {
    reject_if_transfer_only(rec.transfer_only)?;
    let arg_rec = rec.buffers.get(op.buffer)?;
    let (arg_vk, arg_usage, arg_size, arg_tickets) =
        (arg_rec.buffer, arg_rec.usage, arg_rec.size, arg_rec.tickets);
    validate_dispatch_indirect(arg_usage, arg_size, op.offset)?;
    rec.close_render_pass();
    rec.note_tickets(arg_tickets)?;
    rec.touched_buffers.push(op.buffer);
    // SAFETY: `rec.cmd_buf` is recording outside any render pass, `arg_vk` is a live `INDIRECT_BUFFER`, and `op.offset` was validated.
    unsafe {
        rec.device
            .cmd_dispatch_indirect(rec.cmd_buf, arg_vk, op.offset);
    }
    Ok(())
}

pub fn record_draw_mesh_tasks(
    rec: &mut RecordState<'_>,
    op: DrawMeshTasksOp,
) -> Result<(), VulkanError> {
    reject_if_transfer_only(rec.transfer_only)?;
    let Some(mesh) = rec.mesh_shader else {
        return Err(VulkanError::from(GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::MESH_SHADERS,
        }));
    };
    let total_groups = u64::from(op.group_x)
        .saturating_mul(u64::from(op.group_y))
        .saturating_mul(u64::from(op.group_z));
    if total_groups == 0
        || op.group_x > MAX_MESH_GROUPS_PER_AXIS
        || op.group_y > MAX_MESH_GROUPS_PER_AXIS
        || op.group_z > MAX_MESH_GROUPS_PER_AXIS
        || total_groups > MAX_MESH_GROUPS_TOTAL
    {
        return Ok(());
    }
    // SAFETY: `rec.cmd_buf` is recording, `VK_EXT_mesh_shader` was enabled, and group counts are within D3D12/Vulkan limits.
    unsafe {
        mesh.cmd_draw_mesh_tasks(rec.cmd_buf, op.group_x, op.group_y, op.group_z);
    }
    Ok(())
}

pub fn record_draw_mesh_tasks_indirect(
    rec: &mut RecordState<'_>,
    op: DrawMeshTasksIndirectOp,
) -> Result<(), VulkanError> {
    reject_if_transfer_only(rec.transfer_only)?;
    let Some(mesh) = rec.mesh_shader else {
        return Err(VulkanError::from(GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::MESH_SHADERS,
        }));
    };
    let Some(prepared) = prepare_indirect_draw(
        rec,
        op.buffer,
        op.offset,
        op.draw_count,
        op.stride,
        MESH_TASKS_INDIRECT_CMD_BYTES,
        op.count_buffer,
    )?
    else {
        return Ok(());
    };
    let cmd_buf = rec.cmd_buf;
    emit_indirect_draw(
        &prepared,
        |buf, off, count, stride| {
            // SAFETY: `cmd_buf` is recording, `VK_EXT_mesh_shader` is enabled, and `buf`/`off`/`count`/`stride` were validated.
            unsafe { mesh.cmd_draw_mesh_tasks_indirect(cmd_buf, buf, off, count, stride) };
        },
        |buf, off, cbuf, coff, max_count, stride| {
            // SAFETY: `cmd_buf` is recording, `VK_EXT_mesh_shader` and `drawIndirectCount` are enabled, and both indirect buffers with offsets and stride were validated.
            unsafe {
                mesh.cmd_draw_mesh_tasks_indirect_count(
                    cmd_buf, buf, off, cbuf, coff, max_count, stride,
                );
            }
        },
    )
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "command_indirect_tests.rs"]
mod tests;
