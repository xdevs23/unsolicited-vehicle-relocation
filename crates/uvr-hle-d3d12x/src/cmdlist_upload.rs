// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_guest_mem::arg_u32_at;
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeContext, ComInvokeOutcome,
};

use crate::abi::{
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS, align_up_u64,
};
use crate::object_com::com_ok;
use crate::state::{CommandListUploadArena, D3D12XInner};

const MIN_UPLOAD_ALIGN: u64 = 16;
const UPLOAD_ARENA_HEADROOM: u64 = 4 * 1024 * 1024;

fn suballocate_from_arena(
    arena: &mut CommandListUploadArena,
    size: u64,
    align: u64,
) -> Option<u64> {
    let base = arena.base.get();
    let arena_end = base.checked_add(arena.size)?;
    let cur_addr = base.checked_add(arena.cursor)?;
    let aligned_addr = align_up_u64(cur_addr, align)?;
    let aligned_end = aligned_addr.checked_add(size)?;
    if aligned_end > arena_end {
        return None;
    }
    arena.cursor = aligned_end - base;
    Some(aligned_addr)
}

fn compute_arena_alloc_size(size: u64, align: u64) -> Option<u64> {
    let with_pad = size.checked_add(align.saturating_sub(1))?;
    let with_headroom = with_pad.checked_add(UPLOAD_ARENA_HEADROOM)?;
    align_up_u64(with_headroom, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)
}

pub(crate) fn cmd_allocate_upload(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
    ctx: ComInvokeContext,
) -> ComInvokeOutcome {
    let size = u64::from(arg_u32_at(args, 0).unwrap_or(0));
    let raw_align = arg_u32_at(args, 1).unwrap_or(0);
    if size == 0 || (raw_align != 0 && !raw_align.is_power_of_two()) {
        return ComInvokeOutcome::Completed(com_ok(0));
    }
    let align = u64::from(raw_align).max(MIN_UPLOAD_ALIGN);
    if !ctx.has_host_allocator {
        return ComInvokeOutcome::Completed(com_ok(0));
    }

    let Ok(mut tables) = inner.lock_tables() else {
        return ComInvokeOutcome::Completed(com_ok(0));
    };
    let Some(cmd) = tables.command_lists.get_mut(&handle) else {
        return ComInvokeOutcome::Completed(com_ok(0));
    };
    if cmd.closed {
        return ComInvokeOutcome::Completed(com_ok(0));
    }

    if let Some(arena) = cmd.upload_arena.as_mut() {
        if ctx.host_alloc_result.is_some() {
            return ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let ptr = suballocate_from_arena(arena, size, align).unwrap_or(0);
        return ComInvokeOutcome::Completed(com_ok(ptr));
    }

    let Some(alloc_size) = compute_arena_alloc_size(size, align) else {
        return ComInvokeOutcome::Completed(com_ok(0));
    };
    let Some(raw_base) = ctx.host_alloc_result else {
        return ComInvokeOutcome::Callback(ComCallbackRequest::AllocateGuestMemory {
            size: alloc_size,
            attributes: XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
        });
    };
    let Some(base) = NonZeroU64::new(raw_base) else {
        return ComInvokeOutcome::Completed(com_ok(0));
    };
    let mut arena = CommandListUploadArena {
        base,
        size: alloc_size,
        cursor: 0,
        attributes: XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
    };
    let ptr = suballocate_from_arena(&mut arena, size, align).unwrap_or(0);
    cmd.upload_arena = Some(arena);
    ComInvokeOutcome::Completed(com_ok(ptr))
}
