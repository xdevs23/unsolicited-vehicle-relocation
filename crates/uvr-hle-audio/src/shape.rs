// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::mem::{align_of, offset_of, size_of};

use uvr_guest_mem::{read_aligned, write_aligned};
use uvr_runtime_core::{ApiStatus, ComCallOutcome};

use crate::acphal::AcpHalInner;
use crate::apu_mmap::MappedApuRegion;
use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_PENDING, HRESULT_S_OK,
};

pub(crate) const SHAPE_CONTEXT_STRIDE_BYTES: u64 = 64;
const SHAPE_KIND_COUNT: usize = 6;
const ACP_HAL_COMMAND_QUEUE_CAPACITY: u32 = 4096;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct ShapeContextsAbi {
    pub(crate) counts: [u32; SHAPE_KIND_COUNT],
    pub(crate) virtual_ptrs: [u64; SHAPE_KIND_COUNT],
    pub(crate) apu_addrs: [u32; SHAPE_KIND_COUNT],
}

const _: () = {
    assert!(size_of::<ShapeContextsAbi>() == 96);
    assert!(align_of::<ShapeContextsAbi>() == 8);
    assert!(offset_of!(ShapeContextsAbi, counts) == 0x00);
    assert!(offset_of!(ShapeContextsAbi, virtual_ptrs) == 0x18);
    assert!(offset_of!(ShapeContextsAbi, apu_addrs) == 0x48);
};

pub(crate) fn allocate_shape_context_block(
    desc_ptr: u64,
    apu_base: u32,
) -> Result<(Option<MappedApuRegion>, u32), AudioError> {
    // SAFETY: Caller passes a writable `SHAPE_CONTEXTS *` struct per `AcpHalAllocateShapeContexts` ABI.
    let mut desc = unsafe { read_aligned::<ShapeContextsAbi>(desc_ptr) }?;
    let mut total_bytes = 0u64;
    for &count in &desc.counts {
        let block = u64::from(count)
            .checked_mul(SHAPE_CONTEXT_STRIDE_BYTES)
            .ok_or(AudioError::Overflow)?;
        total_bytes = total_bytes.checked_add(block).ok_or(AudioError::Overflow)?;
    }

    desc.virtual_ptrs = [0; SHAPE_KIND_COUNT];
    desc.apu_addrs = [0; SHAPE_KIND_COUNT];

    if total_bytes == 0 {
        // SAFETY: Validated writable `SHAPE_CONTEXTS *` above.
        unsafe { write_aligned::<ShapeContextsAbi>(desc_ptr, desc) }?;
        return Ok((None, apu_base));
    }

    let region = MappedApuRegion::allocate(total_bytes)?;
    let region_size_u32 = u32::try_from(region.size()).map_err(|_| AudioError::Overflow)?;
    let next_apu_base = apu_base
        .checked_add(region_size_u32)
        .ok_or(AudioError::OutOfMemory)?;

    let mut offset = 0u64;
    for idx in 0..SHAPE_KIND_COUNT {
        let count = desc.counts[idx];
        if count == 0 {
            continue;
        }
        let va = region
            .base()
            .checked_add(offset)
            .ok_or(AudioError::Overflow)?;
        let offset_u32 = u32::try_from(offset).map_err(|_| AudioError::Overflow)?;
        let apu = apu_base
            .checked_add(offset_u32)
            .ok_or(AudioError::Overflow)?;
        desc.virtual_ptrs[idx] = va;
        desc.apu_addrs[idx] = apu;
        let block = u64::from(count)
            .checked_mul(SHAPE_CONTEXT_STRIDE_BYTES)
            .ok_or(AudioError::Overflow)?;
        offset = offset.checked_add(block).ok_or(AudioError::Overflow)?;
    }

    // SAFETY: Validated writable `SHAPE_CONTEXTS *` above.
    unsafe { write_aligned::<ShapeContextsAbi>(desc_ptr, desc) }?;
    Ok((Some(region), next_apu_base))
}

pub(crate) fn release_shape_context_block(
    contexts_ptr: u64,
    shape_regions: &mut BTreeMap<u64, MappedApuRegion>,
) -> Result<(), AudioError> {
    // SAFETY: Caller passes a writable `SHAPE_CONTEXTS *` struct per `AcpHalReleaseShapeContexts` ABI.
    let mut desc = unsafe { read_aligned::<ShapeContextsAbi>(contexts_ptr) }?;
    let has_nonzero_va = desc.virtual_ptrs.iter().any(|&va| va != 0);
    let matched_base = desc
        .virtual_ptrs
        .iter()
        .copied()
        .filter(|&va| va != 0)
        .find_map(|va| {
            if shape_regions.contains_key(&va) {
                Some(va)
            } else {
                shape_regions
                    .iter()
                    .find(|(_, region)| region.contains_range(va, 1))
                    .map(|(&base, _)| base)
            }
        });
    if has_nonzero_va && matched_base.is_none() {
        return Err(AudioError::InvalidHandle);
    }
    desc.virtual_ptrs = [0; SHAPE_KIND_COUNT];
    desc.apu_addrs = [0; SHAPE_KIND_COUNT];
    // SAFETY: Validated writable `SHAPE_CONTEXTS *` above.
    unsafe { write_aligned::<ShapeContextsAbi>(contexts_ptr, desc) }?;
    if let Some(base) = matched_base
        && let Some(removed) = shape_regions.remove(&base)
    {
        drop(removed);
    }
    Ok(())
}

const fn acp_com_hresult(return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

pub(crate) fn dispatch_acphal_com(
    inner: &AcpHalInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let valid_handle = inner
        .lock_state()
        .is_ok_and(|state| state.hal_handles.contains(&handle));
    if !valid_handle {
        return acp_com_hresult(HRESULT_E_INVALIDARG);
    }
    match slot {
        0..=2 | 7..=10 => acp_com_hresult(HRESULT_S_OK),
        3 => acp_com_hresult(HRESULT_E_PENDING),
        4..=6 => {
            if let Some(&out_ptr) = args.first()
                && out_ptr != 0
            {
                let value = if slot == 6 {
                    ACP_HAL_COMMAND_QUEUE_CAPACITY
                } else {
                    0u32
                };
                // SAFETY: Caller passes a writable `UINT32 *` out pointer for `IAcpHal` query methods.
                if unsafe { write_aligned::<u32>(out_ptr, value) }.is_err() {
                    return acp_com_hresult(HRESULT_E_INVALIDARG);
                }
            }
            acp_com_hresult(HRESULT_S_OK)
        }
        _ => acp_com_hresult(HRESULT_E_NOTIMPL),
    }
}
