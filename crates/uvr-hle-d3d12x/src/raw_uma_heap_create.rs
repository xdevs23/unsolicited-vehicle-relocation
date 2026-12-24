// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxError, GpuFeatureFlags, GraphicsDevice,
    MemoryRole,
};

use super::RawUmaHeapSpan;
use crate::error::D3D12XError;

pub(crate) fn destroy_raw_uma_heap_buffer(gpu_device: &dyn GraphicsDevice, buffer: BufferHandle) {
    if let Err(err) = gpu_device.destroy_buffer(buffer) {
        eprintln!("uvr-hle-d3d12x: destroy raw UMA heap buffer failed: {err}");
    }
}

pub(super) fn create_planned_span_buffers(
    gpu_dev: &dyn GraphicsDevice,
    planned: &[(u64, u64, bool)],
) -> Result<(Vec<(RawUmaHeapSpan, bool)>, bool), D3D12XError> {
    if planned.is_empty() {
        return Ok((Vec::new(), false));
    }
    let mut usage = BufferUsageFlags::STORAGE
        | BufferUsageFlags::UNIFORM
        | BufferUsageFlags::VERTEX
        | BufferUsageFlags::INDEX
        | BufferUsageFlags::TRANSFER_SRC
        | BufferUsageFlags::TRANSFER_DST;
    if gpu_dev
        .capabilities()
        .features
        .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
    {
        usage |= BufferUsageFlags::DEVICE_ADDRESS;
    }
    let mut valid_planned = Vec::with_capacity(planned.len());
    let mut descs = Vec::with_capacity(planned.len());
    let mut any_failed = false;
    for &(base_va, byte_size, in_resource_heap) in planned {
        if let Some(size) = NonZeroU64::new(byte_size) {
            valid_planned.push((base_va, byte_size, in_resource_heap));
            descs.push(BufferDesc {
                size,
                usage,
                role: MemoryRole::Dynamic,
            });
        } else {
            any_failed = true;
        }
    }
    if descs.is_empty() {
        return Ok((Vec::new(), any_failed));
    }
    let results = match gpu_dev.create_buffers(&descs) {
        Ok(results) => results,
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: raw UMA heap span batch creation failed ({err})");
            return Ok((Vec::new(), true));
        }
    };
    if results.len() != descs.len() {
        for bh in results.into_iter().flatten() {
            destroy_raw_uma_heap_buffer(gpu_dev, bh);
        }
        return Err(D3D12XError::from(GfxError::AllocatorStateCorrupted));
    }
    let mut created = Vec::with_capacity(results.len());
    for ((base_va, byte_size, in_resource_heap), res) in valid_planned.into_iter().zip(results) {
        match res {
            Ok(buffer) => created.push((
                RawUmaHeapSpan {
                    base_va,
                    byte_size,
                    buffer,
                },
                in_resource_heap,
            )),
            Err(err) => {
                any_failed = true;
                eprintln!(
                    "uvr-hle-d3d12x: raw UMA heap span creation failed for va=0x{base_va:x} size={byte_size} ({err})"
                );
            }
        }
    }
    Ok((created, any_failed))
}
