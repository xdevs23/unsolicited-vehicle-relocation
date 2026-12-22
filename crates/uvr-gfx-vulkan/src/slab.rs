// SPDX-License-Identifier: MIT

use std::ptr::{self, NonNull};

use ash::vk;
use uvr_gfx_core::{GfxError, GfxOperation, MemoryPropertyFlags, MemoryTypeInfo};

use crate::error::VulkanError;
use crate::memory_select::{PoolKey, align_down, align_up};
use crate::tlsf::{TlsfAllocation, TlsfRegion};

#[derive(Debug)]
pub struct MappedPtr(NonNull<u8>);

// SAFETY: Vulkan mapped device memory spans process-wide virtual addresses valid until `vkUnmapMemory`; callers synchronize disjoint sub-allocation writes via allocator or staging locks.
unsafe impl Send for MappedPtr {}

// SAFETY: Disjoint sub-allocations within a persistently mapped slab never alias, and concurrent writers are serialized by owning handles or locks.
unsafe impl Sync for MappedPtr {}

impl MappedPtr {
    #[must_use]
    pub const fn as_ptr(&self) -> *mut u8 {
        self.0.as_ptr()
    }

    /// # Safety
    /// `offset` must stay within the persistently mapped allocation backed by `self`, and the caller must guarantee no aliasing writes to overlapping ranges.
    pub unsafe fn sub_ptr(&self, offset: usize) -> Option<Self> {
        // SAFETY: Caller guarantees `offset` lies within the mapped allocation bounds.
        let ptr = unsafe { self.0.as_ptr().add(offset) };
        NonNull::new(ptr).map(Self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DedicatedRequirement {
    pub required: bool,
    pub preferred: bool,
}

#[derive(Clone, Copy)]
pub enum DedicatedResource {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

pub fn allocate_vk_memory(
    device: &ash::Device,
    size: u64,
    memory_type: MemoryTypeInfo,
    device_address: bool,
    map_host_visible: bool,
    dedicated: Option<DedicatedResource>,
) -> Result<(vk::DeviceMemory, Option<MappedPtr>), VulkanError> {
    let mut flags_info =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default();
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(memory_type.type_index);

    if device_address {
        alloc_info = alloc_info.push_next(&mut flags_info);
    }
    if let Some(res) = dedicated {
        match res {
            DedicatedResource::Buffer(buffer) => {
                dedicated_info = dedicated_info.buffer(buffer);
            }
            DedicatedResource::Image(image) => {
                dedicated_info = dedicated_info.image(image);
            }
        }
        alloc_info = alloc_info.push_next(&mut dedicated_info);
    }

    // SAFETY: `device` is live, `memory_type.type_index` was chosen from its physical device properties, and chained `pNext` structs outlive `allocate_memory`.
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::AllocateMemory, err))?;

    if !map_host_visible
        || !memory_type
            .properties
            .contains(MemoryPropertyFlags::HOST_VISIBLE)
    {
        return Ok((memory, None));
    }

    // SAFETY: `memory` was just allocated on a `HOST_VISIBLE` memory type and is not yet mapped.
    let raw_ptr =
        unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            .map_err(|err| {
                // SAFETY: `memory` was allocated above and mapping failed before any handle escaped.
                unsafe { device.free_memory(memory, None) };
                VulkanError::driver(GfxOperation::MapMemory, err)
            })?;

    let Some(non_null) = NonNull::new(raw_ptr.cast::<u8>()) else {
        // SAFETY: `memory` was mapped above and must be unmapped and freed on null pointer error.
        unsafe {
            device.unmap_memory(memory);
            device.free_memory(memory, None);
        }
        return Err(VulkanError::from(GfxError::BufferNotHostMapped));
    };

    Ok((memory, Some(MappedPtr(non_null))))
}

pub struct MemorySlab {
    pub id: u64,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub memory_type: MemoryTypeInfo,
    pub mapped: Option<MappedPtr>,
    pub tlsf: TlsfRegion,
}

impl MemorySlab {
    pub fn new(
        device: &ash::Device,
        id: u64,
        size: u64,
        memory_type: MemoryTypeInfo,
        device_address: bool,
        map_host_visible: bool,
    ) -> Result<Self, VulkanError> {
        let (memory, mapped) = allocate_vk_memory(
            device,
            size,
            memory_type,
            device_address,
            map_host_visible,
            None,
        )?;
        Ok(Self {
            id,
            memory,
            size,
            memory_type,
            mapped,
            tlsf: TlsfRegion::new(size),
        })
    }

    pub fn allocate(
        &mut self,
        pool_key: PoolKey,
        size: u64,
        align: u64,
    ) -> Option<MemoryAllocation> {
        let tlsf = self.tlsf.allocate(size, align)?;
        let mapped = match self.mapped.as_ref() {
            Some(base) => {
                let Some(offset_usize) = usize::try_from(tlsf.offset()).ok() else {
                    if self.tlsf.free(tlsf).is_err() {
                        return None;
                    }
                    return None;
                };
                // SAFETY: `tlsf.offset() + tlsf.size() <= self.size`, the full slab `[0, self.size)` is mapped at `base`, and TLSF issues disjoint ranges.
                let Some(sub) = (unsafe { base.sub_ptr(offset_usize) }) else {
                    if self.tlsf.free(tlsf).is_err() {
                        return None;
                    }
                    return None;
                };
                Some(sub)
            }
            None => None,
        };
        let offset = tlsf.offset();
        let alloc_size = tlsf.size();
        Some(MemoryAllocation {
            backing: AllocationBacking::Slab {
                pool_key,
                slab_id: self.id,
                tlsf,
            },
            memory: self.memory,
            offset,
            size: alloc_size,
            backing_total_size: self.size,
            memory_type: self.memory_type,
            mapped,
        })
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        if self.mapped.take().is_some() {
            // SAFETY: `self.memory` was persistently mapped once at creation and is being torn down after all sub-allocations were freed.
            unsafe { device.unmap_memory(self.memory) };
        }
        if self.memory != vk::DeviceMemory::null() {
            // SAFETY: `self.memory` is owned by this slab and all bound resources have been destroyed.
            unsafe { device.free_memory(self.memory, None) };
            self.memory = vk::DeviceMemory::null();
        }
    }
}

pub struct DedicatedBlock {
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub memory_type: MemoryTypeInfo,
    pub is_mapped: bool,
}

impl DedicatedBlock {
    pub fn destroy(&mut self, device: &ash::Device) {
        if self.is_mapped {
            // SAFETY: `self.memory` was mapped once at creation and is owned exclusively by this dedicated block.
            unsafe { device.unmap_memory(self.memory) };
            self.is_mapped = false;
        }
        if self.memory != vk::DeviceMemory::null() {
            // SAFETY: `self.memory` is owned exclusively by this dedicated block and its bound resource has been destroyed.
            unsafe { device.free_memory(self.memory, None) };
            self.memory = vk::DeviceMemory::null();
        }
    }
}

pub enum AllocationBacking {
    Slab {
        pool_key: PoolKey,
        slab_id: u64,
        tlsf: TlsfAllocation,
    },
    Dedicated {
        block: DedicatedBlock,
    },
}

pub struct MemoryAllocation {
    pub backing: AllocationBacking,
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub backing_total_size: u64,
    pub memory_type: MemoryTypeInfo,
    pub mapped: Option<MappedPtr>,
}

impl MemoryAllocation {
    pub fn new_dedicated(
        device: &ash::Device,
        size: u64,
        memory_type: MemoryTypeInfo,
        device_address: bool,
        map_host_visible: bool,
        dedicated: Option<DedicatedResource>,
    ) -> Result<Self, VulkanError> {
        let (memory, mapped) = allocate_vk_memory(
            device,
            size,
            memory_type,
            device_address,
            map_host_visible,
            dedicated,
        )?;
        let is_mapped = mapped.is_some();
        Ok(Self {
            backing: AllocationBacking::Dedicated {
                block: DedicatedBlock {
                    memory,
                    size,
                    memory_type,
                    is_mapped,
                },
            },
            memory,
            offset: 0,
            size,
            backing_total_size: size,
            memory_type,
            mapped,
        })
    }

    pub fn write_mapped(&self, relative_offset: u64, data: &[u8]) -> Result<(), VulkanError> {
        if data.is_empty() {
            return Ok(());
        }
        let len_u64 = u64::try_from(data.len()).map_err(|_| {
            VulkanError::from(GfxError::UploadOutOfBounds {
                offset: relative_offset,
                len: u64::MAX,
                buffer_size: self.size,
            })
        })?;
        let end = relative_offset
            .checked_add(len_u64)
            .ok_or(GfxError::UploadOutOfBounds {
                offset: relative_offset,
                len: len_u64,
                buffer_size: self.size,
            })?;
        if end > self.size {
            return Err(VulkanError::from(GfxError::UploadOutOfBounds {
                offset: relative_offset,
                len: len_u64,
                buffer_size: self.size,
            }));
        }

        let Some(base) = self.mapped.as_ref() else {
            return Err(VulkanError::from(GfxError::BufferNotHostMapped));
        };
        let off_usize =
            usize::try_from(relative_offset).map_err(|_| GfxError::UploadOutOfBounds {
                offset: relative_offset,
                len: len_u64,
                buffer_size: self.size,
            })?;

        // SAFETY: `base` points to `self.size` persistently mapped bytes owned by this allocation, `off_usize + data.len() <= self.size`, and `data` cannot overlap Vulkan device memory.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), base.as_ptr().add(off_usize), data.len());
        }
        Ok(())
    }

    pub fn flush_mapped_range(
        &self,
        device: &ash::Device,
        relative_offset: u64,
        len: u64,
        atom_size: u64,
    ) -> Result<(), VulkanError> {
        if len == 0 {
            return Ok(());
        }
        let end = relative_offset
            .checked_add(len)
            .ok_or(GfxError::UploadOutOfBounds {
                offset: relative_offset,
                len,
                buffer_size: self.size,
            })?;
        if end > self.size {
            return Err(VulkanError::from(GfxError::UploadOutOfBounds {
                offset: relative_offset,
                len,
                buffer_size: self.size,
            }));
        }
        if self.mapped.is_none() {
            return Err(VulkanError::from(GfxError::BufferNotHostMapped));
        }
        if !self
            .memory_type
            .properties
            .contains(MemoryPropertyFlags::HOST_COHERENT)
        {
            let abs_start = self.offset.saturating_add(relative_offset);
            let abs_end = abs_start.saturating_add(len);
            let flush_offset = align_down(abs_start, atom_size);
            let flush_size = match align_up(abs_end, atom_size) {
                Some(aligned_end) if aligned_end < self.backing_total_size => {
                    aligned_end.saturating_sub(flush_offset)
                }
                _ => vk::WHOLE_SIZE,
            };
            let range = vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(flush_offset)
                .size(flush_size);
            // SAFETY: `self.memory` is persistently mapped, `flush_offset` is aligned to `non_coherent_atom_size`, and `flush_size` is either atom-aligned or `WHOLE_SIZE`.
            unsafe { device.flush_mapped_memory_ranges(&[range]) }
                .map_err(|err| VulkanError::driver(GfxOperation::FlushMemory, err))?;
        }
        Ok(())
    }

    pub fn write_and_flush(
        &self,
        device: &ash::Device,
        relative_offset: u64,
        data: &[u8],
        atom_size: u64,
    ) -> Result<(), VulkanError> {
        if data.is_empty() {
            return Ok(());
        }
        let len_u64 = u64::try_from(data.len()).map_err(|_| {
            VulkanError::from(GfxError::UploadOutOfBounds {
                offset: relative_offset,
                len: u64::MAX,
                buffer_size: self.size,
            })
        })?;
        self.write_mapped(relative_offset, data)?;
        self.flush_mapped_range(device, relative_offset, len_u64, atom_size)
    }
}
