// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxError, GraphicsDevice, ImageDesc,
    ImageDimension, ImageHandle, ImageUsageFlags, MemoryRole, PixelFormat,
};

use crate::abi::{
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12HeapProperties, D3D12ResourceDesc, effective_mip_levels,
};
use crate::pso_enums::decode_dxgi_format;
use crate::state::{D3D12XInner, DeviceState, ObjectTables, ResourceState};
use crate::uma_image_sync::mark_cpu_dirty_image;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackingCreateOutcome<T> {
    Created(T),
    PermanentFailure,
    TransientFailure,
}

impl<T> BackingCreateOutcome<T> {
    pub(crate) fn into_created(self) -> Option<T> {
        match self {
            Self::Created(val) => Some(val),
            Self::PermanentFailure | Self::TransientFailure => None,
        }
    }
}

const fn is_permanent_backing_error(err: &GfxError) -> bool {
    matches!(
        err,
        GfxError::UnsupportedImageFormat { .. }
            | GfxError::InvalidImageUsage { .. }
            | GfxError::InvalidBufferUsage
            | GfxError::InvalidBufferSize
            | GfxError::BufferSizeLimitExceeded { .. }
            | GfxError::NoCompatibleMemoryType { .. }
    )
}

#[must_use]
pub(crate) fn resource_needs_image_upgrade(res: &ResourceState) -> bool {
    if res.gpu_image.is_none() || res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return false;
    }
    let used_as_rtv = res.backing_flags.used_as_rtv();
    let used_as_dsv = res.backing_flags.used_as_dsv();
    if !used_as_rtv && !used_as_dsv {
        return false;
    }
    image_desc_from_d3d12(&res.desc, used_as_rtv, used_as_dsv)
        .is_some_and(|required| !res.gpu_image_usage.contains(required.usage))
}

pub(crate) fn commit_image_upgrade(
    tables: &mut ObjectTables,
    resource_handle: u64,
    device_handle: u64,
    old_image: ImageHandle,
    required_usage: ImageUsageFlags,
    created: BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>,
) -> Option<ImageHandle> {
    let (new_img, new_usage) = match created {
        BackingCreateOutcome::Created(pair) => pair,
        BackingCreateOutcome::PermanentFailure => {
            if let Some(res) = tables.resources.get_mut(&resource_handle) {
                res.backing_flags.set_backing_failed();
            }
            return None;
        }
        BackingCreateOutcome::TransientFailure => return None,
    };
    let still_needs_upgrade = tables.resources.get(&resource_handle).is_some_and(|res| {
        res.gpu_image == Some(old_image) && !res.gpu_image_usage.contains(required_usage)
    });
    if !still_needs_upgrade {
        return Some(new_img);
    }

    let alias_handles: Vec<u64> = tables
        .resources
        .iter()
        .filter_map(|(&res_h, r)| {
            (r.device_handle == device_handle && r.gpu_image == Some(old_image)).then_some(res_h)
        })
        .collect();
    if alias_handles.is_empty() {
        return Some(new_img);
    }

    let mut need_cpu_dirty = false;
    for &res_h in &alias_handles {
        if let Some(res) = tables.resources.get_mut(&res_h) {
            res.gpu_image = Some(new_img);
            res.gpu_image_usage = new_usage;
            if res.backing_flags.take_pending_cpu_image_dirty() || res.is_uma_backed {
                need_cpu_dirty = true;
            }
        }
    }

    let mut destroy_old = None;
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        if dev
            .image_sync
            .get(&old_image)
            .is_some_and(|s| s.cpu_image_dirty || s.last_uma_image_digest.is_some())
        {
            need_cpu_dirty = true;
        }
        dev.image_refcounts.extend([(new_img, alias_handles.len())]);
        for _ in 0..alias_handles.len() {
            if release_image_ref(dev, old_image) {
                destroy_old = Some(old_image);
            }
        }
    }
    if need_cpu_dirty {
        mark_cpu_dirty_image(tables, device_handle, new_img);
    }
    destroy_old
}

const fn is_depth_pixel_format(format: PixelFormat) -> bool {
    format.is_depth_stencil()
}

const fn matching_typeless_depth_format(raw: u32) -> Option<PixelFormat> {
    match raw {
        19 => Some(PixelFormat::D32FloatS8X24Uint),
        39 => Some(PixelFormat::D32Float),
        44 => Some(PixelFormat::D24UnormS8Uint),
        53 => Some(PixelFormat::D16Unorm),
        _ => None,
    }
}

const fn decode_resource_format(desc: &D3D12ResourceDesc, used_as_dsv: bool) -> PixelFormat {
    if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 || used_as_dsv {
        match matching_typeless_depth_format(desc.format) {
            Some(depth_fmt) => depth_fmt,
            None => decode_dxgi_format(desc.format),
        }
    } else {
        decode_dxgi_format(desc.format)
    }
}

#[must_use]
pub(crate) fn images_can_alias_with_dsv(
    a: &D3D12ResourceDesc,
    a_dsv: bool,
    b: &D3D12ResourceDesc,
    b_dsv: bool,
) -> bool {
    if a.dimension != b.dimension || a.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return false;
    }
    if a.width != b.width || a.height != b.height || a.depth_or_array_size != b.depth_or_array_size
    {
        return false;
    }
    if a.sample_desc.count.max(1) != b.sample_desc.count.max(1)
        || effective_mip_levels(a) != effective_mip_levels(b)
    {
        return false;
    }
    let fmt_a = decode_resource_format(a, a_dsv);
    let fmt_b = decode_resource_format(b, b_dsv);
    if fmt_a == PixelFormat::Unknown || fmt_b == PixelFormat::Unknown {
        return false;
    }
    fmt_a == fmt_b || fmt_a.srgb_unorm_sibling() == Some(fmt_b)
}

#[must_use]
pub(crate) fn map_memory_role(heap_props: &D3D12HeapProperties, is_uma_backed: bool) -> MemoryRole {
    match heap_props.heap_type {
        D3D12_HEAP_TYPE_UPLOAD => MemoryRole::Upload,
        D3D12_HEAP_TYPE_READBACK => MemoryRole::Readback,
        _ if is_uma_backed => MemoryRole::Upload,
        _ => MemoryRole::GpuOnly,
    }
}

pub(crate) fn find_and_retain_aliased_buffer(
    tables: &mut ObjectTables,
    device_handle: u64,
    exclude_handle: u64,
    gpu_va: u64,
    byte_size: u64,
    role: MemoryRole,
) -> Option<BufferHandle> {
    let existing = tables
        .resources
        .iter()
        .filter_map(|(&res_h, r)| {
            (res_h != exclude_handle
                && r.device_handle == device_handle
                && r.is_placed
                && r.gpu_va == gpu_va
                && r.byte_size == byte_size
                && r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                && map_memory_role(&r.heap_props, r.is_uma_backed) == role)
                .then_some((res_h, r.gpu_buffer?))
        })
        .min_by_key(|&(res_h, _)| res_h)
        .map(|(_, buf)| buf)?;
    let dev = tables.devices.get_mut(&device_handle)?;
    let count = dev.buffer_refcounts.entry(existing).or_insert(1);
    *count = count.saturating_add(1);
    Some(existing)
}

pub(crate) fn find_and_retain_aliased_image(
    tables: &mut ObjectTables,
    device_handle: u64,
    exclude_handle: u64,
    gpu_va: u64,
    desc: &D3D12ResourceDesc,
    used_as_dsv: bool,
    required_usage: ImageUsageFlags,
) -> Option<(ImageHandle, ImageUsageFlags)> {
    let (existing, existing_usage) = tables
        .resources
        .iter()
        .filter_map(|(&res_h, r)| {
            (res_h != exclude_handle
                && r.device_handle == device_handle
                && r.is_placed
                && r.gpu_va == gpu_va
                && images_can_alias_with_dsv(
                    &r.desc,
                    r.backing_flags.used_as_dsv(),
                    desc,
                    used_as_dsv,
                )
                && r.gpu_image_usage.contains(required_usage))
            .then_some((res_h, r.gpu_image?, r.gpu_image_usage))
        })
        .min_by_key(|&(res_h, _, _)| res_h)
        .map(|(_, img, usage)| (img, usage))?;
    let dev = tables.devices.get_mut(&device_handle)?;
    let count = dev.image_refcounts.entry(existing).or_insert(1);
    *count = count.saturating_add(1);
    Some((existing, existing_usage))
}

#[must_use]
pub(crate) fn release_buffer_ref(dev: &mut DeviceState, buf: BufferHandle) -> bool {
    match dev.buffer_refcounts.entry(buf) {
        Entry::Occupied(mut entry) => {
            if *entry.get() <= 1 {
                entry.remove() <= 1
            } else {
                *entry.get_mut() -= 1;
                false
            }
        }
        Entry::Vacant(_) => true,
    }
}

#[must_use]
pub(crate) fn release_image_ref(dev: &mut DeviceState, img: ImageHandle) -> bool {
    let last = match dev.image_refcounts.entry(img) {
        Entry::Occupied(mut entry) => {
            if *entry.get() <= 1 {
                entry.remove() <= 1
            } else {
                *entry.get_mut() -= 1;
                false
            }
        }
        Entry::Vacant(_) => true,
    };
    if last && let Entry::Occupied(entry) = dev.image_sync.entry(img) {
        return entry.remove_entry().0 == img;
    }
    last
}

#[must_use]
pub(crate) fn image_desc_from_d3d12(
    desc: &D3D12ResourceDesc,
    used_as_rtv: bool,
    used_as_dsv: bool,
) -> Option<ImageDesc> {
    let dimension = match desc.dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => ImageDimension::Tex1D,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => ImageDimension::Tex2D,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => ImageDimension::Tex3D,
        _ => return None,
    };
    let width = u32::try_from(desc.width).ok().and_then(NonZeroU32::new)?;
    let height = NonZeroU32::new(desc.height.max(1))?;
    let depth_or_layers = NonZeroU32::new(u32::from(desc.depth_or_array_size.max(1)))?;
    let mip_levels = NonZeroU32::new(effective_mip_levels(desc))?;
    let format = decode_resource_format(desc, used_as_dsv);
    let sample_count = NonZeroU32::new(desc.sample_desc.count.max(1))?;

    let mut usage =
        ImageUsageFlags::TRANSFER_SRC | ImageUsageFlags::TRANSFER_DST | ImageUsageFlags::SAMPLED;
    let is_depth = is_depth_pixel_format(format);
    if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 || is_depth || used_as_dsv {
        usage |= ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    } else if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0 || used_as_rtv {
        usage |= ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
        usage |= ImageUsageFlags::STORAGE;
    }

    Some(ImageDesc {
        dimension,
        width,
        height,
        depth_or_layers,
        mip_levels,
        format,
        sample_count,
        usage,
    })
}

pub(crate) fn create_backing_gpu_buffer(
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
    byte_size: u64,
    heap_props: &D3D12HeapProperties,
    is_uma_backed: bool,
) -> BackingCreateOutcome<BufferHandle> {
    let Some(dev) = gpu_device else {
        return BackingCreateOutcome::TransientFailure;
    };
    let Some(size_nz) = NonZeroU64::new(byte_size) else {
        return BackingCreateOutcome::PermanentFailure;
    };
    let buf_desc = BufferDesc {
        size: size_nz,
        usage: BufferUsageFlags::TRANSFER_SRC
            | BufferUsageFlags::TRANSFER_DST
            | BufferUsageFlags::UNIFORM
            | BufferUsageFlags::STORAGE
            | BufferUsageFlags::VERTEX
            | BufferUsageFlags::INDEX
            | BufferUsageFlags::INDIRECT,
        role: map_memory_role(heap_props, is_uma_backed),
    };
    match dev.create_buffer(&buf_desc) {
        Ok(bh) => BackingCreateOutcome::Created(bh),
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: GPU buffer allocation fallback ({err})");
            if is_permanent_backing_error(&err) {
                BackingCreateOutcome::PermanentFailure
            } else {
                BackingCreateOutcome::TransientFailure
            }
        }
    }
}

pub(crate) fn create_backing_gpu_image(
    inner: &D3D12XInner,
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
    desc: &D3D12ResourceDesc,
    used_as_rtv: bool,
    used_as_dsv: bool,
) -> BackingCreateOutcome<(ImageHandle, ImageUsageFlags)> {
    let Some(dev) = gpu_device else {
        return BackingCreateOutcome::TransientFailure;
    };
    let Some(img_desc) = image_desc_from_d3d12(desc, used_as_rtv, used_as_dsv) else {
        return BackingCreateOutcome::PermanentFailure;
    };
    match dev.create_image(&img_desc) {
        Ok(handle) => BackingCreateOutcome::Created((handle, img_desc.usage)),
        Err(err) => {
            if inner.should_log_image_format_failure(desc.format) {
                eprintln!(
                    "uvr-hle-d3d12x: GPU image creation skipped for dxgi_format={} ({err})",
                    desc.format
                );
            }
            if is_permanent_backing_error(&err) {
                BackingCreateOutcome::PermanentFailure
            } else {
                BackingCreateOutcome::TransientFailure
            }
        }
    }
}

pub(crate) fn destroy_backing_gpu(
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
    gpu_buffer: Option<BufferHandle>,
    gpu_image: Option<ImageHandle>,
) {
    let Some(dev) = gpu_device else {
        return;
    };
    if let Some(bh) = gpu_buffer
        && let Err(err) = dev.destroy_buffer(bh)
    {
        eprintln!("uvr-hle-d3d12x: GPU buffer cleanup failed: {err}");
    }
    if let Some(ih) = gpu_image
        && let Err(err) = dev.destroy_image(ih)
    {
        eprintln!("uvr-hle-d3d12x: GPU image cleanup failed: {err}");
    }
}

#[cfg(test)]
#[path = "tests_resource_image.rs"]
mod tests;
