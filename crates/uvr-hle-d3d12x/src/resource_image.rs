// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxError, GpuFeatureFlags, GraphicsDevice,
    ImageDesc, ImageDimension, ImageHandle, ImageUsageFlags, MemoryRole, PixelFormat,
};

use crate::abi::{
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12HeapProperties, D3D12ResourceDesc, effective_mip_levels,
};
use crate::depth_color_alias::{AliasAspect, classify_alias_resource};
use crate::pso_enums::decode_dxgi_format;
use crate::state::{DeviceState, ObjectTables, ResourceBackingFlags, evict_map_key};
use crate::state_services::D3D12XServices;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageCommitOutcome {
    Done { discard: Option<ImageHandle> },
    Retry { discard: ImageHandle },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MaterializeStep {
    Done,
    Retry,
}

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

impl BackingCreateOutcome<(ImageHandle, ImageUsageFlags)> {
    pub(crate) fn into_created_image(self) -> Option<ImageHandle> {
        self.into_created().map(|(image, _)| image)
    }
}

pub(crate) const fn is_permanent_backing_error(err: &GfxError) -> bool {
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ImageUsageHints {
    pub rtv: bool,
    pub dsv: bool,
    pub uav: bool,
}

impl ImageUsageHints {
    #[must_use]
    pub(crate) const fn from_resource(
        desc: &D3D12ResourceDesc,
        flags: ResourceBackingFlags,
    ) -> Self {
        Self {
            rtv: flags.used_as_rtv() || (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0,
            dsv: flags.used_as_dsv() || (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0,
            uav: (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
        }
    }

    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self {
            rtv: self.rtv || other.rtv,
            dsv: self.dsv || other.dsv,
            uav: self.uav || other.uav,
        }
    }
}

const fn is_depth_pixel_format(format: PixelFormat) -> bool {
    format.is_depth_stencil()
}

const fn is_srgb_format(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Rgba8UnormSrgb
            | PixelFormat::Bgra8UnormSrgb
            | PixelFormat::Bc1UnormSrgb
            | PixelFormat::Bc2UnormSrgb
            | PixelFormat::Bc3UnormSrgb
            | PixelFormat::Bc7UnormSrgb
    )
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

pub(crate) const fn decode_resource_format(
    desc: &D3D12ResourceDesc,
    used_as_dsv: bool,
) -> PixelFormat {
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
pub(crate) fn images_share_texel_grid(a: &D3D12ResourceDesc, b: &D3D12ResourceDesc) -> bool {
    a.dimension == b.dimension
        && a.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && (a.width, a.height, a.depth_or_array_size) == (b.width, b.height, b.depth_or_array_size)
        && a.sample_desc.count.max(1) == b.sample_desc.count.max(1)
        && effective_mip_levels(a) == effective_mip_levels(b)
}

#[must_use]
pub(crate) fn images_can_alias_with_dsv(
    a: &D3D12ResourceDesc,
    a_dsv: bool,
    b: &D3D12ResourceDesc,
    b_dsv: bool,
) -> bool {
    if !images_share_texel_grid(a, b) {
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
pub(crate) const fn map_memory_role(heap_props: &D3D12HeapProperties) -> MemoryRole {
    match heap_props.heap_type {
        D3D12_HEAP_TYPE_UPLOAD => MemoryRole::Upload,
        D3D12_HEAP_TYPE_READBACK => MemoryRole::Readback,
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
        .devices
        .get(&device_handle)
        .and_then(|dev| dev.resources_by_gpu_va.get(&gpu_va))
        .and_then(|handles| {
            handles
                .iter()
                .filter_map(|&res_h| {
                    let r = tables.resources.get(&res_h)?;
                    (res_h != exclude_handle
                        && r.device_handle == device_handle
                        && r.is_placed
                        && r.gpu_va == gpu_va
                        && r.byte_size == byte_size
                        && r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                        && map_memory_role(&r.heap_props) == role)
                        .then_some((res_h, r.gpu_buffer?))
                })
                .min_by_key(|&(res_h, _)| res_h)
                .map(|(_, buf)| buf)
        })?;
    let dev = tables.devices.get_mut(&device_handle)?;
    let count = dev.buffer_refcounts.entry(existing).or_insert(1);
    *count = count.saturating_add(1);
    Some(existing)
}

#[must_use]
pub(crate) fn find_compatible_materialized_image(
    tables: &ObjectTables,
    device_handle: u64,
    exclude_handle: u64,
    gpu_va: u64,
    desc: &D3D12ResourceDesc,
    used_as_dsv: bool,
) -> Option<(ImageHandle, ImageUsageFlags)> {
    let handles = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| dev.resources_by_gpu_va.get(&gpu_va))?;
    handles
        .iter()
        .filter_map(|&res_h| {
            let r = tables.resources.get(&res_h)?;
            (res_h != exclude_handle
                && r.device_handle == device_handle
                && r.gpu_va == gpu_va
                && images_can_alias_with_dsv(
                    &r.desc,
                    r.backing_flags.used_as_dsv(),
                    desc,
                    used_as_dsv,
                ))
            .then_some((res_h, r.gpu_image?, r.gpu_image_usage))
        })
        .min_by_key(|&(res_h, _, _)| res_h)
        .map(|(_, img, usage)| (img, usage))
}

#[must_use]
pub(crate) fn retain_image_ref(
    tables: &mut ObjectTables,
    device_handle: u64,
    img: ImageHandle,
) -> Option<ImageHandle> {
    let dev = tables.devices.get_mut(&device_handle)?;
    let count = dev.image_refcounts.entry(img).or_insert(1);
    *count = count.saturating_add(1);
    Some(img)
}

#[must_use]
pub(crate) fn sibling_image_usage_flags(
    tables: &ObjectTables,
    device_handle: u64,
    exclude_handle: u64,
    gpu_va: u64,
    desc: &D3D12ResourceDesc,
    used_as_dsv: bool,
) -> ImageUsageHints {
    let mut hints = ImageUsageHints::default();
    if gpu_va == 0 {
        return hints;
    }
    let Some(handles) = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| dev.resources_by_gpu_va.get(&gpu_va))
    else {
        return hints;
    };
    for &res_h in handles {
        let Some(r) = tables.resources.get(&res_h) else {
            continue;
        };
        if res_h == exclude_handle
            || r.device_handle != device_handle
            || r.gpu_va != gpu_va
            || !images_can_alias_with_dsv(&r.desc, r.backing_flags.used_as_dsv(), desc, used_as_dsv)
        {
            continue;
        }
        hints = hints.union(ImageUsageHints::from_resource(&r.desc, r.backing_flags));
    }
    hints
}

#[must_use]
pub(crate) fn release_buffer_ref(dev: &mut DeviceState, buf: BufferHandle) -> bool {
    let last = match dev.buffer_refcounts.entry(buf) {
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
    if last {
        drop(dev.buffer_sync.remove(&buf));
        dev.evict_buffer_bda(buf);
    }
    last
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
    if last {
        dev.depth_aliases.remove(img);
        dev.image_tracking.remove_image(img);
        dev.storage_companions.forget_uncleared_stencil_image(img);
        evict_map_key(&mut dev.image_sync, &img);
    }
    last
}

#[must_use]
pub(crate) fn image_desc_from_d3d12(
    desc: &D3D12ResourceDesc,
    hints: ImageUsageHints,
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
    let mut format = decode_resource_format(desc, hints.dsv);
    let sample_count = NonZeroU32::new(desc.sample_desc.count.max(1))?;

    let mut usage =
        ImageUsageFlags::TRANSFER_SRC | ImageUsageFlags::TRANSFER_DST | ImageUsageFlags::SAMPLED;
    let is_depth = is_depth_pixel_format(format);
    if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 || is_depth || hints.dsv {
        usage |= ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    } else if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0
        || hints.rtv
        || matches!(
            classify_alias_resource(desc, hints.dsv),
            Some((AliasAspect::Color, _))
        )
    {
        usage |= ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 || hints.uav {
        usage |= ImageUsageFlags::STORAGE;
        if is_srgb_format(format)
            && let Some(unorm) = format.srgb_unorm_sibling()
        {
            format = unorm;
        }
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

pub(crate) fn buffer_desc_for_backing(
    dev: &dyn GraphicsDevice,
    byte_size: u64,
    heap_props: &D3D12HeapProperties,
) -> Option<BufferDesc> {
    let size_nz = NonZeroU64::new(byte_size)?;
    let mut usage = BufferUsageFlags::TRANSFER_SRC
        | BufferUsageFlags::TRANSFER_DST
        | BufferUsageFlags::UNIFORM
        | BufferUsageFlags::STORAGE
        | BufferUsageFlags::VERTEX
        | BufferUsageFlags::INDEX
        | BufferUsageFlags::INDIRECT;
    if dev
        .capabilities()
        .features
        .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
    {
        usage |= BufferUsageFlags::DEVICE_ADDRESS;
    }
    Some(BufferDesc {
        size: size_nz,
        usage,
        role: map_memory_role(heap_props),
    })
}

pub(crate) fn backing_outcome_from_buffer_result(
    res: Result<BufferHandle, GfxError>,
) -> BackingCreateOutcome<BufferHandle> {
    match res {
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

pub(crate) fn create_backing_gpu_buffer(
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
    byte_size: u64,
    heap_props: &D3D12HeapProperties,
) -> BackingCreateOutcome<BufferHandle> {
    let Some(dev) = gpu_device else {
        return BackingCreateOutcome::TransientFailure;
    };
    let Some(buf_desc) = buffer_desc_for_backing(dev.as_ref(), byte_size, heap_props) else {
        return BackingCreateOutcome::PermanentFailure;
    };
    backing_outcome_from_buffer_result(dev.create_buffer(&buf_desc))
}

pub(crate) fn create_backing_gpu_image(
    services: &D3D12XServices,
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
    desc: &D3D12ResourceDesc,
    hints: ImageUsageHints,
) -> BackingCreateOutcome<(ImageHandle, ImageUsageFlags)> {
    let Some(dev) = gpu_device else {
        return BackingCreateOutcome::TransientFailure;
    };
    let Some(img_desc) = image_desc_from_d3d12(desc, hints) else {
        return BackingCreateOutcome::PermanentFailure;
    };
    match dev.create_image(&img_desc) {
        Ok(handle) => BackingCreateOutcome::Created((handle, img_desc.usage)),
        Err(err) => {
            if services.should_log_image_format_failure(desc.format) {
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
