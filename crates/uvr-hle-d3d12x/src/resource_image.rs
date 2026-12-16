// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GraphicsDevice, ImageDesc, ImageDimension,
    ImageHandle, ImageUsageFlags, MemoryRole, PixelFormat,
};

use crate::abi::{
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12HeapProperties, D3D12ResourceDesc, effective_mip_levels,
};
use crate::error::D3D12XError;
use crate::pso_enums::decode_dxgi_format;
use crate::state::{D3D12XInner, DeviceState, ObjectTables};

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

const fn decode_resource_format(desc: &D3D12ResourceDesc) -> PixelFormat {
    if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 {
        match matching_typeless_depth_format(desc.format) {
            Some(depth_fmt) => depth_fmt,
            None => decode_dxgi_format(desc.format),
        }
    } else {
        decode_dxgi_format(desc.format)
    }
}

#[must_use]
pub(crate) fn images_can_alias(a: &D3D12ResourceDesc, b: &D3D12ResourceDesc) -> bool {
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
    let fmt_a = decode_resource_format(a);
    let fmt_b = decode_resource_format(b);
    if fmt_a == PixelFormat::Unknown || fmt_b == PixelFormat::Unknown {
        return false;
    }
    fmt_a == fmt_b || fmt_a.srgb_unorm_sibling() == Some(fmt_b)
}

pub(crate) fn find_and_retain_aliased_image(
    tables: &mut ObjectTables,
    device_handle: u64,
    gpu_va: u64,
    desc: &D3D12ResourceDesc,
) -> Option<ImageHandle> {
    let existing = tables
        .resources
        .iter()
        .filter_map(|(&res_h, r)| {
            (r.device_handle == device_handle
                && r.gpu_va == gpu_va
                && images_can_alias(&r.desc, desc))
            .then_some((res_h, r.gpu_image?))
        })
        .min_by_key(|&(res_h, _)| res_h)
        .map(|(_, img)| img)?;
    let dev = tables.devices.get_mut(&device_handle)?;
    let count = dev.image_refcounts.entry(existing).or_insert(1);
    *count = count.saturating_add(1);
    Some(existing)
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

pub(crate) struct AcquiredBackingGpu {
    pub gpu_device: Option<Arc<dyn GraphicsDevice>>,
    pub aliased_image: Option<ImageHandle>,
    pub gpu_buffer: Option<BufferHandle>,
    pub gpu_image: Option<ImageHandle>,
}

pub(crate) fn acquire_resource_backing_gpu(
    inner: &D3D12XInner,
    device_handle: u64,
    desc: &D3D12ResourceDesc,
    byte_size: u64,
    heap_props: &D3D12HeapProperties,
    placed_va: Option<u64>,
    is_uma_backed: bool,
) -> Result<AcquiredBackingGpu, D3D12XError> {
    let (gpu_device, aliased_image) = {
        let mut tables = inner.lock_tables()?;
        let gpu_device = tables.gpu_device_for(device_handle);
        let aliased = placed_va
            .filter(|_| desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
            .and_then(|va| find_and_retain_aliased_image(&mut tables, device_handle, va, desc));
        (gpu_device, aliased)
    };
    let (gpu_buffer, gpu_image) = if let Some(img) = aliased_image {
        (None, Some(img))
    } else {
        allocate_backing_gpu(
            inner,
            gpu_device.as_ref(),
            desc,
            byte_size,
            heap_props,
            is_uma_backed,
        )
    };
    Ok(AcquiredBackingGpu {
        gpu_device,
        aliased_image,
        gpu_buffer,
        gpu_image,
    })
}

pub(crate) fn rollback_backing_gpu(
    tables: &mut ObjectTables,
    device_handle: u64,
    aliased_image: Option<ImageHandle>,
    gpu_buffer: Option<BufferHandle>,
    gpu_image: Option<ImageHandle>,
) -> (Option<BufferHandle>, Option<ImageHandle>) {
    if let Some(img) = aliased_image {
        let should_destroy = tables
            .devices
            .get_mut(&device_handle)
            .is_some_and(|dev| release_image_ref(dev, img));
        return (None, should_destroy.then_some(img));
    }
    (gpu_buffer, gpu_image)
}

fn image_desc_from_d3d12(desc: &D3D12ResourceDesc) -> Option<ImageDesc> {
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
    let format = decode_resource_format(desc);
    let sample_count = NonZeroU32::new(desc.sample_desc.count.max(1))?;

    let mut usage =
        ImageUsageFlags::TRANSFER_SRC | ImageUsageFlags::TRANSFER_DST | ImageUsageFlags::SAMPLED;
    let is_depth = is_depth_pixel_format(format);
    if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0 || is_depth {
        usage |= ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    } else if (desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0
        || dimension == ImageDimension::Tex2D
    {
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

fn map_memory_role(heap_props: &D3D12HeapProperties, is_uma_backed: bool) -> MemoryRole {
    match heap_props.heap_type {
        D3D12_HEAP_TYPE_UPLOAD => MemoryRole::Upload,
        D3D12_HEAP_TYPE_READBACK => MemoryRole::Readback,
        _ if is_uma_backed => MemoryRole::Upload,
        _ => MemoryRole::GpuOnly,
    }
}

fn create_backing_gpu_buffer(
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
    byte_size: u64,
    heap_props: &D3D12HeapProperties,
    is_uma_backed: bool,
) -> Option<BufferHandle> {
    let dev = gpu_device?;
    let size_nz = NonZeroU64::new(byte_size)?;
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
        Ok(bh) => Some(bh),
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: GPU buffer allocation fallback ({err})");
            None
        }
    }
}

fn create_backing_gpu_image(
    inner: &D3D12XInner,
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
    desc: &D3D12ResourceDesc,
) -> Option<ImageHandle> {
    let dev = gpu_device?;
    let img_desc = image_desc_from_d3d12(desc)?;
    match dev.create_image(&img_desc) {
        Ok(handle) => Some(handle),
        Err(err) => {
            if inner.should_log_image_format_failure(desc.format) {
                eprintln!(
                    "uvr-hle-d3d12x: GPU image creation skipped for dxgi_format={} ({err})",
                    desc.format
                );
            }
            None
        }
    }
}

pub(crate) fn allocate_backing_gpu(
    inner: &D3D12XInner,
    gpu_device: Option<&Arc<dyn GraphicsDevice>>,
    desc: &D3D12ResourceDesc,
    byte_size: u64,
    heap_props: &D3D12HeapProperties,
    is_uma_backed: bool,
) -> (Option<BufferHandle>, Option<ImageHandle>) {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        (
            create_backing_gpu_buffer(gpu_device, byte_size, heap_props, is_uma_backed),
            None,
        )
    } else {
        (None, create_backing_gpu_image(inner, gpu_device, desc))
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
mod tests {
    use std::sync::{Arc, Mutex};

    use uvr_bridge_abi::clear_com_vtables;
    use uvr_gfx_core::{GraphicsBackendConsumer, ImageHandle, ImageUsageFlags, PixelFormat};
    use uvr_runtime_core::{ComDispatcher, CreatedComObject};

    use crate::D3D12XModule;
    use crate::abi::{
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12ResourceDesc, DxgiSampleDesc,
    };
    use crate::guids::IID_ID3D12DEVICE;
    use crate::resource_image::{image_desc_from_d3d12, images_can_alias};
    use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
    use crate::tests::{create_com_obj, create_device_with_iid, ptr_u64};

    fn tex2d_desc(format: u32, flags: u32) -> D3D12ResourceDesc {
        D3D12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            flags,
            ..D3D12ResourceDesc::default()
        }
    }

    #[test]
    fn disambiguates_typeless_depth_versus_color_and_classifies_d16s8() {
        let Some(r32_color) = image_desc_from_d3d12(&tex2d_desc(39, 0)) else {
            panic!("expected valid 2D image desc");
        };
        assert_eq!(r32_color.format, PixelFormat::R32Float);
        assert!(r32_color.usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(
            !r32_color
                .usage
                .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );

        let Some(r32_depth) =
            image_desc_from_d3d12(&tex2d_desc(39, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        else {
            panic!("expected valid depth image desc");
        };
        assert_eq!(r32_depth.format, PixelFormat::D32Float);
        assert!(
            r32_depth
                .usage
                .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );
        assert!(!r32_depth.usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));

        let Some(r16_color) = image_desc_from_d3d12(&tex2d_desc(53, 0)) else {
            panic!("expected valid R16 color desc");
        };
        assert_eq!(r16_color.format, PixelFormat::R16Unorm);
        assert!(r16_color.usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));

        let Some(r16_depth) =
            image_desc_from_d3d12(&tex2d_desc(53, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        else {
            panic!("expected valid D16 depth desc");
        };
        assert_eq!(r16_depth.format, PixelFormat::D16Unorm);
        assert!(
            r16_depth
                .usage
                .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );

        let Some(d32s8) =
            image_desc_from_d3d12(&tex2d_desc(19, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        else {
            panic!("expected valid D32S8 desc");
        };
        assert_eq!(d32s8.format, PixelFormat::D32FloatS8X24Uint);

        let Some(d24s8) =
            image_desc_from_d3d12(&tex2d_desc(44, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        else {
            panic!("expected valid D24S8 desc");
        };
        assert_eq!(d24s8.format, PixelFormat::D24UnormS8Uint);

        let Some(d16s8) = image_desc_from_d3d12(&tex2d_desc(118, 0)) else {
            panic!("expected valid D16S8 desc");
        };
        assert_eq!(d16s8.format, PixelFormat::D16UnormS8Uint);
        assert!(
            d16s8
                .usage
                .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );
        assert!(!d16s8.usage.contains(ImageUsageFlags::COLOR_ATTACHMENT));
    }

    fn create_placed_tex(
        module: &D3D12XModule,
        dev: CreatedComObject,
        va: u64,
        desc: &D3D12ResourceDesc,
    ) -> (CreatedComObject, ImageHandle) {
        let mut out = 0u64;
        let obj = create_com_obj(
            module,
            dev,
            133,
            &[va, ptr_u64(desc), 0, 0, 0, ptr_u64(&raw mut out)],
        );
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(img) = tables.resources.get(&obj.handle).and_then(|r| r.gpu_image) else {
            panic!("missing gpu_image on placed resource");
        };
        (obj, img)
    }

    fn image_counts(mock: &Mutex<MockGpuState>) -> (usize, usize) {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        (guard.created_images, guard.destroyed_images)
    }

    #[test]
    fn placed_images_at_same_va_alias_image_handle_with_refcounting() {
        clear_com_vtables();
        let mock = Arc::new(Mutex::new(MockGpuState::new()));
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: Arc::clone(&mock),
        }));
        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

        let unorm = tex2d_desc(28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let srgb = tex2d_desc(29, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let mut diff_dim = unorm;
        diff_dim.width = 128;
        let mut buf_desc = unorm;
        buf_desc.dimension = D3D12_RESOURCE_DIMENSION_BUFFER;

        assert!(images_can_alias(&unorm, &srgb));
        assert!(!images_can_alias(&unorm, &diff_dim));
        assert!(!images_can_alias(&unorm, &buf_desc));

        let shared_va = 0x0000_0400_0000_0000u64;
        let (res_unorm, img_unorm) = create_placed_tex(&module, dev, shared_va, &unorm);
        let (res_srgb, img_srgb) = create_placed_tex(&module, dev, shared_va, &srgb);
        assert_eq!(img_unorm, img_srgb);

        let (res_diff, img_diff) = create_placed_tex(&module, dev, shared_va, &diff_dim);
        assert_ne!(img_unorm, img_diff);
        assert_eq!(image_counts(&mock), (2, 0));

        module.release_com(res_unorm.iface_id, res_unorm.handle);
        assert_eq!(image_counts(&mock), (2, 0));

        module.release_com(res_srgb.iface_id, res_srgb.handle);
        assert_eq!(image_counts(&mock), (2, 1));

        module.release_com(res_diff.iface_id, res_diff.handle);
        module.release_com(dev.iface_id, dev.handle);
        assert_eq!(image_counts(&mock), (2, 2));
    }
}
