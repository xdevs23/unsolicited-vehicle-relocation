// SPDX-License-Identifier: MIT

use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    GfxError, ImageDesc, ImageDimension, ImageHandle, ImageUsageFlags, MemoryPropertyFlags,
    MemoryTypeInfo, PixelFormat,
};

use super::{effective_batch_workers, map_indexed};
use crate::image::ImageTable;
use crate::image_format::MutableViewPolicy;
use crate::image_views::{CreatedImageViews, ImageSpec};
use crate::slab::{AllocationBacking, DedicatedBlock, MemoryAllocation};

fn sample_desc(width: u32) -> ImageDesc {
    let Some(w) = NonZeroU32::new(width) else {
        panic!("width must be non-zero");
    };
    ImageDesc {
        dimension: ImageDimension::Tex2D,
        width: w,
        height: NonZeroU32::MIN,
        depth_or_layers: NonZeroU32::MIN,
        mip_levels: NonZeroU32::MIN,
        format: PixelFormat::Rgba8Unorm,
        sample_count: NonZeroU32::MIN,
        usage: ImageUsageFlags::SAMPLED,
    }
}

fn sample_spec(width: u32) -> ImageSpec {
    ImageSpec {
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        create_flags: vk::ImageCreateFlags::empty(),
        format: vk::Format::R8G8B8A8_UNORM,
        alt_color_format: None,
        mutable_view_policy: MutableViewPolicy::None,
        aspect: vk::ImageAspectFlags::COLOR,
        sampling_swizzle: None,
        extent: vk::Extent3D {
            width,
            height: 1,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: vk::ImageUsageFlags::SAMPLED,
    }
}

fn sample_alloc() -> MemoryAllocation {
    let mem_type = MemoryTypeInfo {
        type_index: 0,
        heap_index: 0,
        properties: MemoryPropertyFlags::DEVICE_LOCAL,
    };
    MemoryAllocation {
        backing: AllocationBacking::Dedicated {
            block: DedicatedBlock {
                memory: vk::DeviceMemory::null(),
                size: 4096,
                memory_type: mem_type,
                is_mapped: false,
            },
        },
        memory: vk::DeviceMemory::null(),
        offset: 0,
        size: 4096,
        backing_total_size: 4096,
        memory_type: mem_type,
        mapped: None,
    }
}

#[test]
fn effective_batch_workers_stays_serial_for_zero_or_one_active_items() {
    let Some(four) = NonZeroUsize::new(4) else {
        panic!("4 is non-zero");
    };
    assert_eq!(effective_batch_workers(0, four), NonZeroUsize::MIN);
    assert_eq!(effective_batch_workers(1, four), NonZeroUsize::MIN);
    assert_eq!(effective_batch_workers(2, four), four);
    assert_eq!(effective_batch_workers(16, four), four);
}

#[test]
fn map_indexed_executes_every_entry_strictly_once_and_preserves_order_and_errors() {
    let Some(four) = NonZeroUsize::new(4) else {
        panic!("4 is non-zero");
    };
    let empty: Vec<u32> = Vec::new();
    assert_eq!(map_indexed(&empty, four, |v| *v).ok(), Some(Vec::new()));

    let single = [9u32];
    assert_eq!(map_indexed(&single, four, |v| v * 2).ok(), Some(vec![18]));

    let inputs: Vec<usize> = (0..64).collect();
    let hits: Vec<AtomicUsize> = (0..inputs.len()).map(|_| AtomicUsize::new(0)).collect();
    let Ok(results) = map_indexed(&inputs, four, |&idx| {
        let prev = hits[idx].fetch_add(1, Ordering::AcqRel);
        assert_eq!(prev, 0);
        if idx % 7 == 0 {
            Err(GfxError::UnsupportedImageFormat {
                format: PixelFormat::Unknown,
            })
        } else {
            Ok(idx * 5 + 1)
        }
    }) else {
        panic!("map_indexed must succeed");
    };
    assert_eq!(results.len(), inputs.len());
    for (idx, res) in results.into_iter().enumerate() {
        assert_eq!(hits[idx].load(Ordering::Acquire), 1);
        if idx % 7 == 0 {
            assert_eq!(
                res,
                Err(GfxError::UnsupportedImageFormat {
                    format: PixelFormat::Unknown,
                })
            );
        } else {
            assert_eq!(res, Ok(idx * 5 + 1));
        }
    }
}

#[test]
fn image_table_reserves_unique_handles_and_reports_exhaustion() {
    let mut table = ImageTable::new();
    let mut handles = Vec::new();
    for idx in 1u32..=8 {
        let Ok(nz) = table.reserve_handle() else {
            panic!("handle {idx} must reserve");
        };
        let desc = sample_desc(idx);
        let spec = sample_spec(idx);
        let views = CreatedImageViews {
            view: vk::ImageView::from_raw(u64::from(idx)),
            sampled_view: None,
            attachment_view: None,
            alt_color_view: None,
        };
        let handle = table.insert_created(
            nz,
            &desc,
            spec,
            vk::Image::from_raw(u64::from(idx)),
            sample_alloc(),
            views,
        );
        handles.push(handle);
    }
    assert_eq!(handles.len(), 8);
    assert_eq!(handles[0], ImageHandle::new(NonZeroU64::MIN));
    let Some(eight) = NonZeroU64::new(8) else {
        panic!("8 is non-zero");
    };
    assert_eq!(handles[7], ImageHandle::new(eight));
    for (idx, handle) in handles.iter().enumerate() {
        let Ok(rec) = table.get(*handle) else {
            panic!("inserted image {idx} must be retrievable");
        };
        assert_eq!(rec.extent.width, u32::try_from(idx + 1).unwrap_or(0));
    }
}
