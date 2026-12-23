// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    ComponentSwizzle, DescriptorBindingWrite, DescriptorResourceRef, ImageHandle, ImageUsageFlags,
    ImageViewSpec, PixelFormat, RecordedGpuOp, ResourceHeapSlot, STORAGE_IMAGE_SET,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12ResourceDesc,
};
use crate::tests::mock_gfx::MockGpuHandle;
use crate::tests::render_present_tests::{ok_slot, tex2d_desc};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_depth_alias_fixture::{D16_UNORM_S8, R16_UNORM};
use crate::tests_image_aliasing_and_upgrade::placed_tex;
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, TABLE_STORAGE_MARKER, bind_heap_on_cmd, create_comp_pso,
    create_live_resource_heap, create_queue_alloc_cmd, setup_module, submit_list_live,
};

const UAV: u32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
const DSV: u32 = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
const DENY_SRV: u32 = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
const SAMPLED_IMAGE_SET: u32 = 1;
const R8_UINT: u32 = 62;
const TSHARP_R8_UINT: u32 = 5;
const TSHARP_R16_UNORM: u32 = 7;
const TSHARP_R16_UINT: u32 = 11;
const TSHARP_BYTES: usize = 32;
const RED_REPLICATED: [ComponentSwizzle; 4] = [
    ComponentSwizzle::R,
    ComponentSwizzle::Zero,
    ComponentSwizzle::Zero,
    ComponentSwizzle::One,
];

pub(crate) fn encode_red_tsharp_sized(
    gpu_va: u64,
    format: u32,
    width: u32,
    height: u32,
) -> [u8; TSHARP_BYTES] {
    let addr256 = gpu_va >> 8;
    let low = u32::try_from(addr256 & 0xFFFF_FFFF).unwrap_or(0);
    let high = u32::try_from((addr256 >> 32) & 0xFF).unwrap_or(0);
    let words = [
        low,
        high | (format << 20) | (((width - 1) & 3) << 30),
        ((width - 1) >> 2) | ((height - 1) << 14),
        4 | (1 << 9) | (9 << 28),
        0,
        0,
        0,
        0,
    ];
    let mut out = [0u8; TSHARP_BYTES];
    for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *chunk = word.to_le_bytes();
    }
    out
}

pub(crate) fn encode_red_tsharp(gpu_va: u64, format: u32) -> [u8; TSHARP_BYTES] {
    encode_red_tsharp_sized(gpu_va, format, 64, 32)
}

struct RawScene {
    module: D3D12XModule,
    mock: MockGpuHandle,
    dev: CreatedComObject,
    heap: CreatedComObject,
    heap_mem: GuestBuffer,
    table: u64,
    pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
    texels: GuestBuffer,
}

impl RawScene {
    fn new(marker: &[u8]) -> Self {
        let (module, mock, dev) = setup_module();
        let (Ok(heap_mem), Ok(texels)) = (
            GuestBuffer::new_zeroed(2 * TSHARP_BYTES),
            GuestBuffer::new_zeroed(128 * 1024),
        ) else {
            panic!("guest buffer allocation failed");
        };
        let (heap, _, table) = create_live_resource_heap(&module, dev, 2, &heap_mem);
        let pso = create_comp_pso(&module, dev, marker);
        let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
        Self {
            module,
            mock,
            dev,
            heap,
            heap_mem,
            table,
            pso,
            queue,
            alloc,
            cmd,
            texels,
        }
    }

    fn texture_va(&self) -> u64 {
        self.texels.addr().next_multiple_of(256)
    }

    fn place(&self, format: u32, flags: u32) -> CreatedComObject {
        let desc = D3D12ResourceDesc {
            layout: 1,
            ..tex2d_desc(64, 32, format, flags)
        };
        placed_tex(&self.module, self.dev, self.texture_va(), &desc)
    }

    fn write_slot(&self, slot: usize, format: u32) {
        let bytes = encode_red_tsharp(self.texture_va(), format);
        assert!(self.heap_mem.write_at(slot * TSHARP_BYTES, &bytes));
    }

    fn dispatch(&self) -> Vec<RecordedGpuOp> {
        let pso = make_proxy(ComInterfaceId::D3D12PipelineState, self.pso.handle);
        ok_slot(&self.module, self.cmd, 25, &[ptr_u64(&raw const pso)]);
        bind_heap_on_cmd(&self.module, self.cmd, self.heap);
        ok_slot(&self.module, self.cmd, 35, &[0, self.table]);
        ok_slot(&self.module, self.cmd, 14, &[8, 4, 1]);
        ok_slot(&self.module, self.cmd, 9, &[]);
        submit_list_live(&self.module, self.queue, self.cmd);
        let alloc = make_proxy(ComInterfaceId::D3D12CommandAllocator, self.alloc.handle);
        ok_slot(&self.module, self.cmd, 10, &[ptr_u64(&raw const alloc), 0]);
        self.mock.take_submitted_ops()
    }

    fn heap_slots(&self) -> Vec<ResourceHeapSlot> {
        self.mock
            .snapshot()
            .resource_heap_updates
            .into_iter()
            .flat_map(|(_, updates)| updates)
            .map(|update| update.slot)
            .collect()
    }

    fn image_with_format(&self, format: PixelFormat) -> ImageHandle {
        let created = self.mock.snapshot().created_image_formats;
        let mut matching = created.iter().filter(|(_, created)| *created == format);
        let (Some(&(image, _)), None) = (matching.next(), matching.next()) else {
            panic!("expected exactly one {format:?} image");
        };
        image
    }

    fn release(self, resources: &[CreatedComObject]) {
        let owned = [
            self.cmd, self.alloc, self.queue, self.pso, self.heap, self.dev,
        ];
        for obj in resources.iter().chain(&owned) {
            self.module.release_com(obj.iface_id, obj.handle);
        }
    }
}

fn red_view(format: PixelFormat, swizzle: [ComponentSwizzle; 4]) -> ImageViewSpec {
    ImageViewSpec {
        format,
        swizzle,
        base_mip: 0,
        mip_count: 0,
        base_layer: 0,
        layer_count: 0,
        view_kind: None,
    }
}

fn image_writes(ops: &[RecordedGpuOp]) -> Vec<DescriptorBindingWrite> {
    ops.iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(bind) => Some(&bind.writes),
            _ => None,
        })
        .flatten()
        .copied()
        .collect()
}

const fn image_write(
    set: u32,
    binding: u32,
    image: ImageHandle,
    view: ImageViewSpec,
) -> DescriptorBindingWrite {
    DescriptorBindingWrite {
        set,
        binding,
        resource: DescriptorResourceRef::Image {
            image,
            view: Some(view),
        },
    }
}

#[test]
fn table_tsharp_is_storage_only_at_bindings_the_pipeline_stores_to() {
    for flags in [UAV, UAV | DENY_SRV] {
        let s = RawScene::new(TABLE_STORAGE_MARKER);
        let classes = s.place(R16_UNORM, flags);
        s.write_slot(0, TSHARP_R16_UINT);
        s.write_slot(1, TSHARP_R16_UINT);
        let writes = image_writes(&s.dispatch());
        let image = s.image_with_format(PixelFormat::R16Unorm);
        assert_eq!(
            writes,
            vec![
                image_write(
                    SAMPLED_IMAGE_SET,
                    0,
                    image,
                    red_view(PixelFormat::R16Uint, RED_REPLICATED),
                ),
                image_write(
                    STORAGE_IMAGE_SET,
                    1,
                    image,
                    red_view(PixelFormat::R16Uint, [ComponentSwizzle::Identity; 4]),
                ),
            ]
        );
        s.release(&[classes]);
    }
}

#[test]
fn table_tsharp_on_depth_samples_depth_and_stores_to_its_companion_on_every_submit() {
    let s = RawScene::new(TABLE_STORAGE_MARKER);
    let depth = s.place(D16_UNORM_S8, DSV);
    s.write_slot(0, TSHARP_R16_UNORM);
    s.write_slot(1, TSHARP_R16_UNORM);
    for _ in 0..2 {
        let writes = image_writes(&s.dispatch());
        let depth_image = s.image_with_format(PixelFormat::D16UnormS8Uint);
        let companion = s.image_with_format(PixelFormat::R16Unorm);
        let bound: Vec<(u32, u32, DescriptorResourceRef)> = writes
            .iter()
            .map(|write| (write.set, write.binding, write.resource))
            .collect();
        assert_eq!(
            bound,
            vec![
                (
                    SAMPLED_IMAGE_SET,
                    0,
                    DescriptorResourceRef::Image {
                        image: depth_image,
                        view: Some(red_view(PixelFormat::R16Unorm, RED_REPLICATED)),
                    },
                ),
                (
                    STORAGE_IMAGE_SET,
                    1,
                    DescriptorResourceRef::Image {
                        image: companion,
                        view: Some(red_view(
                            PixelFormat::R16Unorm,
                            [ComponentSwizzle::Identity; 4],
                        )),
                    },
                ),
            ]
        );
    }
    s.release(&[depth]);
}

#[test]
fn heap_tsharp_binds_both_ways_only_when_the_resource_supports_storage() {
    let swizzled = red_view(PixelFormat::R16Uint, RED_REPLICATED);
    for (flags, binds_storage) in [(0, false), (UAV, true), (UAV | DENY_SRV, true)] {
        let s = RawScene::new(HEAP_MARKER);
        let texture = s.place(R16_UNORM, flags);
        s.write_slot(0, TSHARP_R16_UINT);
        assert_eq!(image_writes(&s.dispatch()), Vec::new());
        let image = s.image_with_format(PixelFormat::R16Unorm);
        let usage = s.mock.snapshot().created_image_usages;
        assert!(
            usage
                .iter()
                .any(|&(created, usage)| created == image
                    && usage.contains(ImageUsageFlags::SAMPLED))
        );
        let expected = if binds_storage {
            ResourceHeapSlot::SampledAndStorageImage {
                image,
                storage_image: image,
                view: Some(swizzled),
            }
        } else {
            ResourceHeapSlot::SampledImage {
                image,
                view: Some(swizzled),
            }
        };
        assert_eq!(s.heap_slots(), vec![expected]);
        s.release(&[texture]);
    }
}

#[test]
fn heap_tsharp_on_depth_stays_sampled_only_unless_uav_only() {
    for flags in [DSV, DSV | UAV] {
        let s = RawScene::new(HEAP_MARKER);
        let depth = s.place(D16_UNORM_S8, flags);
        s.write_slot(0, TSHARP_R16_UNORM);
        assert_eq!(image_writes(&s.dispatch()), Vec::new());
        let created = s.mock.snapshot().created_image_formats;
        assert!(
            !created.iter().any(|(_, fmt)| *fmt == PixelFormat::R16Unorm),
            "raw T# on depth without DENY_SRV must not create R16 companion"
        );
        let expected = ResourceHeapSlot::SampledImage {
            image: s.image_with_format(PixelFormat::D16UnormS8Uint),
            view: Some(red_view(PixelFormat::R16Unorm, RED_REPLICATED)),
        };
        assert_eq!(s.heap_slots(), vec![expected]);
        s.release(&[depth]);
    }

    let s = RawScene::new(HEAP_MARKER);
    let depth = s.place(D16_UNORM_S8, DSV | UAV | DENY_SRV);
    s.write_slot(0, TSHARP_R16_UNORM);
    assert_eq!(image_writes(&s.dispatch()), Vec::new());
    let expected = ResourceHeapSlot::SampledAndStorageImage {
        image: s.image_with_format(PixelFormat::D16UnormS8Uint),
        storage_image: s.image_with_format(PixelFormat::R16Unorm),
        view: Some(red_view(PixelFormat::R16Unorm, RED_REPLICATED)),
    };
    assert_eq!(s.heap_slots(), vec![expected]);

    s.write_slot(1, TSHARP_R16_UNORM);
    assert_eq!(image_writes(&s.dispatch()), Vec::new());
    assert_eq!(s.heap_slots(), vec![expected, expected]);
    s.release(&[depth]);
}

#[test]
fn raw_tsharp_prefers_matching_format_over_newer_mismatched_resource_at_same_va() {
    let s = RawScene::new(HEAP_MARKER);
    let r8 = s.place(R8_UINT, 0);
    let r16 = s.place(R16_UNORM, 0);
    s.write_slot(0, TSHARP_R8_UINT);
    assert_eq!(image_writes(&s.dispatch()), Vec::new());
    let r8_image = s.image_with_format(PixelFormat::R8Uint);
    assert_eq!(
        s.heap_slots(),
        vec![ResourceHeapSlot::SampledImage {
            image: r8_image,
            view: Some(red_view(PixelFormat::Unknown, RED_REPLICATED)),
        }]
    );
    s.release(&[r16, r8]);
}

#[test]
fn live_heap_redecodes_mismatched_format_tsharp_when_matching_format_is_placed_at_same_va() {
    let s = RawScene::new(HEAP_MARKER);
    let r16 = s.place(R16_UNORM, 0);
    s.write_slot(0, TSHARP_R8_UINT);
    assert_eq!(image_writes(&s.dispatch()), Vec::new());
    let r16_image = s.image_with_format(PixelFormat::R16Unorm);
    assert_eq!(
        s.heap_slots(),
        vec![ResourceHeapSlot::SampledImage {
            image: r16_image,
            view: Some(red_view(PixelFormat::R8Uint, RED_REPLICATED)),
        }]
    );

    let r8 = s.place(R8_UINT, 0);
    assert_eq!(image_writes(&s.dispatch()), Vec::new());
    let r8_image = s.image_with_format(PixelFormat::R8Uint);
    assert_ne!(r8_image, r16_image);
    assert_eq!(
        s.heap_slots().last().copied(),
        Some(ResourceHeapSlot::SampledImage {
            image: r8_image,
            view: Some(red_view(PixelFormat::Unknown, RED_REPLICATED)),
        })
    );
    s.release(&[r8, r16]);
}
