// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    ComponentSwizzle, DescriptorBindingWrite, DescriptorResourceRef, ImageHandle, ImageViewKind,
    ImageViewSpec, PixelFormat, RecordedGpuOp, ResourceHeapSlot, SAMPLED_IMAGE_SET,
    STORAGE_IMAGE_SET,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12ResourceDesc,
};
use crate::pso_abi::{D3D12DepthStencilDescRaw, D3D12GraphicsPipelineStateDescRaw};
use crate::srv_decode::{D3D12_SRV_DIMENSION_TEXTURE2D, D3D12UnorderedAccessViewDescRaw};
use crate::tests::mock_gfx::MockGpuHandle;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_depth_alias_fixture::{D16_UNORM_S8, NO_EXPORTS, R16_UNORM, exports};
use crate::tests_image_aliasing_and_upgrade::placed_tex;
use crate::tests_raw_image_routing::{encode_red_tsharp, encode_red_tsharp_sized};
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, TABLE_DUAL_IMAGE_MARKER, TABLE_LOAD_ONLY_MARKER, TABLE_STORAGE_MARKER,
    bind_heap_on_cmd, create_comp_pso, create_live_resource_heap, create_queue_alloc_cmd, ok_live,
    setup_module, submit_list_live,
};
use crate::tests_root_uma_and_upgrade::create_heap;

const UAV: u32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
const DSV: u32 = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
const TSHARP_R16_UNORM: u32 = 7;
const TSHARP_R16_UINT: u32 = 11;
const TSHARP_BYTES: usize = 32;
const RED_REPLICATED: [ComponentSwizzle; 4] = [
    ComponentSwizzle::R,
    ComponentSwizzle::Zero,
    ComponentSwizzle::Zero,
    ComponentSwizzle::One,
];

fn uav_2d_view(format: PixelFormat) -> ImageViewSpec {
    ImageViewSpec {
        format,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 0,
        view_kind: Some(ImageViewKind::Dim2D),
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

fn create_depth_equal_pso(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let vs = make_dummy_dxbc(&[(b"SHEX", b"depth_equal_vs")]);
    let desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        dsv_format: D16_UNORM_S8,
        depth_stencil_state: D3D12DepthStencilDescRaw {
            depth_enable: 1,
            depth_write_mask: 0,
            depth_func: 3,
            ..D3D12DepthStencilDescRaw::default()
        },
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

struct LiveComputeRig {
    module: D3D12XModule,
    mock: MockGpuHandle,
    dev: CreatedComObject,
    heap: CreatedComObject,
    heap_mem: GuestBuffer,
    heap_cpu: u64,
    table: u64,
    pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
    texels: GuestBuffer,
}

impl LiveComputeRig {
    fn new(marker: &[u8]) -> Self {
        let (module, mock, dev) = setup_module();
        let (Ok(heap_mem), Ok(texels)) = (
            GuestBuffer::new_zeroed(2 * TSHARP_BYTES),
            GuestBuffer::new_zeroed(256 * 1024),
        ) else {
            panic!("guest buffer allocation failed");
        };
        let (heap, heap_cpu, table) = create_live_resource_heap(&module, dev, 2, &heap_mem);
        let pso = create_comp_pso(&module, dev, marker);
        let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
        Self {
            module,
            mock,
            dev,
            heap,
            heap_mem,
            heap_cpu,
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

    fn place_sized(&self, width: u64, height: u32, format: u32, flags: u32) -> CreatedComObject {
        let desc = D3D12ResourceDesc {
            layout: 1,
            ..tex2d_desc(width, height, format, flags)
        };
        placed_tex(&self.module, self.dev, self.texture_va(), &desc)
    }

    fn write_uav(&self, slot: u64, res: CreatedComObject, format: u32) {
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, res.handle);
        let desc = D3D12UnorderedAccessViewDescRaw {
            format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            ..D3D12UnorderedAccessViewDescRaw::default()
        };
        let cpu = self.heap_cpu + slot * u64::try_from(TSHARP_BYTES).unwrap_or(32);
        ok_live(
            &self.module,
            self.dev,
            19,
            &[ptr_u64(&raw const proxy), 0, ptr_u64(&raw const desc), cpu],
        );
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

#[test]
fn load_only_tagged_uav_binds_on_sampled_set_without_creating_depth_companion() {
    let rig = LiveComputeRig::new(TABLE_LOAD_ONLY_MARKER);
    let depth = rig.place_sized(64, 32, D16_UNORM_S8, DSV | UAV);
    rig.write_uav(0, depth, R16_UNORM);

    let writes = image_writes(&rig.dispatch());
    let depth_img = rig.image_with_format(PixelFormat::D16UnormS8Uint);
    assert!(
        !rig.mock
            .snapshot()
            .created_image_formats
            .iter()
            .any(|(_, fmt)| *fmt == PixelFormat::R16Unorm),
        "load-only tagged UAV on depth must not create R16 companion"
    );
    assert_eq!(
        writes,
        vec![DescriptorBindingWrite {
            set: SAMPLED_IMAGE_SET,
            binding: 0,
            resource: DescriptorResourceRef::Image {
                image: depth_img,
                view: Some(uav_2d_view(PixelFormat::R16Unorm)),
            },
        }]
    );
    rig.release(&[depth]);
}

#[test]
fn dual_set1_and_set3_raw_tsharp_and_tagged_uav_emit_both_bindings() {
    let raw_rig = LiveComputeRig::new(TABLE_DUAL_IMAGE_MARKER);
    let depth = raw_rig.place_sized(64, 32, D16_UNORM_S8, DSV);
    let bytes = encode_red_tsharp(raw_rig.texture_va(), TSHARP_R16_UNORM);
    assert!(raw_rig.heap_mem.write_at(TSHARP_BYTES, &bytes));
    let writes = image_writes(&raw_rig.dispatch());
    let depth_img = raw_rig.image_with_format(PixelFormat::D16UnormS8Uint);
    let companion = raw_rig.image_with_format(PixelFormat::R16Unorm);
    assert_eq!(
        writes,
        vec![
            DescriptorBindingWrite {
                set: SAMPLED_IMAGE_SET,
                binding: 1,
                resource: DescriptorResourceRef::Image {
                    image: depth_img,
                    view: Some(red_view(PixelFormat::R16Unorm, RED_REPLICATED)),
                },
            },
            DescriptorBindingWrite {
                set: STORAGE_IMAGE_SET,
                binding: 1,
                resource: DescriptorResourceRef::Image {
                    image: companion,
                    view: Some(red_view(
                        PixelFormat::R16Unorm,
                        [ComponentSwizzle::Identity; 4],
                    )),
                },
            },
        ]
    );
    raw_rig.release(&[depth]);

    let tagged_rig = LiveComputeRig::new(TABLE_DUAL_IMAGE_MARKER);
    let tex = tagged_rig.place_sized(64, 32, D16_UNORM_S8, DSV | UAV);
    tagged_rig.write_uav(1, tex, R16_UNORM);
    let tagged_writes = image_writes(&tagged_rig.dispatch());
    let tex_depth = tagged_rig.image_with_format(PixelFormat::D16UnormS8Uint);
    let tex_comp = tagged_rig.image_with_format(PixelFormat::R16Unorm);
    let view = Some(uav_2d_view(PixelFormat::R16Unorm));
    assert_eq!(
        tagged_writes,
        vec![
            DescriptorBindingWrite {
                set: SAMPLED_IMAGE_SET,
                binding: 1,
                resource: DescriptorResourceRef::Image {
                    image: tex_depth,
                    view,
                },
            },
            DescriptorBindingWrite {
                set: STORAGE_IMAGE_SET,
                binding: 1,
                resource: DescriptorResourceRef::Image {
                    image: tex_comp,
                    view,
                },
            },
        ]
    );
    tagged_rig.release(&[tex]);
}

#[test]
fn bindless_set7_and_set8_raw_tsharp_on_depth_creates_no_companion_and_zero_exports() {
    let rig = LiveComputeRig::new(HEAP_MARKER);
    let depth = rig.place_sized(64, 32, D16_UNORM_S8, DSV);
    let (dsv_heap, dsv_cpu, _) =
        create_heap(&rig.module, rig.dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, 0);
    let depth_proxy = make_proxy(ComInterfaceId::D3D12Resource, depth.handle);
    ok_slot(
        &rig.module,
        rig.dev,
        21,
        &[ptr_u64(&raw const depth_proxy), 0, dsv_cpu],
    );
    let depth_pso = create_depth_equal_pso(&rig.module, rig.dev);
    let raw = encode_red_tsharp(rig.texture_va(), TSHARP_R16_UNORM);
    assert!(rig.heap_mem.write_at(0, &raw));

    let comp_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, rig.pso.handle);
    let depth_pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, depth_pso.handle);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, rig.alloc.handle);
    for _ in 0..3 {
        ok_slot(
            &rig.module,
            rig.cmd,
            51,
            &[
                dsv_cpu,
                u64::from(D3D12_CLEAR_FLAG_DEPTH),
                u64::from(1.0f32.to_bits()),
                0,
                0,
                0,
            ],
        );
        for _ in 0..4 {
            ok_slot(
                &rig.module,
                rig.cmd,
                25,
                &[ptr_u64(&raw const comp_pso_proxy)],
            );
            bind_heap_on_cmd(&rig.module, rig.cmd, rig.heap);
            ok_slot(&rig.module, rig.cmd, 14, &[8, 4, 1]);
            ok_slot(
                &rig.module,
                rig.cmd,
                25,
                &[ptr_u64(&raw const depth_pso_proxy)],
            );
            ok_slot(&rig.module, rig.cmd, 20, &[4]);
            ok_slot(
                &rig.module,
                rig.cmd,
                50,
                &[0, 0, 0, ptr_u64(&raw const dsv_cpu)],
            );
            ok_slot(&rig.module, rig.cmd, 12, &[3, 1, 0, 0]);
        }
        ok_slot(&rig.module, rig.cmd, 9, &[]);
        submit_list_live(&rig.module, rig.queue, rig.cmd);
        ok_slot(
            &rig.module,
            rig.cmd,
            10,
            &[ptr_u64(&raw const alloc_proxy), 0],
        );
        let ops = rig.mock.take_submitted_ops();
        assert_eq!(exports(&ops), NO_EXPORTS);
    }
    assert!(
        !rig.mock
            .snapshot()
            .created_image_formats
            .iter()
            .any(|(_, fmt)| *fmt == PixelFormat::R16Unorm),
        "raw T# on depth must not create R16 companion on Set-7+Set-8 pipeline"
    );
    rig.release(&[depth_pso, dsv_heap, depth]);
}

#[test]
fn write_to_subresource_uploads_cpu_dirty_image_bound_at_storage_binding() {
    for use_tagged_uav in [false, true] {
        let rig = LiveComputeRig::new(TABLE_STORAGE_MARKER);
        let tex = rig.place_sized(64, 32, R16_UNORM, UAV);
        let row_bytes = 64usize * 2;
        let pixels = vec![0xCDu8; row_bytes * 32];
        let pitch = u64::try_from(row_bytes).unwrap_or(0);
        ok_slot(
            &rig.module,
            tex,
            12,
            &[0, 0, ptr_u64(pixels.as_ptr()), pitch, 0],
        );
        if use_tagged_uav {
            rig.write_uav(1, tex, R16_UNORM);
        } else {
            let bytes = encode_red_tsharp(rig.texture_va(), TSHARP_R16_UINT);
            assert!(rig.heap_mem.write_at(TSHARP_BYTES, &bytes));
        }

        let first_ops = rig.dispatch();
        let image = rig.image_with_format(PixelFormat::R16Unorm);
        let first_uploads = first_ops
            .iter()
            .filter(
                |op| matches!(op, RecordedGpuOp::CopyBufferToImage(copy) if copy.image == image),
            )
            .count();
        assert_eq!(first_uploads, 1);

        let second_ops = rig.dispatch();
        let second_uploads = second_ops
            .iter()
            .filter(
                |op| matches!(op, RecordedGpuOp::CopyBufferToImage(copy) if copy.image == image),
            )
            .count();
        assert_eq!(second_uploads, 0);
        rig.release(&[tex]);
    }
}

#[test]
fn live_heap_redecodes_imperfect_raw_tsharp_when_matching_shape_is_placed_at_same_va() {
    let rig = LiveComputeRig::new(HEAP_MARKER);
    let large = rig.place_sized(128, 128, R16_UNORM, 0);
    let raw = encode_red_tsharp_sized(rig.texture_va(), TSHARP_R16_UINT, 64, 32);
    assert!(rig.heap_mem.write_at(0, &raw));

    assert_eq!(image_writes(&rig.dispatch()), Vec::new());
    let first_image = rig.image_with_format(PixelFormat::R16Unorm);
    let first_slots: Vec<ResourceHeapSlot> = rig
        .mock
        .snapshot()
        .resource_heap_updates
        .into_iter()
        .flat_map(|(_, updates)| updates)
        .map(|update| update.slot)
        .collect();
    let expected_view = Some(red_view(PixelFormat::R16Uint, RED_REPLICATED));
    assert_eq!(
        first_slots,
        vec![ResourceHeapSlot::SampledImage {
            image: first_image,
            view: expected_view,
        }]
    );

    let exact = rig.place_sized(64, 32, R16_UNORM, 0);
    assert_eq!(image_writes(&rig.dispatch()), Vec::new());
    let created = rig.mock.snapshot().created_image_formats;
    assert_eq!(created.len(), 2);
    let second_image = created[1].0;
    assert_ne!(second_image, first_image);
    let all_slots: Vec<ResourceHeapSlot> = rig
        .mock
        .snapshot()
        .resource_heap_updates
        .into_iter()
        .flat_map(|(_, updates)| updates)
        .map(|update| update.slot)
        .collect();
    assert_eq!(
        all_slots.last().copied(),
        Some(ResourceHeapSlot::SampledImage {
            image: second_image,
            view: expected_view,
        })
    );
    rig.release(&[exact, large]);
}
