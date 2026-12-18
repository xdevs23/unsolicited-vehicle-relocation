// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    CompareOp, DescriptorResourceRef, GraphicsBackendConsumer, PipelineResolverFactoryConsumer,
    RecordedGpuOp, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use crate::D3D12XModule;
use crate::abi::{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12SamplerDesc};
use crate::descriptor_mem::{SamplerSlotState, decode_raw_sampler_bytes};
use crate::guids::IID_ID3D12DEVICE;
use crate::sampler_decode::{decode_gfx10_sampler_descriptor, encode_gfx10_sampler_descriptor};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_sampler_heap::{SplitSlotResolverFactory, sampler_desc_with_address};
use crate::tests_samplers::{build_draw_fixture, create_live_sampler_heap, ok_live};

fn base_sampler_desc() -> SamplerDesc {
    SamplerDesc {
        mag_filter: SamplerFilter::Nearest,
        min_filter: SamplerFilter::Nearest,
        mipmap_mode: SamplerFilter::Nearest,
        address_u: SamplerAddressMode::Repeat,
        address_v: SamplerAddressMode::Repeat,
        address_w: SamplerAddressMode::Repeat,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 8.0f32.to_bits(),
        border_color: SamplerBorderColor::TransparentBlack,
    }
}

fn round_trip(desc: SamplerDesc) -> SamplerDesc {
    let words = encode_gfx10_sampler_descriptor(desc);
    let Some(decoded) = decode_gfx10_sampler_descriptor(words) else {
        panic!("encoded GFX10 sampler must decode");
    };
    decoded
}

fn read_slot_bytes(buf: &GuestBuffer, slot: usize) -> [u8; 16] {
    let Some(bytes) = buf.read_at(slot * 16, 16) else {
        panic!("expected readable sampler slot {slot}");
    };
    let Ok(raw) = <[u8; 16]>::try_from(bytes.as_slice()) else {
        panic!("expected 16-byte sampler slot");
    };
    raw
}

#[test]
fn encode_decode_gfx10_sampler_round_trips_all_enum_fields() {
    let filters = [SamplerFilter::Nearest, SamplerFilter::Linear];
    for mag in filters {
        for min in filters {
            for mip in filters {
                let desc = SamplerDesc {
                    mag_filter: mag,
                    min_filter: min,
                    mipmap_mode: mip,
                    ..base_sampler_desc()
                };
                assert_eq!(round_trip(desc), desc);
            }
        }
    }

    let modes = [
        SamplerAddressMode::Repeat,
        SamplerAddressMode::MirroredRepeat,
        SamplerAddressMode::ClampToEdge,
        SamplerAddressMode::MirrorClampToEdge,
        SamplerAddressMode::ClampToBorder,
    ];
    for (idx, &mode) in modes.iter().enumerate() {
        let desc = SamplerDesc {
            address_u: mode,
            address_v: modes[(idx + 1) % modes.len()],
            address_w: modes[(idx + 2) % modes.len()],
            ..base_sampler_desc()
        };
        assert_eq!(round_trip(desc), desc);
    }

    for border_color in [
        SamplerBorderColor::TransparentBlack,
        SamplerBorderColor::OpaqueBlack,
        SamplerBorderColor::OpaqueWhite,
    ] {
        let desc = SamplerDesc {
            border_color,
            ..base_sampler_desc()
        };
        assert_eq!(round_trip(desc), desc);
    }

    let compare_ops = [
        None,
        Some(CompareOp::Never),
        Some(CompareOp::Less),
        Some(CompareOp::Equal),
        Some(CompareOp::LessOrEqual),
        Some(CompareOp::Greater),
        Some(CompareOp::NotEqual),
        Some(CompareOp::GreaterOrEqual),
        Some(CompareOp::Always),
    ];
    for compare_op in compare_ops {
        let desc = SamplerDesc {
            compare_op,
            ..base_sampler_desc()
        };
        assert_eq!(round_trip(desc), desc);
    }

    let hw_no_compare = [0u32, 0u32, 1u32 << 26, 0u32];
    assert_eq!(
        decode_gfx10_sampler_descriptor(hw_no_compare).map(|d| d.compare_op),
        Some(None)
    );
}

#[test]
fn encode_decode_gfx10_sampler_round_trips_anisotropy_lods_and_signed_bias() {
    let aniso_1 = SamplerDesc {
        anisotropy_enable: true,
        max_anisotropy: 1,
        ..base_sampler_desc()
    };
    assert_eq!(round_trip(aniso_1), base_sampler_desc());

    for max_anisotropy in [2u8, 4, 8, 16] {
        let desc = SamplerDesc {
            anisotropy_enable: true,
            max_anisotropy,
            ..base_sampler_desc()
        };
        assert_eq!(round_trip(desc), desc);
    }

    for (min_lod, max_lod) in [(0.0f32, 0.0f32), (0.25, 1.5), (4.0, 15.0)] {
        let desc = SamplerDesc {
            min_lod_bits: min_lod.to_bits(),
            max_lod_bits: max_lod.to_bits(),
            ..base_sampler_desc()
        };
        assert_eq!(round_trip(desc), desc);
    }

    let max_u4_8 = f32::from(0xFFFu16) / 256.0;
    for (in_lod, expected) in [
        (-2.0f32, 0.0f32),
        (100.0, max_u4_8),
        (f32::INFINITY, max_u4_8),
        (f32::NAN, 0.0),
    ] {
        let decoded = round_trip(SamplerDesc {
            min_lod_bits: in_lod.to_bits(),
            max_lod_bits: in_lod.to_bits(),
            ..base_sampler_desc()
        });
        assert_eq!(decoded.min_lod_bits, expected.to_bits());
        assert_eq!(decoded.max_lod_bits, expected.to_bits());
    }

    for bias in [0.0f32, 0.25, 3.5, 31.0, -0.25, -1.5, -32.0] {
        let desc = SamplerDesc {
            mip_lod_bias_bits: bias.to_bits(),
            ..base_sampler_desc()
        };
        assert_eq!(round_trip(desc), desc);
    }

    let max_pos_s6_8 = f32::from(0x1FFFi16) / 256.0;
    for (in_bias, expected) in [
        (100.0f32, max_pos_s6_8),
        (-100.0, -32.0),
        (f32::INFINITY, max_pos_s6_8),
        (f32::NEG_INFINITY, -32.0),
        (f32::NAN, 0.0),
    ] {
        let decoded = round_trip(SamplerDesc {
            mip_lod_bias_bits: in_bias.to_bits(),
            ..base_sampler_desc()
        });
        assert_eq!(decoded.mip_lod_bias_bits, expected.to_bits());
    }
}

#[test]
fn reverse_order_writes_and_copies_preserve_neighbors_and_compare_never() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let Ok(src_mem) = GuestBuffer::new_zeroed(2 * 16) else {
        panic!("src sampler buf alloc failed");
    };
    let Ok(dst_mem) = GuestBuffer::new_zeroed(2 * 16) else {
        panic!("dst sampler buf alloc failed");
    };
    let (src_heap, src_host, _) = create_live_sampler_heap(&module, dev, 2, &src_mem);
    let (dst_heap, dst_host, _) = create_live_sampler_heap(&module, dev, 2, &dst_mem);

    let slot1_desc = sampler_desc_with_address(4, 0x00);
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const slot1_desc), src_host + 16],
    );
    let slot1_before = read_slot_bytes(&src_mem, 1);

    let compare_never = D3D12SamplerDesc {
        filter: 0x95,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: [0.0, 0.0, 0.0, 1.0],
        min_lod: 0.0,
        max_lod: 4.0,
    };
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const compare_never), src_host],
    );
    assert_eq!(read_slot_bytes(&src_mem, 1), slot1_before);
    assert!(matches!(
        decode_raw_sampler_bytes(read_slot_bytes(&src_mem, 0)),
        Some(SamplerSlotState::Valid(s)) if s.compare_op == Some(CompareOp::Never)
    ));

    let sentinel = sampler_desc_with_address(5, 0x00);
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const sentinel), dst_host + 16],
    );
    let sentinel_before = read_slot_bytes(&dst_mem, 1);

    ok_live(
        &module,
        dev,
        24,
        &[
            1,
            dst_host,
            src_host,
            u64::from(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
        ],
    );
    assert_eq!(read_slot_bytes(&dst_mem, 1), sentinel_before);
    assert!(matches!(
        decode_raw_sampler_bytes(read_slot_bytes(&dst_mem, 0)),
        Some(SamplerSlotState::Valid(s)) if s.compare_op == Some(CompareOp::Never)
    ));

    let dst_starts = [dst_host];
    let src_starts = [src_host + 16];
    let range_sizes = [1u32];
    ok_live(
        &module,
        dev,
        23,
        &[
            1,
            ptr_u64(dst_starts.as_ptr()),
            ptr_u64(range_sizes.as_ptr()),
            1,
            ptr_u64(src_starts.as_ptr()),
            ptr_u64(range_sizes.as_ptr()),
            u64::from(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
        ],
    );
    assert_eq!(read_slot_bytes(&dst_mem, 0), slot1_before);
    assert_eq!(read_slot_bytes(&dst_mem, 1), sentinel_before);

    for obj in [dst_heap, src_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

fn run_sampler_limit_draw(
    sampler_slots: u32,
    bind_root_table: bool,
) -> Vec<(u32, SamplerAddressMode)> {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(SplitSlotResolverFactory {
        descriptor_slots: 1,
        sampler_slots,
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let Ok(samp_mem) = GuestBuffer::new_zeroed(4 * 16) else {
        panic!("sampler heap buf alloc failed");
    };
    let (samp_heap, samp_host, samp_shader) = create_live_sampler_heap(&module, dev, 4, &samp_mem);
    let slots = [
        sampler_desc_with_address(1, 0x15),
        sampler_desc_with_address(2, 0x00),
        sampler_desc_with_address(4, 0x15),
        sampler_desc_with_address(3, 0x15),
    ];
    for (idx, desc) in slots.iter().enumerate() {
        let offset = u64::try_from(idx * 16).unwrap_or(0);
        ok_live(&module, dev, 22, &[ptr_u64(desc), samp_host + offset]);
    }

    let draw = build_draw_fixture(&module, dev);
    let samp_p = make_proxy(ComInterfaceId::D3D12DescriptorHeap, samp_heap.handle);
    let heap_ptrs = [ptr_u64(&raw const samp_p)];
    ok_slot(&module, draw.cmd, 32, &[1, ptr_u64(heap_ptrs.as_ptr())]);
    ok_slot(
        &module,
        draw.cmd,
        50,
        &[1, ptr_u64(&raw const draw.rtv_cpu), 1, 0],
    );
    ok_slot(&module, draw.cmd, 20, &[4]);
    if bind_root_table {
        ok_slot(&module, draw.cmd, 36, &[0, samp_shader]);
    }
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&module, draw.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, draw.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&module, draw.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let writes: Vec<(u32, SamplerAddressMode)> = {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        guard
            .submitted_ops
            .iter()
            .filter_map(|op| match op {
                RecordedGpuOp::BindDescriptors(b) => Some(&b.writes),
                _ => None,
            })
            .flatten()
            .filter_map(|w| match w.resource {
                DescriptorResourceRef::Sampler(s) if w.set == 2 => Some((w.binding, s.address_v)),
                _ => None,
            })
            .collect()
    };

    for obj in [
        draw.cmd,
        draw.alloc,
        draw.queue,
        draw.pso,
        draw.rtv_heap,
        draw.rt,
        samp_heap,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
    writes
}

#[test]
fn sampler_slot_limit_truncates_and_zero_sampler_limit_emits_no_samplers() {
    assert_eq!(
        run_sampler_limit_draw(2, true),
        vec![
            (0, SamplerAddressMode::Repeat),
            (1, SamplerAddressMode::MirroredRepeat),
        ]
    );
    assert_eq!(
        run_sampler_limit_draw(2, false),
        vec![
            (0, SamplerAddressMode::Repeat),
            (1, SamplerAddressMode::MirroredRepeat),
        ]
    );
    assert_eq!(run_sampler_limit_draw(0, true), Vec::new());
    assert_eq!(run_sampler_limit_draw(0, false), Vec::new());
}
