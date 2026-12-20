// SPDX-License-Identifier: MIT

use uvr_bridge_abi::clear_com_vtables;
use uvr_gfx_core::{CompareOp, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12ConsoleSamplerDesc, D3D12SamplerDesc,
    descriptor_increment_size,
};
use crate::descriptor_mem::{SamplerSlotState, read_heap_slot_sampler};
use crate::error::HRESULT_E_INVALIDARG;
use crate::guids::IID_ID3D12DEVICE;
use crate::sampler_decode::decode_console_sampler_desc;
use crate::tests::{create_device_with_iid, ptr_u64};
use crate::tests_samplers::{create_live_sampler_heap, ok_live};

const fn base_console_desc() -> D3D12ConsoleSamplerDesc {
    D3D12ConsoleSamplerDesc {
        filter_reduction: 0,
        mag_filter: 1,
        min_filter: 1,
        mip_filter: 2,
        z_filter: 2,
        mip_lod_bias: 0.0,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        min_lod: 0.0,
        max_lod: 12.0,
        border_color: 0,
        comparison_func: 0,
        max_anisotropy: 1,
    }
}

const fn expected_trilinear_clamp() -> SamplerDesc {
    SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Linear,
        mipmap_mode: SamplerFilter::Linear,
        address_u: SamplerAddressMode::ClampToEdge,
        address_v: SamplerAddressMode::ClampToEdge,
        address_w: SamplerAddressMode::ClampToEdge,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 12.0f32.to_bits(),
        border_color: SamplerBorderColor::TransparentBlack,
    }
}

const fn console_sampler_cases() -> [(D3D12ConsoleSamplerDesc, SamplerDesc); 5] {
    [
        (base_console_desc(), expected_trilinear_clamp()),
        (
            D3D12ConsoleSamplerDesc {
                mag_filter: 2,
                min_filter: 2,
                mip_filter: 1,
                z_filter: 1,
                address_u: 1,
                address_v: 1,
                address_w: 1,
                ..base_console_desc()
            },
            SamplerDesc {
                mag_filter: SamplerFilter::Nearest,
                min_filter: SamplerFilter::Nearest,
                mipmap_mode: SamplerFilter::Nearest,
                address_u: SamplerAddressMode::Repeat,
                address_v: SamplerAddressMode::Repeat,
                address_w: SamplerAddressMode::Repeat,
                ..expected_trilinear_clamp()
            },
        ),
        (
            D3D12ConsoleSamplerDesc {
                mip_filter: 1,
                ..base_console_desc()
            },
            SamplerDesc {
                mipmap_mode: SamplerFilter::Nearest,
                ..expected_trilinear_clamp()
            },
        ),
        (
            D3D12ConsoleSamplerDesc {
                mag_filter: 3,
                min_filter: 3,
                address_u: 1,
                address_v: 1,
                address_w: 1,
                max_anisotropy: 8,
                ..base_console_desc()
            },
            SamplerDesc {
                address_u: SamplerAddressMode::Repeat,
                address_v: SamplerAddressMode::Repeat,
                address_w: SamplerAddressMode::Repeat,
                anisotropy_enable: true,
                max_anisotropy: 8,
                ..expected_trilinear_clamp()
            },
        ),
        (
            D3D12ConsoleSamplerDesc {
                filter_reduction: 1,
                comparison_func: 4,
                ..base_console_desc()
            },
            SamplerDesc {
                compare_op: Some(CompareOp::LessOrEqual),
                ..expected_trilinear_clamp()
            },
        ),
    ]
}

fn read_live_slot(
    module: &D3D12XModule,
    heap_handle: u64,
    cpu_handle: u64,
) -> Option<SamplerSlotState> {
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(heap_state) = tables.descriptor_heaps.get(&heap_handle) else {
        panic!("missing sampler descriptor heap state");
    };
    read_heap_slot_sampler(heap_state, cpu_handle, true)
}

#[test]
fn decodes_console_sampler_filter_address_anisotropy_and_comparison_modes() {
    for (raw, expected) in console_sampler_cases() {
        assert_eq!(decode_console_sampler_desc(&raw), Some(expected));
    }

    let aniso_16x = D3D12ConsoleSamplerDesc {
        mag_filter: 3,
        min_filter: 3,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        max_anisotropy: 16,
        ..base_console_desc()
    };
    assert_eq!(
        decode_console_sampler_desc(&aniso_16x),
        Some(SamplerDesc {
            address_u: SamplerAddressMode::Repeat,
            address_v: SamplerAddressMode::Repeat,
            address_w: SamplerAddressMode::Repeat,
            anisotropy_enable: true,
            max_anisotropy: 16,
            ..expected_trilinear_clamp()
        })
    );

    let cmp_border = D3D12ConsoleSamplerDesc {
        filter_reduction: 1,
        mip_filter: 1,
        z_filter: 1,
        mip_lod_bias: -0.5,
        address_u: 4,
        address_v: 4,
        address_w: 4,
        min_lod: 0.5,
        border_color: 2,
        comparison_func: 4,
        ..base_console_desc()
    };
    assert_eq!(
        decode_console_sampler_desc(&cmp_border),
        Some(SamplerDesc {
            mipmap_mode: SamplerFilter::Nearest,
            address_u: SamplerAddressMode::ClampToBorder,
            address_v: SamplerAddressMode::ClampToBorder,
            address_w: SamplerAddressMode::ClampToBorder,
            mip_lod_bias_bits: (-0.5f32).to_bits(),
            compare_op: Some(CompareOp::LessOrEqual),
            min_lod_bits: 0.5f32.to_bits(),
            border_color: SamplerBorderColor::OpaqueWhite,
            ..expected_trilinear_clamp()
        })
    );

    for bad_func in [0u32, 9] {
        let invalid = D3D12ConsoleSamplerDesc {
            filter_reduction: 1,
            comparison_func: bad_func,
            ..base_console_desc()
        };
        assert_eq!(decode_console_sampler_desc(&invalid), None);
    }
}

#[test]
fn console_sampler_handles_no_mip_min_max_reduction_and_rejects_out_of_range() {
    let no_mip = D3D12ConsoleSamplerDesc {
        mag_filter: 0,
        min_filter: 0,
        mip_filter: 0,
        z_filter: 0,
        min_lod: 1.5,
        max_lod: 12.0,
        ..base_console_desc()
    };
    assert_eq!(
        decode_console_sampler_desc(&no_mip),
        Some(SamplerDesc {
            mag_filter: SamplerFilter::Nearest,
            min_filter: SamplerFilter::Nearest,
            mipmap_mode: SamplerFilter::Nearest,
            min_lod_bits: 1.5f32.to_bits(),
            max_lod_bits: 1.5f32.to_bits(),
            ..expected_trilinear_clamp()
        })
    );

    for reduction in [2u32, 3] {
        let min_max = D3D12ConsoleSamplerDesc {
            filter_reduction: reduction,
            ..base_console_desc()
        };
        assert_eq!(
            decode_console_sampler_desc(&min_max),
            Some(expected_trilinear_clamp())
        );
    }

    for invalid in [
        D3D12ConsoleSamplerDesc {
            filter_reduction: 4,
            ..base_console_desc()
        },
        D3D12ConsoleSamplerDesc {
            mag_filter: 4,
            ..base_console_desc()
        },
        D3D12ConsoleSamplerDesc {
            min_filter: 4,
            ..base_console_desc()
        },
        D3D12ConsoleSamplerDesc {
            mip_filter: 3,
            ..base_console_desc()
        },
        D3D12ConsoleSamplerDesc {
            z_filter: 3,
            ..base_console_desc()
        },
    ] {
        assert_eq!(decode_console_sampler_desc(&invalid), None);
    }
}

#[test]
fn device_slot_61_and_slot_22_write_distinct_abi_samplers_to_live_heap() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    ));
    let Ok(inc_usize) = usize::try_from(inc) else {
        panic!("descriptor increment overflow");
    };
    let Ok(heap_mem) = GuestBuffer::new_zeroed(6 * inc_usize) else {
        panic!("sampler heap buffer alloc failed");
    };
    let (heap, host_start, _) = create_live_sampler_heap(&module, dev, 6, &heap_mem);

    let cases = console_sampler_cases();
    for (idx, (raw, _)) in cases.iter().enumerate() {
        let Ok(idx_u64) = u64::try_from(idx) else {
            panic!("case index overflow");
        };
        ok_live(
            &module,
            dev,
            61,
            &[ptr_u64(raw), host_start + idx_u64 * inc],
        );
    }

    let pc_sampler = D3D12SamplerDesc {
        filter: 0x15,
        address_u: 2,
        address_v: 4,
        address_w: 5,
        mip_lod_bias: 0.25,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: [1.0, 1.0, 1.0, 1.0],
        min_lod: 1.0,
        max_lod: 6.0,
    };
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const pc_sampler), host_start + 5 * inc],
    );

    let invalid_cmp = D3D12ConsoleSamplerDesc {
        filter_reduction: 1,
        comparison_func: 9,
        ..base_console_desc()
    };
    let invalid_outcome = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        61,
        &[ptr_u64(&raw const invalid_cmp), host_start],
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: None,
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(invalid_res) = invalid_outcome else {
        panic!("unexpected callback on slot 61 invalid compare func");
    };
    assert_eq!(invalid_res.return_value, HRESULT_E_INVALIDARG);

    for (idx, (_, expected)) in cases.into_iter().enumerate() {
        let Ok(idx_u64) = u64::try_from(idx) else {
            panic!("case index overflow");
        };
        assert_eq!(
            read_live_slot(&module, heap.handle, host_start + idx_u64 * inc),
            Some(SamplerSlotState::Valid(expected))
        );
    }

    let expected_pc = SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Linear,
        mipmap_mode: SamplerFilter::Linear,
        address_u: SamplerAddressMode::MirroredRepeat,
        address_v: SamplerAddressMode::ClampToBorder,
        address_w: SamplerAddressMode::MirrorClampToEdge,
        mip_lod_bias_bits: 0.25f32.to_bits(),
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 1.0f32.to_bits(),
        max_lod_bits: 6.0f32.to_bits(),
        border_color: SamplerBorderColor::OpaqueWhite,
    };
    assert_eq!(
        read_live_slot(&module, heap.handle, host_start + 5 * inc),
        Some(SamplerSlotState::Valid(expected_pc))
    );

    for obj in [heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
