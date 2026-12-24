// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{PixelFormat, RecordedGpuOp};
use uvr_runtime_core::ComDispatcher;

use super::{float_to_clear_color, uint_to_clear_color};
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_resource_heap_sync::setup_module;
use crate::tests_root_uma_and_upgrade::{create_heap, create_queue_alloc_cmd};

#[test]
fn converts_uint_and_float_values_for_unorm_f16_and_integer_formats() {
    let unorm = uint_to_clear_color(PixelFormat::Rgba8Unorm, [0, 255, 0x101, 512]);
    assert_eq!(unorm, [0.0, 1.0, 1.0 / 255.0, 0.0]);

    let half = uint_to_clear_color(PixelFormat::Rgba16Float, [0x3C00, 0xBC00, 0x3800, 0x0000]);
    assert_eq!(half, [1.0, -1.0, 0.5, 0.0]);

    let raw = [0xFFFF_FFFFu32, 0x1234_5678, 0, 7];
    let uint_bits = uint_to_clear_color(PixelFormat::Rgba32Uint, raw);
    assert_eq!(uint_bits.map(f32::to_bits), raw);

    let flt_to_uint = float_to_clear_color(PixelFormat::Rgba32Uint, [-5.0, 42.9, 0.0, f32::NAN]);
    assert_eq!(flt_to_uint.map(f32::to_bits), [0, 42, 0, 0]);
    let signed_from_float =
        float_to_clear_color(PixelFormat::Rgba32Sint, [-5.9, 12.1, 0.0, f32::NAN]);
    assert_eq!(
        signed_from_float.map(|f| f.to_bits().cast_signed()),
        [-5, 12, 0, 0]
    );
}

#[test]
fn integer_clear_values_saturate_at_both_ends_of_the_target_range() {
    let ends = [f32::INFINITY, 4_294_967_295.0, f32::NEG_INFINITY, f32::NAN];
    assert_eq!(
        float_to_clear_color(PixelFormat::R32Uint, ends).map(f32::to_bits),
        [u32::MAX, u32::MAX, 0, 0]
    );
    assert_eq!(
        float_to_clear_color(PixelFormat::R32Sint, ends).map(|v| v.to_bits().cast_signed()),
        [i32::MAX, i32::MAX, i32::MIN, 0]
    );
    assert_eq!(
        float_to_clear_color(PixelFormat::R32Float, ends).map(f32::to_bits),
        ends.map(f32::to_bits)
    );
}

fn submitted_clear_bits(format: u32, color: [f32; 4]) -> [u32; 4] {
    let (module, mock, dev) = setup_module();
    let target = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(16, 16, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let (rtv_heap, rtv_cpu, _) = create_heap(&module, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let target_proxy = make_proxy(ComInterfaceId::D3D12Resource, target.handle);
    ok_slot(
        &module,
        dev,
        20,
        &[ptr_u64(&raw const target_proxy), 0, rtv_cpu],
    );
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, None);
    ok_slot(&module, cmd, 52, &[rtv_cpu, ptr_u64(color.as_ptr()), 0, 0]);
    ok_slot(&module, cmd, 9, &[]);
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(&module, queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let ops = mock.take_submitted_ops();
    for obj in [cmd, alloc, queue, rtv_heap, target, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    match ops.as_slice() {
        [RecordedGpuOp::ClearColorImage(op)] => op.color.map(f32::to_bits),
        other => panic!("expected one color clear, got {other:?}"),
    }
}

#[test]
fn render_target_clears_reach_the_gpu_converted_exactly_once() {
    let far = [f32::INFINITY, 7.0, 0.0, 1.0];
    assert_eq!(submitted_clear_bits(42, far), [u32::MAX, 7, 0, 1]);
    assert_eq!(submitted_clear_bits(41, far), far.map(f32::to_bits));
}

#[test]
fn narrow_integer_clear_values_clamp_to_target_format_bit_width() {
    assert_eq!(
        float_to_clear_color(PixelFormat::R8Uint, [300.0, -5.0, 255.0, 42.9]).map(f32::to_bits),
        [255, 0, 255, 42]
    );
    assert_eq!(
        float_to_clear_color(PixelFormat::Rgba8Uint, [300.0, 1000.0, 0.0, 256.0]).map(f32::to_bits),
        [255, 255, 0, 255]
    );
    assert_eq!(
        float_to_clear_color(PixelFormat::R16Uint, [70_000.0, -1.0, 65_535.0, 12.0])
            .map(f32::to_bits),
        [65_535, 0, 65_535, 12]
    );
    assert_eq!(
        float_to_clear_color(PixelFormat::Rgb10A2Uint, [2000.0, 1024.0, 500.0, 9.0])
            .map(f32::to_bits),
        [1023, 1023, 500, 3]
    );
    assert_eq!(
        float_to_clear_color(PixelFormat::R8Sint, [200.0, -200.0, 127.0, -128.0])
            .map(|v| v.to_bits().cast_signed()),
        [127, -128, 127, -128]
    );
    assert_eq!(
        float_to_clear_color(
            PixelFormat::R16Sint,
            [40_000.0, -40_000.0, 32_767.0, -32_768.0]
        )
        .map(|v| v.to_bits().cast_signed()),
        [32_767, -32_768, 32_767, -32_768]
    );
}

#[test]
fn uint_clear_values_mask_to_target_format_bit_width() {
    assert_eq!(
        uint_to_clear_color(PixelFormat::R8Uint, [0x1FF, 0x100, 0x2AB, 0x42]).map(f32::to_bits),
        [0xFF, 0x00, 0xAB, 0x42]
    );
    assert_eq!(
        uint_to_clear_color(PixelFormat::Rgba8Uint, [0x301, 0x1FF, 0x800, 0xFF]).map(f32::to_bits),
        [0x01, 0xFF, 0x00, 0xFF]
    );
    assert_eq!(
        uint_to_clear_color(PixelFormat::R16Uint, [0x1_FFFF, 0x1_0000, 0x2_1234, 7])
            .map(f32::to_bits),
        [0xFFFF, 0, 0x1234, 7]
    );
    assert_eq!(
        uint_to_clear_color(PixelFormat::Rgb10A2Uint, [0x401, 0x7FF, 0x3FF, 0x7]).map(f32::to_bits),
        [1, 1023, 1023, 3]
    );
    assert_eq!(
        uint_to_clear_color(PixelFormat::R8Sint, [0x1FF, 0x180, 0x17F, 0])
            .map(|v| v.to_bits().cast_signed()),
        [-1, -128, 127, 0]
    );
    assert_eq!(
        uint_to_clear_color(PixelFormat::R16Sint, [0x1_FFFF, 0x1_8000, 0x1_7FFF, 0])
            .map(|v| v.to_bits().cast_signed()),
        [-1, -32_768, 32_767, 0]
    );
}
