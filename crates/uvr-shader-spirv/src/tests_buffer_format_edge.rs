// SPDX-License-Identifier: MIT

use spirv::Op;
use uvr_shader_core::{
    BufferFormatAccess, BufferFormatLayout, BufferNumericFormat, IrOp, IrType, ResourceRef,
    ScalarType, ValueId,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_buffer_format::{
    VIEW, compute_module, load, load_at, run, store, store_module, typed,
};
use crate::tests_compute_audit::validate_spirv;

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const ONE_F32: u32 = 0x3F80_0000;

fn assert_close(actual: u32, expected: f32) {
    let actual = f32::from_bits(actual);
    assert!((actual - expected).abs() <= 1e-5, "{actual} != {expected}");
}

#[test]
fn partial_component_stores_to_rgba16_preserve_unwritten_components_and_words() {
    let format = typed(BufferFormatLayout::Rgba16, BufferNumericFormat::Uint);
    let initial = [0xBBBB_AAAA, 0xDDDD_CCCC];
    let store_with = |components, registers: &[u32]| {
        let module = store_module(BufferFormatAccess::dwords(components), 0, registers);
        run(&module, 0, format, &initial)[&(0, VIEW)].clone()
    };
    assert_eq!(store_with(1, &[0x1111]), vec![0xBBBB_1111, 0xDDDD_CCCC]);
    assert_eq!(
        store_with(2, &[0x1111, 0x2222]),
        vec![0x2222_1111, 0xDDDD_CCCC]
    );
    assert_eq!(
        store_with(3, &[0x1111, 0x2222, 0x3333]),
        vec![0x2222_1111, 0xDDDD_3333]
    );
}

fn collect_module_ops(words: &[u32]) -> Vec<Op> {
    decode_spirv_module(words)
        .all_inst_iter()
        .map(|inst| inst.class.opcode)
        .collect()
}

#[test]
fn sub_dword_and_masked_stores_use_cas_loop_without_atomic_and_or() {
    let module = store_module(BufferFormatAccess::dwords(1), 2, &[0xAB]);
    let spirv = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(spirv) => spirv,
        Err(err) => panic!("sub-dword format store must emit: {err}"),
    };
    validate_spirv(&spirv.words);
    let ops = collect_module_ops(&spirv.words);
    assert!(ops.contains(&Op::AtomicCompareExchange));
    assert!(!ops.contains(&Op::AtomicAnd));
    assert!(!ops.contains(&Op::AtomicOr));

    let masked_module = compute_module(vec![
        val(0, U32_T, IrOp::Const { bits: 0 }),
        val(1, U32_T, IrOp::Const { bits: 0xFFFF_00FF }),
        val(2, U32_T, IrOp::Const { bits: 0x0000_AB00 }),
        void_op(IrOp::BufferMaskedStore {
            buffer: ResourceRef::Binding(VIEW),
            byte_offset: ValueId(0),
            clear_mask: ValueId(1),
            value: ValueId(2),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ]);
    let masked_spirv = match emit_via_registry(&masked_module, &target_wave32_max()) {
        Ok(spirv) => spirv,
        Err(err) => panic!("BufferMaskedStore must emit: {err}"),
    };
    validate_spirv(&masked_spirv.words);
    let masked_ops = collect_module_ops(&masked_spirv.words);
    assert!(masked_ops.contains(&Op::AtomicCompareExchange));
    assert!(!masked_ops.contains(&Op::AtomicAnd));
    assert!(!masked_ops.contains(&Op::AtomicOr));
    let mem = run(
        &masked_module,
        0,
        uvr_shader_core::BufferFormat::RAW,
        &[0x4433_2211],
    );
    assert_eq!(mem[&(0, VIEW)][0], 0x4433_AB11);
}

#[test]
fn nan_stores_zero_snorm16_and_preserve_r11g11b10_nan() {
    let nan = f32::NAN.to_bits();
    let neg_nan = 0xFFC0_0001;
    let snorm = store(
        2,
        0,
        typed(BufferFormatLayout::Rg16, BufferNumericFormat::Snorm),
        &[nan, neg_nan],
    );
    assert_eq!(snorm[0], 0);
    let sscaled = store(
        2,
        0,
        typed(BufferFormatLayout::Rg16, BufferNumericFormat::Sscaled),
        &[nan, neg_nan],
    );
    assert_eq!(sscaled[0], 0);
    let packed = store(
        3,
        0,
        typed(BufferFormatLayout::R11G11B10, BufferNumericFormat::Float),
        &[nan, neg_nan, nan],
    )[0];
    let r = packed & 0x7FF;
    let g = (packed >> 11) & 0x7FF;
    let b = (packed >> 22) & 0x3FF;
    assert_eq!(r >> 6, 0x1F);
    assert_ne!(r & 0x3F, 0);
    assert_eq!(g >> 6, 0x1F);
    assert_ne!(g & 0x3F, 0);
    assert_eq!(b >> 5, 0x1F);
    assert_ne!(b & 0x1F, 0);
}

#[test]
fn extended_dxgi_and_swizzled_buffer_formats_decode_and_encode() {
    use BufferFormatLayout::{
        A8, B4G4R4A4, B5G5R5A1, B5G6R5, Bgr10A2, Bgra8, Bgrx8, Rgb9E5, Rgba8,
    };
    use BufferNumericFormat::{Float, Srgb, Unorm};

    assert_eq!(
        load_at(
            BufferFormatAccess::dwords(4),
            1,
            typed(A8, Unorm),
            &[0x0000_FF00]
        ),
        vec![0, 0, 0, ONE_F32]
    );
    let a8_store = store_module(BufferFormatAccess::dwords(4), 2, &[0, 0, 0, ONE_F32]);
    assert_eq!(
        run(&a8_store, 0, typed(A8, Unorm), &[0x4433_2211])[&(0, VIEW)][0],
        0x44FF_2211
    );

    assert_eq!(
        load(4, typed(Bgrx8, Unorm), &[0x00FF_0000]),
        vec![ONE_F32, 0, 0, ONE_F32]
    );
    assert_eq!(
        load(4, typed(Bgr10A2, Unorm), &[0xC000_03FF]),
        vec![0, 0, ONE_F32, ONE_F32]
    );
    assert_eq!(
        load(4, typed(B5G6R5, Unorm), &[0x0000_F800]),
        vec![ONE_F32, 0, 0, ONE_F32]
    );
    assert_eq!(
        load(4, typed(B5G5R5A1, Unorm), &[0x0000_FC00]),
        vec![ONE_F32, 0, 0, ONE_F32]
    );
    assert_eq!(
        load(4, typed(B4G4R4A4, Unorm), &[0x0000_F0F0]),
        vec![0, ONE_F32, 0, ONE_F32]
    );

    let srgb_rgba = load(4, typed(Rgba8, Srgb), &[0x8000_80FF]);
    assert_eq!(srgb_rgba[0], ONE_F32);
    assert_close(
        srgb_rgba[1],
        ((128.0 / 255.0 + 0.055) / 1.055_f32).powf(2.4),
    );
    assert_eq!(srgb_rgba[2], 0);
    assert_close(srgb_rgba[3], 128.0 / 255.0);

    let srgb_bgra = load(4, typed(Bgra8, Srgb), &[0xFFFF_0000]);
    assert_eq!(srgb_bgra[0], ONE_F32);
    assert_eq!(srgb_bgra[1], 0);
    assert_eq!(srgb_bgra[2], 0);
    assert_eq!(srgb_bgra[3], ONE_F32);

    let rgb9e5_word = (16 << 27) | (128 << 18) | (64 << 9) | 256;
    let rgb9e5 = load(4, typed(Rgb9E5, Float), &[rgb9e5_word]);
    assert_eq!(
        rgb9e5,
        vec![
            1.0_f32.to_bits(),
            0.25_f32.to_bits(),
            0.5_f32.to_bits(),
            ONE_F32
        ]
    );
}

#[test]
fn branchless_format_stores_keep_float_to_int_conversions_in_range() {
    use BufferFormatLayout::{Rgba8, Rgba16, Rgba32};
    use BufferNumericFormat::{Float, Snorm, Sscaled, Uint};

    let minus_one = (-1.0_f32).to_bits();
    let huge = 1.0e10_f32.to_bits();

    assert_eq!(
        store(4, 0, typed(Rgba8, Snorm), &[minus_one; 4])[0],
        0x8181_8181
    );
    assert_eq!(
        store(4, 0, typed(Rgba16, Sscaled), &[minus_one; 4])[..2],
        [0xFFFF_FFFF, 0xFFFF_FFFF]
    );
    assert_eq!(
        store(4, 0, typed(Rgba32, Float), &[huge; 4]),
        vec![huge, huge, huge, huge]
    );
    assert_eq!(
        store(4, 0, typed(Rgba32, Uint), &[huge; 4]),
        vec![huge, huge, huge, huge]
    );
}
