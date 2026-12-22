// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{IrModule, IrOp, ResourceKind, verify_module};

use crate::opcodes::SOPP_OP_ENDPGM;
use crate::tests_buffer_idxen::{
    BufferEnc, SOFFSET_INLINE_ZERO, fixed_binding, lift_vertex, mtbuf, mubuf, sopp,
};
use crate::tests_exec_waterfall::mubuf_store_dword;
use crate::tests_ir_eval::{as_u32, eval_module_with_buffer, stored, vop1_mov_lit};

const FMT_8_UINT: u8 = 5;
const FMT_16_FLOAT: u8 = 13;
const FMT_8_8_UNORM: u8 = 14;
const FMT_32_FLOAT: u8 = 22;
const FMT_16_16_UNORM: u8 = 23;
const FMT_16_16_SNORM: u8 = 24;
const FMT_16_16_USCALED: u8 = 25;
const FMT_16_16_UINT: u8 = 27;
const FMT_16_16_SINT: u8 = 28;
const FMT_16_16_FLOAT: u8 = 29;
const FMT_10_11_11_FLOAT: u8 = 36;
const FMT_2_10_10_10_UNORM: u8 = 50;
const FMT_8_8_8_8_UNORM: u8 = 56;
const FMT_8_8_8_8_SNORM: u8 = 57;
const FMT_8_8_8_8_UINT: u8 = 60;
const FMT_8_8_8_8_SINT: u8 = 61;
const FMT_16_16_16_16_UINT: u8 = 69;
const FMT_16_16_16_16_FLOAT: u8 = 71;

const SOURCE: u16 = 0x40;
const RESULTS: u16 = 0x100;
const ONE_F32: u32 = 0x3F80_0000;
const MINUS_ONE_F32: u32 = 0xBF80_0000;

const fn typed_access(op: u8, offset: u16) -> BufferEnc {
    BufferEnc {
        op,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset,
        offen: false,
        idxen: false,
    }
}

fn lift(words: &[u32]) -> IrModule {
    let module = lift_vertex(words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
    if let Err(err) = verify_module(&module) {
        panic!("lifted module failed IR verification: {err:?}");
    }
    module
}

fn load_registers(op: u8, format: u8, offset: u16, memory: &[u32], registers: u8) -> Vec<u32> {
    let mut words = mtbuf(typed_access(op, offset), format).to_vec();
    for register in 0..registers {
        words.extend(mubuf_store_dword(
            4 + register,
            RESULTS + u16::from(register) * 4,
        ));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let buffer: BTreeMap<u32, u32> = (0u32..)
        .map(|word| u32::from(SOURCE) + word * 4)
        .zip(memory.iter().copied())
        .collect();
    let (stores, _) = eval_module_with_buffer(&lift(&words), buffer);
    (0..registers)
        .map(|register| {
            as_u32(stored(
                &stores,
                u32::from(RESULTS) + u32::from(register) * 4,
            ))
        })
        .collect()
}

fn load_xyzw(format: u8, memory: &[u32]) -> Vec<u32> {
    load_registers(3, format, SOURCE, memory, 4)
}

fn store_registers(op: u8, format: u8, offset: u16, registers: &[u32], memory: &[u32]) -> Vec<u32> {
    let mut words: Vec<u32> = (4u8..)
        .zip(registers)
        .flat_map(|(vgpr, &value)| vop1_mov_lit(vgpr, value))
        .collect();
    words.extend(mtbuf(typed_access(op, offset), format));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let addresses: Vec<u32> = (0u32..)
        .map(|word| u32::from(SOURCE) + word * 4)
        .take(memory.len())
        .collect();
    let buffer = addresses
        .iter()
        .copied()
        .zip(memory.iter().copied())
        .collect();
    let (_, after) = eval_module_with_buffer(&lift(&words), buffer);
    addresses.iter().map(|address| after[address]).collect()
}

fn assert_close(actual: u32, expected: f32) {
    let actual = f32::from_bits(actual);
    assert!(
        (actual - expected).abs() <= f32::EPSILON,
        "{actual} != {expected}"
    );
}

#[test]
fn integer_formats_extract_fields_and_fill_missing_components() {
    assert_eq!(
        load_xyzw(FMT_16_16_UINT, &[0xBEEF_1234]),
        vec![0x1234, 0xBEEF, 0, 1]
    );
    assert_eq!(
        load_xyzw(FMT_16_16_SINT, &[0xFFFF_7FFF]),
        vec![0x7FFF, u32::MAX, 0, 1]
    );
    assert_eq!(
        load_xyzw(FMT_8_8_8_8_UINT, &[0x0403_02FF]),
        vec![0xFF, 2, 3, 4]
    );
    assert_eq!(
        load_xyzw(FMT_8_8_8_8_SINT, &[0x7F80_01FF]),
        vec![u32::MAX, 1, 0xFFFF_FF80, 0x7F]
    );
    assert_eq!(
        load_xyzw(FMT_16_16_16_16_UINT, &[0x0002_0001, 0xFFFF_0003]),
        vec![1, 2, 3, 0xFFFF]
    );
}

#[test]
fn normalized_formats_scale_to_exact_end_points() {
    assert_eq!(
        load_xyzw(FMT_16_16_SNORM, &[0x8001_7FFF]),
        vec![ONE_F32, MINUS_ONE_F32, 0, ONE_F32]
    );
    assert_eq!(
        load_xyzw(FMT_16_16_SNORM, &[0x0000_8000]),
        vec![MINUS_ONE_F32, 0, 0, ONE_F32]
    );
    assert_eq!(
        load_xyzw(FMT_16_16_UNORM, &[0x0000_FFFF]),
        vec![ONE_F32, 0, 0, ONE_F32]
    );
    assert_eq!(
        load_xyzw(FMT_8_8_8_8_SNORM, &[0x0081_807F]),
        vec![ONE_F32, MINUS_ONE_F32, MINUS_ONE_F32, 0]
    );
    let unorm8 = load_xyzw(FMT_8_8_8_8_UNORM, &[0xFF80_0033]);
    assert_close(unorm8[0], 0.2);
    assert_eq!(unorm8[1], 0);
    assert_close(unorm8[2], 128.0 / 255.0);
    assert_eq!(unorm8[3], ONE_F32);
    let packed = load_xyzw(FMT_2_10_10_10_UNORM, &[(3 << 30) | (512 << 20) | 1023]);
    assert_eq!(packed[0], ONE_F32);
    assert_eq!(packed[1], 0);
    assert_close(packed[2], 512.0 / 1023.0);
    assert_eq!(packed[3], ONE_F32);
}

#[test]
fn float_formats_widen_to_single_precision() {
    assert_eq!(
        load_xyzw(FMT_16_16_FLOAT, &[0xC000_3C00]),
        vec![ONE_F32, (-2.0_f32).to_bits(), 0, ONE_F32]
    );
    assert_eq!(
        load_xyzw(FMT_16_16_16_16_FLOAT, &[0x3800_3C00, 0x0000_4200]),
        vec![ONE_F32, 0.5_f32.to_bits(), 3.0_f32.to_bits(), 0]
    );
    let one_11 = 0x3C0;
    let half_11 = 0x380;
    let two_10 = 0x200;
    assert_eq!(
        load_xyzw(
            FMT_10_11_11_FLOAT,
            &[one_11 | (half_11 << 11) | (two_10 << 22)]
        ),
        vec![ONE_F32, 0.5_f32.to_bits(), 2.0_f32.to_bits(), ONE_F32]
    );
    assert_eq!(
        load_xyzw(FMT_32_FLOAT, &[0x4049_0FDB]),
        vec![0x4049_0FDB, 0, 0, ONE_F32]
    );
    assert_eq!(
        load_xyzw(FMT_16_16_USCALED, &[0x0007_0003]),
        vec![3.0_f32.to_bits(), 7.0_f32.to_bits(), 0, ONE_F32]
    );
}

#[test]
fn sub_dword_elements_are_read_at_their_byte_address() {
    let memory = [0x4433_2211, 0x8877_6655];
    for (byte, expected) in [(0, 0x11), (1, 0x22), (3, 0x44), (6, 0x77)] {
        assert_eq!(
            load_registers(0, FMT_8_UINT, SOURCE + byte, &memory, 1),
            vec![expected]
        );
    }
    assert_eq!(
        load_registers(0, FMT_16_FLOAT, SOURCE + 2, &[0x3C00_0000], 1),
        vec![ONE_F32]
    );
}

#[test]
fn half_register_loads_pack_two_converted_components() {
    assert_eq!(
        load_registers(11, FMT_8_8_8_8_UINT, SOURCE, &[0x0403_02FF], 2),
        vec![0x0002_00FF, 0x0004_0003]
    );
    assert_eq!(
        load_registers(11, FMT_16_16_SNORM, SOURCE, &[0x8001_7FFF], 2),
        vec![0xBC00_3C00, 0x3C00_0000]
    );
}

#[test]
fn stores_pack_components_back_into_the_format() {
    let f = f32::to_bits;
    for (format, registers, expected) in [
        (FMT_16_16_UINT, vec![0x1234, 0xBEEF, 9, 9], 0xBEEF_1234),
        (FMT_16_16_UINT, vec![0x1_0000, 1, 0, 0], 0x0001_FFFF),
        (
            FMT_16_16_SINT,
            vec![u32::MAX, 0x7FFF_FFFF, 0, 0],
            0x7FFF_FFFF,
        ),
        (FMT_16_16_SNORM, vec![f(1.0), f(-2.0), 0, 0], 0x8001_7FFF),
        (FMT_16_16_FLOAT, vec![f(1.0), f(-2.0), 0, 0], 0xC000_3C00),
        (
            FMT_8_8_8_8_UNORM,
            vec![f(0.2), f(-1.0), f(2.0), f(1.0)],
            0xFFFF_0033,
        ),
        (FMT_8_8_8_8_UINT, vec![1, 2, 3, 0x1FF], 0xFF03_0201),
        (
            FMT_2_10_10_10_UNORM,
            vec![f(1.0), 0, f(1.0), f(1.0)],
            0xFFF0_03FF,
        ),
        (
            FMT_10_11_11_FLOAT,
            vec![f(1.0), f(0.5), f(2.0), 0],
            0x3C0 | (0x380 << 11) | (0x200 << 22),
        ),
    ] {
        assert_eq!(
            store_registers(7, format, SOURCE, &registers, &[0x5555_5555, 0xAAAA_AAAA]),
            vec![expected, 0xAAAA_AAAA],
            "format {format}"
        );
    }
    assert_eq!(
        store_registers(7, FMT_16_16_16_16_UINT, SOURCE, &[1, 2, 3, 4], &[0, 0]),
        vec![0x0002_0001, 0x0004_0003]
    );
}

#[test]
fn half_register_stores_unpack_both_components() {
    assert_eq!(
        store_registers(13, FMT_16_16_SNORM, SOURCE, &[0xBC00_3C00], &[0]),
        vec![0x8001_7FFF]
    );
    assert_eq!(
        store_registers(13, FMT_16_16_SINT, SOURCE, &[0xFFFE_0003], &[0]),
        vec![0xFFFE_0003]
    );
}

#[test]
fn sub_dword_stores_leave_neighbouring_bytes_untouched() {
    assert_eq!(
        store_registers(4, FMT_8_UINT, SOURCE + 2, &[0xAB], &[0x4433_2211]),
        vec![0x44AB_2211]
    );
    let half = 0.5_f32.to_bits();
    assert_eq!(
        store_registers(
            5,
            FMT_8_8_UNORM,
            SOURCE + 2,
            &[ONE_F32, half],
            &[0x4433_2211]
        ),
        vec![0x80FF_2211]
    );
}

#[test]
fn typed_loads_fetch_only_the_words_the_format_occupies() {
    for (format, fetched) in [
        (FMT_16_16_SNORM, 1),
        (FMT_8_8_8_8_UNORM, 1),
        (FMT_16_16_16_16_UINT, 2),
    ] {
        let mut words = mtbuf(typed_access(3, SOURCE), format).to_vec();
        for register in 0..4 {
            words.extend(mubuf_store_dword(4 + register, u16::from(register) * 4));
        }
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift(&words);
        let loads = module.blocks[0]
            .instructions
            .iter()
            .filter(|inst| matches!(inst.op, IrOp::BufferLoad { .. }))
            .count();
        assert_eq!(loads, fetched, "format {format}");
    }
}

#[test]
fn partial_component_stores_preserve_unwritten_components_and_words() {
    let initial = [0xBBBB_AAAA, 0xDDDD_CCCC];
    assert_eq!(
        store_registers(4, FMT_16_16_16_16_UINT, SOURCE, &[0x1111], &initial),
        vec![0xBBBB_1111, 0xDDDD_CCCC]
    );
    assert_eq!(
        store_registers(5, FMT_16_16_16_16_UINT, SOURCE, &[0x1111, 0x2222], &initial),
        vec![0x2222_1111, 0xDDDD_CCCC]
    );
    assert_eq!(
        store_registers(
            6,
            FMT_16_16_16_16_UINT,
            SOURCE,
            &[0x1111, 0x2222, 0x3333],
            &initial
        ),
        vec![0x2222_1111, 0xDDDD_3333]
    );
}

#[test]
fn nan_stores_zero_snorm_and_preserve_r11g11b10_nan() {
    let nan = f32::NAN.to_bits();
    let neg_nan = 0xFFC0_0001;
    assert_eq!(
        store_registers(5, FMT_16_16_SNORM, SOURCE, &[nan, neg_nan], &[0x5555_5555]),
        vec![0]
    );
    let packed = store_registers(6, FMT_10_11_11_FLOAT, SOURCE, &[nan, neg_nan, nan], &[0])[0];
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
fn mubuf_sub_dword_stores_preserve_neighbouring_bytes_via_masked_store() {
    for (op, offset, value, expected) in [
        (0x18, SOURCE + 1, 0xAB, 0x4433_AB11),
        (0x18, SOURCE + 3, 0xCD, 0xCD33_2211),
        (0x1A, SOURCE + 2, 0xBEEF, 0xBEEF_2211),
        (0x1A, SOURCE, 0xCAFE, 0x4433_CAFE),
    ] {
        let mut words = vop1_mov_lit(4, value).to_vec();
        words.extend(mubuf(typed_access(op, offset)));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift(&words);
        let masked = module.blocks[0]
            .instructions
            .iter()
            .filter(|inst| matches!(inst.op, IrOp::BufferMaskedStore { .. }))
            .count();
        assert_eq!(masked, 1, "op {op:#x}");
        let buffer = BTreeMap::from([(u32::from(SOURCE), 0x4433_2211)]);
        let (_, after) = eval_module_with_buffer(&module, buffer);
        assert_eq!(
            after[&u32::from(SOURCE)],
            expected,
            "op {op:#x} off {offset}"
        );
    }
}
