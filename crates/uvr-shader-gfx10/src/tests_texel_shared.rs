// SPDX-License-Identifier: MIT

use uvr_shader_core::ScalarType;

use crate::opcodes::{
    VOP_ADD_NC_U32, VOP_CVT_F16_F32, VOP_MOV_B32, VOP_MUL_F32, VOP_SUB_NC_U32, VOP3_BFE_I32,
};
use crate::tests_exec_waterfall::vop1;
use crate::tests_image_dim::mimg;
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_texel_writes::{
    DIM_2D, V2, V3, VALUE, inline, mubuf_load_dword, store_dword, stored_scalar,
};
use crate::tests_vop3_ops::vop3;

const DS_ADD_U32: u8 = 0x00;
const DS_SUB_U32: u8 = 0x01;
const DS_INC_U32: u8 = 0x03;
const DS_MIN_I32: u8 = 0x05;
const DS_MAX_I32: u8 = 0x06;
const DS_MIN_U32: u8 = 0x07;
const DS_MAX_U32: u8 = 0x08;
const DS_AND_B32: u8 = 0x09;
const DS_OR_B32: u8 = 0x0A;
const DS_XOR_B32: u8 = 0x0B;
const DS_WRITE_B32: u8 = 0x0D;
const DS_CMPST_B32: u8 = 0x10;
const DS_MAX_F32: u8 = 0x13;
const DS_WRITE_B16: u8 = 0x1F;
const DS_OR_RTN_B32: u8 = 0x2A;
const DS_READ_B32: u8 = 0x36;
const MUBUF_STORE_DWORD: u32 = 0x1C;
const MIMG_LOAD: u8 = 0x00;

const TILE: u8 = 0;
const OTHER_TILE: u8 = 1;
const ZERO: u8 = 12;
const DATA: u8 = 5;
const FLOAT_DATA: u8 = 6;
const INIT: u8 = 7;

const fn vgpr(register: u8) -> u16 {
    256 + register as u16
}

fn ds(op: u8, (addr, offset): (u8, u16), data: u8, vdst: u8) -> [u32; 2] {
    let [data1, data0] = [u32::from(data), u32::from(data)];
    [
        (0x36 << 26) | (u32::from(op) << 18) | u32::from(offset),
        (u32::from(vdst) << 24) | (data1 << 16) | (data0 << 8) | u32::from(addr),
    ]
}

fn stored_after(accesses: &[[u32; 2]]) -> ScalarType {
    let mut words = vec![vop1(VOP_MOV_B32, ZERO, inline(0))];
    words.extend(mubuf_load_dword(DATA));
    words.extend(vop3(VOP_MUL_F32, FLOAT_DATA, [V2, V3, 0], 0, 0));
    words.extend(vop1_mov_lit(INIT, 0xFFFF));
    words.extend(accesses.iter().flatten());
    stored_scalar(&words, store_dword())
}

fn read(cell: (u8, u16)) -> [u32; 2] {
    ds(DS_READ_B32, cell, 0, VALUE)
}

#[test]
fn groupshared_integer_atomics_type_the_stored_image() {
    for cell in [(ZERO, 0), (ZERO, 48), (TILE, 0), (TILE, 48)] {
        for (op, expected) in [
            (DS_ADD_U32, ScalarType::U32),
            (DS_SUB_U32, ScalarType::U32),
            (DS_INC_U32, ScalarType::U32),
            (DS_AND_B32, ScalarType::U32),
            (DS_OR_B32, ScalarType::U32),
            (DS_XOR_B32, ScalarType::U32),
            (DS_MIN_U32, ScalarType::U32),
            (DS_MAX_U32, ScalarType::U32),
            (DS_MIN_I32, ScalarType::I32),
            (DS_MAX_I32, ScalarType::I32),
        ] {
            for init in [INIT, ZERO] {
                let scalar = stored_after(&[
                    ds(DS_WRITE_B32, cell, init, 0),
                    ds(op, cell, DATA, 0),
                    read(cell),
                ]);
                assert_eq!(scalar, expected, "op {op:#x} cell {cell:?} init v{init}");
            }
        }
    }
}

#[test]
fn values_returned_by_groupshared_atomics_type_the_stored_image() {
    let returned = ds(DS_OR_RTN_B32, (TILE, 4), DATA, VALUE);
    assert_eq!(stored_after(&[returned]), ScalarType::U32);
}

#[test]
fn integers_copied_through_groupshared_memory_keep_their_type() {
    let field = vop3(
        VOP3_BFE_I32,
        FLOAT_DATA,
        [vgpr(DATA), inline(4), inline(8)],
        0,
        0,
    );
    let scalar = stored_after(&[
        field,
        ds(DS_WRITE_B32, (TILE, 4), FLOAT_DATA, 0),
        read((TILE, 4)),
    ]);
    assert_eq!(scalar, ScalarType::I32);
}

#[test]
fn equal_addresses_match_however_the_offset_is_added() {
    const BASE: u8 = 9;
    let shifted = |op, amount| vop3(op, BASE, [vgpr(TILE), inline(amount), 0], 0, 0);
    for (moved_base, moved_offset) in [
        (shifted(VOP_ADD_NC_U32, 16), 32),
        (shifted(VOP_SUB_NC_U32, 16), 64),
    ] {
        let scalar = stored_after(&[
            ds(DS_OR_B32, (TILE, 48), DATA, 0),
            moved_base,
            read((BASE, moved_offset)),
        ]);
        assert_eq!(scalar, ScalarType::U32, "offset {moved_offset}");
    }
}

#[test]
fn groupshared_float_bits_keep_the_stored_image_float() {
    let cell = (TILE, 16);
    for (name, mut accesses) in [
        (
            "unsigned minimum",
            vec![
                ds(DS_WRITE_B32, cell, INIT, 0),
                ds(DS_MIN_U32, cell, FLOAT_DATA, 0),
            ],
        ),
        (
            "unsigned maximum",
            vec![ds(DS_MAX_U32, cell, FLOAT_DATA, 0)],
        ),
        ("signed maximum", vec![ds(DS_MAX_I32, cell, FLOAT_DATA, 0)]),
        ("float maximum", vec![ds(DS_MAX_F32, cell, DATA, 0)]),
        ("plain write", vec![ds(DS_WRITE_B32, cell, FLOAT_DATA, 0)]),
        ("untyped write", vec![ds(DS_WRITE_B32, cell, DATA, 0)]),
        (
            "minimum over a float write",
            vec![
                ds(DS_WRITE_B32, cell, FLOAT_DATA, 0),
                ds(DS_MIN_U32, cell, DATA, 0),
            ],
        ),
        (
            "bit mask over a float write",
            vec![
                ds(DS_WRITE_B32, cell, FLOAT_DATA, 0),
                ds(DS_OR_B32, cell, DATA, 0),
            ],
        ),
        (
            "bit mask merging float bits",
            vec![ds(DS_OR_B32, cell, FLOAT_DATA, 0)],
        ),
        (
            "bit mask before a float exchange",
            vec![
                ds(DS_OR_B32, cell, DATA, 0),
                ds(DS_CMPST_B32, cell, FLOAT_DATA, 0),
            ],
        ),
        (
            "minimum of a float copied from another cell",
            vec![
                ds(DS_WRITE_B32, (TILE, 20), FLOAT_DATA, 0),
                ds(DS_READ_B32, (TILE, 20), 0, 10),
                ds(DS_MIN_U32, cell, 10, 0),
            ],
        ),
        (
            "minimum of an untyped texel",
            vec![
                mimg(MIMG_LOAD, 0x1, DIM_2D, 10, 0, 0, 0),
                ds(DS_MIN_U32, cell, 10, 0),
            ],
        ),
    ] {
        accesses.push(read(cell));
        assert_eq!(stored_after(&accesses), ScalarType::F32, "{name}");
    }
}

#[test]
fn a_minimum_read_back_as_a_float_keeps_the_stored_image_float() {
    let cell = (TILE, 16);
    let scaled = vop3(VOP_MUL_F32, 10, [vgpr(VALUE), V3, 0], 0, 0);
    let buffer_store = [
        (0x38 << 26) | (MUBUF_STORE_DWORD << 18),
        (128 << 24) | (10 << 8),
    ];
    let accesses = [
        ds(DS_MIN_U32, cell, DATA, 0),
        read(cell),
        scaled,
        buffer_store,
    ];
    assert_eq!(stored_after(&accesses), ScalarType::F32);
}

#[test]
fn half_words_merged_into_a_groupshared_dword_are_not_integer_atomics() {
    const HALF: u8 = 10;
    let cell = (ZERO, 0);
    let half_float = [
        vop1(VOP_CVT_F16_F32, HALF, V2),
        vop1(VOP_MOV_B32, HALF, vgpr(HALF)),
    ];
    for (name, data) in [("untyped half", DATA), ("half float", HALF)] {
        let merged = [half_float, ds(DS_WRITE_B16, cell, data, 0), read(cell)];
        assert_eq!(stored_after(&merged), ScalarType::F32, "{name}");
    }
}

#[test]
fn integer_cells_do_not_type_images_fed_by_other_cells() {
    for (integer, float) in [
        ((TILE, 16), (TILE, 20)),
        ((ZERO, 16), (ZERO, 20)),
        ((TILE, 16), (OTHER_TILE, 16)),
        ((ZERO, 16), (TILE, 16)),
    ] {
        for data in [DATA, FLOAT_DATA] {
            let scalar = stored_after(&[
                ds(DS_OR_B32, integer, DATA, 0),
                ds(DS_WRITE_B32, float, data, 0),
                read(float),
            ]);
            assert_eq!(scalar, ScalarType::F32, "{integer:?} {float:?} v{data}");
        }
    }
}

#[test]
fn long_address_chains_and_cyclic_cell_copies_resolve() {
    const STEPS: u16 = 20_000;
    const BASE: u8 = 9;
    let mut accesses = vec![vop3(VOP_ADD_NC_U32, BASE, [vgpr(TILE), inline(4), 0], 0, 0)];
    for _ in 1..STEPS {
        accesses.push(vop3(VOP_ADD_NC_U32, BASE, [vgpr(BASE), inline(4), 0], 0, 0));
        accesses.push(ds(DS_READ_B32, (BASE, 0), 0, 10));
        accesses.push(ds(DS_WRITE_B32, (BASE, 4), 10, 0));
    }
    accesses.push(ds(DS_WRITE_B32, (TILE, 8), 10, 0));
    accesses.push(read((BASE, 0)));
    assert_eq!(stored_after(&accesses), ScalarType::F32);
    accesses.insert(0, ds(DS_OR_B32, (TILE, 8), DATA, 0));
    assert_eq!(stored_after(&accesses), ScalarType::U32);
}
