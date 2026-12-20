// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{AtomicOp, IrInst, IrOp, IrType, ScalarType, ValueId, WaveSize};

use crate::opcodes::{SOPP_OP_ENDPGM, VOP_MOV_B32};
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sopp, vop1};

const FLAT_SADDR_NULL: u32 = 0x7F;
const ADDRESS_LO: u32 = 0x0000_1000;
const ADDRESS_HI: u32 = 0x0000_0004;
const DATA: u32 = 0x0000_00FF;
const COMPARATOR: u32 = 0x0000_00F0;
const PRESERVED_VDST: u32 = 0xCAFE_BABE;

fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
}

fn flat_segment(op: u8, vdst: u8, addr: u8, data: u8, segment: u32, glc: bool) -> [u32; 2] {
    let w0 = (0x37u32 << 26) | (u32::from(op) << 18) | (u32::from(glc) << 16) | (segment << 14);
    let w1 = (u32::from(vdst) << 24)
        | (FLAT_SADDR_NULL << 16)
        | (u32::from(data) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn lift_flat_atomic(op: u8, glc: bool) -> Vec<IrInst> {
    lift_flat_segment_atomic(op, 0, glc)
}

fn lift_flat_segment_atomic(op: u8, segment: u32, glc: bool) -> Vec<IrInst> {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, ADDRESS_LO));
    words.extend_from_slice(&vop1_mov_lit(1, ADDRESS_HI));
    words.extend_from_slice(&vop1_mov_lit(2, DATA));
    words.extend_from_slice(&vop1_mov_lit(3, COMPARATOR));
    words.extend_from_slice(&vop1_mov_lit(4, PRESERVED_VDST));
    words.extend_from_slice(&flat_segment(op, 4, 0, 2, segment, glc));
    words.push(vop1(VOP_MOV_B32, 5, 256 + 4));
    words.extend_from_slice(&mubuf_store_dword(5, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    lift_compute(&words, WaveSize::Wave32).blocks[0]
        .instructions
        .clone()
}

fn defs(ops: &[IrInst]) -> BTreeMap<ValueId, &IrInst> {
    ops.iter()
        .filter_map(|inst| inst.result.map(|id| (id, inst)))
        .collect()
}

#[test]
fn lifts_flat_32bit_atomics_and_returns_the_previous_value() {
    let cases = [
        (0x30u8, AtomicOp::Exchange),
        (0x32, AtomicOp::Add),
        (0x33, AtomicOp::Sub),
        (0x35, AtomicOp::SMin),
        (0x36, AtomicOp::UMin),
        (0x37, AtomicOp::SMax),
        (0x38, AtomicOp::UMax),
        (0x39, AtomicOp::And),
        (0x3A, AtomicOp::Or),
        (0x3B, AtomicOp::Xor),
        (0x3C, AtomicOp::IncWrap),
        (0x3D, AtomicOp::DecWrap),
        (0x3F, AtomicOp::FMin),
        (0x40, AtomicOp::FMax),
    ];
    for (op, expected) in cases {
        let ops = lift_flat_atomic(op, true);
        let table = defs(&ops);
        let atomic = ops
            .iter()
            .find(|inst| matches!(inst.op, IrOp::GlobalAtomic { .. }))
            .unwrap_or_else(|| panic!("flat opcode {op:#04x} must lift to a global atomic"));
        let IrOp::GlobalAtomic {
            op: lifted,
            addr,
            value,
            predicate,
        } = atomic.op
        else {
            panic!("flat opcode {op:#04x} must lift to a global atomic");
        };
        assert_eq!(lifted, expected, "flat opcode {op:#04x}");
        assert_eq!(table[&addr].result_type, IrType::Scalar(ScalarType::U64));
        assert_eq!(predicate, None);
        assert_eq!(
            table[&value].op,
            IrOp::Const {
                bits: u64::from(DATA)
            }
        );
        assert_eq!(atomic.result_type, IrType::Scalar(ScalarType::U32));

        let Some(previous) = atomic.result else {
            panic!("flat opcode {op:#04x} must produce the previous value");
        };
        let stored = ops
            .iter()
            .find_map(|inst| match inst.op {
                IrOp::BufferStore { value, .. } => Some(value),
                _ => None,
            })
            .unwrap_or_else(|| panic!("flat opcode {op:#04x} result must reach the store"));
        assert_eq!(stored, previous, "flat opcode {op:#04x}");
    }
}

#[test]
fn flat_and_global_atomics_without_glc_preserve_vdst() {
    for (op, segment) in [(0x32u8, 0u32), (0x32, 2), (0x31, 0), (0x31, 2)] {
        let ops = lift_flat_segment_atomic(op, segment, false);
        let table = defs(&ops);
        let stored = ops
            .iter()
            .find_map(|inst| match inst.op {
                IrOp::BufferStore { value, .. } => Some(value),
                _ => None,
            })
            .unwrap_or_else(|| panic!("op {op:#04x} seg {segment} must emit a store"));
        assert_eq!(
            table[&stored].op,
            IrOp::Const {
                bits: u64::from(PRESERVED_VDST)
            },
            "op {op:#04x} seg {segment} without glc must not overwrite vdst"
        );
    }
}

#[test]
fn lifts_global_segment_atomic_add_as_global_atomic() {
    let ops = lift_flat_segment_atomic(0x32, 2, true);
    let atomic = ops
        .iter()
        .find(|inst| {
            matches!(
                inst.op,
                IrOp::GlobalAtomic {
                    op: AtomicOp::Add,
                    predicate: None,
                    ..
                }
            )
        })
        .unwrap_or_else(|| panic!("global atomic add must lift to a global atomic"));
    let stored = ops
        .iter()
        .find_map(|inst| match inst.op {
            IrOp::BufferStore { value, .. } => Some(value),
            _ => None,
        })
        .unwrap_or_else(|| panic!("global atomic add result must reach the store"));
    assert_eq!(Some(stored), atomic.result);
}

#[test]
fn lifts_flat_atomic_cmpswap_with_comparator_in_second_data_register() {
    let ops = lift_flat_atomic(0x31, true);
    let table = defs(&ops);
    let atomic = ops
        .iter()
        .find(|inst| matches!(inst.op, IrOp::GlobalAtomicCompareExchange { .. }))
        .unwrap_or_else(|| panic!("flat cmpswap must lift to a global compare exchange"));
    let IrOp::GlobalAtomicCompareExchange {
        expected, desired, ..
    } = atomic.op
    else {
        panic!("flat cmpswap must lift to a global compare exchange");
    };
    assert_eq!(
        table[&expected].op,
        IrOp::Const {
            bits: u64::from(COMPARATOR)
        }
    );
    assert_eq!(
        table[&desired].op,
        IrOp::Const {
            bits: u64::from(DATA)
        }
    );
    let stored = ops
        .iter()
        .find_map(|inst| match inst.op {
            IrOp::BufferStore { value, .. } => Some(value),
            _ => None,
        })
        .unwrap_or_else(|| panic!("flat cmpswap result must reach the store"));
    assert_eq!(Some(stored), atomic.result);
}
