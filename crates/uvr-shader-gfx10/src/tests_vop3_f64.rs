// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, IrOp, IrType, ScalarType, WaveSize, verify_module};

use crate::decoder_inst::Gfx10InstKind;
use crate::opcodes::VOP3_ADD_F64;
use crate::operand::{ScalarDst, SrcOperand, Vop3Modifiers};
use crate::tests_exec_waterfall::lift_compute;
use crate::tests_ir_eval::{as_u32, eval_module, stored};
use crate::tests_vop3_ops::{store_vgprs, vop3_mod, with_sources};
use crate::vgpr_effects::{VgprWriteRange, inst_reads_vgpr, inst_written_vgpr_range};

const V0: u16 = 256;
const V2: u16 = 258;
const INLINE_FLOAT_HALF: u16 = 240;
const INLINE_INT_ONE: u16 = 129;
const OMOD_MUL2: u32 = 1 << 27;
const OMOD_MUL4: u32 = 2 << 27;
const OMOD_DIV2: u32 = 3 << 27;

fn low_high(value: f64) -> [u32; 2] {
    let bits = value.to_bits();
    [as_u32(bits), as_u32(bits >> 32)]
}

fn run_add(inst: [u32; 2], a: f64, b: f64) -> f64 {
    let mut body = Vec::from(inst);
    store_vgprs(&mut body, &[4, 5]);
    let [a_low, a_high] = low_high(a);
    let [b_low, b_high] = low_high(b);
    let words = with_sources(&[a_low, a_high, b_low, b_high], &mut body);
    let module = lift_compute(&words, WaveSize::Wave32);
    assert_eq!(verify_module(&module), Ok(()));
    let stores = eval_module(&module);
    f64::from_bits(stored(&stores, 0) | (stored(&stores, 4) << 32))
}

fn add(src: [u16; 2], abs: u8, neg: u8, clamp: bool) -> [u32; 2] {
    vop3_mod(VOP3_ADD_F64, 4, [src[0], src[1], 0], 0, abs, neg, clamp)
}

#[test]
fn adds_register_pairs_in_double_precision() {
    let beyond_single_precision = 1.0 + f64::EPSILON;
    for (a, b) in [
        (1.5, 2.25),
        (beyond_single_precision, 1.0),
        (1.0e300, -1.0e284),
        (-0.0, 0.0),
    ] {
        let sum = run_add(add([V0, V2], 0, 0, false), a, b);
        assert_eq!(sum.to_bits(), (a + b).to_bits(), "{a} + {b}");
    }
}

#[test]
fn applies_source_and_output_modifiers() {
    let with_omod = |omod: u32| {
        let [w0, w1] = add([V0, V2], 0, 0, false);
        [w0, w1 | omod]
    };
    for (name, inst, expected) in [
        ("negated second", add([V0, V2], 0, 0x2, false), -3.75),
        ("absolute first", add([V0, V2], 0x1, 0, false), 3.75),
        ("negated absolute", add([V0, V2], 0x1, 0x1, false), 0.75),
        ("clamped", add([V0, V2], 0x1, 0, true), 1.0),
        ("doubled", with_omod(OMOD_MUL2), 1.5),
        ("quadrupled", with_omod(OMOD_MUL4), 3.0),
        ("halved", with_omod(OMOD_DIV2), 0.375),
    ] {
        assert_eq!(
            run_add(inst, -1.5, 2.25).to_bits(),
            f64::to_bits(expected),
            "{name}"
        );
    }
}

#[test]
fn widens_inline_constants_to_double_precision() {
    let half = run_add(add([V0, INLINE_FLOAT_HALF], 0, 0, false), 1.5, 0.0);
    assert_eq!(half.to_bits(), 2.0f64.to_bits());
    let integer_bits = run_add(add([V0, INLINE_INT_ONE], 0, 0, false), 0.0, 0.0);
    assert_eq!(integer_bits.to_bits(), 1);
}

#[test]
fn lifts_to_one_double_precision_addition() {
    let mut body = Vec::from(add([V0, V2], 0, 0, false));
    store_vgprs(&mut body, &[4, 5]);
    let module = lift_compute(&with_sources(&[], &mut body), WaveSize::Wave32);
    let sums = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| {
            inst.result_type == IrType::Scalar(ScalarType::F64)
                && matches!(
                    inst.op,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        ..
                    }
                )
        })
        .count();
    assert_eq!(sums, 1);
}

#[test]
fn register_effects_cover_both_halves_of_every_operand() {
    let inst = Gfx10InstKind::Vop {
        op: VOP3_ADD_F64,
        vdst: 4,
        sdst: None::<ScalarDst>,
        src0: SrcOperand::Vgpr(0),
        src1: Some(SrcOperand::Vgpr(2)),
        src2: None,
        literal: None,
        modifiers: Vop3Modifiers::default(),
    };
    assert!(matches!(
        inst_written_vgpr_range(&inst),
        VgprWriteRange::Range(4, 2)
    ));
    let read: Vec<u8> = (0..8).filter(|&reg| inst_reads_vgpr(&inst, reg)).collect();
    assert_eq!(read, [0, 1, 2, 3]);
}
