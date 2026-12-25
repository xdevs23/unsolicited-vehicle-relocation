// SPDX-License-Identifier: MIT

use spirv::{Capability, Op};
use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, EmissionErrorKind, InterpolationMode, IrBlock, IrInst,
    IrOp, ShaderError, ShaderStage, SubgroupOp, UnaryOp, ValueId,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, validate_spirv};
use crate::tests_wave64_padded::{BOOL_T, U32_T, U64_T, bin, compute_wave64, sub};

fn b64(id: u32, op: BinaryOp, l: u32, r: u32) -> IrInst {
    val(
        id,
        U64_T,
        IrOp::Binary {
            op,
            lhs: ValueId(l),
            rhs: ValueId(r),
        },
    )
}

fn find_lsb64_broadcast_tail(mask64: u32, payload: u32, b: u32) -> Vec<IrInst> {
    let k = |id, ty, bits| val(id, ty, IrOp::Const { bits });
    let cvt = |id, v| val(id, U32_T, IrOp::Convert { value: ValueId(v) });
    let mut out = vec![
        k(b, U32_T, 0),
        k(b + 1, U32_T, 32),
        k(b + 2, U64_T, 32),
        k(b + 3, U32_T, u64::from(u32::MAX)),
        cvt(b + 4, mask64),
        b64(b + 5, BinaryOp::ShrLogical, mask64, b + 2),
        cvt(b + 6, b + 5),
    ];
    for (off, src) in [(7, b + 4), (8, b + 6)] {
        let value = ValueId(src);
        out.push(val(
            b + off,
            U32_T,
            IrOp::Unary {
                op: UnaryOp::FindLsb,
                value,
            },
        ));
        let op = IrOp::Compare {
            predicate: ComparePredicate::Ne,
            lhs: value,
            rhs: ValueId(b),
        };
        out.push(val(b + off + 2, BOOL_T, op));
    }
    out.push(bin(b + 11, BinaryOp::Add, b + 8, b + 1));
    for (id, c, t, f) in [
        (b + 12, b + 10, b + 11, b + 3),
        (b + 13, b + 9, b + 7, b + 12),
    ] {
        let op = IrOp::Select {
            cond: ValueId(c),
            if_true: ValueId(t),
            if_false: ValueId(f),
        };
        out.push(val(id, U32_T, op));
    }
    out.push(sub(
        b + 14,
        U32_T,
        SubgroupOp::Broadcast,
        &[payload, b + 13],
    ));
    let store = IrOp::StoreOutput {
        location: 0,
        value: ValueId(b + 14),
        predicate: None,
    };
    out.extend([void_op(store), void_op(IrOp::Return)]);
    out
}

#[test]
fn narrows_wave64_fragment_dynamic_find_lsb_active_mask_broadcast_via_shuffle() {
    let frag = |blocks| {
        let mut m = compute_wave64([1, 1, 1], Vec::new(), blocks);
        (m.stage, m.hw_stage) = (ShaderStage::Fragment, ShaderStage::Fragment);
        m
    };
    let blk = |id, instructions| IrBlock {
        id: BlockId(id),
        instructions,
    };
    let flat = |id, location| {
        val(
            id,
            U32_T,
            IrOp::LoadInput {
                location,
                interpolation: InterpolationMode::Flat,
            },
        )
    };
    let cvt = |id, ty, v| val(id, ty, IrOp::Convert { value: ValueId(v) });
    let phi = |id, v| {
        let incoming = vec![(BlockId(0), ValueId(v)), (BlockId(1), ValueId(v))];
        val(id, U32_T, IrOp::Phi { incoming })
    };
    let direct: Vec<_> = [
        flat(0, 0),
        flat(1, 1),
        val(2, BOOL_T, IrOp::Const { bits: 1 }),
        sub(3, U64_T, SubgroupOp::Ballot, &[2]),
        cvt(4, U64_T, 1),
        b64(5, BinaryOp::BitAnd, 3, 4),
    ]
    .into_iter()
    .chain(find_lsb64_broadcast_tail(5, 0, 10))
    .collect();
    let b2: Vec<_> = [
        phi(7, 4),
        phi(8, 6),
        cvt(9, U64_T, 7),
        cvt(10, U64_T, 8),
        b64(11, BinaryOp::Shl, 10, 2),
        b64(12, BinaryOp::BitOr, 9, 11),
    ]
    .into_iter()
    .chain(find_lsb64_broadcast_tail(12, 0, 20))
    .collect();
    let b0 = vec![
        flat(0, 0),
        val(1, BOOL_T, IrOp::Const { bits: 1 }),
        val(2, U64_T, IrOp::Const { bits: 32 }),
        sub(3, U64_T, SubgroupOp::Ballot, &[1]),
        cvt(4, U32_T, 3),
        b64(5, BinaryOp::ShrLogical, 3, 2),
        cvt(6, U32_T, 5),
        void_op(IrOp::BranchConditional {
            cond: ValueId(1),
            true_target: BlockId(1),
            false_target: BlockId(2),
            merge_block: Some(BlockId(2)),
        }),
    ];
    let cap = rspirv::dr::Operand::Capability(Capability::GroupNonUniformShuffle);
    let b1 = blk(1, vec![void_op(IrOp::Branch { target: BlockId(2) })]);
    for blocks in [vec![blk(0, direct)], vec![blk(0, b0), b1, blk(2, b2)]] {
        let Ok(out) = emit_via_registry(&frag(blocks), &target_wave32_max()) else {
            panic!("expected active-mask dynamic broadcast to narrow");
        };
        let caps = &decode_spirv_module(&out.words).capabilities;
        let ops = collect_body_ops(&out.words);
        assert!(caps.iter().any(|i| i.operands.first() == Some(&cap)));
        assert!(ops.contains(&Op::GroupNonUniformShuffle) && ops.contains(&Op::BitwiseAnd));
        assert!(!ops.contains(&Op::ULessThan));
        assert!(!ops.contains(&Op::GroupNonUniformBroadcast));
        validate_spirv(&out.words);
    }
    let unmasked: Vec<_> = [flat(0, 0), flat(1, 1), cvt(2, U64_T, 1)]
        .into_iter()
        .chain(find_lsb64_broadcast_tail(2, 0, 10))
        .collect();
    let err = emit_via_registry(&frag(vec![blk(0, unmasked)]), &target_wave32_max());
    let expected = EmissionErrorKind::UnsupportedWaveLowering;
    assert!(matches!(err, Err(ShaderError::EmissionFailed { reason, .. }) if reason == expected));
}
