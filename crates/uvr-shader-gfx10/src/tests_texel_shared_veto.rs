// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    AtomicOp, BlockId, FragmentExecutionControl, ImageDim, IrBlock, IrInst, IrModule, IrOp, IrType,
    ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::dense_val::DenseValSet;
use crate::opcodes::{
    VOP_AND_B32, VOP_CVT_F16_F32, VOP_LSHLREV_B32, VOP_LSHRREV_B32, VOP_MOV_B32, VOP_MUL_F32,
    VOP_XOR_B32, VOP3_BFE_U32,
};
use crate::tests_exec_waterfall::vop1;
use crate::tests_image_dim::mimg;
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_mimg_operands::with_d16;
use crate::tests_texel_shared::{
    DATA, DS_AND_B32, DS_MAX_I32, DS_MAX_U32, DS_MIN_I32, DS_MIN_U32, DS_OR_B32, DS_READ_B32,
    DS_WRITE_B16, DS_WRITE_B32, FLOAT_DATA, INIT, MUBUF_STORE_DWORD, TILE, ZERO, ds, read,
    stored_after, stored_words, vgpr,
};
use crate::tests_texel_writes::{DIM_2D, V2, V3, VALUE, inline, store_dword};
use crate::tests_vop3_ops::vop3;
use crate::texel_numeric::NumericUse;
use crate::texel_scalar_infer::{ImageKey, infer_integer_images};
use crate::texel_shared::SharedCells;
use crate::texel_walk::ValueDefs;

#[test]
fn float_sentinel_inits_and_uninitialized_ordering_stay_float() {
    let cell = (TILE, 16);
    for (name, bits) in [
        ("FLT_MAX", f32::MAX.to_bits()),
        ("-FLT_MAX", f32::MIN.to_bits()),
        ("+INF", f32::INFINITY.to_bits()),
        ("-INF", f32::NEG_INFINITY.to_bits()),
        ("qNaN", 0x7FC0_0000),
    ] {
        for op in [DS_MIN_U32, DS_MAX_U32, DS_MIN_I32, DS_MAX_I32] {
            let mut extra = vop1_mov_lit(10, bits).to_vec();
            extra.extend(ds(DS_WRITE_B32, cell, 10, 0));
            extra.extend(ds(op, cell, DATA, 0));
            extra.extend(read(cell));
            assert_eq!(
                stored_words(&extra, store_dword()),
                ScalarType::F32,
                "{name} op {op:#x}"
            );
        }
    }
    for op in [DS_MIN_U32, DS_MAX_U32, DS_MIN_I32, DS_MAX_I32] {
        let scalar = stored_after(&[ds(op, cell, DATA, 0), read(cell)]);
        assert_eq!(scalar, ScalarType::F32, "uninitialized op {op:#x}");
    }
    for op in [DS_MIN_U32, DS_MIN_I32] {
        let scalar = stored_after(&[
            ds(DS_WRITE_B32, cell, ZERO, 0),
            ds(op, cell, DATA, 0),
            read(cell),
        ]);
        assert_eq!(scalar, ScalarType::F32, "zero-init min op {op:#x}");
    }
}

#[test]
fn half_float_groupshared_merges_keep_d16_images_float() {
    let d16_store = with_d16(mimg(0x08, 0x3, DIM_2D, VALUE, 0, 0, 0));
    let cell = (TILE, 16);
    let mut or_half = vec![vop1(VOP_CVT_F16_F32, 10, V2)];
    or_half.extend(ds(DS_OR_B32, cell, 10, 0));
    or_half.extend(read(cell));
    assert_eq!(stored_words(&or_half, d16_store), ScalarType::F16);

    let mut zero_then_or = ds(DS_WRITE_B32, cell, ZERO, 0).to_vec();
    zero_then_or.extend(or_half);
    assert_eq!(stored_words(&zero_then_or, d16_store), ScalarType::F16);

    let mut packed = ds(DS_WRITE_B32, cell, ZERO, 0).to_vec();
    packed.push(vop1(VOP_CVT_F16_F32, 10, V2));
    packed.push(vop1(VOP_CVT_F16_F32, 11, V3));
    packed.extend(vop3(VOP_LSHLREV_B32, 11, [inline(16), vgpr(11), 0], 0, 0));
    packed.extend(ds(DS_OR_B32, cell, 10, 0));
    packed.extend(ds(DS_OR_B32, cell, 11, 0));
    packed.extend(read(cell));
    assert_eq!(stored_words(&packed, d16_store), ScalarType::F16);

    for (write_cell, sub_cell) in [
        ((ZERO, 0), (ZERO, 0)),
        ((TILE, 16), (TILE, 16)),
        ((TILE, 16), (TILE, 18)),
    ] {
        let mut sub_dword = vec![
            vop1(VOP_MOV_B32, 9, inline(1)),
            vop1(VOP_CVT_F16_F32, 10, V2),
        ];
        sub_dword.extend(ds(DS_WRITE_B32, write_cell, 9, 0));
        sub_dword.extend(ds(DS_WRITE_B16, sub_cell, 10, 0));
        sub_dword.extend(read(write_cell));
        assert_eq!(
            stored_words(&sub_dword, d16_store),
            ScalarType::F16,
            "b16 cell {sub_cell:?}"
        );
    }
}

#[test]
fn float_abs_and_neg_veto_regardless_of_operand_order() {
    let cell = (TILE, 16);
    for (name, op, mask) in [
        ("abs", VOP_AND_B32, 0x7FFF_FFFFu32),
        ("neg", VOP_XOR_B32, 0x8000_0000u32),
    ] {
        for (order, srcs) in [
            ("mask_lhs", [vgpr(10), vgpr(FLOAT_DATA), 0]),
            ("mask_rhs", [vgpr(FLOAT_DATA), vgpr(10), 0]),
        ] {
            let mut extra = vop1_mov_lit(10, mask).to_vec();
            extra.extend(vop3(op, 11, srcs, 0, 0));
            extra.extend(ds(DS_OR_B32, cell, 11, 0));
            extra.extend(read(cell));
            assert_eq!(
                stored_words(&extra, store_dword()),
                ScalarType::F32,
                "{name} {order}"
            );
        }
    }
}

#[test]
fn float_veto_propagates_across_groupshared_cells() {
    let cell_a = (TILE, 16);
    let cell_b = (TILE, 20);
    let cross_origin = [
        ds(DS_WRITE_B32, cell_a, FLOAT_DATA, 0),
        ds(DS_READ_B32, cell_a, 0, 10),
        ds(DS_OR_B32, cell_b, 10, 0),
        read(cell_b),
    ];
    assert_eq!(stored_after(&cross_origin), ScalarType::F32);

    let scaled = vop3(VOP_MUL_F32, 11, [vgpr(10), V3, 0], 0, 0);
    let buffer_store = [
        (0x38 << 26) | (MUBUF_STORE_DWORD << 18),
        (128 << 24) | (11 << 8),
    ];
    let cross_use = [
        ds(DS_WRITE_B32, cell_a, INIT, 0),
        ds(DS_MIN_U32, cell_a, DATA, 0),
        ds(DS_READ_B32, cell_a, 0, 9),
        ds(DS_WRITE_B32, cell_b, 9, 0),
        ds(DS_READ_B32, cell_b, 0, 10),
        scaled,
        buffer_store,
        read(cell_a),
    ];
    assert_eq!(stored_after(&cross_use), ScalarType::F32);
}

#[test]
fn vetoed_cell_does_not_override_conclusive_integer_store() {
    let cell = (TILE, 16);
    let store1 = store_dword();
    for (name, extra_expr) in [
        (
            "shr28",
            vop3(VOP_LSHRREV_B32, 10, [inline(28), vgpr(FLOAT_DATA), 0], 0, 0).to_vec(),
        ),
        ("and_ff_lhs", {
            let mut w = vop1_mov_lit(9, 0xFF).to_vec();
            w.extend(vop3(VOP_AND_B32, 10, [vgpr(9), vgpr(FLOAT_DATA), 0], 0, 0));
            w
        }),
        ("and_ff_rhs", {
            let mut w = vop1_mov_lit(9, 0xFF).to_vec();
            w.extend(vop3(VOP_AND_B32, 10, [vgpr(FLOAT_DATA), vgpr(9), 0], 0, 0));
            w
        }),
    ] {
        let mut extra = vop3(
            VOP3_BFE_U32,
            VALUE,
            [vgpr(DATA), inline(4), inline(8)],
            0,
            0,
        )
        .to_vec();
        extra.extend(store1);
        extra.extend(extra_expr);
        extra.extend(ds(DS_OR_B32, cell, 10, 0));
        extra.extend(read(cell));
        assert_eq!(stored_words(&extra, store1), ScalarType::U32, "{name}");
    }
    assert_eq!(
        stored_after(&[ds(DS_OR_B32, cell, FLOAT_DATA, 0), read(cell)]),
        ScalarType::F32
    );
}

fn empty_module(blocks: Vec<IrBlock>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

#[test]
fn user_interlocked_and_or_types_image_and_never_pairs_across_blocks() {
    for cell in [(ZERO, 0), (TILE, 16)] {
        let scalar = stored_after(&[
            ds(DS_AND_B32, cell, DATA, 0),
            ds(DS_OR_B32, cell, DATA, 0),
            read(cell),
        ]);
        assert_eq!(scalar, ScalarType::U32, "cell {cell:?}");
    }
    assert_eq!(
        stored_after(&[ds(DS_WRITE_B16, (TILE, 16), DATA, 0), read((TILE, 16))]),
        ScalarType::F32
    );

    let (addr, mask, bits) = (ValueId(0), ValueId(1), ValueId(2));
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let module = empty_module(vec![
        IrBlock {
            id: BlockId(0),
            instructions: vec![
                IrInst {
                    result: Some(addr),
                    result_type: u32_ty,
                    op: IrOp::Const { bits: 0 },
                },
                IrInst {
                    result: Some(mask),
                    result_type: u32_ty,
                    op: IrOp::Const { bits: 0xFF },
                },
                IrInst {
                    result: Some(bits),
                    result_type: u32_ty,
                    op: IrOp::Const { bits: 1 },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::SharedAtomic {
                        op: AtomicOp::And,
                        byte_offset: addr,
                        value: mask,
                        predicate: None,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Branch { target: BlockId(1) },
                },
            ],
        },
        IrBlock {
            id: BlockId(1),
            instructions: vec![
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::SharedAtomic {
                        op: AtomicOp::Or,
                        byte_offset: addr,
                        value: bits,
                        predicate: None,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ],
        },
    ]);
    let masked = DenseValSet::default();
    let defs = ValueDefs::of_module(&module, &masked);
    let cells = SharedCells::of_defs(&defs);
    assert_eq!(cells.len(), 1);
    let (_, cell) = cells
        .iter()
        .next()
        .unwrap_or_else(|| panic!("expected one cell"));
    assert!(!cell.has_sub_dword_write);
    assert_eq!(cell.combined, Some(NumericUse::Integer));
}

fn build_chained_atomic_module(steps: u32) -> IrModule {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let v4f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let coords = ValueId(0);
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = ValueId(next_id);
        next_id += 1;
        id
    };
    let mut insts = vec![IrInst {
        result: Some(coords),
        result_type: IrType::Vector {
            lanes: 2,
            scalar: ScalarType::U32,
        },
        op: IrOp::Const { bits: 0 },
    }];
    let seed = alloc();
    insts.push(IrInst {
        result: Some(seed),
        result_type: u32_ty,
        op: IrOp::BufferLoad {
            buffer: ResourceRef::Binding(0),
            byte_offset: coords,
            coherent: false,
        },
    });
    let mut prev = seed;
    for step in 0..steps {
        let (off, atomic_res, loaded) = (alloc(), alloc(), alloc());
        let op = if step == 0 {
            AtomicOp::Or
        } else {
            AtomicOp::UMin
        };
        insts.push(IrInst {
            result: Some(off),
            result_type: u32_ty,
            op: IrOp::Const {
                bits: u64::from(step * 4),
            },
        });
        insts.push(IrInst {
            result: Some(atomic_res),
            result_type: u32_ty,
            op: IrOp::SharedAtomic {
                op,
                byte_offset: off,
                value: prev,
                predicate: None,
            },
        });
        insts.push(IrInst {
            result: Some(loaded),
            result_type: u32_ty,
            op: IrOp::SharedLoad { byte_offset: off },
        });
        prev = loaded;
    }
    let (as_f32, texel) = (alloc(), alloc());
    insts.push(IrInst {
        result: Some(as_f32),
        result_type: f32_ty,
        op: IrOp::Bitcast { value: prev },
    });
    insts.push(IrInst {
        result: Some(texel),
        result_type: v4f32,
        op: IrOp::Construct {
            elements: vec![as_f32, as_f32, as_f32, as_f32],
        },
    });
    insts.push(IrInst {
        result: None,
        result_type: IrType::Void,
        op: IrOp::ImageStore {
            texture: ResourceRef::Binding(1),
            dim: ImageDim::D2,
            coords,
            sample: None,
            value: texel,
            predicate: None,
            coherent: false,
        },
    });
    insts.push(IrInst {
        result: None,
        result_type: IrType::Void,
        op: IrOp::Return,
    });
    empty_module(vec![IrBlock {
        id: BlockId(0),
        instructions: insts,
    }])
}

#[test]
fn chained_groupshared_atomic_cells_infer_linearly() {
    let module = build_chained_atomic_module(4_000);
    let masked = DenseValSet::default();
    let Ok(inferred) = infer_integer_images(&module, &masked) else {
        panic!("image inference must accept a well-formed module");
    };
    assert_eq!(inferred.get(&ImageKey::Binding(1)), Some(&ScalarType::U32));
}
