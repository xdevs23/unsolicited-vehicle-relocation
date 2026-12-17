// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    AtomicOp, BinaryOp, BindingCount, ComparePredicate, DecodedContainer, ImageConstOffset,
    ImageDim, ImageOffset, ImageSampleLod, IrModule, IrOp, IrType, IsaLifterSlot, RegisterContract,
    ResourceBinding, ResourceKind, ScalarType, ShaderError, ShaderStage, UnaryOp, WaveSize,
};

use crate::register;

fn try_lift_program(
    stage: ShaderStage,
    bytecode: &[u8],
    bindings: Vec<ResourceBinding>,
) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage,
        hw_stage: stage,
        bytecode: bytecode.to_vec(),
        bindings,
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        },
        content_digest: [0x22u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container)
}

fn lift_program(stage: ShaderStage, bytecode: &[u8], bindings: Vec<ResourceBinding>) -> IrModule {
    match try_lift_program(stage, bytecode, bindings) {
        Ok(module) => module,
        Err(err) => panic!("expected shader to lift cleanly, got {err}"),
    }
}

#[test]
fn lifts_v_cvt_f32_ubyte0_through_3_in_vop1_and_vop3_with_clamp() {
    let bytecode: &[u8] = &[
        0x00, 0x23, 0x02, 0x7e, 0x00, 0x25, 0x04, 0x7e, 0x00, 0x27, 0x06, 0x7e, 0x00, 0x29, 0x08,
        0x7e, 0x05, 0x80, 0x91, 0xd5, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Vertex, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    let shr_count = ops
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                IrOp::Binary {
                    op: BinaryOp::ShrLogical,
                    ..
                }
            )
        })
        .count();
    assert_eq!(shr_count, 3);

    let mask_count = ops
        .iter()
        .filter(|i| matches!(i.op, IrOp::Const { bits: 0xFF }))
        .count();
    assert_eq!(mask_count, 5);

    let f32_converts = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::F32) && matches!(i.op, IrOp::Convert { .. })
        })
        .count();
    assert_eq!(f32_converts, 5);

    let clamp_count = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::F32)
                && matches!(
                    i.op,
                    IrOp::Unary {
                        op: UnaryOp::Saturate,
                        ..
                    }
                )
        })
        .count();
    assert_eq!(clamp_count, 1);
}

#[test]
fn lifts_mimg_gather4_sample_dref_grad_bias_and_const_offset_without_dropping_semantics() {
    let bytecode: &[u8] = &[
        0xff, 0x02, 0x00, 0x7e, 0x01, 0x3e, 0x00, 0x00, 0x08, 0x02, 0x5c, 0xf1, 0x00, 0x04, 0x00,
        0x00, 0x08, 0x01, 0x00, 0xf1, 0x01, 0x08, 0x00, 0x00, 0x08, 0x0f, 0xdc, 0xf0, 0x00, 0x04,
        0x00, 0x00, 0x08, 0x01, 0xbc, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x08, 0x0f, 0x88, 0xf0, 0x00,
        0x04, 0x00, 0x00, 0x08, 0x01, 0x7c, 0xf1, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            texture_binding: 0,
            sampler_binding: 0,
            component: 1,
            dref: None,
            offset: ImageOffset::Const([1, -2]),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            texture_binding: 0,
            sampler_binding: 0,
            component: 0,
            dref: None,
            offset: ImageOffset::None,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            dref: Some(_),
            offset: ImageOffset::Const([1, -2]),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Explicit(_),
            dref: None,
            const_offset: Some(ImageConstOffset::D2([1, -2])),
            ..
        }
    )));
    assert!(ops.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::F32)
            && matches!(
                i.op,
                IrOp::ImageSample {
                    lod: ImageSampleLod::Explicit(_),
                    dref: Some(_),
                    const_offset: None,
                    ..
                }
            )
    }));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Grad { .. },
            dref: None,
            const_offset: None,
            ..
        }
    )));

    let frag_bias: &[u8] = &[
        0x08, 0x0f, 0x94, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let frag_mod = lift_program(ShaderStage::Fragment, frag_bias, Vec::new());
    assert!(frag_mod.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Bias(_),
            ..
        }
    )));
    assert!(matches!(
        try_lift_program(ShaderStage::Compute, frag_bias, Vec::new()),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x25, .. })
    ));

    let dynamic_off: &[u8] = &[
        0x08, 0x0f, 0xdc, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    assert!(matches!(
        try_lift_program(ShaderStage::Compute, dynamic_off, Vec::new()),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x37, .. })
    ));
}

#[test]
fn lifts_genuine_32bit_mubuf_atomics_and_rejects_64bit_or_global_atomics() {
    let bytecode: &[u8] = &[
        0x00, 0x50, 0xc8, 0xe0, 0x00, 0x04, 0x00, 0x80, 0x00, 0x10, 0xdc, 0xe0, 0x00, 0x05, 0x00,
        0x80, 0x00, 0x50, 0xc4, 0xe0, 0x00, 0x02, 0x00, 0x80, 0x00, 0x50, 0xd0, 0xe0, 0x00, 0x04,
        0x00, 0x80, 0x00, 0x50, 0xf0, 0xe0, 0x00, 0x05, 0x00, 0x80, 0x00, 0x50, 0xf4, 0xe0, 0x00,
        0x06, 0x00, 0x80, 0x00, 0x00, 0xc4, 0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::Add,
            binding_index: 0,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::SMax,
            binding_index: 0,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomicCompareExchange {
            binding_index: 0,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::CSub,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::IncWrap,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::DecWrap,
            ..
        }
    )));
    assert!(!ops.iter().any(|i| matches!(i.op, IrOp::BufferStore { .. })));

    let atomic64: &[u8] = &[
        0x00, 0x50, 0x5c, 0xe1, 0x00, 0x02, 0x00, 0x80, 0x00, 0x00, 0x81, 0xbf,
    ];
    assert!(matches!(
        try_lift_program(ShaderStage::Compute, atomic64, Vec::new()),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x57, .. })
    ));

    let global_atomic: &[u8] = &[
        0x00, 0x80, 0xc9, 0xdc, 0x00, 0x02, 0x7d, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    assert!(matches!(
        try_lift_program(ShaderStage::Compute, global_atomic, Vec::new()),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x32, .. })
    ));
}

#[test]
fn unifies_read_write_uav_image_load_and_store_as_single_storage_texture() {
    let bytecode: &[u8] = &[
        0x08, 0x0f, 0x00, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x08, 0x0f, 0x20, 0xf0, 0x00, 0x04, 0x00,
        0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    assert_eq!(
        module.bindings,
        vec![ResourceBinding {
            set: 3,
            binding: 0,
            kind: ResourceKind::StorageTexture,
            count: BindingCount::Fixed(1),
        }]
    );
}

#[test]
fn lifts_mimg_dynamic_gather_offset_and_image_get_resinfo() {
    let bytecode: &[u8] = &[
        0x08, 0x02, 0x5c, 0xf1, 0x00, 0x04, 0x00, 0x00, 0x08, 0x01, 0x7c, 0xf1, 0x00, 0x08, 0x00,
        0x00, 0x08, 0x0f, 0x38, 0xf0, 0x00, 0x0c, 0x00, 0x00, 0x10, 0x0f, 0x38, 0xf0, 0x00, 0x10,
        0x00, 0x00, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            dref: None,
            offset: ImageOffset::Dynamic(_),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            dref: Some(_),
            offset: ImageOffset::Dynamic(_),
            ..
        }
    )));
    assert!(ops.iter().any(|i| {
        i.result_type
            == IrType::Vector {
                lanes: 4,
                scalar: ScalarType::U32,
            }
            && matches!(
                i.op,
                IrOp::ImageQuerySize {
                    texture_binding: 0,
                    dim: ImageDim::D2,
                    ..
                }
            )
    }));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageQuerySize {
            texture_binding: 0,
            dim: ImageDim::D3,
            ..
        }
    )));
    let query_ids: Vec<_> = ops
        .iter()
        .filter_map(|i| matches!(i.op, IrOp::ImageQuerySize { .. }).then_some(i.result?))
        .collect();
    assert_eq!(query_ids.len(), 2);
    let u32_extracts = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::U32)
                && matches!(i.op, IrOp::Extract { vector, .. } if query_ids.contains(&vector))
        })
        .count();
    assert_eq!(u32_extracts, 8);
}

#[test]
fn lifts_sop1_bcnt0_and_bitset_32_and_64() {
    let bytecode: &[u8] = &[
        0x00, 0x0d, 0x82, 0xbe, 0x00, 0x0e, 0x83, 0xbe, 0x00, 0x1b, 0x82, 0xbe, 0x00, 0x1c, 0x84,
        0xbe, 0x01, 0x1d, 0x82, 0xbe, 0x01, 0x1e, 0x84, 0xbe, 0x00, 0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    for bits in [32u64, 64, 0x1F, 0x3F] {
        assert!(ops.iter().any(|i| i.op == IrOp::Const { bits }));
    }
    let has_bin = |sc, target| {
        ops.iter().any(|i| {
            i.result_type == IrType::Scalar(sc)
                && matches!(i.op, IrOp::Binary { op, .. } if op == target)
        })
    };
    let count_op = |pred: fn(&IrOp) -> bool| ops.iter().filter(|i| pred(&i.op)).count();
    assert_eq!(
        count_op(|op| matches!(
            op,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                ..
            }
        )),
        2
    );
    assert!(
        count_op(|op| matches!(
            op,
            IrOp::Unary {
                op: UnaryOp::BitCount,
                ..
            }
        )) >= 3
    );
    assert!(has_bin(ScalarType::U32, BinaryOp::BitOr));
    assert!(has_bin(ScalarType::U64, BinaryOp::BitOr));
    assert!(has_bin(ScalarType::U64, BinaryOp::BitAnd));
    assert!(ops.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::U64)
            && matches!(
                i.op,
                IrOp::Unary {
                    op: UnaryOp::Not,
                    ..
                }
            )
    }));
}

fn eval_u32_ir(module: &IrModule) -> u32 {
    let mut vals: std::collections::BTreeMap<uvr_shader_core::ValueId, u32> =
        std::collections::BTreeMap::new();
    let mut last = 0u32;
    for inst in &module.blocks[0].instructions {
        let Some(res_id) = inst.result else {
            continue;
        };
        let get = |id| match vals.get(&id).copied() {
            Some(v) => v,
            None => panic!("missing SSA value {id:?}"),
        };
        let out = match inst.op {
            IrOp::Const { bits } => u32::try_from(bits & u64::from(u32::MAX)).unwrap_or(0),
            IrOp::Binary { op, lhs, rhs } => match op {
                BinaryOp::BitAnd => get(lhs) & get(rhs),
                BinaryOp::BitOr => get(lhs) | get(rhs),
                BinaryOp::Shl => get(lhs).wrapping_shl(get(rhs)),
                BinaryOp::ShrLogical => get(lhs).wrapping_shr(get(rhs)),
                other => panic!("unexpected binary op {other:?}"),
            },
            IrOp::Compare {
                predicate,
                lhs,
                rhs,
            } => u32::from(match predicate {
                ComparePredicate::Eq => get(lhs) == get(rhs),
                ComparePredicate::Ne => get(lhs) != get(rhs),
                ComparePredicate::Lt => get(lhs) < get(rhs),
                other => panic!("unexpected compare predicate {other:?}"),
            }),
            IrOp::Select {
                cond,
                if_true,
                if_false,
            } => {
                if get(cond) != 0 {
                    get(if_true)
                } else {
                    get(if_false)
                }
            }
            IrOp::LoadBuiltIn(_) | IrOp::Extract { .. } => 0,
            ref other => panic!("unexpected IR op {other:?}"),
        };
        vals.extend([(res_id, out)]);
        last = out;
    }
    last
}

#[test]
fn lifts_v_perm_b32_with_exact_semantics_for_all_selector_classes() {
    let cases = [
        (
            0x8877_6655u32,
            0x4433_2211u32,
            0x0704_0200u32,
            0x8855_3311u32,
        ),
        (
            0x0010_8000u32,
            0x8000_7F00u32,
            0x0B0A_0908u32,
            0x00FF_FF00u32,
        ),
        (
            0x8000_0000u32,
            0x0000_8000u32,
            0x0B0A_0908u32,
            0xFF00_00FFu32,
        ),
        (
            0x1122_3344u32,
            0x5566_7788u32,
            0xFF0D_0C01u32,
            0xFFFF_0077u32,
        ),
    ];
    for (src0, src1, src2, expected) in cases {
        let mut bytecode = Vec::new();
        for (reg, lit) in [(0u8, src0), (1u8, src1), (2u8, src2)] {
            let w0 = 0x7E00_02FFu32 | (u32::from(reg) << 17);
            bytecode.extend_from_slice(&w0.to_le_bytes());
            bytecode.extend_from_slice(&lit.to_le_bytes());
        }
        bytecode.extend_from_slice(&[0x03, 0x00, 0x44, 0xd7, 0x00, 0x03, 0x0a, 0x04]);
        bytecode.extend_from_slice(&[0x00, 0x00, 0x81, 0xbf]);
        let module = lift_program(ShaderStage::Compute, &bytecode, Vec::new());
        assert_eq!(eval_u32_ir(&module), expected);
    }
}
