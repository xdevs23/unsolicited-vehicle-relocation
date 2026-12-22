// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    AtomicOp, BinaryOp, BindingCount, ComparePredicate, DecodedContainer, ImageConstOffset,
    ImageDim, ImageOffset, ImageSampleLod, IrModule, IrOp, IrType, IsaLifterSlot, RegisterContract,
    ResourceBinding, ResourceKind, ResourceRef, SamplerRef, ScalarType, ShaderError, ShaderStage,
    UnaryOp, WaveSize,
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
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x22u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, None)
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
        0x7e, 0x05, 0x80, 0x91, 0xd5, 0x00, 0x01, 0x00, 0x00, 0xcf, 0x00, 0x00, 0xf8, 0x01, 0x02,
        0x03, 0x04, 0x01, 0x02, 0x00, 0xf8, 0x05, 0x05, 0x05, 0x05, 0x00, 0x00, 0x81, 0xbf,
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

    let Some(mask_id) = ops
        .iter()
        .find_map(|i| matches!(i.op, IrOp::Const { bits: 0xFF }).then_some(i.result?))
    else {
        panic!("expected Const 0xFF");
    };
    let mask_count = ops
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                IrOp::Binary {
                    op: BinaryOp::BitAnd,
                    lhs,
                    rhs,
                } if lhs == mask_id || rhs == mask_id
            )
        })
        .count();
    assert_eq!(mask_count, 4);

    let f32_converts = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::F32) && matches!(i.op, IrOp::Convert { .. })
        })
        .count();
    assert_eq!(f32_converts, 4);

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
        0x00, 0x00, 0x00, 0x70, 0xe0, 0x00, 0x04, 0x00, 0x80, 0x08, 0x01, 0x00, 0xf1, 0x01, 0x08,
        0x00, 0x00, 0x04, 0x00, 0x70, 0xe0, 0x00, 0x08, 0x00, 0x80, 0x08, 0x0f, 0xdc, 0xf0, 0x00,
        0x04, 0x00, 0x00, 0x08, 0x00, 0x70, 0xe0, 0x00, 0x04, 0x00, 0x80, 0x08, 0x01, 0xbc, 0xf0,
        0x00, 0x04, 0x00, 0x00, 0x0c, 0x00, 0x70, 0xe0, 0x00, 0x04, 0x00, 0x80, 0x08, 0x0f, 0x88,
        0xf0, 0x00, 0x04, 0x00, 0x00, 0x10, 0x00, 0x70, 0xe0, 0x00, 0x04, 0x00, 0x80, 0x08, 0x01,
        0x7c, 0xf1, 0x00, 0x04, 0x00, 0x00, 0x14, 0x00, 0x70, 0xe0, 0x00, 0x04, 0x00, 0x80, 0x00,
        0x00, 0x81, 0xbf,
    ];
    let module = lift_program(ShaderStage::Compute, bytecode, Vec::new());
    let ops = &module.blocks[0].instructions;

    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            texture: ResourceRef::Binding(0),
            sampler: SamplerRef::Binding(0),
            component: 1,
            dref: None,
            offset: ImageOffset::Const([1, -2]),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            texture: ResourceRef::Binding(0),
            sampler: SamplerRef::Binding(0),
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
        0x08, 0x0f, 0x94, 0xf0, 0x00, 0x04, 0x00, 0x00, 0x0f, 0x18, 0x00, 0xf8, 0x04, 0x05, 0x06,
        0x07, 0x00, 0x00, 0x81, 0xbf,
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
fn lifts_genuine_32bit_mubuf_atomics_and_rejects_64bit_atomics() {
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
            buffer: ResourceRef::Binding(0),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomic {
            op: AtomicOp::SMax,
            buffer: ResourceRef::Binding(0),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferAtomicCompareExchange {
            buffer: ResourceRef::Binding(0),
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
        vec![ResourceBinding::new(
            3,
            0,
            ResourceKind::StorageTexture,
            BindingCount::Fixed(1),
        )]
    );
}

#[test]
fn lifts_mimg_dynamic_gather_offset_and_image_get_resinfo() {
    let mut bytecode: Vec<u8> = vec![
        0x08, 0x02, 0x5c, 0xf1, 0x00, 0x04, 0x00, 0x00, 0x08, 0x01, 0x7c, 0xf1, 0x00, 0x08, 0x00,
        0x00, 0x08, 0x0f, 0x38, 0xf0, 0x00, 0x0c, 0x00, 0x00, 0x10, 0x0f, 0x38, 0xf0, 0x00, 0x10,
        0x00, 0x00,
    ];
    for (idx, reg) in [4u8, 8, 12, 13, 14, 15, 16, 17, 18, 19]
        .into_iter()
        .enumerate()
    {
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("store offset overflow");
        };
        let store = crate::tests_exec_waterfall::mubuf_store_dword(reg, off);
        bytecode.extend_from_slice(&store[0].to_le_bytes());
        bytecode.extend_from_slice(&store[1].to_le_bytes());
    }
    bytecode.extend_from_slice(&[0x00, 0x00, 0x81, 0xbf]);
    let module = lift_program(ShaderStage::Compute, &bytecode, Vec::new());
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
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    ..
                }
            )
    }));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageQuerySize {
            texture: ResourceRef::Binding(0),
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
    let mut bytecode: Vec<u8> = vec![
        0x00, 0x0d, 0x82, 0xbe, 0xfd, 0x02, 0x02, 0x7e, 0x00, 0x0e, 0x83, 0xbe, 0xfd, 0x02, 0x04,
        0x7e, 0x00, 0x1b, 0x84, 0xbe, 0x00, 0x1c, 0x86, 0xbe, 0x81, 0x03, 0x85, 0xbe, 0x01, 0x1d,
        0x85, 0xbe, 0x01, 0x1e, 0x88, 0xbe,
    ];
    for (idx, src) in [2u8, 3, 4, 5, 6, 8].into_iter().enumerate() {
        let mov = 0x7E00_0200u32 | u32::from(src);
        let Ok(off) = u16::try_from(idx * 4) else {
            panic!("store offset overflow");
        };
        let store = crate::tests_exec_waterfall::mubuf_store_dword(0, off);
        for w in [mov, store[0], store[1]] {
            bytecode.extend_from_slice(&w.to_le_bytes());
        }
    }
    for (vreg, off) in [(1u8, 24u16), (2u8, 28u16)] {
        let store = crate::tests_exec_waterfall::mubuf_store_dword(vreg, off);
        bytecode.extend_from_slice(&store[0].to_le_bytes());
        bytecode.extend_from_slice(&store[1].to_le_bytes());
    }
    bytecode.extend_from_slice(&[0x00, 0x00, 0x81, 0xbf]);
    let module = lift_program(ShaderStage::Compute, &bytecode, Vec::new());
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
    assert_eq!(
        count_op(|op| matches!(
            op,
            IrOp::Unary {
                op: UnaryOp::BitCount,
                ..
            }
        )),
        1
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

#[test]
fn lifts_v_perm_b32_with_exact_semantics_for_all_selector_classes() {
    let cases = [
        (
            0x8877_6655u32,
            0x4433_2211u32,
            0x0704_0200u32,
            0x8855_3311u32,
        ),
        (0x0010_8000, 0x8000_7F00, 0x0B0A_0908, 0x00FF_FF00),
        (0x8000_0000, 0x0000_8000, 0x0B0A_0908, 0xFF00_00FF),
        (0x1122_3344, 0x5566_7788, 0xFF0D_0C01, 0xFFFF_0077),
    ];
    for (src0, src1, src2, expected) in cases {
        let mut bytecode = Vec::new();
        for (reg, lit) in [(0u8, src0), (1u8, src1), (2u8, src2)] {
            let w0 = 0x7E00_02FFu32 | (u32::from(reg) << 17);
            bytecode.extend_from_slice(&w0.to_le_bytes());
            bytecode.extend_from_slice(&lit.to_le_bytes());
        }
        bytecode.extend_from_slice(&[0x03, 0x00, 0x44, 0xd7, 0x00, 0x03, 0x0a, 0x04]);
        let store = crate::tests_exec_waterfall::mubuf_store_dword(3, 0);
        bytecode.extend_from_slice(&store[0].to_le_bytes());
        bytecode.extend_from_slice(&store[1].to_le_bytes());
        bytecode.extend_from_slice(&[0x00, 0x00, 0x81, 0xbf]);
        let module = lift_program(ShaderStage::Compute, &bytecode, Vec::new());
        let stores = crate::tests_ir_eval::eval_module(&module);
        assert_eq!(
            crate::tests_ir_eval::as_u32(crate::tests_ir_eval::stored(&stores, 0)),
            expected
        );
    }
}
