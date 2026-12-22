// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BindingCount, BuiltInKind, DecodedContainer, InterpolationMode, IrInst, IrModule,
    IrOp, IrType, IsaLifterSlot, RegisterContract, ResourceBinding, ResourceKind, ScalarType,
    ShaderStage, UnaryOp, ValueId, WaveSize,
};

use crate::opcodes::{
    SOP1_OP_GETPC_B64, SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64, SOP2_OP_ADD_U32, SOP2_OP_ADDC_U32,
    SOPP_OP_ENDPGM, SOPP_OP_INST_PREFETCH, VOP3_MED3_F32, VOP3_MED3_I32, VOP3_MED3_U32,
};
use crate::register;
use crate::tests_exec_waterfall::{SRC_INLINE_0, sop2};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17Du32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (u32::from(op) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, clamp: bool) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | u32::from(vdst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn exp_inst(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from_le_bytes(vsrc);
    [w0, w1]
}

fn lift_fragment(words: &[u32]) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [9u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected console shader to lift cleanly, got {err}"),
    }
}

#[test]
fn lifts_inst_prefetch_and_pc_manipulation_ops() {
    let exp0 = exp_inst(0, 0xF, false, true, false, [0, 1, 0, 1]);
    let src_inline_20 = SRC_INLINE_0 + 20;
    let words = [
        sopp(SOPP_OP_INST_PREFETCH, 0),
        sop1(SOP1_OP_GETPC_B64, 2, 0),
        sop1(SOP1_OP_SWAPPC_B64, 4, 0),
        sop1(SOP1_OP_GETPC_B64, 6, 0),
        sop2(SOP2_OP_ADD_U32, 6, 6, src_inline_20),
        sop2(SOP2_OP_ADDC_U32, 7, 7, SRC_INLINE_0),
        sop1(SOP1_OP_SETPC_B64, 0, 6),
        0x7E00_02FF,
        0xDEAD_BEEF,
        0x7E00_0202,
        0x7E02_0204,
        exp0[0],
        exp0[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let module = lift_fragment(&words);
    assert_eq!(module.blocks.len(), 2);
    let entry_ops = &module.blocks[0].instructions;
    let target_ops = &module.blocks[1].instructions;
    assert!(entry_ops.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::U64) && matches!(i.op, IrOp::Const { bits: 8 })
    }));
    assert!(entry_ops.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::U64) && matches!(i.op, IrOp::Const { bits: 12 })
    }));
    assert!(!module.blocks.iter().any(|block| {
        block
            .instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::Const { bits: 0xDEAD_BEEF }))
    }));
    assert!(matches!(
        entry_ops.last().map(|i| &i.op),
        Some(IrOp::Branch { .. })
    ));
    assert!(matches!(
        target_ops.last().map(|i| &i.op),
        Some(IrOp::Return)
    ));
}

#[test]
fn lifts_v_mac_madmk_madak_and_v_med3_f32_i32_u32() {
    let float_med3 = vop3(VOP3_MED3_F32, 5, 256, 257, 258, true);
    let signed_med3 = vop3(VOP3_MED3_I32, 6, 256, 257, 258, false);
    let unsigned_med3 = vop3(VOP3_MED3_U32, 7, 256, 257, 258, false);
    let exp0 = exp_inst(0, 0xF, false, false, false, [2, 3, 4, 5]);
    let exp1 = exp_inst(1, 0x3, false, true, false, [6, 7, 0, 0]);
    let words = [
        vop2(0x1F, 2, 1, 256),
        vop2(0x20, 3, 1, 256),
        0x4000_0000,
        vop2(0x21, 4, 1, 256),
        0x3F80_0000,
        float_med3[0],
        float_med3[1],
        signed_med3[0],
        signed_med3[1],
        unsigned_med3[0],
        unsigned_med3[1],
        exp0[0],
        exp0[1],
        exp1[0],
        exp1[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let module = lift_fragment(&words);
    let ops = &module.blocks[0].instructions;

    let fma_count = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::F32) && matches!(i.op, IrOp::Fma { .. })
        })
        .count();
    assert_eq!(fma_count, 3);

    for scalar in [ScalarType::F32, ScalarType::I32, ScalarType::U32] {
        let min_count = ops
            .iter()
            .filter(|i| {
                i.result_type == IrType::Scalar(scalar)
                    && matches!(
                        i.op,
                        IrOp::Binary {
                            op: BinaryOp::Min,
                            ..
                        }
                    )
            })
            .count();
        let max_count = ops
            .iter()
            .filter(|i| {
                i.result_type == IrType::Scalar(scalar)
                    && matches!(
                        i.op,
                        IrOp::Binary {
                            op: BinaryOp::Max,
                            ..
                        }
                    )
            })
            .count();
        assert_eq!(min_count, 2);
        assert_eq!(max_count, 2);
    }

    assert!(ops.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::F32)
            && matches!(
                i.op,
                IrOp::Unary {
                    op: UnaryOp::Saturate,
                    ..
                }
            )
    }));
}

#[test]
fn lifts_v_cvt_pkrtz_f16_f32_and_compressed_mrt0_export() {
    let exp_full = exp_inst(0, 0xF, true, false, false, [4, 5, 0, 0]);
    let exp_partial = exp_inst(1, 0x5, true, true, true, [4, 5, 0, 0]);
    let words = [
        vop2(0x2F, 4, 1, 256),
        vop2(0x2F, 5, 3, 258),
        exp_full[0],
        exp_full[1],
        exp_partial[0],
        exp_partial[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let module = lift_fragment(&words);
    let ops = &module.blocks[0].instructions;

    let vec2_f16 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F16,
    };
    let f32_to_f16_count = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::F16) && matches!(i.op, IrOp::Convert { .. })
        })
        .count();
    assert_eq!(f32_to_f16_count, 4);

    let pack_construct_count = ops
        .iter()
        .filter(|i| {
            i.result_type == vec2_f16
                && matches!(&i.op, IrOp::Construct { elements } if elements.len() == 2)
        })
        .count();
    assert_eq!(pack_construct_count, 2);

    let u16_pair_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U16,
    };
    let unpack_bitcast_count = ops
        .iter()
        .filter(|i| i.result_type == u16_pair_ty && matches!(i.op, IrOp::Bitcast { .. }))
        .count();
    assert_eq!(unpack_bitcast_count, 2);

    let u16_extract_count = ops
        .iter()
        .filter(|i| {
            i.result_type == IrType::Scalar(ScalarType::U16) && matches!(i.op, IrOp::Extract { .. })
        })
        .count();
    assert_eq!(u16_extract_count, 4);

    let u16_quad_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U16,
    };
    let compr_construct_count = ops
        .iter()
        .filter(|i| {
            i.result_type == u16_quad_ty
                && matches!(&i.op, IrOp::Construct { elements } if elements.len() == 4)
        })
        .count();
    assert_eq!(compr_construct_count, 2);

    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::StoreOutput {
            location: 0,
            predicate: None,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::StoreOutput {
            location: 1,
            predicate: None,
            ..
        }
    )));
}

#[test]
fn reconciles_colliding_explicit_bindings_during_lift() {
    let bytecode: &[u8] = &[
        0x00, 0x01, 0x20, 0xf4, 0x00, 0x00, 0x00, 0xfa, 0x08, 0x0f, 0x80, 0xf0, 0x02, 0x04, 0x22,
        0x00, 0x04, 0x02, 0x00, 0x7e, 0x0f, 0x18, 0x00, 0xf8, 0x00, 0x04, 0x05, 0x06, 0x00, 0x00,
        0x81, 0xbf,
    ];
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: bytecode.to_vec(),
        bindings: vec![
            ResourceBinding::new(0, 0, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
            ResourceBinding::new(0, 0, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
        ],
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [10u8; 32],
    };

    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    let module = match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected console shader to lift cleanly, got {err}"),
    };

    assert_eq!(
        module.bindings,
        vec![
            ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
            ResourceBinding::new(1, 2, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(2, 1, ResourceKind::Sampler, BindingCount::Fixed(1)),
        ]
    );
}

fn assert_construct_extracts_from(ops: &[IrInst], vec_val: ValueId, expected_src: ValueId) {
    let trace_extract = |mut id: ValueId| -> Option<(ValueId, u32)> {
        loop {
            let inst = ops.iter().find(|i| i.result == Some(id))?;
            match inst.op {
                IrOp::Bitcast { value } => id = value,
                IrOp::Extract { vector, index } => return Some((vector, index)),
                _ => return None,
            }
        }
    };
    let Some(elems) = ops.iter().find_map(|i| match &i.op {
        IrOp::Construct { elements } if i.result == Some(vec_val) => Some(elements.as_slice()),
        _ => None,
    }) else {
        panic!("expected Construct for exported vec4");
    };
    let sources: Vec<Option<(ValueId, u32)>> = elems.iter().map(|&e| trace_extract(e)).collect();
    assert_eq!(
        sources,
        vec![
            Some((expected_src, 0)),
            Some((expected_src, 1)),
            Some((expected_src, 2)),
            Some((expected_src, 3)),
        ]
    );
}

#[test]
fn seeds_vertex_fetch_shader_inputs_into_vgprs_without_scalar_location_conflicts() {
    let exp_pos0 = exp_inst(12, 0xF, false, false, false, [4, 5, 6, 7]);
    let exp_param0 = exp_inst(32, 0xF, false, true, false, [8, 9, 10, 11]);
    let words = [
        sop1(SOP1_OP_SWAPPC_B64, 4, 4),
        exp_pos0[0],
        exp_pos0[1],
        exp_param0[0],
        exp_param0[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let container = DecodedContainer {
        stage: ShaderStage::Vertex,
        hw_stage: ShaderStage::Vertex,
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: vec![
                (0, InterpolationMode::Smooth),
                (1, InterpolationMode::Smooth),
            ],
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [11u8; 32],
    };

    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    let module = match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected vertex fetch shader to lift cleanly, got {err}"),
    };
    let ops = &module.blocks[0].instructions;
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };

    let load_inputs: Vec<(u32, ValueId)> = ops
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::LoadInput {
                location,
                interpolation: InterpolationMode::Smooth,
            } => {
                assert_eq!(inst.result_type, vec4_f32);
                inst.result.map(|res| (location, res))
            }
            _ => None,
        })
        .collect();
    assert_eq!(load_inputs.len(), 2);
    assert_eq!(load_inputs[0].0, 0);
    assert_eq!(load_inputs[1].0, 1);

    let Some(pos_vec) = ops.iter().find_map(|i| match i.op {
        IrOp::StoreBuiltIn {
            kind: BuiltInKind::Position,
            value,
            ..
        } => Some(value),
        _ => None,
    }) else {
        panic!("expected Position builtin store");
    };
    assert_construct_extracts_from(ops, pos_vec, load_inputs[0].1);

    let Some(param0_vec) = ops.iter().find_map(|i| match i.op {
        IrOp::StoreOutput {
            location: 0, value, ..
        } => Some(value),
        _ => None,
    }) else {
        panic!("expected Location 0 output store");
    };
    assert_construct_extracts_from(ops, param0_vec, load_inputs[1].1);
}
