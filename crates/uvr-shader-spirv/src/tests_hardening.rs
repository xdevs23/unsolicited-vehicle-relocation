// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, Decoration, Op};
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, ComparePredicate, EmissionErrorKind, IrBlock, IrErrorKind,
    IrModule, IrOp, IrType, LoweringFeatureFlags, MemoryScope, ResourceBinding, ResourceKind,
    ResourceRef, ScalarType, ShaderError, ShaderStage, SubgroupOp, UnaryOp, ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};

fn ssbo_binding(binding: u32) -> ResourceBinding {
    ResourceBinding::new(
        0,
        binding,
        ResourceKind::StorageBuffer,
        BindingCount::Fixed(1),
    )
}

#[test]
fn rejects_zero_dimension_workgroup_under_wave64_emulation() {
    let target = target_wave32_max();
    for wg in [[0, 1, 1], [8, 0, 1]] {
        let module = IrModule {
            stage: ShaderStage::Compute,
            hw_stage: ShaderStage::Compute,
            wave_size: WaveSize::Wave64,
            workgroup_size: wg,
            entry_block: BlockId(0),
            bindings: Vec::new(),
            root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
            mesh: None,
            blocks: vec![IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(
                        0,
                        IrType::Scalar(ScalarType::U32),
                        IrOp::Subgroup {
                            op: SubgroupOp::LaneId,
                            args: Vec::new(),
                        },
                    ),
                    void_op(IrOp::Return),
                ],
            }],
        };
        assert_eq!(
            emit_via_registry(&module, &target),
            Err(ShaderError::EmissionFailed {
                stage: ShaderStage::Compute,
                reason: EmissionErrorKind::UnsupportedWaveLowering,
            })
        );
    }
}

#[test]
fn rejects_divergent_dual_branch_under_wave64_emulation() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave64,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(
                        0,
                        u32_t,
                        IrOp::Subgroup {
                            op: SubgroupOp::LaneId,
                            args: Vec::new(),
                        },
                    ),
                    val(1, u32_t, IrOp::Const { bits: 16 }),
                    val(
                        2,
                        IrType::Scalar(ScalarType::Bool),
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    ),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(2),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(2)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![void_op(IrOp::Branch { target: BlockId(2) })],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![void_op(IrOp::Return)],
            },
        ],
    };
    assert_eq!(
        emit_via_registry(&module, &target_wave32_max()),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        })
    );
}

fn build_split_loop_header_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ssbo_binding(0)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![
            IrBlock {
                id: BlockId(2),
                instructions: vec![
                    val(
                        10,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(1), ValueId(6))],
                        },
                    ),
                    void_op(IrOp::BufferStore {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        value: ValueId(10),
                        predicate: None,
                    }),
                    void_op(IrOp::Return),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(
                        5,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(1), ValueId(6))],
                        },
                    ),
                    void_op(IrOp::BufferStore {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        value: ValueId(5),
                        predicate: Some(ValueId(3)),
                    }),
                    val(
                        6,
                        u32_t,
                        IrOp::Binary {
                            op: BinaryOp::Add,
                            lhs: ValueId(5),
                            rhs: ValueId(1),
                        },
                    ),
                    val(
                        7,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(6),
                            rhs: ValueId(2),
                        },
                    ),
                    void_op(IrOp::LoopMerge {
                        merge_block: BlockId(2),
                        continue_block: BlockId(1),
                    }),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(7),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: None,
                    }),
                ],
            },
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, u32_t, IrOp::Const { bits: 0 }),
                    val(1, u32_t, IrOp::Const { bits: 1 }),
                    val(2, u32_t, IrOp::Const { bits: 4 }),
                    val(3, bool_t, IrOp::Const { bits: 1 }),
                    void_op(IrOp::Branch { target: BlockId(1) }),
                ],
            },
        ],
    }
}

#[test]
fn tracks_distinct_phi_edges_for_split_loop_header_and_merge() {
    let module = build_split_loop_header_module();
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("split loop header with out-of-order blocks must emit");
    };
    let spv = decode_spirv_module(&bin.words);
    let phis: Vec<_> = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter(|i| i.class.opcode == Op::Phi)
        .collect();
    assert_eq!(phis.len(), 2);
    let header_backedge_pred = phis[0].operands[3].unwrap_id_ref();
    let merge_exit_pred = phis[1].operands[1].unwrap_id_ref();
    assert_ne!(header_backedge_pred, merge_exit_pred);
}

#[test]
fn widened_f16_rcp_uses_one_f32_and_f32_to_f16_quantizes() {
    let f16_t = IrType::Scalar(ScalarType::F16);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ssbo_binding(0)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    f32_t,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                    },
                ),
                val(2, f16_t, IrOp::Convert { value: ValueId(1) }),
                val(
                    3,
                    f16_t,
                    IrOp::Unary {
                        op: UnaryOp::Rcp,
                        value: ValueId(2),
                    },
                ),
                val(4, f32_t, IrOp::Convert { value: ValueId(3) }),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: ValueId(4),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let mut target = target_wave32_max();
    target.features.remove(LoweringFeatureFlags::FLOAT16);

    let Ok(bin) = emit_via_registry(&module, &target) else {
        panic!("widened f16 rcp must emit");
    };
    let spv = decode_spirv_module(&bin.words);
    assert!(!has_capability(&spv, Capability::Float16));
    let fdiv = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .find(|i| i.class.opcode == Op::FDiv);
    let Some(fdiv_inst) = fdiv else {
        panic!("expected OpFDiv for Rcp");
    };
    let one_id = fdiv_inst.operands[0].unwrap_id_ref();
    let one_const = spv
        .types_global_values
        .iter()
        .find(|i| i.result_id == Some(one_id));
    let Some(one_inst) = one_const else {
        panic!("numerator constant must exist");
    };
    assert_eq!(
        one_inst.operands,
        vec![Operand::LiteralBit32(1.0_f32.to_bits())]
    );
    assert!(spv.functions[0].blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| i.class.opcode == Op::QuantizeToF16)
    }));
}

#[test]
fn widened_u16_to_i16_bitcast_sign_extends_and_i16_to_u16_masks() {
    let u16_t = IrType::Scalar(ScalarType::U16);
    let i16_t = IrType::Scalar(ScalarType::I16);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ssbo_binding(0)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(1, u16_t, IrOp::Const { bits: 0x8001 }),
                val(2, i16_t, IrOp::Bitcast { value: ValueId(1) }),
                val(3, u16_t, IrOp::Bitcast { value: ValueId(2) }),
                val(4, u32_t, IrOp::Convert { value: ValueId(3) }),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: ValueId(4),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let mut target = target_wave32_max();
    target.features.remove(LoweringFeatureFlags::INT16);

    let Ok(bin) = emit_via_registry(&module, &target) else {
        panic!("widened u16/i16 bitcast must emit");
    };
    let spv = decode_spirv_module(&bin.words);
    assert!(!has_capability(&spv, Capability::Int16));
    assert!(spv.functions[0].blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| i.class.opcode == Op::BitFieldSExtract)
    }));
    assert!(spv.functions[0].blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| i.class.opcode == Op::BitwiseAnd)
    }));
}

#[test]
fn rejects_device_execution_barrier_and_unsupported_stages() {
    let barrier_mod = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                void_op(IrOp::Barrier {
                    execution: Some(MemoryScope::Device),
                    memory: MemoryScope::Device,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    assert_eq!(
        emit_via_registry(&barrier_mod, &target_wave32_max()),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedOperation,
        })
    );

    for stage in [
        ShaderStage::Geometry,
        ShaderStage::TessellationControl,
        ShaderStage::TessellationEvaluation,
        ShaderStage::Task,
        ShaderStage::Mesh,
    ] {
        let stage_mod = IrModule {
            stage,
            hw_stage: stage,
            wave_size: WaveSize::Wave32,
            workgroup_size: [32, 1, 1],
            entry_block: BlockId(0),
            bindings: Vec::new(),
            root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
            mesh: None,
            blocks: vec![IrBlock {
                id: BlockId(0),
                instructions: vec![void_op(IrOp::Return)],
            }],
        };
        assert_eq!(
            emit_via_registry(&stage_mod, &target_wave32_max()),
            Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::UnsupportedStage,
            })
        );
    }
}

#[test]
fn marks_readonly_ssbo_nonwritable_and_rejects_undefined_output_value() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let ro_mod = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ssbo_binding(0), ssbo_binding(1)],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    u32_t,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                    },
                ),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(1),
                    byte_offset: ValueId(0),
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(bin) = emit_via_registry(&ro_mod, &target_wave32_max()) else {
        panic!("read-only ssbo shader must emit");
    };
    let spv = decode_spirv_module(&bin.words);
    assert!(spv.annotations.iter().any(|a| {
        a.class.opcode == Op::Decorate
            && a.operands.get(1) == Some(&Operand::Decoration(Decoration::NonWritable))
    }));

    let bad_out = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(99),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    assert_eq!(
        emit_via_registry(&bad_out, &target_wave32_max()),
        Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::UndefinedValue { value_id: 99 },
        })
    );
}
