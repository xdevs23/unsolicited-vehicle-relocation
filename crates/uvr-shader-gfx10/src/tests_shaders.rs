// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BindingCount, BuiltInKind, DecodedContainer, ImageSampleLod, InterpolationMode, IrOp,
    IrType, IsaLifterSlot, MemoryScope, RegisterContract, ResourceBinding, ResourceKind,
    ResourceRef, SamplerRef, ScalarType, ShaderStage, SubgroupOp, UnaryOp, WaveSize,
};

use crate::register;

fn lift_with_registered(container: &DecodedContainer) -> uvr_shader_core::IrModule {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected GFX10.3 shader to lift cleanly, got {err}"),
    }
}

fn plain_contract(
    user_sgpr_count: u8,
    input_vgpr_count: u8,
    wave_size: WaveSize,
    workgroup_size: [u32; 3],
) -> RegisterContract {
    RegisterContract {
        user_sgpr_count,
        input_vgpr_count,
        wave_size,
        workgroup_size,
        workgroup_id_enables: [false; 3],
        interpolants: Vec::new(),
        vertex_inputs: Vec::new(),
        fragment_attr_locations: Vec::new(),
        mesh: None,
    }
}

#[test]
fn lifts_llvm_assembled_vertex_shader_with_smem_pos0_and_param0_exports() {
    let bytecode: &[u8] = &[
        0x00, 0x01, 0x20, 0xf4, 0x00, 0x00, 0x00, 0xfa, 0x00, 0x0d, 0x02, 0x7e, 0x04, 0x02, 0x04,
        0x06, 0xcf, 0x00, 0x00, 0xf8, 0x02, 0x01, 0x01, 0x01, 0x0f, 0x0a, 0x00, 0xf8, 0x02, 0x02,
        0x02, 0x02, 0x00, 0x00, 0x81, 0xbf,
    ];

    let container = DecodedContainer {
        stage: ShaderStage::Vertex,
        hw_stage: ShaderStage::Vertex,
        bytecode: bytecode.to_vec(),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::UniformBuffer,
            BindingCount::Fixed(1),
        )],
        register_contract: plain_contract(8, 2, WaveSize::Wave32, [1, 1, 1]),
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0u8; 32],
    };

    let module = lift_with_registered(&container);
    assert_eq!(module.stage, ShaderStage::Vertex);
    assert_eq!(module.blocks.len(), 1);
    let ops = &module.blocks[0].instructions;
    assert!(
        ops.iter()
            .any(|i| matches!(i.op, IrOp::LoadBuiltIn(BuiltInKind::VertexId)))
    );
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::BufferLoad {
            buffer: ResourceRef::Binding(0),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(i.op, IrOp::Convert { .. })));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::StoreBuiltIn {
            kind: BuiltInKind::Position,
            predicate: None,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::StoreOutput {
            location: 0,
            predicate: None,
            ..
        }
    )));
    assert!(matches!(ops.last().map(|i| &i.op), Some(IrOp::Return)));
}

#[test]
fn lifts_llvm_assembled_fragment_shader_with_vintrp_mimg_fmac_sin_mrt0_and_demote() {
    let bytecode: &[u8] = &[
        0x00, 0x00, 0x08, 0xc8, 0x01, 0x00, 0x09, 0xc8, 0x01, 0x01, 0x0d, 0xc8, 0x08, 0x0f, 0x80,
        0xf0, 0x02, 0x04, 0x22, 0x00, 0x06, 0x0b, 0x08, 0x56, 0x04, 0x6b, 0x08, 0x7e, 0x0f, 0x18,
        0x00, 0xf8, 0x04, 0x05, 0x06, 0x07, 0x90, 0x18, 0x00, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x81, 0xbf,
    ];

    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: bytecode.to_vec(),
        bindings: vec![
            ResourceBinding::new(0, 2, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(0, 1, ResourceKind::Sampler, BindingCount::Fixed(1)),
        ],
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 2,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: vec![(0, InterpolationMode::NoPerspective)],
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [1u8; 32],
    };

    let module = lift_with_registered(&container);
    let ops = &module.blocks[0].instructions;
    assert!(ops.iter().any(|i| {
        i.result_type
            == IrType::Vector {
                lanes: 4,
                scalar: ScalarType::F32,
            }
            && matches!(
                i.op,
                IrOp::LoadInput {
                    location: 0,
                    interpolation: InterpolationMode::NoPerspective
                }
            )
    }));
    assert!(!ops.iter().any(|i| matches!(i.op, IrOp::LoadInput { .. })
        && i.result_type == IrType::Scalar(ScalarType::F32)));
    assert!(
        ops.iter()
            .any(|i| matches!(i.op, IrOp::Extract { index: 0, .. }))
    );
    assert!(
        ops.iter()
            .any(|i| matches!(i.op, IrOp::Extract { index: 1, .. }))
    );
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            texture: ResourceRef::Binding(2),
            sampler: SamplerRef::Binding(1),
            lod: ImageSampleLod::Implicit,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(i.op, IrOp::Fma { .. })));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Unary {
            op: UnaryOp::Sin,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::StoreOutput {
            location: 0,
            predicate: None,
            ..
        }
    )));
    assert!(
        !ops.iter().any(|i| matches!(i.op, IrOp::Demote { .. })),
        "unmodified EXEC exp null done vm must not emit Demote"
    );
}

fn llvm_compute_shader_bytes(wave_size: WaveSize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[
        0x80, 0x03, 0x80, 0xbe, 0x00, 0x10, 0x30, 0xe0, 0x00, 0x01, 0x01, 0x80, 0x80, 0x02, 0x88,
        0x7d,
    ]);
    match wave_size {
        WaveSize::Wave32 => out.extend_from_slice(&[0x6a, 0x3c, 0x82, 0xbe]),
        WaveSize::Wave64 => out.extend_from_slice(&[0x6a, 0x24, 0x82, 0xbe]),
    }
    out.extend_from_slice(&[
        0x02, 0x00, 0x88, 0xbf, 0x81, 0x02, 0x02, 0x4a, 0x01, 0x00, 0x82, 0xbf, 0x82, 0x02, 0x02,
        0x4a,
    ]);
    match wave_size {
        WaveSize::Wave32 => out.extend_from_slice(&[0x02, 0x03, 0xfe, 0xbe]),
        WaveSize::Wave64 => out.extend_from_slice(&[0x02, 0x04, 0xfe, 0xbe]),
    }
    out.extend_from_slice(&[
        0x00, 0x81, 0x00, 0x80, 0x00, 0x84, 0x0a, 0xbf, 0xfd, 0xff, 0x85, 0xbf, 0x00, 0x00, 0x8a,
        0xbf, 0x00, 0x10, 0x70, 0xe0, 0x00, 0x01, 0x01, 0x80, 0x00, 0x00, 0x81, 0xbf,
    ]);
    out
}

#[test]
fn lifts_llvm_compute_shader_with_predicated_stores_loop_merge_ordering_and_uniform_phis() {
    for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
        let container = DecodedContainer {
            stage: ShaderStage::Compute,
            hw_stage: ShaderStage::Compute,
            bytecode: llvm_compute_shader_bytes(wave_size),
            bindings: vec![ResourceBinding::new(
                0,
                1,
                ResourceKind::StorageBuffer,
                BindingCount::Fixed(1),
            )],
            register_contract: plain_contract(4, 1, wave_size, [64, 1, 1]),
            user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
            content_digest: [2u8; 32],
        };

        let module = lift_with_registered(&container);
        assert_eq!(module.wave_size, wave_size);
        let all_insts: Vec<_> = module
            .blocks
            .iter()
            .flat_map(|b| b.instructions.iter())
            .collect();

        for block in &module.blocks {
            for (idx, inst) in block.instructions.iter().enumerate() {
                if matches!(inst.op, IrOp::LoopMerge { .. }) {
                    assert_eq!(
                        idx + 2,
                        block.instructions.len(),
                        "LoopMerge must appear immediately before the branch terminator"
                    );
                    assert!(matches!(
                        block.instructions[idx + 1].op,
                        IrOp::Branch { .. } | IrOp::BranchConditional { .. }
                    ));
                }
                if let IrOp::Phi { incoming } = &inst.op {
                    assert!(
                        matches!(
                            inst.result_type,
                            IrType::Scalar(ScalarType::U32 | ScalarType::Bool)
                        ),
                        "phi result type must be uniform canonical register type"
                    );
                    assert_ne!(incoming.as_slice(), []);
                }
            }
        }

        assert!(all_insts.iter().any(|i| matches!(
            i.op,
            IrOp::Subgroup {
                op: SubgroupOp::Ballot,
                ..
            }
        )));
        assert!(
            all_insts
                .iter()
                .any(|i| matches!(i.op, IrOp::Select { .. }))
        );
        assert!(all_insts.iter().any(|i| matches!(i.op, IrOp::Phi { .. })));
        assert!(all_insts.iter().any(|i| matches!(
            i.op,
            IrOp::LoopMerge { merge_block, .. } if merge_block.0 > 0
        )));
        assert!(all_insts.iter().any(|i| matches!(
            i.op,
            IrOp::Barrier {
                execution: Some(MemoryScope::Workgroup),
                memory: MemoryScope::Workgroup
            }
        )));
        assert!(all_insts.iter().any(|i| matches!(
            i.op,
            IrOp::BufferStore {
                buffer: ResourceRef::Binding(1),
                predicate: Some(_),
                ..
            }
        )));
    }
}

#[test]
fn lifts_clz_carry_mul24_and_64bit_scalar_pair_ops_in_wave32() {
    let mut bytecode = vec![
        0x01, 0x73, 0x04, 0x7e, 0x05, 0x15, 0x82, 0xbe, 0x03, 0x04, 0x0f, 0xd7, 0x01, 0x07, 0x02,
        0x00, 0x04, 0x02, 0x12, 0x7e, 0x01, 0x07, 0x08, 0x50, 0x01, 0x07, 0x0a, 0x16, 0x01, 0x07,
        0x0c, 0x12, 0x06, 0x04, 0x84, 0xbe, 0x06, 0x08, 0x84, 0x87, 0x02, 0x02, 0x0e, 0x7e, 0x04,
        0x02, 0x10, 0x7e,
    ];
    for reg in 2u8..=9 {
        let store = crate::tests_exec_waterfall::mubuf_store_dword(reg, u16::from(reg - 2) * 4);
        bytecode.extend_from_slice(&store[0].to_le_bytes());
        bytecode.extend_from_slice(&store[1].to_le_bytes());
    }
    bytecode.extend_from_slice(&[0x00, 0x00, 0x81, 0xbf]);

    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode,
        bindings: Vec::new(),
        register_contract: plain_contract(10, 4, WaveSize::Wave32, [32, 1, 1]),
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [3u8; 32],
    };

    let module = lift_with_registered(&container);
    let ops = &module.blocks[0].instructions;
    let clz_count = ops
        .iter()
        .filter(|i| {
            matches!(
                i.op,
                IrOp::Unary {
                    op: UnaryOp::Clz,
                    ..
                }
            )
        })
        .count();
    assert_eq!(clz_count, 2);

    assert!(ops.iter().any(|i| {
        i.result_type == IrType::Scalar(ScalarType::U64)
            && matches!(
                i.op,
                IrOp::Binary {
                    op: BinaryOp::BitAnd,
                    ..
                }
            )
    }));

    assert!(
        ops.iter()
            .any(|i| matches!(i.op, IrOp::Const { bits: 0x00FF_FFFF }))
    );
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            ..
        }
    )));
}

#[test]
fn exp_vm_with_modified_exec_demotes_inactive_lanes_for_null_and_mrt0() {
    let make_container = |bytecode: Vec<u8>, digest: u8| DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode,
        bindings: Vec::new(),
        register_contract: plain_contract(4, 4, WaveSize::Wave32, [1, 1, 1]),
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [digest; 32],
    };

    let assert_demotes_inverted_active = |ops: &[uvr_shader_core::IrInst]| {
        let demote_pred = ops.iter().find_map(|inst| match inst.op {
            IrOp::Demote { predicate } => predicate,
            _ => None,
        });
        let Some(inactive_id) = demote_pred else {
            panic!("expected predicated IrOp::Demote for modified EXEC with VM=1");
        };
        let Some(neg_inst) = ops.iter().find(|inst| inst.result == Some(inactive_id)) else {
            panic!("expected defining instruction for demote predicate");
        };
        assert_eq!(neg_inst.result_type, IrType::Scalar(ScalarType::Bool));
        assert!(matches!(
            neg_inst.op,
            IrOp::Unary {
                op: UnaryOp::Not,
                ..
            }
        ));
    };

    let null_vm_bytecode = vec![
        0x6a, 0x3c, 0x82, 0xbe, 0x90, 0x18, 0x00, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81,
        0xbf,
    ];
    let null_module = lift_with_registered(&make_container(null_vm_bytecode, 4));
    let null_ops = &null_module.blocks[0].instructions;
    assert_demotes_inverted_active(null_ops);
    assert!(
        !null_ops
            .iter()
            .any(|i| matches!(i.op, IrOp::StoreOutput { .. }))
    );

    let mrt0_vm_bytecode = vec![
        0x6a, 0x3c, 0x82, 0xbe, 0x0f, 0x18, 0x00, 0xf8, 0x00, 0x01, 0x02, 0x03, 0x00, 0x00, 0x81,
        0xbf,
    ];
    let mrt0_module = lift_with_registered(&make_container(mrt0_vm_bytecode, 5));
    let mrt0_ops = &mrt0_module.blocks[0].instructions;
    assert_demotes_inverted_active(mrt0_ops);
    assert!(mrt0_ops.iter().any(|i| matches!(
        i.op,
        IrOp::StoreOutput {
            location: 0,
            predicate: Some(_),
            ..
        }
    )));

    let mrt0_vm_not_done_bytecode = vec![
        0x6a, 0x3c, 0x82, 0xbe, 0x0f, 0x10, 0x00, 0xf8, 0x00, 0x01, 0x02, 0x03, 0x00, 0x00, 0x81,
        0xbf,
    ];
    let not_done_module = lift_with_registered(&make_container(mrt0_vm_not_done_bytecode, 6));
    let not_done_ops = &not_done_module.blocks[0].instructions;
    assert!(
        !not_done_ops
            .iter()
            .any(|i| matches!(i.op, IrOp::Demote { .. })),
        "non-final exp vm without done must not emit Demote"
    );
    assert!(not_done_ops.iter().any(|i| matches!(
        i.op,
        IrOp::StoreOutput {
            location: 0,
            predicate: Some(_),
            ..
        }
    )));
}

#[test]
fn remaps_fragment_vintrp_attr_through_fragment_attr_locations() {
    let bytecode = [
        0x01, 0x00, 0x09, 0xc8, 0x0f, 0x18, 0x00, 0xf8, 0x02, 0x02, 0x02, 0x02, 0x00, 0x00, 0x81,
        0xbf,
    ];
    let make_container = |fragment_attr_locations, interpolants| DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: bytecode.to_vec(),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 0,
            input_vgpr_count: 0,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants,
            vertex_inputs: Vec::new(),
            fragment_attr_locations,
            mesh: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [7u8; 32],
    };

    let remapped =
        lift_with_registered(&make_container(vec![1], vec![(1, InterpolationMode::Flat)]));
    assert!(remapped.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::LoadInput {
            location: 1,
            interpolation: InterpolationMode::Flat,
        }
    )));

    let unmapped = lift_with_registered(&make_container(Vec::new(), Vec::new()));
    assert!(unmapped.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::LoadInput {
            location: 0,
            interpolation: InterpolationMode::Smooth,
        }
    )));
}
