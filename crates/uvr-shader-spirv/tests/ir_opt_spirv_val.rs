// SPDX-License-Identifier: MIT

use std::io::Write;
use std::process::{Command, Stdio};

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType,
    LoweringFeatureFlags, LoweringTarget, MemoryScope, OptimizationConfig, OptimizationProfile,
    ResourceBinding, ResourceKind, ResourceRef, RootArgumentLayout, ScalarType, ShaderStage,
    SpirvEmitterSlot, SubgroupOp, UnaryOp, ValueId, WaveSize, optimize_module_with_config,
    profile_passes, run_pass, verify_module,
};

fn spirv_lowering_target() -> LoweringTarget {
    LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(16),
        subgroup_max_size: Some(32),
        max_compute_workgroup_subgroups: Some(64),
        max_compute_shared_memory_bytes: 32_768,
        max_uniform_buffer_bytes: 65_536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE | PipelineStageMask::MESH,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features: LoweringFeatureFlags::all(),
    }
}

fn val(id: u32, result_type: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: Some(ValueId(id)),
        result_type,
        op,
    }
}

fn void_op(op: IrOp) -> IrInst {
    IrInst {
        result: None,
        result_type: IrType::Void,
        op,
    }
}

fn bin_val(id: u32, ty: IrType, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> IrInst {
    val(id, ty, IrOp::Binary { op, lhs, rhs })
}

fn c32(id: u32, bits: u64) -> IrInst {
    val(id, IrType::Scalar(ScalarType::U32), IrOp::Const { bits })
}

fn bstore(off: u32, value: u32) -> IrInst {
    void_op(IrOp::BufferStore {
        buffer: ResourceRef::Binding(0),
        byte_offset: ValueId(off),
        value: ValueId(value),
        predicate: None,
    })
}

fn bload(id: u32, off: u32) -> IrInst {
    val(
        id,
        IrType::Scalar(ScalarType::U32),
        IrOp::BufferLoad {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(off),
        },
    )
}

fn validate_spirv(words: &[u32]) {
    let explicit_bin = std::env::var_os("SPIRV_VAL_BIN");
    let program = explicit_bin
        .as_deref()
        .unwrap_or_else(|| std::ffi::OsStr::new("spirv-val"));
    let mut child = match Command::new(program)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) => {
            if explicit_bin.is_none() && err.kind() == std::io::ErrorKind::NotFound {
                return;
            }
            panic!(
                "failed spawning spirv validator ({}): {err}",
                program.to_string_lossy()
            );
        }
    };
    let Some(mut stdin) = child.stdin.take() else {
        panic!("spirv validator stdin pipe unavailable");
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Err(err) = stdin.write_all(&bytes) {
        panic!("failed writing SPIR-V to spirv-val: {err}");
    }
    drop(stdin);
    match child.wait_with_output() {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
    }
}

fn optimize_verifying_each_pass(module: &IrModule, profile: OptimizationProfile) -> IrModule {
    let mut stepped = module.clone();
    let passes = profile_passes(profile);
    match profile {
        OptimizationProfile::Tier1FastCold => {
            for &pass in passes {
                if run_pass(&mut stepped, pass) {
                    assert_eq!(verify_module(&stepped), Ok(()));
                }
                assert_eq!(verify_module(&stepped), Ok(()));
            }
        }
        OptimizationProfile::Tier2HotThroughput => {
            if run_pass(&mut stepped, passes[0]) {
                assert_eq!(verify_module(&stepped), Ok(()));
            }
            let inst_count: usize = stepped.blocks.iter().map(|b| b.instructions.len()).sum();
            let budget = inst_count
                .saturating_add(stepped.blocks.len())
                .saturating_add(1);
            for _ in 0..budget {
                let mut iter_changed = false;
                for &pass in &passes[1..] {
                    if run_pass(&mut stepped, pass) {
                        iter_changed = true;
                    }
                    assert_eq!(verify_module(&stepped), Ok(()));
                }
                if !iter_changed {
                    break;
                }
            }
        }
    }
    let Ok((direct, report)) =
        optimize_module_with_config(module, OptimizationConfig::new(profile))
    else {
        panic!("optimize_module_with_config failed");
    };
    assert!(report.converged);
    assert_eq!(direct, stepped);
    direct
}

fn emit_and_validate_all_profiles(module: &IrModule) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    assert_eq!(verify_module(module), Ok(()));
    let mut store = LayerStore::new();
    uvr_shader_spirv::register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("spirv emitter must register");
    };
    let target = spirv_lowering_target();
    let emit_valid = |m: &IrModule| {
        let Ok(bin) = emitter.emit(m, &target) else {
            panic!("module must emit");
        };
        validate_spirv(&bin.words);
        bin.words
    };
    let orig = emit_valid(module);
    let t1 = emit_valid(&optimize_verifying_each_pass(
        module,
        OptimizationProfile::Tier1FastCold,
    ));
    let t2 = emit_valid(&optimize_verifying_each_pass(
        module,
        OptimizationProfile::Tier2HotThroughput,
    ));
    (orig, t1, t2)
}

fn build_loop_exit_block() -> IrBlock {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let sh_store = || {
        void_op(IrOp::SharedStore {
            byte_offset: ValueId(0),
            value: ValueId(11),
            predicate: None,
        })
    };
    let sh_load = |id| {
        val(
            id,
            u32_t,
            IrOp::SharedLoad {
                byte_offset: ValueId(0),
            },
        )
    };
    IrBlock {
        id: BlockId(3),
        instructions: vec![
            sh_store(),
            sh_store(),
            sh_load(30),
            void_op(IrOp::Barrier {
                execution: Some(MemoryScope::Workgroup),
                memory: MemoryScope::Workgroup,
            }),
            sh_load(31),
            bin_val(32, u32_t, BinaryOp::Add, ValueId(30), ValueId(31)),
            bstore(0, 32),
            void_op(IrOp::Return),
        ],
    }
}

fn build_loop_body_block() -> IrBlock {
    let u32_t = IrType::Scalar(ScalarType::U32);
    IrBlock {
        id: BlockId(2),
        instructions: vec![
            bin_val(20, u32_t, BinaryOp::Mul, ValueId(2), ValueId(4)),
            bin_val(21, u32_t, BinaryOp::Mul, ValueId(4), ValueId(2)),
            bin_val(22, u32_t, BinaryOp::Add, ValueId(20), ValueId(21)),
            val(
                23,
                u32_t,
                IrOp::BitFieldExtract {
                    value: ValueId(22),
                    offset: ValueId(0),
                    count: ValueId(5),
                    signed: false,
                },
            ),
            bin_val(25, u32_t, BinaryOp::Add, ValueId(11), ValueId(23)),
            bin_val(24, u32_t, BinaryOp::Add, ValueId(10), ValueId(1)),
            void_op(IrOp::Branch { target: BlockId(1) }),
        ],
    }
}

fn module_for_stage(stage: ShaderStage, blocks: Vec<IrBlock>) -> IrModule {
    let workgroup_size = if stage == ShaderStage::Compute {
        [32, 1, 1]
    } else {
        [1, 1, 1]
    };
    IrModule {
        stage,
        hw_stage: stage,
        wave_size: WaveSize::Wave32,
        workgroup_size,
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

#[test]
fn validates_compute_loop_with_licm_gvn_bitfield_and_shared_memory() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let module = module_for_stage(
        ShaderStage::Compute,
        vec![
            IrBlock {
                id: BlockId(9),
                instructions: vec![void_op(IrOp::Return)],
            },
            build_loop_exit_block(),
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(
                        10,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(2), ValueId(24))],
                        },
                    ),
                    val(
                        11,
                        u32_t,
                        IrOp::Phi {
                            incoming: vec![(BlockId(0), ValueId(0)), (BlockId(2), ValueId(25))],
                        },
                    ),
                    val(
                        12,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(10),
                            rhs: ValueId(3),
                        },
                    ),
                    void_op(IrOp::LoopMerge {
                        merge_block: BlockId(3),
                        continue_block: BlockId(2),
                    }),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(12),
                        true_target: BlockId(2),
                        false_target: BlockId(3),
                        merge_block: None,
                    }),
                ],
            },
            build_loop_body_block(),
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    c32(0, 0),
                    c32(1, 1),
                    bload(2, 0),
                    c32(3, 8),
                    c32(4, 3),
                    c32(5, 16),
                    void_op(IrOp::Branch { target: BlockId(1) }),
                ],
            },
        ],
    );

    let (orig, t1, t2) = emit_and_validate_all_profiles(&module);
    assert!(t1.len() <= orig.len());
    assert!(t2.len() < orig.len());
}

fn build_branch_subgroup_merge_block() -> IrBlock {
    let u32_t = IrType::Scalar(ScalarType::U32);
    IrBlock {
        id: BlockId(3),
        instructions: vec![
            val(
                7,
                u32_t,
                IrOp::Phi {
                    incoming: vec![(BlockId(1), ValueId(5)), (BlockId(2), ValueId(6))],
                },
            ),
            val(
                8,
                u32_t,
                IrOp::Unary {
                    op: UnaryOp::Not,
                    value: ValueId(7),
                },
            ),
            val(
                9,
                u32_t,
                IrOp::Unary {
                    op: UnaryOp::Not,
                    value: ValueId(8),
                },
            ),
            c32(10, 0),
            bstore(10, 9),
            void_op(IrOp::Return),
        ],
    }
}

#[test]
fn validates_compute_branch_folding_and_subgroup_preservation() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let module = module_for_stage(
        ShaderStage::Compute,
        vec![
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
                    c32(1, 4),
                    c32(2, 8),
                    val(
                        3,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(1),
                            rhs: ValueId(2),
                        },
                    ),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(3),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(3)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    val(
                        4,
                        bool_t,
                        IrOp::Compare {
                            predicate: ComparePredicate::Lt,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    ),
                    val(
                        5,
                        u32_t,
                        IrOp::Subgroup {
                            op: SubgroupOp::Ballot,
                            args: vec![ValueId(4)],
                        },
                    ),
                    void_op(IrOp::Branch { target: BlockId(3) }),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![c32(6, 0xDEAD), void_op(IrOp::Branch { target: BlockId(3) })],
            },
            build_branch_subgroup_merge_block(),
        ],
    );

    let (orig, t1, t2) = emit_and_validate_all_profiles(&module);
    assert!(t1.len() <= orig.len());
    assert!(t2.len() < orig.len());
}

#[test]
fn validates_unreachable_merge_stub_and_fragment_helper_store_load() {
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let stub_module = module_for_stage(
        ShaderStage::Fragment,
        vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    c32(0, 0),
                    c32(1, 7),
                    bstore(0, 1),
                    bload(2, 0),
                    val(3, bool_t, IrOp::IsHelperInvocation),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(3),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(3)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![
                    void_op(IrOp::Demote { predicate: None }),
                    void_op(IrOp::Return),
                ],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![bstore(0, 2), void_op(IrOp::Return)],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![void_op(IrOp::Unreachable)],
            },
        ],
    );

    let (orig, t1, t2) = emit_and_validate_all_profiles(&stub_module);
    assert!(t1.len() <= orig.len() && t2.len() <= orig.len());
}
