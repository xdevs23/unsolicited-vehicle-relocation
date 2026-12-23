// SPDX-License-Identifier: MIT

use std::io::Write;
use std::process::{Command, Stdio};

use spirv::Op;
use uvr_shader_core::{
    AtomicOp, BindingCount, BlockId, EmissionErrorKind, ImageConstOffset, ImageDim, ImageOffset,
    ImageSampleLod, IrBlock, IrModule, IrOp, IrType, ResourceBinding, ResourceKind, ResourceRef,
    ScalarType, ShaderError, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};

pub(super) fn fixed_binding(set: u32, binding: u32, kind: ResourceKind) -> ResourceBinding {
    ResourceBinding::new(set, binding, kind, BindingCount::Fixed(1))
}

pub(super) fn validate_spirv(words: &[u32]) {
    let explicit_bin = std::env::var_os("SPIRV_VAL_BIN");
    let program = explicit_bin
        .as_deref()
        .unwrap_or_else(|| std::ffi::OsStr::new("spirv-val"));
    let mut child = match Command::new(program)
        .args(["--target-env", "vulkan1.2", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) => {
            assert!(
                explicit_bin.is_none(),
                "failed spawning SPIRV_VAL_BIN ({}): {err}",
                program.to_string_lossy()
            );
            return;
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        if let Err(err) = stdin.write_all(&bytes) {
            panic!("failed writing SPIR-V to spirv-val: {err}");
        }
    }
    match child.wait_with_output() {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
    }
}

pub(super) fn collect_body_ops(words: &[u32]) -> Vec<Op> {
    let spv = decode_spirv_module(words);
    spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| i.class.opcode))
        .collect()
}

fn build_image_atomic_tail(u32_t: IrType) -> Vec<uvr_shader_core::IrInst> {
    vec![
        val(
            11,
            u32_t,
            IrOp::ImageAtomic {
                op: AtomicOp::Exchange,
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(4),
                sample: None,
                value: ValueId(10),
                predicate: None,
            },
        ),
        val(
            12,
            u32_t,
            IrOp::ImageAtomicCompareExchange {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(4),
                sample: None,
                comparator: ValueId(11),
                value: ValueId(2),
                predicate: Some(ValueId(3)),
            },
        ),
        void_op(IrOp::LoopMerge {
            merge_block: BlockId(2),
            continue_block: BlockId(1),
        }),
        void_op(IrOp::BranchConditional {
            cond: ValueId(3),
            true_target: BlockId(1),
            false_target: BlockId(2),
            merge_block: None,
        }),
    ]
}

fn build_atomic_loop_body() -> Vec<uvr_shader_core::IrInst> {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let mut insts = vec![
        val(
            5,
            u32_t,
            IrOp::BufferAtomicCompareExchange {
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                comparator: ValueId(1),
                value: ValueId(2),
                predicate: Some(ValueId(3)),
            },
        ),
        val(
            6,
            u32_t,
            IrOp::BufferAtomic {
                op: AtomicOp::IncWrap,
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                value: ValueId(5),
                predicate: Some(ValueId(3)),
            },
        ),
        val(
            7,
            u32_t,
            IrOp::BufferAtomic {
                op: AtomicOp::CSub,
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                value: ValueId(6),
                predicate: None,
            },
        ),
        val(
            8,
            u32_t,
            IrOp::BufferAtomic {
                op: AtomicOp::DecWrap,
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                value: ValueId(7),
                predicate: None,
            },
        ),
        val(
            13,
            u32_t,
            IrOp::BufferAtomic {
                op: AtomicOp::FMax,
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(0),
                value: ValueId(2),
                predicate: None,
            },
        ),
        val(
            14,
            u32_t,
            IrOp::SharedAtomic {
                op: AtomicOp::FMin,
                byte_offset: ValueId(0),
                value: ValueId(2),
                predicate: None,
            },
        ),
        val(
            9,
            u32_t,
            IrOp::SharedAtomic {
                op: AtomicOp::Add,
                byte_offset: ValueId(0),
                value: ValueId(8),
                predicate: Some(ValueId(3)),
            },
        ),
        val(
            10,
            u32_t,
            IrOp::SharedAtomicCompareExchange {
                byte_offset: ValueId(0),
                comparator: ValueId(9),
                value: ValueId(1),
                predicate: None,
            },
        ),
    ];
    insts.extend(build_image_atomic_tail(u32_t));
    insts
}

#[test]
fn emits_valid_spirv_for_cas_loop_atomics_shared_atomics_and_image_atomics() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let coord_t = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            fixed_binding(0, 0, ResourceKind::StorageBuffer),
            fixed_binding(3, 0, ResourceKind::StorageTexture),
        ],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, u32_t, IrOp::Const { bits: 0 }),
                    val(1, u32_t, IrOp::Const { bits: 1 }),
                    val(2, u32_t, IrOp::Const { bits: 7 }),
                    val(3, bool_t, IrOp::Const { bits: 1 }),
                    val(
                        4,
                        coord_t,
                        IrOp::Construct {
                            elements: vec![ValueId(0), ValueId(1)],
                        },
                    ),
                    void_op(IrOp::Branch { target: BlockId(1) }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: build_atomic_loop_body(),
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![void_op(IrOp::Return)],
            },
        ],
    };

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("predicated CAS-loop, shared, and image atomics in self-loop header must emit");
    };
    validate_spirv(&bin.words);
    let ops = collect_body_ops(&bin.words);
    assert!(ops.contains(&Op::AtomicCompareExchange));
    assert!(ops.contains(&Op::AtomicLoad));
    assert!(ops.contains(&Op::AtomicIAdd));
    assert!(ops.contains(&Op::AtomicExchange));
    assert!(ops.contains(&Op::ImageTexelPointer));
}

fn build_bias_sample_module(stage: ShaderStage) -> IrModule {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let uv_t = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F32,
    };
    let vec4_t = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    IrModule {
        stage,
        hw_stage: stage,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
        ],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, f32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    uv_t,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(
                    2,
                    vec4_t,
                    IrOp::ImageSample {
                        texture: ResourceRef::Binding(0),
                        sampler: uvr_shader_core::SamplerRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        lod: ImageSampleLod::Bias(ValueId(0)),
                        dref: None,
                        const_offset: None,
                        min_lod: None,
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    }
}

fn build_dref_grad_compute_module() -> IrModule {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let uv_t = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F32,
    };
    let vec4_t = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
        ],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, f32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    uv_t,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(
                    2,
                    f32_t,
                    IrOp::ImageSample {
                        texture: ResourceRef::Binding(0),
                        sampler: uvr_shader_core::SamplerRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        lod: ImageSampleLod::Explicit(ValueId(0)),
                        dref: Some(ValueId(0)),
                        const_offset: Some(ImageConstOffset::D2([1, -2])),
                        min_lod: None,
                    },
                ),
                val(
                    3,
                    vec4_t,
                    IrOp::ImageSample {
                        texture: ResourceRef::Binding(0),
                        sampler: uvr_shader_core::SamplerRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        lod: ImageSampleLod::Grad {
                            dx: ValueId(1),
                            dy: ValueId(1),
                        },
                        dref: None,
                        const_offset: Some(ImageConstOffset::D2([-1, 2])),
                        min_lod: None,
                    },
                ),
                val(
                    4,
                    vec4_t,
                    IrOp::ImageGather {
                        texture: ResourceRef::Binding(0),
                        sampler: uvr_shader_core::SamplerRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(1),
                        component: 0,
                        dref: Some(ValueId(2)),
                        offset: ImageOffset::Const([1, -2]),
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn emits_valid_spirv_for_dref_grad_const_offset_and_rejects_bias_in_compute() {
    let module = build_dref_grad_compute_module();
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("compute dref, grad, and dref gather must emit");
    };
    validate_spirv(&bin.words);
    let ops = collect_body_ops(&bin.words);
    assert!(ops.contains(&Op::ImageSampleDrefExplicitLod));
    assert!(ops.contains(&Op::ImageSampleExplicitLod));
    assert!(ops.contains(&Op::ImageDrefGather));

    let bias_compute = build_bias_sample_module(ShaderStage::Compute);
    assert_eq!(
        emit_via_registry(&bias_compute, &target_wave32_max()),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedOperation,
        })
    );

    let frag_bias = build_bias_sample_module(ShaderStage::Fragment);
    let Ok(frag_bin) = emit_via_registry(&frag_bias, &target_wave32_max()) else {
        panic!("fragment bias sample must emit");
    };
    validate_spirv(&frag_bin.words);
    assert!(collect_body_ops(&frag_bin.words).contains(&Op::ImageSampleImplicitLod));
}

#[test]
fn emits_valid_spirv_for_early_return_selection_with_unreachable_merge() {
    let bool_t = IrType::Scalar(ScalarType::Bool);
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![
            IrBlock {
                id: BlockId(0),
                instructions: vec![
                    val(0, bool_t, IrOp::Const { bits: 1 }),
                    void_op(IrOp::BranchConditional {
                        cond: ValueId(0),
                        true_target: BlockId(1),
                        false_target: BlockId(2),
                        merge_block: Some(BlockId(3)),
                    }),
                ],
            },
            IrBlock {
                id: BlockId(1),
                instructions: vec![void_op(IrOp::Return)],
            },
            IrBlock {
                id: BlockId(2),
                instructions: vec![void_op(IrOp::Return)],
            },
            IrBlock {
                id: BlockId(3),
                instructions: vec![void_op(IrOp::Unreachable)],
            },
        ],
    };
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("early return compute shader with unreachable merge must emit");
    };
    validate_spirv(&bin.words);
    let ops = collect_body_ops(&bin.words);
    assert!(ops.contains(&Op::SelectionMerge));
    assert!(ops.contains(&Op::Unreachable));
}
