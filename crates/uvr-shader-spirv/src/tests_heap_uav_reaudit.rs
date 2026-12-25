// SPDX-License-Identifier: MIT

use std::time::Instant;

use spirv::Op;
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, BuiltInKind, ComparePredicate, ImageDim, IndexUniformity,
    IrBlock, IrModule, IrOp, IrType, LoweringFeatureFlags, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, ResourceBinding,
    ResourceKind, ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize,
    verify_module,
};

use crate::policy_scan::scan_module;
use crate::tests_compute_audit::validate_spirv;
use crate::tests_resource_heap::{
    count_descriptor_vars, emit_module, inst, parse_module, target_with,
};

fn compute_module(bindings: Vec<ResourceBinding>, blocks: Vec<IrBlock>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings,
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

fn count_op(module: &rspirv::dr::Module, op: Op) -> usize {
    module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|i| i.class.opcode == op)
        .count()
}

fn written_buffer_srv_uav_insts() -> Vec<uvr_shader_core::IrInst> {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let coord_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let texel_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let void_ty = IrType::Void;
    let buf0 = ResourceRef::Binding(0);
    let reload = IrOp::BufferLoad {
        buffer: buf0,
        byte_offset: ValueId(0),
        coherent: false,
    };
    let heap = |id: u32| ResourceRef::Heap {
        index: ValueId(id),
        uniformity: IndexUniformity::DrawUniform,
    };
    vec![
        inst(Some(0), u32_ty, IrOp::Const { bits: 0 }),
        inst(Some(1), u32_ty, IrOp::Const { bits: 9 }),
        inst(
            Some(2),
            coord_ty,
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(0)],
            },
        ),
        inst(Some(3), texel_ty, IrOp::Const { bits: 0 }),
        inst(Some(4), u32_ty, reload.clone()),
        inst(
            None,
            void_ty,
            IrOp::ImageStore {
                texture: heap(4),
                dim: ImageDim::D2,
                coords: ValueId(2),
                sample: None,
                value: ValueId(3),
                predicate: None,
                coherent: false,
            },
        ),
        inst(
            None,
            void_ty,
            IrOp::BufferStore {
                buffer: buf0,
                byte_offset: ValueId(0),
                value: ValueId(1),
                predicate: None,
                coherent: false,
            },
        ),
        inst(Some(5), u32_ty, reload),
        inst(
            Some(6),
            texel_ty,
            IrOp::ImageLoad {
                texture: heap(5),
                dim: ImageDim::D2,
                coords: ValueId(2),
                sample: None,
                lod: Some(ValueId(0)),
                coherent: false,
            },
        ),
        inst(
            Some(7),
            IrType::Scalar(ScalarType::F32),
            IrOp::Extract {
                vector: ValueId(6),
                index: 0,
            },
        ),
        inst(Some(8), u32_ty, IrOp::Bitcast { value: ValueId(7) }),
        inst(
            None,
            void_ty,
            IrOp::BufferStore {
                buffer: buf0,
                byte_offset: ValueId(0),
                value: ValueId(8),
                predicate: None,
                coherent: false,
            },
        ),
        inst(None, void_ty, IrOp::Return),
    ]
}

fn build_written_buffer_srv_uav_module() -> IrModule {
    let bindings = vec![
        ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
        ResourceBinding::new(
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapSampledImages,
            BindingCount::Unbounded,
        ),
        ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapStorageImages,
            BindingCount::Unbounded,
        ),
    ];
    compute_module(
        bindings,
        vec![IrBlock {
            id: BlockId(0),
            instructions: written_buffer_srv_uav_insts(),
        }],
    )
}

#[test]
fn written_buffer_does_not_merge_srv_image_load_into_storage_heap() {
    let module = build_written_buffer_srv_uav_module();
    assert_eq!(verify_module(&module), Ok(()));
    let target = target_with(LoweringFeatureFlags::all(), 32, 64);
    let words = match emit_module(&module, &target) {
        Ok(words) => words,
        Err(err) => panic!("written buffer SRV/UAV split must emit, got {err}"),
    };
    validate_spirv(&words);
    let parsed = parse_module(&words);
    assert_eq!(count_op(&parsed, Op::ImageFetch), 1);
    assert_eq!(count_op(&parsed, Op::ImageRead), 0);
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            RESOURCE_HEAP_BINDING
        ),
        1
    );
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING
        ),
        1
    );
}

fn push_chain_step(
    insts: &mut Vec<uvr_shader_core::IrInst>,
    next: &mut u32,
    prev: &mut ValueId,
    acc: &mut ValueId,
    step: u32,
) {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let size_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U32,
    };
    let alt = ValueId(*next);
    let cur = ValueId(*next + 1);
    let queried = ValueId(*next + 2);
    let width = ValueId(*next + 3);
    let sum = ValueId(*next + 4);
    *next += 5;
    let heap = ResourceRef::Heap {
        index: cur,
        uniformity: IndexUniformity::DrawUniform,
    };
    insts.extend([
        inst(
            Some(alt.0),
            u32_ty,
            IrOp::Const {
                bits: u64::from(step + 1),
            },
        ),
        inst(
            Some(cur.0),
            u32_ty,
            IrOp::Select {
                cond: ValueId(2),
                if_true: *prev,
                if_false: alt,
            },
        ),
        inst(
            None,
            IrType::Void,
            IrOp::ImageStore {
                texture: heap,
                dim: ImageDim::D2,
                coords: ValueId(3),
                sample: None,
                value: ValueId(4),
                predicate: None,
                coherent: false,
            },
        ),
        inst(
            Some(queried.0),
            size_ty,
            IrOp::ImageQuerySize {
                texture: heap,
                dim: ImageDim::D2,
                lod: ValueId(0),
            },
        ),
        inst(
            Some(width.0),
            u32_ty,
            IrOp::Extract {
                vector: queried,
                index: 0,
            },
        ),
        inst(
            Some(sum.0),
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: *acc,
                rhs: width,
            },
        ),
    ]);
    *prev = cur;
    *acc = sum;
}

fn build_select_phi_chain_block0(n: u32) -> (IrBlock, ValueId, ValueId, u32) {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let bool_ty = IrType::Scalar(ScalarType::Bool);
    let coord_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let texel_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let mut insts = vec![
        inst(Some(0), u32_ty, IrOp::Const { bits: 0 }),
        inst(
            Some(1),
            u32_ty,
            IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
        ),
        inst(
            Some(2),
            bool_ty,
            IrOp::Compare {
                predicate: ComparePredicate::Ne,
                lhs: ValueId(1),
                rhs: ValueId(0),
            },
        ),
        inst(
            Some(3),
            coord_ty,
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(0)],
            },
        ),
        inst(Some(4), texel_ty, IrOp::Const { bits: 0 }),
    ];
    let mut next = 5u32;
    let mut prev = ValueId(0);
    let mut acc = ValueId(0);
    for i in 0..n {
        push_chain_step(&mut insts, &mut next, &mut prev, &mut acc, i);
    }
    insts.push(inst(
        None,
        IrType::Void,
        IrOp::Branch { target: BlockId(1) },
    ));
    (
        IrBlock {
            id: BlockId(0),
            instructions: insts,
        },
        prev,
        acc,
        next,
    )
}

fn build_select_phi_chain_module(n: u32) -> IrModule {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let size_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U32,
    };
    let void_ty = IrType::Void;
    let bindings = vec![
        ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
        ResourceBinding::new(
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            ResourceKind::ResourceHeapStorageImages,
            BindingCount::Unbounded,
        ),
    ];
    let (block0, prev, acc, next) = build_select_phi_chain_block0(n);
    let phi_idx = ValueId(next);
    let phi_query = ValueId(next + 1);
    let phi_w = ValueId(next + 2);
    let final_sum = ValueId(next + 3);
    let block1 = IrBlock {
        id: BlockId(1),
        instructions: vec![
            inst(
                Some(phi_idx.0),
                u32_ty,
                IrOp::Phi {
                    incoming: vec![(BlockId(0), prev)],
                },
            ),
            inst(
                Some(phi_query.0),
                size_ty,
                IrOp::ImageQuerySize {
                    texture: ResourceRef::Heap {
                        index: phi_idx,
                        uniformity: IndexUniformity::DrawUniform,
                    },
                    dim: ImageDim::D2,
                    lod: ValueId(0),
                },
            ),
            inst(
                Some(phi_w.0),
                u32_ty,
                IrOp::Extract {
                    vector: phi_query,
                    index: 0,
                },
            ),
            inst(
                Some(final_sum.0),
                u32_ty,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: acc,
                    rhs: phi_w,
                },
            ),
            inst(
                None,
                void_ty,
                IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    value: final_sum,
                    predicate: None,
                    coherent: false,
                },
            ),
            inst(None, void_ty, IrOp::Return),
        ],
    };
    compute_module(bindings, vec![block0, block1])
}

#[test]
fn heap_uav_select_phi_chain_800_stays_linear_under_20ms() {
    let n = 800u32;
    let module = build_select_phi_chain_module(n);
    assert_eq!(verify_module(&module), Ok(()));

    let scan_start = Instant::now();
    let usage = match scan_module(&module) {
        Ok(usage) => usage,
        Err(err) => panic!("n=800 chain must scan, got {err}"),
    };
    let scan_elapsed = scan_start.elapsed();
    assert!(
        usage.resource_heap_sampled_images.is_empty(),
        "all 801 queries must route to Set 8 storage images"
    );
    assert_eq!(
        usage.resource_heap_uav_query_keys.len(),
        usize::try_from(n + 1).unwrap_or(0)
    );

    let target = target_with(LoweringFeatureFlags::all(), 32, 64);
    let emit_start = Instant::now();
    let words = match emit_module(&module, &target) {
        Ok(words) => words,
        Err(err) => panic!("n=800 chain must emit, got {err}"),
    };
    let emit_elapsed = emit_start.elapsed();
    let scan_budget_ms = if cfg!(debug_assertions) { 100 } else { 20 };
    assert!(
        scan_elapsed.as_millis() < scan_budget_ms,
        "n=800 Select/Phi chain scan_module took {scan_elapsed:?}"
    );
    let emit_budget_ms = if cfg!(debug_assertions) { 200 } else { 20 };
    assert!(
        emit_elapsed.as_millis() < emit_budget_ms,
        "n=800 Select/Phi chain emit_module took {emit_elapsed:?}"
    );
    validate_spirv(&words);
    let parsed = parse_module(&words);
    assert_eq!(
        count_op(&parsed, Op::ImageQuerySize),
        usize::try_from(n + 1).unwrap_or(0)
    );
    assert_eq!(count_op(&parsed, Op::ImageQuerySizeLod), 0);
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING
        ),
        1
    );
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            RESOURCE_HEAP_BINDING
        ),
        0
    );
}
