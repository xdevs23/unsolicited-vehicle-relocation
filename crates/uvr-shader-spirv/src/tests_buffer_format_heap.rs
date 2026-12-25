// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BindingCount, BlockId, BufferElement, BufferFormat, BufferFormatAccess, BufferFormatLayout,
    BufferNumericFormat, GLOBAL_VA_TABLE_DESCRIPTOR_SET, IndexUniformity, IrBlock, IrInst,
    IrModule, IrOp, IrType, LoweringFeatureFlags, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STRIDE_BINDING, ResourceBinding, ResourceKind,
    ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{val, void_op};
use crate::tests_compute_audit::validate_spirv;
use crate::tests_resource_heap::{emit_module, target_with};
use crate::tests_spirv_interp::{BufferMemory, run_single_invocation};

const HEAP: (u32, u32) = (RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_BINDING);
const HEAP_META: (u32, u32) = (GLOBAL_VA_TABLE_DESCRIPTOR_SET, RESOURCE_HEAP_STRIDE_BINDING);
const HEAP_SLOT: u64 = 1;
const DESCRIPTOR_OFFSET_SHIFT: u32 = 4;

pub(crate) fn heap_module(instructions: Vec<IrInst>) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            ResourceBinding::new(
                HEAP.0,
                HEAP.1,
                ResourceKind::ResourceHeapBuffers,
                BindingCount::Unbounded,
            ),
            ResourceBinding::new(
                HEAP_META.0,
                HEAP_META.1,
                ResourceKind::ResourceHeapStrideTable,
                BindingCount::Fixed(1),
            ),
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

fn copy_first_element_to_second(uniformity: IndexUniformity) -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let access = BufferFormatAccess::dwords(2);
    let buffer = ResourceRef::Heap {
        index: ValueId(0),
        uniformity,
    };
    heap_module(vec![
        val(0, u32_t, IrOp::Const { bits: HEAP_SLOT }),
        val(1, u32_t, IrOp::Const { bits: 0 }),
        val(2, u32_t, IrOp::Const { bits: 4 }),
        val(
            3,
            access.value_type(),
            IrOp::BufferFormatLoad {
                buffer,
                byte_offset: ValueId(1),
                access,
                coherent: false,
            },
        ),
        val(
            4,
            u32_t,
            IrOp::Extract {
                vector: ValueId(3),
                index: 0,
            },
        ),
        val(
            5,
            u32_t,
            IrOp::Extract {
                vector: ValueId(3),
                index: 1,
            },
        ),
        val(
            6,
            access.value_type(),
            IrOp::Construct {
                elements: vec![ValueId(5), ValueId(4)],
            },
        ),
        void_op(IrOp::BufferFormatStore {
            buffer,
            byte_offset: ValueId(2),
            access,
            value: ValueId(6),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ])
}

#[test]
fn heap_descriptors_supply_the_format_for_typed_loads_and_stores() {
    let Some(element) = BufferFormat::typed(BufferFormatLayout::Rg16, BufferNumericFormat::Uint)
        .and_then(|format| BufferElement::new(4, format))
    else {
        panic!("16_16_UINT must be a buffer format");
    };
    for uniformity in [IndexUniformity::DrawUniform, IndexUniformity::NonUniform] {
        let module = copy_first_element_to_second(uniformity);
        let target = target_with(LoweringFeatureFlags::all(), 32, 64);
        let words = match emit_module(&module, &target) {
            Ok(words) => words,
            Err(err) => panic!("typed heap access must emit: {err}"),
        };
        validate_spirv(&words);
        let memory = run_single_invocation(
            &words,
            BufferMemory::from([
                (HEAP, vec![7, 0xBEEF_1234, 8, 9]),
                (
                    HEAP_META,
                    vec![0, 0, element.pack(), DESCRIPTOR_OFFSET_SHIFT],
                ),
            ]),
        );
        assert_eq!(memory[&HEAP], vec![7, 0xBEEF_1234, 0x1234_BEEF, 9]);
    }
}
