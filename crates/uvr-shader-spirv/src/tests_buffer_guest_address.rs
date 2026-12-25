// SPDX-License-Identifier: MIT

use spirv::Op;
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BinaryOp, BindingCount,
    BufferElement, BufferStrideTableEntry, DESCRIPTOR_BINDING_PARAM_STRIDE, EmissionErrorKind,
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GlobalVaTableEntry,
    GlobalVaTableHeader, IndexUniformity, IrErrorKind, IrInst, IrModule, IrOp, IrType,
    LoweringFeatureFlags, ResourceBinding, ResourceKind, ResourceRef, ScalarType, ShaderError,
    ShaderStage, ValueId, WaveSize, pack_buffer_stride_table, verify_module,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_buffer_format::compute_module;
use crate::tests_compute_audit::validate_spirv;
use crate::tests_spirv_interp::run_single_invocation;

const U32: IrType = IrType::Scalar(ScalarType::U32);
const U64: IrType = IrType::Scalar(ScalarType::U64);
const DATA: u32 = 0;
const VIEW_BINDING: u32 = 5 * DESCRIPTOR_BINDING_PARAM_STRIDE + 2;
const VIEW_ADDRESS: u64 = 0x0012_3456_7800;
const STRIDE_TABLE_SLOT: (u32, u32) = (
    BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
    BUFFER_STRIDE_TABLE_BINDING,
);
const VA_TABLE_SLOT: (u32, u32) = (GLOBAL_VA_TABLE_DESCRIPTOR_SET, GLOBAL_VA_TABLE_BINDING);

fn words_of(bytes: &[u8]) -> Vec<u32> {
    let (words, rest) = bytes.as_chunks::<4>();
    assert_eq!(rest, []);
    words.iter().copied().map(u32::from_le_bytes).collect()
}

fn halves(address: u64) -> [u32; 2] {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = address.to_le_bytes();
    [
        u32::from_le_bytes([b0, b1, b2, b3]),
        u32::from_le_bytes([b4, b5, b6, b7]),
    ]
}

fn address_module(buffer: ResourceRef, address_type: IrType) -> IrModule {
    let store = |byte_offset, value| {
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(DATA),
            byte_offset: ValueId(byte_offset),
            value: ValueId(value),
            predicate: None,
            coherent: false,
        })
    };
    let instructions: Vec<IrInst> = vec![
        val(0, U32, IrOp::Const { bits: 0 }),
        val(1, U32, IrOp::Const { bits: 4 }),
        val(2, U64, IrOp::Const { bits: 32 }),
        val(
            3,
            U32,
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(DATA),
                byte_offset: ValueId(0),
                coherent: false,
            },
        ),
        val(4, address_type, IrOp::BufferGuestAddress { buffer }),
        val(5, U32, IrOp::Convert { value: ValueId(4) }),
        val(
            6,
            U64,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: ValueId(4),
                rhs: ValueId(2),
            },
        ),
        val(7, U32, IrOp::Convert { value: ValueId(6) }),
        store(0, 5),
        store(1, 7),
        void_op(IrOp::Return),
    ];
    let mut module = compute_module(instructions);
    module.bindings.push(ResourceBinding::new(
        GLOBAL_VA_TABLE_DESCRIPTOR_SET,
        GLOBAL_VA_TABLE_BINDING,
        ResourceKind::GlobalVaTable,
        BindingCount::Fixed(1),
    ));
    module
}

fn heap_view() -> ResourceRef {
    ResourceRef::Heap {
        index: ValueId(3),
        uniformity: IndexUniformity::NonUniform,
    }
}

fn emit(module: &IrModule) -> Vec<u32> {
    match emit_via_registry(module, &target_wave32_max()) {
        Ok(binary) => {
            validate_spirv(&binary.words);
            binary.words
        }
        Err(err) => panic!("guest address module must emit, got {err}"),
    }
}

fn packed_stride_table(entries: &[BufferStrideTableEntry]) -> Vec<u32> {
    let Some(bytes) = pack_buffer_stride_table(entries) else {
        panic!("stride table must pack");
    };
    words_of(&bytes)
}

fn va_table(guest_spans: &[GlobalVaTableEntry], heap_slots: &[GlobalVaTableEntry]) -> Vec<u32> {
    let count = |entries: &[GlobalVaTableEntry]| u32::try_from(entries.len()).unwrap_or(0);
    let mut bytes = GlobalVaTableHeader::new(count(guest_spans), count(heap_slots))
        .to_le_bytes()
        .to_vec();
    for entry in guest_spans.iter().chain(heap_slots) {
        bytes.extend_from_slice(&entry.to_le_bytes());
    }
    words_of(&bytes)
}

#[test]
fn bound_view_address_comes_from_its_stride_table_entry() {
    let words = emit(&address_module(ResourceRef::Binding(VIEW_BINDING), U64));
    let neighbour = VIEW_BINDING - DESCRIPTOR_BINDING_PARAM_STRIDE;
    let entry = |binding, address| {
        BufferStrideTableEntry::new(binding, BufferElement::UNSPECIFIED).with_guest_address(address)
    };
    let cases = [
        (
            vec![
                entry(1, 0xAAAA_0000),
                entry(neighbour, 0xBBBB_0000),
                entry(VIEW_BINDING, VIEW_ADDRESS),
            ],
            VIEW_ADDRESS,
        ),
        (vec![entry(neighbour, 0xBBBB_0000)], 0),
        (vec![entry(VIEW_BINDING, 0)], 0),
        (Vec::new(), 0),
    ];
    for (entries, expected) in cases {
        let memory = run_single_invocation(
            &words,
            [
                ((0, DATA), vec![0, 0]),
                (STRIDE_TABLE_SLOT, packed_stride_table(&entries)),
                (VA_TABLE_SLOT, va_table(&[], &[])),
            ]
            .into(),
        );
        assert_eq!(memory[&(0, DATA)], halves(expected), "{entries:?}");
    }
}

#[test]
fn heap_view_address_is_searched_by_slot_behind_the_guest_spans() {
    let words = emit(&address_module(heap_view(), U64));
    let spans = [
        GlobalVaTableEntry::new(0x1_0000, 0x2_0000, 0x4000),
        GlobalVaTableEntry::new(0x3_0000, 0x4_0000, 0x8000),
    ];
    let slots = [
        GlobalVaTableEntry::heap_slot(0, 0x9_0000),
        GlobalVaTableEntry::heap_slot(7, VIEW_ADDRESS),
        GlobalVaTableEntry::heap_slot(8, 0x00FF_FFFF_FF00),
        GlobalVaTableEntry::heap_slot(1_000_000, 0x5_0000),
    ];
    let slot_address = |slot, heap_slots: &[GlobalVaTableEntry]| {
        let memory = run_single_invocation(
            &words,
            [
                ((0, DATA), vec![slot, 0]),
                (STRIDE_TABLE_SLOT, packed_stride_table(&[])),
                (VA_TABLE_SLOT, va_table(&spans, heap_slots)),
            ]
            .into(),
        );
        memory[&(0, DATA)].clone()
    };
    for (slot, expected) in [
        (0, 0x9_0000),
        (7, VIEW_ADDRESS),
        (8, 0x00FF_FFFF_FF00),
        (1_000_000, 0x5_0000),
        (6, 0),
        (9, 0),
        (u32::MAX, 0),
    ] {
        assert_eq!(slot_address(slot, &slots), halves(expected), "slot {slot}");
    }
    assert_eq!(slot_address(7, &[]), halves(0));
}

#[test]
fn slot_search_is_emitted_only_for_heap_views() {
    for (buffer, searches) in [(ResourceRef::Binding(VIEW_BINDING), 1), (heap_view(), 2)] {
        let spv = decode_spirv_module(&emit(&address_module(buffer, U64)));
        let loops = spv
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.instructions)
            .filter(|inst| inst.class.opcode == Op::LoopMerge)
            .count();
        assert_eq!(loops, searches, "{buffer:?}");
    }
}

#[test]
fn guest_addresses_validate_under_wave64_emulation_and_without_16_bit_types() {
    let mut narrow = target_wave32_max();
    narrow.features -= LoweringFeatureFlags::FLOAT16 | LoweringFeatureFlags::INT16;
    for buffer in [ResourceRef::Binding(VIEW_BINDING), heap_view()] {
        for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
            let mut module = address_module(buffer, U64);
            module.wave_size = wave_size;
            module.workgroup_size = [64, 1, 1];
            for target in [target_wave32_max(), narrow] {
                match emit_via_registry(&module, &target) {
                    Ok(binary) => validate_spirv(&binary.words),
                    Err(err) => panic!("{buffer:?} {wave_size:?} must emit, got {err}"),
                }
            }
        }
    }
}

#[test]
fn guest_addresses_are_64_bit_and_need_device_addresses() {
    let narrow = address_module(ResourceRef::Binding(VIEW_BINDING), U32);
    assert!(verify_module(&narrow).is_err());
    assert!(matches!(
        emit_via_registry(&narrow, &target_wave32_max()),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::TypeMismatch,
            ..
        })
    ));

    let mut without_addresses = target_wave32_max();
    without_addresses.features -= LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS;
    let mut module = address_module(ResourceRef::Binding(VIEW_BINDING), U64);
    module
        .bindings
        .retain(|binding| !binding.kind.is_global_va_table());
    assert_eq!(
        emit_via_registry(&module, &without_addresses).err(),
        Some(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedGlobalMemory,
        })
    );
}
