// SPDX-License-Identifier: MIT

use rspirv::dr::{Instruction, Module, Operand};
use spirv::{Capability, GlslStd450Op as GLOp, Op, StorageClass, Word};
use uvr_shader_core::{
    BinaryOp, BlockId, CodeDataTable, ComparePredicate, EmissionErrorKind, IrBlock, IrInst,
    IrModule, IrOp, IrType, ResourceRef, ScalarType, ShaderError, ShaderStage, SubgroupOp, ValueId,
    WaveSize,
};

use crate::dual_analysis::compute_dual_values;
use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_buffer_format::compute_module;
use crate::tests_compute_audit::validate_spirv;
use crate::tests_spirv_interp::run_single_invocation;

const U32: IrType = IrType::Scalar(ScalarType::U32);
const TABLE_BYTE: u32 = 12;
const TABLE: [u32; 4] = [0x3F8C_9BA6, 0x3F80_0000, 0x3EB6_31F9, 0x3F80_0000];

fn table() -> CodeDataTable {
    let bytecode: Vec<u8> = [0u32; 3]
        .iter()
        .chain(&TABLE)
        .flat_map(|word| word.to_le_bytes())
        .collect();
    match CodeDataTable::from_bytecode(&bytecode, TABLE_BYTE) {
        Some(table) => table,
        None => panic!("table inside the bytecode must be embedded"),
    }
}

fn table_load_module(offset: Vec<IrInst>, offset_id: u32, store_byte: u32) -> IrModule {
    let mut instructions = offset;
    instructions.extend([
        val(
            20,
            U32,
            IrOp::LoadCodeData {
                byte_offset: ValueId(offset_id),
            },
        ),
        val(
            21,
            U32,
            IrOp::Const {
                bits: u64::from(store_byte),
            },
        ),
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(0),
            byte_offset: ValueId(21),
            value: ValueId(20),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ]);
    let mut module = compute_module(instructions);
    module.code_data = Some(table());
    module
}

fn buffer_offset_module() -> IrModule {
    table_load_module(
        vec![
            val(0, U32, IrOp::Const { bits: 0 }),
            val(
                1,
                U32,
                IrOp::BufferLoad {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(0),
                    coherent: false,
                },
            ),
        ],
        1,
        4,
    )
}

fn emit(module: &IrModule) -> Vec<u32> {
    match emit_via_registry(module, &target_wave32_max()) {
        Ok(binary) => binary.words,
        Err(err) => panic!("table load must emit, got {err}"),
    }
}

fn private_variables(spv: &Module) -> Vec<(Word, Word)> {
    spv.types_global_values
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::Variable
                && inst.operands[0] == Operand::StorageClass(StorageClass::Private)
        })
        .map(|inst| {
            let (Some(variable), Some(initializer)) = (inst.result_id, inst.operands.get(1)) else {
                panic!("private table must have an initializer");
            };
            (variable, initializer.unwrap_id_ref())
        })
        .collect()
}

fn table_accesses(spv: &Module, table: Word) -> Vec<&Instruction> {
    spv.functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .filter(|inst| {
            inst.class.opcode == Op::AccessChain && inst.operands[0] == Operand::IdRef(table)
        })
        .collect()
}

fn find_func_inst(spv: &Module, id: Word) -> &Instruction {
    match spv
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .find(|inst| inst.result_id == Some(id))
    {
        Some(inst) => inst,
        None => panic!("missing function instruction {id}"),
    }
}

fn find_const_u32(spv: &Module, id: Word) -> Option<u32> {
    spv.types_global_values
        .iter()
        .find(|inst| inst.result_id == Some(id) && inst.class.opcode == Op::Constant)
        .and_then(|inst| match inst.operands.first() {
            Some(Operand::LiteralBit32(bits)) => Some(*bits),
            _ => None,
        })
}

fn clamped_table_byte_offset(spv: &Module, access: &Instruction, last_word: u32) -> Word {
    let clamped_id = access.operands[1].unwrap_id_ref();
    let clamped = find_func_inst(spv, clamped_id);
    assert_eq!(clamped.class.opcode, Op::ExtInst);
    assert_eq!(
        clamped.operands[1],
        Operand::LiteralExtInstInteger(GLOp::UMin as u32)
    );
    let clamp_bound = clamped.operands[3].unwrap_id_ref();
    assert_eq!(find_const_u32(spv, clamp_bound), Some(last_word));
    let word_index = find_func_inst(spv, clamped.operands[2].unwrap_id_ref());
    assert_eq!(word_index.class.opcode, Op::ShiftRightLogical);
    let relative = find_func_inst(spv, word_index.operands[0].unwrap_id_ref());
    assert_eq!(relative.class.opcode, Op::ISub);
    relative.operands[0].unwrap_id_ref()
}

#[test]
fn table_is_a_constant_private_array_without_global_memory() {
    let words = emit(&buffer_offset_module());
    validate_spirv(&words);
    let spv = decode_spirv_module(&words);
    let [(_, initializer)] = private_variables(&spv)[..] else {
        panic!("exactly one private table must be declared");
    };
    let global = |id: Word| match spv
        .types_global_values
        .iter()
        .find(|inst| inst.result_id == Some(id))
    {
        Some(inst) => inst,
        None => panic!("missing global {id}"),
    };
    let composite = global(initializer);
    assert_eq!(composite.class.opcode, Op::ConstantComposite);
    let words: Vec<Operand> = composite
        .operands
        .iter()
        .map(|word| global(word.unwrap_id_ref()).operands[0].clone())
        .collect();
    assert_eq!(words, TABLE.map(Operand::LiteralBit32));
    assert!(!has_capability(
        &spv,
        Capability::PhysicalStorageBufferAddresses
    ));
    assert!(!has_capability(&spv, Capability::Int64));
}

#[test]
fn table_loads_return_the_word_in_range_and_zero_outside() {
    let words = emit(&buffer_offset_module());
    let spv = decode_spirv_module(&words);
    let [(table, _)] = private_variables(&spv)[..] else {
        panic!("exactly one private table must be declared");
    };
    let accesses = table_accesses(&spv, table);
    assert_eq!(accesses.len(), 1);
    let last_word = u32::try_from(TABLE.len() - 1).unwrap_or(0);
    let offset_id = clamped_table_byte_offset(&spv, accesses[0], last_word);
    assert_ne!(offset_id, 0);
    let mut expectations: Vec<(u32, u32)> = (TABLE_BYTE..).step_by(4).zip(TABLE).collect();
    expectations.extend([
        (0, 0),
        (TABLE_BYTE - 4, 0),
        (TABLE_BYTE + 16, 0),
        (u32::MAX - 3, 0),
    ]);
    for (byte, expected) in expectations {
        let memory = run_single_invocation(&words, [((0, 0), vec![byte, 0xDEAD])].into());
        assert_eq!(memory[&(0, 0)], [byte, expected], "byte {byte}");
    }
}

#[test]
fn wave64_emits_lane_varying_loads_once_per_half() {
    let lane_offset = vec![
        val(
            0,
            U32,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        val(1, U32, IrOp::Const { bits: 2 }),
        val(
            2,
            U32,
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs: ValueId(0),
                rhs: ValueId(1),
            },
        ),
    ];
    let uniform_offset = vec![val(
        2,
        U32,
        IrOp::Const {
            bits: u64::from(TABLE_BYTE),
        },
    )];
    let last_word = u32::try_from(TABLE.len() - 1).unwrap_or(0);
    for (offset, expected_accesses) in [(lane_offset, 2usize), (uniform_offset, 1usize)] {
        let mut module = table_load_module(offset, 2, 4);
        module.wave_size = WaveSize::Wave64;
        module.workgroup_size = [64, 1, 1];
        let words = emit(&module);
        validate_spirv(&words);
        let spv = decode_spirv_module(&words);
        let [(table, _)] = private_variables(&spv)[..] else {
            panic!("exactly one private table must be declared");
        };
        let accesses = table_accesses(&spv, table);
        assert_eq!(accesses.len(), expected_accesses);
        let byte_offsets: Vec<Word> = accesses
            .iter()
            .map(|access| clamped_table_byte_offset(&spv, access, last_word))
            .collect();
        if expected_accesses == 2 {
            assert_ne!(
                accesses[0].operands[1], accesses[1].operands[1],
                "Wave64 halves must clamp distinct indices"
            );
            assert_ne!(
                byte_offsets[0], byte_offsets[1],
                "Wave64 halves must load from distinct lane-half offsets"
            );
        }
    }
}

fn wave64_lane_load_block() -> IrBlock {
    IrBlock {
        id: BlockId(1),
        instructions: vec![
            val(
                3,
                U32,
                IrOp::Subgroup {
                    op: SubgroupOp::LaneId,
                    args: Vec::new(),
                },
            ),
            val(4, U32, IrOp::Const { bits: 2 }),
            val(
                5,
                U32,
                IrOp::Binary {
                    op: BinaryOp::Shl,
                    lhs: ValueId(3),
                    rhs: ValueId(4),
                },
            ),
            val(
                6,
                U32,
                IrOp::Const {
                    bits: u64::from(TABLE_BYTE),
                },
            ),
            val(
                7,
                U32,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: ValueId(5),
                    rhs: ValueId(6),
                },
            ),
            val(
                8,
                U32,
                IrOp::LoadCodeData {
                    byte_offset: ValueId(7),
                },
            ),
            void_op(IrOp::Branch { target: BlockId(3) }),
        ],
    }
}

fn wave64_dual_phi_blocks() -> Vec<IrBlock> {
    let bool_ty = IrType::Scalar(ScalarType::Bool);
    vec![
        IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, U32, IrOp::Const { bits: 0 }),
                val(
                    1,
                    U32,
                    IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(0),
                        coherent: false,
                    },
                ),
                val(
                    2,
                    bool_ty,
                    IrOp::Compare {
                        predicate: ComparePredicate::Ne,
                        lhs: ValueId(1),
                        rhs: ValueId(0),
                    },
                ),
                void_op(IrOp::BranchConditional {
                    cond: ValueId(2),
                    true_target: BlockId(1),
                    false_target: BlockId(2),
                    merge_block: Some(BlockId(3)),
                }),
            ],
        },
        wave64_lane_load_block(),
        IrBlock {
            id: BlockId(2),
            instructions: vec![
                val(9, U32, IrOp::Const { bits: 0xDEAD }),
                void_op(IrOp::Branch { target: BlockId(3) }),
            ],
        },
        IrBlock {
            id: BlockId(3),
            instructions: vec![
                val(
                    10,
                    U32,
                    IrOp::Phi {
                        incoming: vec![(BlockId(1), ValueId(8)), (BlockId(2), ValueId(9))],
                    },
                ),
                val(11, U32, IrOp::Const { bits: 4 }),
                void_op(IrOp::BufferStore {
                    buffer: ResourceRef::Binding(0),
                    byte_offset: ValueId(11),
                    value: ValueId(10),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        },
    ]
}

#[test]
fn wave64_lane_varying_table_load_feeds_dual_phi() {
    let mut module = compute_module(Vec::new());
    module.wave_size = WaveSize::Wave64;
    module.workgroup_size = [64, 1, 1];
    module.code_data = Some(table());
    module.blocks = wave64_dual_phi_blocks();
    let dual = compute_dual_values(&module, false);
    assert!(dual.contains(&ValueId(8)));
    assert!(dual.contains(&ValueId(10)));
    let words = emit(&module);
    validate_spirv(&words);
    let spv = decode_spirv_module(&words);
    let phi_count = spv
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .filter(|inst| inst.class.opcode == Op::Phi)
        .count();
    assert_eq!(phi_count, 2);
}

#[test]
fn unread_table_is_not_declared() {
    let mut module = compute_module(vec![void_op(IrOp::Return)]);
    module.code_data = Some(table());
    assert_eq!(private_variables(&decode_spirv_module(&emit(&module))), []);
}

#[test]
fn table_load_without_a_table_is_rejected() {
    let mut module = buffer_offset_module();
    module.code_data = None;
    assert_eq!(
        emit_via_registry(&module, &target_wave32_max()).err(),
        Some(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedOperation,
        })
    );
}

#[test]
fn large_table_chunks_into_valid_spirv_composite_array() {
    let word_count = 70_000u32;
    let bytecode: Vec<u8> = (0..word_count).flat_map(u32::to_le_bytes).collect();
    let Some(large_table) = CodeDataTable::from_bytecode(&bytecode, 0) else {
        panic!("large table must build");
    };
    let mut module = buffer_offset_module();
    module.code_data = Some(large_table);
    let words = emit(&module);
    validate_spirv(&words);
    let spv = decode_spirv_module(&words);
    let [(table, _)] = private_variables(&spv)[..] else {
        panic!("exactly one private table must be declared");
    };
    let accesses = table_accesses(&spv, table);
    assert_eq!(accesses.len(), 1);
    assert_eq!(accesses[0].operands.len(), 3);
}
