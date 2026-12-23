// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    CodeDataErrorKind, DecodedContainer, IrErrorKind, IrModule, IrOp, IsaLifterSlot,
    RegisterContract, RootArgumentKind, RootArgumentLayout, ShaderError, ShaderStage,
    UserSgprContent, UserSgprLayout, UserSgprSlot, WaveSize, verify_module,
};

use crate::opcodes::{
    SOP1_OP_GETPC_B64, SOP2_OP_ADD_U32, SOP2_OP_ADDC_U32, SOPP_OP_ENDPGM, VOP_LSHLREV_B32,
    VOP3_ADD_CO_U32,
};
use crate::operand::FLAT_SADDR_OFF;
use crate::register;
use crate::tests_cfg_long_jump::vop2;
use crate::tests_exec_waterfall::{SRC_INLINE_0, sop1, sop2, sopp};
use crate::tests_inline_samplers::words_to_bytes;
use crate::tests_ir_eval::LaneEval;

pub(crate) const GUEST_POINTER_SGPR: u8 = 8;
pub(crate) const VCC_LO: u8 = 106;
const SRC_LITERAL: u8 = 255;
const SRC_VGPR0: u32 = 256;
const VOP3_ADD_CO_CI_U32: u32 = 0x128;

struct AddressLiteral {
    word: usize,
    next_pc: usize,
    table_byte: u32,
}

#[derive(Default)]
pub(crate) struct TableProgram {
    words: Vec<u32>,
    literals: Vec<AddressLiteral>,
}

impl TableProgram {
    pub(crate) fn push(mut self, words: &[u32]) -> Self {
        self.words.extend_from_slice(words);
        self
    }

    pub(crate) fn len(&self) -> usize {
        self.words.len()
    }

    pub(crate) fn load_table_address(mut self, sdst: u8, table_byte: u32) -> Self {
        self.words.push(sop1(SOP1_OP_GETPC_B64, sdst, 0));
        let next_pc = self.words.len() * 4;
        self.words
            .push(sop2(SOP2_OP_ADD_U32, sdst, sdst, SRC_LITERAL));
        self.literals.push(AddressLiteral {
            word: self.words.len(),
            next_pc,
            table_byte,
        });
        self.words.push(0);
        self.words
            .push(sop2(SOP2_OP_ADDC_U32, sdst + 1, sdst + 1, SRC_INLINE_0));
        self
    }

    pub(crate) fn finish(mut self, table: &[u32]) -> (Vec<u32>, u32) {
        self.words.push(sopp(SOPP_OP_ENDPGM, 0));
        let table_start = self.words.len() * 4;
        for literal in &self.literals {
            let distance = table_start - literal.next_pc;
            let Ok(distance) = u32::try_from(distance) else {
                panic!("table distance {distance} exceeds u32");
            };
            self.words[literal.word] = distance + literal.table_byte;
        }
        self.words.extend_from_slice(table);
        let Ok(table_start) = u32::try_from(table_start) else {
            panic!("table start {table_start} exceeds u32");
        };
        (self.words, table_start)
    }
}

pub(crate) fn scale_index(vdst: u8, vindex: u8, shift: u8) -> u32 {
    vop2(
        VOP_LSHLREV_B32,
        vdst,
        vindex,
        u16::from(SRC_INLINE_0 + shift),
    )
}

pub(crate) fn add_table_address(vdst: u8, voffset: u8, sbase: u8) -> [u32; 4] {
    [
        (0x35u32 << 26)
            | (u32::from(VOP3_ADD_CO_U32) << 16)
            | (u32::from(VCC_LO) << 8)
            | u32::from(vdst),
        (u32::from(sbase) << 9) | (SRC_VGPR0 + u32::from(voffset)),
        (0x35u32 << 26)
            | (VOP3_ADD_CO_CI_U32 << 16)
            | (u32::from(VCC_LO) << 8)
            | (u32::from(vdst) + 1),
        (u32::from(VCC_LO) << 18) | (u32::from(sbase + 1) << 9) | u32::from(SRC_INLINE_0),
    ]
}

pub(crate) fn global(op: u8, vdst: u8, vaddr: u8, vdata: u8, offset: i16) -> [u32; 2] {
    let offset = u32::from(u16::from_ne_bytes(offset.to_ne_bytes())) & 0x0FFF;
    [
        (0x37u32 << 26) | (u32::from(op) << 18) | (2u32 << 14) | offset,
        (u32::from(vdst) << 24)
            | (u32::from(FLAT_SADDR_OFF) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

pub(crate) fn try_lift(words: &[u32], wave_size: WaveSize) -> Result<IrModule, ShaderError> {
    let guest_pointer = RootArgumentLayout::new(vec![RootArgumentKind::RootConstants {
        num_32bit_values: 2,
    }]);
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: GUEST_POINTER_SGPR + 2,
            input_vgpr_count: 1,
            wave_size,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout {
            slots: vec![UserSgprSlot {
                first_sgpr: GUEST_POINTER_SGPR,
                content: UserSgprContent::RootConstants {
                    parameter: 0,
                    dword_offset: 0,
                    count_dwords: 2,
                },
            }],
            spilled_slots: Vec::new(),
        },
        content_digest: [0xC0; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, Some(&guest_pointer))
}

pub(crate) fn lift(words: &[u32], wave_size: WaveSize) -> IrModule {
    let module = match try_lift(words, wave_size) {
        Ok(module) => module,
        Err(err) => panic!("table program must lift, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
    module
}

pub(crate) fn code_data_error(words: &[u32]) -> CodeDataErrorKind {
    match try_lift(words, WaveSize::Wave32) {
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::CodeData(reason),
            ..
        }) => reason,
        other => panic!("expected a code data error, got {other:?}"),
    }
}

pub(crate) fn count_ops(module: &IrModule, matches: impl Fn(&IrOp) -> bool) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| matches(&inst.op))
        .count()
}

pub(crate) fn count_table_loads(module: &IrModule) -> usize {
    count_ops(module, |op| matches!(op, IrOp::LoadCodeData { .. }))
}

pub(crate) fn count_global_loads(module: &IrModule) -> usize {
    count_ops(module, |op| matches!(op, IrOp::GlobalLoad { .. }))
}

pub(crate) fn lane_outputs(module: &IrModule, lane: u32) -> BTreeMap<u32, u64> {
    let mut eval = LaneEval::new(module.entry_block, lane);
    eval.run(module, &mut BTreeMap::new());
    eval.stores().clone()
}
