// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IrErrorKind, IrOp, IsaLifterSlot, RegisterContract, ResourceRef,
    RootArgumentKind, RootArgumentLayout, ShaderError, ShaderStage, UserSgprContent,
    UserSgprLayout, UserSgprSlot, WaveSize,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_AND_B32, SOP2_OP_OR_B32, SOPP_OP_ENDPGM, VOP_MOV_B32,
};
use crate::register;
use crate::tests_exec_waterfall::{sop1, sop2, sopp, vop1};

fn smem_load(op: u8, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase >> 1) & 0x3F);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn s_buffer_load_dword(sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    smem_load(0x08, sdata, sbase, offset)
}

fn buffer_store_dword(vdata: u8, srsrc: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x1Cu32 << 18) | u32::from(offset & 0xFFF);
    let w1 = (0x80u32 << 24) | (u32::from(srsrc >> 2) << 16) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn build_spilled_compute_program() -> Vec<u32> {
    let mut words = Vec::new();
    words.push(sop2(SOP2_OP_AND_B32, 3, 1, 255));
    words.push(0xFF);
    words.push(sop1(SOP1_OP_MOV_B32, 2, 0));
    words.extend_from_slice(&smem_load(0x02, 8, 2, 0x10));
    words.extend_from_slice(&smem_load(0x02, 16, 2, 0x00));
    words.push(sop1(SOP1_OP_MOV_B32, 14, 193));
    words.push(sop1(SOP1_OP_MOV_B32, 15, 255));
    words.push(0x1101_4FAC);
    words.push(sop2(SOP2_OP_OR_B32, 13, 17, 255));
    words.push(0x10000);
    words.push(sop1(SOP1_OP_MOV_B32, 12, 16));
    words.push(sop1(SOP1_OP_MOV_B32, 6, 193));
    words.push(sop1(SOP1_OP_MOV_B32, 7, 255));
    words.push(0x1101_4FAC);
    words.push(sop2(SOP2_OP_OR_B32, 5, 19, 255));
    words.push(0x10000);
    words.push(sop1(SOP1_OP_MOV_B32, 4, 18));
    words.extend_from_slice(&s_buffer_load_dword(20, 12, 4));
    words.push(vop1(VOP_MOV_B32, 0, 8));
    words.push(vop1(VOP_MOV_B32, 1, 9));
    words.push(vop1(VOP_MOV_B32, 2, 10));
    words.push(vop1(VOP_MOV_B32, 3, 11));
    words.push(vop1(VOP_MOV_B32, 4, 20));
    words.extend_from_slice(&buffer_store_dword(0, 4, 0));
    words.extend_from_slice(&buffer_store_dword(1, 4, 4));
    words.extend_from_slice(&buffer_store_dword(2, 4, 8));
    words.extend_from_slice(&buffer_store_dword(3, 4, 12));
    words.extend_from_slice(&buffer_store_dword(4, 4, 16));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

#[test]
fn lifts_compute_spilled_root_descriptors_and_root_constants_without_binding0_collision() {
    let words = build_spilled_compute_program();

    let layout = RootArgumentLayout::new(vec![
        RootArgumentKind::RootSrv,
        RootArgumentKind::RootUav,
        RootArgumentKind::RootConstants {
            num_32bit_values: 3,
        },
    ]);
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 2,
            input_vgpr_count: 1,
            wave_size: WaveSize::Wave32,
            workgroup_size: [32, 1, 1],
            workgroup_id_enables: [true, false, false],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout {
            slots: Vec::new(),
            spilled_slots: vec![
                UserSgprSlot {
                    first_sgpr: 16,
                    content: UserSgprContent::RootDescriptor { parameter: 0 },
                },
                UserSgprSlot {
                    first_sgpr: 18,
                    content: UserSgprContent::RootDescriptor { parameter: 1 },
                },
                UserSgprSlot {
                    first_sgpr: 20,
                    content: UserSgprContent::RootConstants {
                        parameter: 2,
                        dword_offset: 0,
                        count_dwords: 3,
                    },
                },
            ],
        },
        content_digest: [0x5A; 32],
    };

    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    let module = match lifter.lift(&container, Some(&layout)) {
        Ok(m) => m,
        Err(err) => panic!("spilled compute shader must lift cleanly, got {err}"),
    };

    let insts = &module.blocks[0].instructions;
    let rc_loads: Vec<(u32, u32)> = insts
        .iter()
        .filter_map(|i| match i.op {
            IrOp::LoadRootConstant { parameter, dword } => Some((parameter, dword)),
            _ => None,
        })
        .collect();
    assert_eq!(rc_loads, vec![(2, 0), (2, 1), (2, 2)]);

    let buf_load_bindings: Vec<u32> = insts
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(binding_index),
                ..
            } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(buf_load_bindings, vec![0]);

    let buf_store_bindings: Vec<u32> = insts
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferStore {
                buffer: ResourceRef::Binding(binding_index),
                ..
            } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(buf_store_bindings, vec![1, 1, 1, 1, 1]);
}

#[test]
fn lifts_1_and_2_dword_spill_loads_and_rejects_unaligned_or_masked_zero_spill_loads() {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    let layout = RootArgumentLayout::new(vec![
        RootArgumentKind::RootUav,
        RootArgumentKind::RootConstants {
            num_32bit_values: 1,
        },
    ]);
    let spilled = vec![
        UserSgprSlot {
            first_sgpr: 16,
            content: UserSgprContent::RootDescriptor { parameter: 0 },
        },
        UserSgprSlot {
            first_sgpr: 18,
            content: UserSgprContent::RootConstants {
                parameter: 1,
                dword_offset: 0,
                count_dwords: 1,
            },
        },
    ];
    let make_container = |words: &[u32]| DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 2,
            input_vgpr_count: 1,
            wave_size: WaveSize::Wave32,
            workgroup_size: [32, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout {
            slots: Vec::new(),
            spilled_slots: spilled.clone(),
        },
        content_digest: [0x5B; 32],
    };

    let mut ok_words = Vec::new();
    ok_words.push(sop2(SOP2_OP_AND_B32, 3, 1, 255));
    ok_words.push(0xFF);
    ok_words.push(sop1(SOP1_OP_MOV_B32, 2, 0));
    ok_words.extend_from_slice(&smem_load(0x01, 16, 2, 0x00));
    ok_words.extend_from_slice(&smem_load(0x00, 8, 2, 0x08));
    ok_words.push(sop1(SOP1_OP_MOV_B32, 6, 193));
    ok_words.push(sop1(SOP1_OP_MOV_B32, 7, 255));
    ok_words.push(0x1101_4FAC);
    ok_words.push(sop2(SOP2_OP_OR_B32, 5, 17, 255));
    ok_words.push(0x10000);
    ok_words.push(sop1(SOP1_OP_MOV_B32, 4, 16));
    ok_words.push(vop1(VOP_MOV_B32, 0, 8));
    ok_words.extend_from_slice(&buffer_store_dword(0, 4, 0));
    ok_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(module) = lifter.lift(&make_container(&ok_words), Some(&layout)) else {
        panic!("1- and 2-dword spill loads must lift cleanly");
    };
    let rc_loads: Vec<(u32, u32)> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::LoadRootConstant { parameter, dword } => Some((parameter, dword)),
            _ => None,
        })
        .collect();
    assert_eq!(rc_loads, vec![(1, 0)]);

    let mut unaligned = Vec::new();
    unaligned.extend_from_slice(&smem_load(0x00, 8, 0, 0x02));
    unaligned.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        lifter.lift(&make_container(&unaligned), Some(&layout)),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 0, .. },
            ..
        })
    ));

    let mut zero_hi = Vec::new();
    zero_hi.push(sop2(SOP2_OP_AND_B32, 3, 1, 128));
    zero_hi.push(sop1(SOP1_OP_MOV_B32, 2, 0));
    zero_hi.extend_from_slice(&smem_load(0x00, 8, 2, 0x08));
    zero_hi.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        lifter.lift(&make_container(&zero_hi), Some(&layout)),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 2, .. },
            ..
        })
    ));
}
