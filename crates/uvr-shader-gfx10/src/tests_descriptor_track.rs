// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, DecodedContainer, IrModule, IrOp, IsaLifterSlot, RegisterContract,
    ResourceBinding, ResourceKind, ShaderStage, WaveSize,
};

use crate::opcodes::{SOP1_OP_MOV_B32, SOP2_OP_ADD_U32, SOPP_OP_ENDPGM};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::register;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17Du32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(src1) << 8)
        | u32::from(src0)
}

fn smem(op: u8, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    [
        w0,
        (u32::from(SMEM_SOFFSET_NULL) << 25) | (offset & 0x001F_FFFF),
    ]
}

fn mimg_sample(dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (0x20u32 << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from((ssamp / 4) & 0x1F) << 21)
        | (u32::from((srsrc / 4) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn v_mov_sgpr(vdst: u8, sgpr: u8) -> u32 {
    (0x3Fu32 << 25) | (u32::from(vdst) << 17) | (0x01u32 << 9) | u32::from(sgpr)
}

fn exp_mrt(target: u8, en: u8, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26) | (u32::from(target & 0x3F) << 4) | u32::from(en & 0xF);
    let w1 = (u32::from(vsrc[3]) << 24)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[1]) << 8)
        | u32::from(vsrc[0]);
    [w0, w1]
}

fn push_export_sgprs(words: &mut Vec<u32>, target: u8, sgprs: &[u8]) {
    let mut vsrc = [0u8; 4];
    for (idx, &s) in sgprs.iter().enumerate() {
        let Ok(v) = u8::try_from(idx + 8) else {
            panic!("vgpr index overflow");
        };
        words.push(v_mov_sgpr(v, s));
        vsrc[idx] = v;
    }
    let Ok(en) = u8::try_from((1usize << sgprs.len()) - 1) else {
        panic!("export mask overflow");
    };
    words.extend_from_slice(&exp_mrt(target, en, vsrc));
}

fn lift_fragment(words: &[u32]) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 10,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        },
        content_digest: [12u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container) {
        Ok(module) => module,
        Err(err) => panic!("expected shader to lift cleanly, got {err}"),
    }
}

#[test]
fn tracks_descriptor_table_buffer_slots_across_arbitrary_sgprs() {
    let mut words = [
        smem(0x02, 4, 8, 0x00),
        smem(0x02, 0, 8, 0x40),
        smem(0x0A, 12, 4, 0x00),
        smem(0x0A, 16, 0, 0x00),
    ]
    .concat();
    push_export_sgprs(&mut words, 0, &[12, 13, 14, 15]);
    push_export_sgprs(&mut words, 1, &[16, 17, 18, 19]);
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words);
    let load_bindings: Vec<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferLoad { binding_index, .. } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(load_bindings, vec![0, 0, 0, 0, 2, 2, 2, 2]);
    assert_eq!(
        module.bindings,
        vec![
            ResourceBinding {
                set: 0,
                binding: 0,
                kind: ResourceKind::StorageBuffer,
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 0,
                binding: 2,
                kind: ResourceKind::StorageBuffer,
                count: BindingCount::Fixed(1),
            },
        ]
    );
}

#[test]
fn tracks_descriptor_table_texture_slot_without_table_buffer_binding() {
    let mut words = [
        smem(0x03, 4, 8, 0x20),
        mimg_sample(0xF, 1, 0, 0, 4, 0),
        exp_mrt(0, 0xF, [0, 1, 2, 3]),
    ]
    .concat();
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words);
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            texture_binding: 1,
            sampler_binding: 0,
            ..
        }
    )));
    assert!(
        !module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::StorageBuffer)
    );
    assert_eq!(
        module.bindings,
        vec![
            ResourceBinding {
                set: 1,
                binding: 1,
                kind: ResourceKind::SampledTexture,
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 2,
                binding: 0,
                kind: ResourceKind::Sampler,
                count: BindingCount::Fixed(1),
            },
        ]
    );
}

#[test]
fn preserves_buffer_load_for_scalar_alu_smem_reads() {
    let load1 = smem(0x00, 4, 8, 0x00);
    let load4 = smem(0x02, 12, 8, 0x20);
    let mut words = vec![
        load1[0],
        load1[1],
        sop2(SOP2_OP_ADD_U32, 5, 4, 0x81),
        load4[0],
        load4[1],
        sop1(SOP1_OP_MOV_B32, 16, 13),
    ];
    push_export_sgprs(&mut words, 0, &[5, 12, 14, 15]);
    push_export_sgprs(&mut words, 1, &[16]);
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words);
    let load_bindings: Vec<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferLoad { binding_index, .. } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(load_bindings, vec![2, 2, 2, 2, 2]);
}

#[test]
fn resolves_self_overwriting_buffer_load_and_clears_slot_on_overwrite() {
    let mut words = [
        smem(0x02, 4, 8, 0x00),
        smem(0x0A, 4, 4, 0x00),
        smem(0x08, 12, 4, 0x00),
    ]
    .concat();
    push_export_sgprs(&mut words, 0, &[4, 5, 6, 7]);
    push_export_sgprs(&mut words, 1, &[12]);
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words);
    let load_bindings: Vec<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferLoad { binding_index, .. } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(load_bindings, vec![0, 0, 0, 0, 1]);
}

#[test]
fn clears_tracked_descriptor_slot_on_partial_sgpr_overwrite() {
    let fetch = smem(0x03, 4, 8, 0x60);
    let sample = mimg_sample(0xF, 1, 0, 0, 4, 0);
    let exp0 = exp_mrt(0, 0xF, [0, 1, 2, 3]);
    let exp1 = exp_mrt(1, 0xF, [0, 1, 2, 3]);
    let words = [
        fetch[0],
        fetch[1],
        sample[0],
        sample[1],
        exp0[0],
        exp0[1],
        sop1(SOP1_OP_MOV_B32, 6, 0x80),
        sample[0],
        sample[1],
        exp1[0],
        exp1[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];

    let module = lift_fragment(&words);
    let tex_bindings: Vec<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::ImageSample {
                texture_binding, ..
            } => Some(texture_binding),
            _ => None,
        })
        .collect();
    assert_eq!(tex_bindings, vec![3, 1]);
}

#[test]
fn tracks_sampler_table_slots_with_16_byte_stride_while_resources_use_32_byte_stride() {
    let mut words = [
        smem(0x03, 4, 0, 0x40),
        smem(0x02, 16, 0, 0x20),
        smem(0x08, 20, 16, 0x00),
        smem(0x02, 12, 2, 0x00),
        mimg_sample(0xF, 1, 0, 0, 4, 12),
        exp_mrt(0, 0xF, [0, 1, 2, 3]),
        smem(0x02, 12, 2, 0x10),
        mimg_sample(0xF, 1, 0, 0, 4, 12),
        exp_mrt(1, 0xF, [0, 1, 2, 3]),
        smem(0x02, 12, 2, 0x20),
        mimg_sample(0xF, 1, 0, 0, 4, 12),
        exp_mrt(2, 0xF, [0, 1, 2, 3]),
        smem(0x02, 12, 2, 0x30),
        mimg_sample(0xF, 1, 0, 0, 4, 12),
        exp_mrt(3, 0xF, [0, 1, 2, 3]),
    ]
    .concat();
    push_export_sgprs(&mut words, 4, &[20]);
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words);
    let sample_pairs: Vec<(u32, u32)> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::ImageSample {
                texture_binding,
                sampler_binding,
                ..
            } => Some((texture_binding, sampler_binding)),
            _ => None,
        })
        .collect();
    assert_eq!(sample_pairs, vec![(2, 0), (2, 1), (2, 2), (2, 3)]);

    let load_bindings: Vec<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferLoad { binding_index, .. } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(load_bindings, vec![1]);

    assert_eq!(
        module.bindings,
        vec![
            ResourceBinding {
                set: 0,
                binding: 1,
                kind: ResourceKind::StorageBuffer,
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 1,
                binding: 2,
                kind: ResourceKind::SampledTexture,
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 2,
                binding: 0,
                kind: ResourceKind::Sampler,
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 2,
                binding: 1,
                kind: ResourceKind::Sampler,
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 2,
                binding: 2,
                kind: ResourceKind::Sampler,
                count: BindingCount::Fixed(1),
            },
            ResourceBinding {
                set: 2,
                binding: 3,
                kind: ResourceKind::Sampler,
                count: BindingCount::Fixed(1),
            },
        ]
    );
}

#[test]
fn tracks_merged_multi_sampler_s_load_dwordx8_and_dwordx16_sub_slots() {
    let mut words = [
        smem(0x03, 12, 0, 0x20),
        smem(0x03, 4, 2, 0x10),
        mimg_sample(0xF, 1, 0, 0, 12, 4),
        exp_mrt(0, 0x1, [0, 0, 0, 0]),
        mimg_sample(0xF, 1, 0, 0, 12, 8),
        exp_mrt(1, 0x1, [0, 0, 0, 0]),
        smem(0x04, 20, 2, 0x20),
        mimg_sample(0xF, 1, 0, 0, 12, 20),
        exp_mrt(2, 0x1, [0, 0, 0, 0]),
        mimg_sample(0xF, 1, 0, 0, 12, 24),
        exp_mrt(3, 0x1, [0, 0, 0, 0]),
        mimg_sample(0xF, 1, 0, 0, 12, 28),
        exp_mrt(4, 0x1, [0, 0, 0, 0]),
        mimg_sample(0xF, 1, 0, 0, 12, 32),
        exp_mrt(5, 0x1, [0, 0, 0, 0]),
    ]
    .concat();
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_fragment(&words);
    let sample_pairs: Vec<(u32, u32)> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::ImageSample {
                texture_binding,
                sampler_binding,
                ..
            } => Some((texture_binding, sampler_binding)),
            _ => None,
        })
        .collect();
    assert_eq!(
        sample_pairs,
        vec![(1, 1), (1, 2), (1, 2), (1, 3), (1, 4), (1, 5)]
    );
    assert!(
        !module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::StorageBuffer)
    );
}
