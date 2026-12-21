// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod, IrModule, IrOp,
    IrType, IsaLifterSlot, RegisterContract, ScalarType, ShaderError, ShaderStage, ValueId,
    WaveSize,
};

use crate::opcodes::{SOPP_OP_ENDPGM, VopcKind, decode_vopc_op, vopc_writes_exec};
use crate::register;
use crate::tests_exec_waterfall::mubuf_store_dword;
use crate::tests_ir_eval::{as_u32, eval_module, stored};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn v_mov_b32_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
}

fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn v_cndmask_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x01u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn mimg(op: u8, dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 1);
    let w1 = (u32::from((ssamp / 4) & 0x1F) << 21)
        | (u32::from((srsrc / 4) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn mubuf_load(op: u8, vdata: u8, srsrc: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (u32::from(op & 0x7F) << 18) | u32::from(offset & 0xFFF);
    let w1 = (0x80u32 << 24) | (u32::from(srsrc >> 2) << 16) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn exp_mrt0(vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26) | (1 << 11) | 0xFu32;
    let w1 = (u32::from(vsrc[3]) << 24)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[1]) << 8)
        | u32::from(vsrc[0]);
    [w0, w1]
}

fn try_lift_words(stage: ShaderStage, words: &[u32]) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage,
        hw_stage: stage,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 8,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x71u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, None)
}

fn lift_words(stage: ShaderStage, words: &[u32]) -> IrModule {
    match try_lift_words(stage, words) {
        Ok(module) => module,
        Err(err) => panic!("expected shader to lift cleanly, got {err}"),
    }
}

fn val_type_map(module: &IrModule) -> BTreeMap<ValueId, IrType> {
    module.blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| Some((inst.result?, inst.result_type)))
        .collect()
}

#[test]
fn decodes_and_evaluates_float_ordered_and_unordered_vopc_opcodes() {
    let expected = [
        (0x07u8, ScalarType::F32, false, false),
        (0x08, ScalarType::F32, true, false),
        (0x17, ScalarType::F32, false, true),
        (0x18, ScalarType::F32, true, true),
        (0x27, ScalarType::F64, false, false),
        (0x28, ScalarType::F64, true, false),
        (0x37, ScalarType::F64, false, true),
        (0x38, ScalarType::F64, true, true),
        (0xCF, ScalarType::F16, false, false),
        (0xDF, ScalarType::F16, false, true),
        (0xE8, ScalarType::F16, true, false),
        (0xF8, ScalarType::F16, true, true),
    ];
    for (op, scalar, unordered, writes_exec) in expected {
        assert_eq!(
            decode_vopc_op(op),
            Some(VopcKind::FloatOrdered {
                scalar,
                unordered,
                writes_exec,
            })
        );
        assert_eq!(vopc_writes_exec(op), writes_exec);
    }

    let one = 1.0_f32.to_bits();
    let nan = f32::NAN.to_bits();
    let cases = [
        (0x07u8, one, one, 1u32),
        (0x07, one, nan, 0),
        (0x07, nan, one, 0),
        (0x08, one, one, 0),
        (0x08, one, nan, 1),
        (0x08, nan, nan, 1),
    ];
    for (op, lhs_bits, rhs_bits, expected_flag) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&v_mov_b32_lit(0, lhs_bits));
        words.extend_from_slice(&v_mov_b32_lit(1, rhs_bits));
        words.extend_from_slice(&v_mov_b32_lit(2, 1));
        words.push(vopc(op, 0x100, 1));
        words.push(v_cndmask_b32(3, 0x80, 2));
        words.extend_from_slice(&mubuf_store_dword(3, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_words(ShaderStage::Compute, &words);
        let stores = eval_module(&module);
        assert_eq!(as_u32(stored(&stores, 0)), expected_flag);
    }

    let mut cmpx_words = Vec::new();
    cmpx_words.extend_from_slice(&v_mov_b32_lit(0, one));
    cmpx_words.extend_from_slice(&v_mov_b32_lit(1, one));
    cmpx_words.push(vopc(0x17, 0x100, 1));
    cmpx_words.extend_from_slice(&exp_mrt0([0, 1, 0, 1]));
    cmpx_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let cmpx_mod = lift_words(ShaderStage::Fragment, &cmpx_words);
    assert!(
        cmpx_mod
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(i.op, IrOp::StoreOutput { location: 0, .. }))
    );

    let mut f16_f64_words = Vec::new();
    f16_f64_words.push(vopc(0xDF, 0x100, 1));
    f16_f64_words.push(vopc(0x37, 0x100, 2));
    f16_f64_words.extend_from_slice(&exp_mrt0([0, 1, 2, 3]));
    f16_f64_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let mixed = lift_words(ShaderStage::Fragment, &f16_f64_words);
    assert!(
        mixed
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(i.op, IrOp::StoreOutput { location: 0, .. }))
    );
}

#[test]
fn lifts_clamped_mimg_sample_d_cl_cl_b_cl_and_gather4_cl_variants() {
    let mut sample_d_cl = Vec::new();
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(0, 0x3F00_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(1, 0x3E80_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(2, 0x3E00_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(3, 0x3D80_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(4, 0x3F40_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(5, 0x3F20_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(6, 0x4000_0000));
    sample_d_cl.extend_from_slice(&mimg(0x23, 0xF, 1, 8, 0, 0, 0));
    sample_d_cl.extend_from_slice(&exp_mrt0([8, 9, 10, 11]));
    sample_d_cl.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_words(ShaderStage::Fragment, &sample_d_cl);
    let types = val_type_map(&module);
    let vec2_f32 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F32,
    };
    let sample = module.blocks[0]
        .instructions
        .iter()
        .find_map(|i| match i.op {
            IrOp::ImageSample {
                dim: ImageDim::D2,
                coords,
                lod: ImageSampleLod::Grad { dx, dy },
                dref: None,
                const_offset: None,
                ..
            } => Some((coords, dx, dy)),
            _ => None,
        });
    assert!(sample.is_some());
    if let Some((coords, dx, dy)) = sample {
        assert_eq!(types.get(&coords), Some(&vec2_f32));
        assert_eq!(types.get(&dx), Some(&vec2_f32));
        assert_eq!(types.get(&dy), Some(&vec2_f32));
    }

    let mut sample_cl_and_bias_cl = Vec::new();
    sample_cl_and_bias_cl.extend_from_slice(&mimg(0x21, 0xF, 1, 8, 0, 0, 0));
    sample_cl_and_bias_cl.extend_from_slice(&mimg(0x26, 0xF, 1, 12, 0, 0, 0));
    sample_cl_and_bias_cl.extend_from_slice(&v_mov_b32_lit(0, 0x0000_3E01));
    sample_cl_and_bias_cl.extend_from_slice(&mimg(0x3B, 0x1, 1, 16, 0, 0, 0));
    sample_cl_and_bias_cl.extend_from_slice(&mimg(0x41, 0x1, 1, 20, 1, 0, 0));
    sample_cl_and_bias_cl.extend_from_slice(&mimg(0x46, 0x2, 1, 24, 1, 0, 0));
    sample_cl_and_bias_cl.extend_from_slice(&exp_mrt0([8, 12, 16, 20]));
    sample_cl_and_bias_cl.extend_from_slice(&exp_mrt0([24, 25, 26, 27]));
    sample_cl_and_bias_cl.push(sopp(SOPP_OP_ENDPGM, 0));

    let frag_mod = lift_words(ShaderStage::Fragment, &sample_cl_and_bias_cl);
    let ops = &frag_mod.blocks[0].instructions;
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Implicit,
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Bias(_),
            ..
        }
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Grad { .. },
            dref: Some(_),
            const_offset: Some(ImageConstOffset::D2([1, -2])),
            ..
        }
    )));
    assert_eq!(
        ops.iter()
            .filter(|i| matches!(
                i.op,
                IrOp::ImageGather {
                    offset: ImageOffset::None,
                    ..
                }
            ))
            .count(),
        2
    );

    let mut compute_bias_cl = Vec::new();
    compute_bias_cl.extend_from_slice(&mimg(0x26, 0xF, 1, 8, 0, 0, 0));
    compute_bias_cl.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_words(ShaderStage::Compute, &compute_bias_cl),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x26, .. })
    ));

    let mut bad_gather_d_cl = Vec::new();
    bad_gather_d_cl.extend_from_slice(&mimg(0x43, 0x1, 1, 8, 0, 0, 0));
    bad_gather_d_cl.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_words(ShaderStage::Fragment, &bad_gather_d_cl),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x43, .. })
    ));
}

#[test]
fn lifts_mubuf_sub_dword_and_d16_loads_including_0x23() {
    for op in [0x09u8, 0x0B, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25] {
        let mut words = Vec::new();
        words.extend_from_slice(&mubuf_load(op, 4, 0, 3));
        words.extend_from_slice(&exp_mrt0([4, 4, 4, 4]));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_words(ShaderStage::Fragment, &words);
        let ops = &module.blocks[0].instructions;
        assert!(
            ops.iter().any(|i| matches!(i.op, IrOp::BufferLoad { .. })),
            "mubuf op {op:#x} must emit BufferLoad"
        );
        assert!(
            ops.iter()
                .any(|i| matches!(i.op, IrOp::BitFieldExtract { .. })),
            "mubuf op {op:#x} must extract sub-dword lane"
        );
    }
}
