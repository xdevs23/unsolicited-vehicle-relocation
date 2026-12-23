// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, ImageConstOffset, ImageDim, ImageSampleLod, IrModule, IrOp, IrType,
    IsaLifterSlot, RegisterContract, ScalarType, ShaderError, ShaderStage, ValueId, WaveSize,
};

use crate::lift_ds_sub_dword::{
    FLAT_OP_LOAD_SBYTE, FLAT_OP_LOAD_SBYTE_D16, FLAT_OP_LOAD_SBYTE_D16_HI, FLAT_OP_LOAD_SHORT_D16,
    FLAT_OP_LOAD_SHORT_D16_HI, FLAT_OP_LOAD_SSHORT, FLAT_OP_LOAD_UBYTE, FLAT_OP_LOAD_UBYTE_D16,
    FLAT_OP_LOAD_UBYTE_D16_HI, FLAT_OP_LOAD_USHORT,
};
use crate::mimg_operands::expected_mimg_addr_count;
use crate::opcodes::{SOPP_OP_ENDPGM, VopcKind, decode_vopc_op, vopc_writes_exec};
use crate::register;
use crate::tests_exec_waterfall::mubuf_store_dword;
use crate::tests_ir_eval::{as_u32, eval_module, eval_module_with_buffer, stored};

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
            ps_stage: None,
            vs_stage: None,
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

fn const_bits_of(module: &IrModule, mut id: ValueId) -> Option<u64> {
    let insts = &module.blocks[0].instructions;
    loop {
        let inst = insts.iter().find(|i| i.result == Some(id))?;
        match inst.op {
            IrOp::Const { bits } => return Some(bits),
            IrOp::Bitcast { value } => id = value,
            _ => return None,
        }
    }
}

fn eval_vopc_flag(op: u8, lhs: [u32; 2], rhs: [u32; 2], is_64: bool) -> u32 {
    let mut words = Vec::new();
    words.extend_from_slice(&v_mov_b32_lit(0, lhs[0]));
    if is_64 {
        words.extend_from_slice(&v_mov_b32_lit(1, lhs[1]));
        words.extend_from_slice(&v_mov_b32_lit(2, rhs[0]));
        words.extend_from_slice(&v_mov_b32_lit(3, rhs[1]));
        words.extend_from_slice(&v_mov_b32_lit(4, 1));
        words.push(vopc(op, 0x100, 2));
        words.push(v_cndmask_b32(5, 0x80, 4));
    } else {
        words.extend_from_slice(&v_mov_b32_lit(1, rhs[0]));
        words.extend_from_slice(&v_mov_b32_lit(4, 1));
        words.push(vopc(op, 0x100, 1));
        words.push(v_cndmask_b32(5, 0x80, 4));
    }
    words.extend_from_slice(&mubuf_store_dword(5, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_words(ShaderStage::Compute, &words);
    as_u32(stored(&eval_module(&module), 0))
}

fn eval_vcmpx_exec(op: u8, lhs: [u32; 2], rhs: [u32; 2], is_64: bool) -> bool {
    let mut words = Vec::new();
    words.extend_from_slice(&v_mov_b32_lit(0, lhs[0]));
    if is_64 {
        words.extend_from_slice(&v_mov_b32_lit(1, lhs[1]));
        words.extend_from_slice(&v_mov_b32_lit(2, rhs[0]));
        words.extend_from_slice(&v_mov_b32_lit(3, rhs[1]));
        words.extend_from_slice(&v_mov_b32_lit(4, 0xCAFE_BABE));
        words.push(vopc(op, 0x100, 2));
    } else {
        words.extend_from_slice(&v_mov_b32_lit(1, rhs[0]));
        words.extend_from_slice(&v_mov_b32_lit(4, 0xCAFE_BABE));
        words.push(vopc(op, 0x100, 1));
    }
    words.extend_from_slice(&mubuf_store_dword(4, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_words(ShaderStage::Compute, &words);
    eval_module(&module).get(&0) == Some(&0xCAFE_BABE)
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

    let f32_one = [1.0_f32.to_bits(), 0];
    let f32_nan = [f32::NAN.to_bits(), 0];
    let f16_one = [0x3C00u32, 0];
    let f16_nan = [0x7E00u32, 0];
    let f64_one_bits = 1.0_f64.to_bits();
    let f64_nan_bits = f64::NAN.to_bits();
    let f64_one = [as_u32(f64_one_bits), as_u32(f64_one_bits >> 32)];
    let f64_nan = [as_u32(f64_nan_bits), as_u32(f64_nan_bits >> 32)];

    for (op, lhs, rhs, is_64, want) in [
        (0x07u8, f32_one, f32_one, false, 1u32),
        (0x07, f32_one, f32_nan, false, 0),
        (0x07, f32_nan, f32_one, false, 0),
        (0x08, f32_one, f32_one, false, 0),
        (0x08, f32_one, f32_nan, false, 1),
        (0x08, f32_nan, f32_nan, false, 1),
        (0xCF, f16_one, f16_one, false, 1),
        (0xCF, f16_one, f16_nan, false, 0),
        (0xE8, f16_one, f16_one, false, 0),
        (0xE8, f16_nan, f16_one, false, 1),
        (0x27, f64_one, f64_one, true, 1),
        (0x27, f64_one, f64_nan, true, 0),
        (0x28, f64_one, f64_one, true, 0),
        (0x28, f64_nan, f64_one, true, 1),
    ] {
        assert_eq!(eval_vopc_flag(op, lhs, rhs, is_64), want, "op={op:#x}");
    }

    for (op, lhs, rhs, is_64, want_exec) in [
        (0x17u8, f32_one, f32_one, false, true),
        (0x17, f32_one, f32_nan, false, false),
        (0x18, f32_one, f32_one, false, false),
        (0x18, f32_one, f32_nan, false, true),
        (0xDF, f16_one, f16_one, false, true),
        (0xDF, f16_one, f16_nan, false, false),
        (0xF8, f16_one, f16_one, false, false),
        (0xF8, f16_nan, f16_one, false, true),
        (0x37, f64_one, f64_one, true, true),
        (0x37, f64_one, f64_nan, true, false),
        (0x38, f64_one, f64_one, true, false),
        (0x38, f64_nan, f64_one, true, true),
    ] {
        assert_eq!(
            eval_vcmpx_exec(op, lhs, rhs, is_64),
            want_exec,
            "v_cmpx op={op:#x}"
        );
    }
}

#[test]
fn lifts_clamped_mimg_samples_with_exact_min_lod_and_rejects_unsupported_gathers() {
    assert_eq!(expected_mimg_addr_count(0x60, 3, false), Some(3));
    assert_eq!(expected_mimg_addr_count(0x60, 3, true), Some(2));

    let clamp_bits = 0x4000_0000u32;
    let mut sample_d_cl = Vec::new();
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(0, 0x3F00_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(1, 0x3E80_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(2, 0x3E00_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(3, 0x3D80_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(4, 0x3F40_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(5, 0x3F20_0000));
    sample_d_cl.extend_from_slice(&v_mov_b32_lit(6, clamp_bits));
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
                min_lod: Some(min_lod),
                ..
            } => Some((coords, dx, dy, min_lod)),
            _ => None,
        });
    assert!(sample.is_some());
    if let Some((coords, dx, dy, min_lod)) = sample {
        assert_eq!(types.get(&coords), Some(&vec2_f32));
        assert_eq!(types.get(&dx), Some(&vec2_f32));
        assert_eq!(types.get(&dy), Some(&vec2_f32));
        assert_eq!(types.get(&min_lod), Some(&IrType::Scalar(ScalarType::F32)));
        assert_eq!(const_bits_of(&module, min_lod), Some(u64::from(clamp_bits)));
    }

    let mut sample_cl_and_bias_cl = Vec::new();
    sample_cl_and_bias_cl.extend_from_slice(&v_mov_b32_lit(2, 0x3FC0_0000));
    sample_cl_and_bias_cl.extend_from_slice(&v_mov_b32_lit(3, 0x4020_0000));
    sample_cl_and_bias_cl.extend_from_slice(&mimg(0x21, 0xF, 1, 16, 0, 0, 0));
    sample_cl_and_bias_cl.extend_from_slice(&mimg(0x26, 0xF, 1, 20, 0, 0, 0));
    sample_cl_and_bias_cl.extend_from_slice(&v_mov_b32_lit(0, 0x0000_3E01));
    sample_cl_and_bias_cl.extend_from_slice(&v_mov_b32_lit(8, 0x4040_0000));
    sample_cl_and_bias_cl.extend_from_slice(&mimg(0x3B, 0x1, 1, 24, 0, 0, 0));
    sample_cl_and_bias_cl.extend_from_slice(&exp_mrt0([16, 20, 24, 24]));
    sample_cl_and_bias_cl.push(sopp(SOPP_OP_ENDPGM, 0));

    let frag_mod = lift_words(ShaderStage::Fragment, &sample_cl_and_bias_cl);
    let ops = &frag_mod.blocks[0].instructions;
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Implicit,
            min_lod: Some(m),
            ..
        } if const_bits_of(&frag_mod, m) == Some(0x3FC0_0000)
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Bias(_),
            min_lod: Some(m),
            ..
        } if const_bits_of(&frag_mod, m) == Some(0x4020_0000)
    )));
    assert!(ops.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            lod: ImageSampleLod::Grad { .. },
            dref: Some(_),
            const_offset: Some(ImageConstOffset::D2([1, -2])),
            min_lod: Some(m),
            ..
        } if const_bits_of(&frag_mod, m) == Some(0x4040_0000)
    )));
}

#[test]
fn rejects_unsupported_mimg_gather4_and_compute_bias_variants() {
    let mut compute_bias_cl = Vec::new();
    compute_bias_cl.extend_from_slice(&mimg(0x26, 0xF, 1, 8, 0, 0, 0));
    compute_bias_cl.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_words(ShaderStage::Compute, &compute_bias_cl),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x26, .. })
    ));

    for bad_gather_op in [0x41u8, 0x42, 0x43, 0x45, 0x46, 0x51, 0x56] {
        let mut words = Vec::new();
        words.extend_from_slice(&mimg(bad_gather_op, 0x1, 1, 8, 0, 0, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert!(
            matches!(
                try_lift_words(ShaderStage::Fragment, &words),
                Err(ShaderError::UnsupportedInstruction { opcode, .. })
                    if opcode == u32::from(bad_gather_op)
            ),
            "gather op {bad_gather_op:#x} must be rejected"
        );
    }
}

#[test]
fn evaluates_mubuf_signed_unsigned_and_d16_sub_dword_loads() {
    let init_word = 0x8002_8501u32;
    let sentinel = 0xDEAD_BEEFu32;
    let cases = [
        (FLAT_OP_LOAD_UBYTE, 0u16, 0x0000_0001u32),
        (FLAT_OP_LOAD_UBYTE, 1, 0x0000_0085),
        (FLAT_OP_LOAD_SBYTE, 1, 0xFFFF_FF85),
        (FLAT_OP_LOAD_SBYTE, 3, 0xFFFF_FF80),
        (FLAT_OP_LOAD_USHORT, 0, 0x0000_8501),
        (FLAT_OP_LOAD_USHORT, 2, 0x0000_8002),
        (FLAT_OP_LOAD_SSHORT, 0, 0xFFFF_8501),
        (FLAT_OP_LOAD_SSHORT, 2, 0xFFFF_8002),
        (FLAT_OP_LOAD_UBYTE_D16, 1, 0xDEAD_0085),
        (FLAT_OP_LOAD_UBYTE_D16_HI, 1, 0x0085_BEEF),
        (FLAT_OP_LOAD_SBYTE_D16, 1, 0xDEAD_FF85),
        (FLAT_OP_LOAD_SBYTE_D16_HI, 1, 0xFF85_BEEF),
        (FLAT_OP_LOAD_SHORT_D16, 2, 0xDEAD_8002),
        (FLAT_OP_LOAD_SHORT_D16_HI, 2, 0x8002_BEEF),
    ];
    for (op, offset, expected) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&v_mov_b32_lit(4, sentinel));
        words.extend_from_slice(&mubuf_load(op, 4, 0, offset));
        words.extend_from_slice(&mubuf_store_dword(4, 16));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_words(ShaderStage::Compute, &words);
        let (stores, _) = eval_module_with_buffer(&module, BTreeMap::from([(0u32, init_word)]));
        assert_eq!(
            as_u32(stored(&stores, 16)),
            expected,
            "mubuf op={op:#x} offset={offset}"
        );
    }
}
