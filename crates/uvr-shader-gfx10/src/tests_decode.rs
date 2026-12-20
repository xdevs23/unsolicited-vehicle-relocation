// SPDX-License-Identifier: MIT

use uvr_shader_core::{DecodeErrorKind, ShaderError, WaveSize};

use crate::decoder::{FlatSegment, Gfx10InstKind, decode_program};
use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, SOP2_OP_MUL_HI_I32,
    SOP2_OP_MUL_HI_U32, SOPK_OP_SETREG_IMM32_B32, SOPP_OP_CODE_END, SOPP_OP_DENORM_MODE,
    SOPP_OP_ENDPGM, SOPP_OP_ROUND_MODE, SOPP_OP_WAITCNT_DEPCTR, VOP_ASHRREV_I32, VOP_CVT_F32_U32,
    VOP_CVT_PKRTZ_F16_F32, VOP_FMAAK_F32, VOP_FMAMK_F32, VOP_LSHLREV_B32, VOP_MAC_F32,
    VOP_MADAK_F32, VOP_MADMK_F32, VOP_READFIRSTLANE_B32, VOP3_ADD_LSHL_U32, VOP3_FMA_F16,
    VOP3_FMA_F32, VOP3_LSHL_ADD_U32, VOP3_LSHL_OR_B32, VOP3_READLANE_B32, decode_vopc_op,
};
use crate::operand::{
    InlineFloatKind, OutputModifier, SMEM_SOFFSET_NULL, SRC_DPP8_FI0, SRC_DPP16, SRC_LITERAL,
    SRC_SDWA, ScalarDst, SdwaBaseOperand, SrcOperand,
};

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

fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (u32::from(op) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

#[test]
fn decodes_llvm_assembled_gfx1030_vop_and_sop_words() {
    let raw: &[u8] = &[
        0x00, 0x0d, 0x02, 0x7e, 0x01, 0x07, 0x04, 0x30, 0x01, 0x07, 0x04, 0x34, 0x02, 0x00, 0x4b,
        0xd7, 0x01, 0x07, 0x12, 0x04, 0x02, 0x00, 0x46, 0xd7, 0x01, 0x07, 0x12, 0x04, 0x02, 0x00,
        0x47, 0xd7, 0x01, 0x07, 0x12, 0x04, 0x02, 0x00, 0x6f, 0xd7, 0x01, 0x07, 0x12, 0x04, 0x05,
        0x06, 0x84, 0x9a, 0x05, 0x06, 0x04, 0x9b, 0x00, 0x00, 0xa3, 0xbf, 0x00, 0x00, 0xa4, 0xbf,
        0x00, 0x00, 0xa5, 0xbf, 0x00, 0x00, 0x81, 0xbf,
    ];

    let Ok(prog) = decode_program(raw, WaveSize::Wave32) else {
        panic!("LLVM-assembled GFX10.3 VOP/SOP stream must decode");
    };
    assert_eq!(prog.instructions.len(), 13);
    assert!(matches!(
        prog.instructions[0].kind,
        Gfx10InstKind::Vop {
            op: VOP_CVT_F32_U32,
            vdst: 1,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[1].kind,
        Gfx10InstKind::Vop {
            op: VOP_ASHRREV_I32,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[2].kind,
        Gfx10InstKind::Vop {
            op: VOP_LSHLREV_B32,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[3].kind,
        Gfx10InstKind::Vop {
            op: VOP3_FMA_F16,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[4].kind,
        Gfx10InstKind::Vop {
            op: VOP3_LSHL_ADD_U32,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[5].kind,
        Gfx10InstKind::Vop {
            op: VOP3_ADD_LSHL_U32,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[6].kind,
        Gfx10InstKind::Vop {
            op: VOP3_LSHL_OR_B32,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[7].kind,
        Gfx10InstKind::Sop2 {
            op: SOP2_OP_MUL_HI_U32,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[8].kind,
        Gfx10InstKind::Sop2 {
            op: SOP2_OP_MUL_HI_I32,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[9].kind,
        Gfx10InstKind::Sopp {
            op: SOPP_OP_WAITCNT_DEPCTR,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[10].kind,
        Gfx10InstKind::Sopp {
            op: SOPP_OP_ROUND_MODE,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[11].kind,
        Gfx10InstKind::Sopp {
            op: SOPP_OP_DENORM_MODE,
            ..
        }
    ));
}

#[test]
fn decodes_llvm_assembled_gfx1030_lane_vopc_mtbuf_mimg_and_flat_words() {
    let raw: &[u8] = &[
        0x04, 0x00, 0x60, 0xd7, 0x01, 0x05, 0x00, 0x00, 0x01, 0x05, 0x08, 0x7e, 0x01, 0x05, 0x22,
        0x7c, 0x7e, 0x00, 0x11, 0xd4, 0x01, 0x05, 0x02, 0x00, 0x00, 0x00, 0x68, 0xe8, 0x00, 0x02,
        0x21, 0x80, 0x0a, 0x0f, 0x80, 0xf0, 0x02, 0x04, 0x22, 0x00, 0x03, 0x00, 0x00, 0x00, 0x31,
        0x0f, 0x00, 0xf0, 0x02, 0x04, 0x02, 0x00, 0xff, 0x07, 0x30, 0xdc, 0x00, 0x00, 0x7d, 0x02,
        0xf0, 0x8f, 0x30, 0xdc, 0x00, 0x00, 0x7d, 0x02, 0x00, 0x00, 0x81, 0xbf,
    ];

    let Ok(prog) = decode_program(raw, WaveSize::Wave32) else {
        panic!("LLVM-assembled GFX10.3 lane/memory stream must decode");
    };
    assert_eq!(prog.instructions.len(), 10);
    assert!(matches!(
        prog.instructions[0].kind,
        Gfx10InstKind::Vop {
            op: VOP3_READLANE_B32,
            sdst: Some(ScalarDst::Sgpr(4)),
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[1].kind,
        Gfx10InstKind::Vop {
            op: VOP_READFIRSTLANE_B32,
            sdst: Some(ScalarDst::Sgpr(4)),
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[2].kind,
        Gfx10InstKind::Vop {
            op: 0x11,
            sdst: None,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[3].kind,
        Gfx10InstKind::Vop {
            op: 0x11,
            sdst: None,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[4].kind,
        Gfx10InstKind::Mtbuf { op: 8, .. }
    ));
    assert!(matches!(
        &prog.instructions[5].kind,
        Gfx10InstKind::Mimg {
            op: 0x20,
            vaddrs,
            srsrc: 8,
            ssamp: 4,
            a16: false,
            d16: false,
            ..
        } if vaddrs == &[2, 3]
    ));
    assert!(matches!(
        prog.instructions[6].kind,
        Gfx10InstKind::Mimg { op: 0x80, .. }
    ));
    assert!(matches!(
        prog.instructions[7].kind,
        Gfx10InstKind::Flat {
            segment: FlatSegment::Flat,
            offset: 2047,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[8].kind,
        Gfx10InstKind::Flat {
            segment: FlatSegment::Global,
            offset: -16,
            ..
        }
    ));
}

#[test]
fn decodes_mandatory_literal_sdwa_dpp_vop3_modifiers_and_code_end() {
    let fma_mul_k = vop2(0x2C, 2, 1, 256);
    let fma_add_k = vop2(0x2D, 3, 2, 257);
    let vop1_sdwa = (0x3Fu32 << 25) | (4u32 << 17) | (1u32 << 9) | u32::from(SRC_SDWA);
    let sdwa_word = 5u32 | (6u32 << 8) | (1u32 << 13) | (1u32 << 20);
    let vop1_dpp16 = (0x3Fu32 << 25) | (6u32 << 17) | (1u32 << 9) | u32::from(SRC_DPP16);
    let dpp16_word = 7u32 | (0x101u32 << 8) | (0xFu32 << 24) | (0xFu32 << 28);
    let vop1_dpp8 = (0x3Fu32 << 25) | (8u32 << 17) | (1u32 << 9) | u32::from(SRC_DPP8_FI0);
    let dpp8_word = 9u32 | (1u32 << 8) | (2u32 << 11);
    let vop3_w0 =
        (0x35u32 << 26) | (u32::from(VOP3_FMA_F32) << 16) | (1u32 << 15) | (1u32 << 8) | 0x0Au32;
    let vop3_w1 =
        (1u32 << 29) | (1u32 << 27) | (u32::from(SRC_LITERAL) << 18) | (257u32 << 9) | 256u32;
    let setreg_w0 = (0xBu32 << 28) | (u32::from(SOPK_OP_SETREG_IMM32_B32) << 23) | 1u32;

    let bytes = words_to_bytes(&[
        fma_mul_k,
        0x3F80_0000,
        fma_add_k,
        0x4000_0000,
        vop1_sdwa,
        sdwa_word,
        vop1_dpp16,
        dpp16_word,
        vop1_dpp8,
        dpp8_word,
        vop3_w0,
        vop3_w1,
        0x4040_0000,
        setreg_w0,
        0xDEAD_BEEF,
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_CODE_END, 0),
        0x0000_0000,
    ]);

    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("valid GFX10.3 ALU extension stream must decode");
    };
    assert_eq!(prog.wave_size, WaveSize::Wave32);
    assert_eq!(prog.instructions.len(), 8);
    assert!(matches!(
        prog.instructions[0].kind,
        Gfx10InstKind::Vop {
            op: VOP_FMAMK_F32,
            literal: Some(0x3F80_0000),
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[1].kind,
        Gfx10InstKind::Vop {
            op: VOP_FMAAK_F32,
            literal: Some(0x4000_0000),
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[2].kind,
        Gfx10InstKind::Vop {
            src0: SrcOperand::Sdwa(ctrl),
            ..
        } if ctrl.src0 == SdwaBaseOperand::Vgpr(5) && ctrl.clamp && ctrl.src0_ctrl.mods.neg
    ));
    assert!(matches!(
        prog.instructions[3].kind,
        Gfx10InstKind::Vop {
            src0: SrcOperand::Dpp16(ctrl),
            ..
        } if ctrl.src0 == 7 && ctrl.dpp_ctrl == 0x101
    ));
    assert!(matches!(
        prog.instructions[4].kind,
        Gfx10InstKind::Vop {
            src0: SrcOperand::Dpp8(ctrl),
            ..
        } if ctrl.src0 == 9 && ctrl.lane_sel[0] == 1 && ctrl.lane_sel[1] == 2
    ));
    assert!(matches!(
        prog.instructions[5].kind,
        Gfx10InstKind::Vop {
            op: VOP3_FMA_F32,
            src2: Some(SrcOperand::Literal(0x4040_0000)),
            modifiers,
            ..
        } if modifiers.clamp
            && modifiers.omod == OutputModifier::Mul2
            && modifiers.src[0].abs
            && modifiers.src[0].neg
    ));
    assert!(matches!(
        prog.instructions[6].kind,
        Gfx10InstKind::Sopk {
            op: SOPK_OP_SETREG_IMM32_B32,
            imm32: Some(0xDEAD_BEEF),
            ..
        }
    ));
}

#[test]
fn decodes_console_vop2_mac_madmk_madak_and_cvt_pkrtz() {
    let mac = vop2(0x1F, 2, 1, 256);
    let mad_mul_k = vop2(0x20, 3, 1, 256);
    let mad_add_k = vop2(0x21, 4, 2, 257);
    let cvt_pkrtz = vop2(0x2F, 5, 3, 258);
    let bytes = words_to_bytes(&[
        mac,
        mad_mul_k,
        0x3F80_0000,
        mad_add_k,
        0x4000_0000,
        cvt_pkrtz,
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    let Ok(prog) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("console VOP2 instructions must decode");
    };
    assert_eq!(prog.instructions.len(), 5);
    assert!(matches!(
        prog.instructions[0].kind,
        Gfx10InstKind::Vop {
            op: VOP_MAC_F32,
            vdst: 2,
            literal: None,
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[1].kind,
        Gfx10InstKind::Vop {
            op: VOP_MADMK_F32,
            vdst: 3,
            literal: Some(0x3F80_0000),
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[2].kind,
        Gfx10InstKind::Vop {
            op: VOP_MADAK_F32,
            vdst: 4,
            literal: Some(0x4000_0000),
            ..
        }
    ));
    assert!(matches!(
        prog.instructions[3].kind,
        Gfx10InstKind::Vop {
            op: VOP_CVT_PKRTZ_F16_F32,
            vdst: 5,
            literal: None,
            ..
        }
    ));
}

#[test]
fn rejects_invalid_sdwa_in_sop_or_vop3_bad_vop3p_si_vopc_and_truncation() {
    let sop1_with_sdwa = (0x17Du32 << 23) | (3u32 << 8) | u32::from(SRC_SDWA);
    assert!(matches!(
        decode_program(&words_to_bytes(&[sop1_with_sdwa, 0]), WaveSize::Wave32),
        Err(ShaderError::UnsupportedInstruction { offset: 0, .. })
    ));

    let vop3_lit_plus_sdwa_w0 = (0x35u32 << 26) | (u32::from(VOP3_FMA_F32) << 16);
    let vop3_lit_plus_sdwa_w1 =
        (256u32 << 18) | (u32::from(SRC_SDWA) << 9) | u32::from(SRC_LITERAL);
    assert!(matches!(
        decode_program(
            &words_to_bytes(&[vop3_lit_plus_sdwa_w0, vop3_lit_plus_sdwa_w1, 0x3F80_0000]),
            WaveSize::Wave32
        ),
        Err(ShaderError::UnsupportedInstruction { offset: 0, .. })
    ));

    let bad_vop3p = (0x33u32 << 26) | (1u32 << 23);
    assert!(matches!(
        decode_program(&words_to_bytes(&[bad_vop3p, 0]), WaveSize::Wave32),
        Err(ShaderError::UnsupportedInstruction { offset: 0, .. })
    ));

    for si_only_vopc in 0x40u8..=0x7F {
        assert_eq!(decode_vopc_op(si_only_vopc), None);
    }

    assert_eq!(
        decode_program(&[0x00, 0x01, 0x02], WaveSize::Wave32),
        Err(ShaderError::DecodeFailed {
            offset: 3,
            reason: DecodeErrorKind::TruncatedInstruction,
        })
    );

    let truncated_vop3 = (0x35u32 << 26) | (u32::from(VOP3_FMA_F32) << 16);
    assert_eq!(
        decode_program(&words_to_bytes(&[truncated_vop3]), WaveSize::Wave64),
        Err(ShaderError::DecodeFailed {
            offset: 4,
            reason: DecodeErrorKind::TruncatedInstruction,
        })
    );

    assert_eq!(SMEM_SOFFSET_NULL, 0x7D);
    assert_eq!(InlineFloatKind::Inv2Pi.f16_bits(), 0x3118);
    assert_eq!(InlineFloatKind::Inv2Pi.f32_bits(), 0x3E22_F983);
    assert_eq!(InlineFloatKind::Inv2Pi.f64_bits(), 0x3FC4_5F30_6DC9_C882);
}

fn encode_mimg_nsa(op: u8, dmask: u8, vdata: u8, vaddrs: &[u8], a16: bool) -> Vec<u32> {
    let Some((&first_reg, extra_regs)) = vaddrs.split_first() else {
        panic!("MIMG encoding requires at least one address VGPR");
    };
    let mut extra_words = Vec::new();
    for chunk in extra_regs.chunks(4) {
        let mut bytes = [0u8; 4];
        for (slot, &reg) in bytes.iter_mut().zip(chunk) {
            *slot = reg;
        }
        extra_words.push(u32::from_le_bytes(bytes));
    }
    let Ok(nsa_dwords) = u32::try_from(extra_words.len()) else {
        panic!("NSA dword count overflow");
    };
    assert!(nsa_dwords <= 3);
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (nsa_dwords << 1)
        | u32::from((op >> 7) & 1);
    let w1 = (u32::from(a16) << 30) | (u32::from(vdata) << 8) | u32::from(first_reg);
    let mut words = Vec::with_capacity(2 + extra_words.len());
    words.push(w0);
    words.push(w1);
    words.extend(extra_words);
    words
}

#[test]
fn decodes_bvh_intersect_ray_exact_nsa_addr_counts() {
    let vaddrs11 = [17, 4, 1, 2, 3, 6, 9, 11, 8, 10, 12];
    let vaddrs12 = [17, 18, 4, 1, 2, 3, 6, 9, 11, 8, 10, 12];
    let expected: &[(u8, bool, &[u8])] = &[
        (MIMG_OP_IMAGE_BVH_INTERSECT_RAY, false, &vaddrs11),
        (MIMG_OP_IMAGE_BVH_INTERSECT_RAY, true, &vaddrs11[..8]),
        (MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, false, &vaddrs12),
        (MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, true, &vaddrs12[..9]),
    ];
    let mut words = Vec::new();
    for &(op, a16, regs) in expected {
        words.extend_from_slice(&encode_mimg_nsa(op, 0xF, 17, regs, a16));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(prog) = decode_program(&words_to_bytes(&words), WaveSize::Wave32) else {
        panic!("BVH intersect MIMG encodings must decode");
    };
    assert_eq!(prog.instructions.len(), expected.len() + 1);
    for (inst, &(exp_op, exp_a16, exp_regs)) in prog.instructions.iter().zip(expected) {
        assert!(matches!(
            &inst.kind,
            Gfx10InstKind::Mimg {
                op,
                a16,
                vaddrs,
                ..
            } if *op == exp_op && *a16 == exp_a16 && vaddrs.as_slice() == exp_regs
        ));
    }
}
