// SPDX-License-Identifier: MIT

use uvr_shader_core::{ComparePredicate, ScalarType};

pub const SOPP_OP_NOP: u8 = 0x00;
pub const SOPP_OP_ENDPGM: u8 = 0x01;
pub const SOPP_OP_BRANCH: u8 = 0x02;
pub const SOPP_OP_CBRANCH_SCC0: u8 = 0x04;
pub const SOPP_OP_CBRANCH_SCC1: u8 = 0x05;
pub const SOPP_OP_CBRANCH_VCCZ: u8 = 0x06;
pub const SOPP_OP_CBRANCH_VCCNZ: u8 = 0x07;
pub const SOPP_OP_CBRANCH_EXECZ: u8 = 0x08;
pub const SOPP_OP_CBRANCH_EXECNZ: u8 = 0x09;
pub const SOPP_OP_BARRIER: u8 = 0x0A;
pub const SOPP_OP_WAITCNT: u8 = 0x0C;
pub const SOPP_OP_SETHALT: u8 = 0x0D;
pub const SOPP_OP_SLEEP: u8 = 0x0E;
pub const SOPP_OP_SETPRIO: u8 = 0x0F;
pub const SOPP_OP_SENDMSG: u8 = 0x10;
pub const SOPP_OP_ENDPGM_SAVED: u8 = 0x1B;
pub const SOPP_OP_CODE_END: u8 = 0x1F;
pub const SOPP_OP_INST_PREFETCH: u8 = 0x20;
pub const SOPP_OP_CLAUSE: u8 = 0x21;
pub const SOPP_OP_WAITCNT_DEPCTR: u8 = 0x23;
pub const SOPP_OP_ROUND_MODE: u8 = 0x24;
pub const SOPP_OP_DENORM_MODE: u8 = 0x25;
pub const SOPP_OP_ENDPGM_ORDERED_PS_DONE: u8 = 0x1E;

pub const SOPK_OP_MOVK_I32: u8 = 0x00;
pub const SOPK_OP_CMOVK_I32: u8 = 0x02;
pub const SOPK_OP_CMPK_EQ_I32: u8 = 0x03;
pub const SOPK_OP_CMPK_LG_I32: u8 = 0x04;
pub const SOPK_OP_CMPK_GT_I32: u8 = 0x05;
pub const SOPK_OP_CMPK_GE_I32: u8 = 0x06;
pub const SOPK_OP_CMPK_LT_I32: u8 = 0x07;
pub const SOPK_OP_CMPK_LE_I32: u8 = 0x08;
pub const SOPK_OP_CMPK_EQ_U32: u8 = 0x09;
pub const SOPK_OP_CMPK_LG_U32: u8 = 0x0A;
pub const SOPK_OP_CMPK_GT_U32: u8 = 0x0B;
pub const SOPK_OP_CMPK_GE_U32: u8 = 0x0C;
pub const SOPK_OP_CMPK_LT_U32: u8 = 0x0D;
pub const SOPK_OP_CMPK_LE_U32: u8 = 0x0E;
pub const SOPK_OP_ADDK_I32: u8 = 0x0F;
pub const SOPK_OP_MULK_I32: u8 = 0x10;
pub const SOPK_OP_GETREG_B32: u8 = 0x12;
pub const SOPK_OP_SETREG_B32: u8 = 0x13;
pub const SOPK_OP_SETREG_IMM32_B32: u8 = 0x15;
pub const SOPK_OP_WAITCNT_VSCNT: u8 = 0x17;

pub const SOP1_OP_MOV_B32: u8 = 0x03;
pub const SOP1_OP_MOV_B64: u8 = 0x04;
pub const SOP1_OP_CMOV_B32: u8 = 0x05;
pub const SOP1_OP_CMOV_B64: u8 = 0x06;
pub const SOP1_OP_NOT_B32: u8 = 0x07;
pub const SOP1_OP_NOT_B64: u8 = 0x08;
pub const SOP1_OP_WQM_B32: u8 = 0x09;
pub const SOP1_OP_WQM_B64: u8 = 0x0A;
pub const SOP1_OP_BREV_B32: u8 = 0x0B;
pub const SOP1_OP_BC0_I32_B32: u8 = 0x0D;
pub const SOP1_OP_BC0_I32_B64: u8 = 0x0E;
pub const SOP1_OP_BC1_I32_B32: u8 = 0x0F;
pub const SOP1_OP_BC1_I32_B64: u8 = 0x10;
pub const SOP1_OP_FF1_I32_B32: u8 = 0x13;
pub const SOP1_OP_FF1_I32_B64: u8 = 0x14;
pub const SOP1_OP_FLBIT_I32_B32: u8 = 0x15;
pub const SOP1_OP_FLBIT_I32_B64: u8 = 0x16;
pub const SOP1_OP_BITSET0_B32: u8 = 0x1B;
pub const SOP1_OP_BITSET0_B64: u8 = 0x1C;
pub const SOP1_OP_BITSET1_B32: u8 = 0x1D;
pub const SOP1_OP_BITSET1_B64: u8 = 0x1E;
pub const SOPC_OP_BITCMP0_B32: u8 = 0x0C;
pub const SOPC_OP_BITCMP1_B32: u8 = 0x0D;
pub const SOPC_OP_BITCMP0_B64: u8 = 0x0E;
pub const SOPC_OP_BITCMP1_B64: u8 = 0x0F;
pub const SOP1_OP_GETPC_B64: u8 = 0x1F;
pub const SOP1_OP_SETPC_B64: u8 = 0x20;
pub const SOP1_OP_SWAPPC_B64: u8 = 0x21;
pub const SOP1_OP_AND_SAVEEXEC_B64: u8 = 0x24;
pub const SOP1_OP_XNOR_SAVEEXEC_B64: u8 = 0x2B;
pub const SOP1_OP_ABS_I32: u8 = 0x34;
pub const SOP1_OP_ANDN1_WREXEC_B64: u8 = 0x39;
pub const SOP1_OP_ANDN2_WREXEC_B64: u8 = 0x3A;
pub const SOP1_OP_AND_SAVEEXEC_B32: u8 = 0x3C;
pub const SOP1_OP_XNOR_SAVEEXEC_B32: u8 = 0x43;
pub const SOP1_OP_ANDN1_WREXEC_B32: u8 = 0x46;
pub const SOP1_OP_ANDN2_WREXEC_B32: u8 = 0x47;

pub const SOP2_OP_ADD_U32: u8 = 0x00;
pub const SOP2_OP_SUB_U32: u8 = 0x01;
pub const SOP2_OP_ADD_I32: u8 = 0x02;
pub const SOP2_OP_SUB_I32: u8 = 0x03;
pub const SOP2_OP_ADDC_U32: u8 = 0x04;
pub const SOP2_OP_SUBB_U32: u8 = 0x05;
pub const SOP2_OP_MIN_I32: u8 = 0x06;
pub const SOP2_OP_MIN_U32: u8 = 0x07;
pub const SOP2_OP_MAX_I32: u8 = 0x08;
pub const SOP2_OP_MAX_U32: u8 = 0x09;
pub const SOP2_OP_CSELECT_B32: u8 = 0x0A;
pub const SOP2_OP_CSELECT_B64: u8 = 0x0B;
pub const SOP2_OP_AND_B32: u8 = 0x0E;
pub const SOP2_OP_XNOR_B64: u8 = 0x1D;
pub const SOP2_OP_LSHL_B32: u8 = 0x1E;
pub const SOP2_OP_LSHL_B64: u8 = 0x1F;
pub const SOP2_OP_LSHR_B32: u8 = 0x20;
pub const SOP2_OP_LSHR_B64: u8 = 0x21;
pub const SOP2_OP_ASHR_I32: u8 = 0x22;
pub const SOP2_OP_ASHR_I64: u8 = 0x23;
pub const SOP2_OP_BFM_B32: u8 = 0x24;
pub const SOP2_OP_MUL_I32: u8 = 0x26;
pub const SOP2_OP_BFE_U32: u8 = 0x27;
pub const SOP2_OP_BFE_I32: u8 = 0x28;
pub const SOP2_OP_MUL_HI_U32: u8 = 0x35;
pub const SOP2_OP_MUL_HI_I32: u8 = 0x36;
pub const SOP2_OP_LSHL1_ADD_U32: u8 = 0x2E;
pub const SOP2_OP_LSHL4_ADD_U32: u8 = 0x31;

pub const VOP2_BASE: u16 = 0x100;
pub const VOP1_BASE: u16 = 0x180;

pub const VOP_CNDMASK_B32: u16 = VOP2_BASE + 0x01;
pub const VOP_ADD_F32: u16 = VOP2_BASE + 0x03;
pub const VOP_SUB_F32: u16 = VOP2_BASE + 0x04;
pub const VOP_SUBREV_F32: u16 = VOP2_BASE + 0x05;
pub const VOP_FMAC_LEGACY_F32: u16 = VOP2_BASE + 0x06;
pub const VOP_MUL_LEGACY_F32: u16 = VOP2_BASE + 0x07;
pub const VOP_MUL_F32: u16 = VOP2_BASE + 0x08;
pub const VOP_MUL_I32_I24: u16 = VOP2_BASE + 0x09;
pub const VOP_MUL_U32_U24: u16 = VOP2_BASE + 0x0B;
pub const VOP_MIN_F32: u16 = VOP2_BASE + 0x0F;
pub const VOP_MAX_F32: u16 = VOP2_BASE + 0x10;
pub const VOP_MIN_I32: u16 = VOP2_BASE + 0x11;
pub const VOP_MAX_I32: u16 = VOP2_BASE + 0x12;
pub const VOP_MIN_U32: u16 = VOP2_BASE + 0x13;
pub const VOP_MAX_U32: u16 = VOP2_BASE + 0x14;
pub const VOP_LSHRREV_B32: u16 = VOP2_BASE + 0x16;
pub const VOP_ASHRREV_I32: u16 = VOP2_BASE + 0x18;
pub const VOP_LSHLREV_B32: u16 = VOP2_BASE + 0x1A;
pub const VOP_AND_B32: u16 = VOP2_BASE + 0x1B;
pub const VOP_OR_B32: u16 = VOP2_BASE + 0x1C;
pub const VOP_XOR_B32: u16 = VOP2_BASE + 0x1D;
pub const VOP_XNOR_B32: u16 = VOP2_BASE + 0x1E;
pub const VOP_MAC_F32: u16 = VOP2_BASE + 0x1F;
pub const VOP_MADMK_F32: u16 = VOP2_BASE + 0x20;
pub const VOP_MADAK_F32: u16 = VOP2_BASE + 0x21;
pub const VOP_ADD_NC_U32: u16 = VOP2_BASE + 0x25;
pub const VOP_SUB_NC_U32: u16 = VOP2_BASE + 0x26;
pub const VOP_SUBREV_NC_U32: u16 = VOP2_BASE + 0x27;
pub const VOP_ADD_CO_CI_U32: u16 = VOP2_BASE + 0x28;
pub const VOP_SUB_CO_CI_U32: u16 = VOP2_BASE + 0x29;
pub const VOP_SUBREV_CO_CI_U32: u16 = VOP2_BASE + 0x2A;
pub const VOP_FMAC_F32: u16 = VOP2_BASE + 0x2B;
pub const VOP_FMAMK_F32: u16 = VOP2_BASE + 0x2C;
pub const VOP_FMAAK_F32: u16 = VOP2_BASE + 0x2D;
pub const VOP_CVT_PKRTZ_F16_F32: u16 = VOP2_BASE + 0x2F;
pub const VOP_ADD_F16: u16 = VOP2_BASE + 0x32;
pub const VOP_SUB_F16: u16 = VOP2_BASE + 0x33;
pub const VOP_SUBREV_F16: u16 = VOP2_BASE + 0x34;
pub const VOP_MUL_F16: u16 = VOP2_BASE + 0x35;
pub const VOP_FMAC_F16: u16 = VOP2_BASE + 0x36;
pub const VOP_FMAMK_F16: u16 = VOP2_BASE + 0x37;
pub const VOP_FMAAK_F16: u16 = VOP2_BASE + 0x38;
pub const VOP_MAX_F16: u16 = VOP2_BASE + 0x39;
pub const VOP_MIN_F16: u16 = VOP2_BASE + 0x3A;

pub const VOP_NOP: u16 = VOP1_BASE;
pub const VOP_MOV_B32: u16 = VOP1_BASE + 0x01;
pub const VOP_READFIRSTLANE_B32: u16 = VOP1_BASE + 0x02;
pub const VOP_CVT_F32_I32: u16 = VOP1_BASE + 0x05;
pub const VOP_CVT_F32_U32: u16 = VOP1_BASE + 0x06;
pub const VOP_CVT_U32_F32: u16 = VOP1_BASE + 0x07;
pub const VOP_CVT_I32_F32: u16 = VOP1_BASE + 0x08;
pub const VOP_CVT_F16_F32: u16 = VOP1_BASE + 0x0A;
pub const VOP_CVT_F32_F16: u16 = VOP1_BASE + 0x0B;
pub const VOP_CVT_F32_F64: u16 = VOP1_BASE + 0x0F;
pub const VOP_CVT_F64_F32: u16 = VOP1_BASE + 0x10;
pub const VOP_CVT_F32_UBYTE0: u16 = VOP1_BASE + 0x11;
pub const VOP_CVT_F32_UBYTE3: u16 = VOP1_BASE + 0x14;
pub const VOP_FRACT_F32: u16 = VOP1_BASE + 0x20;
pub const VOP_TRUNC_F32: u16 = VOP1_BASE + 0x21;
pub const VOP_CEIL_F32: u16 = VOP1_BASE + 0x22;
pub const VOP_RNDNE_F32: u16 = VOP1_BASE + 0x23;
pub const VOP_FLOOR_F32: u16 = VOP1_BASE + 0x24;
pub const VOP_EXP_F32: u16 = VOP1_BASE + 0x25;
pub const VOP_LOG_F32: u16 = VOP1_BASE + 0x27;
pub const VOP_RCP_F32: u16 = VOP1_BASE + 0x2A;
pub const VOP_RCP_IFLAG_F32: u16 = VOP1_BASE + 0x2B;
pub const VOP_RSQ_F32: u16 = VOP1_BASE + 0x2E;
pub const VOP_SQRT_F32: u16 = VOP1_BASE + 0x33;
pub const VOP_SIN_F32: u16 = VOP1_BASE + 0x35;
pub const VOP_COS_F32: u16 = VOP1_BASE + 0x36;
pub const VOP_NOT_B32: u16 = VOP1_BASE + 0x37;
pub const VOP_BFREV_B32: u16 = VOP1_BASE + 0x38;
pub const VOP_FFBH_U32: u16 = VOP1_BASE + 0x39;
pub const VOP_FFBL_B32: u16 = VOP1_BASE + 0x3A;
pub const VOP_FFBH_I32: u16 = VOP1_BASE + 0x3B;
pub const VOP_MOVRELD_B32: u16 = VOP1_BASE + 0x42;
pub const VOP_MOVRELS_B32: u16 = VOP1_BASE + 0x43;
pub const VOP_MOVRELSD_B32: u16 = VOP1_BASE + 0x44;
pub const VOP_RCP_F16: u16 = VOP1_BASE + 0x54;
pub const VOP_SQRT_F16: u16 = VOP1_BASE + 0x55;
pub const VOP_RSQ_F16: u16 = VOP1_BASE + 0x56;
pub const VOP_LOG_F16: u16 = VOP1_BASE + 0x57;
pub const VOP_EXP_F16: u16 = VOP1_BASE + 0x58;
pub const VOP_FLOOR_F16: u16 = VOP1_BASE + 0x5B;
pub const VOP_CEIL_F16: u16 = VOP1_BASE + 0x5C;
pub const VOP_TRUNC_F16: u16 = VOP1_BASE + 0x5D;
pub const VOP_RNDNE_F16: u16 = VOP1_BASE + 0x5E;
pub const VOP_FRACT_F16: u16 = VOP1_BASE + 0x5F;
pub const VOP_SIN_F16: u16 = VOP1_BASE + 0x60;
pub const VOP_COS_F16: u16 = VOP1_BASE + 0x61;
pub const VOP_SWAP_B32: u16 = VOP1_BASE + 0x65;

pub const VOP3_FMA_LEGACY_F32: u16 = 0x140;
pub const VOP3_MAD_F32: u16 = 0x141;
pub const VOP3_BFE_U32: u16 = 0x148;
pub const VOP3_BFE_I32: u16 = 0x149;
pub const VOP3_BFI_B32: u16 = 0x14A;
pub const VOP3_FMA_F32: u16 = 0x14B;
pub const VOP3_FMA_F16: u16 = 0x34B;
pub const VOP3_MAD_I32_I24: u16 = 0x142;
pub const VOP3_MAD_U32_U24: u16 = 0x143;
pub const VOP3_CUBEID_F32: u16 = 0x144;
pub const VOP3_CUBESC_F32: u16 = 0x145;
pub const VOP3_CUBETC_F32: u16 = 0x146;
pub const VOP3_CUBEMA_F32: u16 = 0x147;
pub const VOP3_ALIGNBIT_B32: u16 = 0x14E;
pub const VOP3_ALIGNBYTE_B32: u16 = 0x14F;
pub const VOP3_MIN3_F32: u16 = 0x151;
pub const VOP3_MIN3_I32: u16 = 0x152;
pub const VOP3_MIN3_U32: u16 = 0x153;
pub const VOP3_MAX3_F32: u16 = 0x154;
pub const VOP3_MAX3_I32: u16 = 0x155;
pub const VOP3_MAX3_U32: u16 = 0x156;
pub const VOP3_MED3_F32: u16 = 0x157;
pub const VOP3_MED3_I32: u16 = 0x158;
pub const VOP3_MED3_U32: u16 = 0x159;
pub const VOP3_CVT_PK_U8_F32: u16 = 0x15E;
pub const VOP3_MUL_LO_U32: u16 = 0x169;
pub const VOP3_MUL_HI_U32: u16 = 0x16A;
pub const VOP3_MUL_HI_I32: u16 = 0x16C;
pub const VOP3_ADD_CO_U32: u16 = 0x30F;
pub const VOP3_SUB_CO_U32: u16 = 0x310;
pub const VOP3_SUBREV_CO_U32: u16 = 0x319;
pub const VOP3_MAD_U64_U32: u16 = 0x176;
pub const VOP3_LSHLREV_B64: u16 = 0x2FF;
pub const VOP3_LSHRREV_B64: u16 = 0x300;
pub const VOP3_ASHRREV_I64: u16 = 0x301;
pub const VOP3_LSHRREV_B16: u16 = 0x307;
pub const VOP3_PACK_B32_F16: u16 = 0x311;
pub const VOP3_BCNT_U32_B32: u16 = 0x364;
pub const VOP3_PERM_B32: u16 = 0x344;
pub const VOP3_XAD_U32: u16 = 0x345;
pub const VOP3_LSHL_ADD_U32: u16 = 0x346;
pub const VOP3_ADD_LSHL_U32: u16 = 0x347;
pub const VOP3_MIN3_F16: u16 = 0x351;
pub const VOP3_MAX3_F16: u16 = 0x354;
pub const VOP3_MED3_F16: u16 = 0x357;
pub const VOP3_READLANE_B32: u16 = 0x360;
pub const VOP3_WRITELANE_B32: u16 = 0x361;
pub const VOP3_BFM_B32: u16 = 0x363;
pub const VOP3_MBCNT_LO_U32_B32: u16 = 0x365;
pub const VOP3_MBCNT_HI_U32_B32: u16 = 0x366;
pub const VOP3_ADD3_U32: u16 = 0x36D;
pub const VOP3_LSHL_OR_B32: u16 = 0x36F;
pub const VOP3_AND_OR_B32: u16 = 0x371;
pub const VOP3_OR3_B32: u16 = 0x372;
pub const VOP3_PERMLANE16_B32: u16 = 0x377;
pub const VOP3_PERMLANEX16_B32: u16 = 0x378;

pub const VOP3P_PK_ADD_I16: u8 = 0x02;
pub const VOP3P_PK_SUB_I16: u8 = 0x03;
pub const VOP3P_PK_MAX_I16: u8 = 0x07;
pub const VOP3P_PK_MIN_I16: u8 = 0x08;
pub const VOP3P_PK_ADD_U16: u8 = 0x0A;
pub const VOP3P_PK_SUB_U16: u8 = 0x0B;
pub const VOP3P_PK_MAX_U16: u8 = 0x0C;
pub const VOP3P_PK_MIN_U16: u8 = 0x0D;
pub const VOP3P_PK_FMA_F16: u8 = 0x0E;
pub const VOP3P_PK_ADD_F16: u8 = 0x0F;
pub const VOP3P_PK_MUL_F16: u8 = 0x10;
pub const VOP3P_PK_MIN_F16: u8 = 0x11;
pub const VOP3P_PK_MAX_F16: u8 = 0x12;
pub const VOP3P_DOT2_I32_I16: u8 = 0x14;
pub const VOP3P_DOT2_U32_U16: u8 = 0x15;
pub const VOP3P_FMA_MIX_F32: u8 = 0x20;
pub const VOP3P_FMA_MIXLO_F16: u8 = 0x21;
pub const VOP3P_FMA_MIXHI_F16: u8 = 0x22;

pub const MIMG_OP_IMAGE_BVH_INTERSECT_RAY: u8 = 0xE6;
pub const MIMG_OP_IMAGE_BVH64_INTERSECT_RAY: u8 = 0xE7;

#[must_use]
pub const fn is_sopp_endpgm(op: u8) -> bool {
    matches!(
        op,
        SOPP_OP_ENDPGM | SOPP_OP_ENDPGM_SAVED | SOPP_OP_ENDPGM_ORDERED_PS_DONE
    )
}

#[must_use]
pub const fn vop2_requires_trailing_literal(op: u8) -> bool {
    matches!(op, 0x20 | 0x21 | 0x2C | 0x2D | 0x37 | 0x38)
}

#[must_use]
pub const fn sop1_writes_exec(op: u8) -> bool {
    matches!(
        op,
        SOP1_OP_AND_SAVEEXEC_B64..=SOP1_OP_XNOR_SAVEEXEC_B64
            | SOP1_OP_AND_SAVEEXEC_B32..=SOP1_OP_XNOR_SAVEEXEC_B32
            | SOP1_OP_ANDN1_WREXEC_B64
            | SOP1_OP_ANDN2_WREXEC_B64
            | SOP1_OP_ANDN1_WREXEC_B32
            | SOP1_OP_ANDN2_WREXEC_B32
    )
}

#[must_use]
pub const fn is_vop3b_opcode(op: u16) -> bool {
    matches!(
        op,
        VOP_ADD_CO_CI_U32
            | VOP_SUB_CO_CI_U32
            | VOP_SUBREV_CO_CI_U32
            | VOP3_ADD_CO_U32
            | VOP3_SUB_CO_U32
            | VOP3_SUBREV_CO_U32
            | 0x16D
            | 0x16E
            | 0x176
            | 0x177
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VopcKind {
    Compare {
        scalar: ScalarType,
        predicate: ComparePredicate,
        writes_exec: bool,
    },
    ConstBool {
        value: bool,
        writes_exec: bool,
    },
    Class {
        scalar: ScalarType,
        writes_exec: bool,
    },
}

const fn float_vopc_predicate(cond: u8) -> Option<ComparePredicate> {
    match cond {
        1 => Some(ComparePredicate::OrderedLt),
        2 => Some(ComparePredicate::OrderedEq),
        3 => Some(ComparePredicate::OrderedLe),
        4 => Some(ComparePredicate::OrderedGt),
        5 => Some(ComparePredicate::OrderedNe),
        6 => Some(ComparePredicate::OrderedGe),
        9 => Some(ComparePredicate::UnorderedLt),
        10 => Some(ComparePredicate::UnorderedEq),
        11 => Some(ComparePredicate::UnorderedLe),
        12 => Some(ComparePredicate::UnorderedGt),
        13 => Some(ComparePredicate::UnorderedNe),
        14 => Some(ComparePredicate::UnorderedGe),
        _ => None,
    }
}

const fn int_vopc_predicate(cond: u8) -> Option<ComparePredicate> {
    match cond {
        1 => Some(ComparePredicate::Lt),
        2 => Some(ComparePredicate::Eq),
        3 => Some(ComparePredicate::Le),
        4 => Some(ComparePredicate::Gt),
        5 => Some(ComparePredicate::Ne),
        6 => Some(ComparePredicate::Ge),
        _ => None,
    }
}

const fn decode_float_vopc(scalar: ScalarType, cond: u8, writes_exec: bool) -> Option<VopcKind> {
    if cond == 0 {
        return Some(VopcKind::ConstBool {
            value: false,
            writes_exec,
        });
    }
    if cond == 15 {
        return Some(VopcKind::ConstBool {
            value: true,
            writes_exec,
        });
    }
    match float_vopc_predicate(cond) {
        Some(predicate) => Some(VopcKind::Compare {
            scalar,
            predicate,
            writes_exec,
        }),
        None => None,
    }
}

#[must_use]
pub const fn decode_vopc_op(op: u8) -> Option<VopcKind> {
    match op {
        0x00..=0x0F => decode_float_vopc(ScalarType::F32, op & 0x0F, false),
        0x10..=0x1F => decode_float_vopc(ScalarType::F32, op & 0x0F, true),
        0x20..=0x2F => decode_float_vopc(ScalarType::F64, op & 0x0F, false),
        0x30..=0x3F => decode_float_vopc(ScalarType::F64, op & 0x0F, true),
        0xC8..=0xCF => decode_float_vopc(ScalarType::F16, op & 0x07, false),
        0xD8..=0xDF => decode_float_vopc(ScalarType::F16, op & 0x07, true),
        0xE8..=0xEF => decode_float_vopc(ScalarType::F16, 8 + (op & 0x07), false),
        0xF8..=0xFF => decode_float_vopc(ScalarType::F16, 8 + (op & 0x07), true),
        0x88 => Some(VopcKind::Class {
            scalar: ScalarType::F32,
            writes_exec: false,
        }),
        0x98 => Some(VopcKind::Class {
            scalar: ScalarType::F32,
            writes_exec: true,
        }),
        0xA8 => Some(VopcKind::Class {
            scalar: ScalarType::F64,
            writes_exec: false,
        }),
        0xB8 => Some(VopcKind::Class {
            scalar: ScalarType::F64,
            writes_exec: true,
        }),
        0x8F => Some(VopcKind::Class {
            scalar: ScalarType::F16,
            writes_exec: false,
        }),
        0x9F => Some(VopcKind::Class {
            scalar: ScalarType::F16,
            writes_exec: true,
        }),
        0x80..=0x87
        | 0x90..=0x97
        | 0xA0..=0xA7
        | 0xB0..=0xB7
        | 0xC0..=0xC7
        | 0xD0..=0xD7
        | 0xE0..=0xE7
        | 0xF0..=0xF7 => {
            let writes_exec = (op & 0x10) != 0;
            let scalar = match op & 0x60 {
                0x00 => ScalarType::I32,
                0x20 => ScalarType::I64,
                0x40 => ScalarType::U32,
                _ => ScalarType::U64,
            };
            let cond = op & 0x07;
            if cond == 0 {
                return Some(VopcKind::ConstBool {
                    value: false,
                    writes_exec,
                });
            }
            if cond == 7 {
                return Some(VopcKind::ConstBool {
                    value: true,
                    writes_exec,
                });
            }
            match int_vopc_predicate(cond) {
                Some(predicate) => Some(VopcKind::Compare {
                    scalar,
                    predicate,
                    writes_exec,
                }),
                None => None,
            }
        }
        _ => None,
    }
}

#[must_use]
pub const fn vopc_writes_exec(op: u8) -> bool {
    matches!(
        decode_vopc_op(op),
        Some(
            VopcKind::Compare {
                writes_exec: true,
                ..
            } | VopcKind::ConstBool {
                writes_exec: true,
                ..
            } | VopcKind::Class {
                writes_exec: true,
                ..
            }
        )
    )
}
