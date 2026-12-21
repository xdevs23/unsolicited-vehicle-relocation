// SPDX-License-Identifier: MIT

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
pub const SOPP_OP_ENDPGM_ORDERED_PS_DONE: u8 = 0x1E;
pub const SOPP_OP_CODE_END: u8 = 0x1F;
pub const SOPP_OP_INST_PREFETCH: u8 = 0x20;
pub const SOPP_OP_CLAUSE: u8 = 0x21;
pub const SOPP_OP_WAITCNT_DEPCTR: u8 = 0x23;
pub const SOPP_OP_ROUND_MODE: u8 = 0x24;
pub const SOPP_OP_DENORM_MODE: u8 = 0x25;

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
pub const SOP1_OP_FF0_I32_B32: u8 = 0x11;
pub const SOP1_OP_FF0_I32_B64: u8 = 0x12;
pub const SOP1_OP_FF1_I32_B32: u8 = 0x13;
pub const SOP1_OP_FF1_I32_B64: u8 = 0x14;
pub const SOP1_OP_FLBIT_I32_B32: u8 = 0x15;
pub const SOP1_OP_FLBIT_I32_B64: u8 = 0x16;
pub const SOP1_OP_FLBIT_I32: u8 = 0x17;
pub const SOP1_OP_FLBIT_I32_I64: u8 = 0x18;
pub const SOP1_OP_BITSET0_B32: u8 = 0x1B;
pub const SOP1_OP_BITSET0_B64: u8 = 0x1C;
pub const SOP1_OP_BITSET1_B32: u8 = 0x1D;
pub const SOP1_OP_BITSET1_B64: u8 = 0x1E;
pub const SOP1_OP_GETPC_B64: u8 = 0x1F;
pub const SOP1_OP_SETPC_B64: u8 = 0x20;
pub const SOP1_OP_SWAPPC_B64: u8 = 0x21;
pub const SOP1_OP_AND_SAVEEXEC_B64: u8 = 0x24;
pub const SOP1_OP_XNOR_SAVEEXEC_B64: u8 = 0x2B;
pub const SOP1_OP_ABS_I32: u8 = 0x34;
pub const SOP1_OP_ANDN1_WREXEC_B64: u8 = 0x39;
pub const SOP1_OP_ANDN2_WREXEC_B64: u8 = 0x3A;
pub const SOP1_OP_BITREPLICATE_B64_B32: u8 = 0x3B;
pub const SOP1_OP_AND_SAVEEXEC_B32: u8 = 0x3C;
pub const SOP1_OP_XNOR_SAVEEXEC_B32: u8 = 0x43;
pub const SOP1_OP_ANDN1_WREXEC_B32: u8 = 0x46;
pub const SOP1_OP_ANDN2_WREXEC_B32: u8 = 0x47;

pub const SOPC_OP_CMP_EQ_I32: u8 = 0x00;
pub const SOPC_OP_CMP_LG_I32: u8 = 0x01;
pub const SOPC_OP_CMP_EQ_U32: u8 = 0x06;
pub const SOPC_OP_CMP_LG_U32: u8 = 0x07;
pub const SOPC_OP_CMP_LE_U32: u8 = 0x0B;
pub const SOPC_OP_BITCMP0_B32: u8 = 0x0C;
pub const SOPC_OP_BITCMP1_B32: u8 = 0x0D;
pub const SOPC_OP_BITCMP0_B64: u8 = 0x0E;
pub const SOPC_OP_BITCMP1_B64: u8 = 0x0F;
pub const SOPC_OP_CMP_EQ_U64: u8 = 0x12;
pub const SOPC_OP_CMP_LG_U64: u8 = 0x13;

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
pub const SOP2_OP_OR_B32: u8 = 0x10;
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
pub const SOP2_OP_BFE_U64: u8 = 0x29;
pub const SOP2_OP_BFE_I64: u8 = 0x2A;
pub const SOP2_OP_LSHL1_ADD_U32: u8 = 0x2E;
pub const SOP2_OP_LSHL4_ADD_U32: u8 = 0x31;
pub const SOP2_OP_MUL_HI_U32: u8 = 0x35;
pub const SOP2_OP_MUL_HI_I32: u8 = 0x36;

#[must_use]
pub const fn is_sopp_endpgm(op: u8) -> bool {
    matches!(
        op,
        SOPP_OP_ENDPGM | SOPP_OP_ENDPGM_SAVED | SOPP_OP_ENDPGM_ORDERED_PS_DONE
    )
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
pub const fn sopc_src_widths(op: u8) -> (u8, u8) {
    let is_cmp64 = matches!(op, SOPC_OP_CMP_EQ_U64 | SOPC_OP_CMP_LG_U64);
    let w0 = if is_cmp64 || matches!(op, SOPC_OP_BITCMP0_B64 | SOPC_OP_BITCMP1_B64) {
        2
    } else {
        1
    };
    let w1 = if is_cmp64 { 2 } else { 1 };
    (w0, w1)
}
