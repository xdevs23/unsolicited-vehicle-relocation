// SPDX-License-Identifier: MIT

use crate::opcodes::{
    VOP_ADD_CO_CI_U32, VOP_CNDMASK_B32, VOP_NOP, VOP_SUB_CO_CI_U32, VOP_SUBREV_CO_CI_U32,
    VOP1_BASE, VOP2_BASE, VOP3_ADD_CO_U32, VOP3_ASHRREV_I64, VOP3_BCNT_U32_B32, VOP3_BFM_B32,
    VOP3_CVT_PK_I16_I32, VOP3_CVT_PK_U16_U32, VOP3_CVT_PKNORM_I16_F32, VOP3_CVT_PKNORM_U16_F32,
    VOP3_LSHLREV_B64, VOP3_LSHRREV_B16, VOP3_LSHRREV_B64, VOP3_MBCNT_HI_U32_B32,
    VOP3_MBCNT_LO_U32_B32, VOP3_MUL_HI_I32, VOP3_MUL_HI_U32, VOP3_MUL_LO_U32, VOP3_PACK_B32_F16,
    VOP3_READLANE_B32, VOP3_SUB_CO_U32, VOP3_SUBREV_CO_U32, VOP3_WRITELANE_B32, VOP3P_PK_ADD_F16,
    VOP3P_PK_ADD_I16, VOP3P_PK_ADD_U16, VOP3P_PK_MAX_F16, VOP3P_PK_MAX_I16, VOP3P_PK_MAX_U16,
    VOP3P_PK_MIN_F16, VOP3P_PK_MIN_I16, VOP3P_PK_MIN_U16, VOP3P_PK_MUL_F16, VOP3P_PK_SUB_I16,
    VOP3P_PK_SUB_U16,
};

const VOP2_END: u16 = VOP2_BASE + 0x3F;
const VOP1_END: u16 = VOP1_BASE + 0x7F;

const VOP3_ADD_F64: u16 = 0x164;
const VOP3_MUL_F64: u16 = 0x165;
const VOP3_MIN_F64: u16 = 0x166;
const VOP3_MAX_F64: u16 = 0x167;
const VOP3_LDEXP_F64: u16 = 0x168;
const VOP3_MUL_LO_I32: u16 = 0x16B;
const VOP3_TRIG_PREOP_F64: u16 = 0x174;
const VOP3_LDEXP_F32: u16 = 0x362;

const VOP3P_PK_MUL_LO_U16: u8 = 0x01;
const VOP3P_PK_LSHLREV_B16: u8 = 0x04;
const VOP3P_PK_LSHRREV_B16: u8 = 0x05;
const VOP3P_PK_ASHRREV_I16: u8 = 0x06;

#[must_use]
pub(crate) const fn vop_src_count(op: u16) -> u8 {
    if op < VOP2_BASE {
        return 2;
    }
    if op <= VOP2_END {
        return match op {
            VOP_CNDMASK_B32 | VOP_ADD_CO_CI_U32 | VOP_SUB_CO_CI_U32 | VOP_SUBREV_CO_CI_U32 => 3,
            _ => 2,
        };
    }
    if op >= VOP1_BASE && op <= VOP1_END {
        return if op == VOP_NOP { 0 } else { 1 };
    }
    match op {
        VOP3_ADD_F64
        | VOP3_MUL_F64
        | VOP3_MIN_F64
        | VOP3_MAX_F64
        | VOP3_LDEXP_F64
        | VOP3_MUL_LO_U32
        | VOP3_MUL_HI_U32
        | VOP3_MUL_LO_I32
        | VOP3_MUL_HI_I32
        | VOP3_TRIG_PREOP_F64
        | VOP3_LSHLREV_B64
        | VOP3_LSHRREV_B64
        | VOP3_ASHRREV_I64
        | VOP3_LSHRREV_B16
        | VOP3_ADD_CO_U32
        | VOP3_SUB_CO_U32
        | VOP3_PACK_B32_F16
        | VOP3_SUBREV_CO_U32
        | VOP3_READLANE_B32
        | VOP3_WRITELANE_B32
        | VOP3_LDEXP_F32
        | VOP3_BFM_B32
        | VOP3_BCNT_U32_B32
        | VOP3_MBCNT_LO_U32_B32
        | VOP3_MBCNT_HI_U32_B32
        | VOP3_CVT_PKNORM_I16_F32
        | VOP3_CVT_PKNORM_U16_F32
        | VOP3_CVT_PK_U16_U32
        | VOP3_CVT_PK_I16_I32 => 2,
        _ => 3,
    }
}

#[must_use]
pub(crate) const fn vop3p_src_count(op: u8) -> u8 {
    match op {
        VOP3P_PK_MUL_LO_U16 | VOP3P_PK_ADD_I16 | VOP3P_PK_SUB_I16 | VOP3P_PK_LSHLREV_B16
        | VOP3P_PK_LSHRREV_B16 | VOP3P_PK_ASHRREV_I16 | VOP3P_PK_MAX_I16 | VOP3P_PK_MIN_I16
        | VOP3P_PK_ADD_U16 | VOP3P_PK_SUB_U16 | VOP3P_PK_MAX_U16 | VOP3P_PK_MIN_U16
        | VOP3P_PK_ADD_F16 | VOP3P_PK_MUL_F16 | VOP3P_PK_MIN_F16 | VOP3P_PK_MAX_F16 => 2,
        _ => 3,
    }
}

#[cfg(test)]
#[path = "tests_vop_arity.rs"]
mod tests_vop_arity;
