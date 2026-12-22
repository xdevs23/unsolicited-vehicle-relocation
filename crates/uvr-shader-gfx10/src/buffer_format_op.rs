// SPDX-License-Identifier: MIT

use uvr_shader_core::BufferFormatAccess;

use crate::lift_ds_sub_dword::{
    FLAT_OP_LOAD_SHORT_D16_HI, FLAT_OP_LOAD_UBYTE, FLAT_OP_LOAD_UBYTE_D16,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BufferFormatDirection {
    Load,
    Store,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferFormatOp {
    pub(crate) direction: BufferFormatDirection,
    pub(crate) access: BufferFormatAccess,
}

const fn format_op(selector: u8, half_registers: bool) -> BufferFormatOp {
    let components = (selector & 0x3) + 1;
    BufferFormatOp {
        direction: if selector & 0x4 == 0 {
            BufferFormatDirection::Load
        } else {
            BufferFormatDirection::Store
        },
        access: if half_registers {
            BufferFormatAccess::halves(components)
        } else {
            BufferFormatAccess::dwords(components)
        },
    }
}

pub(crate) const fn mubuf_format_op(op: u8) -> Option<BufferFormatOp> {
    match op {
        0x00..=0x07 => Some(format_op(op, false)),
        0x80..=0x87 => Some(format_op(op, true)),
        _ => None,
    }
}

pub(crate) const fn mtbuf_format_op(op: u8) -> Option<BufferFormatOp> {
    match op {
        0x0..=0x7 => Some(format_op(op, false)),
        0x8..=0xF => Some(format_op(op, true)),
        _ => None,
    }
}

impl BufferFormatOp {
    pub(crate) const fn loaded_dwords(self) -> u8 {
        match self.direction {
            BufferFormatDirection::Load => self.access.register_dwords(),
            BufferFormatDirection::Store => 0,
        }
    }

    pub(crate) const fn stored_dwords(self) -> u8 {
        match self.direction {
            BufferFormatDirection::Load => 0,
            BufferFormatDirection::Store => self.access.register_dwords(),
        }
    }

    pub(crate) const fn preserves_half_register(self) -> bool {
        matches!(self.direction, BufferFormatDirection::Load) && self.access.leaves_half_register()
    }
}

pub(crate) const fn mubuf_store_width(op: u8) -> u8 {
    if let Some(format_op) = mubuf_format_op(op) {
        return format_op.stored_dwords();
    }
    match op {
        0x18..=0x1C | 0x30 | 0x32..=0x3D | 0x4D | 0x4E => 1,
        0x1D | 0x31 | 0x4C | 0x50 | 0x52..=0x5D | 0x6D | 0x6E => 2,
        0x1F => 3,
        0x1E | 0x51 | 0x6C => 4,
        _ => 0,
    }
}

pub(crate) const fn mtbuf_store_width(op: u8) -> u8 {
    match mtbuf_format_op(op) {
        Some(format_op) => format_op.stored_dwords(),
        None => 0,
    }
}

pub(crate) const fn mubuf_load_width(op: u8, glc: bool) -> u8 {
    if let Some(format_op) = mubuf_format_op(op) {
        return format_op.loaded_dwords();
    }
    match op {
        FLAT_OP_LOAD_UBYTE..=0x0C | FLAT_OP_LOAD_UBYTE_D16..=FLAT_OP_LOAD_SHORT_D16_HI => 1,
        0x0D => 2,
        0x0F => 3,
        0x0E => 4,
        0x30..=0x3D | 0x4C..=0x4E if glc => 1,
        0x50..=0x5D | 0x6C..=0x6E if glc => 2,
        _ => 0,
    }
}

pub(crate) const fn mtbuf_load_width(op: u8) -> u8 {
    match mtbuf_format_op(op) {
        Some(format_op) => format_op.loaded_dwords(),
        None => 0,
    }
}
