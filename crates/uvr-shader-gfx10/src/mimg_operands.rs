// SPDX-License-Identifier: MIT

use uvr_shader_core::{BufferFormatAccess, ImageDim};

use crate::opcodes::{MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AddressOperand {
    Dword(u8),
    LowHalf(u8),
    HighHalf(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AddressRun {
    first_dword: u8,
    pub(crate) count: u8,
    packs_halves: bool,
}

impl AddressRun {
    const fn dwords(self) -> u8 {
        if self.packs_halves {
            self.count.div_ceil(2)
        } else {
            self.count
        }
    }

    const fn operand(self, index: u8) -> AddressOperand {
        if !self.packs_halves {
            return AddressOperand::Dword(self.first_dword + index);
        }
        let dword = self.first_dword + index / 2;
        if index.is_multiple_of(2) {
            AddressOperand::LowHalf(dword)
        } else {
            AddressOperand::HighHalf(dword)
        }
    }

    pub(crate) const fn leading(self, count: u8) -> Self {
        Self { count, ..self }
    }

    pub(crate) fn operands(self) -> impl Iterator<Item = AddressOperand> {
        (0..self.count).map(move |index| self.operand(index))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MimgAddressLayout {
    pub(crate) offset: Option<AddressOperand>,
    pub(crate) bias: Option<AddressOperand>,
    pub(crate) compare: Option<AddressOperand>,
    pub(crate) gradients: Option<[AddressRun; 2]>,
    pub(crate) coords: AddressRun,
    pub(crate) sample_index: Option<AddressOperand>,
    pub(crate) level: Option<AddressOperand>,
    pub(crate) dwords: u8,
}

pub(crate) const fn image_dim_from_mimg(dim: u8) -> ImageDim {
    match dim & 0x7 {
        0 => ImageDim::D1,
        1 => ImageDim::D2,
        2 => ImageDim::D3,
        4 => ImageDim::D1Array,
        3 | 5 => ImageDim::D2Array,
        6 => ImageDim::D2Msaa,
        _ => ImageDim::D2MsaaArray,
    }
}

const fn mimg_is_filtered(op: u8) -> bool {
    matches!(op, 0x20..=0x5F)
}

const fn mimg_is_gather(op: u8) -> bool {
    matches!(op, 0x40..=0x5F)
}

const fn mimg_takes_level(op: u8) -> Option<bool> {
    match op {
        0x01 | 0x04 | 0x05 | 0x09 | 0x0B | 0x0E => Some(true),
        0x00 | 0x02 | 0x03 | 0x08 | 0x0A | 0x0F..=0x1C | 0x60 | 0x80 => Some(false),
        0x20..=0x5F => {
            let variant = op & 0x07;
            if mimg_is_gather(op) && matches!(variant, 2 | 3) {
                None
            } else {
                Some(matches!(variant, 1 | 3 | 4 | 6))
            }
        }
        _ => None,
    }
}

pub(crate) fn mimg_address_layout(op: u8, dim: ImageDim, a16: bool) -> Option<MimgAddressLayout> {
    let takes_level = mimg_takes_level(op)?;
    let filtered = mimg_is_filtered(op);
    let variant = op & 0x07;
    let mut next_dword = 0u8;
    let mut take_dword = |present: bool| {
        (filtered && present).then(|| {
            let dword = next_dword;
            next_dword += 1;
            dword
        })
    };
    let offset = take_dword((op & 0x10) != 0).map(AddressOperand::Dword);
    let bias = take_dword(matches!(variant, 5 | 6)).map(if a16 {
        AddressOperand::LowHalf
    } else {
        AddressOperand::Dword
    });
    let compare = take_dword((op & 0x08) != 0).map(AddressOperand::Dword);
    let gradients = (filtered && matches!(variant, 2 | 3)).then(|| {
        [0, 1].map(|_| {
            let run = AddressRun {
                first_dword: next_dword,
                count: dim.grad_lanes(),
                packs_halves: false,
            };
            next_dword += run.dwords();
            run
        })
    });
    let coord_lanes = if op == 0x0E { 0 } else { dim.coord_lanes() };
    let sample_lanes = u8::from(op != 0x0E && dim.is_msaa());
    let texel = AddressRun {
        first_dword: next_dword,
        count: coord_lanes + sample_lanes + u8::from(takes_level),
        packs_halves: a16,
    };
    Some(MimgAddressLayout {
        offset,
        bias,
        compare,
        gradients,
        coords: texel.leading(coord_lanes),
        sample_index: (sample_lanes != 0).then(|| texel.operand(coord_lanes)),
        level: takes_level.then(|| texel.operand(coord_lanes + sample_lanes)),
        dwords: next_dword + texel.dwords(),
    })
}

pub(crate) fn expected_mimg_addr_count(op: u8, dim: u8, a16: bool) -> Option<u8> {
    match op {
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY => Some(if a16 { 8 } else { 11 }),
        MIMG_OP_IMAGE_BVH64_INTERSECT_RAY => Some(if a16 { 9 } else { 12 }),
        _ => mimg_address_layout(op, image_dim_from_mimg(dim), a16).map(|layout| layout.dwords),
    }
}

pub(crate) const fn mimg_channel_mask(op: u8, dmask: u8) -> u8 {
    if mimg_is_gather(op) { 0xF } else { dmask & 0xF }
}

pub(crate) fn mimg_data_access(op: u8, dmask: u8, d16: bool) -> BufferFormatAccess {
    let mask = mimg_channel_mask(op, dmask);
    let components = (0..4u8).map(|channel| (mask >> channel) & 1).sum();
    let packs_halves =
        d16 && (mimg_is_filtered(op) || matches!(op, 0x00 | 0x01 | 0x08 | 0x09 | 0x80));
    if packs_halves {
        BufferFormatAccess::halves(components)
    } else {
        BufferFormatAccess::dwords(components)
    }
}
