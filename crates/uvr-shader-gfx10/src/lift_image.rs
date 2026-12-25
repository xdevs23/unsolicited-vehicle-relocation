// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, BufferFormatAccess, FormatRegisterWidth, ImageDim, IndexUniformity, IrOp, IrType,
    SamplerRef, ScalarType, ShaderError,
};

use crate::cache_control::CacheControl;
use crate::decoder::Gfx10InstKind;
use crate::descriptor_track::{mimg_is_bvh_intersect, mimg_srsrc_dwords};
use crate::lift::LiftContext;
use crate::lift_atomic::lift_mimg_atomic;
use crate::lift_bindings::ResourceChoices;
use crate::lift_bvh::lift_mimg_bvh_intersect_ray;
use crate::lift_dispatch::dispatch_resource;
use crate::lift_image_sample::{SamplerChoices, lift_mimg_get_lod, lift_mimg_sample_or_gather};
use crate::lift_mimg_operands::{
    TexelAddress, read_address_operand, read_image_store_value, read_texel_address,
    write_image_vector,
};
use crate::mimg_operands::{
    MimgAddressLayout, image_dim_from_mimg, mimg_address_layout, mimg_data_access,
};
use crate::ssa::RegKey;

#[derive(Clone, Copy)]
pub struct MimgFlags {
    pub unorm: bool,
    pub tfe: bool,
    pub lwe: bool,
}

pub struct MimgArgs<'a> {
    pub op: u8,
    pub dmask: u8,
    pub dim: u8,
    pub vdata: u8,
    pub vaddrs: &'a [u8],
    pub srsrc: u8,
    pub ssamp: u8,
    pub r128: bool,
    pub flags: MimgFlags,
    pub cache: CacheControl,
    pub a16: bool,
    pub data: BufferFormatAccess,
}

impl<'a> MimgArgs<'a> {
    #[must_use]
    pub fn from_inst(inst: &'a Gfx10InstKind) -> Option<Self> {
        let Gfx10InstKind::Mimg {
            op,
            dmask,
            dim,
            vdata,
            vaddrs,
            srsrc,
            ssamp,
            r128,
            unorm,
            tfe,
            lwe,
            glc,
            dlc,
            a16,
            d16,
        } = inst
        else {
            return None;
        };
        Some(Self {
            op: *op,
            dmask: *dmask,
            dim: *dim,
            vdata: *vdata,
            vaddrs,
            srsrc: *srsrc,
            ssamp: *ssamp,
            r128: *r128,
            flags: MimgFlags {
                unorm: *unorm,
                tfe: *tfe,
                lwe: *lwe,
            },
            cache: CacheControl {
                glc: *glc,
                dlc: *dlc,
            },
            a16: *a16,
            data: mimg_data_access(*op, *dmask, *d16),
        })
    }

    pub(crate) fn address_layout(
        &self,
        dim: ImageDim,
        pc: usize,
    ) -> Result<MimgAddressLayout, ShaderError> {
        mimg_address_layout(self.op, dim, self.a16).ok_or_else(|| self.unsupported(pc))
    }

    pub(crate) const fn texel_scalar(&self) -> ScalarType {
        match self.data.width {
            FormatRegisterWidth::Dword => ScalarType::F32,
            FormatRegisterWidth::Half => ScalarType::F16,
        }
    }

    pub(crate) fn unsupported(&self, pc: usize) -> ShaderError {
        ShaderError::UnsupportedInstruction {
            opcode: u32::from(self.op),
            offset: pc,
        }
    }
}

fn lift_mimg_load(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture: &ResourceChoices,
    dim: ImageDim,
    pc: usize,
) -> Result<(), ShaderError> {
    let scalar = args.texel_scalar();
    let texel = IrType::Vector { lanes: 4, scalar };
    let TexelAddress {
        coords,
        sample,
        mip,
    } = read_texel_address(ctx, *cur_block, args, dim, pc)?;
    dispatch_resource(ctx, cur_block, args.srsrc, texture, |ctx, blk, texture| {
        let loaded = ctx.ssa.emit(
            *blk,
            texel,
            IrOp::ImageLoad {
                texture,
                dim,
                coords,
                sample,
                lod: mip,
                coherent: args.cache.is_coherent(),
            },
        );
        write_image_vector(ctx, *blk, args, loaded, scalar);
        Ok(())
    })
}

fn lift_mimg_store(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture: &ResourceChoices,
    dim: ImageDim,
    pc: usize,
) -> Result<(), ShaderError> {
    let TexelAddress { coords, sample, .. } = read_texel_address(ctx, *cur_block, args, dim, pc)?;
    let value = read_image_store_value(ctx, *cur_block, args);
    let predicate = ctx.active_lane_predicate(*cur_block);
    dispatch_resource(ctx, cur_block, args.srsrc, texture, |ctx, blk, texture| {
        ctx.ssa.emit_void(
            *blk,
            IrOp::ImageStore {
                texture,
                dim,
                coords,
                sample,
                value,
                predicate,
                coherent: args.cache.is_coherent(),
            },
        );
        Ok(())
    })
}

fn lift_mimg_resinfo(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture: &ResourceChoices,
    dim: ImageDim,
    pc: usize,
) -> Result<(), ShaderError> {
    let Some(level) = args.address_layout(dim, pc)?.level else {
        return Err(args.unsupported(pc));
    };
    let lod = read_address_operand(ctx, *cur_block, args.vaddrs, level, ScalarType::U32);
    let resinfo_ty = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U32,
    };
    dispatch_resource(ctx, cur_block, args.srsrc, texture, |ctx, blk, texture| {
        let queried = ctx
            .ssa
            .emit(*blk, resinfo_ty, IrOp::ImageQuerySize { texture, dim, lod });
        write_image_vector(ctx, *blk, args, queried, ScalarType::U32);
        Ok(())
    })
}

pub fn lift_mimg(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    pc: usize,
) -> Result<(), ShaderError> {
    if mimg_is_bvh_intersect(args.op) {
        return lift_mimg_bvh_intersect_ray(ctx, cur_block, args, pc);
    }
    let srsrc_dwords = mimg_srsrc_dwords(args.op, args.r128);
    let dim = image_dim_from_mimg(args.dim);
    let texture = ctx.resolve_resource(*cur_block, pc, args.srsrc, srsrc_dwords)?;
    if (args.dim & 0x7) == 3 {
        ctx.image_descriptor_words.record_cube_resource(&texture);
    }

    match args.op {
        0x00 | 0x01 | 0x80 => {
            lift_mimg_load(ctx, cur_block, args, &texture, dim, pc)?;
        }
        0x0E => {
            lift_mimg_resinfo(ctx, cur_block, args, &texture, dim, pc)?;
        }
        0x08 | 0x09 => {
            lift_mimg_store(ctx, cur_block, args, &texture, dim, pc)?;
        }
        0x0F..=0x1C => {
            lift_mimg_atomic(ctx, cur_block, args, &texture, dim, pc)?;
        }
        0x20..=0x60 => {
            let cfg_block = ctx.cur_cfg_block;
            let sampler = if let Some(slot) = ctx.inline_samplers.resolve_for_op(cfg_block, pc) {
                SamplerChoices::Fixed(SamplerRef::Binding(slot))
            } else if ctx.descriptor_flow.is_sampler_heap_mimg(cfg_block, pc) {
                let index = ctx.ssa.read_reg(RegKey::Sgpr(args.ssamp), *cur_block);
                SamplerChoices::Fixed(SamplerRef::Heap {
                    index,
                    uniformity: IndexUniformity::NonUniform,
                })
            } else {
                SamplerChoices::Table(ctx.resolve_sampler_slots(pc, args.ssamp)?)
            };
            if args.op == 0x60 {
                lift_mimg_get_lod(ctx, cur_block, args, &texture, &sampler, dim, pc)?;
            } else {
                lift_mimg_sample_or_gather(ctx, cur_block, args, &texture, &sampler, dim, pc)?;
            }
        }
        _ => {
            return Err(args.unsupported(pc));
        }
    }
    Ok(())
}
