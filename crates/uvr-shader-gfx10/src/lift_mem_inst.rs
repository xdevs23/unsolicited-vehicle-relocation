// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, ShaderError};

use crate::cache_control::CacheControl;
use crate::decoder::Gfx10InstKind;
use crate::lift::LiftContext;
use crate::lift_mem::{BufferArgs, SmemArgs, lift_mtbuf, lift_mubuf, lift_smem};

pub(crate) fn lift_mem_instruction(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    inst: &Gfx10InstKind,
    pc: usize,
) -> Result<(), ShaderError> {
    match inst {
        Gfx10InstKind::Smem {
            op,
            sdata,
            sbase,
            soffset,
            offset,
            glc,
            dlc,
        } => lift_smem(
            ctx,
            cur_block,
            &SmemArgs {
                op: *op,
                sdata: *sdata,
                sbase: *sbase,
                soffset: *soffset,
                offset: *offset,
                cache: CacheControl {
                    glc: *glc,
                    dlc: *dlc,
                },
            },
            pc,
        ),
        Gfx10InstKind::Mubuf {
            op,
            vdata,
            vaddr,
            srsrc,
            soffset,
            offset,
            offen,
            idxen,
            glc,
            dlc,
        }
        | Gfx10InstKind::Mtbuf {
            op,
            vdata,
            vaddr,
            srsrc,
            soffset,
            offset,
            offen,
            idxen,
            glc,
            dlc,
            ..
        } => {
            let instruction_format = match inst {
                Gfx10InstKind::Mtbuf { format, .. } => Some(*format),
                _ => None,
            };
            let args = BufferArgs {
                op: *op,
                vdata: *vdata,
                vaddr: *vaddr,
                srsrc: *srsrc,
                soffset: *soffset,
                offset: *offset,
                offen: *offen,
                idxen: *idxen,
                cache: CacheControl {
                    glc: *glc,
                    dlc: *dlc,
                },
            };
            match instruction_format {
                None => lift_mubuf(ctx, cur_block, &args, pc),
                Some(format) => lift_mtbuf(ctx, cur_block, &args, format, pc),
            }
        }
        _ => ctx.lift_image_or_exp(cur_block, inst, pc),
    }
}
