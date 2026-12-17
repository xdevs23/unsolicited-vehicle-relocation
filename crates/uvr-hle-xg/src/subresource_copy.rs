// SPDX-License-Identifier: MIT

use uvr_guest_mem::{arg_u32_at, copy_nonoverlapping, validate_range};

use crate::error::XgError;
use crate::layout::ComputedTextureLayout;
use crate::swizzle::{SubresourceCopyPlan, for_each_subresource_copy_span};

#[derive(Clone, Copy)]
pub(crate) struct CopySubresourceArgs {
    pub dst_addr: u64,
    pub plane: u32,
    pub subresource: u32,
    pub flags: u32,
    pub src_addr: u64,
    pub row_pitch: u32,
    pub slice_pitch: u32,
}

pub(crate) fn decode_copy_subresource_args(
    args: &[u64],
    into_tiled: bool,
) -> Option<CopySubresourceArgs> {
    if into_tiled {
        Some(CopySubresourceArgs {
            dst_addr: *args.first()?,
            plane: arg_u32_at(args, 1)?,
            subresource: arg_u32_at(args, 2)?,
            flags: 0,
            src_addr: *args.get(3)?,
            row_pitch: arg_u32_at(args, 4)?,
            slice_pitch: arg_u32_at(args, 5)?,
        })
    } else {
        Some(CopySubresourceArgs {
            dst_addr: *args.first()?,
            plane: arg_u32_at(args, 1)?,
            subresource: arg_u32_at(args, 2)?,
            flags: arg_u32_at(args, 3)?,
            src_addr: *args.get(4)?,
            row_pitch: arg_u32_at(args, 5)?,
            slice_pitch: arg_u32_at(args, 6)?,
        })
    }
}

/// # Safety
///
/// For `into_tiled == true`, `src_addr` must point to readable linear storage covering
/// `plan.required_linear_bytes` and `dst_addr` must point to a tiled resource of
/// `plan.required_tiled_bytes` where every byte of the target subresource is exclusively writable
/// for this call. For `into_tiled == false`, `src_addr` and `dst_addr` swap roles. The source and
/// destination address ranges must not overlap and must remain valid for the duration of the call.
pub unsafe fn copy_subresource_raw(
    layout: &ComputedTextureLayout,
    plane: u32,
    plan: &SubresourceCopyPlan<'_>,
    src_addr: u64,
    dst_addr: u64,
    into_tiled: bool,
) -> Result<(), XgError> {
    let (src_len, dst_len) = if into_tiled {
        (plan.required_linear_bytes, plan.required_tiled_bytes)
    } else {
        (plan.required_tiled_bytes, plan.required_linear_bytes)
    };
    let src_start = validate_range(src_addr, src_len)?;
    let dst_start = validate_range(dst_addr, dst_len)?;
    let src_end = src_start.checked_add(src_len).ok_or(XgError::Overflow)?;
    let dst_end = dst_start.checked_add(dst_len).ok_or(XgError::Overflow)?;
    if src_len > 0 && dst_len > 0 && !(dst_end <= src_start || src_end <= dst_start) {
        return Err(XgError::OutOfBounds);
    }

    for_each_subresource_copy_span(layout, plane, plan, |lin_off, tiled_off, len| {
        if len == 0 {
            return Ok(());
        }
        let (src_off, dst_off) = if into_tiled {
            (lin_off, tiled_off)
        } else {
            (tiled_off, lin_off)
        };
        let src_span_end = src_off.checked_add(len).ok_or(XgError::Overflow)?;
        let dst_span_end = dst_off.checked_add(len).ok_or(XgError::Overflow)?;
        if src_span_end > src_len || dst_span_end > dst_len {
            return Err(XgError::OutOfBounds);
        }
        let src_span = src_start.checked_add(src_off).ok_or(XgError::Overflow)?;
        let dst_span = dst_start.checked_add(dst_off).ok_or(XgError::Overflow)?;
        let src_span_u64 = u64::try_from(src_span).map_err(|_| XgError::Overflow)?;
        let dst_span_u64 = u64::try_from(dst_span).map_err(|_| XgError::Overflow)?;
        // SAFETY: Non-null, `isize::MAX` limits, non-overflowing base ranges, source/destination
        // disjointness, and per-span bounds were verified above, and the caller guarantees
        // readable source spans and exclusively writable destination spans for the target
        // subresource.
        unsafe { copy_nonoverlapping(dst_span_u64, src_span_u64, len) }?;
        Ok(())
    })
}
