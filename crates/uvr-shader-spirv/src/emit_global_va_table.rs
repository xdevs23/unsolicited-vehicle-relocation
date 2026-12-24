// SPDX-License-Identifier: MIT

use rspirv::dr::Builder;
use spirv::{FunctionControl, LoopControl, SelectionControl, Word};
use uvr_shader_core::{
    GLOBAL_VA_TABLE_ENTRY_DWORDS, GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD,
    GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD, GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD,
    GLOBAL_VA_TABLE_HEADER_DWORDS, GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD,
    GLOBAL_VA_TABLE_HEADER_HEAP_SLOT_COUNT_DWORD, ScalarType, ShaderError, ShaderStage,
};

use crate::types::TypeCache;
use crate::va_table_words::{VaSearchBuilder, VaTableSection};

pub struct ResolveGlobalVaFn {
    pub fn_id: Word,
    pub result_ty: Word,
}

struct VaSearchRange {
    addr: Word,
    first: Word,
    end: Word,
}

struct VaSearchLabels {
    read_hdr: Word,
    loop_head: Word,
    loop_body: Word,
    loop_cont: Word,
    loop_merge: Word,
    check_cand: Word,
    cand_merge: Word,
    exit_lbl: Word,
}

impl VaSearchLabels {
    fn alloc(builder: &mut Builder) -> Self {
        Self {
            read_hdr: builder.id(),
            loop_head: builder.id(),
            loop_body: builder.id(),
            loop_cont: builder.id(),
            loop_merge: builder.id(),
            check_cand: builder.id(),
            cand_merge: builder.id(),
            exit_lbl: builder.id(),
        }
    }
}

impl VaSearchBuilder<'_> {
    fn emit_entry_and_search_range(
        &mut self,
        raw_addr: Word,
        entry_lbl: Word,
        lbl: &VaSearchLabels,
    ) -> Result<VaSearchRange, ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let u64_ty = self.types.scalar_ty(self.builder, ScalarType::U64);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c_align_mask = self.types.const_u64(self.builder, !3u64);
        let c_hdr = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_HEADER_DWORDS);
        let c_stride = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_ENTRY_DWORDS);

        self.begin_block(entry_lbl)?;
        let addr = self
            .builder
            .bitwise_and(u64_ty, None, raw_addr, c_align_mask)
            .map_err(|_| self.err())?;
        let array_len = self
            .builder
            .array_length(u32_ty, None, self.table_var, 0)
            .map_err(|_| self.err())?;
        let has_header = self
            .builder
            .u_greater_than_equal(bool_ty, None, array_len, c_hdr)
            .map_err(|_| self.err())?;
        self.builder
            .selection_merge(lbl.exit_lbl, SelectionControl::NONE)
            .map_err(|_| self.err())?;
        self.builder
            .branch_conditional(has_header, lbl.read_hdr, lbl.exit_lbl, [])
            .map_err(|_| self.err())?;

        self.begin_block(lbl.read_hdr)?;
        let body_words = self
            .builder
            .i_sub(u32_ty, None, array_len, c_hdr)
            .map_err(|_| self.err())?;
        let max_entries = self
            .builder
            .u_div(u32_ty, None, body_words, c_stride)
            .map_err(|_| self.err())?;
        let span_count =
            self.load_clamped_count(GLOBAL_VA_TABLE_HEADER_ENTRY_COUNT_DWORD, max_entries)?;
        let (first, end) = match self.section {
            VaTableSection::GuestSpans => (self.types.const_u32(self.builder, 0), span_count),
            VaTableSection::HeapSlots => {
                let remaining = self
                    .builder
                    .i_sub(u32_ty, None, max_entries, span_count)
                    .map_err(|_| self.err())?;
                let slot_count = self
                    .load_clamped_count(GLOBAL_VA_TABLE_HEADER_HEAP_SLOT_COUNT_DWORD, remaining)?;
                let end = self
                    .builder
                    .i_add(u32_ty, None, span_count, slot_count)
                    .map_err(|_| self.err())?;
                (span_count, end)
            }
        };
        self.builder.branch(lbl.loop_head).map_err(|_| self.err())?;
        Ok(VaSearchRange { addr, first, end })
    }

    fn emit_branchless_loop_body(
        &mut self,
        addr: Word,
        lo: Word,
        hi: Word,
        next_lo_id: Word,
        next_hi_id: Word,
        lbl: &VaSearchLabels,
    ) -> Result<(), ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c1_u32 = self.types.const_u32(self.builder, 1);
        let c_hdr = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_HEADER_DWORDS);
        let c_stride = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_ENTRY_DWORDS);

        self.begin_block(lbl.loop_body)?;
        let diff = self
            .builder
            .i_sub(u32_ty, None, hi, lo)
            .map_err(|_| self.err())?;
        let half = self
            .builder
            .shift_right_logical(u32_ty, None, diff, c1_u32)
            .map_err(|_| self.err())?;
        let mid = self
            .builder
            .i_add(u32_ty, None, lo, half)
            .map_err(|_| self.err())?;
        let entry_off = self
            .builder
            .i_mul(u32_ty, None, mid, c_stride)
            .map_err(|_| self.err())?;
        let base_idx = self
            .builder
            .i_add(u32_ty, None, c_hdr, entry_off)
            .map_err(|_| self.err())?;
        let end_idx = self.offset_u32(base_idx, GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD)?;
        let guest_end = self.load_u64(end_idx)?;
        let go_right = self
            .builder
            .u_less_than_equal(bool_ty, None, guest_end, addr)
            .map_err(|_| self.err())?;
        let mid_plus_1 = self
            .builder
            .i_add(u32_ty, None, mid, c1_u32)
            .map_err(|_| self.err())?;
        let next_lo = self
            .builder
            .select(u32_ty, Some(next_lo_id), go_right, mid_plus_1, lo)
            .map_err(|_| self.err())?;
        debug_assert_eq!(next_lo, next_lo_id);
        let next_hi = self
            .builder
            .select(u32_ty, Some(next_hi_id), go_right, hi, mid)
            .map_err(|_| self.err())?;
        debug_assert_eq!(next_hi, next_hi_id);
        self.builder.branch(lbl.loop_cont).map_err(|_| self.err())?;
        Ok(())
    }

    fn emit_candidate_check(
        &mut self,
        addr: Word,
        lo: Word,
        lbl: &VaSearchLabels,
    ) -> Result<(Word, Word), ShaderError> {
        let u32_ty = self.types.scalar_ty(self.builder, ScalarType::U32);
        let u64_ty = self.types.scalar_ty(self.builder, ScalarType::U64);
        let bool_ty = self.types.scalar_ty(self.builder, ScalarType::Bool);
        let c0_u64 = self.types.const_u64(self.builder, 0);
        let c3_u64 = self.types.const_u64(self.builder, 3);
        let c4_u64 = self.types.const_u64(self.builder, 4);
        let c_hdr = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_HEADER_DWORDS);
        let c_stride = self
            .types
            .const_u32(self.builder, GLOBAL_VA_TABLE_ENTRY_DWORDS);

        self.begin_block(lbl.check_cand)?;
        let entry_off = self
            .builder
            .i_mul(u32_ty, None, lo, c_stride)
            .map_err(|_| self.err())?;
        let base_idx = self
            .builder
            .i_add(u32_ty, None, c_hdr, entry_off)
            .map_err(|_| self.err())?;
        let start_idx = self.offset_u32(base_idx, GLOBAL_VA_TABLE_ENTRY_GUEST_START_DWORD)?;
        let end_idx = self.offset_u32(base_idx, GLOBAL_VA_TABLE_ENTRY_GUEST_END_DWORD)?;
        let delta_idx = self.offset_u32(base_idx, GLOBAL_VA_TABLE_ENTRY_HOST_DELTA_DWORD)?;

        let guest_start = self.load_u64(start_idx)?;
        let guest_end = self.load_u64(end_idx)?;
        let host_delta = self.load_u64(delta_idx)?;

        let ge_start = self
            .builder
            .u_greater_than_equal(bool_ty, None, addr, guest_start)
            .map_err(|_| self.err())?;
        let lt_end = self
            .builder
            .u_less_than(bool_ty, None, addr, guest_end)
            .map_err(|_| self.err())?;
        let rem = self
            .builder
            .i_sub(u64_ty, None, guest_end, addr)
            .map_err(|_| self.err())?;
        let rem_ge_4 = self
            .builder
            .u_greater_than_equal(bool_ty, None, rem, c4_u64)
            .map_err(|_| self.err())?;
        let raw_host = self
            .builder
            .i_add(u64_ty, None, addr, host_delta)
            .map_err(|_| self.err())?;
        let low_bits = self
            .builder
            .bitwise_and(u64_ty, None, raw_host, c3_u64)
            .map_err(|_| self.err())?;
        let is_aligned = self
            .builder
            .i_equal(bool_ty, None, low_bits, c0_u64)
            .map_err(|_| self.err())?;

        let in_span = self
            .builder
            .logical_and(bool_ty, None, ge_start, lt_end)
            .map_err(|_| self.err())?;
        let span_and_rem = self
            .builder
            .logical_and(bool_ty, None, in_span, rem_ge_4)
            .map_err(|_| self.err())?;
        let valid = self
            .builder
            .logical_and(bool_ty, None, span_and_rem, is_aligned)
            .map_err(|_| self.err())?;

        let cand_host = self
            .builder
            .select(u64_ty, None, valid, raw_host, c0_u64)
            .map_err(|_| self.err())?;
        let cand_rem = self
            .builder
            .select(u64_ty, None, valid, rem, c0_u64)
            .map_err(|_| self.err())?;
        self.builder
            .branch(lbl.cand_merge)
            .map_err(|_| self.err())?;
        Ok((cand_host, cand_rem))
    }

    fn emit_return_merges(
        &mut self,
        entry_lbl: Word,
        result_ty: Word,
        cand_host: Word,
        cand_rem: Word,
        lbl: &VaSearchLabels,
    ) -> Result<(), ShaderError> {
        let u64_ty = self.types.scalar_ty(self.builder, ScalarType::U64);
        let c0_u64 = self.types.const_u64(self.builder, 0);

        self.begin_block(lbl.cand_merge)?;
        let loop_host = self
            .builder
            .phi(
                u64_ty,
                None,
                [(c0_u64, lbl.loop_merge), (cand_host, lbl.check_cand)],
            )
            .map_err(|_| self.err())?;
        let loop_rem = self
            .builder
            .phi(
                u64_ty,
                None,
                [(c0_u64, lbl.loop_merge), (cand_rem, lbl.check_cand)],
            )
            .map_err(|_| self.err())?;
        self.builder.branch(lbl.exit_lbl).map_err(|_| self.err())?;

        self.begin_block(lbl.exit_lbl)?;
        let host_out = self
            .builder
            .phi(
                u64_ty,
                None,
                [(c0_u64, entry_lbl), (loop_host, lbl.cand_merge)],
            )
            .map_err(|_| self.err())?;
        let rem_out = self
            .builder
            .phi(
                u64_ty,
                None,
                [(c0_u64, entry_lbl), (loop_rem, lbl.cand_merge)],
            )
            .map_err(|_| self.err())?;
        let packed = self
            .builder
            .composite_construct(result_ty, None, [host_out, rem_out])
            .map_err(|_| self.err())?;
        self.builder.ret_value(packed).map_err(|_| self.err())?;
        Ok(())
    }
}

pub fn maybe_emit_resolve_global_va_fn(
    builder: &mut Builder,
    types: &mut TypeCache,
    stage: ShaderStage,
    table_var: Option<Word>,
    section: VaTableSection,
) -> Result<Option<ResolveGlobalVaFn>, ShaderError> {
    let Some(table_var) = table_var else {
        return Ok(None);
    };
    let mut sb = VaSearchBuilder {
        builder,
        types,
        stage,
        table_var,
        section,
    };
    let u32_ty = sb.types.scalar_ty(sb.builder, ScalarType::U32);
    let u64_ty = sb.types.scalar_ty(sb.builder, ScalarType::U64);
    let bool_ty = sb.types.scalar_ty(sb.builder, ScalarType::Bool);
    let result_ty = sb.builder.type_struct([u64_ty, u64_ty]);

    let fn_ty = sb.builder.type_function(result_ty, [u64_ty]);
    let fn_id = sb
        .builder
        .begin_function(result_ty, None, FunctionControl::NONE, fn_ty)
        .map_err(|_| sb.err())?;
    let raw_addr = sb
        .builder
        .function_parameter(u64_ty)
        .map_err(|_| sb.err())?;
    let entry_lbl = sb.builder.id();
    let lbl = VaSearchLabels::alloc(sb.builder);
    let next_lo_id = sb.builder.id();
    let next_hi_id = sb.builder.id();

    let VaSearchRange { addr, first, end } =
        sb.emit_entry_and_search_range(raw_addr, entry_lbl, &lbl)?;

    sb.begin_block(lbl.loop_head)?;
    let lo = sb
        .builder
        .phi(
            u32_ty,
            None,
            [(first, lbl.read_hdr), (next_lo_id, lbl.loop_cont)],
        )
        .map_err(|_| sb.err())?;
    let hi = sb
        .builder
        .phi(
            u32_ty,
            None,
            [(end, lbl.read_hdr), (next_hi_id, lbl.loop_cont)],
        )
        .map_err(|_| sb.err())?;
    let has_more = sb
        .builder
        .u_less_than(bool_ty, None, lo, hi)
        .map_err(|_| sb.err())?;
    sb.builder
        .loop_merge(lbl.loop_merge, lbl.loop_cont, LoopControl::NONE, [])
        .map_err(|_| sb.err())?;
    sb.builder
        .branch_conditional(has_more, lbl.loop_body, lbl.loop_merge, [])
        .map_err(|_| sb.err())?;

    sb.emit_branchless_loop_body(addr, lo, hi, next_lo_id, next_hi_id, &lbl)?;

    sb.begin_block(lbl.loop_cont)?;
    sb.builder.branch(lbl.loop_head).map_err(|_| sb.err())?;

    sb.begin_block(lbl.loop_merge)?;
    let in_bounds = sb
        .builder
        .u_less_than(bool_ty, None, lo, end)
        .map_err(|_| sb.err())?;
    sb.builder
        .selection_merge(lbl.cand_merge, SelectionControl::NONE)
        .map_err(|_| sb.err())?;
    sb.builder
        .branch_conditional(in_bounds, lbl.check_cand, lbl.cand_merge, [])
        .map_err(|_| sb.err())?;

    let (cand_host, cand_rem) = sb.emit_candidate_check(addr, lo, &lbl)?;
    sb.emit_return_merges(entry_lbl, result_ty, cand_host, cand_rem, &lbl)?;
    sb.builder.end_function().map_err(|_| sb.err())?;
    Ok(Some(ResolveGlobalVaFn { fn_id, result_ty }))
}
