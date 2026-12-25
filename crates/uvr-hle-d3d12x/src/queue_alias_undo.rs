// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferHandle, ImageHandle};

use crate::depth_color_alias::AliasGroupUndo;
use crate::raw_uma_heap_buffers::PendingSpanCopy;
use crate::resource_heap_sync::mark_slots_for_reresolve;
use crate::state::{ObjectTables, StencilAliasUndo};

#[derive(Default)]
pub(crate) struct AliasPlanUndo {
    pub(crate) depth: Vec<AliasGroupUndo>,
    pub(crate) stencil: Vec<StencilAliasUndo>,
    pub(crate) claimed_stencil_clears: Vec<ImageHandle>,
    pub(crate) reresolve_packed_float_resources: Vec<u64>,
    pub(crate) pending_raw_uma_span_copies: Vec<PendingSpanCopy>,
    pub(crate) deferred_retired_raw_uma_buffers: Vec<BufferHandle>,
}

impl AliasPlanUndo {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.depth.is_empty()
            && self.stencil.is_empty()
            && self.claimed_stencil_clears.is_empty()
            && self.reresolve_packed_float_resources.is_empty()
            && self.pending_raw_uma_span_copies.is_empty()
            && self.deferred_retired_raw_uma_buffers.is_empty()
    }
}

pub(crate) fn undo_alias_plan(tables: &mut ObjectTables, dev_handle: u64, undo: AliasPlanUndo) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        dev.depth_aliases.undo_plan(undo.depth);
        dev.image_tracking.stencil_aliases.undo_plan(undo.stencil);
        if !undo.claimed_stencil_clears.is_empty() {
            let live = &dev.image_refcounts;
            dev.storage_companions
                .restore_uncleared_stencil(&undo.claimed_stencil_clears, |img| {
                    live.contains_key(&img)
                });
        }
        if !undo.pending_raw_uma_span_copies.is_empty()
            || !undo.deferred_retired_raw_uma_buffers.is_empty()
        {
            dev.raw_uma_heap_buffers.restore_pending_span_replacements(
                undo.pending_raw_uma_span_copies,
                undo.deferred_retired_raw_uma_buffers,
            );
        }
    }
    if !undo.reresolve_packed_float_resources.is_empty() {
        mark_slots_for_reresolve(tables, dev_handle, &undo.reresolve_packed_float_resources);
    }
}
