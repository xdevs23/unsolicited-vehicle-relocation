// SPDX-License-Identifier: MIT

#[path = "actor_cmd.rs"]
mod cmd;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_actor::{Actor, ActorHandle, ConsistentCell, Flow, Intake, ReplySender, spawn};
use uvr_runtime_core::{CarrierHost, PageMappingBatch};

pub(crate) use self::cmd::{
    OwnedPageMappingBatch, XMemCommand, XMemPhysicalCommand, XMemQueryCommand, XMemVirtualCommand,
};
use crate::arena::{XMemArena, release_reservation_or_log};
use crate::arena_heap::TakenRelease;
use crate::error::XmemError;
use crate::phys_read_plan::{ReadSnapshotGuard, ReadableSnapshot, VirtualReadPlan};

struct XMemArenaActor {
    arena: XMemArena,
    same_pfn_skipped_pages: Arc<AtomicU64>,
}

impl XMemArenaActor {
    const fn new(same_pfn_skipped_pages: Arc<AtomicU64>) -> Self {
        Self {
            arena: XMemArena::new(),
            same_pfn_skipped_pages,
        }
    }

    fn flush_same_pfn_skips(&mut self) {
        let skipped = std::mem::take(&mut self.arena.same_pfn_skipped_pages);
        if skipped > 0 {
            let earlier = self
                .same_pfn_skipped_pages
                .fetch_add(skipped, Ordering::Relaxed);
            debug_assert!(earlier <= u64::MAX - skipped);
        }
    }

    fn handle_virtual(&mut self, command: XMemVirtualCommand) {
        match command {
            XMemVirtualCommand::RecordRegionAndMaybeCommit {
                reservation,
                step_bytes,
                size,
                params,
                pages,
                do_commit,
                reply,
            } => reply.send(self.arena.record_region_and_maybe_commit(
                reservation,
                step_bytes,
                size,
                params,
                pages,
                do_commit,
            )),
            XMemVirtualCommand::CommitRange {
                address,
                size,
                protection,
                raw_protect,
                reply,
            } => reply.send(
                self.arena
                    .commit_range(address, size, protection, raw_protect),
            ),
            XMemVirtualCommand::ProtectRange {
                address,
                size,
                protection,
                raw_protect,
                reply,
            } => reply.send(
                self.arena
                    .protect_range(address, size, protection, raw_protect),
            ),
            XMemVirtualCommand::TakeRegion {
                address,
                expected_size,
                reply,
            } => reply.send(
                self.arena
                    .take_region(address, expected_size)
                    .map(TakenRelease::Region),
            ),
            XMemVirtualCommand::RecordHeap { reservation, reply } => {
                reply.send(self.arena.record_heap(reservation));
            }
            XMemVirtualCommand::TakeHeapOrRegion { address, reply } => {
                reply.send(self.arena.take_heap_or_region(address));
            }
            XMemVirtualCommand::RestoreTakenRelease { taken, reply } => {
                self.arena.restore_taken_release(taken);
                reply.send(());
            }
            XMemVirtualCommand::FinishReleaseMappings { pfns, reply } => {
                self.arena.finish_release_mappings(&pfns);
                reply.send(());
            }
            XMemVirtualCommand::CheckPreferredAvailable {
                address,
                end,
                reply,
            } => reply.send(self.arena.check_preferred_available(address, end)),
            XMemVirtualCommand::RecordPlaceholder { reservation, reply } => {
                reply.send(self.arena.record_placeholder(reservation));
            }
            XMemVirtualCommand::ClaimPlaceholderSplit { base, end, reply } => {
                reply.send(self.arena.claim_placeholder_split(base, end));
            }
            XMemVirtualCommand::RestorePlaceholderSplit { split, reply } => {
                self.arena.restore_placeholder_split(split);
                reply.send(());
            }
            XMemVirtualCommand::CommitOrProtect {
                base_raw,
                size,
                protect,
                raw_protect,
                reply,
            } => reply.send(
                self.arena
                    .commit_or_protect(base_raw, size, protect, raw_protect),
            ),
            XMemVirtualCommand::ResetRange {
                base_raw,
                size,
                reply,
            } => reply.send(self.arena.reset_range(base_raw, size)),
            XMemVirtualCommand::ResetUndoRange {
                base_raw,
                size,
                reply,
            } => reply.send(self.arena.reset_undo_range(base_raw, size)),
            XMemVirtualCommand::DrainAllReservations { reply } => {
                reply.send(self.arena.drain_all_reservations());
            }
        }
    }

    fn handle_physical(&mut self, command: XMemPhysicalCommand) {
        match command {
            XMemPhysicalCommand::AllocatePhysicalPages {
                granule,
                requested,
                snapshot,
                reply,
            } => reply.send(self.arena.allocate_physical_pages(
                granule,
                requested,
                snapshot.as_ref(),
            )),
            XMemPhysicalCommand::FreePhysicalPages { pfns, reply } => {
                reply.send(self.arena.free_physical_pages(&pfns));
            }
            XMemPhysicalCommand::MapPhysicalPages {
                va,
                page_count,
                pfns,
                reply,
            } => {
                let mapped = self
                    .arena
                    .map_physical_pages(va, page_count, pfns.as_deref());
                self.flush_same_pfn_skips();
                reply.send(mapped.map(|_| ()));
            }
            XMemPhysicalCommand::MapPhysicalPagesScatter { vas, pfns, reply } => {
                let mapped = self.arena.map_physical_pages_scatter(&vas, pfns.as_deref());
                self.flush_same_pfn_skips();
                reply.send(mapped.map(|_| ()));
            }
            XMemPhysicalCommand::CopyPageMappings {
                pool_va,
                pool_page_count,
                batches,
                reply,
            } => {
                let borrowed: Vec<PageMappingBatch<'_>> = batches
                    .iter()
                    .map(|batch| PageMappingBatch {
                        destination_va: batch.destination_va,
                        ranges: &batch.ranges,
                    })
                    .collect();
                let copied = self
                    .arena
                    .copy_page_mappings(pool_va, pool_page_count, &borrowed);
                self.flush_same_pfn_skips();
                reply.send(copied.map(|outcome| outcome.remapped_ranges));
            }
            XMemPhysicalCommand::PinPageIoTargets { pfns, reply } => {
                reply.send(self.arena.slabs.pin_page_io_targets(&pfns));
            }
            XMemPhysicalCommand::FinishPinnedPageWrite {
                pfns,
                first_page_offset,
                byte_len,
                reply,
            } => {
                self.arena
                    .record_physical_page_writes(&pfns, first_page_offset, byte_len);
                self.arena.slabs.unpin_page_io_targets(&pfns);
                reply.send(());
            }
            XMemPhysicalCommand::ReleaseReadSnapshot { snapshot_id } => {
                self.arena.slabs.release_read_snapshot(snapshot_id);
            }
        }
    }

    fn handle_query(&mut self, command: XMemQueryCommand) {
        match command {
            XMemQueryCommand::QueryRegionInfo { address, reply } => {
                reply.send(self.arena.query_region_info(address));
            }
            XMemQueryCommand::QueryBasicInfo { address, reply } => {
                reply.send(self.arena.query_basic_info(address));
            }
            XMemQueryCommand::WorkingSetStatistics {
                flags_raw,
                snapshot,
                reply,
            } => reply.send(self.arena.working_set_statistics(flags_raw, &snapshot)),
            XMemQueryCommand::ResolvePageIoTargets { pfns, reply } => {
                reply.send(self.arena.resolve_page_io_targets(&pfns));
            }
            XMemQueryCommand::SnapshotReadPlan { reply } => {
                reply.send(self.arena.raw_read_plan_snapshot());
            }
            XMemQueryCommand::SnapshotReadable { reply } => {
                reply.send(self.arena.raw_readable_snapshot());
            }
            XMemQueryCommand::WrittenVirtualRangesSince { cursor, reply } => {
                reply.send(Ok(self.arena.written_virtual_ranges_since(cursor)));
            }
            XMemQueryCommand::WrittenVirtualRangesBetween {
                since_cursor,
                up_to_cursor,
                reply,
            } => {
                reply.send(Ok(self
                    .arena
                    .written_virtual_ranges_between(since_cursor, up_to_cursor)));
            }
            XMemQueryCommand::AliasedVirtualRanges { reply } => {
                reply.send(Ok(self.arena.aliased_virtual_ranges()));
            }
            XMemQueryCommand::AliasedVirtualRangesVersioned { since_gen, reply } => {
                reply.send(Ok(self.arena.aliased_virtual_ranges_versioned(since_gen)));
            }
            XMemQueryCommand::ExpandAliasedDirtyRanges {
                dirty_va_ranges,
                reply,
            } => {
                reply.send(Ok(self.arena.expand_aliased_dirty_ranges(&dirty_va_ranges)));
            }
        }
    }
}

impl Actor for XMemArenaActor {
    type Message = XMemCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            XMemCommand::Virtual(cmd) => self.handle_virtual(cmd),
            XMemCommand::Physical(cmd) => self.handle_physical(cmd),
            XMemCommand::Query(cmd) => self.handle_query(cmd),
        }
        Flow::Continue
    }
}

fn spawn_xmem_actor(
    same_pfn_skipped_pages: &Arc<AtomicU64>,
) -> Result<ActorHandle<XMemCommand>, XmemError> {
    spawn(
        "uvr-xmem",
        Intake::unbounded(),
        XMemArenaActor::new(Arc::clone(same_pfn_skipped_pages)),
    )
    .map_err(|source| XmemError::ActorSpawnFailed { source })
}

pub(crate) struct XMemArenaInner {
    actor: ConsistentCell<Option<ActorHandle<XMemCommand>>>,
    carrier_host: ConsistentCell<Option<Arc<dyn CarrierHost>>>,
    same_pfn_skipped_pages: Arc<AtomicU64>,
    read_actor_calls: AtomicU64,
}

impl XMemArenaInner {
    pub(crate) fn try_new() -> Result<Self, XmemError> {
        let same_pfn_skipped_pages = Arc::default();
        let actor = spawn_xmem_actor(&same_pfn_skipped_pages)?;
        Ok(Self {
            actor: ConsistentCell::new(Some(actor)),
            carrier_host: ConsistentCell::new(None),
            same_pfn_skipped_pages,
            read_actor_calls: AtomicU64::new(0),
        })
    }

    pub(crate) fn new() -> Self {
        let same_pfn_skipped_pages = Arc::default();
        let actor = match spawn_xmem_actor(&same_pfn_skipped_pages) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-xmem: {err}");
                None
            }
        };
        Self {
            actor: ConsistentCell::new(actor),
            carrier_host: ConsistentCell::new(None),
            same_pfn_skipped_pages,
            read_actor_calls: AtomicU64::new(0),
        }
    }

    fn ensure_actor(&self) -> Result<ActorHandle<XMemCommand>, XmemError> {
        if let Some(handle) = self.actor.read().as_ref() {
            return Ok(handle.clone());
        }
        self.actor.modify(|current| {
            if let Some(handle) = current {
                return (Some(handle.clone()), Ok(handle.clone()));
            }
            match spawn_xmem_actor(&self.same_pfn_skipped_pages) {
                Ok(handle) => (Some(handle.clone()), Ok(handle)),
                Err(err) => (None, Err(err)),
            }
        })
    }

    pub(crate) fn take_same_pfn_skipped_pages(&self) -> u64 {
        self.same_pfn_skipped_pages.swap(0, Ordering::Relaxed)
    }

    pub(crate) fn take_read_actor_calls(&self) -> u64 {
        self.read_actor_calls.swap(0, Ordering::Relaxed)
    }

    pub(crate) fn snapshot_read_plan(&self) -> Result<VirtualReadPlan, XmemError> {
        let earlier = self.read_actor_calls.fetch_add(1, Ordering::Relaxed);
        debug_assert!(earlier < u64::MAX);
        let actor = self.ensure_actor()?;
        let raw = actor
            .ask(|reply| XMemCommand::Query(XMemQueryCommand::SnapshotReadPlan { reply }))
            .map_err(|source| XmemError::ActorAskFailed { source })?;
        Ok(VirtualReadPlan::new(
            raw.file_pages,
            raw.readable,
            ReadSnapshotGuard::new(actor.downgrade(), raw.snapshot_id),
        ))
    }

    pub(crate) fn snapshot_readable(&self) -> Result<ReadableSnapshot, XmemError> {
        let earlier = self.read_actor_calls.fetch_add(1, Ordering::Relaxed);
        debug_assert!(earlier < u64::MAX);
        let actor = self.ensure_actor()?;
        let raw = actor
            .ask(|reply| XMemCommand::Query(XMemQueryCommand::SnapshotReadable { reply }))
            .map_err(|source| XmemError::ActorAskFailed { source })?;
        Ok(ReadableSnapshot {
            map_version: raw.map_version,
            ranges: raw.ranges,
            reserved: raw.reserved,
            write_log_cursor: raw.plan.write_log_cursor,
            plan: VirtualReadPlan::new(
                raw.plan.file_pages,
                raw.plan.readable,
                ReadSnapshotGuard::new(actor.downgrade(), raw.plan.snapshot_id),
            ),
        })
    }

    pub(crate) fn set_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        self.carrier_host.modify(|_| (Some(host), ()));
    }

    pub(crate) fn carrier_host(&self) -> Option<Arc<dyn CarrierHost>> {
        self.carrier_host.read().as_ref().map(Arc::clone)
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, XmemError>
    where
        F: FnOnce(ReplySender<R>) -> XMemCommand,
        R: Send + 'static,
    {
        let actor = self.ensure_actor()?;
        actor
            .ask(build)
            .map_err(|source| XmemError::ActorAskFailed { source })
    }

    pub(crate) fn stop_actor(&self) -> Result<(), XmemError> {
        let Some(actor) = self.actor.read().as_ref().cloned() else {
            return Ok(());
        };
        actor.stop_and_wait().map_err(|err| {
            eprintln!("uvr-hle-xmem: xmem actor stop failed: {err}");
            XmemError::InvalidArgument
        })
    }
}

impl Drop for XMemArenaInner {
    fn drop(&mut self) {
        let Some(actor) = self.actor.read().as_ref().cloned() else {
            return;
        };
        let carrier = self.carrier_host();
        if let Ok(reservations) = actor
            .ask(|reply| XMemCommand::Virtual(XMemVirtualCommand::DrainAllReservations { reply }))
        {
            for reservation in reservations {
                release_reservation_or_log(
                    carrier.as_deref(),
                    reservation,
                    "arena inner drop cleanup",
                );
            }
        }
        if let Err(err) = actor.stop_and_wait() {
            eprintln!("uvr-hle-xmem: xmem actor stop failed: {err}");
        }
    }
}
