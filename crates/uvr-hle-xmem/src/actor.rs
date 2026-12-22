// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::{Actor, ActorHandle, ConsistentCell, Flow, Intake, ReplySender, spawn};
use uvr_runtime_core::{
    CarrierHost, MemoryProtect, MemoryRegionInfo, PageMappingBatch, PageMappingRange,
};

use crate::abi::{MemoryBasicInformation, PageGranule, WorkingSetStatistics};
use crate::arena::{PageState, VirtualAllocParams, XMemArena, release_reservation_or_log};
use crate::arena_heap::TakenRelease;
use crate::arena_placeholder::ClaimedPlaceholderSplit;
use crate::error::XmemError;
use crate::phys_io::{VirtualReadChunk, plan_virtual_read};
use crate::pressure::HostMemorySnapshot;
use crate::slab::PageIoTarget;
use crate::sys::VaReservation;

pub(crate) struct OwnedPageMappingBatch {
    pub(crate) destination_va: u64,
    pub(crate) ranges: Vec<PageMappingRange>,
}

pub(crate) enum XMemVirtualCommand {
    RecordRegionAndMaybeCommit {
        reservation: VaReservation,
        step_bytes: u64,
        size: u64,
        params: VirtualAllocParams,
        pages: Vec<PageState>,
        do_commit: bool,
        reply: ReplySender<Result<u64, XmemError>>,
    },
    CommitRange {
        address: u64,
        size: u64,
        protection: MemoryProtect,
        raw_protect: u32,
        reply: ReplySender<Result<(), XmemError>>,
    },
    ProtectRange {
        address: u64,
        size: u64,
        protection: MemoryProtect,
        raw_protect: u32,
        reply: ReplySender<Result<MemoryProtect, XmemError>>,
    },
    TakeRegion {
        address: u64,
        expected_size: u64,
        reply: ReplySender<Result<TakenRelease, XmemError>>,
    },
    RecordHeap {
        reservation: VaReservation,
        reply: ReplySender<Result<u64, XmemError>>,
    },
    TakeHeapOrRegion {
        address: u64,
        reply: ReplySender<Result<TakenRelease, XmemError>>,
    },
    RestoreTakenRelease {
        taken: TakenRelease,
        reply: ReplySender<()>,
    },
    FinishReleaseMappings {
        pfns: Vec<u64>,
        reply: ReplySender<()>,
    },
    CheckPreferredAvailable {
        address: u64,
        end: u64,
        reply: ReplySender<Result<(), XmemError>>,
    },
    RecordPlaceholder {
        reservation: VaReservation,
        reply: ReplySender<Result<u64, XmemError>>,
    },
    ClaimPlaceholderSplit {
        base: u64,
        end: u64,
        reply: ReplySender<Result<ClaimedPlaceholderSplit, XmemError>>,
    },
    RestorePlaceholderSplit {
        split: ClaimedPlaceholderSplit,
        reply: ReplySender<()>,
    },
    CommitOrProtect {
        base_raw: u64,
        size: u64,
        protect: MemoryProtect,
        raw_protect: u32,
        reply: ReplySender<Result<(), XmemError>>,
    },
    ResetRange {
        base_raw: u64,
        size: u64,
        reply: ReplySender<Result<u64, XmemError>>,
    },
    ResetUndoRange {
        base_raw: u64,
        size: u64,
        reply: ReplySender<Result<u64, XmemError>>,
    },
    DrainAllReservations {
        reply: ReplySender<Vec<VaReservation>>,
    },
}

pub(crate) enum XMemPhysicalCommand {
    AllocatePhysicalPages {
        granule: PageGranule,
        requested: usize,
        snapshot: Option<HostMemorySnapshot>,
        reply: ReplySender<Result<Vec<u64>, XmemError>>,
    },
    FreePhysicalPages {
        pfns: Vec<u64>,
        reply: ReplySender<Result<(), XmemError>>,
    },
    MapPhysicalPages {
        va: u64,
        page_count: usize,
        pfns: Option<Vec<u64>>,
        reply: ReplySender<Result<(), XmemError>>,
    },
    MapPhysicalPagesScatter {
        vas: Vec<u64>,
        pfns: Option<Vec<u64>>,
        reply: ReplySender<Result<(), XmemError>>,
    },
    CopyPageMappings {
        pool_va: u64,
        pool_page_count: u32,
        batches: Vec<OwnedPageMappingBatch>,
        reply: ReplySender<Result<(), XmemError>>,
    },
}

pub(crate) enum XMemQueryCommand {
    QueryRegionInfo {
        address: u64,
        reply: ReplySender<Result<MemoryRegionInfo, XmemError>>,
    },
    QueryBasicInfo {
        address: u64,
        reply: ReplySender<Result<MemoryBasicInformation, XmemError>>,
    },
    WorkingSetStatistics {
        flags_raw: u64,
        snapshot: HostMemorySnapshot,
        reply: ReplySender<WorkingSetStatistics>,
    },
    ResolvePageIoTargets {
        pfns: Vec<u64>,
        reply: ReplySender<Result<Vec<PageIoTarget>, XmemError>>,
    },
    PlanVirtualRead {
        va: u64,
        len: usize,
        reply: ReplySender<Result<Option<Vec<VirtualReadChunk>>, XmemError>>,
    },
    SnapshotMappedVirtualRanges {
        reply: ReplySender<Result<Vec<(u64, u64)>, XmemError>>,
    },
}

pub(crate) enum XMemCommand {
    Virtual(XMemVirtualCommand),
    Physical(XMemPhysicalCommand),
    Query(XMemQueryCommand),
}

struct XMemArenaActor {
    arena: XMemArena,
}

impl XMemArenaActor {
    fn new() -> Self {
        Self {
            arena: XMemArena::new(),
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
            } => reply.send(
                self.arena
                    .map_physical_pages(va, page_count, pfns.as_deref()),
            ),
            XMemPhysicalCommand::MapPhysicalPagesScatter { vas, pfns, reply } => {
                reply.send(self.arena.map_physical_pages_scatter(&vas, pfns.as_deref()));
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
                reply.send(
                    self.arena
                        .copy_page_mappings(pool_va, pool_page_count, &borrowed),
                );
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
            XMemQueryCommand::PlanVirtualRead { va, len, reply } => {
                reply.send(plan_virtual_read(&self.arena, va, len));
            }
            XMemQueryCommand::SnapshotMappedVirtualRanges { reply } => {
                reply.send(Ok(self.arena.mapped_virtual_ranges()));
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

fn spawn_xmem_actor() -> Result<ActorHandle<XMemCommand>, XmemError> {
    spawn("uvr-xmem", Intake::unbounded(), XMemArenaActor::new())
        .map_err(|source| XmemError::ActorSpawnFailed { source })
}

pub(crate) struct XMemArenaInner {
    actor: ConsistentCell<Option<ActorHandle<XMemCommand>>>,
    carrier_host: ConsistentCell<Option<Arc<dyn CarrierHost>>>,
}

impl XMemArenaInner {
    pub(crate) fn try_new() -> Result<Self, XmemError> {
        let actor = spawn_xmem_actor()?;
        Ok(Self {
            actor: ConsistentCell::new(Some(actor)),
            carrier_host: ConsistentCell::new(None),
        })
    }

    pub(crate) fn new() -> Self {
        let actor = match spawn_xmem_actor() {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-xmem: {err}");
                None
            }
        };
        Self {
            actor: ConsistentCell::new(actor),
            carrier_host: ConsistentCell::new(None),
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
            match spawn_xmem_actor() {
                Ok(handle) => (Some(handle.clone()), Ok(handle)),
                Err(err) => (None, Err(err)),
            }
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
