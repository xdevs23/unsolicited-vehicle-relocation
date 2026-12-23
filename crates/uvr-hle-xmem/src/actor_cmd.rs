// SPDX-License-Identifier: MIT

use uvr_actor::ReplySender;
use uvr_runtime_core::{
    AliasedVirtualRangesVersioned, MemoryProtect, MemoryRegionInfo, PageMappingRange,
    WrittenVirtualRanges,
};

use crate::abi::{MemoryBasicInformation, PageGranule, WorkingSetStatistics};
use crate::arena::{PageState, VirtualAllocParams};
use crate::arena_heap::TakenRelease;
use crate::arena_placeholder::ClaimedPlaceholderSplit;
use crate::error::XmemError;
use crate::phys_read_plan::{RawReadPlanSnapshot, RawReadableSnapshot};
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
        reply: ReplySender<Result<Vec<(u64, u64)>, XmemError>>,
    },
    PinPageIoTargets {
        pfns: Vec<u64>,
        reply: ReplySender<Result<Vec<PageIoTarget>, XmemError>>,
    },
    FinishPinnedPageWrite {
        pfns: Vec<u64>,
        first_page_offset: usize,
        byte_len: usize,
        reply: ReplySender<()>,
    },
    ReleaseReadSnapshot {
        snapshot_id: u64,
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
    SnapshotReadPlan {
        reply: ReplySender<RawReadPlanSnapshot>,
    },
    SnapshotReadable {
        reply: ReplySender<RawReadableSnapshot>,
    },
    WrittenVirtualRangesSince {
        cursor: u64,
        reply: ReplySender<Result<WrittenVirtualRanges, XmemError>>,
    },
    WrittenVirtualRangesBetween {
        since_cursor: u64,
        up_to_cursor: u64,
        reply: ReplySender<Result<WrittenVirtualRanges, XmemError>>,
    },
    AliasedVirtualRanges {
        reply: ReplySender<Result<Vec<(u64, u64)>, XmemError>>,
    },
    AliasedVirtualRangesVersioned {
        since_gen: u64,
        reply: ReplySender<Result<AliasedVirtualRangesVersioned, XmemError>>,
    },
    ExpandAliasedDirtyRanges {
        dirty_va_ranges: Vec<(u64, u64)>,
        reply: ReplySender<Result<Vec<(u64, u64)>, XmemError>>,
    },
}

pub(crate) enum XMemCommand {
    Virtual(XMemVirtualCommand),
    Physical(XMemPhysicalCommand),
    Query(XMemQueryCommand),
}
