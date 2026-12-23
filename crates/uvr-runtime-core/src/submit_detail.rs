// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubmitSubStage {
    DirtyPlanActorWait,
    DirtyPlanSnapshotStaging,
    DirtyPlanSnapshotFlushes,
    DirtyPlanDirtyScan,
    DirtyPlanEpochWalk,
    MaterializeScanOps,
    MaterializeProbePlan,
    MaterializeAllocBuffers,
}

impl SubmitSubStage {
    pub const ALL: [Self; 8] = [
        Self::DirtyPlanActorWait,
        Self::DirtyPlanSnapshotStaging,
        Self::DirtyPlanSnapshotFlushes,
        Self::DirtyPlanDirtyScan,
        Self::DirtyPlanEpochWalk,
        Self::MaterializeScanOps,
        Self::MaterializeProbePlan,
        Self::MaterializeAllocBuffers,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubmitDetail {
    SubStageMicros(SubmitSubStage),
    RawSpansCreated,
    RawSpansEvictedLru,
    RawSpansEvictedUnmap,
    RawSpansResidentBytes,
    UniqueDirtyPages,
    UploadedPages,
    XmemReadActorCalls,
    ImagesHashedUnchanged,
    CommandSlotWaitMicros,
    GpuBusyMicros,
}
