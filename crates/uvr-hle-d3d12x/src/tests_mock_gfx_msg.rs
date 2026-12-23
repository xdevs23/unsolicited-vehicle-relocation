// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_actor::{ReplyReceiver, ReplySender};
use uvr_gfx_core::{
    BufferDesc, BufferHandle, ColorSpacePreference, GfxError, ImageDesc, ImageHandle, QueueRole,
    RecordedGpuOp, ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle,
    SamplerHeapUpdate, StagingUploadResult, SubmissionTicket,
};

use super::{BdaSupport, MockGpuState};

pub(in super::super) type MockUpload = (BufferHandle, u64, Vec<u8>);

#[derive(Clone, Copy)]
pub(in super::super) enum MockGpuMutation {
    SetBdaSupport(BdaSupport),
    SetFailNextAllocOom(u32),
    SetFailPresentationOpen(bool),
    SetFailNextUploadCount(u32),
    SetFailNextSubmit(bool),
    SetFailNextResourceHeapUpdate(u32),
    SetCompletedPoint(u64),
    StageNextUploadWith(SubmissionTicket),
    SetRoleCompletedPoint(QueueRole, u64),
    ReleaseHeldTickets(Option<u64>),
    ClearSubmittedOps,
    ClearUploads,
}

pub(in super::super) enum MockControlMsg {
    Snapshot(ReplySender<MockGpuState>),
    Mutate(MockGpuMutation, ReplySender<()>),
    TakeSubmittedOps(ReplySender<Vec<RecordedGpuOp>>),
    TakeUploads(ReplySender<Vec<MockUpload>>),
    TakeOpsAndUploads(ReplySender<(Vec<RecordedGpuOp>, Vec<MockUpload>)>),
}

pub(in super::super) enum MockResourceMsg {
    OpenDevice(bool, ReplySender<Result<bool, GfxError>>),
    CheckSwapchainColorSpace(ColorSpacePreference, ReplySender<Result<(), GfxError>>),
    PresentImage(ImageHandle, ReplySender<()>),
    NextId(ReplySender<Result<NonZeroU64, GfxError>>),
    CreateBuffer(BufferDesc, ReplySender<Result<BufferHandle, GfxError>>),
    CreateBuffers(
        Vec<BufferDesc>,
        bool,
        ReplySender<Vec<Result<BufferHandle, GfxError>>>,
    ),
    DestroyBuffer(BufferHandle, ReplySender<()>),
    RecordBdaQuery(BufferHandle, ReplySender<()>),
    CreateImage(ImageDesc, ReplySender<Result<ImageHandle, GfxError>>),
    CreateImages(
        Vec<ImageDesc>,
        ReplySender<Vec<Result<ImageHandle, GfxError>>>,
    ),
    DestroyImage(ImageHandle, ReplySender<()>),
}

pub(in super::super) enum MockExecutionMsg {
    CreateSamplerHeap(u32, ReplySender<Result<SamplerHeapSetHandle, GfxError>>),
    UpdateSamplerHeap(
        SamplerHeapSetHandle,
        Vec<SamplerHeapUpdate>,
        ReplySender<()>,
    ),
    DestroySamplerHeap(SamplerHeapSetHandle, ReplySender<()>),
    CreateResourceHeap(u32, ReplySender<Result<ResourceHeapSetHandle, GfxError>>),
    UpdateResourceHeap(
        ResourceHeapSetHandle,
        Vec<ResourceHeapUpdate>,
        ReplySender<Result<(), GfxError>>,
    ),
    DestroyResourceHeap(ResourceHeapSetHandle, ReplySender<()>),
    UploadBuffer(
        BufferHandle,
        u64,
        Vec<u8>,
        ReplySender<Result<(), GfxError>>,
    ),
    UploadBuffers(
        Vec<MockUpload>,
        ReplySender<Vec<Result<StagingUploadResult, GfxError>>>,
    ),
    SubmitOps(
        QueueRole,
        Vec<RecordedGpuOp>,
        Vec<SubmissionTicket>,
        ReplySender<Result<SubmissionTicket, GfxError>>,
    ),
    IsTicketCompleted(SubmissionTicket, ReplySender<bool>),
    BeginWaitTicket(SubmissionTicket, ReplySender<Option<ReplyReceiver<()>>>),
    WaitForWaitTicketCalls(usize, ReplySender<Option<ReplyReceiver<()>>>),
    WaitForCompletedPoint(u64, ReplySender<Option<ReplyReceiver<()>>>),
}

pub(in super::super) enum MockGpuMsg {
    Control(MockControlMsg),
    Resource(MockResourceMsg),
    Execution(MockExecutionMsg),
}
