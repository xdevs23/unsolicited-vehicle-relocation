// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_registry_core::Capability;

use crate::submit_detail::SubmitDetail;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UmaUploadSource {
    RawStaging,
    HeapSpans,
    Buffers,
    Images,
    RootViews,
    LookupTables,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubmitStage {
    Materialize,
    ReadabilitySnapshot,
    DirtyPlan,
    Probe,
    ReadHash,
    Upload,
    Translate,
    GpuSubmit,
    Commit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UmaSyncCounter {
    XmemSnapshots,
    ProcMapsSnapshots,
    DirtyLogEvictions,
    RemapSamePfnSkippedPages,
    HeapSpanBytesNoDigest,
    HeapSpanBytesContentChanged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DxMetricKind {
    Present,
    Submit,
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    ExecuteIndirect,
    CopyTexture,
    CopyBuffer,
    Clear,
    CreatePso,
    CreateResource,
    PageMappingBatch,
    UmaUpload,
    UmaUploadBytes,
    UmaSourceBytes(UmaUploadSource),
    SubmitStageMicros(SubmitStage),
    SubmitDetail(SubmitDetail),
    UmaSync(UmaSyncCounter),
    DirtyLogOverflow,
    PageDirtyTrackerActive,
    ShaderCompiled,
    ShaderCacheHit,
    ShaderCompileFailed,
    ShaderCompileStart,
    ShaderCompileDone,
    GpuWorkStart,
    GpuWorkDone,
    DeferredDraw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderCompileKind {
    Compute,
    Graphics,
    Mesh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderCompileActivity {
    pub kind: ShaderCompileKind,
    pub digest_prefix: [u8; 4],
    pub batch_index: u32,
    pub batch_total: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoMetricKind {
    Read,
    Write,
    DecompressIn,
    DecompressOut,
    InflightStart,
    InflightDone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MissingApiKind {
    QueryApiImpl,
    QueryInterface,
    UnimplementedSymbol,
    TrapSlot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DxTraceEvent<'a> {
    pub op: &'a str,
    pub handle: u64,
    pub arg0: u64,
    pub arg1: u64,
    pub arg2: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingApiEvent<'a> {
    pub module: &'a str,
    pub kind: MissingApiKind,
    pub api_id: Option<&'a str>,
    pub iid: Option<&'a str>,
    pub symbol: Option<&'a str>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioPlaybackTelemetry {
    pub underruns: u64,
    pub ring_fill_frames: u64,
    pub ring_target_frames: u64,
    pub tick_to_submit_us: u64,
    pub late_ticks: u64,
    pub lost_ticks: u64,
    pub silent_gap_blocks: u64,
}

pub trait TelemetrySink: Send + Sync {
    fn metrics_enabled(&self) -> bool;

    fn record_dx_metric(&self, kind: DxMetricKind, count: u64);

    fn dx_trace_enabled(&self) -> bool;

    fn record_dx_trace(&self, event: DxTraceEvent<'_>);

    fn record_io(&self, kind: IoMetricKind, ops: u64, bytes: u64);

    fn record_io_file(&self, path: &str, bytes: u64);

    fn record_audio_playback(&self, playback: AudioPlaybackTelemetry);

    fn record_missing_api(&self, event: MissingApiEvent<'_>);

    fn set_shader_compile_activity(&self, token: u64, activity: Option<ShaderCompileActivity>);
}

pub trait TelemetryConsumer: Send + Sync {
    fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>);
}

pub struct TelemetryConsumerSlot;

impl Capability for TelemetryConsumerSlot {
    type Object = Arc<dyn TelemetryConsumer>;
}
