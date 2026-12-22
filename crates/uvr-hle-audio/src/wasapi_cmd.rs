// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::Instant;

use uvr_actor::ReplySender;
use uvr_audio_codec::PitchResampler;
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{AudioFormat, ComCallOutcome};

use crate::error::AudioError;
use crate::wasapi_abi::WaveSampleEncoding;
use crate::wasapi_io::{com_error, com_hresult};
use crate::wasapi_pacer::{OwnedEventHandle, QuantumPacer};
use crate::wasapi_spatial_abi::AudioObjectType;
use crate::wasapi_spatial_mix::SpatialStreamInner;

pub(crate) type RenderPacket = (u64, Vec<f32>);

pub(crate) enum WasapiCmdError {
    Audio(AudioError),
    Hresult(u64),
}

impl WasapiCmdError {
    pub(crate) fn into_com_outcome(self) -> ComCallOutcome {
        match self {
            Self::Audio(err) => com_error(&err),
            Self::Hresult(hr) => com_hresult(hr),
        }
    }
}

impl From<AudioError> for WasapiCmdError {
    fn from(err: AudioError) -> Self {
        Self::Audio(err)
    }
}

pub(crate) struct AudioClientInitSpec {
    pub(crate) event_callback: bool,
    pub(crate) format: AudioFormat,
    pub(crate) encoding: WaveSampleEncoding,
    pub(crate) block_align: u16,
    pub(crate) buffer_frames: u32,
    pub(crate) resampler: Option<PitchResampler>,
    pub(crate) render_buffer: GuestBuffer,
}

pub(crate) struct RetiredVoice {
    pub(crate) voice_id: u64,
    pub(crate) pacer: Option<Arc<QuantumPacer>>,
    pub(crate) event: Option<Arc<OwnedEventHandle>>,
}

pub(crate) struct RetiredWasapiResources {
    pub(crate) voice_ids: Vec<u64>,
    pub(crate) pacers: Vec<Arc<QuantumPacer>>,
    pub(crate) events: Vec<Arc<OwnedEventHandle>>,
}

pub(crate) enum StartPrep {
    StartedNoEvent {
        voice_id: u64,
    },
    NeedsPacer {
        voice_id: u64,
        event_handle: Arc<OwnedEventHandle>,
        existing_pacer: Option<Arc<QuantumPacer>>,
    },
}

pub(crate) enum StopPrep {
    StoppedNoEvent { voice_id: u64 },
    NeedsPacerStop(Arc<QuantumPacer>),
}

pub(crate) struct StartCommit {
    pub(crate) active_pacer: Arc<QuantumPacer>,
    pub(crate) event_handle: Arc<OwnedEventHandle>,
    pub(crate) extra_pacer: Option<Arc<QuantumPacer>>,
    pub(crate) was_started: bool,
}

pub(crate) enum EventHandleCommit {
    UpdatePacer(Arc<QuantumPacer>),
    Committed {
        previous: Option<Arc<OwnedEventHandle>>,
    },
}

pub(crate) enum WasapiClientCommand {
    Initialize {
        handle: u64,
        spec: Box<AudioClientInitSpec>,
        reply: ReplySender<Result<(), WasapiCmdError>>,
    },
    BufferSize {
        handle: u64,
        reply: ReplySender<Result<u32, WasapiCmdError>>,
    },
    IsInitialized {
        handle: u64,
        reply: ReplySender<Result<(), WasapiCmdError>>,
    },
    CurrentPadding {
        handle: u64,
        now: Instant,
        reply: ReplySender<Result<u32, WasapiCmdError>>,
    },
    GetRenderService {
        handle: u64,
        reply: ReplySender<Result<u64, WasapiCmdError>>,
    },
    PrepareStart {
        handle: u64,
        now: Instant,
        reply: ReplySender<Result<StartPrep, WasapiCmdError>>,
    },
    CommitStart {
        handle: u64,
        now: Instant,
        pacer: Arc<QuantumPacer>,
        reply: ReplySender<Result<StartCommit, WasapiCmdError>>,
    },
    RollbackStart {
        handle: u64,
        reply: ReplySender<()>,
    },
    PrepareStop {
        handle: u64,
        now: Instant,
        reply: ReplySender<Result<StopPrep, WasapiCmdError>>,
    },
    CommitStop {
        handle: u64,
        now: Instant,
        reply: ReplySender<Result<(), WasapiCmdError>>,
    },
    Reset {
        handle: u64,
        reply: ReplySender<Result<u64, WasapiCmdError>>,
    },
    CheckEventEligible {
        handle: u64,
        reply: ReplySender<Result<(), WasapiCmdError>>,
    },
    CommitEventHandle {
        handle: u64,
        owned: Arc<OwnedEventHandle>,
        updated_pacer: Option<Arc<QuantumPacer>>,
        reply: ReplySender<Result<EventHandleCommit, WasapiCmdError>>,
    },
    RenderGetBuffer {
        handle: u64,
        req_frames: u32,
        now: Instant,
        reply: ReplySender<Result<u64, WasapiCmdError>>,
    },
    RenderReleaseBuffer {
        handle: u64,
        written_frames: u32,
        flags: u32,
        now: Instant,
        reply: ReplySender<Result<Option<RenderPacket>, WasapiCmdError>>,
    },
}

pub(crate) enum WasapiSpatialCommand {
    ActivateStream {
        stream: SpatialStreamInner,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    AvailableDynamic {
        handle: u64,
        reply: ReplySender<Result<u32, AudioError>>,
    },
    Alias {
        handle: u64,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    PrepareStart {
        handle: u64,
        reply: ReplySender<Result<StartPrep, WasapiCmdError>>,
    },
    CommitStart {
        handle: u64,
        pacer: Arc<QuantumPacer>,
        reply: ReplySender<Result<StartCommit, WasapiCmdError>>,
    },
    RollbackStart {
        handle: u64,
        reply: ReplySender<()>,
    },
    PrepareStop {
        handle: u64,
        reply: ReplySender<Result<StopPrep, WasapiCmdError>>,
    },
    CommitStop {
        handle: u64,
        reply: ReplySender<Result<(), WasapiCmdError>>,
    },
    Reset {
        handle: u64,
        reply: ReplySender<Result<u64, WasapiCmdError>>,
    },
    BeginUpdate {
        handle: u64,
        reply: ReplySender<Result<(u32, u32), ComCallOutcome>>,
    },
    EndUpdate {
        handle: u64,
        reply: ReplySender<Result<(u64, Vec<f32>), ComCallOutcome>>,
    },
    ActivateObject {
        handle: u64,
        obj_type: AudioObjectType,
        reply: ReplySender<Result<u64, WasapiCmdError>>,
    },
    ObjectGetBuffer {
        handle: u64,
        reply: ReplySender<Result<(u64, u32), WasapiCmdError>>,
    },
    ObjectSetEos {
        handle: u64,
        frames: u32,
        reply: ReplySender<Result<(), WasapiCmdError>>,
    },
    ObjectIsActive {
        handle: u64,
        reply: ReplySender<Result<bool, AudioError>>,
    },
    ObjectGetType {
        handle: u64,
        reply: ReplySender<Result<u32, AudioError>>,
    },
    ObjectSetPosition {
        handle: u64,
        position: (f32, f32, f32),
        reply: ReplySender<Result<(), WasapiCmdError>>,
    },
    ObjectSetVolume {
        handle: u64,
        volume: f32,
        reply: ReplySender<Result<(), WasapiCmdError>>,
    },
}

pub(crate) enum WasapiCommand {
    CreateClassFactory {
        reply: ReplySender<Result<u64, AudioError>>,
    },
    HasObject {
        iface: ComInterfaceId,
        handle: u64,
        reply: ReplySender<bool>,
    },
    CreateEnumerator {
        factory_handle: u64,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    CreateCollection {
        enum_handle: u64,
        count: u32,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    CreateDeviceFromEnumerator {
        enum_handle: u64,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    CollectionCount {
        handle: u64,
        reply: ReplySender<Result<u32, AudioError>>,
    },
    CollectionItem {
        handle: u64,
        index: u32,
        reply: ReplySender<Result<u64, WasapiCmdError>>,
    },
    ActivateSpatialClient {
        device_handle: u64,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    ActivateAudioClient {
        device_handle: u64,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    OpenPropertyStore {
        device_handle: u64,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    CreateFormatEnumerator {
        fmt_buf: GuestBuffer,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    FormatEnumeratorAddr {
        handle: u64,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    ReleaseCom {
        iface: ComInterfaceId,
        handle: u64,
        reply: ReplySender<Option<RetiredVoice>>,
    },
    Shutdown {
        reply: ReplySender<Option<RetiredWasapiResources>>,
    },
    Client(WasapiClientCommand),
    Spatial(WasapiSpatialCommand),
}
