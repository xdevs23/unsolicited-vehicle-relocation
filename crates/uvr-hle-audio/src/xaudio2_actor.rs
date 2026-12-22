// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_actor::{Actor, Flow, ReplySender};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{AudioFormat, AudioPacing};

use crate::error::AudioError;
use crate::xaudio2::XAudio2Interface;
use crate::xaudio2_abi::{
    XAudio2Buffer, XAudio2FilterParameters, XAudio2VoiceDetails, XAudio2VoiceState,
};
use crate::xaudio2_mixer_reactor::MIXER_QUANTUM;
use crate::xaudio2_render_clock::RenderClock;
use crate::xaudio2_state::{SourceCodec, VoiceCommonState, XAudio2Tables};
use crate::xaudio2_voices::VoiceKind;

pub(crate) const XAUDIO2_HANDLE_PREFIX: u64 = 0x5841_0000_0000_0000;

pub(crate) type RenderedChunks = Vec<(u64, Vec<f32>)>;

pub(crate) enum VoiceCmdError {
    Audio(AudioError),
    Hresult(u64),
}

impl From<AudioError> for VoiceCmdError {
    fn from(err: AudioError) -> Self {
        Self::Audio(err)
    }
}

pub(crate) enum XAudio2VoiceCommand {
    Exists {
        kind: VoiceKind,
        handle: u64,
        reply: ReplySender<bool>,
    },
    Details {
        kind: VoiceKind,
        handle: u64,
        reply: ReplySender<Result<XAudio2VoiceDetails, AudioError>>,
    },
    SetVolume {
        kind: VoiceKind,
        handle: u64,
        volume: f32,
        now: Instant,
        reply: ReplySender<Result<RenderedChunks, AudioError>>,
    },
    GetVolume {
        kind: VoiceKind,
        handle: u64,
        reply: ReplySender<Result<f32, AudioError>>,
    },
    SetChannelVolumes {
        kind: VoiceKind,
        handle: u64,
        volumes: Vec<f32>,
        now: Instant,
        reply: ReplySender<Result<RenderedChunks, AudioError>>,
    },
    GetChannelVolumes {
        kind: VoiceKind,
        handle: u64,
        count: usize,
        reply: ReplySender<Result<Vec<f32>, AudioError>>,
    },
    MasteringChannelMask {
        handle: u64,
        reply: ReplySender<Result<u32, AudioError>>,
    },
}

pub(crate) enum XAudio2RoutingCommand {
    SetOutputMatrix {
        kind: VoiceKind,
        handle: u64,
        dest_key: u64,
        src_ch: u32,
        dst_ch: u32,
        matrix: Vec<f32>,
        now: Instant,
        reply: ReplySender<Result<RenderedChunks, VoiceCmdError>>,
    },
    GetOutputMatrix {
        kind: VoiceKind,
        handle: u64,
        dest_key: u64,
        src_ch: u32,
        dst_ch: u32,
        elem_count: usize,
        reply: ReplySender<Result<Vec<f32>, AudioError>>,
    },
    SetOutputVoices {
        kind: VoiceKind,
        handle: u64,
        send_list_ptr: u64,
        now: Instant,
        reply: ReplySender<Result<RenderedChunks, VoiceCmdError>>,
    },
    SetFilter {
        kind: VoiceKind,
        handle: u64,
        is_output: bool,
        dest_key: u64,
        params: XAudio2FilterParameters,
        now: Instant,
        reply: ReplySender<Result<RenderedChunks, VoiceCmdError>>,
    },
    GetFilter {
        kind: VoiceKind,
        handle: u64,
        is_output: bool,
        dest_key: u64,
        reply: ReplySender<Result<XAudio2FilterParameters, VoiceCmdError>>,
    },
    DestroyDestVoice {
        is_mastering: bool,
        handle: u64,
        reply: ReplySender<Result<(), VoiceCmdError>>,
    },
}

pub(crate) enum XAudio2SourceCommand {
    SetFrequencyRatio {
        handle: u64,
        ratio: f32,
        now: Instant,
        reply: ReplySender<Result<RenderedChunks, VoiceCmdError>>,
    },
    GetFrequencyRatio {
        handle: u64,
        reply: ReplySender<Result<f32, AudioError>>,
    },
    SetStarted {
        handle: u64,
        started: bool,
        now: Instant,
        reply: ReplySender<Result<(), AudioError>>,
    },
    Flush {
        handle: u64,
        now: Instant,
        reply: ReplySender<Result<(), AudioError>>,
    },
    Discontinuity {
        handle: u64,
        reply: ReplySender<Result<(), AudioError>>,
    },
    ExitLoop {
        handle: u64,
        now: Instant,
        reply: ReplySender<Result<RenderedChunks, AudioError>>,
    },
    GetState {
        handle: u64,
        now: Instant,
        reply: ReplySender<Result<(XAudio2VoiceState, RenderedChunks), AudioError>>,
    },
    SetSampleRate {
        handle: u64,
        rate: u32,
        now: Instant,
        reply: ReplySender<Result<RenderedChunks, AudioError>>,
    },
    SubmitBuffer {
        handle: u64,
        xbuf: XAudio2Buffer,
        raw_audio: Vec<u8>,
        now: Instant,
        reply: ReplySender<Result<(bool, RenderedChunks), AudioError>>,
    },
}

pub(crate) enum XAudio2Command {
    CreateEngine {
        reply: ReplySender<Result<u64, AudioError>>,
    },
    EngineExists {
        handle: u64,
        reply: ReplySender<bool>,
    },
    CreateMasteringVoice {
        engine_handle: u64,
        common: VoiceCommonState,
        reply: ReplySender<Result<u64, AudioError>>,
    },
    CreateSubmixVoice {
        engine_handle: u64,
        common: VoiceCommonState,
        processing_stage: u32,
        send_list_ptr: u64,
        reply: ReplySender<Result<u64, VoiceCmdError>>,
    },
    CreateSourceVoice {
        engine_handle: u64,
        common: VoiceCommonState,
        format: AudioFormat,
        codec: SourceCodec,
        max_frequency_ratio: f32,
        send_list_ptr: u64,
        reply: ReplySender<Result<u64, VoiceCmdError>>,
    },
    SetEngineRunning {
        handle: u64,
        running: bool,
        now: Instant,
        reply: ReplySender<Result<Vec<u64>, AudioError>>,
    },
    GetPerformanceData {
        handle: u64,
        reply: ReplySender<Result<(u32, u32, u32), AudioError>>,
    },
    ReleaseCom {
        iface: XAudio2Interface,
        handle: u64,
        reply: ReplySender<()>,
    },
    SetRenderPacing {
        pacing: AudioPacing,
        now: Instant,
    },
    PumpActiveVoices {
        now: Instant,
        reply: ReplySender<(RenderedChunks, bool)>,
    },
    Voice(XAudio2VoiceCommand),
    Routing(XAudio2RoutingCommand),
    Source(XAudio2SourceCommand),
}

pub(crate) struct XAudio2Actor {
    next_handle: u64,
    render_clock: RenderClock,
    pub(crate) tables: XAudio2Tables,
}

impl XAudio2Actor {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: 1,
            render_clock: RenderClock::new(MIXER_QUANTUM),
            tables: XAudio2Tables::new(),
        }
    }

    pub(crate) fn alloc_handle(&mut self, iface: ComInterfaceId) -> u64 {
        let seq = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        XAUDIO2_HANDLE_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
    }
}

impl Actor for XAudio2Actor {
    type Message = XAudio2Command;

    fn handle(&mut self, mut message: Self::Message) -> Flow {
        if matches!(message, XAudio2Command::PumpActiveVoices { .. }) {
            self.render_clock.begin_pump();
        }
        if let Some(now) = message.render_instant_mut() {
            *now = self.render_clock.resolve(*now);
        }
        match message {
            XAudio2Command::SetRenderPacing { pacing, now } => {
                self.render_clock.set_pacing(pacing, now);
            }
            XAudio2Command::CreateEngine { reply } => reply.send(self.create_engine()),
            XAudio2Command::EngineExists { handle, reply } => {
                reply.send(self.tables.engines.contains_key(&handle));
            }
            XAudio2Command::CreateMasteringVoice {
                engine_handle,
                common,
                reply,
            } => reply.send(self.create_mastering_voice(engine_handle, common)),
            XAudio2Command::CreateSubmixVoice {
                engine_handle,
                common,
                processing_stage,
                send_list_ptr,
                reply,
            } => reply.send(self.create_submix_voice(
                engine_handle,
                common,
                processing_stage,
                send_list_ptr,
            )),
            XAudio2Command::CreateSourceVoice {
                engine_handle,
                common,
                format,
                codec,
                max_frequency_ratio,
                send_list_ptr,
                reply,
            } => reply.send(self.create_source_voice(
                engine_handle,
                common,
                format,
                codec,
                max_frequency_ratio,
                send_list_ptr,
            )),
            XAudio2Command::SetEngineRunning {
                handle,
                running,
                now,
                reply,
            } => reply.send(self.set_engine_running(handle, running, now)),
            XAudio2Command::GetPerformanceData { handle, reply } => {
                reply.send(self.get_performance_data(handle));
            }
            XAudio2Command::ReleaseCom {
                iface,
                handle,
                reply,
            } => {
                self.release_com(iface, handle);
                reply.send(());
            }
            XAudio2Command::PumpActiveVoices { now, reply } => {
                reply.send(self.tables.pump_active_voices(now));
            }
            XAudio2Command::Voice(cmd) => self.handle_voice_command(cmd),
            XAudio2Command::Routing(cmd) => self.handle_routing_command(cmd),
            XAudio2Command::Source(cmd) => self.handle_source_command(cmd),
        }
        Flow::Continue
    }
}
