// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;

use uvr_audio_codec::AudioCodecError;
use uvr_runtime_core::{AudioBackendFailure, RuntimeError};

pub(crate) const PIPEWIRE_MODULE_NAME: &str = "uvr-audio-pipewire";

#[derive(Debug)]
pub enum PipeWireError {
    LibraryUnavailable,
    MissingSymbol { symbol: &'static str },
    DaemonUnavailable,
    LoopCreateFailed,
    PropertiesCreateFailed,
    StreamCreateFailed,
    StreamConnectFailed { code: i32 },
    LoopStartFailed { code: i32 },
    ReactorUnavailable,
    Codec { source: AudioCodecError },
}

impl PipeWireError {
    #[must_use]
    pub const fn is_permanent_library_error(&self) -> bool {
        match self {
            Self::LibraryUnavailable | Self::MissingSymbol { .. } => true,
            Self::DaemonUnavailable
            | Self::LoopCreateFailed
            | Self::PropertiesCreateFailed
            | Self::StreamCreateFailed
            | Self::StreamConnectFailed { .. }
            | Self::LoopStartFailed { .. }
            | Self::ReactorUnavailable
            | Self::Codec { .. } => false,
        }
    }

    #[must_use]
    pub const fn to_runtime_error(&self) -> RuntimeError {
        let failure = match self {
            Self::LibraryUnavailable => AudioBackendFailure::LibraryUnavailable,
            Self::MissingSymbol { symbol } => AudioBackendFailure::MissingSymbol { symbol },
            Self::DaemonUnavailable => AudioBackendFailure::DaemonUnavailable,
            Self::LoopCreateFailed => AudioBackendFailure::OperationFailed {
                operation: "pw_thread_loop_new",
                code: None,
            },
            Self::PropertiesCreateFailed => AudioBackendFailure::OperationFailed {
                operation: "pw_properties_new_dict",
                code: None,
            },
            Self::StreamCreateFailed => AudioBackendFailure::OperationFailed {
                operation: "pw_stream_new_simple",
                code: None,
            },
            Self::StreamConnectFailed { code } => AudioBackendFailure::OperationFailed {
                operation: "pw_stream_connect",
                code: Some(*code),
            },
            Self::LoopStartFailed { code } => AudioBackendFailure::OperationFailed {
                operation: "pw_thread_loop_start",
                code: Some(*code),
            },
            Self::ReactorUnavailable => AudioBackendFailure::OperationFailed {
                operation: "pipewire_reactor",
                code: None,
            },
            Self::Codec { source } => match source {
                AudioCodecError::InvalidSampleRate { sample_rate_hz } => {
                    AudioBackendFailure::InvalidFormat {
                        sample_rate_hz: Some(*sample_rate_hz),
                        channels: None,
                        bits_per_sample: None,
                    }
                }
                AudioCodecError::InvalidChannelCount { channels } => {
                    AudioBackendFailure::InvalidFormat {
                        sample_rate_hz: None,
                        channels: Some(*channels),
                        bits_per_sample: None,
                    }
                }
                AudioCodecError::InvalidBitsPerSample { bits_per_sample } => {
                    AudioBackendFailure::InvalidFormat {
                        sample_rate_hz: None,
                        channels: None,
                        bits_per_sample: Some(*bits_per_sample),
                    }
                }
                AudioCodecError::InvalidBlockAlign { .. }
                | AudioCodecError::InvalidCoefficientTable
                | AudioCodecError::InvalidStepIndex { .. }
                | AudioCodecError::InvalidPredictorIndex { .. }
                | AudioCodecError::InvalidFrameSlice
                | AudioCodecError::EmptyOpusPacket
                | AudioCodecError::OpusInitFailed { .. }
                | AudioCodecError::OpusDecodeFailed { .. }
                | AudioCodecError::OpusResetFailed { .. } => {
                    AudioBackendFailure::InvalidBufferLayout
                }
            },
        };
        RuntimeError::AudioBackend {
            backend: PIPEWIRE_MODULE_NAME,
            failure,
        }
    }
}

impl fmt::Display for PipeWireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryUnavailable => f.write_str("libpipewire-0.3.so.0 could not be loaded"),
            Self::MissingSymbol { symbol } => {
                write!(f, "required PipeWire symbol not found: {symbol}")
            }
            Self::DaemonUnavailable => f.write_str("PipeWire daemon socket is not available"),
            Self::LoopCreateFailed => f.write_str("pw_thread_loop_new returned null"),
            Self::PropertiesCreateFailed => f.write_str("pw_properties_new_dict returned null"),
            Self::StreamCreateFailed => f.write_str("pw_stream_new_simple returned null"),
            Self::StreamConnectFailed { code } => {
                write!(f, "pw_stream_connect failed with code {code}")
            }
            Self::LoopStartFailed { code } => {
                write!(f, "pw_thread_loop_start failed with code {code}")
            }
            Self::ReactorUnavailable => f.write_str("PipeWire control reactor is unavailable"),
            Self::Codec { source } => {
                write!(f, "PipeWire audio decode/conversion failed: {source}")
            }
        }
    }
}

impl Error for PipeWireError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Codec { source } => Some(source),
            Self::LibraryUnavailable
            | Self::MissingSymbol { .. }
            | Self::DaemonUnavailable
            | Self::LoopCreateFailed
            | Self::PropertiesCreateFailed
            | Self::StreamCreateFailed
            | Self::StreamConnectFailed { .. }
            | Self::LoopStartFailed { .. }
            | Self::ReactorUnavailable => None,
        }
    }
}
