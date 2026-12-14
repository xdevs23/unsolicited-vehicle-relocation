// SPDX-License-Identifier: MIT
use std::error::Error;
use std::fmt;
use std::io;
use std::path::PathBuf;

#[derive(Debug)]
pub enum ProtocolError {
    PayloadTooLarge { size: usize, limit: usize },
    UnknownMessageType(u8),
    InvalidFrameLength(&'static str),
    InvalidModuleId,
    InvalidUtf8(std::str::Utf8Error),
    UnexpectedEof,
    UnexpectedMessage(u8),
    UnsupportedVersion(u8),
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge { size, limit } => {
                write!(f, "frame payload {size} exceeds limit {limit}")
            }
            Self::UnknownMessageType(raw) => write!(f, "unknown message type {raw}"),
            Self::InvalidFrameLength(detail) => write!(f, "invalid frame length: {detail}"),
            Self::InvalidModuleId => write!(f, "invalid module id"),
            Self::InvalidUtf8(err) => write!(f, "invalid UTF-8 in frame: {err}"),
            Self::UnexpectedEof => write!(f, "unexpected EOF while reading frame"),
            Self::UnexpectedMessage(raw) => write!(f, "unexpected message type {raw}"),
            Self::UnsupportedVersion(ver) => write!(f, "unsupported protocol version {ver}"),
        }
    }
}

impl Error for ProtocolError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidUtf8(err) => Some(err),
            Self::PayloadTooLarge { .. }
            | Self::UnknownMessageType(_)
            | Self::InvalidFrameLength(_)
            | Self::InvalidModuleId
            | Self::UnexpectedEof
            | Self::UnexpectedMessage(_)
            | Self::UnsupportedVersion(_) => None,
        }
    }
}

#[derive(Debug)]
pub enum ModuleError {
    Io {
        operation: &'static str,
        source: io::Error,
    },
    InvalidDescriptor(&'static str),
    InvalidPayload(&'static str),
    UnsupportedDevice,
    DeviceNotFound(u32),
}

impl ModuleError {
    #[must_use]
    pub fn io(operation: &'static str, source: io::Error) -> Self {
        Self::Io { operation, source }
    }
}

impl fmt::Display for ModuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { operation, source } => write!(f, "{operation}: {source}"),
            Self::InvalidDescriptor(detail) => write!(f, "invalid device descriptor: {detail}"),
            Self::InvalidPayload(detail) => write!(f, "invalid payload: {detail}"),
            Self::UnsupportedDevice => write!(f, "unsupported device"),
            Self::DeviceNotFound(id) => write!(f, "unknown device id {id}"),
        }
    }
}

impl Error for ModuleError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::InvalidDescriptor(_)
            | Self::InvalidPayload(_)
            | Self::UnsupportedDevice
            | Self::DeviceNotFound(_) => None,
        }
    }
}

#[derive(Debug)]
pub enum CoreError {
    Io {
        operation: &'static str,
        source: io::Error,
    },
    Protocol(ProtocolError),
    TokenFileInvalidLength {
        path: PathBuf,
        len: usize,
    },
    OutboundBufferFull,
}

impl CoreError {
    #[must_use]
    pub fn io(operation: &'static str, source: io::Error) -> Self {
        Self::Io { operation, source }
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { operation, source } => write!(f, "{operation}: {source}"),
            Self::Protocol(err) => write!(f, "{err}"),
            Self::TokenFileInvalidLength { path, len } => {
                write!(
                    f,
                    "token file {} has invalid length {len}",
                    path.display()
                )
            }
            Self::OutboundBufferFull => write!(f, "outbound buffer full"),
        }
    }
}

impl Error for CoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Protocol(err) => Some(err),
            Self::TokenFileInvalidLength { .. } | Self::OutboundBufferFull => None,
        }
    }
}

impl From<ProtocolError> for CoreError {
    fn from(err: ProtocolError) -> Self {
        Self::Protocol(err)
    }
}
