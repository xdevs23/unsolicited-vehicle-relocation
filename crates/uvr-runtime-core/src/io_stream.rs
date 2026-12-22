// SPDX-License-Identifier: MIT

use std::fmt;

use crate::api::ApiStatus;
use crate::error::RuntimeError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BcPackFormat {
    Bc1,
    Bc3,
    Bc4,
    Bc5,
    Bc6h,
    Bc7,
}

impl fmt::Display for BcPackFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Bc1 => "bc1",
            Self::Bc3 => "bc3",
            Self::Bc4 => "bc4",
            Self::Bc5 => "bc5",
            Self::Bc6h => "bc6h",
            Self::Bc7 => "bc7",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecompressionCodec {
    None,
    Zlib,
    BlockCompressed,
    BcPack(BcPackFormat),
    ZlibThenBcPack {
        format: BcPackFormat,
        intermediate_len: u32,
    },
}

impl fmt::Display for DecompressionCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::Zlib => f.write_str("zlib"),
            Self::BlockCompressed => f.write_str("block-compressed"),
            Self::BcPack(format) => write!(f, "bcpack-{format}"),
            Self::ZlibThenBcPack { format, .. } => write!(f, "zlib+bcpack-{format}"),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum StreamPriority {
    Realtime,
    High,
    #[default]
    Normal,
    Low,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamRequest {
    pub request_id: u64,
    pub source_offset: u64,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub codec: DecompressionCodec,
    pub destination_address: u64,
    pub priority: StreamPriority,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamCompletion {
    pub request_id: u64,
    pub bytes_written: u64,
    pub status: ApiStatus,
}

pub trait IoStreamer: Send + Sync {
    fn submit(&self, request: StreamRequest) -> Result<(), RuntimeError>;
    fn wait_completion(&self) -> Result<Option<StreamCompletion>, RuntimeError>;
}
