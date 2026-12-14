// SPDX-License-Identifier: MIT
use crate::error::ProtocolError;

pub const PROTOCOL_VERSION: u8 = 2;
pub const TOKEN_LENGTH: usize = 32;
pub const FRAME_HEADER_BYTES: usize = 3;
pub const HELLO_PAYLOAD_BYTES: usize = 1 + TOKEN_LENGTH;
pub const HELLO_FRAME_BYTES: usize = FRAME_HEADER_BYTES + HELLO_PAYLOAD_BYTES;
pub const MAX_PAYLOAD_BYTES: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MessageType {
    Hello = 1,
    DeviceAdd = 2,
    DeviceRemove = 3,
    HostToGuest = 4,
    GuestToHost = 5,
    DeviceRejected = 6,
    Capabilities = 7,
}

impl TryFrom<u8> for MessageType {
    type Error = ProtocolError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        match raw {
            1 => Ok(Self::Hello),
            2 => Ok(Self::DeviceAdd),
            3 => Ok(Self::DeviceRemove),
            4 => Ok(Self::HostToGuest),
            5 => Ok(Self::GuestToHost),
            6 => Ok(Self::DeviceRejected),
            7 => Ok(Self::Capabilities),
            _ => Err(ProtocolError::UnknownMessageType(raw)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Frame {
    Hello {
        version: u8,
        token: [u8; TOKEN_LENGTH],
    },
    DeviceAdd {
        device_id: u32,
        module_id: String,
        descriptor: Vec<u8>,
    },
    DeviceRemove {
        device_id: u32,
    },
    HostToGuest {
        device_id: u32,
        payload: Vec<u8>,
    },
    GuestToHost {
        device_id: u32,
        payload: Vec<u8>,
    },
    DeviceRejected {
        device_id: u32,
    },
    Capabilities {
        module_ids: Vec<String>,
    },
}

impl Frame {
    #[must_use]
    pub const fn message_type(&self) -> MessageType {
        match self {
            Self::Hello { .. } => MessageType::Hello,
            Self::DeviceAdd { .. } => MessageType::DeviceAdd,
            Self::DeviceRemove { .. } => MessageType::DeviceRemove,
            Self::HostToGuest { .. } => MessageType::HostToGuest,
            Self::GuestToHost { .. } => MessageType::GuestToHost,
            Self::DeviceRejected { .. } => MessageType::DeviceRejected,
            Self::Capabilities { .. } => MessageType::Capabilities,
        }
    }
}

#[must_use]
pub fn constant_time_eq(left: &[u8; TOKEN_LENGTH], right: &[u8; TOKEN_LENGTH]) -> bool {
    let mut diff = 0u8;
    for (&a, &b) in left.iter().zip(right.iter()) {
        diff |= a ^ b;
    }
    std::hint::black_box(diff) == 0
}

fn encode_device_add(
    device_id: u32,
    module_id: &str,
    descriptor: &[u8],
) -> Result<Vec<u8>, ProtocolError> {
    let id_bytes = module_id.as_bytes();
    let Ok(id_len) = u8::try_from(id_bytes.len()) else {
        return Err(ProtocolError::InvalidModuleId);
    };
    if id_len == 0 {
        return Err(ProtocolError::InvalidModuleId);
    }
    let total = 4usize
        .saturating_add(1)
        .saturating_add(id_bytes.len())
        .saturating_add(descriptor.len());
    if total > MAX_PAYLOAD_BYTES {
        return Err(ProtocolError::PayloadTooLarge {
            size: total,
            limit: MAX_PAYLOAD_BYTES,
        });
    }
    let mut buf = Vec::with_capacity(total);
    buf.extend_from_slice(&device_id.to_be_bytes());
    buf.push(id_len);
    buf.extend_from_slice(id_bytes);
    buf.extend_from_slice(descriptor);
    Ok(buf)
}

fn encode_device_payload(device_id: u32, payload: &[u8]) -> Result<Vec<u8>, ProtocolError> {
    let total = 4usize.saturating_add(payload.len());
    if total > MAX_PAYLOAD_BYTES {
        return Err(ProtocolError::PayloadTooLarge {
            size: total,
            limit: MAX_PAYLOAD_BYTES,
        });
    }
    let mut buf = Vec::with_capacity(total);
    buf.extend_from_slice(&device_id.to_be_bytes());
    buf.extend_from_slice(payload);
    Ok(buf)
}

fn encode_capabilities(module_ids: &[String]) -> Result<Vec<u8>, ProtocolError> {
    let Ok(count) = u8::try_from(module_ids.len()) else {
        return Err(ProtocolError::InvalidModuleId);
    };
    let mut total = 1usize;
    for id in module_ids {
        let id_bytes = id.as_bytes();
        let Ok(id_len) = u8::try_from(id_bytes.len()) else {
            return Err(ProtocolError::InvalidModuleId);
        };
        if id_len == 0 {
            return Err(ProtocolError::InvalidModuleId);
        }
        total = total.saturating_add(1).saturating_add(id_bytes.len());
    }
    if total > MAX_PAYLOAD_BYTES {
        return Err(ProtocolError::PayloadTooLarge {
            size: total,
            limit: MAX_PAYLOAD_BYTES,
        });
    }
    let mut buf = Vec::with_capacity(total);
    buf.push(count);
    for id in module_ids {
        let id_bytes = id.as_bytes();
        let Ok(id_len) = u8::try_from(id_bytes.len()) else {
            return Err(ProtocolError::InvalidModuleId);
        };
        buf.push(id_len);
        buf.extend_from_slice(id_bytes);
    }
    Ok(buf)
}

pub fn encode_frame(frame: &Frame) -> Result<Vec<u8>, ProtocolError> {
    let (msg_type, payload) = match frame {
        Frame::Hello { version, token } => {
            let mut buf = Vec::with_capacity(HELLO_PAYLOAD_BYTES);
            buf.push(*version);
            buf.extend_from_slice(token);
            (MessageType::Hello, buf)
        }
        Frame::DeviceAdd {
            device_id,
            module_id,
            descriptor,
        } => (
            MessageType::DeviceAdd,
            encode_device_add(*device_id, module_id, descriptor)?,
        ),
        Frame::DeviceRemove { device_id } => {
            (MessageType::DeviceRemove, device_id.to_be_bytes().to_vec())
        }
        Frame::HostToGuest { device_id, payload } => (
            MessageType::HostToGuest,
            encode_device_payload(*device_id, payload)?,
        ),
        Frame::GuestToHost { device_id, payload } => (
            MessageType::GuestToHost,
            encode_device_payload(*device_id, payload)?,
        ),
        Frame::DeviceRejected { device_id } => (
            MessageType::DeviceRejected,
            device_id.to_be_bytes().to_vec(),
        ),
        Frame::Capabilities { module_ids } => {
            (MessageType::Capabilities, encode_capabilities(module_ids)?)
        }
    };

    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err(ProtocolError::PayloadTooLarge {
            size: payload.len(),
            limit: MAX_PAYLOAD_BYTES,
        });
    }
    let Ok(payload_len) = u16::try_from(payload.len()) else {
        return Err(ProtocolError::PayloadTooLarge {
            size: payload.len(),
            limit: MAX_PAYLOAD_BYTES,
        });
    };

    let mut out = Vec::with_capacity(FRAME_HEADER_BYTES + payload.len());
    out.push(msg_type as u8);
    out.extend_from_slice(&payload_len.to_be_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn decode_device_add(payload: &[u8]) -> Result<Frame, ProtocolError> {
    if payload.len() < 5 {
        return Err(ProtocolError::InvalidFrameLength("DEVICE_ADD header"));
    }
    let device_id = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let id_len = usize::from(payload[4]);
    if id_len == 0 {
        return Err(ProtocolError::InvalidModuleId);
    }
    let id_end = 5usize.saturating_add(id_len);
    if id_end > payload.len() {
        return Err(ProtocolError::InvalidFrameLength("DEVICE_ADD module_id"));
    }
    let module_id = std::str::from_utf8(&payload[5..id_end])
        .map_err(ProtocolError::InvalidUtf8)?
        .to_owned();
    Ok(Frame::DeviceAdd {
        device_id,
        module_id,
        descriptor: payload[id_end..].to_vec(),
    })
}

fn decode_capabilities(payload: &[u8]) -> Result<Frame, ProtocolError> {
    let Some(&raw_count) = payload.first() else {
        return Err(ProtocolError::InvalidFrameLength("CAPABILITIES count"));
    };
    let count = usize::from(raw_count);
    let mut offset = 1usize;
    let mut module_ids = Vec::with_capacity(count);
    for _ in 0..count {
        if offset >= payload.len() {
            return Err(ProtocolError::InvalidFrameLength("CAPABILITIES entry len"));
        }
        let id_len = usize::from(payload[offset]);
        offset += 1;
        if id_len == 0 {
            return Err(ProtocolError::InvalidModuleId);
        }
        let id_end = offset.saturating_add(id_len);
        if id_end > payload.len() {
            return Err(ProtocolError::InvalidFrameLength("CAPABILITIES module_id"));
        }
        let module_id = std::str::from_utf8(&payload[offset..id_end])
            .map_err(ProtocolError::InvalidUtf8)?
            .to_owned();
        module_ids.push(module_id);
        offset = id_end;
    }
    if offset != payload.len() {
        return Err(ProtocolError::InvalidFrameLength("CAPABILITIES trailing"));
    }
    Ok(Frame::Capabilities { module_ids })
}

pub fn decode_frame(raw_type: u8, payload: &[u8]) -> Result<Frame, ProtocolError> {
    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err(ProtocolError::PayloadTooLarge {
            size: payload.len(),
            limit: MAX_PAYLOAD_BYTES,
        });
    }
    let msg_type = MessageType::try_from(raw_type)?;
    match msg_type {
        MessageType::Hello => {
            if payload.len() != HELLO_PAYLOAD_BYTES {
                return Err(ProtocolError::InvalidFrameLength("HELLO"));
            }
            let version = payload[0];
            let mut token = [0u8; TOKEN_LENGTH];
            token.copy_from_slice(&payload[1..]);
            Ok(Frame::Hello { version, token })
        }
        MessageType::DeviceAdd => decode_device_add(payload),
        MessageType::DeviceRemove => {
            if payload.len() != 4 {
                return Err(ProtocolError::InvalidFrameLength("DEVICE_REMOVE"));
            }
            let device_id = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            Ok(Frame::DeviceRemove { device_id })
        }
        MessageType::HostToGuest => {
            if payload.len() < 4 {
                return Err(ProtocolError::InvalidFrameLength("HOST_TO_GUEST"));
            }
            let device_id = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            Ok(Frame::HostToGuest {
                device_id,
                payload: payload[4..].to_vec(),
            })
        }
        MessageType::GuestToHost => {
            if payload.len() < 4 {
                return Err(ProtocolError::InvalidFrameLength("GUEST_TO_HOST"));
            }
            let device_id = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            Ok(Frame::GuestToHost {
                device_id,
                payload: payload[4..].to_vec(),
            })
        }
        MessageType::DeviceRejected => {
            if payload.len() != 4 {
                return Err(ProtocolError::InvalidFrameLength("DEVICE_REJECTED"));
            }
            let device_id = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            Ok(Frame::DeviceRejected { device_id })
        }
        MessageType::Capabilities => decode_capabilities(payload),
    }
}

pub fn decode_hello_frame(raw: &[u8]) -> Result<(u8, [u8; TOKEN_LENGTH]), ProtocolError> {
    if raw.len() != HELLO_FRAME_BYTES {
        return Err(ProtocolError::InvalidFrameLength("HELLO frame"));
    }
    let raw_type = raw[0];
    let payload_len = usize::from(u16::from_be_bytes([raw[1], raw[2]]));
    if payload_len != HELLO_PAYLOAD_BYTES {
        return Err(ProtocolError::InvalidFrameLength("HELLO payload"));
    }
    match decode_frame(raw_type, &raw[FRAME_HEADER_BYTES..])? {
        Frame::Hello { version, token } => Ok((version, token)),
        _ => Err(ProtocolError::UnexpectedMessage(raw_type)),
    }
}

#[derive(Debug, Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
}

impl FrameDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[must_use]
    pub fn has_partial_frame(&self) -> bool {
        !self.buf.is_empty()
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<Frame>, ProtocolError> {
        self.buf.extend_from_slice(chunk);
        let mut frames = Vec::new();
        let mut offset = 0usize;

        while self.buf.len() - offset >= FRAME_HEADER_BYTES {
            let raw_type = self.buf[offset];
            let payload_len = usize::from(u16::from_be_bytes([
                self.buf[offset + 1],
                self.buf[offset + 2],
            ]));
            if payload_len > MAX_PAYLOAD_BYTES {
                return Err(ProtocolError::PayloadTooLarge {
                    size: payload_len,
                    limit: MAX_PAYLOAD_BYTES,
                });
            }
            let frame_end = offset + FRAME_HEADER_BYTES + payload_len;
            if self.buf.len() < frame_end {
                break;
            }
            let frame = decode_frame(raw_type, &self.buf[offset + FRAME_HEADER_BYTES..frame_end])?;
            frames.push(frame);
            offset = frame_end;
        }

        if offset > 0 {
            let remaining = self.buf.len() - offset;
            self.buf.copy_within(offset.., 0);
            self.buf.truncate(remaining);
        }
        Ok(frames)
    }
}
