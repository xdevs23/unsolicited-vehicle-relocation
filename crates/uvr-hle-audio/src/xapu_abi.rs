// SPDX-License-Identifier: MIT

pub(crate) const XAPU_DLL_NAME: &str = "xapu.dll";

pub(crate) const XAPU_E_QUEUE_FULL: u64 = 0x8AC8_1000;
pub(crate) const XAPU_E_PENDING_RESULTS: u64 = 0x8AC8_1001;
pub(crate) const XAPU_E_INVALID_COMMAND: u64 = 0x8AC8_1002;
pub(crate) const XAPU_E_INVALID_STREAM: u64 = 0x8AC8_1003;
pub(crate) const XAPU_E_ALREADY_ACTIVE: u64 = 0x8AC8_1005;
pub(crate) const XAPU_E_BAD_PACKET: u64 = 0x8AC8_1008;

pub(crate) const XAPU_PROCESS_DECODE_OPUS: u32 = 1;
pub(crate) const XAPU_PROCESS_DECODE_CONVERT_OPUS: u32 = 2;
pub(crate) const XAPU_PROCESS_CONVERT_PCM: u32 = 3;

pub(crate) const XAPU_CMD_ACTIVATE: u32 = 1;
pub(crate) const XAPU_CMD_DEACTIVATE: u32 = 2;
pub(crate) const XAPU_CMD_PROCESS: u32 = 3;
pub(crate) const XAPU_CMD_NOTIFY: u32 = 4;
pub(crate) const XAPU_CMD_RESET: u32 = 5;

pub(crate) const XAPU_CMD_OPT_SIGNAL: u32 = 1;
pub(crate) const XAPU_CMD_OPT_FLUSH: u32 = 2;
pub(crate) const XAPU_CMD_OPT_RESET_DECODER: u32 = 4;

pub(crate) const XAPU_CONN_OPT_DEINTERLEAVED_INPUT: u32 = 2;
pub(crate) const XAPU_CONN_OPT_DEINTERLEAVED_OUTPUT: u32 = 4;
pub(crate) const XAPU_CONN_OPT_RESULT_EVENT: u32 = 8;

pub(crate) const XAPU_STATE_OUTPUT_READY: u32 = 1;
pub(crate) const XAPU_STATE_NEED_MORE_INPUT: u32 = 2;
pub(crate) const XAPU_STATE_MORE_OUTPUT_AVAILABLE: u32 = 4;

pub(crate) const XAPU_CONNECT_INPUT_WIRE_SIZE: usize = 24;
pub(crate) const XAPU_CONNECT_OUTPUT_WIRE_SIZE: usize = 16;
pub(crate) const XAPU_COMMAND_ID_WIRE_SIZE: usize = 24;
pub(crate) const XAPU_ACTIVATE_WIRE_SIZE: usize = 56;
pub(crate) const XAPU_PROCESS_WIRE_SIZE: usize = 64;
pub(crate) const XAPU_RESULT_WIRE_SIZE: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XApuConnectInput {
    pub(crate) process: u32,
    pub(crate) streams: u32,
    pub(crate) commands_per_stream: u32,
    pub(crate) memory: u32,
    pub(crate) frames_per_output: u32,
    pub(crate) options: u32,
}

impl XApuConnectInput {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAPU_CONNECT_INPUT_WIRE_SIZE]) -> Self {
        Self {
            process: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            streams: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            commands_per_stream: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            memory: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            frames_per_output: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            options: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XApuConnectOutput {
    pub(crate) memory: u64,
    pub(crate) result_event: u64,
}

impl XApuConnectOutput {
    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; XAPU_CONNECT_OUTPUT_WIRE_SIZE] {
        let mut out = [0u8; XAPU_CONNECT_OUTPUT_WIRE_SIZE];
        out[0..8].copy_from_slice(&self.memory.to_le_bytes());
        out[8..16].copy_from_slice(&self.result_event.to_le_bytes());
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct XApuCommandId {
    pub(crate) kind: u32,
    pub(crate) stream: u32,
    pub(crate) sequence: u32,
    pub(crate) options: u32,
    pub(crate) context: u64,
}

impl XApuCommandId {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAPU_COMMAND_ID_WIRE_SIZE]) -> Self {
        Self {
            kind: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            stream: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            sequence: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            options: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            context: u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
        }
    }

    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; XAPU_COMMAND_ID_WIRE_SIZE] {
        let mut out = [0u8; XAPU_COMMAND_ID_WIRE_SIZE];
        out[0..4].copy_from_slice(&self.kind.to_le_bytes());
        out[4..8].copy_from_slice(&self.stream.to_le_bytes());
        out[8..12].copy_from_slice(&self.sequence.to_le_bytes());
        out[12..16].copy_from_slice(&self.options.to_le_bytes());
        out[16..24].copy_from_slice(&self.context.to_le_bytes());
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct XApuActivateCommand {
    pub(crate) id: XApuCommandId,
    pub(crate) channels: u32,
    pub(crate) init_length: u32,
    pub(crate) init_ptr: u64,
    pub(crate) start_pitch: f32,
    pub(crate) processing_length: u32,
    pub(crate) processing_ptr: u64,
}

impl XApuActivateCommand {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAPU_ACTIVATE_WIRE_SIZE]) -> Self {
        let id = XApuCommandId::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23],
        ]);
        Self {
            id,
            channels: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            init_length: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
            init_ptr: u64::from_le_bytes([b[32], b[33], b[34], b[35], b[36], b[37], b[38], b[39]]),
            start_pitch: f32::from_le_bytes([b[40], b[41], b[42], b[43]]),
            processing_length: u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
            processing_ptr: u64::from_le_bytes([
                b[48], b[49], b[50], b[51], b[52], b[53], b[54], b[55],
            ]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct XApuProcessCommand {
    pub(crate) id: XApuCommandId,
    pub(crate) pitch_ramp: f32,
    pub(crate) target_pitch: f32,
    pub(crate) first_frame: u32,
    pub(crate) frame_count: u32,
    pub(crate) input_length: u32,
    pub(crate) input_ptr: u64,
    pub(crate) output_length: u32,
    pub(crate) output_ptr: u64,
}

impl XApuProcessCommand {
    #[must_use]
    pub(crate) const fn from_le_bytes(b: [u8; XAPU_PROCESS_WIRE_SIZE]) -> Self {
        let id = XApuCommandId::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23],
        ]);
        Self {
            id,
            pitch_ramp: f32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            target_pitch: f32::from_le_bytes([b[28], b[29], b[30], b[31]]),
            first_frame: u32::from_le_bytes([b[32], b[33], b[34], b[35]]),
            frame_count: u32::from_le_bytes([b[36], b[37], b[38], b[39]]),
            input_length: u32::from_le_bytes([b[40], b[41], b[42], b[43]]),
            input_ptr: u64::from_le_bytes([b[44], b[45], b[46], b[47], b[48], b[49], b[50], b[51]]),
            output_length: u32::from_le_bytes([b[52], b[53], b[54], b[55]]),
            output_ptr: u64::from_le_bytes([
                b[56], b[57], b[58], b[59], b[60], b[61], b[62], b[63],
            ]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct XApuResult {
    pub(crate) id: XApuCommandId,
    pub(crate) state: u32,
    pub(crate) state_data: u64,
    pub(crate) usec: u64,
    pub(crate) error: u32,
    pub(crate) frames: u32,
    pub(crate) output_length: u32,
    pub(crate) output_ptr: u64,
    pub(crate) pitch: f32,
    pub(crate) input_length: u32,
    pub(crate) input_ptr: u64,
}

impl XApuResult {
    #[must_use]
    pub(crate) fn empty_for(id: XApuCommandId) -> Self {
        Self {
            id,
            state: 0,
            state_data: 0,
            usec: 0,
            error: 0,
            frames: 0,
            output_length: 0,
            output_ptr: 0,
            pitch: 1.0,
            input_length: 0,
            input_ptr: 0,
        }
    }

    #[must_use]
    pub(crate) fn to_le_bytes(self) -> [u8; XAPU_RESULT_WIRE_SIZE] {
        let mut out = [0u8; XAPU_RESULT_WIRE_SIZE];
        out[0..24].copy_from_slice(&self.id.to_le_bytes());
        out[24..28].copy_from_slice(&self.state.to_le_bytes());
        out[28..36].copy_from_slice(&self.state_data.to_le_bytes());
        out[36..44].copy_from_slice(&self.usec.to_le_bytes());
        out[44..48].copy_from_slice(&self.error.to_le_bytes());
        out[48..52].copy_from_slice(&self.frames.to_le_bytes());
        out[52..56].copy_from_slice(&self.output_length.to_le_bytes());
        out[56..64].copy_from_slice(&self.output_ptr.to_le_bytes());
        out[64..68].copy_from_slice(&self.pitch.to_le_bytes());
        out[68..72].copy_from_slice(&self.input_length.to_le_bytes());
        out[72..80].copy_from_slice(&self.input_ptr.to_le_bytes());
        out
    }
}
