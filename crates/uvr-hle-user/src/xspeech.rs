// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::sync::atomic::AtomicU64;

use uvr_actor::ConsistentCell;
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{write_aligned, write_slice};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{
    HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_POINTER,
    HRESULT_ERROR_NOT_FOUND, HRESULT_S_OK,
};
use crate::xgameruntime::com_outcome;
use crate::xgr_wire::{next_nonzero_id, query_single_interface, validate_guest_utf8_cstr};

const MAX_SPEECH_CSTR_BYTES: usize = 65_536;

pub(crate) const API_XSPEECH: [u8; 16] = [
    0x77, 0x19, 0x24, 0x3e, 0x37, 0x62, 0xe9, 0x41, 0x85, 0x59, 0x10, 0x2c, 0x2d, 0x99, 0x83, 0xf1,
];
pub(crate) const IID_XSPEECH: [u8; 16] = [
    0x73, 0xb3, 0x22, 0xd7, 0x4d, 0x8c, 0x92, 0x46, 0x9e, 0x51, 0xd6, 0xad, 0x9b, 0x37, 0xaa, 0x7d,
];

const SILENT_WAV_HEADER: [u8; 44] = [
    b'R', b'I', b'F', b'F', 36, 0, 0, 0, b'W', b'A', b'V', b'E', b'f', b'm', b't', b' ', 16, 0, 0,
    0, 1, 0, 1, 0, 0x80, 0x3E, 0, 0, 0x00, 0x7D, 0, 0, 2, 0, 16, 0, b'd', b'a', b't', b'a', 0, 0,
    0, 0,
];

#[derive(Clone)]
struct SpeechTables {
    synthesizers: HashSet<u64>,
    streams: HashSet<u64>,
}

impl SpeechTables {
    fn new() -> Self {
        Self {
            synthesizers: HashSet::new(),
            streams: HashSet::new(),
        }
    }
}

pub(crate) struct XSpeechState {
    next_handle: AtomicU64,
    tables: ConsistentCell<SpeechTables>,
}

impl XSpeechState {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            tables: ConsistentCell::new(SpeechTables::new()),
        }
    }

    fn update_tables<R>(&self, update: impl FnOnce(&mut SpeechTables) -> R) -> R {
        self.tables.modify(|current| {
            let mut next = current.clone();
            let output = update(&mut next);
            (next, output)
        })
    }

    fn remove_synthesizer(&self, synth: u64) {
        if !self.tables.read().synthesizers.contains(&synth) {
            return;
        }
        self.update_tables(|tables| tables.synthesizers.retain(|&id| id != synth));
    }

    fn remove_stream(&self, stream: u64) {
        if !self.tables.read().streams.contains(&stream) {
            return;
        }
        self.update_tables(|tables| tables.streams.retain(|&id| id != stream));
    }

    pub(crate) fn invoke_com(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => query_single_interface(
                handle,
                ComInterfaceId::XSpeechSynthesizerApi,
                &[IID_XSPEECH, API_XSPEECH],
                args,
            ),
            8 => com_outcome(HRESULT_S_OK, None),
            9 => self.create_synthesizer(args),
            10 => self.close_synthesizer(args),
            11 => self.validate_synthesizer(args),
            12 => self.set_custom_voice(args),
            13 | 21 => self.create_stream(args),
            14 => self.close_stream(args),
            15 => self.get_stream_data_size(args),
            16 => self.get_stream_data(args),
            _ => com_outcome(HRESULT_E_NOTIMPL, None),
        }
    }

    fn create_synthesizer(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&out_synth_ptr) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_synth_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let synth = next_nonzero_id(&self.next_handle);
        let inserted = self.update_tables(|tables| tables.synthesizers.insert(synth));
        if !inserted {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        // SAFETY: Guest `XSpeechSynthesizerCreate` passes a writable `XSpeechSynthesizerHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_synth_ptr, synth) }.is_err() {
            self.remove_synthesizer(synth);
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn close_synthesizer(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&synth) = args.first()
            && synth != 0
        {
            self.remove_synthesizer(synth);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn validate_synthesizer(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&synth) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if !self.tables.read().synthesizers.contains(&synth) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn set_custom_voice(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&synth), Some(&voice_id_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if !validate_guest_utf8_cstr(voice_id_ptr, MAX_SPEECH_CSTR_BYTES) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        if !self.tables.read().synthesizers.contains(&synth) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        com_outcome(HRESULT_ERROR_NOT_FOUND, None)
    }

    fn create_stream(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&synth), Some(&text_ptr), Some(&out_stream_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_stream_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        if !validate_guest_utf8_cstr(text_ptr, MAX_SPEECH_CSTR_BYTES) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        if !self.tables.read().synthesizers.contains(&synth) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let stream = self.update_tables(|tables| {
            if !tables.synthesizers.contains(&synth) {
                return None;
            }
            let stream = next_nonzero_id(&self.next_handle);
            tables.streams.insert(stream).then_some(stream)
        });
        let Some(stream) = stream else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XSpeechSynthesizerCreateStreamFrom*` passes a writable `XSpeechSynthesizerStreamHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_stream_ptr, stream) }.is_err() {
            self.remove_stream(stream);
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn close_stream(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&stream) = args.first()
            && stream != 0
        {
            self.remove_stream(stream);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn get_stream_data_size(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&stream), Some(&out_size_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_size_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        if !self.tables.read().streams.contains(&stream) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let Ok(size) = u64::try_from(SILENT_WAV_HEADER.len()) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XSpeechSynthesizerGetStreamDataSize` passes a writable `size_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_size_ptr, size) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn get_stream_data(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&stream), Some(&buf_size), Some(&buf_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if !self.tables.read().streams.contains(&stream) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let Ok(required) = u64::try_from(SILENT_WAV_HEADER.len()) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let out_used_ptr = args.get(3).copied().unwrap_or(0);
        if buf_size < required {
            if out_used_ptr != 0 {
                // SAFETY: Guest `XSpeechSynthesizerGetStreamData` passes an optional writable `size_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
                if unsafe { write_aligned::<u64>(out_used_ptr, required) }.is_err() {
                    return com_outcome(HRESULT_E_POINTER, None);
                }
            }
            return com_outcome(HRESULT_E_INSUFFICIENT_BUFFER, None);
        }
        if buf_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XSpeechSynthesizerGetStreamData` passes a writable buffer of `buf_size >= SILENT_WAV_HEADER.len()` bytes; `write_slice` validates non-null and non-overflowing bounds.
        if unsafe { write_slice(buf_ptr, &SILENT_WAV_HEADER) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        if out_used_ptr != 0 {
            // SAFETY: Guest `XSpeechSynthesizerGetStreamData` passes an optional writable `size_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
            if unsafe { write_aligned::<u64>(out_used_ptr, required) }.is_err() {
                return com_outcome(HRESULT_E_POINTER, None);
            }
        }
        com_outcome(HRESULT_S_OK, None)
    }
}
