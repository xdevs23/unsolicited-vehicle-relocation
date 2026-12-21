// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod adpcm;
mod convert;
mod error;
mod ima_adpcm;
mod opus;
mod pcm;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ima_adpcm;
mod xma2;

pub use adpcm::{decode_ms_adpcm_to_f32, decode_ms_adpcm_with_coefficients_to_f32};
pub use convert::{
    MAX_PITCH_RATIO, MIN_PITCH_RATIO, PitchResampler, convert_to_stereo_48k_f32,
    downmix_frame_to_stereo, ratio_to_q32_clamped, remix_to_stereo_f32, resample_interleaved_f32,
    sanitize_pitch_q32,
};
pub use error::AudioCodecError;
pub use ima_adpcm::{
    IMA_CONSOLE_BLOCK_BYTES_PER_CHANNEL, IMA_CONSOLE_SAMPLES_PER_BLOCK,
    decode_console_ima_adpcm_to_f32, decode_ima_adpcm_to_f32,
};
pub use opus::{OPUS_MAX_FRAME_SAMPLES, OpusStreamDecoder};
pub use pcm::{PcmSampleFormat, decode_pcm_to_f32, f32_to_i16_sample};
pub use xma2::{
    XMA2_FRAME_END_SENTINEL, XMA2_FRAME_SAMPLES, XMA2_PACKET_BITS, XMA2_PACKET_BYTES,
    XMA2_PACKET_HEADER_BITS, XMA2_SUBFRAME_SAMPLES, XMA2_SUBFRAMES_PER_FRAME, Xma2FrameSpan,
    Xma2PacketHeader, Xma2StreamDecoder, extract_xma2_frame, extract_xma2_frame_with_packets,
    parse_xma2_packet_header,
};
