// SPDX-License-Identifier: MIT

use crate::{
    AudioCodecError, IMA_CONSOLE_BLOCK_BYTES_PER_CHANNEL, IMA_CONSOLE_SAMPLES_PER_BLOCK,
    PcmSampleFormat, decode_console_ima_adpcm_to_f32, decode_ima_adpcm_to_f32,
    decode_ms_adpcm_with_coefficients_to_f32, decode_pcm_to_f32,
};

#[test]
fn ima_adpcm_mono_and_stereo_decode_and_validate_step_index() {
    let mut mono = vec![0u8; 8];
    mono[0..2].copy_from_slice(&1000i16.to_le_bytes());
    mono[2] = 10;
    mono[4] = 0x84;
    let decoded = match decode_ima_adpcm_to_f32(&mono, 1, 8) {
        Ok(samples) => samples,
        Err(err) => panic!("valid mono IMA-ADPCM must decode: {err}"),
    };
    assert_eq!(decoded.len(), 9);
    assert!((decoded[0] - (1000.0 / 32_768.0)).abs() < 1e-6);

    mono[2] = 89;
    assert!(matches!(
        decode_ima_adpcm_to_f32(&mono, 1, 8),
        Err(AudioCodecError::InvalidStepIndex { step_index: 89 })
    ));

    let mut stereo = vec![0u8; 16];
    stereo[0..2].copy_from_slice(&500i16.to_le_bytes());
    stereo[2] = 5;
    stereo[4..6].copy_from_slice(&(-500i16).to_le_bytes());
    stereo[6] = 5;
    let stereo_decoded = match decode_ima_adpcm_to_f32(&stereo, 2, 16) {
        Ok(samples) => samples,
        Err(err) => panic!("valid stereo IMA-ADPCM must decode: {err}"),
    };
    assert_eq!(stereo_decoded.len(), 18);
    assert!((stereo_decoded[0] - (500.0 / 32_768.0)).abs() < 1e-6);
    assert!((stereo_decoded[1] - (-500.0 / 32_768.0)).abs() < 1e-6);
}

#[test]
fn console_ima_adpcm_uses_interleaved_stereo_blocks_and_64_samples_per_block() {
    let mut stereo = vec![0u8; IMA_CONSOLE_BLOCK_BYTES_PER_CHANNEL * 2];
    stereo[0..2].copy_from_slice(&1024i16.to_le_bytes());
    stereo[2] = 0;
    stereo[4..6].copy_from_slice(&(-1024i16).to_le_bytes());
    stereo[6] = 0;
    let decoded = match decode_console_ima_adpcm_to_f32(&stereo, 2) {
        Ok(samples) => samples,
        Err(err) => panic!("valid console stereo IMA-ADPCM must decode: {err}"),
    };
    assert_eq!(decoded.len(), IMA_CONSOLE_SAMPLES_PER_BLOCK * 2);
    assert!((decoded[0] - (1024.0 / 32_768.0)).abs() < 1e-6);
    assert!((decoded[1] - (-1024.0 / 32_768.0)).abs() < 1e-6);
}

#[test]
fn f64_pcm_preserves_subnormals_negative_zero_and_sanitizes_overflow_consistently() {
    let inputs = [
        0.0f64,
        -0.0f64,
        0.5f64,
        -0.25f64,
        1.0e-40f64,
        -1.0e-40f64,
        1.0e300f64,
        f64::INFINITY,
        f64::NAN,
    ];
    let mut raw = Vec::with_capacity(inputs.len() * 8);
    for value in inputs {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    let decoded = match decode_pcm_to_f32(&raw, PcmSampleFormat::F64, 1) {
        Ok(samples) => samples,
        Err(err) => panic!("f64 PCM must decode: {err}"),
    };
    assert_eq!(decoded.len(), inputs.len());
    assert_eq!(decoded[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(decoded[1].to_bits(), (-0.0f32).to_bits());
    assert_eq!(decoded[2].to_bits(), 0.5f32.to_bits());
    assert_eq!(decoded[3].to_bits(), (-0.25f32).to_bits());
    assert!(decoded[4] > 0.0 && decoded[4] < f32::MIN_POSITIVE);
    assert!(decoded[5] < 0.0 && decoded[5] > -f32::MIN_POSITIVE);
    assert_eq!(decoded[6].to_bits(), 0.0f32.to_bits());
    assert_eq!(decoded[7].to_bits(), 0.0f32.to_bits());
    assert_eq!(decoded[8].to_bits(), 0.0f32.to_bits());
}

#[test]
fn ms_adpcm_rejects_empty_coefficients_and_out_of_range_predictor() {
    let block = [0u8; 7];
    assert!(matches!(
        decode_ms_adpcm_with_coefficients_to_f32(&block, 1, 7, &[]),
        Err(AudioCodecError::InvalidCoefficientTable)
    ));
    let bad_pred = [3u8, 16, 0, 0, 0, 0, 0];
    assert!(matches!(
        decode_ms_adpcm_with_coefficients_to_f32(&bad_pred, 1, 7, &[(256, 0), (512, -256)]),
        Err(AudioCodecError::InvalidPredictorIndex { predictor_index: 3 })
    ));
}
