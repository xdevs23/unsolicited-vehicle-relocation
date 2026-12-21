// SPDX-License-Identifier: MIT

use std::ptr;

use uvr_runtime_core::{ApiModule, SymbolKey};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::tests::{guest_addr_usize, ptr_u64};
use crate::xapu::XApuModule;
use crate::xapu_abi::{
    XAPU_ACTIVATE_WIRE_SIZE, XAPU_CMD_ACTIVATE, XAPU_CMD_OPT_FLUSH, XAPU_CMD_PROCESS,
    XAPU_CMD_RESET, XAPU_CONN_OPT_DEINTERLEAVED_INPUT, XAPU_CONN_OPT_DEINTERLEAVED_OUTPUT,
    XAPU_E_BAD_PACKET, XAPU_PROCESS_CONVERT_PCM, XAPU_PROCESS_WIRE_SIZE, XAPU_RESULT_WIRE_SIZE,
    XAPU_STATE_MORE_OUTPUT_AVAILABLE, XAPU_STATE_NEED_MORE_INPUT, XAPU_STATE_OUTPUT_READY,
    XApuCommandId, XApuConnectOutput,
};

const XAPU_MEM_BYTES: usize = 65_536;

struct ProcessOutcome {
    state: u32,
    state_data: u64,
    error: u32,
    frames: u32,
    output_length: u32,
    pitch: f32,
}

#[derive(Default)]
struct ProcessArgs {
    stream: u32,
    seq: u32,
    options: u32,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input_ptr: u64,
    output_length: u32,
    output_ptr: u64,
}

fn open_pcm_xapu(chunk: u32, conn_opts: u32) -> (XApuModule, u64, u64) {
    let xapu = XApuModule::new();
    let mut conn_in = [0u8; 24];
    conn_in[0..4].copy_from_slice(&XAPU_PROCESS_CONVERT_PCM.to_le_bytes());
    conn_in[4..8].copy_from_slice(&2u32.to_le_bytes());
    conn_in[8..12].copy_from_slice(&8u32.to_le_bytes());
    conn_in[12..16].copy_from_slice(&u32::try_from(XAPU_MEM_BYTES).unwrap_or(0).to_le_bytes());
    conn_in[16..20].copy_from_slice(&chunk.to_le_bytes());
    conn_in[20..24].copy_from_slice(&conn_opts.to_le_bytes());
    let mut conn_out = XApuConnectOutput::default();
    let mut handle: u64 = 0;
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuConnect")),
            &[
                ptr_u64(conn_in.as_ptr()),
                ptr_u64(&raw mut conn_out),
                ptr_u64(&raw mut handle),
            ],
        )
        .return_value,
        HRESULT_S_OK
    );
    (xapu, handle, conn_out.memory)
}

fn activate_stream(xapu: &XApuModule, handle: u64, stream: u32, channels: u32, start_pitch: f32) {
    let mut act = [0u8; XAPU_ACTIVATE_WIRE_SIZE];
    let id = XApuCommandId {
        kind: XAPU_CMD_ACTIVATE,
        stream,
        sequence: 1,
        options: 0,
        context: 0,
    };
    act[0..24].copy_from_slice(&id.to_le_bytes());
    act[24..28].copy_from_slice(&channels.to_le_bytes());
    act[40..44].copy_from_slice(&start_pitch.to_le_bytes());
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuEnqueueCommand")),
            &[handle, ptr_u64(act.as_ptr()), 0],
        )
        .return_value,
        HRESULT_S_OK
    );
    let mut res = [0u8; XAPU_RESULT_WIRE_SIZE];
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuDequeueResult")),
            &[handle, ptr_u64(res.as_mut_ptr())],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(&res[44..48], &0u32.to_le_bytes());
}

fn run_process(xapu: &XApuModule, handle: u64, args: &ProcessArgs) -> ProcessOutcome {
    let mut cmd = [0u8; XAPU_PROCESS_WIRE_SIZE];
    let id = XApuCommandId {
        kind: XAPU_CMD_PROCESS,
        stream: args.stream,
        sequence: args.seq,
        options: args.options,
        context: 0,
    };
    cmd[0..24].copy_from_slice(&id.to_le_bytes());
    cmd[24..28].copy_from_slice(&args.pitch_ramp.to_le_bytes());
    cmd[28..32].copy_from_slice(&args.target_pitch.to_le_bytes());
    cmd[32..36].copy_from_slice(&args.first_frame.to_le_bytes());
    cmd[36..40].copy_from_slice(&args.frame_count.to_le_bytes());
    cmd[40..44].copy_from_slice(&args.input_length.to_le_bytes());
    cmd[44..52].copy_from_slice(&args.input_ptr.to_le_bytes());
    cmd[52..56].copy_from_slice(&args.output_length.to_le_bytes());
    cmd[56..64].copy_from_slice(&args.output_ptr.to_le_bytes());
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuEnqueueCommand")),
            &[handle, ptr_u64(cmd.as_ptr()), 0],
        )
        .return_value,
        HRESULT_S_OK
    );
    let mut res = [0u8; XAPU_RESULT_WIRE_SIZE];
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuDequeueResult")),
            &[handle, ptr_u64(res.as_mut_ptr())],
        )
        .return_value,
        HRESULT_S_OK
    );
    ProcessOutcome {
        state: u32::from_le_bytes([res[24], res[25], res[26], res[27]]),
        state_data: u64::from_le_bytes([
            res[28], res[29], res[30], res[31], res[32], res[33], res[34], res[35],
        ]),
        error: u32::from_le_bytes([res[44], res[45], res[46], res[47]]),
        frames: u32::from_le_bytes([res[48], res[49], res[50], res[51]]),
        output_length: u32::from_le_bytes([res[52], res[53], res[54], res[55]]),
        pitch: f32::from_le_bytes([res[64], res[65], res[66], res[67]]),
    }
}

fn write_f32_into(dst: &mut [u8], samples: &[f32]) {
    assert!(dst.len() >= samples.len() * 4);
    for (idx, &sample) in samples.iter().enumerate() {
        dst[idx * 4..(idx + 1) * 4].copy_from_slice(&sample.to_le_bytes());
    }
}

fn read_f32_from(src: &[u8], count: usize) -> Vec<f32> {
    assert!(src.len() >= count * 4);
    src[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect()
}

#[test]
fn xapu_deinterleaved_pcm_slices_flushes_tail_and_preserves_partial_output() {
    let (xapu, handle, mem_base) = open_pcm_xapu(
        256,
        XAPU_CONN_OPT_DEINTERLEAVED_INPUT | XAPU_CONN_OPT_DEINTERLEAVED_OUTPUT,
    );
    activate_stream(&xapu, handle, 0, 2, 1.0);
    let mem_addr = guest_addr_usize(mem_base);
    // SAFETY: `mem_base` is a live writable `XAPU_MEM_BYTES` allocation owned by this connection.
    let mem = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u8>(mem_addr),
            XAPU_MEM_BYTES,
        )
    };

    let input_frames = 350usize;
    let mut planar = vec![0.0f32; input_frames * 2];
    for f in 0..input_frames {
        planar[f] = 0.25;
        planar[input_frames + f] = -0.5;
    }
    let in_va = mem_base;
    let out_va = mem_base + 16_384;
    let in_len = u32::try_from(planar.len() * 4).unwrap_or(0);
    let out_len = u32::try_from(256 * 2 * 4).unwrap_or(0);
    write_f32_into(&mut mem[..], &planar);

    let bad_out = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            seq: 2,
            target_pitch: 1.0,
            input_length: in_len,
            input_ptr: in_va,
            output_length: out_len,
            output_ptr: 0xDEAD_BEEF_0000,
            ..ProcessArgs::default()
        },
    );
    assert_eq!(
        bad_out.error,
        u32::try_from(HRESULT_E_INVALIDARG).unwrap_or(0)
    );

    let first = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            seq: 3,
            options: XAPU_CMD_OPT_FLUSH,
            target_pitch: 1.0,
            first_frame: 50,
            frame_count: 300,
            input_length: in_len,
            input_ptr: in_va,
            output_length: u32::try_from(100 * 2 * 4).unwrap_or(0),
            output_ptr: out_va,
            ..ProcessArgs::default()
        },
    );
    assert_eq!(first.error, 0);
    assert_eq!(first.frames, 100);
    assert_eq!(
        first.state,
        XAPU_STATE_OUTPUT_READY | XAPU_STATE_MORE_OUTPUT_AVAILABLE
    );
    assert_eq!(first.state_data, 200);

    let flush_tail = ProcessArgs {
        seq: 4,
        options: XAPU_CMD_OPT_FLUSH,
        target_pitch: 1.0,
        output_length: out_len,
        output_ptr: out_va,
        ..ProcessArgs::default()
    };
    let second = run_process(&xapu, handle, &flush_tail);
    assert_eq!(second.error, 0);
    assert_eq!(second.frames, 200);
    assert_eq!(second.output_length, out_len);
    assert_eq!(
        second.state,
        XAPU_STATE_OUTPUT_READY | XAPU_STATE_NEED_MORE_INPUT
    );
    assert_eq!(second.state_data, 0);

    let out_samples = read_f32_from(&mem[16_384..], 512);
    assert!((out_samples[0] - 0.25).abs() < 1e-5);
    assert!((out_samples[199] - 0.25).abs() < 1e-5);
    assert!((out_samples[256] + 0.5).abs() < 1e-5);
    assert!((out_samples[256 + 199] + 0.5).abs() < 1e-5);

    let empty = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            seq: 5,
            ..flush_tail
        },
    );
    assert_eq!(empty.frames, 0);
    assert_eq!(empty.state, XAPU_STATE_NEED_MORE_INPUT);
    assert_eq!(
        xapu.invoke(&SymbolKey::Name(String::from("XApuDisconnect")), &[handle])
            .return_value,
        HRESULT_S_OK
    );
}

fn reset_stream(xapu: &XApuModule, handle: u64, stream: u32, seq: u32) {
    let reset_cmd = XApuCommandId {
        kind: XAPU_CMD_RESET,
        stream,
        sequence: seq,
        options: 0,
        context: 0,
    }
    .to_le_bytes();
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuEnqueueCommand")),
            &[handle, ptr_u64(reset_cmd.as_ptr()), 0],
        )
        .return_value,
        HRESULT_S_OK
    );
    let mut res = [0u8; XAPU_RESULT_WIRE_SIZE];
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuDequeueResult")),
            &[handle, ptr_u64(res.as_mut_ptr())],
        )
        .return_value,
        HRESULT_S_OK
    );
}

#[test]
fn xapu_pitch_ramp_multi_stream_isolation_and_reset() {
    let (xapu, handle, mem_base) = open_pcm_xapu(256, 0);
    activate_stream(&xapu, handle, 0, 1, 1.0);
    activate_stream(&xapu, handle, 1, 1, 2.0);
    let mem_addr = guest_addr_usize(mem_base);
    // SAFETY: `mem_base` is a live writable `XAPU_MEM_BYTES` allocation owned by this connection.
    let mem = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u8>(mem_addr),
            XAPU_MEM_BYTES,
        )
    };

    let in0 = vec![0.4f32; 600];
    let in1 = vec![-0.7f32; 600];
    let (in0_va, in1_va, out_va) = (mem_base, mem_base + 4096, mem_base + 16_384);
    let in_len = u32::try_from(in0.len() * 4).unwrap_or(0);
    let out_len = u32::try_from(256 * 4).unwrap_or(0);
    write_f32_into(&mut mem[..], &in0);
    write_f32_into(&mut mem[4096..], &in1);

    let s0 = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            seq: 2,
            pitch_ramp: 0.002,
            target_pitch: 2.0,
            input_length: in_len,
            input_ptr: in0_va,
            output_length: out_len,
            output_ptr: out_va,
            ..ProcessArgs::default()
        },
    );
    assert_eq!(s0.error, 0);
    assert_eq!(s0.frames, 256);
    assert!(s0.pitch > 1.4 && s0.pitch < 1.7);

    let s1 = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            stream: 1,
            seq: 3,
            target_pitch: 2.0,
            input_length: in_len,
            input_ptr: in1_va,
            output_length: out_len,
            output_ptr: out_va,
            ..ProcessArgs::default()
        },
    );
    assert_eq!(s1.error, 0);
    assert_eq!(s1.frames, 256);
    assert!((s1.pitch - 2.0).abs() < 1e-4);
    assert!((read_f32_from(&mem[16_384..], 1)[0] + 0.7).abs() < 1e-5);

    reset_stream(&xapu, handle, 0, 4);
    let after_reset = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            seq: 5,
            options: XAPU_CMD_OPT_FLUSH,
            target_pitch: 1.0,
            output_length: out_len,
            output_ptr: out_va,
            ..ProcessArgs::default()
        },
    );
    assert_eq!(after_reset.frames, 0);
    assert_eq!(after_reset.state, XAPU_STATE_NEED_MORE_INPUT);

    let s1_after_s0_reset = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            stream: 1,
            seq: 6,
            options: XAPU_CMD_OPT_FLUSH,
            target_pitch: 2.0,
            output_length: out_len,
            output_ptr: out_va,
            ..ProcessArgs::default()
        },
    );
    assert_eq!(s1_after_s0_reset.error, 0);
    assert!(s1_after_s0_reset.frames > 0);
    assert!((read_f32_from(&mem[16_384..], 1)[0] + 0.7).abs() < 1e-5);
    assert_eq!(
        xapu.invoke(&SymbolKey::Name(String::from("XApuDisconnect")), &[handle])
            .return_value,
        HRESULT_S_OK
    );
}

#[test]
fn xapu_rejects_malformed_input_sizes_and_short_output_stops_more_available() {
    let (xapu, handle, mem_base) = open_pcm_xapu(256, 0);
    activate_stream(&xapu, handle, 0, 2, 1.0);
    let mem_addr = guest_addr_usize(mem_base);
    // SAFETY: `mem_base` is a live writable `XAPU_MEM_BYTES` allocation owned by this connection.
    let mem = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u8>(mem_addr),
            XAPU_MEM_BYTES,
        )
    };
    let samples = vec![0.25f32; 100 * 2];
    let in_len = u32::try_from(samples.len() * 4).unwrap_or(0);
    let out_len = u32::try_from(100 * 2 * 4).unwrap_or(0);
    let out_va = mem_base + 16_384;
    let bad_packet = u32::try_from(XAPU_E_BAD_PACKET).unwrap_or(0);
    write_f32_into(&mut mem[..], &samples);

    let bad_cases = [(2, 0, 0, 12), (3, 101, 0, in_len), (4, 60, 50, in_len)];
    for (seq, first_frame, frame_count, input_length) in bad_cases {
        let res = run_process(
            &xapu,
            handle,
            &ProcessArgs {
                seq,
                target_pitch: 1.0,
                first_frame,
                frame_count,
                input_length,
                input_ptr: mem_base,
                output_length: out_len,
                output_ptr: out_va,
                ..ProcessArgs::default()
            },
        );
        assert_eq!(res.error, bad_packet);
    }

    let short = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            seq: 5,
            target_pitch: 1.0,
            input_length: in_len,
            input_ptr: mem_base,
            output_length: out_len,
            output_ptr: out_va,
            ..ProcessArgs::default()
        },
    );
    assert_eq!(short.error, 0);
    assert_eq!(short.frames, 100);
    assert_eq!(
        short.state,
        XAPU_STATE_OUTPUT_READY | XAPU_STATE_NEED_MORE_INPUT
    );

    let half_in = vec![0.25f32; 50 * 2];
    write_f32_into(&mut mem[..], &half_in);
    let insufficient = run_process(
        &xapu,
        handle,
        &ProcessArgs {
            seq: 6,
            target_pitch: 1.0,
            input_length: u32::try_from(half_in.len() * 4).unwrap_or(0),
            input_ptr: mem_base,
            output_length: out_len,
            output_ptr: out_va,
            ..ProcessArgs::default()
        },
    );
    assert_eq!(insufficient.error, 0);
    assert_eq!(insufficient.frames, 0);
    assert_eq!(insufficient.state, XAPU_STATE_NEED_MORE_INPUT);
    assert_eq!(
        xapu.invoke(&SymbolKey::Name(String::from("XApuDisconnect")), &[handle])
            .return_value,
        HRESULT_S_OK
    );
}
