// SPDX-License-Identifier: MIT

use std::f32::consts::TAU;
use std::num::NonZeroU64;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use opus_pure::{Application, MAX_PACKET_BYTES, OpusEncoder};
use uvr_actor::ConsistentCell;
use uvr_runtime_core::{
    ApiModule, CarrierHost, CarrierHostConsumer, CarrierVmError, EventLane, SymbolKey,
    VaReserveMode,
};

use crate::chad::{CHAD_DLL_NAME, ChadModule};
use crate::error::{HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::tests::ptr_u64;
use crate::xapu::XApuModule;
use crate::xapu_abi::{
    XAPU_ACTIVATE_WIRE_SIZE, XAPU_CMD_ACTIVATE, XAPU_CMD_DEACTIVATE, XAPU_CMD_NOTIFY,
    XAPU_CMD_OPT_FLUSH, XAPU_CMD_OPT_SIGNAL, XAPU_CMD_PROCESS, XAPU_CONN_OPT_DEINTERLEAVED_OUTPUT,
    XAPU_CONN_OPT_RESULT_EVENT, XAPU_E_BAD_PACKET, XAPU_PROCESS_DECODE_CONVERT_OPUS,
    XAPU_PROCESS_DECODE_OPUS, XAPU_PROCESS_WIRE_SIZE, XAPU_RESULT_WIRE_SIZE,
    XAPU_STATE_MORE_OUTPUT_AVAILABLE, XAPU_STATE_OUTPUT_READY, XApuCommandId, XApuConnectOutput,
};

struct MockEventHost {
    next_id: AtomicU64,
    signaled: ConsistentCell<Vec<u64>>,
    closed: ConsistentCell<Vec<u64>>,
}

impl MockEventHost {
    fn new() -> Self {
        Self {
            next_id: AtomicU64::new(0x100),
            signaled: ConsistentCell::new(Vec::new()),
            closed: ConsistentCell::new(Vec::new()),
        }
    }
}

impl CarrierHost for MockEventHost {
    fn reserve_va(&self, _: u64, _: usize, _: VaReserveMode) -> Result<u64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn release_va(&self, _: u64, _: usize) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn signal_event(&self, _: EventLane, event_handle: NonZeroU64) -> Result<(), CarrierVmError> {
        self.signaled.modify(|list| {
            let mut next = list.clone();
            next.push(event_handle.get());
            (next, ())
        });
        Ok(())
    }

    fn create_event(&self, _: bool, _: bool) -> Result<NonZeroU64, CarrierVmError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        NonZeroU64::new(id).ok_or(CarrierVmError::InvalidAddress)
    }

    fn duplicate_handle(&self, _: NonZeroU64) -> Result<NonZeroU64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn close_handle(&self, _: EventLane, handle: NonZeroU64) -> Result<(), CarrierVmError> {
        self.closed.modify(|list| {
            let mut next = list.clone();
            next.push(handle.get());
            (next, ())
        });
        Ok(())
    }
}

fn encode_opus_sine_packets() -> Vec<Vec<u8>> {
    let mut encoder = match OpusEncoder::new(48_000, 2, Application::Audio) {
        Ok(enc) => enc,
        Err(err) => panic!("opus encoder init failed: {err}"),
    };
    let frame_size = 960usize;
    let mut packets = Vec::new();
    for block_idx in 0..3u16 {
        let mut pcm = Vec::with_capacity(frame_size * 2);
        for i in 0..frame_size {
            let idx = u32::from(block_idx) * 960 + u32::try_from(i).unwrap_or(0);
            let t = f32::from(u16::try_from(idx % 48_000).unwrap_or(0)) / 48_000.0;
            let sample = 0.6 * (TAU * 440.0 * t).sin();
            pcm.push(sample);
            pcm.push(sample * 0.5);
        }
        let mut pkt = vec![0u8; MAX_PACKET_BYTES];
        let n = match encoder.encode(&pcm, frame_size, &mut pkt) {
            Ok(len) => len,
            Err(err) => panic!("opus encode failed: {err}"),
        };
        pkt.truncate(n);
        packets.push(pkt);
    }
    packets
}

fn connect_xapu(xapu: &XApuModule, process: u32, chunk: u32, conn_opts: u32) -> (u64, u64, u64) {
    let mut conn_in = [0u8; 24];
    conn_in[0..4].copy_from_slice(&process.to_le_bytes());
    conn_in[4..8].copy_from_slice(&2u32.to_le_bytes());
    conn_in[8..12].copy_from_slice(&4u32.to_le_bytes());
    conn_in[12..16].copy_from_slice(&65_536u32.to_le_bytes());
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

    let mut act = [0u8; XAPU_ACTIVATE_WIRE_SIZE];
    let act_id = XApuCommandId {
        kind: XAPU_CMD_ACTIVATE,
        stream: 0,
        sequence: 1,
        options: 0,
        context: 10,
    };
    act[0..24].copy_from_slice(&act_id.to_le_bytes());
    act[24..28].copy_from_slice(&2u32.to_le_bytes());
    act[40..44].copy_from_slice(&1.0f32.to_le_bytes());
    let mut total_cmds: u32 = 0;
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuEnqueueCommand")),
            &[handle, ptr_u64(act.as_ptr()), ptr_u64(&raw mut total_cmds)],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(total_cmds, 1);
    let mut act_res = [0u8; XAPU_RESULT_WIRE_SIZE];
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuDequeueResult")),
            &[handle, ptr_u64(act_res.as_mut_ptr())],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(&act_res[44..48], &0u32.to_le_bytes());
    (handle, conn_out.memory, conn_out.result_event)
}

fn assert_rejects_out_of_region_input(xapu: &XApuModule, handle: u64, mem_base: u64, pkt: &[u8]) {
    let bad_proc_out = mem_base + 4096;
    let mut bad_cmd = [0u8; XAPU_PROCESS_WIRE_SIZE];
    bad_cmd[0..24].copy_from_slice(
        &XApuCommandId {
            kind: XAPU_CMD_PROCESS,
            stream: 0,
            sequence: 2,
            options: 0,
            context: 1,
        }
        .to_le_bytes(),
    );
    bad_cmd[40..44].copy_from_slice(&16u32.to_le_bytes());
    bad_cmd[44..52].copy_from_slice(&ptr_u64(pkt.as_ptr()).to_le_bytes());
    bad_cmd[52..56].copy_from_slice(&4096u32.to_le_bytes());
    bad_cmd[56..64].copy_from_slice(&bad_proc_out.to_le_bytes());
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuEnqueueCommand")),
            &[handle, ptr_u64(bad_cmd.as_ptr()), 0],
        )
        .return_value,
        HRESULT_S_OK
    );
    let mut bad_res = [0u8; XAPU_RESULT_WIRE_SIZE];
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuDequeueResult")),
            &[handle, ptr_u64(bad_res.as_mut_ptr())],
        )
        .return_value,
        HRESULT_S_OK
    );
    let bad_err = u32::from_le_bytes([bad_res[44], bad_res[45], bad_res[46], bad_res[47]]);
    assert_eq!(bad_err, u32::try_from(XAPU_E_BAD_PACKET).unwrap_or(0));
}

fn process_opus_packets_in_region(
    xapu: &XApuModule,
    handle: u64,
    mem_base: u64,
    packets: &[Vec<u8>],
) -> (f32, f32) {
    let in_va = mem_base;
    let out_va = mem_base + 8192;
    let out_bytes_len = 480 * 2 * 4usize;
    let mut peak_l = 0.0f32;
    let mut peak_r = 0.0f32;
    for (idx, pkt) in packets.iter().enumerate() {
        let in_addr = usize::try_from(in_va).unwrap_or(0);
        // SAFETY: `in_va` is inside the 64 KiB `XApuConnect` memory region.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                ptr::with_exposed_provenance_mut::<u8>(in_addr),
                pkt.len(),
            )
        };
        dst.copy_from_slice(pkt);

        let mut proc_cmd = [0u8; XAPU_PROCESS_WIRE_SIZE];
        let proc_id = XApuCommandId {
            kind: XAPU_CMD_PROCESS,
            stream: 0,
            sequence: u32::try_from(idx + 3).unwrap_or(3),
            options: XAPU_CMD_OPT_SIGNAL | XAPU_CMD_OPT_FLUSH,
            context: 20,
        };
        proc_cmd[0..24].copy_from_slice(&proc_id.to_le_bytes());
        proc_cmd[28..32].copy_from_slice(&1.0f32.to_le_bytes());
        proc_cmd[40..44].copy_from_slice(&u32::try_from(pkt.len()).unwrap_or(0).to_le_bytes());
        proc_cmd[44..52].copy_from_slice(&in_va.to_le_bytes());
        proc_cmd[52..56].copy_from_slice(&u32::try_from(out_bytes_len).unwrap_or(0).to_le_bytes());
        proc_cmd[56..64].copy_from_slice(&out_va.to_le_bytes());
        assert_eq!(
            xapu.invoke(
                &SymbolKey::Name(String::from("XApuEnqueueCommand")),
                &[handle, ptr_u64(proc_cmd.as_ptr()), 0],
            )
            .return_value,
            HRESULT_S_OK
        );
        let mut proc_res = [0u8; XAPU_RESULT_WIRE_SIZE];
        assert_eq!(
            xapu.invoke(
                &SymbolKey::Name(String::from("XApuDequeueResult")),
                &[handle, ptr_u64(proc_res.as_mut_ptr())],
            )
            .return_value,
            HRESULT_S_OK
        );
        let state = u32::from_le_bytes([proc_res[24], proc_res[25], proc_res[26], proc_res[27]]);
        let frames = u32::from_le_bytes([proc_res[48], proc_res[49], proc_res[50], proc_res[51]]);
        assert_eq!(frames, 480);
        assert_ne!(state & XAPU_STATE_OUTPUT_READY, 0);
        assert_ne!(state & XAPU_STATE_MORE_OUTPUT_AVAILABLE, 0);

        let out_addr = usize::try_from(out_va).unwrap_or(0);
        // SAFETY: `out_va` spans `out_bytes_len` bytes inside the `XApuConnect` region.
        let out_raw = unsafe {
            std::slice::from_raw_parts(ptr::with_exposed_provenance::<u8>(out_addr), out_bytes_len)
        };
        let half = 480 * 4;
        for &c in out_raw[..half].as_chunks::<4>().0 {
            peak_l = peak_l.max(f32::from_le_bytes(c).abs());
        }
        for &c in out_raw[half..].as_chunks::<4>().0 {
            peak_r = peak_r.max(f32::from_le_bytes(c).abs());
        }
    }
    (peak_l, peak_r)
}

#[test]
fn xapu_decodes_opus_in_connection_memory_signals_event_and_layouts_deinterleaved() {
    let xapu = XApuModule::new();
    let host = Arc::new(MockEventHost::new());
    xapu.attach_carrier_host(Arc::clone(&host) as Arc<dyn CarrierHost>);
    let packets = encode_opus_sine_packets();

    let (handle, mem_base, event_handle) = connect_xapu(
        &xapu,
        XAPU_PROCESS_DECODE_CONVERT_OPUS,
        480,
        XAPU_CONN_OPT_DEINTERLEAVED_OUTPUT | XAPU_CONN_OPT_RESULT_EVENT,
    );
    assert_ne!(event_handle, 0);
    assert_rejects_out_of_region_input(&xapu, handle, mem_base, &packets[0]);
    let (peak_l, peak_r) = process_opus_packets_in_region(&xapu, handle, mem_base, &packets);
    assert!(peak_l > 0.1 && peak_r > 0.05 && peak_l > peak_r);

    let notify = XApuCommandId {
        kind: XAPU_CMD_NOTIFY,
        stream: 0,
        sequence: 90,
        options: 0,
        context: 0,
    }
    .to_le_bytes();
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuEnqueueCommand")),
            &[handle, ptr_u64(notify.as_ptr()), 0],
        )
        .return_value,
        HRESULT_S_OK
    );
    let mut dequeued_total: u32 = 0;
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuGetResultCount")),
            &[handle, ptr_u64(&raw mut dequeued_total)],
        )
        .return_value,
        1
    );
    assert_eq!(dequeued_total, 5);

    let deact = XApuCommandId {
        kind: XAPU_CMD_DEACTIVATE,
        stream: 0,
        sequence: 99,
        options: 0,
        context: 0,
    }
    .to_le_bytes();
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuEnqueueCommand")),
            &[handle, ptr_u64(deact.as_ptr()), 0],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xapu.invoke(&SymbolKey::Name(String::from("XApuDisconnect")), &[handle])
            .return_value,
        HRESULT_S_OK
    );
    let signaled = host.signaled.read().len();
    let closed = host.closed.read().to_vec();
    assert!(signaled >= 4);
    assert_eq!(closed, vec![event_handle]);

    let (dec_handle, _, _) = connect_xapu(&xapu, XAPU_PROCESS_DECODE_OPUS, 0, 0);
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuDisconnect")),
            &[dec_handle]
        )
        .return_value,
        HRESULT_S_OK
    );

    let no_host_xapu = XApuModule::new();
    let mut conn_in = [0u8; 24];
    conn_in[0..4].copy_from_slice(&XAPU_PROCESS_DECODE_OPUS.to_le_bytes());
    conn_in[4..8].copy_from_slice(&1u32.to_le_bytes());
    conn_in[8..12].copy_from_slice(&2u32.to_le_bytes());
    conn_in[12..16].copy_from_slice(&65_536u32.to_le_bytes());
    conn_in[20..24].copy_from_slice(&XAPU_CONN_OPT_RESULT_EVENT.to_le_bytes());
    let mut conn_out = XApuConnectOutput::default();
    let mut failed_handle: u64 = 0;
    assert_eq!(
        no_host_xapu
            .invoke(
                &SymbolKey::Name(String::from("XApuConnect")),
                &[
                    ptr_u64(conn_in.as_ptr()),
                    ptr_u64(&raw mut conn_out),
                    ptr_u64(&raw mut failed_handle),
                ],
            )
            .return_value,
        HRESULT_E_FAIL
    );
    assert_eq!(failed_handle, 0);
}

#[test]
fn chad_xdsp_stream_lifecycle_updates_status_and_tickets() {
    let chad = ChadModule::new();
    assert_eq!(chad.dll_name(), CHAD_DLL_NAME);

    let mut session: u64 = 0;
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspConnectWithMaximumStreamLimit")),
            &[0, 0, 0, 0, 1, ptr_u64(&raw mut session)],
        )
        .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspConnectWithMaximumStreamLimit")),
            &[0x1000, 0x60000, 30, 128, 1, ptr_u64(&raw mut session)],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_ne!(session, 0);

    let desc = [0u8; 32];
    let mut status_va: u64 = 0;
    let mut stream: u64 = 0;
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspActivate")),
            &[
                session,
                ptr_u64(desc.as_ptr()),
                ptr_u64(&raw mut status_va),
                ptr_u64(&raw mut stream),
            ],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_ne!(status_va, 0);
    assert_ne!(stream, 0);

    let mut cmd = [0u8; 16];
    let mut ticket: u32 = 0;
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspSubmitCommand")),
            &[stream, ptr_u64(cmd.as_mut_ptr()), ptr_u64(&raw mut ticket)],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(ticket, 1);
    let status_addr = usize::try_from(status_va).unwrap_or(0);
    let status_ptr = ptr::with_exposed_provenance::<u32>(status_addr);
    // SAFETY: `status_va` is a valid page-aligned status region returned by `XDspActivate`.
    assert_eq!(unsafe { ptr::read(status_ptr) }, 1);

    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspSubmitCommand")),
            &[stream, ptr_u64(cmd.as_mut_ptr()), ptr_u64(&raw mut ticket)],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(ticket, 2);
    // SAFETY: `status_va` remains valid until `XDspDeactivate`.
    assert_eq!(unsafe { ptr::read(status_ptr) }, 2);

    assert_eq!(
        chad.invoke(&SymbolKey::Name(String::from("XDspDeactivate")), &[stream])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        chad.invoke(
            &SymbolKey::Name(String::from("XDspSubmitCommand")),
            &[stream, ptr_u64(cmd.as_mut_ptr()), ptr_u64(&raw mut ticket)],
        )
        .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        chad.invoke(&SymbolKey::Name(String::from("XDspDisconnect")), &[session])
            .return_value,
        HRESULT_S_OK
    );
}
