// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::num::NonZeroU64;
use std::ptr;
use std::thread;

use uvr_bridge_abi::{
    BridgeOp, BridgeStatus, COM_INVOKE_FLAG_COM_ALLOC_DONE, COM_INVOKE_FLAG_HOST_ALLOC_DONE,
    COM_OUT_FLAG_CALLBACK_COM_ALLOC, COM_OUT_FLAG_ENSURE_EVENT_WORKER, CONSOLE_SHIM_MANIFEST,
    ComInterfaceId, ComInvokeArgs, EVENT_SIGNAL_ACTION_CLOSE, EVENT_SIGNAL_ACTION_EXIT,
    EVENT_SIGNAL_ACTION_SET, EventSignalArgs, MAX_CALLBACK_ARGS, MAX_INVOKE_ARGS,
};
use uvr_runtime_core::{CarrierHost, CarrierVmError, EventLane};

use crate::event_worker::WineThreadGuard;
use crate::state::current_runtime;
use crate::tests::{addr_u64, invoke_by_dll_index, lock_runtime_tests};
use crate::uvr_runtime_dispatch;

fn dispatch_com(packet: &mut ComInvokeArgs) -> i32 {
    // SAFETY: `packet` is a valid aligned `ComInvokeArgs` for this synchronous call.
    unsafe {
        uvr_runtime_dispatch(
            BridgeOp::ComInvoke.as_u32(),
            (&raw mut *packet).cast::<c_void>(),
        )
    }
}

fn dispatch_wait_event(packet: &mut EventSignalArgs) -> i32 {
    // SAFETY: `packet` is a valid aligned `EventSignalArgs` for this synchronous call.
    unsafe {
        uvr_runtime_dispatch(
            BridgeOp::WaitEventSignal.as_u32(),
            (&raw mut *packet).cast::<c_void>(),
        )
    }
}

fn make_com_pkt(iface: ComInterfaceId, slot: u16, handle: u64, params: &[u64]) -> ComInvokeArgs {
    let mut args = [0u64; MAX_INVOKE_ARGS];
    for (dst, &src) in args.iter_mut().zip(params.iter()) {
        *dst = src;
    }
    let arg_count = match u16::try_from(params.len()) {
        Ok(n) => n,
        Err(err) => panic!("arg_count overflow: {err}"),
    };
    ComInvokeArgs {
        iface_id: iface.as_u32(),
        slot,
        arg_count,
        handle,
        args,
        return_value: 0,
        out_com_iface_id: 0,
        out_com_arg_index: 0,
        out_com_flags: 0,
        out_com_handle: 0,
        status: 0,
        flags: 0,
        callback_size: 0,
        callback_attributes: 0,
        callback_result: 0,
        callback_fn: 0,
        callback_args: [0; MAX_CALLBACK_ARGS],
    }
}

fn create_wasapi_device_and_client() -> (u64, u64) {
    let Some(mmdev_idx) = CONSOLE_SHIM_MANIFEST
        .iter()
        .position(|spec| spec.dll_name.eq_ignore_ascii_case("mmdevapi.dll"))
    else {
        panic!("mmdevapi.dll missing from manifest");
    };
    let dll_index = match u16::try_from(mmdev_idx) {
        Ok(idx) => idx,
        Err(err) => panic!("manifest index overflow: {err}"),
    };
    let clsid_mmdev: [u8; 16] = [
        0x95, 0x03, 0xDE, 0xBC, 0x2F, 0xE5, 0x7C, 0x46, 0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69,
        0x2E,
    ];
    let iid_cf: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x46,
    ];
    let iid_enum: [u8; 16] = [
        0xD2, 0x64, 0x56, 0xA9, 0x14, 0x96, 0x35, 0x4F, 0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17,
        0xE6,
    ];
    let iid_client: [u8; 16] = [
        0x4C, 0xAD, 0xB9, 0x1C, 0xFA, 0xDB, 0x32, 0x4C, 0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03,
        0xB2,
    ];
    let mut out_cf: u64 = 0;
    let (st, cf_pkt) = invoke_by_dll_index(
        dll_index,
        "DllGetClassObject",
        &[
            addr_u64(clsid_mmdev.as_ptr()),
            addr_u64(iid_cf.as_ptr()),
            addr_u64((&raw mut out_cf).cast::<u8>()),
        ],
    );
    assert_eq!(st, BridgeStatus::Success.code());
    assert_ne!(cf_pkt.out_com_handle, 0);
    assert_eq!(
        cf_pkt.out_com_flags & COM_OUT_FLAG_ENSURE_EVENT_WORKER,
        COM_OUT_FLAG_ENSURE_EVENT_WORKER
    );

    let mut out_enum: u64 = 0;
    let mut create_enum = make_com_pkt(
        ComInterfaceId::WasapiClassFactory,
        3,
        cf_pkt.out_com_handle,
        &[
            0,
            addr_u64(iid_enum.as_ptr()),
            addr_u64((&raw mut out_enum).cast::<u8>()),
        ],
    );
    assert_eq!(dispatch_com(&mut create_enum), BridgeStatus::Success.code());

    let mut out_dev: u64 = 0;
    let mut get_dev = make_com_pkt(
        ComInterfaceId::MMDeviceEnumerator,
        4,
        create_enum.out_com_handle,
        &[0, 0, addr_u64((&raw mut out_dev).cast::<u8>())],
    );
    assert_eq!(dispatch_com(&mut get_dev), BridgeStatus::Success.code());
    let dev_h = get_dev.out_com_handle;
    assert_ne!(dev_h, 0);

    let mut out_client: u64 = 0;
    let mut act_cl = make_com_pkt(
        ComInterfaceId::MMDevice,
        3,
        dev_h,
        &[
            addr_u64(iid_client.as_ptr()),
            0,
            0,
            addr_u64((&raw mut out_client).cast::<u8>()),
        ],
    );
    assert_eq!(dispatch_com(&mut act_cl), BridgeStatus::Success.code());
    (dev_h, act_cl.out_com_handle)
}

fn verify_com_alloc_round_trip(dev_h: u64, cl_h: u64) -> Vec<u8> {
    let mut id_ptr: u64 = 0;
    let mut get_id = make_com_pkt(
        ComInterfaceId::MMDevice,
        5,
        dev_h,
        &[addr_u64((&raw mut id_ptr).cast::<u8>())],
    );
    assert_eq!(dispatch_com(&mut get_id), BridgeStatus::Success.code());
    assert_eq!(get_id.out_com_flags, COM_OUT_FLAG_CALLBACK_COM_ALLOC);
    assert!(get_id.callback_size > 0);
    let alloc_len = match usize::try_from(get_id.callback_size) {
        Ok(n) => n,
        Err(err) => panic!("size overflow: {err}"),
    };
    let mut id_buf = vec![0u8; alloc_len];
    let id_buf_addr = addr_u64(id_buf.as_mut_ptr());
    get_id.flags = COM_INVOKE_FLAG_COM_ALLOC_DONE;
    get_id.callback_result = id_buf_addr;
    assert_eq!(dispatch_com(&mut get_id), BridgeStatus::Success.code());
    assert_eq!(get_id.return_value, 0);
    assert_eq!(id_ptr, id_buf_addr);
    let utf16_units: Vec<u16> = id_buf
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .take_while(|&u| u != 0)
        .collect();
    let id_text = match String::from_utf16(&utf16_units) {
        Ok(s) => s,
        Err(err) => panic!("invalid UTF-16 device id: {err}"),
    };
    assert!(id_text.starts_with("{0.0.0.00000000}.{"));

    let mut mix_ptr: u64 = 0;
    let mut get_mix = make_com_pkt(
        ComInterfaceId::AudioClient,
        8,
        cl_h,
        &[addr_u64((&raw mut mix_ptr).cast::<u8>())],
    );
    assert_eq!(dispatch_com(&mut get_mix), BridgeStatus::Success.code());
    assert_eq!(get_mix.out_com_flags, COM_OUT_FLAG_CALLBACK_COM_ALLOC);
    let mut mix_buf = vec![0u8; 40];
    let mix_buf_addr = addr_u64(mix_buf.as_mut_ptr());
    get_mix.flags = COM_INVOKE_FLAG_COM_ALLOC_DONE;
    get_mix.callback_result = mix_buf_addr;
    assert_eq!(dispatch_com(&mut get_mix), BridgeStatus::Success.code());
    assert_eq!(get_mix.return_value, 0);
    assert_eq!(mix_ptr, mix_buf_addr);

    let mut init_cl = make_com_pkt(
        ComInterfaceId::AudioClient,
        3,
        cl_h,
        &[0, 0x0004_0000, 200_000, 0, mix_ptr, 0],
    );
    assert_eq!(dispatch_com(&mut init_cl), BridgeStatus::Success.code());
    assert_eq!(init_cl.return_value, 0);

    let mut wrong_alloc = make_com_pkt(
        ComInterfaceId::AudioClient,
        8,
        cl_h,
        &[addr_u64((&raw mut mix_ptr).cast::<u8>())],
    );
    wrong_alloc.flags = COM_INVOKE_FLAG_HOST_ALLOC_DONE;
    wrong_alloc.callback_result = mix_buf_addr;
    assert_eq!(
        dispatch_com(&mut wrong_alloc),
        BridgeStatus::InvalidParameter.code()
    );
    mix_buf
}

#[test]
fn runtime_dispatch_round_trips_com_task_alloc_and_event_worker_signals() {
    let guard = lock_runtime_tests();
    let (dev_h, cl_h) = create_wasapi_device_and_client();
    let mix_buf = verify_com_alloc_round_trip(dev_h, cl_h);

    let Some(state) = current_runtime() else {
        panic!("expected live runtime");
    };
    let host = state.carrier_host.clone();
    let Some(ev_set) = NonZeroU64::new(0x5555) else {
        panic!("invalid handle");
    };
    let Some(ev_close) = NonZeroU64::new(0x6666) else {
        panic!("invalid handle");
    };
    let bg_host = host.clone();
    let bg = thread::spawn(move || {
        assert_eq!(
            bg_host.create_event(false, false),
            Err(CarrierVmError::NotOnCarrierThread)
        );
        assert_eq!(
            bg_host.duplicate_handle(ev_set),
            Err(CarrierVmError::NotOnCarrierThread)
        );
        assert_eq!(bg_host.signal_event(EventLane::General, ev_set), Ok(()));
    });
    assert!(bg.join().is_ok());
    {
        let wine_guard = WineThreadGuard::enter();
        assert_eq!(host.close_handle(EventLane::General, ev_close), Ok(()));
        drop(wine_guard);
    }

    let mut buf_size: u32 = 0;
    let mut query_size = make_com_pkt(
        ComInterfaceId::AudioClient,
        4,
        cl_h,
        &[addr_u64((&raw mut buf_size).cast::<u8>())],
    );
    assert_eq!(dispatch_com(&mut query_size), BridgeStatus::Success.code());
    assert_eq!(query_size.out_com_flags, COM_OUT_FLAG_ENSURE_EVENT_WORKER);

    let mut ev_pkt = EventSignalArgs {
        event_handle: 0,
        action: 0,
        status: 0,
    };
    assert_eq!(
        dispatch_wait_event(&mut ev_pkt),
        BridgeStatus::Success.code()
    );
    assert_eq!(
        (ev_pkt.action, ev_pkt.event_handle),
        (EVENT_SIGNAL_ACTION_SET, 0x5555)
    );
    assert_eq!(
        dispatch_wait_event(&mut ev_pkt),
        BridgeStatus::Success.code()
    );
    assert_eq!(
        (ev_pkt.action, ev_pkt.event_handle),
        (EVENT_SIGNAL_ACTION_CLOSE, 0x6666)
    );

    let mut set_ev = make_com_pkt(ComInterfaceId::AudioClient, 13, cl_h, &[0x4444]);
    assert_eq!(dispatch_com(&mut set_ev), BridgeStatus::Success.code());
    assert_eq!(set_ev.return_value, 0x8007_0057);
    let mut start_cl = make_com_pkt(ComInterfaceId::AudioClient, 10, cl_h, &[]);
    assert_eq!(dispatch_com(&mut start_cl), BridgeStatus::Success.code());
    assert_eq!(start_cl.return_value, 0x8889_0014);

    let worker = thread::spawn(|| {
        loop {
            let mut exit_pkt = EventSignalArgs {
                event_handle: 0,
                action: EVENT_SIGNAL_ACTION_SET,
                status: 0,
            };
            let rc = dispatch_wait_event(&mut exit_pkt);
            if rc != BridgeStatus::Success.code() || exit_pkt.action == EVENT_SIGNAL_ACTION_EXIT {
                return (rc, exit_pkt);
            }
        }
    });
    // SAFETY: `Shutdown` wakes the blocked event worker and clears runtime state.
    let shut_st = unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
    assert_eq!(shut_st, BridgeStatus::Success.code());
    let Ok((worker_rc, exit_pkt)) = worker.join() else {
        panic!("event worker thread panicked");
    };
    assert_eq!(worker_rc, BridgeStatus::Success.code());
    assert_eq!(
        (exit_pkt.action, exit_pkt.event_handle),
        (EVENT_SIGNAL_ACTION_EXIT, 0)
    );
    drop(mix_buf);
    drop(guard);
}
