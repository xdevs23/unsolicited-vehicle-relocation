// SPDX-License-Identifier: MIT

use std::sync::{Arc, OnceLock};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{read_aligned, write_aligned};
use uvr_runtime_core::{ComCallOutcome, MissingApiEvent, MissingApiKind, TelemetrySink};

use crate::abi::Guid;
use crate::com::{com_created, com_hresult};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_POINTER};

fn report_unknown_riid(telemetry: &OnceLock<Arc<dyn TelemetrySink>>, riid: Guid) {
    if let Some(sink) = telemetry.get()
        && sink.metrics_enabled()
    {
        let iid_str = riid.to_string();
        sink.record_missing_api(MissingApiEvent {
            module: "uvr-hle-xcrdapi",
            kind: MissingApiKind::QueryInterface,
            api_id: None,
            iid: Some(&iid_str),
            symbol: None,
        });
    }
}

pub(crate) fn read_accepted_iid(
    riid_ptr: u64,
    ppv_ptr: u64,
    accepted: &[Guid],
    telemetry: &OnceLock<Arc<dyn TelemetrySink>>,
) -> Result<Guid, u64> {
    if ppv_ptr == 0 {
        return Err(HRESULT_E_POINTER);
    }
    // SAFETY: Caller passes a `REFIID` pointer valid for the duration of the COM call.
    let Ok(riid) = (unsafe { read_aligned::<Guid>(riid_ptr) }) else {
        return Err(HRESULT_E_INVALIDARG);
    };
    if !accepted.contains(&riid) {
        report_unknown_riid(telemetry, riid);
        return Err(HRESULT_E_NOINTERFACE);
    }
    Ok(riid)
}

pub(crate) fn check_iid_and_ppv(
    riid_ptr: u64,
    ppv_ptr: u64,
    accepted: &[Guid],
    telemetry: &OnceLock<Arc<dyn TelemetrySink>>,
) -> Result<(), u64> {
    read_accepted_iid(riid_ptr, ppv_ptr, accepted, telemetry).map(|_| ())
}

pub(crate) fn handle_query_interface(
    iface: ComInterfaceId,
    handle: u64,
    args: &[u64],
    accepted: &[Guid],
    telemetry: &OnceLock<Arc<dyn TelemetrySink>>,
) -> ComCallOutcome {
    let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
        return com_hresult(HRESULT_E_INVALIDARG);
    };
    if ppv_ptr == 0 {
        return com_hresult(HRESULT_E_POINTER);
    }
    // SAFETY: Caller passes a `REFIID` pointer valid for `QueryInterface`.
    let Ok(riid) = (unsafe { read_aligned::<Guid>(riid_ptr) }) else {
        return com_hresult(HRESULT_E_INVALIDARG);
    };
    if accepted.contains(&riid) {
        return com_created(iface, handle, 1);
    }
    report_unknown_riid(telemetry, riid);
    // SAFETY: Caller passes a writable `void **` output slot; `QueryInterface` sets `*ppv = NULL` on `E_NOINTERFACE`.
    if unsafe { write_aligned::<u64>(ppv_ptr, 0) }.is_err() {
        return com_hresult(HRESULT_E_POINTER);
    }
    com_hresult(HRESULT_E_NOINTERFACE)
}
