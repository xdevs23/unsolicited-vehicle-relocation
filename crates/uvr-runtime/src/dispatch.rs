// SPDX-License-Identifier: MIT

use std::fmt::Write as _;

use uvr_bridge_abi::{
    BRIDGE_ABI_VERSION, BridgeStatus, ComVtblEntry, EVENT_SIGNAL_ACTION_CLOSE,
    EVENT_SIGNAL_ACTION_EXIT, EVENT_SIGNAL_ACTION_SET, EventSignalArgs, HRESULT_E_NOTIMPL,
    HealthArgs, InitArgs, register_com_vtables,
};
use uvr_runtime_core::{
    ApiStatus, ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    CreatedComObject, HostFreeRequest, MissingApiEvent, MissingApiKind, SymbolKey, TelemetrySink,
};

use crate::event_worker::EventSignalCmd;
use crate::state::{current_runtime, get_or_init_runtime, reinit_runtime, reset_runtime};

fn map_api_status(status: ApiStatus) -> BridgeStatus {
    match status {
        ApiStatus::Ok => BridgeStatus::Success,
        ApiStatus::NotImplemented => BridgeStatus::NotImplemented,
        ApiStatus::InvalidArgument => BridgeStatus::InvalidParameter,
        ApiStatus::OutOfMemory => BridgeStatus::NoMemory,
        ApiStatus::IoFailure | ApiStatus::Fault => BridgeStatus::Unsuccessful,
    }
}

fn format_symbol(symbol: &SymbolKey) -> String {
    match symbol {
        SymbolKey::Name(name) => name.clone(),
        SymbolKey::Ordinal(ordinal) => format!("#{ordinal}"),
    }
}

fn format_args_list(raw_args: &[u64]) -> String {
    let mut out = String::from("[");
    for (idx, value) in raw_args.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        if write!(out, "0x{value:x}").is_err() {
            break;
        }
    }
    out.push(']');
    out
}

fn format_unresolved_line(dll_name: &str, symbol: &SymbolKey, raw_args: &[u64]) -> String {
    format!(
        "uvr-runtime: unresolved {dll_name}!{} args={}",
        format_symbol(symbol),
        format_args_list(raw_args)
    )
}

pub fn handle_init(args: &mut InitArgs) -> BridgeStatus {
    if args.abi_version != BRIDGE_ABI_VERSION || args.flags != 0 || args.reserved != 0 {
        return BridgeStatus::InvalidParameter;
    }

    match reinit_runtime() {
        Ok(state) => {
            args.abi_version = BRIDGE_ABI_VERSION;
            args.loaded_modules = u32::try_from(state.loaded_module_count()).unwrap_or(u32::MAX);
            BridgeStatus::Success
        }
        Err(status) => status,
    }
}

pub fn handle_shutdown() -> BridgeStatus {
    reset_runtime()
}

pub struct DispatchOutcome {
    pub status: BridgeStatus,
    pub return_value: u64,
    pub created_object: Option<CreatedComObject>,
}

pub enum ComDispatchOutcome {
    Completed(DispatchOutcome),
    Callback(ComCallbackRequest),
}

pub fn handle_invoke(dll_name: &str, symbol: &SymbolKey, raw_args: &[u64]) -> DispatchOutcome {
    let state = match get_or_init_runtime() {
        Ok(state) => state,
        Err(status) => {
            return DispatchOutcome {
                status,
                return_value: 0,
                created_object: None,
            };
        }
    };

    for module in &state.hle_modules {
        if !module.dll_name().eq_ignore_ascii_case(dll_name) {
            continue;
        }
        let outcome = module.invoke(symbol, raw_args);
        if outcome.status == ApiStatus::NotImplemented {
            continue;
        }
        let mapped = map_api_status(outcome.status);
        if outcome.status != ApiStatus::Ok {
            let note = format!(
                "uvr-runtime: call {dll_name}!{} args={} returned {} (code={}, ntstatus={mapped})",
                format_symbol(symbol),
                format_args_list(raw_args),
                outcome.status,
                outcome.status.code()
            );
            state.log_line(&note);
        }
        return DispatchOutcome {
            status: mapped,
            return_value: outcome.return_value,
            created_object: outcome.created_object,
        };
    }

    let sym = format_symbol(symbol);
    state.monitor.record_missing_api_on_first_seen(
        MissingApiEvent {
            module: dll_name,
            kind: MissingApiKind::UnimplementedSymbol,
            api_id: None,
            iid: None,
            symbol: Some(&sym),
        },
        || {
            let line = format_unresolved_line(dll_name, symbol, raw_args);
            state.log_line(&line);
        },
    );
    DispatchOutcome {
        status: BridgeStatus::NotImplemented,
        return_value: 0,
        created_object: None,
    }
}

pub fn handle_com_invoke(
    iface_id: u32,
    handle: u64,
    slot: u16,
    raw_args: &[u64],
    ctx: ComInvokeContext,
) -> ComDispatchOutcome {
    let state = match get_or_init_runtime() {
        Ok(state) => state,
        Err(status) => {
            return ComDispatchOutcome::Completed(DispatchOutcome {
                status,
                return_value: 0,
                created_object: None,
            });
        }
    };

    for dispatcher in &state.com_dispatchers {
        if !dispatcher.handles_interface(iface_id) {
            continue;
        }
        match dispatcher.invoke_com_with_context(iface_id, handle, slot, raw_args, ctx) {
            ComInvokeOutcome::Callback(request) => {
                return ComDispatchOutcome::Callback(request);
            }
            ComInvokeOutcome::Completed(outcome) => {
                if outcome.status == ApiStatus::NotImplemented {
                    continue;
                }
                if outcome.status == ApiStatus::Ok
                    && outcome.return_value == HRESULT_E_NOTIMPL
                    && state.monitor.metrics_enabled()
                {
                    let sym = format!("iface={iface_id}::slot_{slot}");
                    state.monitor.record_missing_api(MissingApiEvent {
                        module: "com",
                        kind: MissingApiKind::TrapSlot,
                        api_id: None,
                        iid: None,
                        symbol: Some(&sym),
                    });
                }
                let mapped = map_api_status(outcome.status);
                if outcome.status != ApiStatus::Ok {
                    let note = format!(
                        "uvr-runtime: com iface={iface_id} slot={slot} handle=0x{handle:x} args={} returned {} (code={}, ntstatus={mapped})",
                        format_args_list(raw_args),
                        outcome.status,
                        outcome.status.code()
                    );
                    state.log_line(&note);
                }
                return ComDispatchOutcome::Completed(DispatchOutcome {
                    status: mapped,
                    return_value: outcome.return_value,
                    created_object: outcome.created_object,
                });
            }
        }
    }

    let sym = format!("iface={iface_id}::slot_{slot}");
    state.monitor.record_missing_api_on_first_seen(
        MissingApiEvent {
            module: "com",
            kind: MissingApiKind::TrapSlot,
            api_id: None,
            iid: None,
            symbol: Some(&sym),
        },
        || {
            let note = format!(
                "uvr-runtime: unresolved com iface={iface_id} slot={slot} handle=0x{handle:x}"
            );
            state.log_line(&note);
        },
    );
    ComDispatchOutcome::Completed(DispatchOutcome {
        status: BridgeStatus::NotImplemented,
        return_value: 0,
        created_object: None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComReleaseOutcome {
    pub status: BridgeStatus,
    pub free_request: Option<HostFreeRequest>,
}

pub fn release_com_with_dispatchers(
    dispatchers: &[Box<dyn ComDispatcher>],
    iface_id: u32,
    handle: u64,
) -> ComReleaseOutcome {
    for dispatcher in dispatchers {
        if dispatcher.handles_interface(iface_id) {
            let free_request = dispatcher.release_com_with_free(iface_id, handle);
            return ComReleaseOutcome {
                status: BridgeStatus::Success,
                free_request,
            };
        }
    }

    ComReleaseOutcome {
        status: BridgeStatus::NotImplemented,
        free_request: None,
    }
}

pub fn handle_com_release(iface_id: u32, handle: u64) -> ComReleaseOutcome {
    let state = match get_or_init_runtime() {
        Ok(state) => state,
        Err(status) => {
            return ComReleaseOutcome {
                status,
                free_request: None,
            };
        }
    };

    release_com_with_dispatchers(&state.com_dispatchers, iface_id, handle)
}

pub fn handle_register_com_vtables(entries: &[ComVtblEntry]) -> BridgeStatus {
    if register_com_vtables(entries) {
        BridgeStatus::Success
    } else {
        BridgeStatus::InvalidParameter
    }
}

pub fn handle_query_health(args: &mut HealthArgs) -> BridgeStatus {
    if args.abi_version != BRIDGE_ABI_VERSION || args.reserved != 0 {
        return BridgeStatus::InvalidParameter;
    }

    match get_or_init_runtime() {
        Ok(state) => {
            args.abi_version = BRIDGE_ABI_VERSION;
            args.loaded_modules = u32::try_from(state.loaded_module_count()).unwrap_or(u32::MAX);
            args.initialized = 1;
            BridgeStatus::Success
        }
        Err(status) => status,
    }
}

pub fn handle_wait_event_signal(args: &mut EventSignalArgs) -> BridgeStatus {
    match current_runtime() {
        Ok(Some(state)) => match state.carrier_host.wait_event_signal() {
            Some(EventSignalCmd::SetEvent(handle)) => {
                args.event_handle = handle.get();
                args.action = EVENT_SIGNAL_ACTION_SET;
                BridgeStatus::Success
            }
            Some(EventSignalCmd::CloseHandle(handle)) => {
                args.event_handle = handle.get();
                args.action = EVENT_SIGNAL_ACTION_CLOSE;
                BridgeStatus::Success
            }
            None => {
                args.event_handle = 0;
                args.action = EVENT_SIGNAL_ACTION_EXIT;
                BridgeStatus::Success
            }
        },
        Ok(None) => {
            args.event_handle = 0;
            args.action = EVENT_SIGNAL_ACTION_EXIT;
            BridgeStatus::Success
        }
        Err(status) => {
            args.event_handle = 0;
            args.action = EVENT_SIGNAL_ACTION_EXIT;
            status
        }
    }
}
