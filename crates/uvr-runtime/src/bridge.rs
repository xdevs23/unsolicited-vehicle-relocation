// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;

use uvr_bridge_abi::{
    BRIDGE_OP_COUNT, BridgeOp, BridgeStatus, COM_INTERFACE_SPECS, COM_INVOKE_FLAG_COM_ALLOC_DONE,
    COM_INVOKE_FLAG_GUEST_CALL_DONE, COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR,
    COM_INVOKE_FLAG_HOST_ALLOC_DONE, COM_INVOKE_KNOWN_FLAGS, COM_OUT_FLAG_ENSURE_EVENT_WORKER,
    CONSOLE_SHIM_MANIFEST, ComInvokeArgs, ComReleaseArgs, ComVtblEntry, ComVtblTableArgs,
    EventSignalArgs, HealthArgs, INVOKE_FLAG_HAS_ORDINAL, INVOKE_FLAG_USE_DLL_NAME,
    INVOKE_KNOWN_FLAGS, InitArgs, InvokeArgs, MAX_CALLBACK_ARGS, MAX_INVOKE_ARGS,
};
use uvr_runtime_core::{ComInvokeContext, GuestCallbackResult, MAX_GUEST_CALLBACK_ARGS, SymbolKey};

use crate::bridge_packet::{
    apply_com_callback_request, apply_com_invoke_created, apply_com_release_outcome,
    apply_created_com,
};

use crate::dispatch::{
    ComDispatchOutcome, ComReleaseOutcome, handle_com_invoke, handle_com_release, handle_init,
    handle_invoke, handle_query_health, handle_register_com_vtables, handle_shutdown,
    handle_wait_event_signal,
};
use crate::event_worker::{WineThreadGuard, take_event_worker_request};

const MAX_FFI_NAME_BYTES: usize = 4096;

const _: () = {
    assert!(BridgeOp::Init.as_u32() as usize == 0);
    assert!(BridgeOp::Shutdown.as_u32() as usize == 1);
    assert!(BridgeOp::InvokeSymbol.as_u32() as usize == 2);
    assert!(BridgeOp::QueryHealth.as_u32() as usize == 3);
    assert!(BridgeOp::ComInvoke.as_u32() as usize == 4);
    assert!(BridgeOp::ComRelease.as_u32() as usize == 5);
    assert!(BridgeOp::RegisterComVtables.as_u32() as usize == 6);
    assert!(BridgeOp::WaitEventSignal.as_u32() as usize == 7);
    assert!(BRIDGE_OP_COUNT == 8);
    assert!(MAX_CALLBACK_ARGS == MAX_GUEST_CALLBACK_ARGS);
};

pub type WineUnixCallEntry = unsafe extern "C" fn(*mut c_void) -> i32;

fn catch_bridge_panic<F>(f: F) -> i32
where
    F: FnOnce() -> BridgeStatus,
{
    let wine_thread = WineThreadGuard::enter();
    let code = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status.code(),
        Err(_) => BridgeStatus::UnhandledException.code(),
    };
    drop(wine_thread);
    code
}

fn is_aligned_for<T>(ptr: *mut c_void) -> bool {
    !ptr.is_null() && ptr.addr().is_multiple_of(align_of::<T>())
}

/// # Safety
///
/// When `raw_len > 0`, `raw_ptr` must be a valid non-null address pointing to at least `raw_len`
/// readable, immutable bytes for the duration of this call.
unsafe fn read_utf8_field(raw_ptr: u64, raw_len: u32) -> Result<String, BridgeStatus> {
    let len = usize::try_from(raw_len).map_err(|_| BridgeStatus::InvalidParameter)?;
    if len == 0 || len > MAX_FFI_NAME_BYTES || raw_ptr == 0 {
        return Err(BridgeStatus::InvalidParameter);
    }
    let addr = usize::try_from(raw_ptr).map_err(|_| BridgeStatus::InvalidParameter)?;
    let ptr = ptr::with_exposed_provenance::<u8>(addr);
    // SAFETY: Reading a caller-provided FFI string buffer requires `slice::from_raw_parts`, which has no safe alternative across a C ABI boundary; `raw_ptr != 0` and `1 <= len <= MAX_FFI_NAME_BYTES` are validated above, no `&mut` alias to caller memory is live, and the caller guarantees `[ptr .. ptr + len]` is readable for this call.
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    let text = std::str::from_utf8(bytes).map_err(|_| BridgeStatus::InvalidParameter)?;
    Ok(text.to_owned())
}

/// # Safety
///
/// When `flags` includes `INVOKE_FLAG_USE_DLL_NAME`, `ptr` must point to at least `len` readable,
/// immutable bytes for the duration of this call.
unsafe fn resolve_dll_name(
    flags: u32,
    dll_index: u16,
    ptr: u64,
    len: u32,
) -> Result<String, BridgeStatus> {
    if (flags & INVOKE_FLAG_USE_DLL_NAME) != 0 {
        // SAFETY: Caller guarantees `ptr` points to `len` readable bytes when `INVOKE_FLAG_USE_DLL_NAME` is set.
        return unsafe { read_utf8_field(ptr, len) };
    }
    if len != 0 || ptr != 0 {
        return Err(BridgeStatus::InvalidParameter);
    }
    CONSOLE_SHIM_MANIFEST
        .get(usize::from(dll_index))
        .map(|spec| spec.dll_name.to_owned())
        .ok_or(BridgeStatus::InvalidParameter)
}

/// # Safety
///
/// When `len > 0`, `ptr` must point to at least `len` readable, immutable bytes for the duration
/// of this call.
unsafe fn resolve_symbol_key(
    flags: u32,
    ptr: u64,
    len: u32,
    ordinal: u16,
) -> Result<SymbolKey, BridgeStatus> {
    let has_ordinal = (flags & INVOKE_FLAG_HAS_ORDINAL) != 0;
    if !has_ordinal && ordinal != 0 {
        return Err(BridgeStatus::InvalidParameter);
    }
    if len > 0 {
        // SAFETY: Caller guarantees `ptr` points to `len` readable bytes when `len > 0`.
        let name = unsafe { read_utf8_field(ptr, len) }?;
        return Ok(SymbolKey::Name(name));
    }
    if ptr != 0 {
        return Err(BridgeStatus::InvalidParameter);
    }
    if has_ordinal {
        return Ok(SymbolKey::Ordinal(ordinal));
    }
    Err(BridgeStatus::InvalidParameter)
}

/// # Safety
///
/// `args` must be a non-null, properly aligned pointer to an initialized, writable `InitArgs`
/// owned exclusively by the caller for the duration of this call.
unsafe extern "C" fn wine_op_init(args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<InitArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<InitArgs>();
        // SAFETY: Copying an opaque FFI packet by value requires `ptr::read`, which has no safe alternative across a C ABI boundary; `is_aligned_for::<InitArgs>` verified non-null and alignment, and the caller guarantees `args` points to an initialized `InitArgs`.
        let mut packet = unsafe { ptr::read(raw) };
        let status = handle_init(&mut packet);
        // SAFETY: Writing results back to the caller-owned FFI packet requires `ptr::write`, which has no safe alternative across a C ABI boundary; `raw` is non-null, aligned, and exclusively writable for the call duration.
        unsafe { ptr::write(raw, packet) };
        status
    })
}

/// # Safety
///
/// The argument pointer is ignored and may be null or any pointer value.
unsafe extern "C" fn wine_op_shutdown(_: *mut c_void) -> i32 {
    catch_bridge_panic(handle_shutdown)
}

/// # Safety
///
/// `args` must be a non-null, properly aligned pointer to an initialized, writable `InvokeArgs`
/// owned exclusively by the caller for the duration of this call. Any non-empty caller string
/// buffers referenced by `dll_name_ptr` or `symbol_name_ptr` must be readable, immutable, and
/// non-overlapping with the `InvokeArgs` packet for the duration of this call.
unsafe extern "C" fn wine_op_invoke_symbol(args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<InvokeArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<InvokeArgs>();
        // SAFETY: Reading the caller-owned `InvokeArgs` by value before dereferencing string pointers avoids holding any `&mut InvokeArgs` alias while constructing `&[u8]` slices; `is_aligned_for::<InvokeArgs>` verified non-null and alignment, and the caller guarantees `raw` points to an initialized `InvokeArgs`.
        let mut packet = unsafe { ptr::read(raw) };
        apply_created_com(
            None,
            &mut packet.out_com_iface_id,
            &mut packet.out_com_arg_index,
            &mut packet.out_com_flags,
            &mut packet.out_com_handle,
        );

        let status = if (packet.flags & !INVOKE_KNOWN_FLAGS) != 0 {
            packet.return_value = 0;
            BridgeStatus::InvalidParameter
        } else {
            match usize::try_from(packet.arg_count) {
                Ok(arg_count) if arg_count <= MAX_INVOKE_ARGS => {
                    // SAFETY: No `&mut` reference to caller memory is live, and the caller contract guarantees string buffers are readable and immutable for this call.
                    let resolved_dll = unsafe {
                        resolve_dll_name(
                            packet.flags,
                            packet.dll_index,
                            packet.dll_name_ptr,
                            packet.dll_name_len,
                        )
                    };
                    match resolved_dll {
                        Ok(dll_name) => {
                            // SAFETY: No `&mut` reference to caller memory is live, and the caller contract guarantees string buffers are readable and immutable for this call.
                            let resolved_symbol = unsafe {
                                resolve_symbol_key(
                                    packet.flags,
                                    packet.symbol_name_ptr,
                                    packet.symbol_name_len,
                                    packet.ordinal,
                                )
                            };
                            match resolved_symbol {
                                Ok(symbol) => {
                                    let outcome = handle_invoke(
                                        &dll_name,
                                        &symbol,
                                        &packet.args[..arg_count],
                                    );
                                    packet.return_value = outcome.return_value;
                                    apply_created_com(
                                        outcome.created_object,
                                        &mut packet.out_com_iface_id,
                                        &mut packet.out_com_arg_index,
                                        &mut packet.out_com_flags,
                                        &mut packet.out_com_handle,
                                    );
                                    if outcome.status == BridgeStatus::Success
                                        && take_event_worker_request()
                                    {
                                        packet.out_com_flags |= COM_OUT_FLAG_ENSURE_EVENT_WORKER;
                                    }
                                    outcome.status
                                }
                                Err(err) => {
                                    packet.return_value = 0;
                                    err
                                }
                            }
                        }
                        Err(err) => {
                            packet.return_value = 0;
                            err
                        }
                    }
                }
                _ => {
                    packet.return_value = 0;
                    BridgeStatus::InvalidParameter
                }
            }
        };

        packet.status = status.code();
        // SAFETY: Writing results back to the caller-owned `InvokeArgs` requires `ptr::write`; all caller string slices were dropped before this write, and `raw` is non-null, aligned, and exclusively writable for this call.
        unsafe { ptr::write(raw, packet) };
        status
    })
}

/// # Safety
///
/// `args` must be a non-null, properly aligned pointer to an initialized, writable `HealthArgs`
/// owned exclusively by the caller for the duration of this call.
unsafe extern "C" fn wine_op_query_health(args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<HealthArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<HealthArgs>();
        // SAFETY: Copying an opaque FFI packet by value requires `ptr::read`, which has no safe alternative across a C ABI boundary; `is_aligned_for::<HealthArgs>` verified non-null and alignment, and the caller guarantees `args` points to an initialized `HealthArgs`.
        let mut packet = unsafe { ptr::read(raw) };
        let status = handle_query_health(&mut packet);
        // SAFETY: Writing results back to the caller-owned FFI packet requires `ptr::write`, which has no safe alternative across a C ABI boundary; `raw` is non-null, aligned, and exclusively writable for the call duration.
        unsafe { ptr::write(raw, packet) };
        status
    })
}

/// # Safety
///
/// `args` must be a non-null, properly aligned pointer to an initialized, writable `ComInvokeArgs`
/// owned exclusively by the caller for the duration of this call.
unsafe extern "C" fn wine_op_com_invoke(args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<ComInvokeArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<ComInvokeArgs>();
        // SAFETY: Reading the caller-owned `ComInvokeArgs` by value before invoking HLE handlers avoids holding any `&mut ComInvokeArgs` alias while HLE reads caller buffers; `is_aligned_for::<ComInvokeArgs>` verified non-null and alignment, and the caller guarantees `raw` points to an initialized `ComInvokeArgs`.
        let mut packet = unsafe { ptr::read(raw) };
        let has_host_allocator = (packet.flags & COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR) != 0;
        let host_alloc_result = if (packet.flags & COM_INVOKE_FLAG_HOST_ALLOC_DONE) != 0 {
            Some(packet.callback_result)
        } else {
            None
        };
        let com_alloc_result = if (packet.flags & COM_INVOKE_FLAG_COM_ALLOC_DONE) != 0 {
            Some(packet.callback_result)
        } else {
            None
        };
        let guest_callback_result = if (packet.flags & COM_INVOKE_FLAG_GUEST_CALL_DONE) != 0 {
            Some(GuestCallbackResult {
                continuation_token: packet.callback_attributes,
                return_value: packet.callback_result,
            })
        } else {
            None
        };
        let callback_result_count = u8::from(host_alloc_result.is_some())
            + u8::from(com_alloc_result.is_some())
            + u8::from(guest_callback_result.is_some());
        let invoke_ctx = ComInvokeContext {
            has_host_allocator,
            host_alloc_result,
            com_alloc_result,
            guest_callback_result,
        };
        apply_com_invoke_created(&mut packet, None);
        packet.callback_size = 0;
        packet.callback_attributes = 0;
        packet.callback_result = 0;
        packet.callback_fn = 0;
        packet.callback_args = [0; MAX_CALLBACK_ARGS];

        let arg_count = usize::from(packet.arg_count);
        let status = if (packet.flags & !COM_INVOKE_KNOWN_FLAGS) != 0
            || callback_result_count > 1
            || packet.handle == 0
            || arg_count > MAX_INVOKE_ARGS
        {
            packet.return_value = 0;
            BridgeStatus::InvalidParameter
        } else {
            let dispatch_status = match handle_com_invoke(
                packet.iface_id,
                packet.handle,
                packet.slot,
                &packet.args[..arg_count],
                invoke_ctx,
            ) {
                ComDispatchOutcome::Callback(request) => {
                    apply_com_callback_request(&mut packet, request)
                }
                ComDispatchOutcome::Completed(outcome) => {
                    packet.return_value = outcome.return_value;
                    apply_com_invoke_created(&mut packet, outcome.created_object);
                    outcome.status
                }
            };
            if dispatch_status == BridgeStatus::Success && take_event_worker_request() {
                packet.out_com_flags |= COM_OUT_FLAG_ENSURE_EVENT_WORKER;
            }
            dispatch_status
        };

        packet.status = status.code();
        // SAFETY: Writing results back to the caller-owned `ComInvokeArgs` requires `ptr::write`; no caller borrows remain live and `raw` is non-null, aligned, and exclusively writable for this call.
        unsafe { ptr::write(raw, packet) };
        status
    })
}

/// # Safety
///
/// `args` must be a non-null, properly aligned pointer to an initialized, writable `ComReleaseArgs`
/// owned exclusively by the caller for the duration of this call.
unsafe extern "C" fn wine_op_com_release(args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<ComReleaseArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<ComReleaseArgs>();
        // SAFETY: Reading the caller-owned `ComReleaseArgs` by value avoids aliasing across the FFI boundary; `is_aligned_for::<ComReleaseArgs>` verified non-null and alignment, and the caller guarantees `raw` points to an initialized `ComReleaseArgs`.
        let mut packet = unsafe { ptr::read(raw) };
        let outcome = if packet.handle == 0 {
            ComReleaseOutcome {
                status: BridgeStatus::InvalidParameter,
                free_request: None,
            }
        } else {
            handle_com_release(packet.iface_id, packet.handle)
        };
        let status = apply_com_release_outcome(&mut packet, outcome);
        // SAFETY: Writing results back to the caller-owned `ComReleaseArgs` requires `ptr::write`; `raw` is non-null, aligned, and exclusively writable for this call.
        unsafe { ptr::write(raw, packet) };
        status
    })
}

/// # Safety
///
/// `args` must be a non-null, properly aligned pointer to an initialized, writable
/// `ComVtblTableArgs` owned exclusively by the caller for the duration of this call. When
/// `entry_count > 0`, `entries_ptr` must point to at least `entry_count` readable, aligned
/// `ComVtblEntry` values non-overlapping with the packet.
unsafe extern "C" fn wine_op_register_com_vtables(args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<ComVtblTableArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<ComVtblTableArgs>();
        // SAFETY: Reading the caller-owned `ComVtblTableArgs` by value before dereferencing `entries_ptr` avoids aliasing; `is_aligned_for` verified non-null and alignment, and the caller guarantees initialization.
        let mut packet = unsafe { ptr::read(raw) };
        let status = match usize::try_from(packet.entry_count) {
            Ok(count) if count > 0 && count <= COM_INTERFACE_SPECS.len() => {
                let valid_addr = usize::try_from(packet.entries_ptr).ok().filter(|&addr| {
                    addr != 0
                        && addr.is_multiple_of(align_of::<ComVtblEntry>())
                        && count
                            .checked_mul(size_of::<ComVtblEntry>())
                            .and_then(|bytes| addr.checked_add(bytes))
                            .is_some()
                });
                if let Some(addr) = valid_addr {
                    let entries_ptr = ptr::with_exposed_provenance::<ComVtblEntry>(addr);
                    // SAFETY: Non-null, alignment, count bounds, and non-overflowing byte length were verified above, and the caller guarantees `count` readable `ComVtblEntry` elements for this call.
                    let entries = unsafe { slice::from_raw_parts(entries_ptr, count) }.to_vec();
                    handle_register_com_vtables(&entries)
                } else {
                    BridgeStatus::InvalidParameter
                }
            }
            _ => BridgeStatus::InvalidParameter,
        };
        packet.status = status.code();
        // SAFETY: Writing results back to the caller-owned `ComVtblTableArgs` requires `ptr::write`; all borrowed slices were dropped and `raw` is non-null, aligned, and exclusively writable for this call.
        unsafe { ptr::write(raw, packet) };
        status
    })
}

/// # Safety
///
/// `args` must be a non-null, properly aligned pointer to an initialized, writable
/// `EventSignalArgs` owned exclusively by the caller for the duration of this call.
unsafe extern "C" fn wine_op_wait_event_signal(args: *mut c_void) -> i32 {
    catch_bridge_panic(|| {
        if !is_aligned_for::<EventSignalArgs>(args) {
            return BridgeStatus::InvalidParameter;
        }
        let raw = args.cast::<EventSignalArgs>();
        // SAFETY: Reading the caller-owned `EventSignalArgs` by value avoids aliasing across FFI; `is_aligned_for` verified non-null and alignment, and the caller guarantees initialization.
        let mut packet = unsafe { ptr::read(raw) };
        let status = handle_wait_event_signal(&mut packet);
        packet.status = status.code();
        // SAFETY: Writing results back to the caller-owned `EventSignalArgs` requires `ptr::write`; `raw` is non-null, aligned, and exclusively writable for this call.
        unsafe { ptr::write(raw, packet) };
        status
    })
}

// SAFETY: Wine 11.0 loads `__wine_unix_call_funcs` by exact unmangled symbol name from `x86_64-unix/uvr_carrier.so`; no other symbol in this binary shares the name.
#[unsafe(no_mangle)]
pub static __wine_unix_call_funcs: [WineUnixCallEntry; BRIDGE_OP_COUNT] = [
    wine_op_init,
    wine_op_shutdown,
    wine_op_invoke_symbol,
    wine_op_query_health,
    wine_op_com_invoke,
    wine_op_com_release,
    wine_op_register_com_vtables,
    wine_op_wait_event_signal,
];

/// # Safety
///
/// `args` must satisfy the safety contract of the `BridgeOp` identified by `op` (non-null,
/// properly aligned pointer to an initialized, exclusively writable packet struct for `Init`,
/// `InvokeSymbol`, and `QueryHealth`, plus readable non-overlapping caller string buffers for
/// `InvokeSymbol`; any pointer including null is valid for `Shutdown` or unknown `op`).
// SAFETY: `uvr_runtime_dispatch` is the exported carrier-agnostic C ABI entrypoint for direct native dispatch; no other symbol in this binary shares the name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uvr_runtime_dispatch(op: u32, args: *mut c_void) -> i32 {
    let Some(bridge_op) = BridgeOp::from_u32(op) else {
        return BridgeStatus::InvalidParameter.code();
    };
    let Ok(index) = usize::try_from(bridge_op.as_u32()) else {
        return BridgeStatus::InvalidParameter.code();
    };
    let Some(&entry) = __wine_unix_call_funcs.get(index) else {
        return BridgeStatus::InvalidParameter.code();
    };
    // SAFETY: Calling the table entry matching `bridge_op` requires `unsafe` because every `WineUnixCallEntry` is `unsafe extern "C" fn`; the caller of `uvr_runtime_dispatch` guarantees `args` satisfies that operation's contract.
    unsafe { entry(args) }
}
