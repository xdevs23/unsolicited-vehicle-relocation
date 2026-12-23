// SPDX-License-Identifier: MIT

use std::fmt::Write as _;
use std::mem::{offset_of, size_of};

use uvr_bridge_abi::{
    BRIDGE_ABI_VERSION, BridgeOp, BridgeStatus, CARRIER_DLL_NAME, EVENT_SIGNAL_ACTION_CLOSE,
    EVENT_SIGNAL_ACTION_EXIT, EVENT_SIGNAL_ACTION_SET, EventSignalArgs, HealthArgs,
    INVOKE_FLAG_HAS_ORDINAL, INVOKE_FLAG_USE_DLL_NAME, InitArgs, InvokeArgs, MAX_INVOKE_ARGS,
};

use crate::com_gen::{append_com_runtime, append_com_types_and_asserts};
use crate::guest_clock_gen::{append_guest_clock_runtime, append_guest_clock_types};
use crate::shim_gen::ShimGenError;

pub(crate) fn render_carrier_h() -> Result<String, ShimGenError> {
    let mut out = String::new();
    write!(
        out,
        "/* SPDX-License-Identifier: MIT */
#ifndef UVR_CARRIER_H
#define UVR_CARRIER_H

#include <stdint.h>

#define UVR_BRIDGE_ABI_VERSION {BRIDGE_ABI_VERSION}u

#ifdef UVR_CARRIER_BUILDING
#define UVR_CARRIER_API
#else
#define UVR_CARRIER_API __declspec(dllimport)
#endif

UVR_CARRIER_API int32_t __stdcall uvr_carrier_query_health(
    uint32_t *out_abi_version,
    uint32_t *out_loaded_modules
);

UVR_CARRIER_API uint64_t __stdcall uvr_carrier_invoke(
    uint16_t dll_index,
    const char *dll_name,
    uint32_t dll_name_len,
    const char *symbol_name,
    uint32_t symbol_name_len,
    uint16_t ordinal,
    uint32_t flags,
    const uint64_t *args,
    uint32_t arg_count,
    int32_t *out_status
);

UVR_CARRIER_API int32_t __stdcall uvr_carrier_validate_com_proxy(
    const void *proxy,
    uint32_t *out_iface_id,
    uint64_t *out_handle
);

#endif
"
    )
    .map_err(|source| ShimGenError::Format { source })?;
    Ok(out)
}

fn append_carrier_layout_asserts(out: &mut String) -> Result<(), ShimGenError> {
    let init_size = size_of::<InitArgs>();
    let init_off_abi = offset_of!(InitArgs, abi_version);
    let init_off_flags = offset_of!(InitArgs, flags);
    let init_off_mods = offset_of!(InitArgs, loaded_modules);
    let init_off_res = offset_of!(InitArgs, reserved);

    let invoke_size = size_of::<InvokeArgs>();
    let inv_off_dll_ptr = offset_of!(InvokeArgs, dll_name_ptr);
    let inv_off_sym_ptr = offset_of!(InvokeArgs, symbol_name_ptr);
    let inv_off_args = offset_of!(InvokeArgs, args);
    let inv_off_ret = offset_of!(InvokeArgs, return_value);
    let inv_off_dll_len = offset_of!(InvokeArgs, dll_name_len);
    let inv_off_sym_len = offset_of!(InvokeArgs, symbol_name_len);
    let inv_off_arg_count = offset_of!(InvokeArgs, arg_count);
    let inv_off_status = offset_of!(InvokeArgs, status);
    let inv_off_dll_idx = offset_of!(InvokeArgs, dll_index);
    let inv_off_ord = offset_of!(InvokeArgs, ordinal);
    let inv_off_flags = offset_of!(InvokeArgs, flags);
    let inv_off_out_iface = offset_of!(InvokeArgs, out_com_iface_id);
    let inv_off_out_idx = offset_of!(InvokeArgs, out_com_arg_index);
    let inv_off_out_flags = offset_of!(InvokeArgs, out_com_flags);
    let inv_off_out_handle = offset_of!(InvokeArgs, out_com_handle);

    let health_size = size_of::<HealthArgs>();
    let health_off_abi = offset_of!(HealthArgs, abi_version);
    let health_off_mods = offset_of!(HealthArgs, loaded_modules);
    let health_off_init = offset_of!(HealthArgs, initialized);
    let health_off_res = offset_of!(HealthArgs, reserved);

    let ev_size = size_of::<EventSignalArgs>();
    let ev_off_handle = offset_of!(EventSignalArgs, event_handle);
    let ev_off_action = offset_of!(EventSignalArgs, action);
    let ev_off_status = offset_of!(EventSignalArgs, status);

    write!(
        out,
        "
_Static_assert(sizeof(struct uvr_init_args) == {init_size}, \"uvr_init_args size\");
_Static_assert(offsetof(struct uvr_init_args, abi_version) == {init_off_abi}, \"uvr_init_args.abi_version\");
_Static_assert(offsetof(struct uvr_init_args, flags) == {init_off_flags}, \"uvr_init_args.flags\");
_Static_assert(offsetof(struct uvr_init_args, loaded_modules) == {init_off_mods}, \"uvr_init_args.loaded_modules\");
_Static_assert(offsetof(struct uvr_init_args, reserved) == {init_off_res}, \"uvr_init_args.reserved\");

_Static_assert(sizeof(struct uvr_invoke_args) == {invoke_size}, \"uvr_invoke_args size\");
_Static_assert(offsetof(struct uvr_invoke_args, dll_name_ptr) == {inv_off_dll_ptr}, \"uvr_invoke_args.dll_name_ptr\");
_Static_assert(offsetof(struct uvr_invoke_args, symbol_name_ptr) == {inv_off_sym_ptr}, \"uvr_invoke_args.symbol_name_ptr\");
_Static_assert(offsetof(struct uvr_invoke_args, args) == {inv_off_args}, \"uvr_invoke_args.args\");
_Static_assert(offsetof(struct uvr_invoke_args, return_value) == {inv_off_ret}, \"uvr_invoke_args.return_value\");
_Static_assert(offsetof(struct uvr_invoke_args, dll_name_len) == {inv_off_dll_len}, \"uvr_invoke_args.dll_name_len\");
_Static_assert(offsetof(struct uvr_invoke_args, symbol_name_len) == {inv_off_sym_len}, \"uvr_invoke_args.symbol_name_len\");
_Static_assert(offsetof(struct uvr_invoke_args, arg_count) == {inv_off_arg_count}, \"uvr_invoke_args.arg_count\");
_Static_assert(offsetof(struct uvr_invoke_args, status) == {inv_off_status}, \"uvr_invoke_args.status\");
_Static_assert(offsetof(struct uvr_invoke_args, dll_index) == {inv_off_dll_idx}, \"uvr_invoke_args.dll_index\");
_Static_assert(offsetof(struct uvr_invoke_args, ordinal) == {inv_off_ord}, \"uvr_invoke_args.ordinal\");
_Static_assert(offsetof(struct uvr_invoke_args, flags) == {inv_off_flags}, \"uvr_invoke_args.flags\");
_Static_assert(offsetof(struct uvr_invoke_args, out_com_iface_id) == {inv_off_out_iface}, \"uvr_invoke_args.out_com_iface_id\");
_Static_assert(offsetof(struct uvr_invoke_args, out_com_arg_index) == {inv_off_out_idx}, \"uvr_invoke_args.out_com_arg_index\");
_Static_assert(offsetof(struct uvr_invoke_args, out_com_flags) == {inv_off_out_flags}, \"uvr_invoke_args.out_com_flags\");
_Static_assert(offsetof(struct uvr_invoke_args, out_com_handle) == {inv_off_out_handle}, \"uvr_invoke_args.out_com_handle\");

_Static_assert(sizeof(struct uvr_health_args) == {health_size}, \"uvr_health_args size\");
_Static_assert(offsetof(struct uvr_health_args, abi_version) == {health_off_abi}, \"uvr_health_args.abi_version\");
_Static_assert(offsetof(struct uvr_health_args, loaded_modules) == {health_off_mods}, \"uvr_health_args.loaded_modules\");
_Static_assert(offsetof(struct uvr_health_args, initialized) == {health_off_init}, \"uvr_health_args.initialized\");
_Static_assert(offsetof(struct uvr_health_args, reserved) == {health_off_res}, \"uvr_health_args.reserved\");

_Static_assert(sizeof(struct uvr_event_signal_args) == {ev_size}, \"uvr_event_signal_args size\");
_Static_assert(offsetof(struct uvr_event_signal_args, event_handle) == {ev_off_handle}, \"uvr_event_signal_args.event_handle\");
_Static_assert(offsetof(struct uvr_event_signal_args, action) == {ev_off_action}, \"uvr_event_signal_args.action\");
_Static_assert(offsetof(struct uvr_event_signal_args, status) == {ev_off_status}, \"uvr_event_signal_args.status\");
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

fn append_win32_decls(out: &mut String) {
    out.push_str(
        "/* SPDX-License-Identifier: MIT */
#define UVR_CARRIER_BUILDING
#include \"uvr_carrier.h\"
#include <stddef.h>
#include <stdint.h>

typedef void *HANDLE;
typedef void *HINSTANCE;
typedef void *HMODULE;
typedef void *FARPROC;
typedef int BOOL;
typedef uint32_t DWORD;
typedef int32_t NTSTATUS;
typedef uint64_t unixlib_handle_t;

typedef DWORD (__stdcall *uvr_thread_start_fn)(void *param);
__declspec(dllimport) HMODULE __stdcall GetModuleHandleA(const char *name);
__declspec(dllimport) HMODULE __stdcall LoadLibraryA(const char *name);
__declspec(dllimport) FARPROC __stdcall GetProcAddress(HMODULE mod, const char *name);
__declspec(dllimport) HANDLE __stdcall GetCurrentProcess(void);
__declspec(dllimport) HANDLE __stdcall GetProcessHeap(void);
__declspec(dllimport) void *__stdcall HeapAlloc(HANDLE heap, DWORD flags, size_t bytes);
__declspec(dllimport) BOOL __stdcall HeapFree(HANDLE heap, DWORD flags, void *mem);
__declspec(dllimport) HANDLE __stdcall CreateThread(
    void *thread_attrs,
    size_t stack_size,
    uvr_thread_start_fn start_addr,
    void *param,
    DWORD creation_flags,
    DWORD *out_thread_id
);
__declspec(dllimport) BOOL __stdcall SetEvent(HANDLE event);
__declspec(dllimport) BOOL __stdcall CloseHandle(HANDLE handle);

typedef NTSTATUS (__stdcall *nt_query_virtual_memory_t)(
    HANDLE process,
    const void *addr,
    uint32_t info_class,
    void *buf,
    size_t len,
    size_t *ret_len
);
typedef NTSTATUS (__stdcall *unix_call_dispatcher_t)(
    unixlib_handle_t handle,
    unsigned int code,
    void *args
);
",
    );
}

fn append_carrier_types(out: &mut String) -> Result<(), ShimGenError> {
    append_win32_decls(out);
    let op_init = BridgeOp::Init.as_u32();
    let op_shutdown = BridgeOp::Shutdown.as_u32();
    let op_invoke = BridgeOp::InvokeSymbol.as_u32();
    let op_health = BridgeOp::QueryHealth.as_u32();
    let op_com_invoke = BridgeOp::ComInvoke.as_u32();
    let op_com_release = BridgeOp::ComRelease.as_u32();
    let op_register_vtbls = BridgeOp::RegisterComVtables.as_u32();
    let op_wait_event_signal = BridgeOp::WaitEventSignal.as_u32();
    let op_wait_audio_event_signal = BridgeOp::WaitAudioEventSignal.as_u32();
    let op_register_guest_clock = BridgeOp::RegisterGuestClock.as_u32();

    write!(
        out,
        "
enum uvr_bridge_op {{
    UVR_OP_INIT = {op_init}u,
    UVR_OP_SHUTDOWN = {op_shutdown}u,
    UVR_OP_INVOKE_SYMBOL = {op_invoke}u,
    UVR_OP_QUERY_HEALTH = {op_health}u,
    UVR_OP_COM_INVOKE = {op_com_invoke}u,
    UVR_OP_COM_RELEASE = {op_com_release}u,
    UVR_OP_REGISTER_COM_VTABLES = {op_register_vtbls}u,
    UVR_OP_WAIT_EVENT_SIGNAL = {op_wait_event_signal}u,
    UVR_OP_WAIT_AUDIO_EVENT_SIGNAL = {op_wait_audio_event_signal}u,
    UVR_OP_REGISTER_GUEST_CLOCK = {op_register_guest_clock}u
}};

enum uvr_event_signal_action {{
    UVR_EVENT_SIGNAL_ACTION_EXIT = {EVENT_SIGNAL_ACTION_EXIT}u,
    UVR_EVENT_SIGNAL_ACTION_SET = {EVENT_SIGNAL_ACTION_SET}u,
    UVR_EVENT_SIGNAL_ACTION_CLOSE = {EVENT_SIGNAL_ACTION_CLOSE}u
}};

enum uvr_invoke_flags {{
    UVR_INVOKE_FLAG_HAS_ORDINAL = {INVOKE_FLAG_HAS_ORDINAL}u,
    UVR_INVOKE_FLAG_USE_DLL_NAME = {INVOKE_FLAG_USE_DLL_NAME}u
}};

struct uvr_init_args {{
    uint32_t abi_version;
    uint32_t flags;
    uint32_t loaded_modules;
    uint32_t reserved;
}};

struct uvr_invoke_args {{
    uint64_t dll_name_ptr;
    uint64_t symbol_name_ptr;
    uint64_t args[{MAX_INVOKE_ARGS}];
    uint64_t return_value;
    uint32_t dll_name_len;
    uint32_t symbol_name_len;
    uint32_t arg_count;
    int32_t status;
    uint16_t dll_index;
    uint16_t ordinal;
    uint32_t flags;
    uint32_t out_com_iface_id;
    uint16_t out_com_arg_index;
    uint16_t out_com_flags;
    uint64_t out_com_handle;
}};

struct uvr_health_args {{
    uint32_t abi_version;
    uint32_t loaded_modules;
    uint32_t initialized;
    uint32_t reserved;
}};

struct uvr_event_signal_args {{
    uint64_t event_handle;
    uint32_t action;
    int32_t status;
}};
"
    )
    .map_err(|source| ShimGenError::Format { source })?;

    append_carrier_layout_asserts(out)?;
    append_guest_clock_types(out)?;
    append_com_types_and_asserts(out)
}

fn append_carrier_globals(out: &mut String) {
    out.push_str(
        "
static unixlib_handle_t g_handle = 0;
static unix_call_dispatcher_t g_dispatch = NULL;
static volatile int32_t g_com_vtbls_registered = 0;
",
    );
}

fn append_carrier_dllmain(out: &mut String) -> Result<(), ShimGenError> {
    write!(
        out,
        "
BOOL __stdcall DllMain(HINSTANCE hinst, DWORD reason, void *reserved) {{
    if (reason == 1u) {{
        HMODULE ntdll = GetModuleHandleA(\"ntdll.dll\");
        if (ntdll == NULL) {{
            return 0;
        }}
        nt_query_virtual_memory_t query_vm =
            (nt_query_virtual_memory_t)(void *)GetProcAddress(ntdll, \"NtQueryVirtualMemory\");
        unix_call_dispatcher_t *disp_slot =
            (unix_call_dispatcher_t *)(void *)GetProcAddress(ntdll, \"__wine_unix_call_dispatcher\");
        if (query_vm == NULL || disp_slot == NULL || *disp_slot == NULL) {{
            return 0;
        }}
        g_dispatch = *disp_slot;
        NTSTATUS qst = query_vm(GetCurrentProcess(), hinst, 1000u, &g_handle, sizeof(g_handle), NULL);
        if (qst != 0 || g_handle == 0) {{
            g_dispatch = NULL;
            g_handle = 0;
            return 0;
        }}
        if (uvr_query_guest_clock_enabled() && uvr_install_guest_clock(hinst, ntdll)) {{
            (void)uvr_commit_guest_clock();
        }}
        return 1;
    }}
    if (reason == 0u) {{
        if (reserved != NULL) {{
            return 1;
        }}
        if (g_dispatch != NULL && g_handle != 0) {{
            (void)g_dispatch(g_handle, UVR_OP_SHUTDOWN, NULL);
            __atomic_store_n(&g_com_vtbls_registered, 0, __ATOMIC_RELEASE);
        }}
    }}
    return 1;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

fn append_carrier_exports(out: &mut String) -> Result<(), ShimGenError> {
    let status_unsuccessful = BridgeStatus::Unsuccessful.code().cast_unsigned();
    write!(
        out,
        "
int32_t __stdcall uvr_carrier_query_health(
    uint32_t *out_abi_version,
    uint32_t *out_loaded_modules
) {{
    if (g_dispatch == NULL || g_handle == 0) {{
        return (int32_t)0x{status_unsuccessful:08x}u;
    }}
    struct uvr_health_args pkt;
    pkt.abi_version = UVR_BRIDGE_ABI_VERSION;
    pkt.loaded_modules = 0u;
    pkt.initialized = 0u;
    pkt.reserved = 0u;
    NTSTATUS st = g_dispatch(g_handle, UVR_OP_QUERY_HEALTH, &pkt);
    if (st == 0) {{
        if (out_abi_version != NULL) {{
            *out_abi_version = pkt.abi_version;
        }}
        if (out_loaded_modules != NULL) {{
            *out_loaded_modules = pkt.loaded_modules;
        }}
    }}
    return st;
}}

uint64_t __stdcall uvr_carrier_invoke(
    uint16_t dll_index,
    const char *dll_name,
    uint32_t dll_name_len,
    const char *symbol_name,
    uint32_t symbol_name_len,
    uint16_t ordinal,
    uint32_t flags,
    const uint64_t *args,
    uint32_t arg_count,
    int32_t *out_status
) {{
    if (g_dispatch == NULL || g_handle == 0) {{
        if (out_status != NULL) {{
            *out_status = (int32_t)0x{status_unsuccessful:08x}u;
        }}
        return 0u;
    }}
    struct uvr_invoke_args pkt;
    uint32_t i = 0u;
    uint32_t copy_count = arg_count < {MAX_INVOKE_ARGS}u ? arg_count : {MAX_INVOKE_ARGS}u;
    pkt.dll_name_ptr = (uint64_t)(uintptr_t)dll_name;
    pkt.symbol_name_ptr = (uint64_t)(uintptr_t)symbol_name;
    for (i = 0u; i < {MAX_INVOKE_ARGS}u; ++i) {{
        pkt.args[i] = (args != NULL && i < copy_count) ? args[i] : 0u;
    }}
    pkt.return_value = 0u;
    pkt.dll_name_len = dll_name_len;
    pkt.symbol_name_len = symbol_name_len;
    pkt.arg_count = arg_count;
    pkt.status = 0;
    pkt.dll_index = dll_index;
    pkt.ordinal = ordinal;
    pkt.flags = flags;
    pkt.out_com_iface_id = 0u;
    pkt.out_com_arg_index = 0u;
    pkt.out_com_flags = 0u;
    pkt.out_com_handle = 0u;
    NTSTATUS st = g_dispatch(g_handle, UVR_OP_INVOKE_SYMBOL, &pkt);
    if (st == 0) {{
        uvr_ensure_requested_event_workers(pkt.out_com_flags);
    }}
    if (st == 0 && pkt.out_com_handle != 0u) {{
        (void)uvr_com_write_out_proxy(
            pkt.args,
            copy_count,
            pkt.out_com_iface_id,
            pkt.out_com_arg_index,
            pkt.out_com_handle,
            NULL,
            &pkt.return_value
        );
    }}
    if (out_status != NULL) {{
        *out_status = st;
    }}
    return pkt.return_value;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

pub(crate) fn render_carrier_c() -> Result<String, ShimGenError> {
    let mut out = String::new();
    append_carrier_types(&mut out)?;
    append_carrier_globals(&mut out);
    append_guest_clock_runtime(&mut out)?;
    append_carrier_dllmain(&mut out)?;
    append_com_runtime(&mut out)?;
    append_carrier_exports(&mut out)?;
    Ok(out)
}

pub(crate) fn render_carrier_def() -> Result<String, ShimGenError> {
    let mut out = String::new();
    write!(
        out,
        "LIBRARY \"{CARRIER_DLL_NAME}\"\nEXPORTS\n    uvr_carrier_query_health\n    uvr_carrier_invoke\n    uvr_carrier_validate_com_proxy\n"
    )
    .map_err(|source| ShimGenError::Format { source })?;
    Ok(out)
}
