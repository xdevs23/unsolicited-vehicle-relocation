// SPDX-License-Identifier: MIT

use std::fmt::Write as _;

use uvr_bridge_abi::{MAX_CALLBACK_ARGS, MAX_INVOKE_ARGS};

use crate::shim_gen::ShimGenError;

fn append_guest_callback_helpers(out: &mut String) -> Result<(), ShimGenError> {
    write!(
        out,
        "
typedef uint64_t (__stdcall *uvr_guest_callback6_fn)(
    uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
);

static void uvr_com_clear_callback_fields(struct uvr_com_invoke_args *pkt) {{
    uint16_t i = 0u;
    pkt->return_value = 0u;
    pkt->out_com_iface_id = 0u;
    pkt->out_com_arg_index = 0u;
    pkt->out_com_flags = 0u;
    pkt->out_com_handle = 0u;
    pkt->status = 0;
    pkt->callback_size = 0u;
    pkt->callback_attributes = 0u;
    pkt->callback_result = 0u;
    pkt->callback_fn = 0u;
    for (i = 0u; i < {MAX_CALLBACK_ARGS}u; ++i) {{
        pkt->callback_args[i] = 0u;
    }}
}}

static uint64_t uvr_invoke_guest_callback(const struct uvr_com_invoke_args *pkt) {{
    uint64_t cb_args[{MAX_CALLBACK_ARGS}];
    uint32_t i = 0u;
    struct uvr_com_proxy *temp_proxy = NULL;
    for (i = 0u; i < {MAX_CALLBACK_ARGS}u; ++i) {{
        cb_args[i] = pkt->callback_args[i];
    }}
    if (pkt->out_com_iface_id != 0u
        && pkt->out_com_handle != 0u
        && pkt->out_com_arg_index < {MAX_CALLBACK_ARGS}u) {{
        temp_proxy = uvr_com_proxy_create(pkt->out_com_iface_id, pkt->out_com_handle);
        if (temp_proxy == NULL) {{
            uvr_com_send_release(pkt->out_com_iface_id, pkt->out_com_handle);
            return 0u;
        }}
        cb_args[pkt->out_com_arg_index] = (uint64_t)(uintptr_t)temp_proxy;
    }}
    uint64_t result = ((uvr_guest_callback6_fn)(uintptr_t)pkt->callback_fn)(
        cb_args[0], cb_args[1], cb_args[2], cb_args[3], cb_args[4], cb_args[5]
    );
    if (temp_proxy != NULL) {{
        (void)uvr_com_release((void *)temp_proxy);
    }}
    return result;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

fn append_async_worker_pool(out: &mut String) -> Result<(), ShimGenError> {
    write!(
        out,
        "
static const long UVR_MAX_ASYNC_WORKERS = 64;
static volatile long g_uvr_async_worker_count = 0;

static void uvr_ensure_async_worker(void);

static void uvr_init_worker_wait_pkt(struct uvr_com_invoke_args *pkt) {{
    uint16_t i = 0u;
    pkt->iface_id = UVR_COM_IFACE_XASYNC_TASK_QUEUE_API;
    pkt->slot = (uint16_t)UVR_XASYNC_WORKER_WAIT_SLOT;
    pkt->arg_count = 0u;
    pkt->handle = 1u;
    for (i = 0u; i < {MAX_INVOKE_ARGS}u; ++i) {{
        pkt->args[i] = 0u;
    }}
    pkt->flags = 0u;
    uvr_com_clear_callback_fields(pkt);
}}

static DWORD __stdcall uvr_async_worker_proc(void *param) {{
    (void)param;
    for (;;) {{
        if (g_dispatch == NULL || g_handle == 0u) {{
            break;
        }}
        struct uvr_com_invoke_args pkt;
        uvr_init_worker_wait_pkt(&pkt);
        NTSTATUS st = g_dispatch(g_handle, UVR_OP_COM_INVOKE, &pkt);
        if (st != 0 || pkt.return_value != 0u) {{
            break;
        }}
        while (st == 0 && (pkt.out_com_flags & UVR_COM_OUT_FLAG_CALLBACK_GUEST_CALL) != 0u) {{
            uint64_t cb_res = 0u;
            uint64_t cont_token = pkt.callback_attributes;
            uint16_t cont = (uint16_t)(pkt.out_com_flags & UVR_COM_OUT_FLAG_CALLBACK_CONTINUE);
            if ((pkt.out_com_flags & UVR_COM_OUT_FLAG_ENSURE_ASYNC_WORKER) != 0u) {{
                uvr_ensure_async_worker();
            }}
            if (pkt.callback_fn != 0u) {{
                cb_res = uvr_invoke_guest_callback(&pkt);
            }}
            if (cont == 0u) {{
                pkt.out_com_flags = 0u;
                break;
            }}
            uvr_init_worker_wait_pkt(&pkt);
            pkt.flags = UVR_COM_INVOKE_FLAG_GUEST_CALL_DONE;
            pkt.callback_attributes = cont_token;
            pkt.callback_result = cb_res;
            st = g_dispatch(g_handle, UVR_OP_COM_INVOKE, &pkt);
            if (st != 0 || pkt.return_value != 0u) {{
                break;
            }}
        }}
        if (st != 0 || pkt.return_value != 0u) {{
            break;
        }}
        if ((pkt.out_com_flags & UVR_COM_OUT_FLAG_ENSURE_ASYNC_WORKER) != 0u) {{
            uvr_ensure_async_worker();
        }}
    }}
    (void)__sync_sub_and_fetch(&g_uvr_async_worker_count, 1);
    return 0u;
}}

static void uvr_ensure_async_worker(void) {{
    for (;;) {{
        long count = __atomic_load_n(&g_uvr_async_worker_count, __ATOMIC_ACQUIRE);
        if (count >= UVR_MAX_ASYNC_WORKERS) {{
            return;
        }}
        if (__sync_bool_compare_and_swap(&g_uvr_async_worker_count, count, count + 1)) {{
            HANDLE thread = CreateThread(NULL, 0u, uvr_async_worker_proc, NULL, 0u, NULL);
            if (thread != NULL) {{
                (void)CloseHandle(thread);
            }} else {{
                (void)__sync_sub_and_fetch(&g_uvr_async_worker_count, 1);
            }}
            return;
        }}
    }}
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

pub(crate) fn append_async_worker_helpers(out: &mut String) -> Result<(), ShimGenError> {
    append_guest_callback_helpers(out)?;
    append_async_worker_pool(out)
}
