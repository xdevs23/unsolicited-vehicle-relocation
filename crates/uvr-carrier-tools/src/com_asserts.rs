// SPDX-License-Identifier: MIT

use std::fmt::Write as _;
use std::mem::{offset_of, size_of};

use uvr_bridge_abi::{
    COM_INVOKE_FLAG_COM_ALLOC_DONE, COM_INVOKE_FLAG_GUEST_CALL_DONE,
    COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR, COM_INVOKE_FLAG_HOST_ALLOC_DONE,
    COM_OUT_FLAG_CALLBACK_COM_ALLOC, COM_OUT_FLAG_CALLBACK_CONTINUE,
    COM_OUT_FLAG_CALLBACK_GUEST_CALL, COM_OUT_FLAG_CALLBACK_HOST_ALLOC,
    COM_OUT_FLAG_ENSURE_ASYNC_WORKER, COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER,
    COM_OUT_FLAG_ENSURE_EVENT_WORKER, ComInterfaceId, ComInvokeArgs, ComProxyHeader,
    ComReleaseArgs, ComVtblEntry, ComVtblTableArgs, MAX_CALLBACK_ARGS, MAX_INVOKE_ARGS,
    XASYNC_WORKER_WAIT_SLOT,
};

use crate::shim_gen::ShimGenError;

fn append_com_invoke_asserts(out: &mut String) -> Result<(), ShimGenError> {
    let size = size_of::<ComInvokeArgs>();
    let iface = offset_of!(ComInvokeArgs, iface_id);
    let slot = offset_of!(ComInvokeArgs, slot);
    let arg_count = offset_of!(ComInvokeArgs, arg_count);
    let handle = offset_of!(ComInvokeArgs, handle);
    let params = offset_of!(ComInvokeArgs, args);
    let ret_val = offset_of!(ComInvokeArgs, return_value);
    let out_iface = offset_of!(ComInvokeArgs, out_com_iface_id);
    let out_idx = offset_of!(ComInvokeArgs, out_com_arg_index);
    let out_flags = offset_of!(ComInvokeArgs, out_com_flags);
    let out_handle = offset_of!(ComInvokeArgs, out_com_handle);
    let status = offset_of!(ComInvokeArgs, status);
    let flags = offset_of!(ComInvokeArgs, flags);
    let cb_size = offset_of!(ComInvokeArgs, callback_size);
    let cb_attrs = offset_of!(ComInvokeArgs, callback_attributes);
    let cb_result = offset_of!(ComInvokeArgs, callback_result);
    let cb_fn = offset_of!(ComInvokeArgs, callback_fn);
    let cb_args = offset_of!(ComInvokeArgs, callback_args);

    write!(
        out,
        "
_Static_assert(sizeof(struct uvr_com_invoke_args) == {size}, \"uvr_com_invoke_args size\");
_Static_assert(offsetof(struct uvr_com_invoke_args, iface_id) == {iface}, \"uvr_com_invoke_args.iface_id\");
_Static_assert(offsetof(struct uvr_com_invoke_args, slot) == {slot}, \"uvr_com_invoke_args.slot\");
_Static_assert(offsetof(struct uvr_com_invoke_args, arg_count) == {arg_count}, \"uvr_com_invoke_args.arg_count\");
_Static_assert(offsetof(struct uvr_com_invoke_args, handle) == {handle}, \"uvr_com_invoke_args.handle\");
_Static_assert(offsetof(struct uvr_com_invoke_args, args) == {params}, \"uvr_com_invoke_args.args\");
_Static_assert(offsetof(struct uvr_com_invoke_args, return_value) == {ret_val}, \"uvr_com_invoke_args.return_value\");
_Static_assert(offsetof(struct uvr_com_invoke_args, out_com_iface_id) == {out_iface}, \"uvr_com_invoke_args.out_com_iface_id\");
_Static_assert(offsetof(struct uvr_com_invoke_args, out_com_arg_index) == {out_idx}, \"uvr_com_invoke_args.out_com_arg_index\");
_Static_assert(offsetof(struct uvr_com_invoke_args, out_com_flags) == {out_flags}, \"uvr_com_invoke_args.out_com_flags\");
_Static_assert(offsetof(struct uvr_com_invoke_args, out_com_handle) == {out_handle}, \"uvr_com_invoke_args.out_com_handle\");
_Static_assert(offsetof(struct uvr_com_invoke_args, status) == {status}, \"uvr_com_invoke_args.status\");
_Static_assert(offsetof(struct uvr_com_invoke_args, flags) == {flags}, \"uvr_com_invoke_args.flags\");
_Static_assert(offsetof(struct uvr_com_invoke_args, callback_size) == {cb_size}, \"uvr_com_invoke_args.callback_size\");
_Static_assert(offsetof(struct uvr_com_invoke_args, callback_attributes) == {cb_attrs}, \"uvr_com_invoke_args.callback_attributes\");
_Static_assert(offsetof(struct uvr_com_invoke_args, callback_result) == {cb_result}, \"uvr_com_invoke_args.callback_result\");
_Static_assert(offsetof(struct uvr_com_invoke_args, callback_fn) == {cb_fn}, \"uvr_com_invoke_args.callback_fn\");
_Static_assert(offsetof(struct uvr_com_invoke_args, callback_args) == {cb_args}, \"uvr_com_invoke_args.callback_args\");
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

fn append_com_release_and_proxy_asserts(out: &mut String) -> Result<(), ShimGenError> {
    let rel_size = size_of::<ComReleaseArgs>();
    let rel_iface = offset_of!(ComReleaseArgs, iface_id);
    let rel_status = offset_of!(ComReleaseArgs, status);
    let rel_handle = offset_of!(ComReleaseArgs, handle);
    let rel_free_ptr = offset_of!(ComReleaseArgs, free_ptr);
    let rel_free_attrs = offset_of!(ComReleaseArgs, free_attributes);

    let px_size = size_of::<ComProxyHeader>();
    let px_vtbl = offset_of!(ComProxyHeader, vtbl);
    let px_refs = offset_of!(ComProxyHeader, refs);
    let px_iface = offset_of!(ComProxyHeader, iface_id);
    let px_handle = offset_of!(ComProxyHeader, handle);

    let entry_size = size_of::<ComVtblEntry>();
    let entry_iface = offset_of!(ComVtblEntry, iface_id);
    let entry_reserved = offset_of!(ComVtblEntry, reserved);
    let entry_vtbl = offset_of!(ComVtblEntry, vtbl);

    let table_size = size_of::<ComVtblTableArgs>();
    let table_entries_ptr = offset_of!(ComVtblTableArgs, entries_ptr);
    let table_entry_count = offset_of!(ComVtblTableArgs, entry_count);
    let table_status = offset_of!(ComVtblTableArgs, status);

    write!(
        out,
        "
_Static_assert(sizeof(struct uvr_com_release_args) == {rel_size}, \"uvr_com_release_args size\");
_Static_assert(offsetof(struct uvr_com_release_args, iface_id) == {rel_iface}, \"uvr_com_release_args.iface_id\");
_Static_assert(offsetof(struct uvr_com_release_args, status) == {rel_status}, \"uvr_com_release_args.status\");
_Static_assert(offsetof(struct uvr_com_release_args, handle) == {rel_handle}, \"uvr_com_release_args.handle\");
_Static_assert(offsetof(struct uvr_com_release_args, free_ptr) == {rel_free_ptr}, \"uvr_com_release_args.free_ptr\");
_Static_assert(offsetof(struct uvr_com_release_args, free_attributes) == {rel_free_attrs}, \"uvr_com_release_args.free_attributes\");

_Static_assert(sizeof(struct uvr_com_proxy) == {px_size}, \"uvr_com_proxy size\");
_Static_assert(offsetof(struct uvr_com_proxy, vtbl) == {px_vtbl}, \"uvr_com_proxy.vtbl\");
_Static_assert(offsetof(struct uvr_com_proxy, refs) == {px_refs}, \"uvr_com_proxy.refs\");
_Static_assert(offsetof(struct uvr_com_proxy, iface_id) == {px_iface}, \"uvr_com_proxy.iface_id\");
_Static_assert(offsetof(struct uvr_com_proxy, handle) == {px_handle}, \"uvr_com_proxy.handle\");

_Static_assert(sizeof(struct uvr_com_vtbl_entry) == {entry_size}, \"uvr_com_vtbl_entry size\");
_Static_assert(offsetof(struct uvr_com_vtbl_entry, iface_id) == {entry_iface}, \"uvr_com_vtbl_entry.iface_id\");
_Static_assert(offsetof(struct uvr_com_vtbl_entry, reserved) == {entry_reserved}, \"uvr_com_vtbl_entry.reserved\");
_Static_assert(offsetof(struct uvr_com_vtbl_entry, vtbl) == {entry_vtbl}, \"uvr_com_vtbl_entry.vtbl\");

_Static_assert(sizeof(struct uvr_com_vtbl_table_args) == {table_size}, \"uvr_com_vtbl_table_args size\");
_Static_assert(offsetof(struct uvr_com_vtbl_table_args, entries_ptr) == {table_entries_ptr}, \"uvr_com_vtbl_table_args.entries_ptr\");
_Static_assert(offsetof(struct uvr_com_vtbl_table_args, entry_count) == {table_entry_count}, \"uvr_com_vtbl_table_args.entry_count\");
_Static_assert(offsetof(struct uvr_com_vtbl_table_args, status) == {table_status}, \"uvr_com_vtbl_table_args.status\");
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

pub(crate) fn append_com_types_and_asserts(out: &mut String) -> Result<(), ShimGenError> {
    let xasync_iface_id = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    write!(
        out,
        "
enum uvr_com_invoke_flags {{
    UVR_COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR = {COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR}u,
    UVR_COM_INVOKE_FLAG_HOST_ALLOC_DONE = {COM_INVOKE_FLAG_HOST_ALLOC_DONE}u,
    UVR_COM_INVOKE_FLAG_GUEST_CALL_DONE = {COM_INVOKE_FLAG_GUEST_CALL_DONE}u,
    UVR_COM_INVOKE_FLAG_COM_ALLOC_DONE = {COM_INVOKE_FLAG_COM_ALLOC_DONE}u
}};

enum uvr_com_out_flags {{
    UVR_COM_OUT_FLAG_CALLBACK_HOST_ALLOC = {COM_OUT_FLAG_CALLBACK_HOST_ALLOC}u,
    UVR_COM_OUT_FLAG_CALLBACK_GUEST_CALL = {COM_OUT_FLAG_CALLBACK_GUEST_CALL}u,
    UVR_COM_OUT_FLAG_ENSURE_ASYNC_WORKER = {COM_OUT_FLAG_ENSURE_ASYNC_WORKER}u,
    UVR_COM_OUT_FLAG_CALLBACK_CONTINUE = {COM_OUT_FLAG_CALLBACK_CONTINUE}u,
    UVR_COM_OUT_FLAG_ENSURE_EVENT_WORKER = {COM_OUT_FLAG_ENSURE_EVENT_WORKER}u,
    UVR_COM_OUT_FLAG_CALLBACK_COM_ALLOC = {COM_OUT_FLAG_CALLBACK_COM_ALLOC}u,
    UVR_COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER = {COM_OUT_FLAG_ENSURE_AUDIO_EVENT_WORKER}u
}};

enum uvr_xasync_worker_constants {{
    UVR_XASYNC_WORKER_WAIT_SLOT = {XASYNC_WORKER_WAIT_SLOT}u,
    UVR_COM_IFACE_XASYNC_TASK_QUEUE_API = {xasync_iface_id}u
}};

typedef void *(__stdcall *uvr_xmem_alloc_hook_fn)(uint64_t size, uint64_t attributes);
typedef void (__stdcall *uvr_xmem_free_hook_fn)(void *ptr, uint64_t attributes);

struct uvr_xmem_allocation_hooks {{
    uvr_xmem_alloc_hook_fn alloc_fn;
    uvr_xmem_free_hook_fn free_fn;
}};

struct uvr_com_invoke_args {{
    uint32_t iface_id;
    uint16_t slot;
    uint16_t arg_count;
    uint64_t handle;
    uint64_t args[{MAX_INVOKE_ARGS}];
    uint64_t return_value;
    uint32_t out_com_iface_id;
    uint16_t out_com_arg_index;
    uint16_t out_com_flags;
    uint64_t out_com_handle;
    int32_t status;
    uint32_t flags;
    uint64_t callback_size;
    uint64_t callback_attributes;
    uint64_t callback_result;
    uint64_t callback_fn;
    uint64_t callback_args[{MAX_CALLBACK_ARGS}];
}};

struct uvr_com_release_args {{
    uint32_t iface_id;
    int32_t status;
    uint64_t handle;
    uint64_t free_ptr;
    uint64_t free_attributes;
}};

struct uvr_com_proxy {{
    const void *const *vtbl;
    volatile long refs;
    uint32_t iface_id;
    uint64_t handle;
}};

struct uvr_com_vtbl_entry {{
    uint32_t iface_id;
    uint32_t reserved;
    const void *const *vtbl;
}};

struct uvr_com_vtbl_table_args {{
    uint64_t entries_ptr;
    uint32_t entry_count;
    int32_t status;
}};
"
    )
    .map_err(|source| ShimGenError::Format { source })?;

    append_com_invoke_asserts(out)?;
    append_com_release_and_proxy_asserts(out)
}

pub(crate) fn append_com_refcount_helpers(out: &mut String) -> Result<(), ShimGenError> {
    write!(
        out,
        "
static uint32_t __stdcall uvr_com_add_ref(void *self_ptr) {{
    struct uvr_com_proxy *self = (struct uvr_com_proxy *)self_ptr;
    if (self == NULL) {{
        return 0u;
    }}
    return (uint32_t)__sync_add_and_fetch(&self->refs, 1);
}}

static uint32_t __stdcall uvr_com_release(void *self_ptr) {{
    struct uvr_com_proxy *self = (struct uvr_com_proxy *)self_ptr;
    if (self == NULL) {{
        return 0u;
    }}
    long remaining = __sync_sub_and_fetch(&self->refs, 1);
    if (remaining <= 0) {{
        if (remaining == 0) {{
            uvr_com_send_release(self->iface_id, self->handle);
            HANDLE heap = GetProcessHeap();
            if (heap != NULL) {{
                (void)HeapFree(heap, 0u, self);
            }}
        }}
        return 0u;
    }}
    return (uint32_t)remaining;
}}

static void __stdcall uvr_com_destroy_proxy(void *self_ptr) {{
    struct uvr_com_proxy *self = (struct uvr_com_proxy *)self_ptr;
    if (self == NULL) {{
        return;
    }}
    if (__sync_lock_test_and_set(&self->refs, 0) > 0) {{
        uvr_com_send_release(self->iface_id, self->handle);
        HANDLE heap = GetProcessHeap();
        if (heap != NULL) {{
            (void)HeapFree(heap, 0u, self);
        }}
    }}
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}
