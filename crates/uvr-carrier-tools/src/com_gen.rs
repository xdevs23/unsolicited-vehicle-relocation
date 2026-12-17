// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::fmt::Write as _;

use uvr_bridge_abi::{
    COM_INTERFACE_SPECS, ComInterfaceId, ComLifetimeModel, ComReturnConvention,
    D3D12_COMMAND_LIST_PROXY_BYTES, HRESULT_E_NOTIMPL, MAX_INVOKE_ARGS,
};

pub(crate) use crate::com_asserts::{append_com_refcount_helpers, append_com_types_and_asserts};
use crate::com_async_worker::{append_allocator_resolvers, append_async_worker_helpers};
use crate::shim_gen::ShimGenError;

fn fmt_err(source: std::fmt::Error) -> ShimGenError {
    ShimGenError::Format { source }
}

fn append_com_lifecycle_helpers(out: &mut String) -> Result<(), ShimGenError> {
    append_allocator_resolvers(out);
    let cmdlist_id = ComInterfaceId::D3D12GraphicsCommandList.as_u32();
    let cmdlist_bytes = D3D12_COMMAND_LIST_PROXY_BYTES;
    write!(
        out,
        "
static void uvr_com_send_release(uint32_t iface_id, uint64_t handle) {{
    if (g_dispatch == NULL || g_handle == 0u || handle == 0u) {{
        return;
    }}
    struct uvr_com_release_args pkt;
    pkt.iface_id = iface_id;
    pkt.status = 0;
    pkt.handle = handle;
    pkt.free_ptr = 0u;
    pkt.free_attributes = 0u;
    NTSTATUS st = g_dispatch(g_handle, UVR_OP_COM_RELEASE, &pkt);
    if (st == 0 && pkt.free_ptr != 0u) {{
        const struct uvr_xmem_allocation_hooks *hooks = uvr_resolve_xmem_hooks();
        if (hooks != NULL && hooks->free_fn != NULL) {{
            hooks->free_fn((void *)(uintptr_t)pkt.free_ptr, pkt.free_attributes);
        }}
    }}
}}

static struct uvr_com_proxy *uvr_com_proxy_create(uint32_t iface_id, uint64_t handle) {{
    if (!uvr_com_ensure_vtables_registered()) {{
        return NULL;
    }}
    const void *const *vtbl = uvr_com_find_vtbl(iface_id);
    if (vtbl == NULL || handle == 0u) {{
        return NULL;
    }}
    HANDLE heap = GetProcessHeap();
    if (heap == NULL) {{
        return NULL;
    }}
    size_t alloc_size = (iface_id == {cmdlist_id}u) ? {cmdlist_bytes}u : sizeof(struct uvr_com_proxy);
    struct uvr_com_proxy *proxy = (struct uvr_com_proxy *)HeapAlloc(heap, UVR_HEAP_ZERO_MEMORY, alloc_size);
    if (proxy == NULL) {{
        return NULL;
    }}
    proxy->vtbl = vtbl;
    proxy->iface_id = iface_id;
    proxy->handle = handle;
    __atomic_store_n(&proxy->refs, 1, __ATOMIC_RELEASE);
    return proxy;
}}

static int32_t uvr_com_write_out_proxy(
    const uint64_t *args,
    uint32_t arg_count,
    uint32_t iface_id,
    uint16_t out_arg_index,
    uint64_t handle,
    struct uvr_com_proxy *reuse_self,
    uint64_t *return_value
) {{
    if (args == NULL || (uint32_t)out_arg_index >= arg_count || out_arg_index >= {MAX_INVOKE_ARGS}u) {{
        if (reuse_self == NULL) {{
            uvr_com_send_release(iface_id, handle);
        }}
        *return_value = 0x80004003ull;
        return 0;
    }}
    uintptr_t slot_addr = (uintptr_t)args[out_arg_index];
    if (slot_addr == 0u || (slot_addr & (sizeof(void *) - 1u)) != 0u) {{
        if (reuse_self == NULL) {{
            uvr_com_send_release(iface_id, handle);
        }}
        *return_value = 0x80004003ull;
        return 0;
    }}
    void **out_slot = (void **)slot_addr;
    if (reuse_self != NULL) {{
        (void)__sync_add_and_fetch(&reuse_self->refs, 1);
        *out_slot = (void *)reuse_self;
        return 1;
    }}
    struct uvr_com_proxy *proxy = uvr_com_proxy_create(iface_id, handle);
    if (proxy == NULL) {{
        uvr_com_send_release(iface_id, handle);
        *out_slot = NULL;
        *return_value = 0x8007000Eull;
        return 0;
    }}
    *out_slot = (void *)proxy;
    return 1;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

fn append_com_invoke_loop(out: &mut String) {
    out.push_str(
        "    NTSTATUS st = g_dispatch(g_handle, UVR_OP_COM_INVOKE, &pkt);
    int32_t host_alloc_attempted = 0;
    int32_t com_alloc_attempted = 0;
    for (;;) {
        if (st == 0 && (pkt.out_com_flags & UVR_COM_OUT_FLAG_ENSURE_ASYNC_WORKER) != 0u) {
            uvr_ensure_async_worker();
        }
        if (st == 0 && (pkt.out_com_flags & UVR_COM_OUT_FLAG_ENSURE_EVENT_WORKER) != 0u) {
            uvr_ensure_event_worker();
        }
        if (st == 0 && (pkt.out_com_flags & UVR_COM_OUT_FLAG_CALLBACK_HOST_ALLOC) != 0u
            && alloc_fn != NULL && host_alloc_attempted == 0) {
            host_alloc_attempted = 1;
            void *allocated = alloc_fn(pkt.callback_size, pkt.callback_attributes);
            pkt.flags = base_flags | UVR_COM_INVOKE_FLAG_HOST_ALLOC_DONE;
            uvr_com_clear_callback_fields(&pkt);
            pkt.callback_result = (uint64_t)(uintptr_t)allocated;
            st = g_dispatch(g_handle, UVR_OP_COM_INVOKE, &pkt);
            continue;
        }
        if (st == 0 && (pkt.out_com_flags & UVR_COM_OUT_FLAG_CALLBACK_COM_ALLOC) != 0u
            && com_alloc_attempted == 0) {
            com_alloc_attempted = 1;
            uvr_co_task_mem_alloc_fn com_alloc_fn = uvr_resolve_co_task_mem_alloc();
            void *allocated = (com_alloc_fn != NULL)
                ? com_alloc_fn((size_t)pkt.callback_size)
                : NULL;
            pkt.flags = base_flags | UVR_COM_INVOKE_FLAG_COM_ALLOC_DONE;
            uvr_com_clear_callback_fields(&pkt);
            pkt.callback_result = (uint64_t)(uintptr_t)allocated;
            st = g_dispatch(g_handle, UVR_OP_COM_INVOKE, &pkt);
            continue;
        }
        if (st == 0 && (pkt.out_com_flags & UVR_COM_OUT_FLAG_CALLBACK_GUEST_CALL) != 0u) {
            uint64_t cb_res = 0u;
            uint64_t cont_token = pkt.callback_attributes;
            uint16_t cont = (uint16_t)(pkt.out_com_flags & UVR_COM_OUT_FLAG_CALLBACK_CONTINUE);
            if (pkt.callback_fn != 0u) {
                cb_res = uvr_invoke_guest_callback(&pkt);
            }
            if (cont != 0u) {
                pkt.flags = base_flags | UVR_COM_INVOKE_FLAG_GUEST_CALL_DONE;
                uvr_com_clear_callback_fields(&pkt);
                pkt.callback_attributes = cont_token;
                pkt.callback_result = cb_res;
                st = g_dispatch(g_handle, UVR_OP_COM_INVOKE, &pkt);
                continue;
            }
            return pkt.return_value;
        }
        break;
    }
",
    );
}

fn append_com_invoke_helper(out: &mut String) -> Result<(), ShimGenError> {
    write!(
        out,
        "
static int32_t uvr_com_is_iunknown(uint32_t iface_id);

static uint64_t uvr_com_invoke_common(
    void *self_ptr,
    uint16_t slot,
    const uint64_t *args,
    uint16_t arg_count
) {{
    struct uvr_com_proxy *self = (struct uvr_com_proxy *)self_ptr;
    if (g_dispatch == NULL || g_handle == 0u || self == NULL) {{
        return 0x{HRESULT_E_NOTIMPL:016x}ull;
    }}
    const struct uvr_xmem_allocation_hooks *hooks = uvr_resolve_xmem_hooks();
    uvr_xmem_alloc_hook_fn alloc_fn = (hooks != NULL) ? hooks->alloc_fn : NULL;
    struct uvr_com_invoke_args pkt;
    uint16_t i = 0u;
    uint16_t copy_count = arg_count < {MAX_INVOKE_ARGS}u ? arg_count : {MAX_INVOKE_ARGS}u;
    uint32_t base_flags = (alloc_fn != NULL) ? UVR_COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR : 0u;
    pkt.iface_id = self->iface_id;
    pkt.slot = slot;
    pkt.arg_count = copy_count;
    pkt.handle = self->handle;
    for (i = 0u; i < {MAX_INVOKE_ARGS}u; ++i) {{
        pkt.args[i] = (args != NULL && i < copy_count) ? args[i] : 0u;
    }}
    pkt.flags = base_flags;
    uvr_com_clear_callback_fields(&pkt);
"
    )
    .map_err(fmt_err)?;
    append_com_invoke_loop(out);
    write!(
        out,
        "    if ((pkt.out_com_flags & UVR_COM_OUT_FLAG_CALLBACK_HOST_ALLOC) != 0u) {{
        return 0x{HRESULT_E_NOTIMPL:016x}ull;
    }}
    if ((pkt.out_com_flags & UVR_COM_OUT_FLAG_CALLBACK_COM_ALLOC) != 0u) {{
        return 0x000000008007000Eull;
    }}
    if (st == 0 && pkt.out_com_handle != 0u) {{
        struct uvr_com_proxy *reuse =
            (slot == 0u && uvr_com_is_iunknown(self->iface_id)
                && pkt.out_com_handle == self->handle
                && pkt.out_com_iface_id == self->iface_id)
                ? self
                : NULL;
        (void)uvr_com_write_out_proxy(
            pkt.args,
            (uint32_t)pkt.arg_count,
            pkt.out_com_iface_id,
            pkt.out_com_arg_index,
            pkt.out_com_handle,
            reuse,
            &pkt.return_value
        );
    }}
    if (st != 0 && pkt.return_value == 0u) {{
        return 0x{HRESULT_E_NOTIMPL:016x}ull;
    }}
    return pkt.return_value;
}}
"
    )
    .map_err(fmt_err)
}

fn com_thunk_name(
    slot: u16,
    argc: u8,
    float_mask: u16,
    return_convention: ComReturnConvention,
) -> String {
    let suffix = match return_convention {
        ComReturnConvention::Scalar => "",
        ComReturnConvention::HiddenPointerAfterThis => "_sret",
        ComReturnConvention::HiddenPointerFirst => "_sret_first",
    };
    if float_mask == 0 {
        format!("uvr_com_thunk_s{slot}_a{argc}{suffix}")
    } else {
        format!("uvr_com_thunk_s{slot}_a{argc}_f{float_mask:x}{suffix}")
    }
}

fn append_com_thunks(out: &mut String) -> Result<(), ShimGenError> {
    let thunk_keys: BTreeSet<(u16, u8, u16, ComReturnConvention)> = COM_INTERFACE_SPECS
        .iter()
        .flat_map(|spec| {
            spec.methods
                .iter()
                .enumerate()
                .filter(move |&(slot_idx, _)| match spec.lifetime {
                    ComLifetimeModel::IUnknown => slot_idx != 1 && slot_idx != 2,
                    ComLifetimeModel::RefCounted => slot_idx != 0 && slot_idx != 1,
                    ComLifetimeModel::DestroySlot(ds) => slot_idx != usize::from(ds),
                })
                .map(move |(slot_idx, method)| {
                    u16::try_from(slot_idx)
                        .map(|slot| {
                            (
                                slot,
                                method.arg_count,
                                method.float_arg_mask,
                                method.return_convention,
                            )
                        })
                        .map_err(|source| ShimGenError::SlotIndexOverflow {
                            interface: spec.name,
                            slot_index: slot_idx,
                            source,
                        })
                })
        })
        .collect::<Result<BTreeSet<_>, _>>()?;

    for &(slot, argc, float_mask, return_convention) in &thunk_keys {
        let name = com_thunk_name(slot, argc, float_mask, return_convention);
        let is_hidden_ptr = return_convention.has_hidden_pointer();
        let head = match return_convention {
            ComReturnConvention::Scalar => "void *self",
            ComReturnConvention::HiddenPointerAfterThis => "void *self, void *ret_ptr",
            ComReturnConvention::HiddenPointerFirst => "void *ret_ptr, void *self",
        };
        write!(out, "\nstatic uint64_t __stdcall {name}({head}").map_err(fmt_err)?;
        for idx in 0..argc {
            let ty = if (float_mask & (1u16 << idx)) != 0 {
                "float"
            } else {
                "uint64_t"
            };
            write!(out, ", {ty} a{idx}").map_err(fmt_err)?;
        }
        out.push_str(") {\n");
        let total_args = u16::from(argc) + u16::from(is_hidden_ptr);
        if total_args == 0 {
            writeln!(
                out,
                "    return uvr_com_invoke_common(self, {slot}u, NULL, 0u);\n}}"
            )
            .map_err(fmt_err)?;
        } else {
            writeln!(out, "    uint64_t raw_args[{total_args}];").map_err(fmt_err)?;
            let arg_offset = usize::from(is_hidden_ptr);
            if is_hidden_ptr {
                writeln!(out, "    raw_args[0] = (uint64_t)(uintptr_t)ret_ptr;")
                    .map_err(fmt_err)?;
            }
            for idx in 0..argc {
                let dst_idx = usize::from(idx) + arg_offset;
                if (float_mask & (1u16 << idx)) != 0 {
                    writeln!(
                        out,
                        "    {{ union {{ float f; uint32_t u; }} conv; conv.f = a{idx}; raw_args[{dst_idx}] = (uint64_t)conv.u; }}"
                    )
                    .map_err(fmt_err)?;
                } else {
                    writeln!(out, "    raw_args[{dst_idx}] = a{idx};").map_err(fmt_err)?;
                }
            }
            if is_hidden_ptr {
                writeln!(
                    out,
                    "    (void)uvr_com_invoke_common(self, {slot}u, raw_args, {total_args}u);\n    return (uint64_t)(uintptr_t)ret_ptr;\n}}"
                )
                .map_err(fmt_err)?;
            } else {
                writeln!(
                    out,
                    "    return uvr_com_invoke_common(self, {slot}u, raw_args, {total_args}u);\n}}"
                )
                .map_err(fmt_err)?;
            }
        }
    }
    Ok(())
}

fn append_com_iunknown_predicate(out: &mut String) -> Result<(), ShimGenError> {
    out.push_str(
        "\nstatic int32_t uvr_com_is_iunknown(uint32_t iface_id) {\n    switch (iface_id) {\n",
    );
    for spec in COM_INTERFACE_SPECS {
        if spec.lifetime == ComLifetimeModel::IUnknown {
            writeln!(out, "        case {}u:", spec.id.as_u32()).map_err(fmt_err)?;
        }
    }
    out.push_str("            return 1;\n        default:\n            return 0;\n    }\n}\n");
    Ok(())
}

fn append_com_vtables(out: &mut String) -> Result<(), ShimGenError> {
    for spec in COM_INTERFACE_SPECS {
        let count = spec.slot_count;
        writeln!(
            out,
            "\nstatic const void *const g_com_vtbl_{}[{count}] = {{",
            spec.name
        )
        .map_err(fmt_err)?;
        for (slot_idx, method) in spec.methods.iter().enumerate() {
            let entry = match (spec.lifetime, slot_idx) {
                (ComLifetimeModel::IUnknown, 1) | (ComLifetimeModel::RefCounted, 0) => {
                    String::from("uvr_com_add_ref")
                }
                (ComLifetimeModel::IUnknown, 2) | (ComLifetimeModel::RefCounted, 1) => {
                    String::from("uvr_com_release")
                }
                (ComLifetimeModel::DestroySlot(ds), idx) if idx == usize::from(ds) => {
                    String::from("uvr_com_destroy_proxy")
                }
                (_, idx) => {
                    let slot =
                        u16::try_from(idx).map_err(|source| ShimGenError::SlotIndexOverflow {
                            interface: spec.name,
                            slot_index: idx,
                            source,
                        })?;
                    com_thunk_name(
                        slot,
                        method.arg_count,
                        method.float_arg_mask,
                        method.return_convention,
                    )
                }
            };
            writeln!(out, "    (const void *)(uintptr_t){entry},").map_err(fmt_err)?;
        }
        out.push_str("};\n");
    }
    Ok(())
}

fn append_com_validator(out: &mut String) -> Result<(), ShimGenError> {
    out.push_str("\nstatic const struct uvr_com_vtbl_entry g_com_vtbl_registry[] = {\n");
    for spec in COM_INTERFACE_SPECS {
        writeln!(
            out,
            "    {{ {}u, 0u, g_com_vtbl_{} }},",
            spec.id.as_u32(),
            spec.name
        )
        .map_err(fmt_err)?;
    }
    let reg_count = COM_INTERFACE_SPECS.len();
    write!(
        out,
        "}};

static int32_t uvr_com_ensure_vtables_registered(void) {{
    if (__atomic_load_n(&g_com_vtbls_registered, __ATOMIC_ACQUIRE) != 0) {{
        return 1;
    }}
    if (g_dispatch == NULL || g_handle == 0u) {{
        return 0;
    }}
    struct uvr_com_vtbl_table_args pkt;
    pkt.entries_ptr = (uint64_t)(uintptr_t)g_com_vtbl_registry;
    pkt.entry_count = {reg_count}u;
    pkt.status = 0;
    NTSTATUS st = g_dispatch(g_handle, UVR_OP_REGISTER_COM_VTABLES, &pkt);
    if (st != 0) {{
        return 0;
    }}
    __atomic_store_n(&g_com_vtbls_registered, 1, __ATOMIC_RELEASE);
    return 1;
}}

static const void *const *uvr_com_find_vtbl(uint32_t iface_id) {{
    size_t i = 0u;
    for (i = 0u; i < {reg_count}u; ++i) {{
        if (g_com_vtbl_registry[i].iface_id == iface_id) {{
            return g_com_vtbl_registry[i].vtbl;
        }}
    }}
    return NULL;
}}

int32_t __stdcall uvr_carrier_validate_com_proxy(
    const void *proxy,
    uint32_t *out_iface_id,
    uint64_t *out_handle
) {{
    if (proxy == NULL || (((uintptr_t)proxy) & (sizeof(void *) - 1u)) != 0u) {{
        return 0;
    }}
    const void *const *vtbl = *(const void *const *const *)proxy;
    size_t i = 0u;
    for (i = 0u; i < {reg_count}u; ++i) {{
        if (g_com_vtbl_registry[i].vtbl == vtbl) {{
            const struct uvr_com_proxy *p = (const struct uvr_com_proxy *)proxy;
            if (p->iface_id != g_com_vtbl_registry[i].iface_id
                || __atomic_load_n(&p->refs, __ATOMIC_ACQUIRE) <= 0
                || p->handle == 0u) {{
                return 0;
            }}
            if (out_iface_id != NULL) {{
                *out_iface_id = p->iface_id;
            }}
            if (out_handle != NULL) {{
                *out_handle = p->handle;
            }}
            return 1;
        }}
    }}
    return 0;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

pub(crate) fn append_com_runtime(out: &mut String) -> Result<(), ShimGenError> {
    append_com_lifecycle_helpers(out)?;
    append_com_refcount_helpers(out)?;
    append_async_worker_helpers(out)?;
    append_com_invoke_helper(out)?;
    append_com_thunks(out)?;
    append_com_iunknown_predicate(out)?;
    append_com_vtables(out)?;
    append_com_validator(out)
}
