// SPDX-License-Identifier: MIT

use std::fmt::Write as _;
use std::mem::{align_of, offset_of, size_of};

use uvr_bridge_abi::{
    GUEST_CLOCK_EPOCH_SLOTS, GUEST_CLOCK_STALL_GRACE_TICKS, GUEST_CLOCK_STALL_SLOWDOWN,
    GUEST_CLOCK_TICKS_PER_MILLISECOND, GuestClockBlock, GuestClockEpochSlot,
    GuestClockRegisterArgs,
};

use crate::shim_gen::ShimGenError;

pub(crate) fn append_guest_clock_types(out: &mut String) -> Result<(), ShimGenError> {
    let slot_size = size_of::<GuestClockEpochSlot>();
    let slot_align = align_of::<GuestClockEpochSlot>();
    let slot_off_gen = offset_of!(GuestClockEpochSlot, slot_gen);
    let slot_off_raw = offset_of!(GuestClockEpochSlot, base_raw);
    let slot_off_guest = offset_of!(GuestClockEpochSlot, base_guest);
    let slot_off_active = offset_of!(GuestClockEpochSlot, stall_active);
    let slot_off_reserved = offset_of!(GuestClockEpochSlot, reserved);

    let block_size = size_of::<GuestClockBlock>();
    let block_align = align_of::<GuestClockBlock>();
    let block_off_active_gen = offset_of!(GuestClockBlock, active_gen);
    let block_off_last_guest = offset_of!(GuestClockBlock, last_guest);
    let block_off_depth = offset_of!(GuestClockBlock, scope_depth);
    let block_off_lock = offset_of!(GuestClockBlock, writer_lock);
    let block_off_slots = offset_of!(GuestClockBlock, slots);

    let args_size = size_of::<GuestClockRegisterArgs>();
    let args_off_ptr = offset_of!(GuestClockRegisterArgs, block_ptr);
    let args_off_enabled = offset_of!(GuestClockRegisterArgs, dilation_enabled);
    let args_off_status = offset_of!(GuestClockRegisterArgs, status);

    write!(
        out,
        "
struct uvr_guest_clock_epoch_slot {{
    uint64_t slot_gen;
    uint64_t base_raw;
    uint64_t base_guest;
    uint32_t stall_active;
    uint32_t reserved;
}};

struct uvr_guest_clock_block {{
    uint64_t active_gen;
    uint64_t last_guest;
    uint32_t scope_depth;
    uint32_t writer_lock;
    struct uvr_guest_clock_epoch_slot slots[{GUEST_CLOCK_EPOCH_SLOTS}];
}} __attribute__((aligned({block_align})));

struct uvr_guest_clock_register_args {{
    uint64_t block_ptr;
    uint32_t dilation_enabled;
    int32_t status;
}};

_Static_assert(sizeof(struct uvr_guest_clock_epoch_slot) == {slot_size}, \"uvr_guest_clock_epoch_slot size\");
_Static_assert(_Alignof(struct uvr_guest_clock_epoch_slot) == {slot_align}, \"uvr_guest_clock_epoch_slot align\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, slot_gen) == {slot_off_gen}, \"uvr_guest_clock_epoch_slot.slot_gen\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, base_raw) == {slot_off_raw}, \"uvr_guest_clock_epoch_slot.base_raw\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, base_guest) == {slot_off_guest}, \"uvr_guest_clock_epoch_slot.base_guest\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, stall_active) == {slot_off_active}, \"uvr_guest_clock_epoch_slot.stall_active\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, reserved) == {slot_off_reserved}, \"uvr_guest_clock_epoch_slot.reserved\");

_Static_assert(sizeof(struct uvr_guest_clock_block) == {block_size}, \"uvr_guest_clock_block size\");
_Static_assert(_Alignof(struct uvr_guest_clock_block) == {block_align}, \"uvr_guest_clock_block align\");
_Static_assert(offsetof(struct uvr_guest_clock_block, active_gen) == {block_off_active_gen}, \"uvr_guest_clock_block.active_gen\");
_Static_assert(offsetof(struct uvr_guest_clock_block, last_guest) == {block_off_last_guest}, \"uvr_guest_clock_block.last_guest\");
_Static_assert(offsetof(struct uvr_guest_clock_block, scope_depth) == {block_off_depth}, \"uvr_guest_clock_block.scope_depth\");
_Static_assert(offsetof(struct uvr_guest_clock_block, writer_lock) == {block_off_lock}, \"uvr_guest_clock_block.writer_lock\");
_Static_assert(offsetof(struct uvr_guest_clock_block, slots) == {block_off_slots}, \"uvr_guest_clock_block.slots\");

_Static_assert(sizeof(struct uvr_guest_clock_register_args) == {args_size}, \"uvr_guest_clock_register_args size\");
_Static_assert(offsetof(struct uvr_guest_clock_register_args, block_ptr) == {args_off_ptr}, \"uvr_guest_clock_register_args.block_ptr\");
_Static_assert(offsetof(struct uvr_guest_clock_register_args, dilation_enabled) == {args_off_enabled}, \"uvr_guest_clock_register_args.dilation_enabled\");
_Static_assert(offsetof(struct uvr_guest_clock_register_args, status) == {args_off_status}, \"uvr_guest_clock_register_args.status\");
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

pub(crate) fn append_guest_clock_reader(out: &mut String) -> Result<(), ShimGenError> {
    let slot_mask = GUEST_CLOCK_EPOCH_SLOTS - 1;
    write!(
        out,
        "
__declspec(dllimport) BOOL __stdcall QueryPerformanceCounter(int64_t *out_ticks);

static struct uvr_guest_clock_block g_guest_clock;

static uint64_t uvr_guest_clock_publish_monotonic(uint64_t candidate) {{
    uint64_t prev = __atomic_load_n(&g_guest_clock.last_guest, __ATOMIC_ACQUIRE);
    while (candidate > prev) {{
        if (__atomic_compare_exchange_n(
                &g_guest_clock.last_guest,
                &prev,
                candidate,
                1,
                __ATOMIC_ACQ_REL,
                __ATOMIC_ACQUIRE)) {{
            return candidate;
        }}
    }}
    return prev;
}}

static uint64_t uvr_guest_clock_ticks(void) {{
    uint32_t attempt = 0u;
    for (attempt = 0u; attempt < 64u; ++attempt) {{
        uint64_t epoch = __atomic_load_n(&g_guest_clock.active_gen, __ATOMIC_ACQUIRE);
        const struct uvr_guest_clock_epoch_slot *slot = &g_guest_clock.slots[epoch & {slot_mask}u];
        uint64_t slot_gen_before = __atomic_load_n(&slot->slot_gen, __ATOMIC_ACQUIRE);
        if (slot_gen_before != epoch) {{
            continue;
        }}
        uint64_t base_raw = __atomic_load_n(&slot->base_raw, __ATOMIC_RELAXED);
        uint64_t base_guest = __atomic_load_n(&slot->base_guest, __ATOMIC_RELAXED);
        uint32_t stall_active = __atomic_load_n(&slot->stall_active, __ATOMIC_RELAXED);
        int64_t sampled = 0;
        (void)QueryPerformanceCounter(&sampled);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint64_t slot_gen_after = __atomic_load_n(&slot->slot_gen, __ATOMIC_ACQUIRE);
        uint64_t epoch_after = __atomic_load_n(&g_guest_clock.active_gen, __ATOMIC_ACQUIRE);
        if (epoch_after != epoch || slot_gen_after != epoch) {{
            continue;
        }}
        uint64_t raw = sampled > 0 ? (uint64_t)sampled : 0u;
        uint64_t elapsed = raw > base_raw ? raw - base_raw : 0u;
        if (stall_active != 0u && elapsed > {GUEST_CLOCK_STALL_GRACE_TICKS}ull) {{
            elapsed = {GUEST_CLOCK_STALL_GRACE_TICKS}ull
                + (elapsed - {GUEST_CLOCK_STALL_GRACE_TICKS}ull) / {GUEST_CLOCK_STALL_SLOWDOWN}ull;
        }}
        uint64_t candidate = base_guest + elapsed;
        if (candidate < base_guest) {{
            candidate = UINT64_MAX;
        }}
        return uvr_guest_clock_publish_monotonic(candidate);
    }}
    return __atomic_load_n(&g_guest_clock.last_guest, __ATOMIC_ACQUIRE);
}}

static BOOL __stdcall uvr_guest_query_performance_counter(int64_t *out_ticks) {{
    *out_ticks = (int64_t)uvr_guest_clock_ticks();
    return 1;
}}

static uint64_t __stdcall uvr_guest_get_tick_count64(void) {{
    return uvr_guest_clock_ticks() / {GUEST_CLOCK_TICKS_PER_MILLISECOND}ull;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

fn append_loader_decls(out: &mut String) {
    out.push_str(
        "
struct uvr_unicode_string {
    uint16_t length;
    uint16_t maximum_length;
    const uint16_t *buffer;
};

struct uvr_loader_entry {
    void *links[6];
    void *dll_base;
    void *entry_point;
    uint32_t size_of_image;
    struct uvr_unicode_string full_dll_name;
};

struct uvr_dll_notification {
    uint32_t flags;
    const struct uvr_unicode_string *full_dll_name;
    const struct uvr_unicode_string *base_dll_name;
    void *dll_base;
    uint32_t size_of_image;
};

struct uvr_import_descriptor {
    uint32_t original_first_thunk;
    uint32_t time_date_stamp;
    uint32_t forwarder_chain;
    uint32_t name;
    uint32_t first_thunk;
};

_Static_assert(offsetof(struct uvr_loader_entry, dll_base) == 48, \"uvr_loader_entry.dll_base\");
_Static_assert(offsetof(struct uvr_loader_entry, full_dll_name) == 72, \"uvr_loader_entry.full_dll_name\");
_Static_assert(offsetof(struct uvr_dll_notification, dll_base) == 24, \"uvr_dll_notification.dll_base\");
_Static_assert(sizeof(struct uvr_import_descriptor) == 20, \"uvr_import_descriptor size\");

enum uvr_loader_constant {
    UVR_DLL_NOTIFICATION_LOADED = 1u,
    UVR_GET_MODULE_HANDLE_EX_FLAG_PIN = 1u,
    UVR_GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS = 4u,
    UVR_IMAGE_DIRECTORY_ENTRY_IMPORT = 1u,
    UVR_PAGE_EXECUTE_READWRITE = 0x40u
};

typedef void (__stdcall *uvr_loader_enum_fn)(
    const struct uvr_loader_entry *entry,
    void *context,
    uint8_t *stop
);
typedef void (__stdcall *uvr_dll_notification_fn)(
    uint32_t reason,
    const struct uvr_dll_notification *data,
    void *context
);
typedef NTSTATUS (__stdcall *ldr_find_entry_for_address_t)(
    const void *address,
    const struct uvr_loader_entry **out_entry
);
typedef NTSTATUS (__stdcall *ldr_enumerate_loaded_modules_t)(
    void *reserved,
    uvr_loader_enum_fn callback,
    void *context
);
typedef NTSTATUS (__stdcall *ldr_register_dll_notification_t)(
    uint32_t flags,
    uvr_dll_notification_fn callback,
    void *context,
    void **out_cookie
);
typedef NTSTATUS (__stdcall *ldr_unregister_dll_notification_t)(void *cookie);
typedef uint8_t (__stdcall *rtl_equal_unicode_string_t)(
    const struct uvr_unicode_string *left,
    const struct uvr_unicode_string *right,
    uint8_t ignore_case
);
typedef void *(__stdcall *rtl_image_directory_entry_to_data_t)(
    HMODULE module,
    uint8_t mapped_as_image,
    uint16_t directory,
    uint32_t *out_size
);

__declspec(dllimport) BOOL __stdcall GetModuleHandleExA(
    DWORD flags,
    const char *module_name,
    HMODULE *out_module
);
__declspec(dllimport) BOOL __stdcall VirtualProtect(
    void *address,
    size_t size,
    DWORD protection,
    DWORD *out_previous
);
",
    );
}

fn append_import_path_helpers(out: &mut String) {
    out.push_str(
        "
struct uvr_import_redirect {
    void *exported;
    void *replacement;
};

struct uvr_enum_modules_ctx {
    int32_t failed;
};

enum uvr_import_redirect_count {
    UVR_IMPORT_REDIRECTS = 4
};

static struct uvr_import_redirect g_guest_clock_redirects[UVR_IMPORT_REDIRECTS];
static struct uvr_unicode_string g_executable_directory;
static HMODULE g_carrier_module = NULL;
static rtl_equal_unicode_string_t g_rtl_equal_unicode_string = NULL;
static rtl_image_directory_entry_to_data_t g_rtl_image_directory_entry_to_data = NULL;

static struct uvr_unicode_string uvr_parent_directory(const struct uvr_unicode_string *path) {
    struct uvr_unicode_string directory = *path;
    while (directory.length >= sizeof(uint16_t)
        && directory.buffer[directory.length / sizeof(uint16_t) - 1u] != (uint16_t)'\\\\') {
        directory.length = (uint16_t)(directory.length - sizeof(uint16_t));
    }
    return directory;
}

static int32_t uvr_is_under_directory(
    const struct uvr_unicode_string *path,
    const struct uvr_unicode_string *directory
) {
    if (path == NULL || path->buffer == NULL || directory->length == 0u
        || path->length < directory->length) {
        return 0;
    }
    struct uvr_unicode_string prefix;
    prefix.length = directory->length;
    prefix.maximum_length = directory->length;
    prefix.buffer = path->buffer;
    return g_rtl_equal_unicode_string(&prefix, directory, 1u) != 0u;
}
",
    );
}

fn append_import_patcher(out: &mut String) {
    append_import_path_helpers(out);
    out.push_str(
        "
static int32_t uvr_redirect_import_slot(void **slot) {
    void *imported = __atomic_load_n(slot, __ATOMIC_RELAXED);
    uint32_t i = 0u;
    for (i = 0u; i < UVR_IMPORT_REDIRECTS; ++i) {
        if (g_guest_clock_redirects[i].exported == NULL
            || g_guest_clock_redirects[i].exported != imported) {
            continue;
        }
        DWORD previous = 0u;
        if (!VirtualProtect(slot, sizeof(*slot), UVR_PAGE_EXECUTE_READWRITE, &previous)) {
            return 0;
        }
        __atomic_store_n(slot, g_guest_clock_redirects[i].replacement, __ATOMIC_RELEASE);
        DWORD restored = 0u;
        if (!VirtualProtect(slot, sizeof(*slot), previous, &restored)) {
            return 0;
        }
        return 1;
    }
    return 1;
}

static int32_t uvr_redirect_module_clock_imports(
    HMODULE module,
    const struct uvr_unicode_string *full_dll_name
) {
    if (module == g_carrier_module
        || !uvr_is_under_directory(full_dll_name, &g_executable_directory)) {
        return 1;
    }
    uint32_t import_bytes = 0u;
    const struct uvr_import_descriptor *import =
        (const struct uvr_import_descriptor *)g_rtl_image_directory_entry_to_data(
            module,
            1u,
            UVR_IMAGE_DIRECTORY_ENTRY_IMPORT,
            &import_bytes
        );
    if (import == NULL) {
        return 1;
    }
    for (; import->name != 0u && import->first_thunk != 0u; ++import) {
        void **slot = (void **)((uintptr_t)module + import->first_thunk);
        for (; __atomic_load_n(slot, __ATOMIC_RELAXED) != NULL; ++slot) {
            if (!uvr_redirect_import_slot(slot)) {
                return 0;
            }
        }
    }
    return 1;
}

static void __stdcall uvr_on_module_enumerated(
    const struct uvr_loader_entry *entry,
    void *context,
    uint8_t *stop
) {
    struct uvr_enum_modules_ctx *ctx = (struct uvr_enum_modules_ctx *)context;
    if (!uvr_redirect_module_clock_imports(entry->dll_base, &entry->full_dll_name)) {
        ctx->failed = 1;
        *stop = 1u;
        return;
    }
    *stop = 0u;
}

static void __stdcall uvr_on_dll_notification(
    uint32_t reason,
    const struct uvr_dll_notification *data,
    void *context
) {
    (void)context;
    if (reason == UVR_DLL_NOTIFICATION_LOADED) {
        (void)uvr_redirect_module_clock_imports(data->dll_base, data->full_dll_name);
    }
}
",
    );
}

fn append_guest_clock_install(out: &mut String) {
    out.push_str(
        "
static uint32_t uvr_add_clock_redirects(HMODULE exporter, struct uvr_import_redirect *redirects) {
    if (exporter == NULL) {
        return 0u;
    }
    uint32_t added = 0u;
    redirects[0].exported = (void *)GetProcAddress(exporter, \"QueryPerformanceCounter\");
    redirects[0].replacement = (void *)(uintptr_t)uvr_guest_query_performance_counter;
    if (redirects[0].exported != NULL) {
        added += 1u;
    }
    redirects[1].exported = (void *)GetProcAddress(exporter, \"GetTickCount64\");
    redirects[1].replacement = (void *)(uintptr_t)uvr_guest_get_tick_count64;
    if (redirects[1].exported != NULL) {
        added += 1u;
    }
    return added;
}

static int32_t uvr_install_guest_clock(HMODULE carrier, HMODULE ntdll) {
    ldr_find_entry_for_address_t find_entry =
        (ldr_find_entry_for_address_t)(void *)GetProcAddress(ntdll, \"LdrFindEntryForAddress\");
    ldr_enumerate_loaded_modules_t enumerate_modules =
        (ldr_enumerate_loaded_modules_t)(void *)GetProcAddress(ntdll, \"LdrEnumerateLoadedModules\");
    ldr_register_dll_notification_t register_notification =
        (ldr_register_dll_notification_t)(void *)GetProcAddress(ntdll, \"LdrRegisterDllNotification\");
    ldr_unregister_dll_notification_t unregister_notification =
        (ldr_unregister_dll_notification_t)(void *)GetProcAddress(ntdll, \"LdrUnregisterDllNotification\");
    g_rtl_equal_unicode_string =
        (rtl_equal_unicode_string_t)(void *)GetProcAddress(ntdll, \"RtlEqualUnicodeString\");
    g_rtl_image_directory_entry_to_data =
        (rtl_image_directory_entry_to_data_t)(void *)GetProcAddress(ntdll, \"RtlImageDirectoryEntryToData\");
    if (find_entry == NULL || enumerate_modules == NULL || register_notification == NULL
        || unregister_notification == NULL || g_rtl_equal_unicode_string == NULL
        || g_rtl_image_directory_entry_to_data == NULL) {
        return 0;
    }
    const struct uvr_loader_entry *executable_entry = NULL;
    const struct uvr_loader_entry *ntdll_entry = NULL;
    if (find_entry(GetModuleHandleA(NULL), &executable_entry) != 0
        || find_entry(ntdll, &ntdll_entry) != 0) {
        return 0;
    }
    g_executable_directory = uvr_parent_directory(&executable_entry->full_dll_name);
    struct uvr_unicode_string system_directory = uvr_parent_directory(&ntdll_entry->full_dll_name);
    if (g_executable_directory.length == 0u
        || uvr_is_under_directory(&executable_entry->full_dll_name, &system_directory)) {
        return 0;
    }
    HMODULE pinned = NULL;
    if (!GetModuleHandleExA(
            UVR_GET_MODULE_HANDLE_EX_FLAG_PIN | UVR_GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            (const char *)carrier,
            &pinned)
        || pinned != carrier) {
        return 0;
    }
    g_carrier_module = carrier;
    uint32_t added = 0u;
    added += uvr_add_clock_redirects(GetModuleHandleA(\"kernel32.dll\"), &g_guest_clock_redirects[0]);
    added += uvr_add_clock_redirects(GetModuleHandleA(\"kernelbase.dll\"), &g_guest_clock_redirects[2]);
    if (added == 0u) {
        return 0;
    }
    void *cookie = NULL;
    if (register_notification(0u, uvr_on_dll_notification, NULL, &cookie) != 0) {
        return 0;
    }
    struct uvr_enum_modules_ctx enum_ctx;
    enum_ctx.failed = 0;
    if (enumerate_modules(NULL, uvr_on_module_enumerated, &enum_ctx) != 0 || enum_ctx.failed != 0) {
        (void)unregister_notification(cookie);
        return 0;
    }
    return 1;
}

static int32_t uvr_query_guest_clock_enabled(void) {
    struct uvr_guest_clock_register_args pkt;
    pkt.block_ptr = 0u;
    pkt.dilation_enabled = 0u;
    pkt.status = 0;
    NTSTATUS st = g_dispatch(g_handle, UVR_OP_REGISTER_GUEST_CLOCK, &pkt);
    return st == 0 && pkt.dilation_enabled != 0u;
}

static int32_t uvr_commit_guest_clock(void) {
    struct uvr_guest_clock_register_args pkt;
    pkt.block_ptr = (uint64_t)(uintptr_t)&g_guest_clock;
    pkt.dilation_enabled = 0u;
    pkt.status = 0;
    NTSTATUS st = g_dispatch(g_handle, UVR_OP_REGISTER_GUEST_CLOCK, &pkt);
    return st == 0 && pkt.dilation_enabled != 0u;
}
",
    );
}

pub(crate) fn append_guest_clock_runtime(out: &mut String) -> Result<(), ShimGenError> {
    append_guest_clock_reader(out)?;
    append_loader_decls(out);
    append_import_patcher(out);
    append_guest_clock_install(out);
    Ok(())
}
