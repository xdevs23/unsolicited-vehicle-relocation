// SPDX-License-Identifier: MIT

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

pub(crate) fn append_clock_redirects(out: &mut String) {
    out.push_str(
        "
struct uvr_import_redirect {
    void *exported;
    void *replacement;
};

struct uvr_clock_function {
    const char *name;
    void *replacement;
};

enum uvr_import_redirect_count {
    UVR_CLOCK_FUNCTIONS = 4,
    UVR_CLOCK_EXPORTERS = 2,
    UVR_IMPORT_REDIRECTS = UVR_CLOCK_FUNCTIONS * UVR_CLOCK_EXPORTERS
};

static const char *const g_clock_exporters[UVR_CLOCK_EXPORTERS] = {
    \"kernel32.dll\",
    \"kernelbase.dll\"
};

static const struct uvr_clock_function g_clock_functions[UVR_CLOCK_FUNCTIONS] = {
    { \"QueryPerformanceCounter\", (void *)(uintptr_t)uvr_guest_query_performance_counter },
    { \"GetTickCount64\", (void *)(uintptr_t)uvr_guest_get_tick_count64 },
    { \"Sleep\", (void *)(uintptr_t)uvr_guest_sleep },
    { \"SleepEx\", (void *)(uintptr_t)uvr_guest_sleep_ex }
};

static struct uvr_import_redirect g_guest_clock_redirects[UVR_IMPORT_REDIRECTS];

static int32_t uvr_resolve_clock_redirects(void) {
    uint32_t function = 0u;
    for (function = 0u; function < UVR_CLOCK_FUNCTIONS; ++function) {
        int32_t resolved = 0;
        uint32_t exporter = 0u;
        for (exporter = 0u; exporter < UVR_CLOCK_EXPORTERS; ++exporter) {
            HMODULE module = GetModuleHandleA(g_clock_exporters[exporter]);
            struct uvr_import_redirect *redirect =
                &g_guest_clock_redirects[function * UVR_CLOCK_EXPORTERS + exporter];
            redirect->exported =
                module == NULL ? NULL : GetProcAddress(module, g_clock_functions[function].name);
            redirect->replacement = g_clock_functions[function].replacement;
            if (redirect->exported != NULL) {
                resolved = 1;
            }
        }
        if (!resolved) {
            return 0;
        }
    }
    return 1;
}
",
    );
}

fn append_import_path_helpers(out: &mut String) {
    out.push_str(
        "
struct uvr_enum_modules_ctx {
    int32_t failed;
};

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
    if (!uvr_resolve_clock_redirects()) {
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

pub(crate) fn append_guest_clock_imports(out: &mut String) {
    append_loader_decls(out);
    append_clock_redirects(out);
    append_import_path_helpers(out);
    append_import_patcher(out);
    append_guest_clock_install(out);
}
