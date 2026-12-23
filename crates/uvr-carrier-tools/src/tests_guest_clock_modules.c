// SPDX-License-Identifier: MIT

enum fake_module_shape {
    FAKE_MODULES = 2,
    FAKE_EXPORTS = 4
};

struct fake_module {
    const char *name;
    int loaded;
    const char *missing_export;
    char exports[FAKE_EXPORTS];
};

static const char *const g_fake_export_names[FAKE_EXPORTS] = {
    "QueryPerformanceCounter",
    "GetTickCount64",
    "Sleep",
    "SleepEx"
};

static struct fake_module g_fake_modules[FAKE_MODULES] = {
    { "kernel32.dll", 1, NULL, { 0 } },
    { "kernelbase.dll", 1, NULL, { 0 } }
};

static HMODULE GetModuleHandleA(const char *name) {
    for (size_t i = 0u; i < FAKE_MODULES; ++i) {
        if (g_fake_modules[i].loaded && strcmp(g_fake_modules[i].name, name) == 0) {
            return &g_fake_modules[i];
        }
    }
    return NULL;
}

static FARPROC GetProcAddress(HMODULE handle, const char *name) {
    struct fake_module *module = handle;
    if (module->missing_export != NULL && strcmp(module->missing_export, name) == 0) {
        return NULL;
    }
    for (size_t i = 0u; i < FAKE_EXPORTS; ++i) {
        if (strcmp(g_fake_export_names[i], name) == 0) {
            return &module->exports[i];
        }
    }
    return NULL;
}
