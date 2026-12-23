// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>
#include <uvr_carrier.h>

typedef int(__stdcall *query_counter_fn)(int64_t *out_ticks);
typedef void (*plugin_imports_fn)(void **out_counter, void **out_tick_count);

__declspec(dllimport) void __stdcall ExitProcess(uint32_t code);
__declspec(dllimport) void *__stdcall GetModuleHandleA(const char *name);
__declspec(dllimport) void *__stdcall LoadLibraryA(const char *name);
__declspec(dllimport) int __stdcall FreeLibrary(void *module);
__declspec(dllimport) void *__stdcall GetProcAddress(void *module, const char *name);
__declspec(dllimport) void *__stdcall GetStdHandle(uint32_t std_handle);
__declspec(dllimport) int __stdcall WriteFile(
    void *handle,
    const void *buffer,
    uint32_t bytes_to_write,
    uint32_t *bytes_written,
    void *overlapped
);
__declspec(dllimport) uint32_t __stdcall GetEnvironmentVariableA(
    const char *name, char *buffer, uint32_t size
);
__declspec(dllimport) int __stdcall QueryPerformanceCounter(int64_t *out_ticks);
__declspec(dllimport) uint64_t __stdcall GetTickCount64(void);

static void expect(int condition, uint32_t exit_code) {
    if (!condition) {
        ExitProcess(exit_code);
    }
}

static void expect_plugin_imports(
    const char *path, void *counter, void *tick_count, uint32_t exit_code
) {
    void *plugin = LoadLibraryA(path);
    expect(plugin != NULL, exit_code);
    plugin_imports_fn imports =
        (plugin_imports_fn)(uintptr_t)GetProcAddress(plugin, "clock_plugin_imports");
    expect(imports != NULL, exit_code + 1u);
    void *plugin_counter = NULL;
    void *plugin_tick_count = NULL;
    imports(&plugin_counter, &plugin_tick_count);
    expect(plugin_counter == counter, exit_code + 2u);
    expect(plugin_tick_count == tick_count, exit_code + 3u);
}

static void write_raw_qpc_line(uint64_t value) {
    static const char prefix[] = "RAW_QPC=";
    char buf[40];
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        buf[pos++] = prefix[i];
    }
    char digits[24];
    uint32_t dlen = 0u;
    if (value == 0u) {
        digits[dlen++] = '0';
    } else {
        while (value > 0u) {
            digits[dlen++] = (char)('0' + (value % 10u));
            value /= 10u;
        }
    }
    while (dlen > 0u) {
        buf[pos++] = digits[--dlen];
    }
    buf[pos++] = '\n';
    uint32_t written = 0u;
    void *stdout_handle = GetStdHandle(0xFFFFFFF5u);
    (void)WriteFile(stdout_handle, buf, pos, &written, NULL);
}

void __stdcall mainCRTStartup(void) {
    uint32_t abi_version = 0u;
    uint32_t loaded_modules = 0u;
    expect(uvr_carrier_query_health(&abi_version, &loaded_modules) == 0, 10u);

    char disable_flag[8];
    int redirected = GetEnvironmentVariableA("UVR_DISABLE_STALL_CLOCK", disable_flag, 8u) == 0u;
    void *kernel32 = GetModuleHandleA("kernel32.dll");
    void *system_counter = GetProcAddress(kernel32, "QueryPerformanceCounter");
    void *system_tick_count = GetProcAddress(kernel32, "GetTickCount64");
    void *counter = (void *)(uintptr_t)QueryPerformanceCounter;
    void *tick_count = (void *)(uintptr_t)GetTickCount64;
    expect((counter != system_counter) == redirected, 20u);
    expect((tick_count != system_tick_count) == redirected, 21u);

    expect_plugin_imports("clock-plugin.dll", counter, tick_count, 30u);
    expect_plugin_imports("plugins\\clock-plugin.dll", counter, tick_count, 35u);
    expect_plugin_imports("..\\clock-outside\\clock-plugin.dll", system_counter, system_tick_count, 40u);

    if (redirected) {
        void *carrier = GetModuleHandleA("uvr_carrier.dll");
        expect(carrier != NULL, 45u);
        (void)FreeLibrary(carrier);
        expect(GetModuleHandleA("uvr_carrier.dll") == carrier, 46u);
    }

    int64_t before = 0;
    int64_t guest = 0;
    int64_t after = 0;
    query_counter_fn query_system_counter = (query_counter_fn)(uintptr_t)system_counter;
    for (uint32_t i = 0u; i < 100000u; ++i) {
        expect(query_system_counter(&before) && QueryPerformanceCounter(&guest), 50u);
        expect(query_system_counter(&after), 51u);
        expect(before <= guest && guest <= after, 52u);
    }
    expect(!redirected || GetTickCount64() >= (uint64_t)guest / 10000u, 53u);

    int64_t final_raw = 0;
    expect(query_system_counter(&final_raw) && final_raw > 0, 54u);
    write_raw_qpc_line((uint64_t)final_raw);
    ExitProcess(0u);
}
