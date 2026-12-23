// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>
#include <uvr_carrier.h>

typedef int(__stdcall *query_counter_fn)(int64_t *out_ticks);
typedef void (*plugin_imports_fn)(
    void **out_counter, void **out_tick_count, void **out_sleep, void **out_sleep_ex
);
typedef void(__stdcall *queued_call_fn)(uintptr_t parameter);

enum wait_result {
    WAIT_IO_COMPLETION = 0xC0
};

struct clock_imports {
    void *counter;
    void *tick_count;
    void *sleep;
    void *sleep_ex;
};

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
__declspec(dllimport) void __stdcall Sleep(uint32_t milliseconds);
__declspec(dllimport) uint32_t __stdcall SleepEx(uint32_t milliseconds, int alertable);
__declspec(dllimport) void *__stdcall GetCurrentThread(void);
__declspec(dllimport) uint32_t __stdcall QueueUserAPC(
    queued_call_fn call, void *thread, uintptr_t parameter
);

static void expect(int condition, uint32_t exit_code) {
    if (!condition) {
        ExitProcess(exit_code);
    }
}

static void expect_plugin_imports(
    const char *path, const struct clock_imports *expected, uint32_t exit_code
) {
    void *plugin = LoadLibraryA(path);
    expect(plugin != NULL, exit_code);
    plugin_imports_fn imports =
        (plugin_imports_fn)(uintptr_t)GetProcAddress(plugin, "clock_plugin_imports");
    expect(imports != NULL, exit_code + 1u);
    struct clock_imports actual = { NULL, NULL, NULL, NULL };
    imports(&actual.counter, &actual.tick_count, &actual.sleep, &actual.sleep_ex);
    expect(actual.counter == expected->counter, exit_code + 2u);
    expect(actual.tick_count == expected->tick_count, exit_code + 3u);
    expect(actual.sleep == expected->sleep, exit_code + 4u);
    expect(actual.sleep_ex == expected->sleep_ex, exit_code + 5u);
}

static void __stdcall count_queued_call(uintptr_t parameter) {
    *(uint32_t *)parameter += 1u;
}

static void expect_guest_sleeps(uint32_t exit_code) {
    int64_t before = 0;
    int64_t after = 0;
    expect(QueryPerformanceCounter(&before), exit_code);
    Sleep(60u);
    expect(QueryPerformanceCounter(&after) && after - before >= 600000, exit_code + 1u);
    expect(QueryPerformanceCounter(&before) && SleepEx(60u, 1) == 0u, exit_code + 2u);
    expect(QueryPerformanceCounter(&after) && after - before >= 600000, exit_code + 3u);

    uint32_t queued_calls = 0u;
    expect(
        QueueUserAPC(count_queued_call, GetCurrentThread(), (uintptr_t)&queued_calls) != 0u,
        exit_code + 4u
    );
    expect(QueryPerformanceCounter(&before), exit_code + 5u);
    expect(SleepEx(60000u, 1) == WAIT_IO_COMPLETION && queued_calls == 1u, exit_code + 6u);
    expect(QueryPerformanceCounter(&after) && after - before < 600000000, exit_code + 7u);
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
    struct clock_imports system = {
        GetProcAddress(kernel32, "QueryPerformanceCounter"),
        GetProcAddress(kernel32, "GetTickCount64"),
        GetProcAddress(kernel32, "Sleep"),
        GetProcAddress(kernel32, "SleepEx")
    };
    struct clock_imports imported = {
        (void *)(uintptr_t)QueryPerformanceCounter,
        (void *)(uintptr_t)GetTickCount64,
        (void *)(uintptr_t)Sleep,
        (void *)(uintptr_t)SleepEx
    };
    expect((imported.counter != system.counter) == redirected, 20u);
    expect((imported.tick_count != system.tick_count) == redirected, 21u);
    expect((imported.sleep != system.sleep) == redirected, 22u);
    expect((imported.sleep_ex != system.sleep_ex) == redirected, 23u);

    expect_plugin_imports("clock-plugin.dll", &imported, 30u);
    expect_plugin_imports("plugins\\clock-plugin.dll", &imported, 40u);
    expect_plugin_imports("..\\clock-outside\\clock-plugin.dll", &system, 50u);

    if (redirected) {
        void *carrier = GetModuleHandleA("uvr_carrier.dll");
        expect(carrier != NULL, 60u);
        (void)FreeLibrary(carrier);
        expect(GetModuleHandleA("uvr_carrier.dll") == carrier, 61u);
        expect_guest_sleeps(80u);
    }

    int64_t before = 0;
    int64_t guest = 0;
    int64_t after = 0;
    query_counter_fn query_system_counter = (query_counter_fn)(uintptr_t)system.counter;
    for (uint32_t i = 0u; i < 100000u; ++i) {
        expect(query_system_counter(&before) && QueryPerformanceCounter(&guest), 70u);
        expect(query_system_counter(&after), 71u);
        expect(before <= guest && guest <= after, 72u);
    }
    expect(!redirected || GetTickCount64() >= (uint64_t)guest / 10000u, 73u);

    int64_t final_raw = 0;
    expect(query_system_counter(&final_raw) && final_raw > 0, 74u);
    write_raw_qpc_line((uint64_t)final_raw);
    ExitProcess(0u);
}
