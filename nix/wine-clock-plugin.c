// SPDX-License-Identifier: MIT
#include <stdint.h>

__declspec(dllimport) int __stdcall QueryPerformanceCounter(int64_t *out_ticks);
__declspec(dllimport) uint64_t __stdcall GetTickCount64(void);
__declspec(dllimport) void __stdcall Sleep(uint32_t milliseconds);
__declspec(dllimport) uint32_t __stdcall SleepEx(uint32_t milliseconds, int alertable);

int __stdcall DllMain(void *module, uint32_t reason, void *reserved) {
    (void)module;
    (void)reason;
    (void)reserved;
    return 1;
}

__declspec(dllexport) void clock_plugin_imports(
    void **out_counter, void **out_tick_count, void **out_sleep, void **out_sleep_ex
) {
    *out_counter = (void *)(uintptr_t)QueryPerformanceCounter;
    *out_tick_count = (void *)(uintptr_t)GetTickCount64;
    *out_sleep = (void *)(uintptr_t)Sleep;
    *out_sleep_ex = (void *)(uintptr_t)SleepEx;
}
