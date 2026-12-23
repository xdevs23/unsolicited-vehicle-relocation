// SPDX-License-Identifier: MIT
#include <stdint.h>

__declspec(dllimport) int __stdcall QueryPerformanceCounter(int64_t *out_ticks);
__declspec(dllimport) uint64_t __stdcall GetTickCount64(void);

int __stdcall DllMain(void *module, uint32_t reason, void *reserved) {
    (void)module;
    (void)reason;
    (void)reserved;
    return 1;
}

__declspec(dllexport) void clock_plugin_imports(void **out_counter, void **out_tick_count) {
    *out_counter = (void *)(uintptr_t)QueryPerformanceCounter;
    *out_tick_count = (void *)(uintptr_t)GetTickCount64;
}
