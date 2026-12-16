// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <uvr_carrier.h>

__declspec(dllimport) void __stdcall ExitProcess(uint32_t code);
__declspec(dllimport) void *__stdcall GetStdHandle(uint32_t std_handle);
__declspec(dllimport) void *__stdcall GetModuleHandleA(const char *module_name);
__declspec(dllimport) int32_t __stdcall WriteFile(
    void *handle,
    const void *buffer,
    uint32_t bytes_to_write,
    uint32_t *bytes_written,
    void *overlapped
);
__declspec(dllimport) int32_t __stdcall GetSystemMetrics(int32_t index);

static uint32_t append_text(char *dst, const char *text) {
    uint32_t count = 0u;
    while (text[count] != '\0') {
        dst[count] = text[count];
        count += 1u;
    }
    return count;
}

static uint32_t append_u32(char *dst, uint32_t value) {
    char digits[10];
    uint32_t count = 0u;
    if (value == 0u) {
        dst[0] = '0';
        return 1u;
    }
    while (value > 0u) {
        digits[count++] = (char)('0' + (value % 10u));
        value /= 10u;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        dst[i] = digits[count - 1u - i];
    }
    return count;
}

static int32_t write_stdout(const char *buf, uint32_t len) {
    uint32_t written = 0u;
    void *stdout_handle = GetStdHandle(0xFFFFFFF5u);
    if (stdout_handle == (void *)0 || stdout_handle == (void *)(uintptr_t)(intptr_t)-1) {
        return 0;
    }
    return WriteFile(stdout_handle, buf, len, &written, (void *)0) != 0 && written == len;
}

void __stdcall mainCRTStartup(void) {
    uint32_t abi_version = 0u;
    uint32_t loaded_modules = 0u;
    if (uvr_carrier_query_health(&abi_version, &loaded_modules) != 0) {
        ExitProcess(10u);
    }
    if (abi_version != UVR_BRIDGE_ABI_VERSION) {
        ExitProcess(11u);
    }

    int32_t screen_width = GetSystemMetrics(0);
    int32_t screen_height = GetSystemMetrics(1);
    void *wayland_drv = GetModuleHandleA("winewayland.drv");

    char out[128];
    uint32_t pos = 0u;
    pos += append_text(out + pos, "uvr-carrier: abi=");
    pos += append_u32(out + pos, abi_version);
    pos += append_text(out + pos, " modules=");
    pos += append_u32(out + pos, loaded_modules);
    pos += append_text(out + pos, "\n");

    if (wayland_drv == (void *)0 || screen_width <= 0 || screen_height <= 0) {
        pos += append_text(out + pos, "wine-wayland: inactive\n");
        (void)write_stdout(out, pos);
        ExitProcess(12u);
    }

    pos += append_text(out + pos, "wine-wayland: active ");
    pos += append_u32(out + pos, (uint32_t)screen_width);
    pos += append_text(out + pos, "x");
    pos += append_u32(out + pos, (uint32_t)screen_height);
    pos += append_text(out + pos, "\n");

    if (!write_stdout(out, pos)) {
        ExitProcess(13u);
    }
    ExitProcess(0u);
}
