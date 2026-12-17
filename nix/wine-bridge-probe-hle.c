// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>
#include <uvr_carrier.h>

__declspec(dllimport) void __stdcall ExitProcess(uint32_t code);
__declspec(dllimport) uint64_t __stdcall GameInputCreate(void **out_gi);
__declspec(dllimport) uint64_t __stdcall RegisterAppStateChangeNotification(
    uint64_t callback,
    uint64_t context,
    uint64_t *registration
);
__declspec(dllimport) void __stdcall UnregisterAppStateChangeNotification(uint64_t registration);
__declspec(dllimport) uint64_t __stdcall RegisterAppConstrainedChangeNotification(
    uint64_t callback,
    uint64_t context,
    uint64_t *registration
);
__declspec(dllimport) void __stdcall UnregisterAppConstrainedChangeNotification(
    uint64_t registration
);
__declspec(dllimport) uint64_t __stdcall AcpHalCreate(void **out_hal);
__declspec(dllimport) uint64_t __stdcall AcpHalAllocateShapeContexts(void *desc);
__declspec(dllimport) uint64_t __stdcall AcpHalReleaseShapeContexts(void *desc);
__declspec(dllimport) uint64_t __stdcall ApuCreateHeap(uint32_t cached_bytes, uint32_t non_cached_bytes);
__declspec(dllimport) uint64_t __stdcall ApuAlloc(
    uint64_t *out_va,
    uint32_t *out_phys,
    uint32_t size_bytes,
    uint32_t align_bytes
);
__declspec(dllimport) uint64_t __stdcall ApuFree(uint64_t va);
__declspec(dllimport) uint64_t __stdcall ApuMapVirtualAddress(uint64_t va);
__declspec(dllimport) uint64_t __stdcall ApuMapApuAddress(uint64_t apu_addr);
__declspec(dllimport) uint64_t __stdcall ApuIsVirtualAddressValid(uint64_t va, uint32_t size_bytes);
__declspec(dllimport) uint64_t __stdcall XApuConnect(
    const void *in_params,
    void *out_params,
    uint64_t *out_handle
);
__declspec(dllimport) uint64_t __stdcall XApuDisconnect(uint64_t handle);
__declspec(dllimport) uint64_t __stdcall XApuEnqueueCommand(
    uint64_t handle,
    const void *cmd_id,
    const void *payload
);
__declspec(dllimport) uint64_t __stdcall XApuGetResultCount(uint64_t handle, uint32_t *out_count);
__declspec(dllimport) uint64_t __stdcall XApuDequeueResult(uint64_t handle, void *out_result);
__declspec(dllimport) uint64_t __stdcall XDspConnectWithMaximumStreamLimit(
    uint64_t a0,
    uint64_t a1,
    uint32_t max_streams,
    uint64_t cb,
    uint64_t ctx,
    uint64_t *out_handle
);
__declspec(dllimport) uint64_t __stdcall XDspDisconnect(uint64_t handle);
__declspec(dllimport) uint64_t __stdcall XDspActivate(
    uint64_t dsp_handle,
    const void *desc,
    uint64_t *out_status_va,
    uint64_t *out_stream
);
__declspec(dllimport) uint64_t __stdcall XDspDeactivate(uint64_t stream_handle);
__declspec(dllimport) uint64_t __stdcall XDspSubmitCommand(
    uint64_t stream_handle,
    const void *cmd,
    uint32_t *out_ticket
);
__declspec(dllimport) uint64_t __stdcall XAudio2Create(void **out_xa2, uint32_t flags, uint32_t processor);

struct com_obj {
    const void *const *vtbl;
};

struct test_xapu_connect_in {
    uint32_t process;
    uint32_t streams;
    uint32_t commands_per_stream;
    uint32_t memory;
    uint32_t frames_per_output;
    uint32_t options;
};

struct test_xapu_connect_out {
    uint64_t memory;
    uint64_t result_event;
};

struct test_xapu_cmd_id {
    uint32_t kind;
    uint32_t stream;
    uint32_t sequence;
    uint32_t options;
    uint64_t context;
};

struct test_xapu_result {
    struct test_xapu_cmd_id id;
    uint32_t status;
    uint32_t state;
    uint64_t extra[6];
};

struct __attribute__((packed)) test_wfx {
    uint16_t format_tag;
    uint16_t channels;
    uint32_t samples_per_sec;
    uint32_t avg_bytes_per_sec;
    uint16_t block_align;
    uint16_t bits_per_sample;
    uint16_t cb_size;
};

struct __attribute__((packed)) test_xaudio2_buffer {
    uint32_t flags;
    uint32_t audio_bytes;
    uint64_t audio_data;
    uint32_t play_begin;
    uint32_t play_length;
    uint32_t loop_begin;
    uint32_t loop_length;
    uint32_t loop_count;
    uint64_t context;
};

struct __attribute__((packed)) test_voice_state {
    uint64_t current_buffer_context;
    uint32_t buffers_queued;
    uint64_t samples_played;
};

struct __attribute__((packed)) test_filter_params {
    uint32_t filter_type;
    float frequency;
    float one_over_q;
};

_Static_assert(sizeof(struct test_wfx) == 18, "WAVEFORMATEX must be 18 bytes packed");
_Static_assert(offsetof(struct test_wfx, cb_size) == 16, "WAVEFORMATEX.cbSize offset");
_Static_assert(sizeof(struct test_xaudio2_buffer) == 44, "XAUDIO2_BUFFER must be 44 bytes packed");
_Static_assert(offsetof(struct test_xaudio2_buffer, context) == 36, "XAUDIO2_BUFFER.pContext offset");
_Static_assert(sizeof(struct test_voice_state) == 20, "XAUDIO2_VOICE_STATE must be 20 bytes packed");
_Static_assert(offsetof(struct test_voice_state, buffers_queued) == 8, "XAUDIO2_VOICE_STATE.BuffersQueued offset");
_Static_assert(offsetof(struct test_voice_state, samples_played) == 12, "XAUDIO2_VOICE_STATE.SamplesPlayed offset");
_Static_assert(sizeof(struct test_filter_params) == 12, "XAUDIO2_FILTER_PARAMETERS must be 12 bytes packed");

typedef uint32_t (__stdcall *fn_release)(void *self);
typedef uint64_t (__stdcall *fn_gi_timestamp)(void *self);
typedef uint64_t (__stdcall *fn_gi_get_current_reading)(
    void *self,
    uint32_t input_kind,
    void *device,
    void **out_reading
);
typedef uint64_t (__stdcall *fn_gi_reg_reading_cb)(
    void *self,
    void *device,
    uint32_t input_kind,
    float threshold,
    void *context,
    void *cb,
    uint64_t *out_token
);
typedef void (__stdcall *fn_gi_stop_cb)(void *self, uint64_t token);
typedef uint64_t (__stdcall *fn_gi_unreg_cb)(void *self, uint64_t token, uint64_t timeout_us);
typedef uint64_t (__stdcall *fn_xa2_create_master)(
    void *self,
    void **out_voice,
    uint32_t channels,
    uint32_t rate,
    uint32_t flags,
    void *dev_id,
    void *fx,
    uint32_t category
);
typedef uint64_t (__stdcall *fn_xa2_create_source)(
    void *self,
    void **out_voice,
    const struct test_wfx *wfx,
    uint32_t flags,
    float max_freq_ratio,
    void *cb,
    void *sends,
    void *fx
);
typedef uint64_t (__stdcall *fn_voice_get_fx_params)(
    void *self,
    uint32_t index,
    void *params,
    uint32_t byte_size
);
typedef void (__stdcall *fn_voice_get_filter)(void *self, struct test_filter_params *out_params);
typedef uint64_t (__stdcall *fn_voice_set_vol)(void *self, float volume, uint32_t op_set);
typedef void (__stdcall *fn_voice_get_vol)(void *self, float *out_vol);
typedef void (__stdcall *fn_voice_destroy)(void *self);
typedef uint64_t (__stdcall *fn_master_channel_mask)(void *self, uint32_t *out_mask);
typedef uint64_t (__stdcall *fn_src_start_stop)(void *self, uint32_t flags, uint32_t op_set);
typedef uint64_t (__stdcall *fn_src_submit)(void *self, const struct test_xaudio2_buffer *buf, void *wma);
typedef uint64_t (__stdcall *fn_src_flush)(void *self);
typedef void (__stdcall *fn_src_get_state)(void *self, struct test_voice_state *out_state, uint32_t flags);

static void __stdcall dummy_reading_callback(
    uint64_t token,
    void *context,
    void *reading,
    int32_t has_overrun
) {
    (void)token;
    (void)context;
    (void)reading;
    (void)has_overrun;
}

void test_gameinput_and_user_hle(void) {
    void *gi_raw = (void *)0;
    if (GameInputCreate(&gi_raw) != 0u || gi_raw == (void *)0) {
        ExitProcess(60u);
    }
    uint32_t iface_id = 0u;
    uint64_t handle = 0u;
    if (uvr_carrier_validate_com_proxy(gi_raw, &iface_id, &handle) != 1 || iface_id != 6u || handle == 0u) {
        ExitProcess(61u);
    }
    struct com_obj *gi = (struct com_obj *)gi_raw;
    if (((fn_gi_timestamp)(uintptr_t)gi->vtbl[3])(gi) == 0u) {
        ExitProcess(62u);
    }

    void *reading_raw = (void *)(uintptr_t)0xDEADu;
    uint64_t kb_hr = ((fn_gi_get_current_reading)(uintptr_t)gi->vtbl[4])(gi, 0x00000002u, (void *)0, &reading_raw);
    if (kb_hr != 0x838A0003ull || reading_raw != (void *)0) {
        ExitProcess(63u);
    }

    reading_raw = (void *)(uintptr_t)0xBEEFu;
    uint64_t gp_hr = ((fn_gi_get_current_reading)(uintptr_t)gi->vtbl[4])(gi, 0x00040000u, (void *)0, &reading_raw);
    if (gp_hr == 0u) {
        if (reading_raw == (void *)0
            || uvr_carrier_validate_com_proxy(reading_raw, &iface_id, &handle) != 1
            || iface_id != 7u) {
            ExitProcess(64u);
        }
        struct com_obj *reading = (struct com_obj *)reading_raw;
        if (((fn_release)(uintptr_t)reading->vtbl[2])(reading) != 0u) {
            ExitProcess(65u);
        }
    } else if (gp_hr != 0x838A0003ull || reading_raw != (void *)0) {
        ExitProcess(66u);
    }

    uint64_t cb_token = 0u;
    if (((fn_gi_reg_reading_cb)(uintptr_t)gi->vtbl[8])(
            gi, (void *)0, 0x00040000u, 0.25f, (void *)0, (void *)0, &cb_token
        ) != 0x80070057ull) {
        ExitProcess(67u);
    }
    if (((fn_gi_reg_reading_cb)(uintptr_t)gi->vtbl[8])(
            gi, (void *)0, 0x00040000u, 0.25f, (void *)0, (void *)(uintptr_t)dummy_reading_callback, &cb_token
        ) != 0u || cb_token == 0u) {
        ExitProcess(68u);
    }
    ((fn_gi_stop_cb)(uintptr_t)gi->vtbl[12])(gi, cb_token);
    if (((fn_gi_unreg_cb)(uintptr_t)gi->vtbl[13])(gi, cb_token, 0u) != 1u) {
        ExitProcess(69u);
    }
    if (((fn_release)(uintptr_t)gi->vtbl[2])(gi) != 0u) {
        ExitProcess(71u);
    }

    uint64_t reg1 = 0u;
    uint64_t reg2 = 0u;
    if (RegisterAppStateChangeNotification(0x1000u, 0x2000u, &reg1) != 0u || reg1 == 0u) {
        ExitProcess(72u);
    }
    if (RegisterAppConstrainedChangeNotification(0x3000u, 0x4000u, &reg2) != 0u || reg2 == 0u || reg1 == reg2) {
        ExitProcess(73u);
    }
    UnregisterAppStateChangeNotification(reg1);
    UnregisterAppConstrainedChangeNotification(reg2);
}

struct test_shape_contexts {
    uint32_t counts[6];
    uint64_t virtual_ptrs[6];
    uint32_t apu_addrs[6];
};

_Static_assert(sizeof(struct test_shape_contexts) == 96u, "test_shape_contexts size");

void test_audio_hle(void) {
    void *hal_raw = (void *)0;
    struct test_shape_contexts shape_desc;
    for (uint32_t i = 0u; i < 6u; ++i) {
        shape_desc.counts[i] = 0u;
        shape_desc.virtual_ptrs[i] = 0u;
        shape_desc.apu_addrs[i] = 0u;
    }
    shape_desc.counts[0] = 2u;
    if (AcpHalCreate(&hal_raw) != 0u || hal_raw == (void *)0) {
        ExitProcess(80u);
    }
    if (AcpHalAllocateShapeContexts(&shape_desc) != 0u
        || shape_desc.virtual_ptrs[0] == 0u
        || AcpHalReleaseShapeContexts(&shape_desc) != 0u
        || shape_desc.virtual_ptrs[0] != 0u) {
        ExitProcess(81u);
    }
    if (ApuCreateHeap(65536u, 65536u) != 0u) {
        ExitProcess(82u);
    }
    uint64_t va = 0u;
    uint32_t phys = 0u;
    if (ApuAlloc(&va, &phys, 4096u, 256u) != 0u || va == 0u || (va & 255u) != 0u || phys == 0u || (phys & 255u) != 0u) {
        ExitProcess(83u);
    }
    volatile uint32_t *apu_mem = (volatile uint32_t *)(uintptr_t)va;
    *apu_mem = 0xA0D10BEEu;
    if (*apu_mem != 0xA0D10BEEu) {
        ExitProcess(84u);
    }
    if (ApuIsVirtualAddressValid(va, 4096u) != 1u || ApuIsVirtualAddressValid(0x1234u, 64u) != 0u) {
        ExitProcess(85u);
    }
    if (ApuMapVirtualAddress(va) != (uint64_t)phys
        || ApuMapApuAddress((uint64_t)phys) != va
        || ApuMapVirtualAddress(va + 128u) != (uint64_t)phys + 128u
        || ApuMapApuAddress((uint64_t)phys + 128u) != va + 128u) {
        ExitProcess(86u);
    }
    if (ApuFree(va) != 0u) {
        ExitProcess(87u);
    }

    uint64_t xapu = 0u;
    struct test_xapu_connect_in xapu_in = { 2u, 1u, 4u, 65536u, 960u, 0u };
    struct test_xapu_connect_out xapu_out = { 0u, 0u };
    struct test_xapu_cmd_id xapu_cmd = { 4u, 0u, 1u, 0u, 0x1122u };
    struct test_xapu_result xapu_res;
    xapu_res.status = 99u;
    xapu_res.state = 99u;
    xapu_res.id.context = 0u;
    uint32_t xapu_count = 0u;
    if (XApuConnect(&xapu_in, &xapu_out, &xapu) != 0u || xapu == 0u || xapu_out.memory == 0u) {
        ExitProcess(88u);
    }
    if (XApuEnqueueCommand(xapu, &xapu_cmd, (const void *)0) != 0u
        || XApuGetResultCount(xapu, &xapu_count) != 1u || xapu_count != 0u) {
        ExitProcess(89u);
    }
    if (XApuDequeueResult(xapu, &xapu_res) != 0u
        || xapu_res.status != 0u || xapu_res.id.context != 0x1122u) {
        ExitProcess(90u);
    }
    if (XApuDisconnect(xapu) != 0u) {
        ExitProcess(91u);
    }

    uint64_t xdsp = 0u;
    uint64_t xdsp_desc = 1u;
    uint64_t xdsp_status = 0u;
    uint64_t xdsp_stream = 0u;
    uint64_t xdsp_cmd = 0x3344u;
    uint32_t xdsp_ticket = 0u;
    if (XDspConnectWithMaximumStreamLimit(0u, 0u, 16u, 0u, 0u, &xdsp) != 0u || xdsp == 0u) {
        ExitProcess(92u);
    }
    if (XDspActivate(xdsp, &xdsp_desc, &xdsp_status, &xdsp_stream) != 0u
        || xdsp_stream == 0u || xdsp_status == 0u
        || XDspSubmitCommand(xdsp_stream, &xdsp_cmd, &xdsp_ticket) != 0u || xdsp_ticket != 1u
        || XDspDeactivate(xdsp_stream) != 0u || XDspDisconnect(xdsp) != 0u) {
        ExitProcess(93u);
    }

    void *xa2_raw = (void *)0;
    if (XAudio2Create(&xa2_raw, 0u, 0u) != 0u || xa2_raw == (void *)0) {
        ExitProcess(94u);
    }
    uint32_t iface_id = 0u;
    uint64_t handle = 0u;
    if (uvr_carrier_validate_com_proxy(xa2_raw, &iface_id, &handle) != 1 || iface_id != 8u || handle == 0u) {
        ExitProcess(95u);
    }
    struct com_obj *xa2 = (struct com_obj *)xa2_raw;

    void *master_raw = (void *)0;
    if (((fn_xa2_create_master)(uintptr_t)xa2->vtbl[7])(
            xa2, &master_raw, 2u, 48000u, 0u, (void *)0, (void *)0, 0u
        ) != 0u || master_raw == (void *)0) {
        ExitProcess(96u);
    }
    if (uvr_carrier_validate_com_proxy(master_raw, &iface_id, &handle) != 1 || iface_id != 9u || handle == 0u) {
        ExitProcess(97u);
    }
    struct com_obj *master = (struct com_obj *)master_raw;
    if (((fn_voice_set_vol)(uintptr_t)master->vtbl[12])(master, 0.5f, 0u) != 0u) {
        ExitProcess(98u);
    }
    float got_vol = 0.0f;
    ((fn_voice_get_vol)(uintptr_t)master->vtbl[13])(master, &got_vol);
    if (got_vol < 0.49f || got_vol > 0.51f) {
        ExitProcess(99u);
    }
    uint32_t ch_mask = 0u;
    if (((fn_master_channel_mask)(uintptr_t)master->vtbl[19])(master, &ch_mask) != 0u || ch_mask != 0x3u) {
        ExitProcess(107u);
    }
    if (((fn_voice_get_fx_params)(uintptr_t)master->vtbl[7])(master, 0u, (void *)0, 0u) != 0x88960001ull) {
        ExitProcess(108u);
    }
    struct test_filter_params filt;
    filt.filter_type = 99u;
    filt.frequency = 0.0f;
    filt.one_over_q = 0.0f;
    ((fn_voice_get_filter)(uintptr_t)master->vtbl[9])(master, &filt);
    if (filt.filter_type != 0u || filt.frequency < 0.99f || filt.one_over_q < 0.99f) {
        ExitProcess(109u);
    }

    struct test_wfx wfx;
    wfx.format_tag = 1u;
    wfx.channels = 2u;
    wfx.samples_per_sec = 48000u;
    wfx.avg_bytes_per_sec = 192000u;
    wfx.block_align = 4u;
    wfx.bits_per_sample = 16u;
    wfx.cb_size = 0u;
    void *src_raw = (void *)0;
    if (((fn_xa2_create_source)(uintptr_t)xa2->vtbl[5])(
            xa2, &src_raw, &wfx, 0u, 2.0f, (void *)0, (void *)0, (void *)0
        ) != 0u || src_raw == (void *)0) {
        ExitProcess(100u);
    }
    if (uvr_carrier_validate_com_proxy(src_raw, &iface_id, &handle) != 1 || iface_id != 10u || handle == 0u) {
        ExitProcess(101u);
    }
    struct com_obj *src = (struct com_obj *)src_raw;

    static const uint8_t pcm[4096] = { 0 };
    struct test_xaudio2_buffer xbuf;
    xbuf.flags = 0u;
    xbuf.audio_bytes = 4096u;
    xbuf.audio_data = (uint64_t)(uintptr_t)pcm;
    xbuf.play_begin = 0u;
    xbuf.play_length = 0u;
    xbuf.loop_begin = 0u;
    xbuf.loop_length = 0u;
    xbuf.loop_count = 0u;
    xbuf.context = 0xABCDu;
    if (((fn_src_submit)(uintptr_t)src->vtbl[21])(src, &xbuf, (void *)0) != 0u) {
        ExitProcess(102u);
    }
    struct __attribute__((packed)) {
        struct test_voice_state state;
        uint32_t canary;
    } state_guard;
    state_guard.state.current_buffer_context = 0u;
    state_guard.state.buffers_queued = 99u;
    state_guard.state.samples_played = 99u;
    state_guard.canary = 0x5A5A5A5Au;
    ((fn_src_get_state)(uintptr_t)src->vtbl[25])(src, &state_guard.state, 0u);
    if (state_guard.canary != 0x5A5A5A5Au
        || state_guard.state.buffers_queued != 1u
        || state_guard.state.samples_played != 0u
        || state_guard.state.current_buffer_context != 0xABCDu) {
        ExitProcess(104u);
    }
    if (((fn_src_start_stop)(uintptr_t)src->vtbl[19])(src, 0u, 0u) != 0u) {
        ExitProcess(103u);
    }
    if (((fn_src_flush)(uintptr_t)src->vtbl[22])(src) != 0u
        || ((fn_src_start_stop)(uintptr_t)src->vtbl[20])(src, 0u, 0u) != 0u) {
        ExitProcess(105u);
    }
    ((fn_src_get_state)(uintptr_t)src->vtbl[25])(src, &state_guard.state, 0u);
    if (state_guard.canary != 0x5A5A5A5Au || state_guard.state.buffers_queued != 0u) {
        ExitProcess(110u);
    }
    ((fn_voice_destroy)(uintptr_t)src->vtbl[18])(src);
    ((fn_voice_destroy)(uintptr_t)master->vtbl[18])(master);
    if (((fn_release)(uintptr_t)xa2->vtbl[2])(xa2) != 0u) {
        ExitProcess(106u);
    }
}
