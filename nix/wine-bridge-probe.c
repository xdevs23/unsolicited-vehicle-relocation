// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <uvr_carrier.h>

__declspec(dllimport) void __stdcall ExitProcess(uint32_t code);
__declspec(dllimport) uint64_t __stdcall XMemVirtualAlloc(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4);
__declspec(dllimport) uint64_t __stdcall XMemAllocatePhysicalPages(uint64_t a0, uint64_t a1, uint64_t a2);
__declspec(dllimport) uint64_t __stdcall XMemMapPhysicalPages(uint64_t a0, uint64_t a1, uint64_t a2);
__declspec(dllimport) uint64_t __stdcall XMemFreePhysicalPages(uint64_t a0, uint64_t a1);
__declspec(dllimport) uint64_t __stdcall XMemTransferMemory(uint64_t a0, uint64_t a1);
__declspec(dllimport) uint64_t __stdcall XMemGetWorkingSetStatistics(uint64_t a0, uint64_t a1);
__declspec(dllimport) uint64_t __stdcall XMemFree(uint64_t a0, uint64_t a1);
__declspec(dllimport) uint64_t __stdcall XMemIsToolsMemAvailable(void);
__declspec(dllimport) uint64_t __stdcall DStorageGetFactory(const void *riid, void **ppv);
__declspec(dllimport) uint64_t __stdcall XGSuggestSwizzleMode(const void *desc, uint32_t flags, uint32_t *out_mode);
__declspec(dllimport) uint64_t __stdcall XGCreateTextureComputer(const void *desc, void **ppv);

void test_gameinput_and_user_hle(void);
void test_audio_hle(void);
void test_d3d12_hle(void);

struct test_guid {
    uint32_t data1;
    uint16_t data2;
    uint16_t data3;
    uint8_t data4[8];
};

struct test_queue_desc {
    uint64_t source_type;
    uint16_t capacity;
    int8_t priority;
    uint8_t pad0;
    uint32_t pad1;
    uint64_t name_ptr;
    uint64_t device_ptr;
};

struct test_request {
    uint64_t options;
    uint64_t source_file;
    uint64_t source_offset;
    uint32_t source_size;
    uint32_t source_pad;
    uint64_t dest_buffer;
    uint32_t dest_size;
    uint32_t dest_reserved[7];
    uint32_t uncompressed_size;
    uint32_t uncompressed_pad;
    uint64_t cancellation_tag;
    uint64_t name_ptr;
};

struct test_file_info {
    uint32_t file_attributes;
    uint32_t creation_time_low;
    uint32_t creation_time_high;
    uint32_t last_access_time_low;
    uint32_t last_access_time_high;
    uint32_t last_write_time_low;
    uint32_t last_write_time_high;
    uint32_t volume_serial_number;
    uint32_t file_size_high;
    uint32_t file_size_low;
    uint32_t number_of_links;
    uint32_t file_index_high;
    uint32_t file_index_low;
};

struct test_xg_desc {
    uint32_t dimension;
    uint32_t pad0;
    uint64_t alignment;
    uint64_t width;
    uint32_t height;
    uint16_t depth_or_array_size;
    uint16_t mip_levels;
    uint32_t dxgi_format;
    uint32_t sample_count;
    uint32_t sample_quality;
    uint32_t layout;
    uint32_t flags;
    uint32_t pad1;
};

_Static_assert(sizeof(struct test_xg_desc) == 56u, "test_xg_desc size");

struct com_obj {
    const void *const *vtbl;
};

typedef uint32_t (__stdcall *fn_add_ref)(void *self);
typedef uint32_t (__stdcall *fn_release)(void *self);
typedef uint64_t (__stdcall *fn_create_queue)(void *self, const struct test_queue_desc *desc, const void *riid, void **ppv);
typedef uint64_t (__stdcall *fn_open_file)(void *self, const uint16_t *path, const void *riid, void **ppv);
typedef uint64_t (__stdcall *fn_create_status)(void *self, uint32_t cap, const char *name, const void *riid, void **ppv);
typedef uint64_t (__stdcall *fn_get_file_info)(void *self, struct test_file_info *info);
typedef void (__stdcall *fn_enqueue_request)(void *self, const struct test_request *req);
typedef void (__stdcall *fn_enqueue_status)(void *self, void *status_arr, uint32_t index);
typedef void (__stdcall *fn_submit)(void *self);
typedef void (__stdcall *fn_close)(void *self);
typedef uint64_t (__stdcall *fn_is_complete)(void *self, uint32_t index);
typedef uint64_t (__stdcall *fn_get_hresult)(void *self, uint32_t index);
typedef uint64_t (__stdcall *fn_xg_u64_noarg)(void *self);
typedef uint64_t (__stdcall *fn_xg_copy_subresource)(
    void *self,
    void *dst,
    uint32_t plane,
    uint32_t subresource,
    const void *src,
    uint64_t row_pitch,
    uint64_t slice_pitch
);
typedef uint64_t (__stdcall *fn_xg_copy_from_subresource)(
    void *self,
    void *dst,
    uint32_t plane,
    uint32_t subresource,
    uint32_t flags,
    const void *src,
    uint64_t row_pitch,
    uint64_t slice_pitch
);

static void test_dstorage_com_io_uring(void) {
    static const struct test_guid iid_factory = {
        0x6924EA0Cu, 0xC3CDu, 0x4826u, { 0xB1u, 0x0Au, 0xF6u, 0x4Fu, 0x4Eu, 0xD9u, 0x27u, 0xC1u }
    };
    static const struct test_guid iid_queue = {
        0xCFDBD83Fu, 0x9E06u, 0x4FDAu, { 0x8Eu, 0xA5u, 0x69u, 0x04u, 0x21u, 0x37u, 0xF4u, 0x9Bu }
    };
    static const struct test_guid iid_file = {
        0x5DE95E7Bu, 0x955Au, 0x4868u, { 0xA7u, 0x3Cu, 0x24u, 0x3Bu, 0x29u, 0xF4u, 0xB8u, 0xDAu }
    };
    static const struct test_guid iid_status = {
        0x82397587u, 0x7CD5u, 0x453Bu, { 0xA0u, 0x2Eu, 0x31u, 0x37u, 0x9Bu, 0xD6u, 0x46u, 0x56u }
    };
    static const uint16_t payload_path[] = {
        'i', 'o', '_', 'p', 'a', 'y', 'l', 'o', 'a', 'd', '.', 'b', 'i', 'n', 0
    };

    void *factory_raw = (void *)0;
    if (DStorageGetFactory(&iid_factory, &factory_raw) != 0u || factory_raw == (void *)0) {
        ExitProcess(30u);
    }

    uint32_t iface_id = 0u;
    uint64_t handle = 0u;
    if (uvr_carrier_validate_com_proxy(factory_raw, &iface_id, &handle) != 1 || iface_id != 1u || handle == 0u) {
        ExitProcess(31u);
    }
    const void *fake_vtbl[3] = { (void *)0, (void *)0, (void *)0 };
    struct com_obj fake_obj = { fake_vtbl };
    if (uvr_carrier_validate_com_proxy(&fake_obj, &iface_id, &handle) != 0) {
        ExitProcess(32u);
    }

    struct com_obj *factory = (struct com_obj *)factory_raw;
    if (((fn_add_ref)(uintptr_t)factory->vtbl[1])(factory) != 2u) {
        ExitProcess(33u);
    }
    if (((fn_release)(uintptr_t)factory->vtbl[2])(factory) != 1u) {
        ExitProcess(34u);
    }

    void *file_raw = (void *)0;
    if (((fn_open_file)(uintptr_t)factory->vtbl[4])(factory, payload_path, &iid_file, &file_raw) != 0u || file_raw == (void *)0) {
        ExitProcess(35u);
    }
    struct com_obj *file = (struct com_obj *)file_raw;
    struct test_file_info finfo;
    finfo.file_size_high = 99u;
    finfo.file_size_low = 0u;
    if (((fn_get_file_info)(uintptr_t)file->vtbl[4])(file, &finfo) != 0u || finfo.file_size_high != 0u || finfo.file_size_low != 48u) {
        ExitProcess(36u);
    }

    struct test_queue_desc qdesc;
    qdesc.source_type = 0u;
    qdesc.capacity = 128u;
    qdesc.priority = 0;
    qdesc.pad0 = 0u;
    qdesc.pad1 = 0u;
    qdesc.name_ptr = 0u;
    qdesc.device_ptr = 0u;
    void *queue_raw = (void *)0;
    if (((fn_create_queue)(uintptr_t)factory->vtbl[3])(factory, &qdesc, &iid_queue, &queue_raw) != 0u || queue_raw == (void *)0) {
        ExitProcess(37u);
    }
    struct com_obj *queue = (struct com_obj *)queue_raw;

    void *status_raw = (void *)0;
    if (((fn_create_status)(uintptr_t)factory->vtbl[5])(factory, 1u, (const char *)0, &iid_status, &status_raw) != 0u || status_raw == (void *)0) {
        ExitProcess(38u);
    }
    struct com_obj *status = (struct com_obj *)status_raw;

    uint8_t out_buf[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        out_buf[i] = 0u;
    }
    struct test_request req;
    req.options = 0u;
    req.source_file = (uint64_t)(uintptr_t)file;
    req.source_offset = 8u;
    req.source_size = 32u;
    req.source_pad = 0u;
    req.dest_buffer = (uint64_t)(uintptr_t)out_buf;
    req.dest_size = 32u;
    for (uint32_t i = 0u; i < 7u; ++i) {
        req.dest_reserved[i] = 0u;
    }
    req.uncompressed_size = 32u;
    req.uncompressed_pad = 0u;
    req.cancellation_tag = 0x1234u;
    req.name_ptr = 0u;

    ((fn_enqueue_request)(uintptr_t)queue->vtbl[3])(queue, &req);
    ((fn_enqueue_status)(uintptr_t)queue->vtbl[4])(queue, status, 0u);
    ((fn_submit)(uintptr_t)queue->vtbl[6])(queue);

    while (((fn_is_complete)(uintptr_t)status->vtbl[3])(status, 0u) == 0u) {
    }
    if (((fn_get_hresult)(uintptr_t)status->vtbl[4])(status, 0u) != 0u) {
        ExitProcess(40u);
    }
    ((fn_close)(uintptr_t)queue->vtbl[8])(queue);

    static const char expected[] = "UVR_IO_URING_COM_BRIDGE_OK_2026!";
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (out_buf[i] != (uint8_t)expected[i]) {
            ExitProcess(41u);
        }
    }

    if (((fn_release)(uintptr_t)queue->vtbl[2])(queue) != 0u) {
        ExitProcess(42u);
    }
    if (((fn_release)(uintptr_t)status->vtbl[2])(status) != 0u) {
        ExitProcess(43u);
    }
    if (((fn_release)(uintptr_t)file->vtbl[2])(file) != 0u) {
        ExitProcess(44u);
    }
    if (((fn_release)(uintptr_t)factory->vtbl[2])(factory) != 0u) {
        ExitProcess(45u);
    }
}

static void test_xg_texture_swizzle(void) {
    static uint8_t src_linear[32u * 16u * 4u];
    static uint8_t dst_linear[32u * 16u * 4u];
    static uint8_t tiled_buf[65536u];

    struct test_xg_desc desc;
    desc.dimension = 3u;
    desc.pad0 = 0u;
    desc.alignment = 0u;
    desc.width = 32u;
    desc.height = 16u;
    desc.depth_or_array_size = 1u;
    desc.mip_levels = 1u;
    desc.dxgi_format = 28u;
    desc.sample_count = 1u;
    desc.sample_quality = 0u;
    desc.layout = 0u;
    desc.flags = 0x1u;
    desc.pad1 = 0u;

    uint32_t suggested = 0u;
    if (XGSuggestSwizzleMode(&desc, 0u, &suggested) != 0u || suggested != (0x100u | 26u)) {
        ExitProcess(50u);
    }
    desc.layout = suggested;

    void *comp_raw = (void *)0;
    if (XGCreateTextureComputer(&desc, &comp_raw) != 0u || comp_raw == (void *)0) {
        ExitProcess(51u);
    }

    uint32_t iface_id = 0u;
    uint64_t handle = 0u;
    if (uvr_carrier_validate_com_proxy(comp_raw, &iface_id, &handle) != 1 || iface_id != 5u || handle == 0u) {
        ExitProcess(52u);
    }

    struct com_obj *comp = (struct com_obj *)comp_raw;
    uint64_t res_size = ((fn_xg_u64_noarg)(uintptr_t)comp->vtbl[3])(comp);
    uint64_t res_align = ((fn_xg_u64_noarg)(uintptr_t)comp->vtbl[4])(comp);
    if (res_size != 65536u || res_align != 65536u) {
        ExitProcess(53u);
    }

    for (uint32_t i = 0u; i < 32u * 16u * 4u; ++i) {
        src_linear[i] = (uint8_t)((i * 37u + (i >> 5) + 0x5Au) & 0xFFu);
        dst_linear[i] = 0u;
    }
    for (uint32_t i = 0u; i < 65536u; ++i) {
        tiled_buf[i] = 0u;
    }

    if (((fn_xg_copy_subresource)(uintptr_t)comp->vtbl[8])(
            comp, tiled_buf, 0u, 0u, src_linear, 32u * 4u, 0u
        ) != 0u) {
        ExitProcess(54u);
    }
    if (((fn_xg_copy_from_subresource)(uintptr_t)comp->vtbl[9])(
            comp, dst_linear, 0u, 0u, 0u, tiled_buf, 32u * 4u, 0u
        ) != 0u) {
        ExitProcess(55u);
    }

    uint32_t differed_in_tiled = 0u;
    for (uint32_t i = 0u; i < 32u * 16u * 4u; ++i) {
        if (dst_linear[i] != src_linear[i]) {
            ExitProcess(56u);
        }
        if (tiled_buf[i] != src_linear[i]) {
            differed_in_tiled = 1u;
        }
    }
    if (differed_in_tiled == 0u) {
        ExitProcess(57u);
    }

    if (((fn_release)(uintptr_t)comp->vtbl[1])(comp) != 0u) {
        ExitProcess(58u);
    }
}

void __stdcall mainCRTStartup(void) {
    uint32_t abi_version = 0u;
    uint32_t loaded_modules = 99u;
    if (uvr_carrier_query_health(&abi_version, &loaded_modules) != 0) {
        ExitProcess(10u);
    }
    if (abi_version != UVR_BRIDGE_ABI_VERSION || loaded_modules != 14u) {
        ExitProcess(11u);
    }

    uint64_t va = XMemVirtualAlloc(0u, 0x10000u, 0x3000u, 0u, 4u);
    if (va == 0u) {
        ExitProcess(12u);
    }
    volatile uint32_t *va_ptr = (volatile uint32_t *)(uintptr_t)va;
    *va_ptr = 0xCAFEBABEu;
    if (*va_ptr != 0xCAFEBABEu) {
        ExitProcess(13u);
    }
    (void)XMemFree(va, 0u);

    uint64_t page_count = 1u;
    uint64_t pfn = 0u;
    if (XMemAllocatePhysicalPages(0u, (uint64_t)(uintptr_t)&page_count, (uint64_t)(uintptr_t)&pfn) != 1u) {
        ExitProcess(14u);
    }
    if (page_count != 1u || pfn < 16u || (pfn & 0xFu) != 0u) {
        ExitProcess(15u);
    }

    uint64_t alias1 = XMemVirtualAlloc(0u, 0x10000u, 0x00402000u, 0u, 4u);
    uint64_t alias2 = XMemVirtualAlloc(0u, 0x10000u, 0x00402000u, 0u, 4u);
    if (alias1 == 0u || alias2 == 0u || alias1 == alias2) {
        ExitProcess(16u);
    }
    if (XMemMapPhysicalPages(alias1, 1u, (uint64_t)(uintptr_t)&pfn) != alias1) {
        ExitProcess(17u);
    }
    if (XMemMapPhysicalPages(alias2, 1u, (uint64_t)(uintptr_t)&pfn) != alias2) {
        ExitProcess(18u);
    }

    volatile uint32_t *p1 = (volatile uint32_t *)(uintptr_t)alias1;
    volatile uint32_t *p2 = (volatile uint32_t *)(uintptr_t)alias2;
    p1[0] = 0xCAFEBABEu;
    if (p2[0] != 0xCAFEBABEu) {
        ExitProcess(19u);
    }
    p2[64] = 0x13579BDFu;
    if (p1[64] != 0x13579BDFu) {
        ExitProcess(20u);
    }

    if (XMemMapPhysicalPages(alias1, 1u, 0u) != alias1) {
        ExitProcess(21u);
    }
    if (XMemMapPhysicalPages(alias2, 1u, 0u) != alias2) {
        ExitProcess(22u);
    }
    (void)XMemFree(alias1, 0u);
    (void)XMemFree(alias2, 0u);
    if (XMemFreePhysicalPages(1u, (uint64_t)(uintptr_t)&pfn) != 1u) {
        ExitProcess(23u);
    }

    uint64_t large_va = XMemVirtualAlloc(0u, 0x200000u, 0x40402000u, 0x21u, 0x2004u);
    if (large_va == 0u || (large_va & 0x1FFFFFu) != 0u) {
        ExitProcess(25u);
    }
    uint64_t pool_count = 1u;
    uint64_t pool_pfn = 0u;
    if (XMemAllocatePhysicalPages(0x40000380u, (uint64_t)(uintptr_t)&pool_count, (uint64_t)(uintptr_t)&pool_pfn) != 1u ||
        pool_count != 1u || pool_pfn < 512u || (pool_pfn & 0x1FFu) != 0u) {
        ExitProcess(26u);
    }
    if (XMemMapPhysicalPages(large_va, 1u, (uint64_t)(uintptr_t)&pool_pfn) != large_va) {
        ExitProcess(27u);
    }
    volatile uint32_t *lp = (volatile uint32_t *)(uintptr_t)large_va;
    *lp = 0x5A5AA5A5u;
    if (*lp != 0x5A5AA5A5u) {
        ExitProcess(28u);
    }
    if (XMemMapPhysicalPages(large_va, 1u, 0u) != large_va) {
        ExitProcess(29u);
    }
    (void)XMemFree(large_va, 0u);
    if (XMemFreePhysicalPages(1u, (uint64_t)(uintptr_t)&pool_pfn) != 1u) {
        ExitProcess(60u);
    }
    if (XMemTransferMemory(0u, 0x10000u) != 1u) {
        ExitProcess(61u);
    }
    uint64_t ws_stats[15];
    for (uint32_t i = 0u; i < 15u; ++i) {
        ws_stats[i] = 0u;
    }
    if (XMemGetWorkingSetStatistics(1u, (uint64_t)(uintptr_t)ws_stats) != 1u ||
        ws_stats[0] != 1u || ws_stats[2] == 0u || ws_stats[3] > ws_stats[2]) {
        ExitProcess(62u);
    }

    if (XMemIsToolsMemAvailable() != 0u) {
        ExitProcess(24u);
    }
    test_dstorage_com_io_uring();
    test_xg_texture_swizzle();
    test_gameinput_and_user_hle();
    test_audio_hle();
    test_d3d12_hle();
    ExitProcess(0u);
}
