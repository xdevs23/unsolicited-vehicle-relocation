// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>
#include <uvr_carrier.h>

__declspec(dllimport) void __stdcall ExitProcess(uint32_t code);
__declspec(dllimport) void *__stdcall CreateEventW(void *sec, int32_t manual, int32_t init, const uint16_t *name);
__declspec(dllimport) uint32_t __stdcall WaitForSingleObject(void *handle, uint32_t timeout_ms);
__declspec(dllimport) int32_t __stdcall CloseHandle(void *handle);

__declspec(dllimport) uint64_t __stdcall D3D12ConfigureVirtualMemoryX(const void *config);
__declspec(dllimport) uint64_t __stdcall D3D12XboxCreateDevice(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
__declspec(dllimport) uint64_t __stdcall D3D12SerializeVersionedRootSignature(
    const void *desc, void **out_blob, void **out_error_blob
);
__declspec(dllimport) uint64_t __stdcall D3D12CreateRootSignatureDeserializer(
    const void *src_data, uint64_t src_bytes, const void *riid, void **out_deser
);
void test_d3d12_pso_telemetry(void *dev_raw, void *queue_raw, void *alloc_raw);

struct d3d12_com_obj {
    const void *const *vtbl;
};

struct d3d12_guid {
    uint32_t data1;
    uint16_t data2;
    uint16_t data3;
    uint8_t data4[8];
};

struct d3d12_luid {
    uint32_t low_part;
    int32_t high_part;
};

struct d3d12_heap_properties {
    uint32_t heap_type;
    uint32_t cpu_page_property;
    uint32_t memory_pool_preference;
    uint32_t creation_node_mask;
    uint32_t visible_node_mask;
};

struct d3d12_resource_desc {
    uint32_t dimension;
    uint32_t pad0;
    uint64_t alignment;
    uint64_t width;
    uint32_t height;
    uint16_t depth_or_array_size;
    uint16_t mip_levels;
    uint32_t format;
    uint32_t sample_count;
    uint32_t sample_quality;
    uint32_t layout;
    uint32_t flags;
    uint32_t pad1;
};

struct d3d12_resource_desc1 {
    uint32_t dimension;
    uint32_t pad0;
    uint64_t alignment;
    uint64_t width;
    uint32_t height;
    uint16_t depth_or_array_size;
    uint16_t mip_levels;
    uint32_t format;
    uint32_t sample_count;
    uint32_t sample_quality;
    uint32_t layout;
    uint32_t flags;
    uint32_t mip_width;
    uint32_t mip_height;
    uint32_t mip_depth;
};

struct d3d12_descriptor_heap_desc {
    uint32_t heap_type;
    uint32_t num_descriptors;
    uint32_t flags;
    uint32_t node_mask;
};

struct d3d12_command_queue_desc {
    uint32_t queue_type;
    int32_t priority;
    uint32_t flags;
    uint32_t node_mask;
};

struct d3d12_handle64 {
    uint64_t ptr;
};

struct d3d12_resource_barrier {
    uint32_t barrier_type;
    uint32_t flags;
    uint64_t resource;
    uint32_t subresource;
    uint32_t state_before;
    uint32_t state_after;
    uint32_t pad0;
};

struct d3d12_root_param {
    uint32_t param_type;
    uint32_t pad0;
    uint32_t shader_register;
    uint32_t register_space;
    uint32_t num_32bit_values;
    uint32_t pad_val;
    uint32_t shader_visibility;
    uint32_t pad1;
};

struct d3d12_root_sig_desc {
    uint32_t num_parameters;
    uint32_t pad0;
    const struct d3d12_root_param *parameters;
    uint32_t num_static_samplers;
    uint32_t pad1;
    const void *static_samplers;
    uint32_t flags;
    uint32_t pad2;
};

struct d3d12_versioned_root_sig_desc {
    uint32_t version;
    uint32_t pad0;
    struct d3d12_root_sig_desc desc;
};

_Static_assert(sizeof(struct d3d12_resource_desc) == 56, "D3D12_RESOURCE_DESC size");
_Static_assert(sizeof(struct d3d12_resource_desc1) == 64, "D3D12_RESOURCE_DESC1 size");
_Static_assert(sizeof(struct d3d12_resource_barrier) == 32, "D3D12_RESOURCE_BARRIER size");
_Static_assert(sizeof(struct d3d12_root_param) == 32, "D3D12_ROOT_PARAMETER size");
_Static_assert(sizeof(struct d3d12_root_sig_desc) == 40, "D3D12_ROOT_SIGNATURE_DESC size");
_Static_assert(sizeof(struct d3d12_versioned_root_sig_desc) == 48, "D3D12_VERSIONED_ROOT_SIGNATURE_DESC size");

typedef uint32_t (__stdcall *fn_d3d_release)(void *self);
typedef void *(__stdcall *fn_blob_ptr)(void *self);
typedef uint64_t (__stdcall *fn_blob_size)(void *self);
typedef const struct d3d12_root_sig_desc *(__stdcall *fn_deser_get_desc)(void *self);
typedef uint32_t (__stdcall *fn_dev_node_count)(void *self);
typedef uint32_t (__stdcall *fn_dev_desc_inc)(void *self, uint32_t heap_type);
typedef struct d3d12_luid *(__stdcall *fn_dev_get_luid)(void *self, struct d3d12_luid *ret);
typedef struct d3d12_heap_properties *(__stdcall *fn_dev_custom_heap)(
    struct d3d12_heap_properties *ret, void *self, uint32_t node_mask, uint32_t heap_type
);
typedef uint64_t (__stdcall *fn_dev_create_queue)(
    void *self, const struct d3d12_command_queue_desc *desc, const void *riid, void **out_q
);
typedef uint64_t (__stdcall *fn_dev_create_alloc)(
    void *self, uint32_t list_type, const void *riid, void **out_alloc
);
typedef uint64_t (__stdcall *fn_dev_create_cmdlist)(
    void *self, uint32_t node_mask, uint32_t list_type, void *alloc, void *pso, const void *riid, void **out_list
);
typedef uint64_t (__stdcall *fn_dev_create_dheap)(
    void *self, const struct d3d12_descriptor_heap_desc *desc, const void *riid, void **out_heap
);
typedef uint64_t (__stdcall *fn_dev_create_committed)(
    void *self, const struct d3d12_heap_properties *props, uint32_t heap_flags,
    const struct d3d12_resource_desc *desc, uint32_t init_state, const void *clear_val,
    const void *riid, void **out_res
);
typedef uint64_t (__stdcall *fn_dev_create_fence)(
    void *self, uint64_t init_val, uint32_t flags, const void *riid, void **out_fence
);
typedef uint64_t (__stdcall *fn_dheap_handle)(void *self);
typedef uint64_t (__stdcall *fn_res_map)(void *self, uint32_t sub, const void *range, void **out_data);
typedef void (__stdcall *fn_res_unmap)(void *self, uint32_t sub, const void *range);
typedef struct d3d12_resource_desc *(__stdcall *fn_res_get_desc)(void *self, struct d3d12_resource_desc *ret);
typedef struct d3d12_resource_desc1 *(__stdcall *fn_res_get_desc1)(void *self, struct d3d12_resource_desc1 *ret);
typedef uint64_t (__stdcall *fn_res_gpu_va)(void *self);
typedef void (__stdcall *fn_cmd_copy_buf)(
    void *self, void *dst, uint64_t dst_off, void *src, uint64_t src_off, uint64_t num_bytes
);
typedef void (__stdcall *fn_cmd_barrier)(void *self, uint32_t count, const struct d3d12_resource_barrier *barriers);
typedef void (__stdcall *fn_cmd_clear_dsv)(
    void *self, uint64_t dsv, uint32_t flags, float depth, uint8_t stencil, uint32_t rects_n, const void *rects
);
typedef void (__stdcall *fn_cmd_depth_bounds)(void *self, float min_val, float max_val);
typedef uint64_t (__stdcall *fn_cmd_close)(void *self);
typedef void (__stdcall *fn_queue_exec)(void *self, uint32_t count, void *const *lists);
typedef uint64_t (__stdcall *fn_queue_signal)(void *self, void *fence, uint64_t value);
typedef struct d3d12_command_queue_desc *(__stdcall *fn_queue_desc)(
    void *self, struct d3d12_command_queue_desc *ret
);
typedef uint64_t (__stdcall *fn_fence_completed)(void *self);
typedef uint64_t (__stdcall *fn_fence_set_event)(void *self, uint64_t value, void *event_handle);
typedef uint32_t (__stdcall *fn_fence_flags)(void *self);

static void test_d3d12_rootsig_bridge(void) {
    static const struct d3d12_guid iid_deser = {
        0x34AB647Bu, 0x3CC8u, 0x46ACu, { 0x84u, 0x1Bu, 0xC0u, 0x96u, 0x56u, 0x45u, 0xC0u, 0x46u }
    };

    uint32_t vm_cfg = 1u;
    if (D3D12ConfigureVirtualMemoryX(&vm_cfg) != 0u) {
        ExitProcess(120u);
    }

    struct d3d12_root_param param = { 1u, 0u, 2u, 0u, 4u, 0u, 0u, 0u };
    struct d3d12_versioned_root_sig_desc rs_desc = {
        2u, 0u, { 1u, 0u, &param, 0u, 0u, (const void *)0, 1u, 0u }
    };

    void *blob_raw = (void *)0;
    void *err_raw = (void *)(uintptr_t)0xBEEFu;
    if (D3D12SerializeVersionedRootSignature(&rs_desc, &blob_raw, &err_raw) != 0u
        || blob_raw == (void *)0 || err_raw != (void *)0) {
        ExitProcess(121u);
    }
    struct d3d12_com_obj *blob = (struct d3d12_com_obj *)blob_raw;
    const uint8_t *blob_bytes = (const uint8_t *)((fn_blob_ptr)(uintptr_t)blob->vtbl[3])(blob);
    uint64_t blob_len = ((fn_blob_size)(uintptr_t)blob->vtbl[4])(blob);
    if (blob_bytes == (const uint8_t *)0 || blob_len < 44u
        || blob_bytes[0] != 'D' || blob_bytes[1] != 'X'
        || blob_bytes[2] != 'B' || blob_bytes[3] != 'C') {
        ExitProcess(122u);
    }

    void *deser_raw = (void *)0;
    if (D3D12CreateRootSignatureDeserializer(blob_bytes, blob_len, &iid_deser, &deser_raw) != 0u
        || deser_raw == (void *)0) {
        ExitProcess(123u);
    }
    struct d3d12_com_obj *deser = (struct d3d12_com_obj *)deser_raw;
    const struct d3d12_root_sig_desc *got = ((fn_deser_get_desc)(uintptr_t)deser->vtbl[3])(deser);
    if (got == (const struct d3d12_root_sig_desc *)0
        || got->num_parameters != 1u
        || got->parameters == (const struct d3d12_root_param *)0
        || got->parameters[0].shader_register != 2u
        || got->parameters[0].num_32bit_values != 4u) {
        ExitProcess(124u);
    }
    if (((fn_d3d_release)(uintptr_t)deser->vtbl[2])(deser) != 0u
        || ((fn_d3d_release)(uintptr_t)blob->vtbl[2])(blob) != 0u) {
        ExitProcess(125u);
    }
}

void test_d3d12_hle(void) {
    static const struct d3d12_guid iid_device = {
        0x189819F1u, 0x1DB6u, 0x4B57u, { 0xBEu, 0x54u, 0x18u, 0x21u, 0x33u, 0x9Bu, 0x85u, 0xF7u }
    };

    test_d3d12_rootsig_bridge();

    uint32_t dev_params[4] = { 1u, 0u, 0u, 0u };
    void *dev_raw = (void *)0;
    if (D3D12XboxCreateDevice(
            0u, (uint64_t)(uintptr_t)&dev_params, (uint64_t)(uintptr_t)&iid_device, (uint64_t)(uintptr_t)&dev_raw
        ) != 0u || dev_raw == (void *)0) {
        ExitProcess(127u);
    }
    uint32_t iface_id = 0u;
    uint64_t handle = 0u;
    if (uvr_carrier_validate_com_proxy(dev_raw, &iface_id, &handle) != 1 || iface_id != 14u || handle == 0u) {
        ExitProcess(128u);
    }
    struct d3d12_com_obj *dev = (struct d3d12_com_obj *)dev_raw;

    if (((fn_dev_node_count)(uintptr_t)dev->vtbl[7])(dev) != 1u) {
        ExitProcess(129u);
    }
    if (((fn_dev_desc_inc)(uintptr_t)dev->vtbl[15])(dev, 0u) == 0u) {
        ExitProcess(130u);
    }

    struct d3d12_luid luid = { 0u, 0 };
    if (((fn_dev_get_luid)(uintptr_t)dev->vtbl[43])(dev, &luid) != &luid
        || (luid.low_part == 0u && luid.high_part == 0)) {
        ExitProcess(131u);
    }

    struct d3d12_heap_properties custom_props = { 0u, 0u, 0u, 0u, 0u };
    if (((fn_dev_custom_heap)(uintptr_t)dev->vtbl[26])(&custom_props, dev, 1u, 2u) != &custom_props
        || custom_props.heap_type != 4u) {
        ExitProcess(132u);
    }

    struct d3d12_descriptor_heap_desc dh_desc = { 0u, 16u, 1u, 1u };
    void *dheap_raw = (void *)0;
    if (((fn_dev_create_dheap)(uintptr_t)dev->vtbl[14])(dev, &dh_desc, &iid_device, &dheap_raw) != 0u
        || dheap_raw == (void *)0) {
        ExitProcess(133u);
    }
    struct d3d12_com_obj *dheap = (struct d3d12_com_obj *)dheap_raw;
    struct d3d12_handle64 cpu_h = { ((fn_dheap_handle)(uintptr_t)dheap->vtbl[9])(dheap) };
    struct d3d12_handle64 gpu_h = { ((fn_dheap_handle)(uintptr_t)dheap->vtbl[10])(dheap) };
    if (cpu_h.ptr == 0u) {
        ExitProcess(134u);
    }
    if (gpu_h.ptr == 0u) {
        ExitProcess(135u);
    }

    struct d3d12_heap_properties upload_props = { 2u, 0u, 0u, 1u, 1u };
    struct d3d12_resource_desc rdesc = { 1u, 0u, 0u, 256u, 1u, 1u, 1u, 0u, 1u, 0u, 1u, 0u, 0u };
    void *src_raw = (void *)0;
    void *dst_raw = (void *)0;
    if (((fn_dev_create_committed)(uintptr_t)dev->vtbl[27])(
            dev, &upload_props, 0u, &rdesc, 0u, (const void *)0, &iid_device, &src_raw
        ) != 0u || src_raw == (void *)0) {
        ExitProcess(136u);
    }
    if (((fn_dev_create_committed)(uintptr_t)dev->vtbl[27])(
            dev, &upload_props, 0u, &rdesc, 0u, (const void *)0, &iid_device, &dst_raw
        ) != 0u || dst_raw == (void *)0) {
        ExitProcess(137u);
    }
    struct d3d12_com_obj *src = (struct d3d12_com_obj *)src_raw;
    struct d3d12_com_obj *dst = (struct d3d12_com_obj *)dst_raw;

    struct d3d12_resource_desc got_desc = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    if (((fn_res_get_desc)(uintptr_t)src->vtbl[10])(src, &got_desc) != &got_desc || got_desc.width != 256u) {
        ExitProcess(138u);
    }
    struct d3d12_resource_desc1 got_desc1 = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    if (((fn_res_get_desc1)(uintptr_t)src->vtbl[16])(src, &got_desc1) != &got_desc1 || got_desc1.width != 256u) {
        ExitProcess(155u);
    }
    if (((fn_res_gpu_va)(uintptr_t)src->vtbl[11])(src) == 0u) {
        ExitProcess(139u);
    }
    void *mapped_src = (void *)0;
    if (((fn_res_map)(uintptr_t)src->vtbl[8])(src, 0u, (const void *)0, &mapped_src) != 0u
        || mapped_src == (void *)0) {
        ExitProcess(140u);
    }
    *((volatile uint32_t *)mapped_src) = 0xDEADBEEFu;
    ((fn_res_unmap)(uintptr_t)src->vtbl[9])(src, 0u, (const void *)0);

    struct d3d12_command_queue_desc qdesc = { 0u, 0, 0u, 1u };
    void *queue_raw = (void *)0;
    void *alloc_raw = (void *)0;
    void *cmd_raw = (void *)0;
    if (((fn_dev_create_queue)(uintptr_t)dev->vtbl[8])(dev, &qdesc, &iid_device, &queue_raw) != 0u
        || queue_raw == (void *)0) {
        ExitProcess(141u);
    }
    if (((fn_dev_create_alloc)(uintptr_t)dev->vtbl[9])(dev, 0u, &iid_device, &alloc_raw) != 0u
        || alloc_raw == (void *)0) {
        ExitProcess(142u);
    }
    if (((fn_dev_create_cmdlist)(uintptr_t)dev->vtbl[12])(
            dev, 0u, 0u, alloc_raw, (void *)0, &iid_device, &cmd_raw
        ) != 0u || cmd_raw == (void *)0) {
        ExitProcess(143u);
    }
    struct d3d12_com_obj *queue = (struct d3d12_com_obj *)queue_raw;
    struct d3d12_com_obj *alloc = (struct d3d12_com_obj *)alloc_raw;
    struct d3d12_com_obj *cmd = (struct d3d12_com_obj *)cmd_raw;

    struct d3d12_command_queue_desc got_qdesc = { 0u, 0, 0u, 0u };
    if (((fn_queue_desc)(uintptr_t)queue->vtbl[20])(queue, &got_qdesc) != &got_qdesc
        || got_qdesc.node_mask != 1u) {
        ExitProcess(144u);
    }

    ((fn_cmd_copy_buf)(uintptr_t)cmd->vtbl[15])(cmd, dst, 0u, src, 0u, 64u);
    struct d3d12_resource_barrier barrier = {
        0u, 0u, (uint64_t)(uintptr_t)dst, 0xFFFFFFFFu, 0x400u, 0x80u, 0u
    };
    ((fn_cmd_barrier)(uintptr_t)cmd->vtbl[26])(cmd, 1u, &barrier);
    ((fn_cmd_clear_dsv)(uintptr_t)cmd->vtbl[51])(cmd, cpu_h.ptr, 1u, 0.5f, 0u, 0u, (const void *)0);
    ((fn_cmd_depth_bounds)(uintptr_t)cmd->vtbl[66])(cmd, 0.1f, 0.9f);
    if (((fn_cmd_close)(uintptr_t)cmd->vtbl[9])(cmd) != 0u) {
        ExitProcess(145u);
    }

    void *lists[1] = { cmd };
    ((fn_queue_exec)(uintptr_t)queue->vtbl[10])(queue, 1u, lists);
    test_d3d12_pso_telemetry(dev_raw, queue_raw, alloc_raw);

    void *fence_raw = (void *)0;
    if (((fn_dev_create_fence)(uintptr_t)dev->vtbl[36])(dev, 0u, 2u, &iid_device, &fence_raw) != 0u
        || fence_raw == (void *)0) {
        ExitProcess(146u);
    }
    struct d3d12_com_obj *fence = (struct d3d12_com_obj *)fence_raw;
    if (((fn_fence_flags)(uintptr_t)fence->vtbl[11])(fence) != 2u) {
        ExitProcess(156u);
    }
    if (((fn_queue_signal)(uintptr_t)queue->vtbl[14])(queue, fence, 5u) != 0u) {
        ExitProcess(147u);
    }
    void *ev = CreateEventW((void *)0, 1, 0, (const uint16_t *)0);
    if (ev == (void *)0) {
        ExitProcess(148u);
    }
    if (((fn_fence_set_event)(uintptr_t)fence->vtbl[9])(fence, 5u, ev) != 0u) {
        ExitProcess(149u);
    }
    if (WaitForSingleObject(ev, 5000u) != 0u) {
        ExitProcess(150u);
    }
    (void)CloseHandle(ev);
    if (((fn_fence_completed)(uintptr_t)fence->vtbl[8])(fence) != 5u) {
        ExitProcess(151u);
    }
    if (((fn_queue_signal)(uintptr_t)queue->vtbl[14])(queue, fence, 9u) != 0u) {
        ExitProcess(157u);
    }
    if (((fn_fence_set_event)(uintptr_t)fence->vtbl[9])(fence, 9u, (void *)0) != 0u) {
        ExitProcess(158u);
    }
    if (((fn_fence_completed)(uintptr_t)fence->vtbl[8])(fence) != 9u) {
        ExitProcess(159u);
    }

    void *mapped_dst = (void *)0;
    if (((fn_res_map)(uintptr_t)dst->vtbl[8])(dst, 0u, (const void *)0, &mapped_dst) != 0u
        || mapped_dst == (void *)0) {
        ExitProcess(152u);
    }
    if (*((volatile uint32_t *)mapped_dst) != 0xDEADBEEFu) {
        ExitProcess(153u);
    }
    ((fn_res_unmap)(uintptr_t)dst->vtbl[9])(dst, 0u, (const void *)0);

    if (((fn_d3d_release)(uintptr_t)fence->vtbl[2])(fence) != 0u
        || ((fn_d3d_release)(uintptr_t)cmd->vtbl[2])(cmd) != 0u
        || ((fn_d3d_release)(uintptr_t)alloc->vtbl[2])(alloc) != 0u
        || ((fn_d3d_release)(uintptr_t)queue->vtbl[2])(queue) != 0u
        || ((fn_d3d_release)(uintptr_t)dst->vtbl[2])(dst) != 0u
        || ((fn_d3d_release)(uintptr_t)src->vtbl[2])(src) != 0u
        || ((fn_d3d_release)(uintptr_t)dheap->vtbl[2])(dheap) != 0u
        || ((fn_d3d_release)(uintptr_t)dev->vtbl[2])(dev) != 0u) {
        ExitProcess(154u);
    }
}
