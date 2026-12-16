// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>

__declspec(dllimport) void __stdcall ExitProcess(uint32_t code);
__declspec(dllimport) uint64_t __stdcall D3D12SerializeVersionedRootSignature(
    const void *desc, void **out_blob, void **out_error_blob
);

struct pso_com_obj {
    const void *const *vtbl;
};

struct pso_guid {
    uint32_t data1;
    uint16_t data2;
    uint16_t data3;
    uint8_t data4[8];
};

struct pso_root_param {
    uint32_t param_type;
    uint32_t pad0;
    uint32_t shader_register;
    uint32_t register_space;
    uint32_t num_32bit_values;
    uint32_t pad_val;
    uint32_t shader_visibility;
    uint32_t pad1;
};

struct pso_root_sig_desc {
    uint32_t num_parameters;
    uint32_t pad0;
    const struct pso_root_param *parameters;
    uint32_t num_static_samplers;
    uint32_t pad1;
    const void *static_samplers;
    uint32_t flags;
    uint32_t pad2;
};

struct pso_versioned_root_sig_desc {
    uint32_t version;
    uint32_t pad0;
    struct pso_root_sig_desc desc;
};

struct pso_shader_bytecode {
    const void *bytecode;
    uint64_t length;
};

struct pso_graphics_desc {
    void *root_signature;
    struct pso_shader_bytecode vs;
    struct pso_shader_bytecode ps;
    struct pso_shader_bytecode ds;
    struct pso_shader_bytecode hs;
    struct pso_shader_bytecode gs;
    uint8_t stream_output[32];
    uint8_t blend_state[328];
    uint32_t sample_mask;
    uint8_t rasterizer_state[44];
    uint8_t depth_stencil_state[52];
    uint32_t pad0;
    uint8_t input_layout[16];
    uint32_t ib_strip_cut_value;
    uint32_t primitive_topology_type;
    uint32_t num_render_targets;
    uint32_t rtv_formats[8];
    uint32_t dsv_format;
    uint32_t sample_count;
    uint32_t sample_quality;
    uint32_t node_mask;
    uint32_t pad1;
    uint8_t cached_pso[16];
    uint32_t flags;
    uint32_t pad2;
};

struct pso_compute_desc {
    void *root_signature;
    struct pso_shader_bytecode cs;
    uint32_t node_mask;
    uint32_t pad0;
    uint8_t cached_pso[16];
    uint32_t flags;
    uint32_t pad1;
};

struct pso_stream_desc {
    uint64_t size_in_bytes;
    void *stream;
};

struct pso_mesh_stream {
    uint32_t tag_rs;
    uint32_t pad_rs;
    void *root_signature;
    uint32_t tag_ms;
    uint32_t pad_ms;
    struct pso_shader_bytecode ms;
    uint32_t tag_ps;
    uint32_t pad_ps;
    struct pso_shader_bytecode ps;
    uint32_t tag_rtv;
    uint32_t rtv_formats[8];
    uint32_t num_render_targets;
};

struct pso_vb_view {
    uint64_t buffer_location;
    uint32_t size_in_bytes;
    uint32_t stride_in_bytes;
};

struct pso_ib_view {
    uint64_t buffer_location;
    uint32_t size_in_bytes;
    uint32_t format;
};

struct pso_dheap_desc {
    uint32_t heap_type;
    uint32_t num_descriptors;
    uint32_t flags;
    uint32_t node_mask;
};

struct pso_cpu_handle {
    uint64_t ptr;
};

struct pso_rtv_desc {
    uint32_t format;
    uint32_t view_dimension;
    uint32_t mip_slice;
    uint32_t plane_slice;
};

_Static_assert(sizeof(struct pso_graphics_desc) == 656, "D3D12_GRAPHICS_PIPELINE_STATE_DESC size");
_Static_assert(sizeof(struct pso_compute_desc) == 56, "D3D12_COMPUTE_PIPELINE_STATE_DESC size");
_Static_assert(sizeof(struct pso_mesh_stream) == 104, "mesh stream size");

typedef uint32_t (__stdcall *fn_pso_release)(void *self);
typedef void *(__stdcall *fn_pso_blob_ptr)(void *self);
typedef uint64_t (__stdcall *fn_pso_blob_size)(void *self);
typedef uint64_t (__stdcall *fn_dev_create_rs)(
    void *self, uint32_t node_mask, const void *blob, uint64_t len, const void *riid, void **out_rs
);
typedef uint64_t (__stdcall *fn_dev_create_pso)(
    void *self, const void *desc, const void *riid, void **out_pso
);
typedef uint64_t (__stdcall *fn_dev_create_cmd)(
    void *self, uint32_t node_mask, uint32_t list_type, void *alloc, void *pso, const void *riid, void **out_list
);
typedef uint64_t (__stdcall *fn_dev_create_dheap_pso)(
    void *self, const struct pso_dheap_desc *desc, const void *riid, void **out_heap
);
typedef uint64_t (__stdcall *fn_dheap_cpu_start)(void *self);
typedef void (__stdcall *fn_dev_create_rtv)(
    void *self, void *resource, const struct pso_rtv_desc *desc, uint64_t dest_handle
);
typedef void (__stdcall *fn_cmd_set_pso)(void *self, void *pso);
typedef void (__stdcall *fn_cmd_ia_topo)(void *self, uint32_t topo);
typedef void (__stdcall *fn_cmd_ia_vb)(void *self, uint32_t start, uint32_t count, const struct pso_vb_view *views);
typedef void (__stdcall *fn_cmd_ia_ib)(void *self, const struct pso_ib_view *view);
typedef void (__stdcall *fn_cmd_om_rtvs)(
    void *self, uint32_t num_rtvs, const struct pso_cpu_handle *rtvs, int32_t single_range, const struct pso_cpu_handle *dsv
);
typedef void (__stdcall *fn_cmd_draw)(void *self, uint32_t vcount, uint32_t icount, uint32_t sv, uint32_t si);
typedef void (__stdcall *fn_cmd_dispatch)(void *self, uint32_t x, uint32_t y, uint32_t z);
typedef void (__stdcall *fn_cmd_exec_indirect)(
    void *self, void *cmd_sig, uint32_t max_count, void *arg_buf, uint64_t arg_off, void *cnt_buf, uint64_t cnt_off
);
typedef uint64_t (__stdcall *fn_cmd_close_pso)(void *self);
typedef void (__stdcall *fn_queue_exec_pso)(void *self, uint32_t count, void *const *lists);

static void pso_zero_bytes(void *ptr, size_t len) {
    volatile uint8_t *dst = (volatile uint8_t *)ptr;
    for (size_t i = 0; i < len; ++i) {
        dst[i] = 0u;
    }
}

static void write_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void build_dummy_dxbc(uint8_t out[60], const char payload[16]) {
    pso_zero_bytes(out, 60u);
    out[0] = 'D';
    out[1] = 'X';
    out[2] = 'B';
    out[3] = 'C';
    write_u32_le(out + 20, 1u);
    write_u32_le(out + 24, 60u);
    write_u32_le(out + 28, 1u);
    write_u32_le(out + 32, 36u);
    out[36] = 'S';
    out[37] = 'H';
    out[38] = 'E';
    out[39] = 'X';
    write_u32_le(out + 40, 16u);
    for (size_t i = 0; i < 16u; ++i) {
        out[44u + i] = (uint8_t)payload[i];
    }
}

static void *create_probe_root_sig(struct pso_com_obj *dev, const struct pso_guid *iid) {
    struct pso_root_param param = { 1u, 0u, 0u, 0u, 4u, 0u, 0u, 0u };
    struct pso_versioned_root_sig_desc rs_desc = {
        2u, 0u, { 1u, 0u, &param, 0u, 0u, (const void *)0, 1u, 0u }
    };
    void *blob_raw = (void *)0;
    void *err_raw = (void *)0;
    if (D3D12SerializeVersionedRootSignature(&rs_desc, &blob_raw, &err_raw) != 0u
        || blob_raw == (void *)0) {
        ExitProcess(160u);
    }
    struct pso_com_obj *blob = (struct pso_com_obj *)blob_raw;
    const void *blob_ptr = ((fn_pso_blob_ptr)(uintptr_t)blob->vtbl[3])(blob);
    uint64_t blob_len = ((fn_pso_blob_size)(uintptr_t)blob->vtbl[4])(blob);
    void *rs_raw = (void *)0;
    if (((fn_dev_create_rs)(uintptr_t)dev->vtbl[16])(dev, 0u, blob_ptr, blob_len, iid, &rs_raw) != 0u
        || rs_raw == (void *)0) {
        ExitProcess(161u);
    }
    if (((fn_pso_release)(uintptr_t)blob->vtbl[2])(blob) != 0u) {
        ExitProcess(162u);
    }
    return rs_raw;
}

void test_d3d12_pso_telemetry(void *dev_raw, void *queue_raw, void *alloc_raw) {
    static const struct pso_guid iid_any = {
        0x189819F1u, 0x1DB6u, 0x4B57u, { 0xBEu, 0x54u, 0x18u, 0x21u, 0x33u, 0x9Bu, 0x85u, 0xF7u }
    };
    struct pso_com_obj *dev = (struct pso_com_obj *)dev_raw;
    struct pso_com_obj *queue = (struct pso_com_obj *)queue_raw;

    void *rs_raw = create_probe_root_sig(dev, &iid_any);

    uint8_t unused_vs[60];
    uint8_t active_vs[60];
    uint8_t active_ps[60];
    uint8_t compute_cs[60];
    uint8_t mesh_ms[60];
    uint8_t mesh_ps[60];
    build_dummy_dxbc(unused_vs, "BOOT_UNUSED_VS!!");
    build_dummy_dxbc(active_vs, "ACTIVE_DRAW_VS!!");
    build_dummy_dxbc(active_ps, "ACTIVE_DRAW_PS!!");
    build_dummy_dxbc(compute_cs, "ACTIVE_COMP_CS!!");
    build_dummy_dxbc(mesh_ms, "ACTIVE_MESH_MS!!");
    build_dummy_dxbc(mesh_ps, "ACTIVE_MESH_PS!!");

    struct pso_graphics_desc unused_desc;
    pso_zero_bytes(&unused_desc, sizeof(unused_desc));
    unused_desc.root_signature = rs_raw;
    unused_desc.vs.bytecode = unused_vs;
    unused_desc.vs.length = sizeof(unused_vs);
    unused_desc.sample_mask = 0xFFFFFFFFu;
    unused_desc.primitive_topology_type = 3u;
    unused_desc.sample_count = 1u;

    void *unused_pso_raw = (void *)0;
    if (((fn_dev_create_pso)(uintptr_t)dev->vtbl[10])(dev, &unused_desc, &iid_any, &unused_pso_raw) != 0u
        || unused_pso_raw == (void *)0) {
        ExitProcess(163u);
    }

    struct pso_graphics_desc active_desc;
    pso_zero_bytes(&active_desc, sizeof(active_desc));
    active_desc.root_signature = rs_raw;
    active_desc.vs.bytecode = active_vs;
    active_desc.vs.length = sizeof(active_vs);
    active_desc.ps.bytecode = active_ps;
    active_desc.ps.length = sizeof(active_ps);
    active_desc.sample_mask = 0xFFFFFFFFu;
    active_desc.primitive_topology_type = 3u;
    active_desc.num_render_targets = 1u;
    active_desc.rtv_formats[0] = 28u;
    active_desc.sample_count = 1u;

    void *active_pso_raw = (void *)0;
    if (((fn_dev_create_pso)(uintptr_t)dev->vtbl[10])(dev, &active_desc, &iid_any, &active_pso_raw) != 0u
        || active_pso_raw == (void *)0) {
        ExitProcess(164u);
    }

    struct pso_compute_desc comp_desc;
    pso_zero_bytes(&comp_desc, sizeof(comp_desc));
    comp_desc.root_signature = rs_raw;
    comp_desc.cs.bytecode = compute_cs;
    comp_desc.cs.length = sizeof(compute_cs);

    void *comp_pso_raw = (void *)0;
    if (((fn_dev_create_pso)(uintptr_t)dev->vtbl[11])(dev, &comp_desc, &iid_any, &comp_pso_raw) != 0u
        || comp_pso_raw == (void *)0) {
        ExitProcess(165u);
    }

    struct pso_mesh_stream mesh_stream;
    pso_zero_bytes(&mesh_stream, sizeof(mesh_stream));
    mesh_stream.tag_rs = 0u;
    mesh_stream.root_signature = rs_raw;
    mesh_stream.tag_ms = 25u;
    mesh_stream.ms.bytecode = mesh_ms;
    mesh_stream.ms.length = sizeof(mesh_ms);
    mesh_stream.tag_ps = 2u;
    mesh_stream.ps.bytecode = mesh_ps;
    mesh_stream.ps.length = sizeof(mesh_ps);
    mesh_stream.tag_rtv = 15u;
    mesh_stream.rtv_formats[0] = 28u;
    mesh_stream.num_render_targets = 1u;

    struct pso_stream_desc stream_desc = { sizeof(mesh_stream), &mesh_stream };
    void *mesh_pso_raw = (void *)0;
    if (((fn_dev_create_pso)(uintptr_t)dev->vtbl[47])(dev, &stream_desc, &iid_any, &mesh_pso_raw) != 0u
        || mesh_pso_raw == (void *)0) {
        ExitProcess(166u);
    }

    struct pso_dheap_desc rtv_heap_desc = { 2u, 4u, 0u, 1u };
    void *rtv_heap_raw = (void *)0;
    if (((fn_dev_create_dheap_pso)(uintptr_t)dev->vtbl[14])(
            dev, &rtv_heap_desc, &iid_any, &rtv_heap_raw
        ) != 0u || rtv_heap_raw == (void *)0) {
        ExitProcess(170u);
    }
    struct pso_com_obj *rtv_heap = (struct pso_com_obj *)rtv_heap_raw;
    struct pso_cpu_handle rtv_handle = { ((fn_dheap_cpu_start)(uintptr_t)rtv_heap->vtbl[9])(rtv_heap) };
    if (rtv_handle.ptr == 0u) {
        ExitProcess(171u);
    }
    struct pso_rtv_desc rtv_desc = { 28u, 4u, 0u, 0u };
    ((fn_dev_create_rtv)(uintptr_t)dev->vtbl[20])(dev, (void *)0, &rtv_desc, rtv_handle.ptr);

    void *cmd_raw = (void *)0;
    if (((fn_dev_create_cmd)(uintptr_t)dev->vtbl[12])(
            dev, 0u, 0u, alloc_raw, unused_pso_raw, &iid_any, &cmd_raw
        ) != 0u || cmd_raw == (void *)0) {
        ExitProcess(167u);
    }
    struct pso_com_obj *cmd = (struct pso_com_obj *)cmd_raw;

    ((fn_cmd_exec_indirect)(uintptr_t)cmd->vtbl[63])(
        cmd, (void *)0, 0u, (void *)0, 0u, (void *)0, 0u
    );

    struct pso_vb_view vb = { 0u, 128u, 32u };
    struct pso_ib_view ib = { 0u, 64u, 42u };
    ((fn_cmd_om_rtvs)(uintptr_t)cmd->vtbl[50])(cmd, 1u, &rtv_handle, 0, (const struct pso_cpu_handle *)0);
    ((fn_cmd_set_pso)(uintptr_t)cmd->vtbl[25])(cmd, active_pso_raw);
    ((fn_cmd_ia_topo)(uintptr_t)cmd->vtbl[20])(cmd, 4u);
    ((fn_cmd_ia_vb)(uintptr_t)cmd->vtbl[48])(cmd, 0u, 1u, &vb);
    ((fn_cmd_ia_ib)(uintptr_t)cmd->vtbl[47])(cmd, &ib);
    ((fn_cmd_draw)(uintptr_t)cmd->vtbl[12])(cmd, 3u, 1u, 0u, 0u);

    ((fn_cmd_set_pso)(uintptr_t)cmd->vtbl[25])(cmd, comp_pso_raw);
    ((fn_cmd_exec_indirect)(uintptr_t)cmd->vtbl[63])(
        cmd, (void *)0, 1u, (void *)0, 0u, (void *)0, 0u
    );

    ((fn_cmd_set_pso)(uintptr_t)cmd->vtbl[25])(cmd, mesh_pso_raw);
    ((fn_cmd_dispatch)(uintptr_t)cmd->vtbl[83])(cmd, 1u, 1u, 1u);

    if (((fn_cmd_close_pso)(uintptr_t)cmd->vtbl[9])(cmd) != 0u) {
        ExitProcess(168u);
    }
    void *lists[1] = { cmd };
    ((fn_queue_exec_pso)(uintptr_t)queue->vtbl[10])(queue, 1u, lists);

    struct pso_com_obj *unused_pso = (struct pso_com_obj *)unused_pso_raw;
    struct pso_com_obj *active_pso = (struct pso_com_obj *)active_pso_raw;
    struct pso_com_obj *comp_pso = (struct pso_com_obj *)comp_pso_raw;
    struct pso_com_obj *mesh_pso = (struct pso_com_obj *)mesh_pso_raw;
    struct pso_com_obj *rs = (struct pso_com_obj *)rs_raw;
    if (((fn_pso_release)(uintptr_t)cmd->vtbl[2])(cmd) != 0u
        || ((fn_pso_release)(uintptr_t)rtv_heap->vtbl[2])(rtv_heap) != 0u
        || ((fn_pso_release)(uintptr_t)mesh_pso->vtbl[2])(mesh_pso) != 0u
        || ((fn_pso_release)(uintptr_t)comp_pso->vtbl[2])(comp_pso) != 0u
        || ((fn_pso_release)(uintptr_t)active_pso->vtbl[2])(active_pso) != 0u
        || ((fn_pso_release)(uintptr_t)unused_pso->vtbl[2])(unused_pso) != 0u
        || ((fn_pso_release)(uintptr_t)rs->vtbl[2])(rs) != 0u) {
        ExitProcess(169u);
    }
}
