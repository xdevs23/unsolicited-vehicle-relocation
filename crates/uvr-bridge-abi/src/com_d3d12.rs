// SPDX-License-Identifier: MIT

use crate::com::{
    ComMethodSpec, IUNKNOWN_BASE_METHODS, join_and_pad_methods, join_methods, join_pad_with_slots,
    m, mf, mr, mrf,
};

pub const D3D12_COMMAND_LIST_PROXY_BYTES: usize = 2048;

const ID3D12_OBJECT_BASE_METHODS: [ComMethodSpec; 7] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(3), m(3), m(2), m(1)]);

const ID3D12_DEVICE_CHILD_BASE_METHODS: [ComMethodSpec; 8] =
    join_methods(ID3D12_OBJECT_BASE_METHODS, [m(2)]);

const IDXGI_OBJECT_BASE_METHODS: [ComMethodSpec; 7] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(3), m(2), m(3), m(2)]);

pub(crate) const DXGI_DEVICE_METHODS: [ComMethodSpec; 14] = join_methods(
    IDXGI_OBJECT_BASE_METHODS,
    [m(1), m(5), m(3), m(1), m(1), m(1), m(1)],
);

pub(crate) const DXGI_ADAPTER_METHODS: [ComMethodSpec; 11] =
    join_methods(IDXGI_OBJECT_BASE_METHODS, [m(2), m(1), m(2), m(1)]);

pub(crate) const DXGI_OUTPUT_METHODS: [ComMethodSpec; 23] = join_methods(
    IDXGI_OBJECT_BASE_METHODS,
    [
        m(1),
        m(4),
        m(3),
        m(0),
        m(2),
        m(0),
        m(1),
        m(1),
        m(1),
        m(1),
        m(1),
        m(1),
        m(4),
        m(3),
        m(4),
        m(2),
    ],
);

pub(crate) const D3D_BLOB_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(0), m(0)]);

pub(crate) const D3D12_ROOT_SIG_DESERIALIZER_METHODS: [ComMethodSpec; 4] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(0)]);

pub(crate) const D3D12_VERSIONED_ROOT_SIG_DESERIALIZER_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(2), m(0)]);

const D3D12_DEVICE_CORE_METHODS: [ComMethodSpec; 44] = join_methods(
    ID3D12_OBJECT_BASE_METHODS,
    [
        m(0),
        m(3),
        m(3),
        m(3),
        m(3),
        m(6),
        m(3),
        m(3),
        m(1),
        m(5),
        m(2),
        m(3),
        m(4),
        m(3),
        m(3),
        m(2),
        m(7),
        m(4),
        mrf(3),
        mrf(2),
        m(7),
        m(3),
        m(7),
        m(5),
        m(5),
        m(3),
        m(3),
        m(2),
        m(2),
        m(4),
        m(0),
        m(8),
        m(3),
        m(1),
        m(4),
        m(7),
        mr(0),
    ],
);

pub(crate) const D3D12_DEVICE_METHODS: [ComMethodSpec; 160] = join_pad_with_slots(
    D3D12_DEVICE_CORE_METHODS,
    [
        m(4),
        m(5),
        m(3),
        m(3),
        m(3),
        m(3),
        m(5),
        m(5),
        m(3),
        m(8),
        m(4),
        m(6),
        mrf(4),
        m(3),
        m(0),
        m(2),
        m(5),
        m(2),
        m(5),
        m(2),
        m(2),
        m(4),
        m(4),
        m(3),
        mrf(4),
        m(8),
        m(3),
        m(3),
        m(8),
        m(5),
        m(2),
        m(4),
    ],
    m(6),
    [
        (80, m(5)),
        (81, m(4)),
        (86, m(3)),
        (108, mrf(4)),
        (109, m(7)),
        (110, m(7)),
        (111, m(4)),
        (112, m(8)),
        (127, m(10)),
        (128, m(9)),
        (129, m(8)),
        (130, m(2)),
    ],
);

pub(crate) const D3D12_HEAP_METHODS: [ComMethodSpec; 16] =
    join_and_pad_methods(ID3D12_DEVICE_CHILD_BASE_METHODS, [mr(0)], m(6));

pub(crate) const D3D12_RESOURCE_METHODS: [ComMethodSpec; 32] = join_and_pad_methods(
    ID3D12_DEVICE_CHILD_BASE_METHODS,
    [m(3), m(2), mr(0), m(0), m(5), m(5), m(2), m(2), mr(0)],
    m(6),
);

pub(crate) const D3D12_DESCRIPTOR_HEAP_METHODS: [ComMethodSpec; 16] =
    join_and_pad_methods(ID3D12_DEVICE_CHILD_BASE_METHODS, [mr(0), m(0), m(0)], m(6));

pub(crate) const D3D12_COMMAND_QUEUE_METHODS: [ComMethodSpec; 48] = join_pad_with_slots(
    ID3D12_DEVICE_CHILD_BASE_METHODS,
    [
        m(10),
        m(6),
        m(2),
        m(3),
        m(3),
        m(0),
        m(2),
        m(2),
        m(2),
        m(2),
        m(1),
        m(2),
        mr(0),
        m(6),
        m(6),
        m(1),
    ],
    m(6),
    [(24, m(0)), (31, m(5)), (32, m(3)), (35, m(4))],
);

pub(crate) const D3D12_COMMAND_ALLOCATOR_METHODS: [ComMethodSpec; 16] =
    join_and_pad_methods(ID3D12_DEVICE_CHILD_BASE_METHODS, [m(0)], m(6));

const D3D12_CMDLIST_CORE_METHODS: [ComMethodSpec; 60] = join_methods(
    ID3D12_DEVICE_CHILD_BASE_METHODS,
    [
        m(0),
        m(0),
        m(2),
        m(1),
        m(4),
        m(5),
        m(3),
        m(5),
        m(6),
        m(2),
        m(6),
        m(5),
        m(1),
        m(2),
        m(2),
        m(1),
        m(1),
        m(1),
        m(2),
        m(1),
        m(3),
        m(3),
        m(6),
        m(3),
        m(2),
        m(1),
        m(1),
        m(2),
        m(2),
        m(3),
        m(3),
        m(4),
        m(4),
        m(2),
        m(2),
        m(2),
        m(2),
        m(2),
        m(2),
        m(1),
        m(3),
        m(3),
        m(4),
        mf(6, 1 << 2),
        m(4),
        m(6),
        m(6),
        m(2),
        m(3),
        m(3),
        m(0),
        m(6),
    ],
);

pub(crate) const D3D12_GRAPHICS_COMMAND_LIST_METHODS: [ComMethodSpec; 160] = join_pad_with_slots(
    D3D12_CMDLIST_CORE_METHODS,
    [],
    m(6),
    [(66, mf(2, 0b11)), (70, mf(2, 0b11)), (85, m(7))],
);

pub(crate) const D3D12_FENCE_METHODS: [ComMethodSpec; 24] = join_and_pad_methods(
    ID3D12_DEVICE_CHILD_BASE_METHODS,
    [m(0), m(2), m(1), m(0), m(0)],
    m(6),
);

pub(crate) const D3D12_ROOT_SIGNATURE_METHODS: [ComMethodSpec; 8] =
    ID3D12_DEVICE_CHILD_BASE_METHODS;

pub(crate) const D3D12_PIPELINE_STATE_METHODS: [ComMethodSpec; 9] =
    join_methods(ID3D12_DEVICE_CHILD_BASE_METHODS, [m(1)]);

pub(crate) const D3D12_QUERY_HEAP_METHODS: [ComMethodSpec; 8] = ID3D12_DEVICE_CHILD_BASE_METHODS;

pub(crate) const D3D12_COMMAND_SIGNATURE_METHODS: [ComMethodSpec; 8] =
    ID3D12_DEVICE_CHILD_BASE_METHODS;
