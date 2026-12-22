// SPDX-License-Identifier: MIT

use super::{
    D3D12_MAX_ROOT_COST, DESCRIPTOR_BINDING_PARAM_STRIDE, RootArgumentKind, RootArgumentLayout,
    decode_resource_binding, sampler_heap_stage_mask,
};
use crate::pipeline::PipelineStageMask;

const STRIDE: u32 = DESCRIPTOR_BINDING_PARAM_STRIDE;

#[test]
fn sampler_heap_stage_mask_includes_task_and_mesh_only_when_enabled() {
    let base = PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE;
    assert_eq!(sampler_heap_stage_mask(false), base);
    assert_eq!(
        sampler_heap_stage_mask(true),
        base | PipelineStageMask::TASK | PipelineStageMask::MESH
    );
}

#[test]
fn root_argument_layout_computes_counts_and_push_offsets() {
    let empty = RootArgumentLayout::default();
    assert_eq!(empty.parameters(), &[]);
    assert_eq!(empty.constant_count(0), None);
    assert_eq!(empty.push_offset_dwords(0), None);
    assert_eq!(empty.resolve_push_dword(0, 0), None);
    assert_eq!(empty.total_push_constant_dwords(), Some(0));

    let layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: false,
        },
        RootArgumentKind::RootConstants {
            num_32bit_values: 2,
        },
        RootArgumentKind::RootCbv,
        RootArgumentKind::RootConstants {
            num_32bit_values: 4,
        },
        RootArgumentKind::RootSrv,
        RootArgumentKind::RootUav,
    ]);
    assert_eq!(layout.parameters().len(), 6);
    assert_eq!(layout.constant_count(0), None);
    assert_eq!(layout.constant_count(1), Some(2));
    assert_eq!(layout.constant_count(2), None);
    assert_eq!(layout.constant_count(3), Some(4));
    assert_eq!(layout.constant_count(6), None);
    assert_eq!(layout.push_offset_dwords(0), None);
    assert_eq!(layout.push_offset_dwords(1), Some(0));
    assert_eq!(layout.push_offset_dwords(2), None);
    assert_eq!(layout.push_offset_dwords(3), Some(2));
    assert_eq!(layout.resolve_push_dword(1, 0), Some(0));
    assert_eq!(layout.resolve_push_dword(1, 1), Some(1));
    assert_eq!(layout.resolve_push_dword(1, 2), None);
    assert_eq!(layout.resolve_push_dword(3, 3), Some(5));
    assert_eq!(layout.resolve_push_dword(3, 4), None);
    assert_eq!(layout.total_push_constant_dwords(), Some(6));
}

#[test]
fn push_offset_and_total_return_none_on_overflow() {
    let layout = RootArgumentLayout::new(vec![
        RootArgumentKind::RootConstants {
            num_32bit_values: u32::MAX,
        },
        RootArgumentKind::RootConstants {
            num_32bit_values: 1,
        },
        RootArgumentKind::RootConstants {
            num_32bit_values: 2,
        },
    ]);
    assert_eq!(layout.push_offset_dwords(0), Some(0));
    assert_eq!(layout.push_offset_dwords(1), Some(u32::MAX));
    assert_eq!(layout.push_offset_dwords(2), None);
    assert_eq!(layout.resolve_push_dword(1, 0), Some(u32::MAX));
    assert_eq!(layout.resolve_push_dword(2, 0), None);
    assert_eq!(layout.total_push_constant_dwords(), None);
}

#[test]
fn interleaved_table_and_root_descriptor_bindings_are_disjoint_and_invertible() {
    let layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(6),
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: true,
        },
        RootArgumentKind::RootConstants {
            num_32bit_values: 8,
        },
        RootArgumentKind::RootCbv,
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(2),
            is_sampler: true,
        },
        RootArgumentKind::RootSrv,
        RootArgumentKind::RootUav,
    ]);

    assert_eq!(layout.table_is_sampler(0), Some(false));
    assert_eq!(layout.table_is_sampler(2), Some(true));
    assert_eq!(layout.table_is_sampler(3), None);
    assert_eq!(layout.table_is_sampler(4), None);
    assert_eq!(layout.table_slot_count(0), Some(Some(1)));
    assert_eq!(layout.table_slot_count(1), Some(Some(6)));
    assert_eq!(layout.table_slot_count(4), None);

    assert_eq!(layout.table_binding(0, 0), Some(0));
    assert_eq!(layout.table_binding(0, 2), Some(2 * STRIDE));
    assert_eq!(layout.table_binding(0, 86), Some(86 * STRIDE));
    assert_eq!(decode_resource_binding(86 * STRIDE), Some((0, 86)));

    assert_eq!(layout.table_binding(1, 0), Some(1));
    assert_eq!(layout.table_binding(1, 5), Some(5 * STRIDE + 1));
    assert_eq!(decode_resource_binding(5 * STRIDE + 1), Some((1, 5)));

    assert_eq!(layout.table_binding(2, 0), Some(2));
    assert_eq!(layout.table_binding(2, 3), Some(3 * STRIDE + 2));
    assert_eq!(layout.table_binding(5, 0), Some(5));
    assert_eq!(layout.table_binding(5, 1), Some(STRIDE + 5));

    assert_eq!(layout.root_descriptor_binding(0), None);
    assert_eq!(layout.root_descriptor_binding(3), None);
    assert_eq!(layout.root_descriptor_binding(4), Some(4));
    assert_eq!(layout.root_descriptor_binding(6), Some(6));
    assert_eq!(layout.root_descriptor_binding(7), Some(7));
    assert_eq!(decode_resource_binding(4), Some((4, 0)));
}

#[test]
fn multiple_unbounded_tables_are_disjoint_and_root_cost_and_overflow_are_rejected() {
    let multi_unbounded = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: None,
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: None,
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: None,
            is_sampler: true,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: None,
            is_sampler: true,
        },
    ]);

    assert_eq!(multi_unbounded.table_binding(0, 0), Some(0));
    assert_eq!(multi_unbounded.table_binding(1, 0), Some(1));
    assert_eq!(multi_unbounded.table_binding(0, 100), Some(100 * STRIDE));
    assert_eq!(
        multi_unbounded.table_binding(1, 100),
        Some(100 * STRIDE + 1)
    );
    assert_eq!(multi_unbounded.table_binding(2, 0), Some(2));
    assert_eq!(multi_unbounded.table_binding(3, 0), Some(3));
    assert_eq!(multi_unbounded.table_binding(2, 10), Some(10 * STRIDE + 2));
    assert_eq!(multi_unbounded.table_binding(3, 10), Some(10 * STRIDE + 3));
    assert_eq!(
        multi_unbounded.table_binding(0, (u32::MAX / STRIDE) + 1),
        None
    );

    let mut oversized = vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        };
        usize::try_from(D3D12_MAX_ROOT_COST).unwrap_or(64)
    ];
    oversized.push(RootArgumentKind::DescriptorTable {
        num_descriptors: Some(1),
        is_sampler: false,
    });
    oversized.push(RootArgumentKind::RootCbv);
    let oversized_layout = RootArgumentLayout::new(oversized);
    assert_eq!(
        oversized_layout.table_binding(D3D12_MAX_ROOT_COST - 1, 0),
        Some(D3D12_MAX_ROOT_COST - 1)
    );
    assert_eq!(oversized_layout.table_binding(D3D12_MAX_ROOT_COST, 0), None);
    assert_eq!(oversized_layout.table_is_sampler(D3D12_MAX_ROOT_COST), None);
    assert_eq!(oversized_layout.table_slot_count(D3D12_MAX_ROOT_COST), None);
    assert_eq!(
        oversized_layout.root_descriptor_binding(D3D12_MAX_ROOT_COST + 1),
        None
    );
}

#[test]
fn static_sampler_slot_end_offsets_sampler_tables_and_round_trips_decoding() {
    let layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(2),
            is_sampler: true,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: None,
            is_sampler: true,
        },
    ])
    .with_static_sampler_slot_end(6);

    assert_eq!(layout.static_sampler_slot_end(), 6);
    assert_eq!(layout.table_binding(0, 0), Some(0));
    assert_eq!(layout.table_binding(0, 3), Some(3 * STRIDE));
    assert_eq!(layout.table_binding(1, 0), Some(7));
    assert_eq!(layout.table_binding(1, 1), Some(6 + STRIDE + 1));
    assert_eq!(layout.table_binding(1, 2), Some(6 + 2 * STRIDE + 1));
    assert_eq!(layout.table_binding(2, 0), Some(8));
    assert_eq!(layout.decode_sampler_binding(5), None);
    assert_eq!(layout.decode_sampler_binding(7), Some((1, 0)));
    assert_eq!(
        layout.decode_sampler_binding(6 + 2 * STRIDE + 1),
        Some((1, 2))
    );
    assert_eq!(layout.decode_sampler_binding(8), Some((2, 0)));
    assert_eq!(
        layout.decode_sampler_binding(6 + D3D12_MAX_ROOT_COST),
        Some((0, 1))
    );

    let overflow = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: Some(1),
        is_sampler: true,
    }])
    .with_static_sampler_slot_end(u32::MAX);
    assert_eq!(overflow.table_binding(0, 0), Some(u32::MAX));
    assert_eq!(overflow.table_binding(0, 1), None);
}
