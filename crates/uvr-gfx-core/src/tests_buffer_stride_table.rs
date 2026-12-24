// SPDX-License-Identifier: MIT

use super::{
    BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD, BUFFER_STRIDE_TABLE_HEADER_BYTES,
    BUFFER_STRIDE_TABLE_HEADER_DWORDS, BUFFER_STRIDE_TABLE_LANE_BASE_DWORD,
    BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD, BUFFER_STRIDE_TABLE_LANE_DWORDS,
    BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD, BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD,
    BufferStrideTableEntry, DESCRIPTOR_BINDING_PARAM_STRIDE, pack_buffer_stride_table,
};
use crate::buffer_format::{BufferElement, BufferFormat, BufferFormatLayout, BufferNumericFormat};

fn lookup_packed_buffer_element(words: &[u32], binding: u32) -> Option<BufferElement> {
    let Some(&lane_count) = words.get(BUFFER_STRIDE_TABLE_LANE_COUNT_DWORD as usize) else {
        return BufferElement::unpack(0);
    };
    let lane = binding % DESCRIPTOR_BINDING_PARAM_STRIDE;
    let group = binding / DESCRIPTOR_BINDING_PARAM_STRIDE;
    if lane >= lane_count {
        return BufferElement::unpack(0);
    }
    let dir_off = BUFFER_STRIDE_TABLE_HEADER_DWORDS + lane * BUFFER_STRIDE_TABLE_LANE_DWORDS;
    let base = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_BASE_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let min_group = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_MIN_GROUP_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let group_len = words
        .get((dir_off + BUFFER_STRIDE_TABLE_LANE_GROUP_LEN_DWORD) as usize)
        .copied()
        .unwrap_or(0);
    let rel_group = group.wrapping_sub(min_group);
    let word = if group < min_group || rel_group >= group_len {
        0
    } else {
        words
            .get(base.wrapping_add(rel_group) as usize)
            .copied()
            .unwrap_or(0)
    };
    BufferElement::unpack(word)
}

fn words_from_bytes(bytes: &[u8]) -> Vec<u32> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    assert_eq!(rem, []);
    chunks.iter().copied().map(u32::from_le_bytes).collect()
}

fn element(stride: u32, format: BufferFormat) -> BufferElement {
    let Some(element) = BufferElement::new(stride, format) else {
        panic!("stride {stride} must be representable");
    };
    element
}

#[test]
fn pack_and_lookup_empty_table() {
    let Some(bytes) = pack_buffer_stride_table(&[]) else {
        panic!("empty table must pack");
    };
    assert_eq!(bytes.len(), BUFFER_STRIDE_TABLE_HEADER_BYTES);
    let words = words_from_bytes(&bytes);
    assert_eq!(words, vec![0, 0, 0]);
    for binding in [0, 1234] {
        assert_eq!(
            lookup_packed_buffer_element(&words, binding),
            Some(BufferElement::UNSPECIFIED)
        );
    }
}

#[test]
fn pack_and_lookup_root_and_sparse_table_bindings() {
    let stride = DESCRIPTOR_BINDING_PARAM_STRIDE;
    let entries = [
        (0, 8),
        (2, 16),
        (stride, 32),
        (3 * stride, 64),
        (86 * stride + 5, 128),
    ]
    .map(|(binding, bytes)| {
        BufferStrideTableEntry::new(binding, element(bytes, BufferFormat::RAW))
    });
    let Some(bytes) = pack_buffer_stride_table(&entries) else {
        panic!("table must pack");
    };
    let words = words_from_bytes(&bytes);
    for (binding, expected) in [
        (0, 8),
        (1, 0),
        (2, 16),
        (stride, 32),
        (2 * stride, 0),
        (3 * stride, 64),
        (4 * stride, 0),
        (5, 0),
        (85 * stride + 5, 0),
        (86 * stride + 5, 128),
        (87 * stride + 5, 0),
        (6, 0),
    ] {
        assert_eq!(
            lookup_packed_buffer_element(&words, binding),
            Some(element(expected, BufferFormat::RAW)),
            "binding {binding}"
        );
    }
}

#[test]
fn typed_entries_carry_format_beside_stride() {
    let Some(rg16_uint) = BufferFormat::typed(BufferFormatLayout::Rg16, BufferNumericFormat::Uint)
    else {
        panic!("16_16_UINT must be a buffer format");
    };
    let zbin = element(4, rg16_uint);
    let structured = element(4, BufferFormat::RAW);
    let entries = [
        BufferStrideTableEntry::new(1152, zbin),
        BufferStrideTableEntry::new(1153, structured),
    ];
    let Some(bytes) = pack_buffer_stride_table(&entries) else {
        panic!("table must pack");
    };
    let words = words_from_bytes(&bytes);
    assert_eq!(lookup_packed_buffer_element(&words, 1152), Some(zbin));
    assert_eq!(lookup_packed_buffer_element(&words, 1153), Some(structured));
    assert_eq!(
        lookup_packed_buffer_element(&words, 1154),
        Some(BufferElement::UNSPECIFIED)
    );
}

#[test]
fn guest_addresses_extend_the_table_without_moving_its_elements() {
    let binding = 3 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1;
    let plain = [
        BufferStrideTableEntry::new(1, element(8, BufferFormat::RAW)),
        BufferStrideTableEntry::new(binding, element(16, BufferFormat::RAW)),
    ];
    let addressed = plain.map(|entry| entry.with_guest_address(0x12_3456_7800));
    let [Some(plain), Some(addressed)] =
        [&plain, &addressed].map(|entries| pack_buffer_stride_table(entries))
    else {
        panic!("tables must pack");
    };
    let (plain, addressed) = (words_from_bytes(&plain), words_from_bytes(&addressed));
    let address_base = addressed[BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD as usize];
    assert_eq!(
        plain[BUFFER_STRIDE_TABLE_GUEST_ADDRESS_BASE_DWORD as usize],
        0
    );
    assert_eq!(address_base as usize, plain.len());
    for binding in [1, binding, binding + 1] {
        assert_eq!(
            lookup_packed_buffer_element(&addressed, binding),
            lookup_packed_buffer_element(&plain, binding)
        );
    }
    assert_eq!(
        addressed[plain.len()..],
        [0x3456_7800, 0x12, 0, 0, 0, 0, 0x3456_7800, 0x12]
    );
}
