// SPDX-License-Identifier: MIT

use uvr_shader_core::{ContainerErrorKind, ShaderError, UserSgprContent, UserSgprSlot};

use crate::tests::encode_dxbc;
use crate::tests_console_container::{decode_container, encode_console_dxil, u64_from_usize};

struct RawUserDataRecord {
    kind: u32,
    dword_offset: u32,
    size_dwords: u32,
    shader_register: u32,
    first_sgpr: u8,
    root_param: u16,
    reserved_loc_high: u8,
}

fn encode_fssm_with_user_data_raw(
    d4_limit: u8,
    compute_rsrc2: Option<u32>,
    table_offset_override: Option<u64>,
    entry_count_override: Option<u32>,
    records: &[RawUserDataRecord],
) -> Vec<u8> {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let code_file_start: usize = 0x140;
    let code_header = [0xAAu8; 0x18];
    let code_size = code_header.len() + isa.len();
    let code_end = code_file_start + code_size;
    let table_start = code_end;
    let table_bytes = records.len() * 20;
    let total_len = table_start + table_bytes;
    let payload_len = u64_from_usize(total_len - 16);
    let code_off_rel = u64_from_usize(code_file_start - 0x10);
    let table_off = table_offset_override.unwrap_or_else(|| u64_from_usize(table_start - 0x10));
    let entry_count =
        entry_count_override.unwrap_or_else(|| u32::try_from(records.len()).unwrap_or(u32::MAX));
    let gfx_d4 = u32::from(d4_limit) << 16;

    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"FSSM");
    out[4..8].copy_from_slice(&0x0101u32.to_le_bytes());
    out[8..16].copy_from_slice(&payload_len.to_le_bytes());
    out[0xC0..0xC8].copy_from_slice(&code_off_rel.to_le_bytes());
    out[0xC8..0xD0].copy_from_slice(&u64_from_usize(code_size).to_le_bytes());
    out[0xD4..0xD8].copy_from_slice(&gfx_d4.to_le_bytes());
    out[0xE8..0xF0].copy_from_slice(&table_off.to_le_bytes());
    out[0xF8..0xFC].copy_from_slice(&entry_count.to_le_bytes());
    if let Some(rsrc2) = compute_rsrc2 {
        out[0x138..0x13C].copy_from_slice(&rsrc2.to_le_bytes());
    }
    out[code_file_start..code_file_start + code_header.len()].copy_from_slice(&code_header);
    out[code_file_start + code_header.len()..code_end].copy_from_slice(&isa);

    for (idx, rec) in records.iter().enumerate() {
        let pos = table_start + idx * 20;
        let loc = u32::from(rec.first_sgpr)
            | (u32::from(rec.root_param) << 8)
            | (u32::from(rec.reserved_loc_high) << 24);
        out[pos..pos + 4].copy_from_slice(&rec.kind.to_le_bytes());
        out[pos + 4..pos + 8].copy_from_slice(&rec.dword_offset.to_le_bytes());
        out[pos + 8..pos + 12].copy_from_slice(&rec.size_dwords.to_le_bytes());
        out[pos + 12..pos + 16].copy_from_slice(&rec.shader_register.to_le_bytes());
        out[pos + 16..pos + 20].copy_from_slice(&loc.to_le_bytes());
    }
    out
}

fn encode_fssm_with_user_data(
    user_sgpr_count: u8,
    table_offset_override: Option<u64>,
    entry_count_override: Option<u32>,
    records: &[RawUserDataRecord],
) -> Vec<u8> {
    encode_fssm_with_user_data_raw(
        user_sgpr_count,
        None,
        table_offset_override,
        entry_count_override,
        records,
    )
}

fn decode_fssm_stage(
    stage_type: u16,
    fssm: &[u8],
) -> Result<uvr_shader_core::DecodedContainer, ShaderError> {
    let dxil = encode_console_dxil(stage_type, &[(0x0C, fssm)]);
    decode_container(&encode_dxbc(&[(b"DXIL", &dxil)]))
}

fn decode_fssm(fssm: &[u8]) -> Result<uvr_shader_core::DecodedContainer, ShaderError> {
    decode_fssm_stage(0, fssm)
}

fn rec(
    kind: u32,
    dword_offset: u32,
    size_dwords: u32,
    first_sgpr: u8,
    root_param: u16,
) -> RawUserDataRecord {
    RawUserDataRecord {
        kind,
        dword_offset,
        size_dwords,
        shader_register: 0,
        first_sgpr,
        root_param,
        reserved_loc_high: 0,
    }
}

#[test]
fn decodes_all_six_fssm_user_data_kinds_and_deduplicates_descriptor_tables() {
    let fssm = encode_fssm_with_user_data(
        14,
        None,
        None,
        &[
            rec(0x4, 0, 0, 0, 7),
            rec(0x6, 0, 1, 13, 0),
            rec(0x3, 40, 1, 8, 0),
            rec(0x3, 8, 1, 8, 0),
            rec(0x3, 0, 1, 8, 0),
            rec(0x0, 2, 2, 9, 1),
            rec(0x1, 0, 2, 4, 2),
            rec(0x5, 0, 1, 12, 0),
        ],
    );

    let Ok(parsed) = decode_fssm(&fssm) else {
        panic!("valid FSSM user data table must decode");
    };
    assert_eq!(parsed.register_contract.user_sgpr_count, 14);
    assert_eq!(parsed.user_sgpr_layout.spilled_slots, Vec::new());
    assert_eq!(
        parsed.user_sgpr_layout.slots,
        vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::RootDescriptor { parameter: 2 },
            },
            UserSgprSlot {
                first_sgpr: 8,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 40,
                },
            },
            UserSgprSlot {
                first_sgpr: 9,
                content: UserSgprContent::RootConstants {
                    parameter: 1,
                    dword_offset: 2,
                    count_dwords: 2,
                },
            },
            UserSgprSlot {
                first_sgpr: 12,
                content: UserSgprContent::ResourceHeapBase,
            },
            UserSgprSlot {
                first_sgpr: 13,
                content: UserSgprContent::SamplerHeapBase,
            },
        ]
    );
}

#[test]
fn handles_no_user_data_sentinels_zero_count_and_validates_code_size_bounds() {
    for (sentinel, count) in [
        (0xDEAD_BEEF_DEAD_BEEFu64, 4u32),
        (0u64, 4u32),
        (0xDEAD_BEEFu64, 4u32),
    ] {
        let fssm = encode_fssm_with_user_data(12, Some(sentinel), Some(count), &[]);
        let Ok(parsed) = decode_fssm(&fssm) else {
            panic!("sentinel {sentinel:#x} must decode with empty user-data layout");
        };
        assert_eq!(parsed.register_contract.user_sgpr_count, 12);
        assert_eq!(parsed.user_sgpr_layout.slots, Vec::new());
    }

    let fssm_zero_count = encode_fssm_with_user_data(10, None, Some(0), &[]);
    let Ok(parsed) = decode_fssm(&fssm_zero_count) else {
        panic!("zero entry count must decode with empty user-data layout");
    };
    assert_eq!(parsed.register_contract.user_sgpr_count, 10);
    assert_eq!(parsed.user_sgpr_layout.slots, Vec::new());

    let mut bad_small_size = encode_fssm_with_user_data(12, Some(0), Some(0), &[]);
    bad_small_size[0xC8..0xD0].copy_from_slice(&0x18u64.to_le_bytes());
    assert!(matches!(
        decode_fssm(&bad_small_size),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let mut bad_trunc_size = encode_fssm_with_user_data(12, Some(0), Some(0), &[]);
    bad_trunc_size[0xC8..0xD0].copy_from_slice(&0x200u64.to_le_bytes());
    assert!(matches!(
        decode_fssm(&bad_trunc_size),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::TruncatedHeader,
            ..
        })
    ));
}

#[test]
fn decodes_spilled_compute_slots_and_rejects_gap_or_zero_limit_or_reserved_loc_bits() {
    let rsrc2_4_user_sgprs = 4u32 << 1;
    let fssm_spilled = encode_fssm_with_user_data_raw(
        32,
        Some(rsrc2_4_user_sgprs),
        None,
        None,
        &[
            rec(0x3, 0, 1, 2, 0),
            rec(0x0, 1, 2, 16, 1),
            rec(0x6, 0, 1, 31, 0),
        ],
    );
    let Ok(parsed) = decode_fssm_stage(5, &fssm_spilled) else {
        panic!("compute shader with spilled slots >= 16 must decode");
    };
    assert_eq!(parsed.register_contract.user_sgpr_count, 4);
    assert_eq!(
        parsed.user_sgpr_layout.slots,
        vec![UserSgprSlot {
            first_sgpr: 2,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 0,
            },
        }]
    );
    assert_eq!(
        parsed.user_sgpr_layout.spilled_slots,
        vec![
            UserSgprSlot {
                first_sgpr: 16,
                content: UserSgprContent::RootConstants {
                    parameter: 1,
                    dword_offset: 1,
                    count_dwords: 2,
                },
            },
            UserSgprSlot {
                first_sgpr: 31,
                content: UserSgprContent::SamplerHeapBase,
            },
        ]
    );

    let fssm_gap = encode_fssm_with_user_data_raw(
        32,
        Some(rsrc2_4_user_sgprs),
        None,
        None,
        &[rec(0x6, 0, 1, 8, 0)],
    );
    assert!(matches!(
        decode_fssm_stage(5, &fssm_gap),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let fssm_zero_limit = encode_fssm_with_user_data(0, None, None, &[rec(0x6, 0, 1, 0, 0)]);
    assert!(matches!(
        decode_fssm(&fssm_zero_limit),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let mut bad_loc = rec(0x6, 0, 1, 2, 0);
    bad_loc.reserved_loc_high = 1;
    let fssm_reserved = encode_fssm_with_user_data(12, None, None, &[bad_loc]);
    assert!(matches!(
        decode_fssm(&fssm_reserved),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));
}

#[test]
fn rejects_conflicting_entries_at_same_or_overlapping_sgpr() {
    let cases = [
        vec![rec(0x3, 0, 1, 8, 0), rec(0x3, 8, 1, 8, 1)],
        vec![rec(0x3, 0, 1, 8, 0), rec(0x6, 0, 1, 8, 0)],
        vec![rec(0x0, 0, 1, 8, 1), rec(0x0, 1, 1, 8, 1)],
        vec![rec(0x6, 0, 1, 8, 0), rec(0x6, 0, 1, 8, 0)],
        vec![rec(0x0, 0, 2, 8, 1), rec(0x6, 0, 1, 9, 0)],
    ];
    for records in cases {
        let fssm = encode_fssm_with_user_data(12, None, None, &records);
        assert!(matches!(
            decode_fssm(&fssm),
            Err(ShaderError::InvalidContainer {
                reason: ContainerErrorKind::MalformedHeader,
                ..
            })
        ));
    }
}

#[test]
fn rejects_oob_table_range_sgpr_overflow_unknown_kind_and_invalid_sizes() {
    let oob_count = encode_fssm_with_user_data(12, None, Some(2), &[rec(0x6, 0, 1, 11, 0)]);
    assert!(matches!(
        decode_fssm(&oob_count),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let sgpr_oob = encode_fssm_with_user_data(12, None, None, &[rec(0x0, 0, 2, 11, 1)]);
    assert!(matches!(
        decode_fssm(&sgpr_oob),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let invalid_cases = [
        rec(0x2, 0, 1, 4, 0),
        rec(0x7, 0, 1, 4, 0),
        rec(0x0, 0, 0, 4, 0),
        rec(0x0, u32::MAX, 1, 4, 0),
        rec(0x1, 0, 1, 4, 0),
        rec(0x3, 0, 2, 4, 0),
        rec(0x3, 8_000_001, 1, 4, 0),
        rec(0x4, 0, 1, 0, 0),
        rec(0x5, 0, 2, 4, 0),
        rec(0x6, 0, 2, 4, 0),
    ];
    for bad in invalid_cases {
        let fssm = encode_fssm_with_user_data(12, None, None, &[bad]);
        assert!(matches!(
            decode_fssm(&fssm),
            Err(ShaderError::InvalidContainer {
                reason: ContainerErrorKind::MalformedHeader,
                ..
            })
        ));
    }
}

#[test]
fn accumulates_descriptor_table_max_dword_offset_across_multiple_tables_and_offsets() {
    let fssm = encode_fssm_with_user_data(
        10,
        None,
        None,
        &[
            rec(0x3, 0, 1, 4, 0),
            rec(0x3, 688, 1, 4, 0),
            rec(0x3, 1568, 1, 4, 0),
            rec(0x3, 128, 1, 4, 0),
            rec(0x3, 40, 1, 5, 1),
            rec(0x3, 0, 1, 5, 1),
            rec(0x3, 16, 1, 5, 1),
        ],
    );
    let Ok(parsed) = decode_fssm(&fssm) else {
        panic!("multi-table FSSM user data must decode");
    };
    assert_eq!(
        parsed.user_sgpr_layout.slots,
        vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 1568,
                },
            },
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::DescriptorTable {
                    parameter: 1,
                    max_dword_offset: 40,
                },
            },
        ]
    );
}
