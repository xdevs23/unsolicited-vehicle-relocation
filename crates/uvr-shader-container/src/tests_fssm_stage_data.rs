// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    ContainerErrorKind, PsConservativeZ, PsInterpolantDesc, PsStageContract, ShaderError,
    ShaderStage, VsInputAttr, VsOutputAttr, VsStageContract, WaveSize,
};

use crate::tests::encode_dxbc;
use crate::tests_console_container::{
    decode_container, encode_console_dxil, encode_psv0, u64_from_usize,
};

fn build_fssm_with_slot(
    slot_file_offset: Option<usize>,
    record_offset: usize,
    code_file_start: usize,
    flags: u32,
    isa: &[u8],
    fill: impl FnOnce(&mut [u8], usize, usize),
) -> Vec<u8> {
    let code_header = [0xAAu8; 0x18];
    let code_size = code_header.len() + isa.len();
    let total_len = code_file_start + code_size;
    let payload_len = u64_from_usize(total_len - 16);
    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"FSSM");
    out[4..8].copy_from_slice(&0x0101u32.to_le_bytes());
    out[8..16].copy_from_slice(&payload_len.to_le_bytes());

    if let Some(slot_off) = slot_file_offset {
        out[0x10..0x18].copy_from_slice(&6u64.to_le_bytes());
        let rel = u64_from_usize(record_offset - 0x10);
        out[slot_off..slot_off + 8].copy_from_slice(&rel.to_le_bytes());
    }

    let code_off_rel = u64_from_usize(code_file_start - 0x10);
    out[record_offset..record_offset + 8].copy_from_slice(&code_off_rel.to_le_bytes());
    out[record_offset + 8..record_offset + 16]
        .copy_from_slice(&u64_from_usize(code_size).to_le_bytes());
    out[record_offset + 0x14..record_offset + 0x18].copy_from_slice(&flags.to_le_bytes());
    out[record_offset + 0x28..record_offset + 0x30]
        .copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());

    let stage_start = record_offset + 0x54;
    fill(&mut out, record_offset, stage_start);
    out[code_file_start..code_file_start + code_header.len()].copy_from_slice(&code_header);
    out[code_file_start + code_header.len()..total_len].copy_from_slice(isa);
    out
}

#[test]
fn parses_wave_size_bit5_and_slot_table_for_vs_ps_and_cs() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let cases = [
        (1u16, ShaderStage::Vertex, 0x38usize, 0xD0usize),
        (0, ShaderStage::Fragment, 0x40, 0xE0),
        (5, ShaderStage::Compute, 0x70, 0xF0),
    ];
    for (stage_code, expected_stage, slot_off, rec_off) in cases {
        for (flags, expected_wave) in [(0u32, WaveSize::Wave64), (1u32 << 5, WaveSize::Wave32)] {
            let fssm = build_fssm_with_slot(
                Some(slot_off),
                rec_off,
                rec_off + 0x100,
                flags,
                &isa,
                |_, _, _| {},
            );
            let dxil = encode_console_dxil(stage_code, &[(0x0C, &fssm)]);
            let Ok(parsed) = decode_container(&encode_dxbc(&[(b"DXIL", &dxil)])) else {
                panic!("stage {expected_stage:?} wave {expected_wave:?} must decode");
            };
            assert_eq!(parsed.stage, expected_stage);
            assert_eq!(parsed.register_contract.wave_size, expected_wave);
        }
    }
}

#[test]
fn parses_cs_workgroup_size_from_fssm_and_allows_psv0_override() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let fssm = build_fssm_with_slot(
        Some(0x70),
        0xC0,
        0x160,
        1 << 5,
        &isa,
        |buf, _, stage_start| {
            let rsrc2 = (4u32 << 1) | (1 << 7) | (2 << 11);
            buf[stage_start + 0x24..stage_start + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
            buf[stage_start + 0x28..stage_start + 0x2C].copy_from_slice(&8u32.to_le_bytes());
            buf[stage_start + 0x2C..stage_start + 0x30].copy_from_slice(&4u32.to_le_bytes());
            buf[stage_start + 0x30..stage_start + 0x34].copy_from_slice(&2u32.to_le_bytes());
        },
    );
    let dxil = encode_console_dxil(5, &[(0x0C, &fssm)]);
    let Ok(parsed) = decode_container(&encode_dxbc(&[(b"DXIL", &dxil)])) else {
        panic!("CS FSSM with workgroup size must decode");
    };
    assert_eq!(parsed.register_contract.wave_size, WaveSize::Wave32);
    assert_eq!(parsed.register_contract.workgroup_size, [8, 4, 2]);
    assert_eq!(parsed.register_contract.user_sgpr_count, 4);
    assert_eq!(parsed.register_contract.input_vgpr_count, 3);

    let psv0 = encode_psv0(48, 0, Some([16, 1, 1]), 16, &[]);
    let Ok(overridden) = decode_container(&encode_dxbc(&[(b"DXIL", &dxil), (b"PSV0", &psv0)]))
    else {
        panic!("CS FSSM with PSV0 override must decode");
    };
    assert_eq!(overridden.register_contract.workgroup_size, [16, 1, 1]);
}

#[test]
fn parses_ps_stage_data_and_applies_32_abgr_export_patches() {
    let original_isa: Vec<u8> = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0xBF81_0000]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let patched_words = [0xF800_180Fu32, 0x0302_0100u32];

    let fssm = build_fssm_with_slot(
        Some(0x40),
        0xC0,
        0xC0 + 0x54 + 0xE00,
        (6 << 16) | (1 << 5),
        &original_isa,
        |buf, _, e| {
            buf[e + 0x124..e + 0x128].copy_from_slice(&2u32.to_le_bytes());
            buf[e + 0x24..e + 0x2C].copy_from_slice(&[6, 1, 0x0F, 0, 0, 0, 0, 0x02]);
            buf[e + 0x2C..e + 0x34].copy_from_slice(&[6, 2, 0x0F, 1, 0, 3, 0, 0x1B]);
            buf[e + 0x134..e + 0x138].copy_from_slice(&0x1F02u32.to_le_bytes());
            let db_ctrl = (1u32 << 0) | (2u32 << 13);
            buf[e + 0x138..e + 0x13C].copy_from_slice(&db_ctrl.to_le_bytes());
            buf[e + 0x13C..e + 0x140].copy_from_slice(&0x00F0_0F00u32.to_le_bytes());

            buf[e + 0x148..e + 0x14C].copy_from_slice(&2u32.to_le_bytes());
            for slot in 0..8usize {
                let rec = e + 0x14C + slot * 0x194;
                buf[rec..rec + 4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            }
            let rec0 = e + 0x14C;
            let payload_dword_off = (0x18u32 + 4) / 4;
            buf[rec0..rec0 + 4].copy_from_slice(&payload_dword_off.to_le_bytes());
            let v9_off = rec0 + 4 + 9 * 40;
            buf[v9_off..v9_off + 4].copy_from_slice(&patched_words[0].to_le_bytes());
            buf[v9_off + 4..v9_off + 8].copy_from_slice(&patched_words[1].to_le_bytes());
        },
    );

    let dxil = encode_console_dxil(0, &[(0x0C, &fssm)]);
    let Ok(parsed) = decode_container(&encode_dxbc(&[(b"DXIL", &dxil)])) else {
        panic!("PS FSSM with stage data and export patches must decode");
    };
    assert_eq!(parsed.register_contract.wave_size, WaveSize::Wave32);
    assert_eq!(parsed.register_contract.user_sgpr_count, 6);

    let expected_ps = PsStageContract {
        interpolants: vec![
            PsInterpolantDesc {
                usage: 6,
                row: 1,
                channel_mask: 0x0F,
                attr: 0,
                second_row: 0,
                flags: 0x02,
            },
            PsInterpolantDesc {
                usage: 6,
                row: 2,
                channel_mask: 0x0F,
                attr: 1,
                second_row: 3,
                flags: 0x1B,
            },
        ],
        spi_ps_input_addr: 0x1F02,
        db_shader_control: (1 << 0) | (2 << 13),
        cb_shader_mask: 0x00F0_0F00,
    };
    assert_eq!(parsed.register_contract.ps_stage, Some(expected_ps.clone()));
    assert!(expected_ps.exports_depth());
    assert!(!expected_ps.early_fragment_tests());
    assert_eq!(expected_ps.conservative_z(), PsConservativeZ::DepthGreater);
    assert_eq!(expected_ps.map_mrt_export_location(0), Some(2));
    assert_eq!(expected_ps.map_mrt_export_location(1), Some(5));
    assert_eq!(expected_ps.map_mrt_export_location(2), None);

    let expected_isa: Vec<u8> = [
        0x1111_1111u32,
        patched_words[0],
        patched_words[1],
        0xBF81_0000,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    assert_eq!(parsed.bytecode, expected_isa);
}

#[test]
fn parses_vs_stage_data_and_rejects_out_of_bounds_counts() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let fssm = build_fssm_with_slot(
        Some(0x38),
        0xC0,
        0xC0 + 0x54 + 0x1A0,
        (1 << 2) | (8 << 16),
        &isa,
        |buf, r, e| {
            buf[r + 0x18..r + 0x1C].copy_from_slice(&6u32.to_le_bytes());
            buf[e + 0xC4..e + 0xC8].copy_from_slice(&2u32.to_le_bytes());
            buf[e + 0x24..e + 0x29].copy_from_slice(&[0, 0, 0x07, 4, 2]);
            buf[e + 0x29..e + 0x2E].copy_from_slice(&[6, 1, 0x03, 7, 1]);
            buf[e + 0x188..e + 0x18C].copy_from_slice(&1u32.to_le_bytes());
            buf[e + 0xC8..e + 0xCE].copy_from_slice(&[6, 2, 0, 0, 0, 0]);
        },
    );
    let dxil = encode_console_dxil(1, &[(0x0C, &fssm)]);
    let Ok(parsed) = decode_container(&encode_dxbc(&[(b"DXIL", &dxil)])) else {
        panic!("VS FSSM with stage data must decode");
    };
    assert_eq!(parsed.register_contract.wave_size, WaveSize::Wave64);
    assert_eq!(
        parsed.register_contract.vs_stage,
        Some(VsStageContract {
            has_fetch_subroutine: true,
            fetch_sgpr: Some(6),
            inputs: vec![
                VsInputAttr {
                    usage: 0,
                    row: 0,
                    channel_mask: 0x07,
                    base_vgpr: 4,
                    max_channel: 2,
                },
                VsInputAttr {
                    usage: 6,
                    row: 1,
                    channel_mask: 0x03,
                    base_vgpr: 7,
                    max_channel: 1,
                },
            ],
            outputs: vec![VsOutputAttr {
                usage: 6,
                row: 2,
                param: 0,
            }],
        })
    );

    let invalid_ps_patch =
        build_fssm_with_slot(None, 0xC0, 0xC0 + 0x54 + 0xE00, 0, &isa, |buf, _, e| {
            buf[e + 0x148..e + 0x14C].copy_from_slice(&11u32.to_le_bytes());
        });
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(0, &[(0x0C, &invalid_ps_patch)])
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let invalid_vs_inputs =
        build_fssm_with_slot(None, 0xC0, 0xC0 + 0x54 + 0x1A0, 0, &isa, |buf, _, e| {
            buf[e + 0xC4..e + 0xC8].copy_from_slice(&33u32.to_le_bytes());
        });
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(1, &[(0x0C, &invalid_vs_inputs)])
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));
}

#[test]
fn rejects_malformed_ps_export_patch_offsets_invalid_cs_workgroups_and_low_slot_records() {
    let isa = 0xBF81_0000u32.to_le_bytes();

    for bad_dword_off in [5u32, 7u32] {
        let bad_patch =
            build_fssm_with_slot(None, 0xC0, 0xC0 + 0x54 + 0xE00, 0, &isa, |buf, _, e| {
                buf[e + 0x148..e + 0x14C].copy_from_slice(&1u32.to_le_bytes());
                for slot in 0..8usize {
                    let rec = e + 0x14C + slot * 0x194;
                    buf[rec..rec + 4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                }
                let rec0 = e + 0x14C;
                buf[rec0..rec0 + 4].copy_from_slice(&bad_dword_off.to_le_bytes());
            });
        assert!(matches!(
            decode_container(&encode_dxbc(&[(
                b"DXIL",
                &encode_console_dxil(0, &[(0x0C, &bad_patch)])
            )])),
            Err(ShaderError::InvalidContainer {
                reason: ContainerErrorKind::MalformedHeader,
                ..
            })
        ));
    }

    for [x, y, z] in [[32u32, 32, 2], [8, 0, 1], [u32::MAX, 2, 1]] {
        let bad_cs = build_fssm_with_slot(Some(0x70), 0xC0, 0x160, 1 << 5, &isa, |buf, _, e| {
            let rsrc2 = 4u32 << 1;
            buf[e + 0x24..e + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
            buf[e + 0x28..e + 0x2C].copy_from_slice(&x.to_le_bytes());
            buf[e + 0x2C..e + 0x30].copy_from_slice(&y.to_le_bytes());
            buf[e + 0x30..e + 0x34].copy_from_slice(&z.to_le_bytes());
        });
        assert!(matches!(
            decode_container(&encode_dxbc(&[(
                b"DXIL",
                &encode_console_dxil(5, &[(0x0C, &bad_cs)])
            )])),
            Err(ShaderError::InvalidContainer {
                reason: ContainerErrorKind::MalformedHeader,
                ..
            })
        ));
    }

    for (stage_code, slot_off, bad_rel) in [
        (1u16, 0x38usize, 0x48usize),
        (0, 0x40, 0x48),
        (5, 0x70, 0x60),
    ] {
        let mut fssm = build_fssm_with_slot(Some(slot_off), 0xC0, 0x160, 0, &isa, |_, _, _| {});
        fssm[slot_off..slot_off + 8].copy_from_slice(&u64_from_usize(bad_rel).to_le_bytes());
        assert!(matches!(
            decode_container(&encode_dxbc(&[(
                b"DXIL",
                &encode_console_dxil(stage_code, &[(0x0C, &fssm)])
            )])),
            Err(ShaderError::InvalidContainer {
                reason: ContainerErrorKind::MalformedHeader,
                ..
            })
        ));
    }
}
