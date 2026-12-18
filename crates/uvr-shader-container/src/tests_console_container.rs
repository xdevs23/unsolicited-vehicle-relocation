// SPDX-License-Identifier: MIT

use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, ContainerDecoderSlot, ContainerErrorKind, DecodedContainer, InterpolationMode,
    RegisterContract, ResourceBinding, ResourceKind, ShaderError, ShaderStage, WaveSize,
};

use crate::register;
use crate::tests::encode_dxbc;

const CODE_END_SENTINEL: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const XDAT_TABLE_OFFSET: u32 = 36;

pub(crate) fn decode_container(raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(decoder) = store.one::<ContainerDecoderSlot>() else {
        panic!("decoder must be registered");
    };
    decoder.decode(raw)
}

pub(crate) fn encode_fssm(isa: &[u8], use_sentinel_code_end: bool) -> Vec<u8> {
    let code_off: usize = 0x100;
    let prologue = [0xAAu8; 0x28];
    let code_size = prologue.len() + isa.len();
    let total_len = code_off + code_size;
    let payload_len = u64::try_from(total_len - 16).unwrap_or(0);
    let code_off_u64 = u64::try_from(code_off).unwrap_or(0);
    let code_size_u64 = u64::try_from(code_size).unwrap_or(0);
    let code_end_u64 = if use_sentinel_code_end {
        CODE_END_SENTINEL
    } else {
        u64::try_from(total_len).unwrap_or(0)
    };

    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"FSSM");
    out[4..8].copy_from_slice(&0x0101u32.to_le_bytes());
    out[8..16].copy_from_slice(&payload_len.to_le_bytes());
    out[0xC0..0xC8].copy_from_slice(&code_off_u64.to_le_bytes());
    out[0xC8..0xD0].copy_from_slice(&code_size_u64.to_le_bytes());
    out[0xE8..0xF0].copy_from_slice(&code_end_u64.to_le_bytes());
    out[code_off..code_off + prologue.len()].copy_from_slice(&prologue);
    out[code_off + prologue.len()..total_len].copy_from_slice(isa);
    out
}

fn encode_xbch(uncompressed: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    assert!(
        encoder.write_all(uncompressed).is_ok(),
        "zlib write must succeed"
    );
    let Ok(compressed) = encoder.finish() else {
        panic!("zlib finish must succeed");
    };
    let comp_len = u64::try_from(compressed.len()).unwrap_or(0);
    let uncomp_len = u64::try_from(uncompressed.len()).unwrap_or(0);

    let mut out = Vec::with_capacity(24 + compressed.len());
    out.extend_from_slice(b"XBCH");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&comp_len.to_le_bytes());
    out.extend_from_slice(&uncomp_len.to_le_bytes());
    out.extend_from_slice(&compressed);
    out
}

pub(crate) fn encode_console_dxil(stage_type: u16, entries: &[(u32, &[u8])]) -> Vec<u8> {
    let program_version = (u32::from(stage_type) << 16) | 0x0066;
    let entry_count = u32::try_from(entries.len()).unwrap_or(0);
    let table_bytes = entry_count * 12;
    let mut cursor = 36usize + usize::try_from(table_bytes).unwrap_or(0);
    let mut offsets = Vec::with_capacity(entries.len());
    for &(_, blob) in entries {
        offsets.push(cursor);
        cursor += blob.len();
    }
    let bitcode_offset = u32::try_from(cursor - 8).unwrap_or(0);

    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(&program_version.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&0x0106u32.to_le_bytes());
    out.extend_from_slice(&bitcode_offset.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    out.extend_from_slice(b"XDAT");
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&XDAT_TABLE_OFFSET.to_le_bytes());
    for (&(tag, blob), &off) in entries.iter().zip(&offsets) {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&u32::try_from(off).unwrap_or(0).to_le_bytes());
        out.extend_from_slice(&u32::try_from(blob.len()).unwrap_or(0).to_le_bytes());
    }
    for &(_, blob) in entries {
        out.extend_from_slice(blob);
    }
    out
}

fn encode_psv0(
    runtime_info_size: usize,
    min_wave_lanes: u8,
    workgroup: Option<[u32; 3]>,
    bind_info_size: usize,
    entries: &[(u32, u32, u32, u32, u32)],
) -> Vec<u8> {
    let mut runtime_info = vec![0u8; runtime_info_size];
    if runtime_info_size >= 24 {
        runtime_info[16] = min_wave_lanes;
    }
    if let Some([x, y, z]) = workgroup
        && runtime_info_size >= 48
    {
        runtime_info[36..40].copy_from_slice(&x.to_le_bytes());
        runtime_info[40..44].copy_from_slice(&y.to_le_bytes());
        runtime_info[44..48].copy_from_slice(&z.to_le_bytes());
    }

    let mut out = Vec::new();
    out.extend_from_slice(&u32::try_from(runtime_info_size).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&runtime_info);
    out.extend_from_slice(&u32::try_from(entries.len()).unwrap_or(0).to_le_bytes());
    if !entries.is_empty() {
        out.extend_from_slice(&u32::try_from(bind_info_size).unwrap_or(0).to_le_bytes());
        for &(res_type, space, lower, upper, res_kind) in entries {
            let mut row = vec![0u8; bind_info_size];
            row[0..4].copy_from_slice(&res_type.to_le_bytes());
            row[4..8].copy_from_slice(&space.to_le_bytes());
            row[8..12].copy_from_slice(&lower.to_le_bytes());
            row[12..16].copy_from_slice(&upper.to_le_bytes());
            if bind_info_size >= 24 {
                row[16..20].copy_from_slice(&res_kind.to_le_bytes());
            }
            out.extend_from_slice(&row);
        }
    }
    out
}

fn encode_isg1(elements: &[(u32, u32)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + elements.len() * 32);
    out.extend_from_slice(&u32::try_from(elements.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for &(sys_val, reg) in elements {
        let mut row = [0u8; 32];
        row[12..16].copy_from_slice(&sys_val.to_le_bytes());
        row[20..24].copy_from_slice(&reg.to_le_bytes());
        out.extend_from_slice(&row);
    }
    out
}

fn encode_minimal_rts0_cbv(shader_register: u32, register_space: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for word in [
        1u32,
        1,
        24,
        0,
        0,
        0,
        2,
        0,
        36,
        shader_register,
        register_space,
    ] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

const fn binding(set: u32, slot: u32, kind: ResourceKind, count: BindingCount) -> ResourceBinding {
    ResourceBinding {
        set,
        binding: slot,
        kind,
        count,
    }
}

#[test]
fn decodes_console_vertex_xbch_with_psv0_resource_mapping() {
    let isa = [0x01, 0x02, 0x03, 0x04, 0x00, 0x00, 0x81, 0xBF];
    let xbch = encode_xbch(&encode_fssm(&isa, false));
    let dxil = encode_console_dxil(1, &[(0x01, &[0u8; 4]), (0x0D, &xbch)]);
    let psv0 = encode_psv0(
        24,
        32,
        None,
        24,
        &[
            (1, 0, 0, 0, 0),
            (2, 0, 1, 2, 2),
            (2, 1, 3, 3, 10),
            (3, 0, 4, u32::MAX, 0),
            (5, 0, 0, 0, 2),
            (5, 0, 1, 1, 10),
            (7, 2, 0, 1, 0),
            (9, 0, 0, 0, 0),
            (0, 0, 9, 9, 0),
            (12, 0, 10, 10, 0),
        ],
    );
    let isg1 = encode_isg1(&[(0, 2), (1, 9), (0, 0), (0, 1), (0, 1)]);
    let dxbc = encode_dxbc(&[(b"ISG1", &isg1), (b"PSV0", &psv0), (b"DXIL", &dxil)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("valid console Vertex DXBC must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Vertex);
    assert_eq!(parsed.hw_stage, ShaderStage::Vertex);
    assert_eq!(parsed.bytecode, isa);
    assert_eq!(
        parsed.register_contract,
        RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            interpolants: vec![
                (0, InterpolationMode::Smooth),
                (1, InterpolationMode::Smooth),
                (2, InterpolationMode::Smooth),
            ],
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        }
    );
    assert_eq!(
        parsed.bindings,
        vec![
            binding(0, 0, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
            binding(1, 1, ResourceKind::SampledTexture, BindingCount::Fixed(2)),
            binding(0, 3, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
            binding(0, 4, ResourceKind::StorageBuffer, BindingCount::Unbounded),
            binding(3, 0, ResourceKind::StorageTexture, BindingCount::Fixed(1)),
            binding(0, 1, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
            binding(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(2)),
            binding(2, 0, ResourceKind::Sampler, BindingCount::Fixed(1)),
        ]
    );
    assert_eq!(parsed.content_digest, *blake3::hash(&dxbc).as_bytes());
}

#[test]
fn decodes_console_compute_wave64_workgroup_and_sentinel_code_end() {
    let isa = [0x10, 0x20, 0x30, 0x40, 0x00, 0x00, 0x81, 0xBF];
    let fssm = encode_fssm(&isa, true);
    let dxil = encode_console_dxil(5, &[(0x0C, &fssm)]);
    let psv0 = encode_psv0(48, 64, Some([8, 4, 2]), 16, &[]);
    let isg1 = encode_isg1(&[(0, 0)]);
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil), (b"PSV0", &psv0), (b"ISG1", &isg1)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("valid console Compute DXBC with sentinel code_end must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Compute);
    assert_eq!(parsed.hw_stage, ShaderStage::Compute);
    assert_eq!(parsed.bytecode, isa);
    assert_eq!(parsed.register_contract.wave_size, WaveSize::Wave64);
    assert_eq!(parsed.register_contract.workgroup_size, [8, 4, 2]);
    assert_eq!(parsed.register_contract.interpolants, Vec::new());
}

#[test]
fn decodes_console_fragment_isg1_interpolants_and_merges_rts0() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let xbch = encode_xbch(&encode_fssm(&isa, false));
    let dxil = encode_console_dxil(0, &[(0x0D, &xbch)]);
    let psv0 = encode_psv0(24, 0, None, 16, &[(1, 0, 0, 0, 0)]);
    let isg1 = encode_isg1(&[(1, 0), (0, 2), (0, 2), (0, 5), (2, 7)]);
    let rts0 = encode_minimal_rts0_cbv(1, 0);
    let dxbc = encode_dxbc(&[
        (b"DXIL", &dxil),
        (b"PSV0", &psv0),
        (b"ISG1", &isg1),
        (b"RTS0", &rts0),
    ]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("valid console Fragment DXBC must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Fragment);
    assert_eq!(
        parsed.register_contract.interpolants,
        vec![
            (2, InterpolationMode::Smooth),
            (5, InterpolationMode::Smooth),
        ]
    );
    assert_eq!(
        parsed.bindings,
        vec![
            binding(0, 0, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
            binding(0, 1, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
        ]
    );
}

#[test]
fn decodes_remaining_console_shader_stages() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let fssm = encode_fssm(&isa, false);
    let cases = [
        (2u16, ShaderStage::Geometry),
        (3, ShaderStage::TessellationControl),
        (4, ShaderStage::TessellationEvaluation),
        (13, ShaderStage::Mesh),
        (14, ShaderStage::Task),
    ];
    for (stage_code, expected) in cases {
        let dxil = encode_console_dxil(stage_code, &[(0x0C, &fssm)]);
        let Ok(parsed) = decode_container(&encode_dxbc(&[(b"DXIL", &dxil)])) else {
            panic!("stage code {stage_code} must decode");
        };
        assert_eq!(parsed.stage, expected);
        assert_eq!(parsed.hw_stage, expected);
    }

    let bad_stage = encode_console_dxil(99, &[(0x0C, &fssm)]);
    assert!(matches!(
        decode_container(&encode_dxbc(&[(b"DXIL", &bad_stage)])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::InvalidMetadata,
            ..
        })
    ));
}

#[test]
fn rejects_malformed_and_bad_zlib_console_containers() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let fssm = encode_fssm(&isa, false);
    let xbch = encode_xbch(&fssm);

    let mut plain_dxil = vec![0u8; 28];
    plain_dxil[0..4].copy_from_slice(&0x0001_0066u32.to_le_bytes());
    plain_dxil[8..12].copy_from_slice(b"DXIL");
    plain_dxil[16..20].copy_from_slice(&16u32.to_le_bytes());
    assert!(matches!(
        decode_container(&encode_dxbc(&[(b"DXIL", &plain_dxil)])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::UnsupportedChunk,
            ..
        })
    ));

    let mut bad_zlib = xbch.clone();
    bad_zlib[24] ^= 0xFF;
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(1, &[(0x0D, &bad_zlib)]),
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let mut short_uncomp = xbch.clone();
    let short_len = u64::try_from(fssm.len() - 4).unwrap_or(0);
    short_uncomp[16..24].copy_from_slice(&short_len.to_le_bytes());
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(1, &[(0x0D, &short_uncomp)]),
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let mut bad_xbch_ver = xbch;
    bad_xbch_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(1, &[(0x0D, &bad_xbch_ver)]),
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::UnsupportedVersion { version: 2 },
            ..
        })
    ));

    let mut bad_fssm_ver = fssm;
    bad_fssm_ver[4..8].copy_from_slice(&0x0200u32.to_le_bytes());
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(1, &[(0x0C, &bad_fssm_ver)]),
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::UnsupportedVersion { version: 0x0200 },
            ..
        })
    ));
}

#[test]
fn decodes_console_dxil_when_entry_table_offset_is_not_entry_count_times_entry_len() {
    let isa = [0x10, 0x20, 0x30, 0x40, 0x00, 0x00, 0x81, 0xBF];
    let xbch = encode_xbch(&encode_fssm(&isa, false));
    let dxil = encode_console_dxil(
        5,
        &[
            (0x07, &[0u8; 64]),
            (0x0A, &[1u8; 17]),
            (0x12, &[2u8; 16]),
            (0x0D, &xbch),
            (0x10, &[3u8; 16]),
        ],
    );
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("five-entry console DXIL must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Compute);
    assert_eq!(parsed.bytecode, isa);
}

#[test]
fn rejects_duplicate_and_truncated_console_chunks() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let valid_dxil = encode_console_dxil(1, &[(0x0D, &encode_xbch(&encode_fssm(&isa, false)))]);

    assert!(matches!(
        decode_container(&encode_dxbc(&[(b"DXIL", &valid_dxil[..20])])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::TruncatedHeader,
            ..
        })
    ));

    assert!(matches!(
        decode_container(&encode_dxbc(&[
            (b"DXIL", &valid_dxil),
            (b"DXIL", &valid_dxil)
        ])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let psv0 = encode_psv0(24, 0, None, 16, &[]);
    assert!(matches!(
        decode_container(&encode_dxbc(&[
            (b"DXIL", &valid_dxil),
            (b"PSV0", &psv0),
            (b"PSV0", &psv0),
        ])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let isg1 = encode_isg1(&[]);
    assert!(matches!(
        decode_container(&encode_dxbc(&[
            (b"DXIL", &valid_dxil),
            (b"ISG1", &isg1),
            (b"ISG1", &isg1),
        ])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let truncated_psv0 = [24u32.to_le_bytes().as_slice(), &[0u8; 8]].concat();
    assert!(matches!(
        decode_container(&encode_dxbc(&[
            (b"DXIL", &valid_dxil),
            (b"PSV0", &truncated_psv0),
        ])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::TruncatedHeader,
            ..
        })
    ));

    let truncated_isg1 = [1u32.to_le_bytes().as_slice(), &8u32.to_le_bytes()].concat();
    assert!(matches!(
        decode_container(&encode_dxbc(&[
            (b"DXIL", &valid_dxil),
            (b"ISG1", &truncated_isg1),
        ])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::TruncatedHeader,
            ..
        })
    ));

    let inverted_bounds_psv0 = encode_psv0(24, 0, None, 16, &[(1, 0, 5, 2, 0)]);
    assert!(matches!(
        decode_container(&encode_dxbc(&[
            (b"DXIL", &valid_dxil),
            (b"PSV0", &inverted_bounds_psv0),
        ])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::InvalidMetadata,
            ..
        })
    ));
}
