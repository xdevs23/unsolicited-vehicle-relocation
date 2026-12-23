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

fn u32_from_usize(value: usize) -> u32 {
    let Ok(converted) = u32::try_from(value) else {
        panic!("test length {value} must fit in u32");
    };
    converted
}

pub(crate) fn u64_from_usize(value: usize) -> u64 {
    let Ok(converted) = u64::try_from(value) else {
        panic!("test length {value} must fit in u64");
    };
    converted
}

pub(crate) fn decode_container(raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(decoder) = store.one::<ContainerDecoderSlot>() else {
        panic!("decoder must be registered");
    };
    decoder.decode(raw)
}

pub(crate) fn encode_fssm(isa: &[u8], use_sentinel_code_end: bool) -> Vec<u8> {
    let code_file_start: usize = 0x100;
    let code_header = [0xAAu8; 0x18];
    let code_size = code_header.len() + isa.len();
    let total_len = code_file_start + code_size;
    let payload_len = u64_from_usize(total_len - 16);
    let code_off_rel = u64_from_usize(code_file_start - 0x10);
    let code_size_u64 = u64_from_usize(code_size);
    let user_data_off_u64 = if use_sentinel_code_end {
        CODE_END_SENTINEL
    } else {
        0
    };

    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"FSSM");
    out[4..8].copy_from_slice(&0x0101u32.to_le_bytes());
    out[8..16].copy_from_slice(&payload_len.to_le_bytes());
    out[0xC0..0xC8].copy_from_slice(&code_off_rel.to_le_bytes());
    out[0xC8..0xD0].copy_from_slice(&code_size_u64.to_le_bytes());
    out[0xE8..0xF0].copy_from_slice(&user_data_off_u64.to_le_bytes());
    out[code_file_start..code_file_start + code_header.len()].copy_from_slice(&code_header);
    out[code_file_start + code_header.len()..total_len].copy_from_slice(isa);
    out
}

pub(crate) fn encode_xbch(uncompressed: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    assert!(
        encoder.write_all(uncompressed).is_ok(),
        "zlib write must succeed"
    );
    let Ok(compressed) = encoder.finish() else {
        panic!("zlib finish must succeed");
    };
    let comp_len = u64_from_usize(compressed.len());
    let uncomp_len = u64_from_usize(uncompressed.len());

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
    let entry_count = u32_from_usize(entries.len());
    let mut cursor = 36usize + entries.len() * 12;
    let mut offsets = Vec::with_capacity(entries.len());
    for &(_, blob) in entries {
        offsets.push(cursor);
        cursor += blob.len();
    }
    let bitcode_offset = u32_from_usize(cursor - 8);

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
        out.extend_from_slice(&u32_from_usize(off).to_le_bytes());
        out.extend_from_slice(&u32_from_usize(blob.len()).to_le_bytes());
    }
    for &(_, blob) in entries {
        out.extend_from_slice(blob);
    }
    out
}

pub(crate) fn encode_psv0(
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
    out.extend_from_slice(&u32_from_usize(runtime_info_size).to_le_bytes());
    out.extend_from_slice(&runtime_info);
    out.extend_from_slice(&u32_from_usize(entries.len()).to_le_bytes());
    if !entries.is_empty() {
        out.extend_from_slice(&u32_from_usize(bind_info_size).to_le_bytes());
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

pub(crate) fn encode_isg1(elements: &[(u32, u32)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + elements.len() * 32);
    out.extend_from_slice(&u32_from_usize(elements.len()).to_le_bytes());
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
    ResourceBinding::new(set, slot, kind, count)
}

#[test]
fn decodes_console_vertex_xbch_with_psv0_resource_mapping() {
    let isa = [0x01, 0x02, 0x03, 0x04, 0x00, 0x00, 0x81, 0xBF];
    let mut fssm = encode_fssm(&isa, false);
    fssm[0xD4..0xD8].copy_from_slice(&(1u32 << 5).to_le_bytes());
    let xbch = encode_xbch(&fssm);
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
            user_sgpr_count: 0,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: vec![
                (0, InterpolationMode::Smooth),
                (1, InterpolationMode::Smooth),
                (2, InterpolationMode::Smooth),
            ],
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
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
    assert_eq!(parsed.register_contract.user_sgpr_count, 16);
    assert_eq!(parsed.register_contract.input_vgpr_count, 3);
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

fn encode_fssm_with_header(
    isa: &[u8],
    code_file_start: usize,
    gfx_d4: u32,
    compute_rsrc2: u32,
) -> Vec<u8> {
    let code_header = [0xAAu8; 0x18];
    let code_size = code_header.len() + isa.len();
    let total_len = code_file_start + code_size;
    let payload_len = u64_from_usize(total_len - 16);
    let code_off_rel = u64_from_usize(code_file_start - 0x10);
    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"FSSM");
    out[4..8].copy_from_slice(&0x0101u32.to_le_bytes());
    out[8..16].copy_from_slice(&payload_len.to_le_bytes());
    out[0xC0..0xC8].copy_from_slice(&code_off_rel.to_le_bytes());
    out[0xC8..0xD0].copy_from_slice(&u64_from_usize(code_size).to_le_bytes());
    out[0xD4..0xD8].copy_from_slice(&gfx_d4.to_le_bytes());
    out[0xE8..0xF0].copy_from_slice(&CODE_END_SENTINEL.to_le_bytes());
    if code_file_start >= 0x140 {
        out[0x138..0x13C].copy_from_slice(&compute_rsrc2.to_le_bytes());
    }
    out[code_file_start..code_file_start + code_header.len()].copy_from_slice(&code_header);
    out[code_file_start + code_header.len()..total_len].copy_from_slice(isa);
    out
}

#[test]
fn parses_compute_pgm_rsrc2_for_1d_2d_3d_and_zero_user_sgprs() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let cases = [
        (0x0000_0094u32, 10u8, 1u8, [true, false, false]),
        (0x0000_098Cu32, 6u8, 2u8, [true, true, false]),
        (0x0000_138Eu32, 7u8, 3u8, [true, true, true]),
        (0x0000_1880u32, 0u8, 3u8, [true, false, false]),
        (0x0000_0020u32, 16u8, 1u8, [false; 3]),
    ];
    for (rsrc2, expected_sgprs, expected_vgprs, expected_tgid) in cases {
        let fssm = encode_fssm_with_header(&isa, 0x140, 0, rsrc2);
        let dxil = encode_console_dxil(5, &[(0x0C, &fssm)]);
        let dxbc = encode_dxbc(&[(b"DXIL", &dxil)]);
        let Ok(parsed) = decode_container(&dxbc) else {
            panic!("compute container with rsrc2={rsrc2:#x} must decode");
        };
        assert_eq!(parsed.register_contract.user_sgpr_count, expected_sgprs);
        assert_eq!(parsed.register_contract.input_vgpr_count, expected_vgprs);
        assert_eq!(parsed.register_contract.workgroup_id_enables, expected_tgid);
    }

    let too_many_sgprs = encode_fssm_with_header(&isa, 0x140, 0, 17 << 1);
    let dxil_bad = encode_console_dxil(5, &[(0x0C, &too_many_sgprs)]);
    let dxbc_bad = encode_dxbc(&[(b"DXIL", &dxil_bad)]);
    assert!(matches!(
        decode_container(&dxbc_bad),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));
}

#[test]
fn parses_graphics_fssm_user_sgpr_count_and_keeps_workgroup_id_disabled() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    for (stage_code, gfx_d4, expected_sgprs) in [
        (0u16, 0x0000_0000u32, 0u8),
        (0, 0x000A_0000, 10),
        (1, 0x0014_0000, 20),
        (1, 0x0020_0000, 32),
    ] {
        let fssm = encode_fssm_with_header(&isa, 0x140, gfx_d4, 0x0000_138E);
        let dxil = encode_console_dxil(stage_code, &[(0x0C, &fssm)]);
        let dxbc = encode_dxbc(&[(b"DXIL", &dxil)]);
        let Ok(parsed) = decode_container(&dxbc) else {
            panic!("graphics container with user_sgpr={expected_sgprs} must decode");
        };
        assert_eq!(parsed.register_contract.user_sgpr_count, expected_sgprs);
        assert_eq!(parsed.register_contract.input_vgpr_count, 4);
        assert_eq!(parsed.register_contract.workgroup_id_enables, [false; 3]);
    }

    let out_of_range = encode_fssm_with_header(&isa, 0x140, 0x0021_0000, 0);
    let dxil_oor = encode_console_dxil(1, &[(0x0C, &out_of_range)]);
    let dxbc_oor = encode_dxbc(&[(b"DXIL", &dxil_oor)]);
    assert!(matches!(
        decode_container(&dxbc_oor),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));
}

#[test]
fn estimates_compressed_xbch_uncompressed_size_without_inflating_payload() {
    let mut xbch = Vec::new();
    xbch.extend_from_slice(b"XBCH");
    xbch.extend_from_slice(&3u32.to_le_bytes());
    let corrupted_zlib = [0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11, 0x22, 0x33];
    xbch.extend_from_slice(&u64_from_usize(corrupted_zlib.len()).to_le_bytes());
    xbch.extend_from_slice(&4096u64.to_le_bytes());
    xbch.extend_from_slice(&corrupted_zlib);
    let dxil = encode_console_dxil(5, &[(0x0D, &xbch)]);
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil)]);

    assert!(decode_container(&dxbc).is_err());
    let mut store = uvr_registry_core::LayerStore::new();
    crate::register(&mut store);
    let decoders = match store.all::<uvr_shader_core::ContainerDecoderSlot>() {
        Ok(decoders) => decoders,
        Err(err) => panic!("decoder must register: {err}"),
    };
    assert_eq!(decoders[0].estimate_bytecode_bytes(&dxbc), Some(4096));
}
