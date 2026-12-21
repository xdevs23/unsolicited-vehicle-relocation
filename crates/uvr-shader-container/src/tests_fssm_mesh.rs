// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    ContainerErrorKind, MeshContract, MeshOutputParam, MeshOutputTopology, ShaderError,
    ShaderStage, UserSgprContent, UserSgprSlot, WaveSize,
};

use crate::tests::encode_dxbc;
use crate::tests_console_container::{
    decode_container, encode_console_dxil, encode_psv0, encode_xbch, u64_from_usize,
};

struct MeshFssmSpec<'a> {
    use_slot_table: bool,
    record_rel: usize,
    flags: u32,
    lds_bytes: u32,
    threads: u16,
    max_vertices: u16,
    max_primitives: u16,
    ms_user_sgprs: u8,
    topology_raw: u8,
    outputs: &'a [(u8, u8, bool)],
    user_data_records: &'a [(u32, u32, u32, u32)],
    isa: &'a [u8],
}

fn encode_mesh_fssm(spec: &MeshFssmSpec<'_>) -> Vec<u8> {
    let record_offset = 0x10 + spec.record_rel;
    let stage_start = record_offset + 0x54;
    let isa_start = stage_start + 0x450;
    let isa_end = isa_start + spec.isa.len();
    let table_start = isa_end;
    let total_len = table_start + spec.user_data_records.len() * 20;
    let payload_len = u64_from_usize(total_len - 16);

    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"FSSM");
    out[4..8].copy_from_slice(&0x0101u32.to_le_bytes());
    out[8..16].copy_from_slice(&payload_len.to_le_bytes());
    if spec.use_slot_table {
        out[0x10..0x18].copy_from_slice(&6u64.to_le_bytes());
        out[0x58..0x60].copy_from_slice(&u64_from_usize(spec.record_rel).to_le_bytes());
    }

    let code_off = u64_from_usize(isa_start - 0x10);
    let code_size = u64_from_usize(spec.isa.len());
    out[record_offset..record_offset + 8].copy_from_slice(&code_off.to_le_bytes());
    out[record_offset + 8..record_offset + 16].copy_from_slice(&code_size.to_le_bytes());
    out[record_offset + 0x14..record_offset + 0x18].copy_from_slice(&spec.flags.to_le_bytes());
    if !spec.user_data_records.is_empty() {
        let table_rel = u64_from_usize(table_start - 0x10);
        let Ok(entry_count) = u32::try_from(spec.user_data_records.len()) else {
            panic!("record count must fit in u32");
        };
        out[record_offset + 0x28..record_offset + 0x30].copy_from_slice(&table_rel.to_le_bytes());
        out[record_offset + 0x38..record_offset + 0x3C].copy_from_slice(&entry_count.to_le_bytes());
    }
    out[record_offset + 0x4C..record_offset + 0x50].copy_from_slice(&spec.lds_bytes.to_le_bytes());

    let Ok(out_count) = u32::try_from(spec.outputs.len()) else {
        panic!("output count must fit in u32");
    };
    out[stage_start + 0x188..stage_start + 0x18C].copy_from_slice(&out_count.to_le_bytes());
    for (idx, &(param, row, per_prim)) in spec.outputs.iter().enumerate() {
        let off = stage_start + 0xC8 + idx * 6;
        out[off + 1] = row;
        out[off + 2] = (param & 0x7F) | if per_prim { 0x80 } else { 0 };
    }

    let info_off = stage_start + 0x448;
    out[info_off..info_off + 2].copy_from_slice(&spec.threads.to_le_bytes());
    out[info_off + 2..info_off + 4].copy_from_slice(&spec.max_vertices.to_le_bytes());
    out[info_off + 4..info_off + 6].copy_from_slice(&spec.max_primitives.to_le_bytes());
    out[info_off + 6] = spec.ms_user_sgprs;
    out[info_off + 7] = spec.topology_raw;

    out[isa_start..isa_end].copy_from_slice(spec.isa);
    for (idx, &(kind, dword_off, size_dwords, loc)) in spec.user_data_records.iter().enumerate() {
        let off = table_start + idx * 20;
        out[off..off + 4].copy_from_slice(&kind.to_le_bytes());
        out[off + 4..off + 8].copy_from_slice(&dword_off.to_le_bytes());
        out[off + 8..off + 12].copy_from_slice(&size_dwords.to_le_bytes());
        out[off + 16..off + 20].copy_from_slice(&loc.to_le_bytes());
    }
    out
}

pub(crate) fn encode_mesh_fssm_default(isa: &[u8]) -> Vec<u8> {
    encode_mesh_fssm(&MeshFssmSpec {
        use_slot_table: false,
        record_rel: 0xB0,
        flags: 1 << 5,
        lds_bytes: 0,
        threads: 32,
        max_vertices: 64,
        max_primitives: 64,
        ms_user_sgprs: 0,
        topology_raw: 2,
        outputs: &[],
        user_data_records: &[],
        isa,
    })
}

#[test]
fn decodes_mesh_fssm_slot_table_metadata_user_data_shift_and_psv0_stride() {
    let isa = [0x01, 0x02, 0x03, 0x04, 0x00, 0x00, 0x81, 0xBF];
    let fssm = encode_mesh_fssm(&MeshFssmSpec {
        use_slot_table: true,
        record_rel: 0xE0,
        flags: (1 << 5) | (6 << 16),
        lds_bytes: 4096,
        threads: 64,
        max_vertices: 84,
        max_primitives: 96,
        ms_user_sgprs: 8,
        topology_raw: 2,
        outputs: &[(0, 0, false), (1, 1, true)],
        user_data_records: &[
            (0x0, 0, 2, 0),
            (0x3, 16, 1, (1 << 8) | 2),
            (0x1, 0, 2, (2 << 8) | 4),
        ],
        isa: &isa,
    });
    let xbch = encode_xbch(&fssm);
    let dxil = encode_console_dxil(13, &[(0x0D, &xbch)]);
    let psv0 = encode_psv0(48, 32, Some([128, 1, 1]), 16, &[]);
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil), (b"PSV0", &psv0)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("mesh container must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Mesh);
    assert_eq!(parsed.hw_stage, ShaderStage::Mesh);
    assert_eq!(parsed.bytecode, isa);
    assert_eq!(parsed.register_contract.wave_size, WaveSize::Wave32);
    assert_eq!(parsed.register_contract.user_sgpr_count, 16);
    assert_eq!(parsed.register_contract.workgroup_size, [96, 1, 1]);
    assert_eq!(
        parsed.register_contract.mesh,
        Some(MeshContract {
            threads: 64,
            max_vertices: 84,
            max_primitives: 96,
            topology: MeshOutputTopology::Triangles,
            lds_bytes: 4096,
            mesh_stride: 128,
            outputs: vec![
                MeshOutputParam {
                    param: 0,
                    row: 0,
                    per_primitive: false,
                },
                MeshOutputParam {
                    param: 1,
                    row: 1,
                    per_primitive: true,
                },
            ],
        })
    );
    assert_eq!(
        parsed.user_sgpr_layout.slots,
        vec![
            UserSgprSlot {
                first_sgpr: 8,
                content: UserSgprContent::RootConstants {
                    parameter: 0,
                    dword_offset: 0,
                    count_dwords: 2,
                },
            },
            UserSgprSlot {
                first_sgpr: 10,
                content: UserSgprContent::DescriptorTable {
                    parameter: 1,
                    max_dword_offset: 16,
                },
            },
            UserSgprSlot {
                first_sgpr: 12,
                content: UserSgprContent::RootDescriptor { parameter: 2 },
            },
        ]
    );
}

#[test]
fn decodes_mesh_fssm_wave64_lines_topology() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let lines_fssm = encode_mesh_fssm(&MeshFssmSpec {
        use_slot_table: false,
        record_rel: 0xB0,
        flags: 4 << 16,
        lds_bytes: 512,
        threads: 32,
        max_vertices: 64,
        max_primitives: 32,
        ms_user_sgprs: 2,
        topology_raw: 1,
        outputs: &[(2, 0, false)],
        user_data_records: &[],
        isa: &isa,
    });
    let dxil = encode_console_dxil(13, &[(0x0C, &lines_fssm)]);
    let Ok(parsed) = decode_container(&encode_dxbc(&[(b"DXIL", &dxil)])) else {
        panic!("lines mesh container must decode");
    };
    assert_eq!(parsed.register_contract.wave_size, WaveSize::Wave64);
    assert_eq!(parsed.register_contract.user_sgpr_count, 12);
    assert_eq!(
        parsed.register_contract.mesh,
        Some(MeshContract {
            threads: 32,
            max_vertices: 64,
            max_primitives: 32,
            topology: MeshOutputTopology::Lines,
            lds_bytes: 512,
            mesh_stride: 64,
            outputs: vec![MeshOutputParam {
                param: 2,
                row: 0,
                per_primitive: false,
            }],
        })
    );
}

#[test]
fn rejects_invalid_mesh_fssm_ms_info_and_oob_user_sgprs() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let bad_topo = encode_mesh_fssm(&MeshFssmSpec {
        use_slot_table: false,
        record_rel: 0xB0,
        flags: 1 << 5,
        lds_bytes: 0,
        threads: 32,
        max_vertices: 64,
        max_primitives: 32,
        ms_user_sgprs: 0,
        topology_raw: 3,
        outputs: &[],
        user_data_records: &[],
        isa: &isa,
    });
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(13, &[(0x0C, &bad_topo)])
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let zero_verts = encode_mesh_fssm(&MeshFssmSpec {
        use_slot_table: false,
        record_rel: 0xB0,
        flags: 1 << 5,
        lds_bytes: 0,
        threads: 32,
        max_vertices: 0,
        max_primitives: 32,
        ms_user_sgprs: 0,
        topology_raw: 2,
        outputs: &[],
        user_data_records: &[],
        isa: &isa,
    });
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(13, &[(0x0C, &zero_verts)])
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));

    let oob_user_sgpr = encode_mesh_fssm(&MeshFssmSpec {
        use_slot_table: false,
        record_rel: 0xB0,
        flags: (1 << 5) | (2 << 16),
        lds_bytes: 0,
        threads: 32,
        max_vertices: 32,
        max_primitives: 32,
        ms_user_sgprs: 2,
        topology_raw: 2,
        outputs: &[],
        user_data_records: &[(0x0, 0, 2, 1)],
        isa: &isa,
    });
    assert!(matches!(
        decode_container(&encode_dxbc(&[(
            b"DXIL",
            &encode_console_dxil(13, &[(0x0C, &oob_user_sgpr)])
        )])),
        Err(ShaderError::InvalidContainer {
            reason: ContainerErrorKind::MalformedHeader,
            ..
        })
    ));
}
