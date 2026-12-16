// SPDX-License-Identifier: MIT

use uvr_shader_core::{InterpolationMode, ShaderStage, VertexInputSemantic};

use crate::tests::encode_dxbc;
use crate::tests_console_container::{decode_container, encode_console_dxil, encode_fssm};

fn encode_isg1_entries(entries: &[(&str, u32, u32, u32, u8)]) -> Vec<u8> {
    let table_len = 8 + entries.len() * 32;
    let mut strings = Vec::new();
    let mut offsets = Vec::with_capacity(entries.len());
    for &(name, _, _, _, _) in entries {
        offsets.push(table_len + strings.len());
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
    }

    let mut out = Vec::with_capacity(table_len + strings.len());
    out.extend_from_slice(&u32::try_from(entries.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (&(_, semantic_index, sys_val, register, rw_mask), &name_off) in
        entries.iter().zip(&offsets)
    {
        let mut row = [0u8; 32];
        row[4..8].copy_from_slice(&u32::try_from(name_off).unwrap_or(0).to_le_bytes());
        row[8..12].copy_from_slice(&semantic_index.to_le_bytes());
        row[12..16].copy_from_slice(&sys_val.to_le_bytes());
        row[20..24].copy_from_slice(&register.to_le_bytes());
        row[25] = rw_mask;
        out.extend_from_slice(&row);
    }
    out.extend_from_slice(&strings);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out
}

#[test]
fn decodes_vertex_isg1_semantic_names_indices_and_registers() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let dxil = encode_console_dxil(1, &[(0x0C, &encode_fssm(&isa, false))]);
    let isg1 = encode_isg1_entries(&[
        ("POSITION", 0, 0, 0, 0xF),
        ("TEXCOORD", 0, 0, 1, 0x3),
        ("COLOR", 0, 0, 2, 0xF),
        ("SV_VertexID", 0, 6, 3, 0x1),
    ]);
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil), (b"ISG1", &isg1)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("vertex DXBC with named ISG1 must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Vertex);
    assert_eq!(
        parsed.register_contract.interpolants,
        vec![
            (0, InterpolationMode::Smooth),
            (1, InterpolationMode::Smooth),
            (2, InterpolationMode::Smooth),
        ]
    );
    assert_eq!(
        parsed.register_contract.vertex_inputs,
        vec![
            VertexInputSemantic {
                semantic_name: String::from("POSITION"),
                semantic_index: 0,
                register: 0,
            },
            VertexInputSemantic {
                semantic_name: String::from("TEXCOORD"),
                semantic_index: 0,
                register: 1,
            },
            VertexInputSemantic {
                semantic_name: String::from("COLOR"),
                semantic_index: 0,
                register: 2,
            },
        ]
    );
    assert_eq!(parsed.register_contract.fragment_attr_locations, Vec::new());
}

#[test]
fn fragment_isg1_does_not_populate_vertex_inputs() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let dxil = encode_console_dxil(0, &[(0x0C, &encode_fssm(&isa, false))]);
    let isg1 = encode_isg1_entries(&[("TEXCOORD", 0, 0, 0, 0), ("COLOR", 0, 0, 1, 0)]);
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil), (b"ISG1", &isg1)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("fragment DXBC with named ISG1 must decode");
    };
    assert_eq!(parsed.stage, ShaderStage::Fragment);
    assert_eq!(parsed.register_contract.vertex_inputs, Vec::new());
}

#[test]
fn maps_fragment_isg1_read_write_masks_skipping_unread_outputs() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let dxil = encode_console_dxil(0, &[(0x0C, &encode_fssm(&isa, false))]);
    let isg1 = encode_isg1_entries(&[
        ("SV_Position", 0, 1, 0, 0),
        ("COLOR", 0, 0, 1, 0),
        ("TEXCOORD", 0, 0, 2, 0x3),
    ]);
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil), (b"ISG1", &isg1)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("fragment DXBC with ISG1 read_write_mask must decode");
    };
    assert_eq!(parsed.register_contract.fragment_attr_locations, vec![1]);
    assert_eq!(
        parsed.register_contract.interpolants,
        vec![(1, InterpolationMode::Smooth)]
    );
}

#[test]
fn ors_read_write_masks_for_packed_fragment_isg1_registers() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let dxil = encode_console_dxil(0, &[(0x0C, &encode_fssm(&isa, false))]);
    let isg1 = encode_isg1_entries(&[
        ("SV_Position", 0, 1, 0, 0),
        ("COLOR", 0, 0, 1, 0),
        ("TEXCOORD", 0, 0, 1, 0x4),
        ("NORMAL", 0, 0, 2, 0),
        ("TEXCOORD", 1, 0, 3, 0x3),
    ]);
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil), (b"ISG1", &isg1)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("fragment DXBC with packed ISG1 registers must decode");
    };
    assert_eq!(parsed.register_contract.fragment_attr_locations, vec![0, 2]);
    assert_eq!(
        parsed.register_contract.interpolants,
        vec![
            (0, InterpolationMode::Smooth),
            (2, InterpolationMode::Smooth),
        ]
    );
}

#[test]
fn leaves_fragment_attr_locations_empty_when_all_read_write_masks_are_zero() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let dxil = encode_console_dxil(0, &[(0x0C, &encode_fssm(&isa, false))]);
    let isg1 = encode_isg1_entries(&[
        ("SV_Position", 0, 1, 0, 0),
        ("COLOR", 0, 0, 1, 0),
        ("TEXCOORD", 0, 0, 2, 0),
    ]);
    let dxbc = encode_dxbc(&[(b"DXIL", &dxil), (b"ISG1", &isg1)]);

    let Ok(parsed) = decode_container(&dxbc) else {
        panic!("fragment DXBC with zero read_write_mask must decode");
    };
    assert_eq!(parsed.register_contract.fragment_attr_locations, Vec::new());
    assert_eq!(
        parsed.register_contract.interpolants,
        vec![
            (1, InterpolationMode::Smooth),
            (2, InterpolationMode::Smooth),
        ]
    );
}
