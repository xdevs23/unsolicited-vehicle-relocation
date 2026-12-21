// SPDX-License-Identifier: MIT

use uvr_shader_core::{ContainerErrorKind, ShaderError, ShaderStage};

use crate::tests::encode_dxbc;
use crate::tests_console_container::{
    decode_container, encode_console_dxil, encode_fssm, encode_isg1, encode_psv0, encode_xbch,
    u64_from_usize,
};

#[test]
fn decodes_remaining_console_shader_stages() {
    let isa = 0xBF81_0000u32.to_le_bytes();
    let fssm = encode_fssm(&isa, false);
    let cases = [
        (2u16, ShaderStage::Geometry),
        (3, ShaderStage::TessellationControl),
        (4, ShaderStage::TessellationEvaluation),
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

    let mesh_fssm = crate::tests_fssm_mesh::encode_mesh_fssm_default(&isa);
    let mesh_dxil = encode_console_dxil(13, &[(0x0C, &mesh_fssm)]);
    let Ok(parsed_mesh) = decode_container(&encode_dxbc(&[(b"DXIL", &mesh_dxil)])) else {
        panic!("stage code 13 must decode");
    };
    assert_eq!(parsed_mesh.stage, ShaderStage::Mesh);
    assert_eq!(parsed_mesh.hw_stage, ShaderStage::Mesh);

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
    let short_len = u64_from_usize(fssm.len() - 4);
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
