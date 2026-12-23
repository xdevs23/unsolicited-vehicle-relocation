// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    AtomicOp, DecodedContainer, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod, IrModule,
    IrOp, IrType, IsaLifterSlot, RegisterContract, ResourceKind, ScalarType, ShaderError,
    ShaderStage, ValueId, WaveSize,
};

use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, SOPP_OP_ENDPGM,
};
use crate::register;
use crate::tests_exec_waterfall::mubuf_store_dword;

fn exp_mrt0(vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26) | 0xFu32;
    let w1 = (u32::from(vsrc[3]) << 24)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[1]) << 8)
        | u32::from(vsrc[0]);
    [w0, w1]
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn v_mov_b32_lit(vdst: u8, lit: u32) -> [u32; 2] {
    let w0 = 0x7E00_02FFu32 | (u32::from(vdst) << 17);
    [w0, lit]
}

pub fn mimg(op: u8, dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 1);
    let w1 = (u32::from((ssamp / 4) & 0x1F) << 21)
        | (u32::from((srsrc / 4) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn try_lift_words(stage: ShaderStage, words: &[u32]) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage,
        hw_stage: stage,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 8,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x5Au8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, None)
}

pub fn lift_words(stage: ShaderStage, words: &[u32]) -> IrModule {
    match try_lift_words(stage, words) {
        Ok(module) => module,
        Err(err) => panic!("expected shader to lift cleanly, got {err}"),
    }
}

fn val_type_map(module: &IrModule) -> BTreeMap<ValueId, IrType> {
    module.blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| Some((inst.result?, inst.result_type)))
        .collect()
}

fn expected_coord_type(dim: ImageDim, scalar: ScalarType) -> IrType {
    match dim.coord_lanes() {
        1 => IrType::Scalar(scalar),
        lanes => IrType::Vector { lanes, scalar },
    }
}

const ALL_DIMS: [(u8, ImageDim); 8] = [
    (0, ImageDim::D1),
    (1, ImageDim::D2),
    (2, ImageDim::D3),
    (3, ImageDim::D2Array),
    (4, ImageDim::D1Array),
    (5, ImageDim::D2Array),
    (6, ImageDim::D2Msaa),
    (7, ImageDim::D2MsaaArray),
];

#[test]
fn lifts_all_eight_mimg_dims_for_load_store_and_resinfo() {
    for (raw_dim, expected_dim) in ALL_DIMS {
        let mut words = Vec::new();
        words.extend_from_slice(&v_mov_b32_lit(2, 0x0000_0002));
        words.extend_from_slice(&v_mov_b32_lit(3, 0x0000_0003));
        words.extend_from_slice(&mimg(0x00, 0xF, raw_dim, 4, 0, 0, 0));
        words.extend_from_slice(&mimg(0x08, 0xF, raw_dim, 4, 0, 4, 0));
        words.extend_from_slice(&mimg(0x0E, 0xF, raw_dim, 8, 0, 8, 0));
        words.extend_from_slice(&mubuf_store_dword(8, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let module = lift_words(ShaderStage::Compute, &words);
        let types = val_type_map(&module);
        let ops = &module.blocks[0].instructions;
        let expected_coords = expected_coord_type(expected_dim, ScalarType::U32);

        let load = ops.iter().find_map(|i| match i.op {
            IrOp::ImageLoad {
                dim,
                coords,
                sample,
                ..
            } => Some((dim, coords, sample)),
            _ => None,
        });
        assert_eq!(load.map(|v| v.0), Some(expected_dim));
        if let Some((_, coords, sample)) = load {
            assert_eq!(types.get(&coords), Some(&expected_coords));
            assert_eq!(sample.is_some(), expected_dim.is_msaa());
            if let Some(sample_id) = sample {
                assert_eq!(
                    types.get(&sample_id),
                    Some(&IrType::Scalar(ScalarType::U32))
                );
                let expected_bits = if expected_dim == ImageDim::D2Msaa {
                    2u64
                } else {
                    3u64
                };
                let sample_def = ops.iter().find(|i| i.result == Some(sample_id));
                assert_eq!(
                    sample_def.map(|i| &i.op),
                    Some(&IrOp::Const {
                        bits: expected_bits
                    })
                );
            }
        }

        let store = ops.iter().find_map(|i| match i.op {
            IrOp::ImageStore {
                dim,
                coords,
                sample,
                ..
            } => Some((dim, coords, sample)),
            _ => None,
        });
        assert_eq!(store.map(|v| v.0), Some(expected_dim));
        if let Some((_, coords, sample)) = store {
            assert_eq!(types.get(&coords), Some(&expected_coords));
            assert_eq!(sample.is_some(), expected_dim.is_msaa());
        }

        assert!(ops.iter().any(|i| matches!(
            i.op,
            IrOp::ImageQuerySize {
                dim,
                ..
            } if dim == expected_dim
        )));
    }
}

#[test]
fn lifts_mimg_sample_gather_and_const_offsets_across_dims() {
    for (raw_dim, expected_dim) in [
        (0, ImageDim::D1),
        (1, ImageDim::D2),
        (2, ImageDim::D3),
        (3, ImageDim::D2Array),
        (4, ImageDim::D1Array),
        (5, ImageDim::D2Array),
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&mimg(0x20, 0xF, raw_dim, 4, 0, 0, 0));
        words.extend_from_slice(&exp_mrt0([4, 5, 6, 7]));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let module = lift_words(ShaderStage::Fragment, &words);
        let types = val_type_map(&module);
        let sample = module.blocks[0]
            .instructions
            .iter()
            .find_map(|i| match i.op {
                IrOp::ImageSample { dim, coords, .. } => Some((dim, coords)),
                _ => None,
            });
        assert_eq!(sample.map(|v| v.0), Some(expected_dim));
        if let Some((_, coords)) = sample {
            assert_eq!(
                types.get(&coords),
                Some(&expected_coord_type(expected_dim, ScalarType::F32))
            );
        }
    }

    for (raw_dim, expected_dim, expected_off) in [
        (0, ImageDim::D1, ImageConstOffset::D1(1)),
        (1, ImageDim::D2, ImageConstOffset::D2([1, -2])),
        (2, ImageDim::D3, ImageConstOffset::D3([1, -2, 3])),
        (3, ImageDim::D2Array, ImageConstOffset::D2([1, -2])),
        (4, ImageDim::D1Array, ImageConstOffset::D1(1)),
        (5, ImageDim::D2Array, ImageConstOffset::D2([1, -2])),
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&v_mov_b32_lit(0, 0x0003_3E01));
        words.extend_from_slice(&mimg(0x30, 0xF, raw_dim, 4, 0, 0, 0));
        words.extend_from_slice(&exp_mrt0([4, 5, 6, 7]));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let module = lift_words(ShaderStage::Fragment, &words);
        let ops = &module.blocks[0].instructions;
        assert!(ops.iter().any(|i| matches!(
            i.op,
            IrOp::ImageSample {
                dim,
                const_offset: Some(off),
                ..
            } if dim == expected_dim && off == expected_off
        )));
    }

    for (raw_dim, expected_dim) in [
        (1, ImageDim::D2),
        (3, ImageDim::D2Array),
        (5, ImageDim::D2Array),
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&v_mov_b32_lit(0, 0x0000_3E01));
        words.extend_from_slice(&mimg(0x50, 0x2, raw_dim, 8, 0, 0, 0));
        words.extend_from_slice(&exp_mrt0([8, 9, 10, 11]));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let module = lift_words(ShaderStage::Fragment, &words);
        let ops = &module.blocks[0].instructions;
        assert!(ops.iter().any(|i| matches!(
            i.op,
            IrOp::ImageGather {
                dim,
                offset: ImageOffset::Const([1, -2]),
                ..
            } if dim == expected_dim
        )));
    }
}

#[test]
fn lifts_mimg_cube_dim_as_2d_array_grad_and_rejects_illegal_combinations() {
    let mut cube_grad_and_gather = Vec::new();
    cube_grad_and_gather.extend_from_slice(&mimg(0x22, 0xF, 3, 4, 0, 0, 0));
    cube_grad_and_gather.extend_from_slice(&mimg(0x40, 0x1, 3, 8, 0, 0, 0));
    cube_grad_and_gather.extend_from_slice(&mubuf_store_dword(4, 0));
    cube_grad_and_gather.extend_from_slice(&mubuf_store_dword(8, 4));
    cube_grad_and_gather.push(sopp(SOPP_OP_ENDPGM, 0));
    let cube_mod = lift_words(ShaderStage::Compute, &cube_grad_and_gather);
    let cube_types = val_type_map(&cube_mod);
    let grad_sample = cube_mod.blocks[0]
        .instructions
        .iter()
        .find_map(|i| match i.op {
            IrOp::ImageSample {
                dim,
                coords,
                lod: ImageSampleLod::Grad { dx, dy },
                ..
            } => Some((dim, coords, dx, dy)),
            _ => None,
        });
    assert_eq!(grad_sample.map(|v| v.0), Some(ImageDim::D2Array));
    if let Some((_, coords, dx, dy)) = grad_sample {
        let vec2_f32 = IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F32,
        };
        let vec3_f32 = IrType::Vector {
            lanes: 3,
            scalar: ScalarType::F32,
        };
        assert_eq!(cube_types.get(&coords), Some(&vec3_f32));
        assert_eq!(cube_types.get(&dx), Some(&vec2_f32));
        assert_eq!(cube_types.get(&dy), Some(&vec2_f32));
    }
    assert!(cube_mod.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::ImageGather {
            dim: ImageDim::D2Array,
            offset: ImageOffset::None,
            ..
        }
    )));

    for (op, raw_dim, offset_lit) in [
        (0x30, 0, 0x0000_0008),
        (0x30, 2, 0x0008_0000),
        (0x30, 4, 0x0000_0010),
        (0x40, 0, 0x0000_3E01),
        (0x40, 2, 0x0000_3E01),
        (0x40, 4, 0x0000_3E01),
        (0x20, 6, 0x0000_3E01),
        (0x20, 7, 0x0000_3E01),
        (0x40, 6, 0x0000_3E01),
        (0x40, 7, 0x0000_3E01),
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&v_mov_b32_lit(0, offset_lit));
        words.extend_from_slice(&mimg(op, 0x1, raw_dim, 4, 0, 0, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert!(
            matches!(
                try_lift_words(ShaderStage::Fragment, &words),
                Err(ShaderError::UnsupportedInstruction { .. })
            ),
            "op={op:#x} dim={raw_dim} must be rejected"
        );
    }
}

#[test]
fn lifts_mimg_atomic_and_cmpswap_with_exact_dim_and_msaa_sample() {
    for (raw_dim, expected_dim) in [
        (4, ImageDim::D1Array),
        (5, ImageDim::D2Array),
        (6, ImageDim::D2Msaa),
        (7, ImageDim::D2MsaaArray),
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&mimg(0x11, 0x1, raw_dim, 4, 0, 0, 0));
        words.extend_from_slice(&mimg(0x10, 0x3, raw_dim, 6, 0, 0, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let module = lift_words(ShaderStage::Compute, &words);
        let types = val_type_map(&module);
        let ops = &module.blocks[0].instructions;
        let expected_coords = expected_coord_type(expected_dim, ScalarType::U32);

        let atomic = ops.iter().find_map(|i| match i.op {
            IrOp::ImageAtomic {
                op: AtomicOp::Add,
                dim,
                coords,
                sample,
                ..
            } => Some((dim, coords, sample)),
            _ => None,
        });
        assert_eq!(atomic.map(|v| v.0), Some(expected_dim));
        if let Some((_, coords, sample)) = atomic {
            assert_eq!(types.get(&coords), Some(&expected_coords));
            assert_eq!(sample.is_some(), expected_dim.is_msaa());
        }

        let cas = ops.iter().find_map(|i| match i.op {
            IrOp::ImageAtomicCompareExchange {
                dim,
                coords,
                sample,
                ..
            } => Some((dim, coords, sample)),
            _ => None,
        });
        assert_eq!(cas.map(|v| v.0), Some(expected_dim));
        if let Some((_, coords, sample)) = cas {
            assert_eq!(types.get(&coords), Some(&expected_coords));
            assert_eq!(sample.is_some(), expected_dim.is_msaa());
        }
    }
}

#[test]
fn lifts_mimg_bvh_intersect_ray_opcodes_as_storage_buffer_reads() {
    for op in [
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&mimg(op, 0xF, 0, 4, 0, 0, 0));
        words.extend_from_slice(&mubuf_store_dword(4, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let Ok(module) = try_lift_words(ShaderStage::Compute, &words) else {
            panic!("BVH intersect ray opcode 0x{op:02X} must lift cleanly");
        };
        assert!(
            module
                .bindings
                .iter()
                .all(|b| b.kind == ResourceKind::StorageBuffer)
        );
        assert!(
            module
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .any(|i| matches!(i.op, IrOp::BufferLoad { .. }))
        );
    }
    let mut unsupported = Vec::new();
    unsupported.extend_from_slice(&mimg(0xFE, 0xF, 0, 4, 0, 0, 0));
    unsupported.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_words(ShaderStage::Compute, &unsupported),
        Err(ShaderError::UnsupportedInstruction { .. })
    ));
}

#[test]
fn lifts_mimg_64bit_atomic_umax_and_cmpswap_and_rejects_invalid_dmask() {
    let mut umax64 = mimg(0x17, 0x3, 1, 4, 0, 0, 0);
    umax64[0] |= 1 << 13;
    let mut cmpswap64 = mimg(0x10, 0xF, 1, 8, 0, 0, 0);
    cmpswap64[0] |= 1 << 13;
    let mut words = Vec::new();
    for (reg, lit) in [
        (4, 0x1111_2222),
        (5, 0x3333_4444),
        (8, 0xAAAA_BBBB),
        (9, 0xCCCC_DDDD),
        (10, 0x1234_5678),
        (11, 0x9ABC_DEF0),
    ] {
        words.extend_from_slice(&v_mov_b32_lit(reg, lit));
    }
    words.extend_from_slice(&umax64);
    words.extend_from_slice(&mubuf_store_dword(4, 0));
    words.extend_from_slice(&mubuf_store_dword(5, 4));
    words.extend_from_slice(&cmpswap64);
    words.extend_from_slice(&mubuf_store_dword(8, 8));
    words.extend_from_slice(&mubuf_store_dword(9, 12));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_words(ShaderStage::Compute, &words);
    let types = val_type_map(&module);
    let ops = &module.blocks[0].instructions;
    let u64_t = IrType::Scalar(ScalarType::U64);
    let atomic = ops.iter().find_map(|i| match i.op {
        IrOp::ImageAtomic {
            op: AtomicOp::UMax,
            dim: ImageDim::D2,
            value,
            ..
        } => Some((i.result_type, value)),
        _ => None,
    });
    assert_eq!(atomic.map(|(ty, _)| ty), Some(u64_t));
    assert_eq!(atomic.and_then(|(_, v)| types.get(&v)), Some(&u64_t));

    let cas = ops.iter().find_map(|i| match i.op {
        IrOp::ImageAtomicCompareExchange {
            dim: ImageDim::D2,
            comparator,
            value,
            ..
        } => Some((i.result_type, value, comparator)),
        _ => None,
    });
    assert_eq!(cas.map(|(ty, _, _)| ty), Some(u64_t));
    assert_eq!(cas.and_then(|(_, v, _)| types.get(&v)), Some(&u64_t));
    assert_eq!(cas.and_then(|(_, _, c)| types.get(&c)), Some(&u64_t));

    for (op, bad_dmask) in [(0x17u8, 0x7u8), (0x10u8, 0x1u8)] {
        let mut bad = Vec::new();
        bad.extend_from_slice(&mimg(op, bad_dmask, 1, 4, 0, 0, 0));
        bad.push(sopp(SOPP_OP_ENDPGM, 0));
        assert!(matches!(
            try_lift_words(ShaderStage::Compute, &bad),
            Err(ShaderError::UnsupportedInstruction { .. })
        ));
    }
}
