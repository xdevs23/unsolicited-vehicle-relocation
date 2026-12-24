// SPDX-License-Identifier: MIT

use uvr_shader_core::{IrModule, IrOp, SubgroupOp, WaveSize};

use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, VOP_ADD_NC_U32, VOP2_BASE};
use crate::tests_exec_waterfall::{lift_compute, mubuf_store_dword, sop1, sopp};
use crate::tests_wave_eval::eval_wave;

const DS_SWIZZLE_B32: u32 = 0x35;
const EXEC_LO: u8 = 126;
const EXEC_HI: u8 = 127;
const LITERAL: u8 = 255;
const LANE_VALUE_BASE: u32 = 0x100;
const QUAD_CONTROLS: [(&str, u16); 8] = [
    ("horizontal", 0x80B1),
    ("vertical", 0x804E),
    ("diagonal", 0x801B),
    ("identity", 0x80E4),
    ("first lane", 0x8000),
    ("last lane", 0x80FF),
    ("columns", 0x80A0),
    ("reordered", 0x802D),
];

fn swizzle_shader(offset: u16, wave_size: WaveSize, exec: Option<u64>) -> Vec<u32> {
    let vop2_op = u32::from(VOP_ADD_NC_U32 - VOP2_BASE);
    let mut words = vec![(vop2_op << 25) | (1 << 17) | 255, LANE_VALUE_BASE];
    if let Some(mask) = exec {
        let [low, high] = [mask, mask >> u32::BITS]
            .map(|bits| u32::try_from(bits & u64::from(u32::MAX)).unwrap_or(0));
        words.extend([sop1(SOP1_OP_MOV_B32, EXEC_LO, LITERAL), low]);
        if wave_size == WaveSize::Wave64 {
            words.extend([sop1(SOP1_OP_MOV_B32, EXEC_HI, LITERAL), high]);
        }
    }
    words.extend([
        (0x36 << 26) | (DS_SWIZZLE_B32 << 18) | u32::from(offset),
        (2 << 24) | 1,
    ]);
    words.extend(mubuf_store_dword(2, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn documented_source_lane(lane: u32, offset: u16) -> u32 {
    let offset = u32::from(offset);
    let low = offset & 0x1F;
    let middle = (offset >> 5) & 0x1F;
    let half = lane & 0x20;
    let in_half = if offset >= 0xE000 {
        ((lane & 0x1F).reverse_bits() >> 27 >> low.count_ones()) | (lane & low)
    } else if offset >= 0xC000 {
        let rotated = if offset & 0x400 == 0 {
            lane.wrapping_add(middle)
        } else {
            lane.wrapping_sub(middle)
        };
        (lane & low) | (rotated & !low)
    } else if offset >= 0x8000 {
        (lane & !3) | ((offset >> ((lane & 3) * 2)) & 3)
    } else {
        ((lane & low) | middle) ^ ((offset >> 10) & 0x1F)
    };
    half | (in_half & 0x1F)
}

const fn is_active(mask: u64, lane: u32) -> bool {
    (mask >> lane) & 1 != 0
}

fn assert_matches_documentation(offset: u16, wave_size: WaveSize, exec: Option<u64>) {
    let lanes = wave_size.lanes();
    let module = lift_compute(&swizzle_shader(offset, wave_size, exec), wave_size);
    let stores = eval_wave(&module, u64::MAX, [0; 3]);
    let mask = exec.unwrap_or(u64::MAX);
    let expected: Vec<u32> = (0..lanes)
        .map(|lane| {
            let source = documented_source_lane(lane, offset);
            if is_active(mask, lane) && is_active(mask, source) {
                LANE_VALUE_BASE + source
            } else {
                0
            }
        })
        .collect();
    assert_eq!(
        stores[&0], expected,
        "offset {offset:#06x} {wave_size:?} exec {exec:x?}"
    );
}

#[test]
fn swizzles_every_mode_like_the_documented_lane_mapping() {
    let controls = QUAD_CONTROLS.map(|(_, offset)| offset);
    let sampled = (0..=u16::MAX).step_by(251);
    for offset in controls.into_iter().chain(sampled) {
        for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
            for exec in [None, Some(0xF0F0_3CA5_9696_0FF1)] {
                assert_matches_documentation(offset, wave_size, exec);
            }
        }
    }
}

#[test]
fn swizzles_the_documented_butterflies_broadcasts_and_reversals() {
    for offset in [
        0x041F, 0x081F, 0x101F, 0x201F, 0x401F, 0x241F, 0x481F, 0x7C1F, 0x0C1F, 0x001E, 0x003C,
        0x0078, 0x00F0, 0x01E0, 0x03E0, 0xC020, 0xC420, 0xC021, 0xE000, 0xE010, 0xE01F,
    ] {
        for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
            assert_matches_documentation(offset, wave_size, None);
            assert_matches_documentation(offset, wave_size, Some(0x0000_FFFF_8000_0001));
        }
    }
}

fn lane_moves(module: &IrModule) -> Vec<SubgroupOp> {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::Subgroup { op, .. } if !matches!(op, SubgroupOp::Ballot | SubgroupOp::LaneId) => {
                Some(op)
            }
            _ => None,
        })
        .collect()
}

#[test]
fn quad_permutations_use_quad_operations_where_one_exists() {
    let expected = [
        vec![SubgroupOp::QuadSwapX],
        vec![SubgroupOp::QuadSwapY],
        vec![SubgroupOp::QuadSwapDiagonal],
        vec![],
        vec![SubgroupOp::QuadBroadcast],
        vec![SubgroupOp::QuadBroadcast],
        vec![SubgroupOp::IntraHalfShuffle],
        vec![SubgroupOp::IntraHalfShuffle],
    ];
    for ((name, offset), expected) in QUAD_CONTROLS.into_iter().zip(expected) {
        for exec in [None, Some(0x7)] {
            let module = lift_compute(
                &swizzle_shader(offset, WaveSize::Wave32, exec),
                WaveSize::Wave32,
            );
            assert_eq!(lane_moves(&module), expected, "{name} exec {exec:?}");
        }
    }
}

#[test]
fn quad_swizzle_masks_inactive_source_lanes_when_exec_is_not_modified() {
    for (name, offset, expected_lane0) in [
        ("quad swap x", 0x80B1, 0),
        ("quad swap y", 0x804E, 0),
        ("quad swap diagonal", 0x801B, 0),
        ("quad broadcast lane 3", 0x80FF, 0),
        ("quad identity", 0x80E4, LANE_VALUE_BASE),
    ] {
        for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
            let module = lift_compute(&swizzle_shader(offset, wave_size, None), wave_size);
            let stores = eval_wave(&module, 1, [0; 3]);
            assert_eq!(
                stores[&0][0], expected_lane0,
                "{name} {wave_size:?} lane 0 with entry exec=1"
            );
        }
    }
}
