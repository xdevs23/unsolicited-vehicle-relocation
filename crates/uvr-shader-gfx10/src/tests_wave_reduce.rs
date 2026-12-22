// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IrModule, IrOp, IsaLifterSlot, RegisterContract, ShaderStage, SubgroupOp,
    SubgroupReduceOp, WaveSize, verify_module,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP2_OP_MIN_U32, SOPP_OP_ENDPGM, VOP_ADD_F32, VOP_ADD_NC_U32,
    VOP_CNDMASK_B32, VOP_MAX_U32, VOP_MIN_F32, VOP_MIN_I32, VOP_MIN_U32, VOP_MOV_B32, VOP_OR_B32,
    VOP2_BASE, VOP3_MBCNT_HI_U32_B32, VOP3_MBCNT_LO_U32_B32, VOP3_PERMLANEX16_B32,
    VOP3_READLANE_B32,
};
use crate::operand::{SRC_DPP8_FI1, SRC_DPP16};
use crate::register;
use crate::tests_exec_waterfall::{mubuf_store_dword, sop1, sopp, vop1};
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_wave_eval::eval_wave;

const INLINE_0: u16 = 128;
const INLINE_32: u16 = 160;
const INLINE_NEG1: u16 = 193;
const EXEC_LO: u8 = 126;
const DPP_ROW_MIRROR: u16 = 0x140;
const SAVED_EXEC: u8 = 4;
const V_LANE: u8 = 1;
const V_LADDER: u8 = 2;
const V_CROSS_ROW: u8 = 3;
const V_IDENTITY: u8 = 5;

const PAIR_SWAP: [u8; 8] = [1, 0, 3, 2, 5, 4, 7, 6];
const QUAD_SWAP: [u8; 8] = [2, 3, 0, 1, 6, 7, 4, 5];
const OCT_SWAP: [u8; 8] = [4, 5, 6, 7, 0, 1, 2, 3];

fn vgpr(index: u8) -> u16 {
    256 + u16::from(index)
}

pub(crate) fn vop3(op: u16, dst: u8, src: [u16; 3]) -> [u32; 2] {
    [
        (0x35u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(dst),
        (u32::from(src[2]) << 18) | (u32::from(src[1]) << 9) | u32::from(src[0]),
    ]
}

fn vop2(op: u16, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op - VOP2_BASE) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0)
}

fn dpp8(op: u16, vreg: u8, lane_sel: [u8; 8]) -> [u32; 2] {
    let selectors = lane_sel.iter().zip(0u32..).fold(0, |bits, (&sel, idx)| {
        bits | (u32::from(sel) << (8 + idx * 3))
    });
    [
        vop2(op, vreg, SRC_DPP8_FI1, vreg),
        u32::from(vreg) | selectors,
    ]
}

fn row_mirror(op: u16, vreg: u8) -> [u32; 2] {
    let fetch_invalid = 1u32 << 18;
    let full_masks = 0xFFu32 << 24;
    [
        vop2(op, vreg, SRC_DPP16, vreg),
        u32::from(vreg) | (u32::from(DPP_ROW_MIRROR) << 8) | fetch_invalid | full_masks,
    ]
}

pub(crate) fn lift_fragment(words: &[u32], wave_size: WaveSize) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 1,
            wave_size,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x71u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    let module = match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected fragment shader to lift cleanly, got {err}"),
    };
    if let Err(err) = verify_module(&module) {
        panic!("lifted module failed IR verification: {err:?}");
    }
    module
}

pub(crate) fn subgroup_ops(module: &IrModule) -> Vec<SubgroupOp> {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::Subgroup { op, .. } if !matches!(op, SubgroupOp::LaneId | SubgroupOp::Ballot) => {
                Some(op)
            }
            _ => None,
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Ladder {
    op: u16,
    identity: u32,
    wave_size: WaveSize,
}

impl Ladder {
    fn seed(self) -> Vec<u32> {
        let mov = match self.wave_size {
            WaveSize::Wave32 => SOP1_OP_MOV_B32,
            WaveSize::Wave64 => SOP1_OP_MOV_B64,
        };
        let mut words = vop3(VOP3_MBCNT_LO_U32_B32, V_LANE, [INLINE_NEG1, INLINE_0, 0]).to_vec();
        if self.wave_size == WaveSize::Wave64 {
            words.extend(vop3(
                VOP3_MBCNT_HI_U32_B32,
                V_LANE,
                [INLINE_NEG1, vgpr(V_LANE), 0],
            ));
        }
        words.push(sop1(mov, SAVED_EXEC, EXEC_LO));
        words.push(sop1(mov, EXEC_LO, 193));
        words.extend(vop1_mov_lit(V_IDENTITY, self.identity));
        words.extend(vop3(
            VOP_CNDMASK_B32,
            V_LADDER,
            [vgpr(V_IDENTITY), vgpr(V_LANE), u16::from(SAVED_EXEC)],
        ));
        words
    }

    fn half_wave_steps(self, steps: &[[u8; 8]]) -> Vec<u32> {
        let mut words: Vec<u32> = steps
            .iter()
            .flat_map(|&lane_sel| dpp8(self.op, V_LADDER, lane_sel))
            .collect();
        words.extend(row_mirror(self.op, V_LADDER));
        words.extend(vop3(
            VOP3_PERMLANEX16_B32,
            V_CROSS_ROW,
            [vgpr(V_LADDER), INLINE_0, INLINE_0],
        ));
        words.push(vop2(self.op, V_LADDER, vgpr(V_CROSS_ROW), V_LADDER));
        words
    }

    fn read_lane(dst: u8, lane: u16) -> [u32; 2] {
        vop3(VOP3_READLANE_B32, dst, [vgpr(V_LADDER), lane, 0])
    }

    fn finish(self, result_sgpr: u8) -> Vec<u32> {
        let mov = match self.wave_size {
            WaveSize::Wave32 => SOP1_OP_MOV_B32,
            WaveSize::Wave64 => SOP1_OP_MOV_B64,
        };
        let mut words = vec![
            sop1(mov, EXEC_LO, SAVED_EXEC),
            vop1(VOP_MOV_B32, 6, u16::from(result_sgpr)),
        ];
        words.extend(mubuf_store_dword(6, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        words
    }

    fn lift_with(self, steps: &[[u8; 8]]) -> IrModule {
        let mut words = self.seed();
        words.extend(self.half_wave_steps(steps));
        if self.wave_size == WaveSize::Wave64 {
            words.extend(Self::read_lane(10, INLINE_32));
            words.push(vop2(self.op, V_LADDER, 10, V_LADDER));
        }
        words.extend(Self::read_lane(11, INLINE_0));
        words.extend(self.finish(11));
        lift_fragment(&words, self.wave_size)
    }

    fn lift(self) -> IrModule {
        self.lift_with(&[PAIR_SWAP, QUAD_SWAP, OCT_SWAP])
    }
}

fn active_lanes(mask: u64) -> impl Iterator<Item = u32> {
    (0..64).filter(move |lane| (mask >> lane) & 1 != 0)
}

#[test]
fn whole_wave_ladders_reduce_over_active_lanes_only() {
    type Expected = fn(u32, u32) -> u32;
    let cases: [(u16, u32, SubgroupReduceOp, Expected); 5] = [
        (VOP_MIN_U32, u32::MAX, SubgroupReduceOp::Min, u32::min),
        (VOP_MAX_U32, 0, SubgroupReduceOp::Max, u32::max),
        (VOP_MIN_I32, 0x7FFF_FFFF, SubgroupReduceOp::Min, u32::min),
        (VOP_OR_B32, 0, SubgroupReduceOp::BitOr, |a, b| a | b),
        (VOP_ADD_NC_U32, 0, SubgroupReduceOp::Add, |a, b| a + b),
    ];
    for (op, identity, reduce_op, combine) in cases {
        for (wave_size, mask) in [
            (WaveSize::Wave32, 0x00F0_0A50_u64),
            (WaveSize::Wave64, 0x0300_0010_0000_0A50),
        ] {
            let module = Ladder {
                op,
                identity,
                wave_size,
            }
            .lift();
            assert_eq!(subgroup_ops(&module), vec![SubgroupOp::Reduce(reduce_op)]);
            let expected = active_lanes(mask).reduce(combine).unwrap_or(identity);
            let stores = eval_wave(&module, mask, [0; 3]);
            for lane in active_lanes(mask) {
                let index = usize::try_from(lane).unwrap_or(usize::MAX);
                assert_eq!(stores[&0][index], expected, "{reduce_op:?} lane {lane}");
            }
        }
    }
}

#[test]
fn float_ladder_over_integer_registers_reduces_as_float() {
    let module = Ladder {
        op: VOP_MIN_F32,
        identity: f32::INFINITY.to_bits(),
        wave_size: WaveSize::Wave32,
    }
    .lift();
    assert_eq!(
        subgroup_ops(&module),
        vec![SubgroupOp::Reduce(SubgroupReduceOp::Min)]
    );
    let pos_zero_sum = Ladder {
        op: VOP_ADD_F32,
        identity: 0.0_f32.to_bits(),
        wave_size: WaveSize::Wave32,
    }
    .lift();
    assert_eq!(
        subgroup_ops(&pos_zero_sum),
        vec![SubgroupOp::Reduce(SubgroupReduceOp::Add)]
    );
}

#[test]
fn direct_uses_of_uniform_ladder_vgpr_share_one_reduction_with_zero_shuffles() {
    let ladder = Ladder {
        op: VOP_OR_B32,
        identity: 0,
        wave_size: WaveSize::Wave32,
    };
    let mut words = ladder.seed();
    words.extend(ladder.half_wave_steps(&[PAIR_SWAP, QUAD_SWAP, OCT_SWAP]));
    words.extend(Ladder::read_lane(11, INLINE_0));
    words.push(sop1(SOP1_OP_MOV_B32, EXEC_LO, SAVED_EXEC));
    words.push(vop1(VOP_MOV_B32, 6, 11));
    words.extend(mubuf_store_dword(6, 0));
    words.extend(mubuf_store_dword(V_LADDER, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_fragment(&words, WaveSize::Wave32);
    assert_eq!(
        subgroup_ops(&module),
        vec![SubgroupOp::Reduce(SubgroupReduceOp::BitOr)]
    );
    let mask = 0x00F0_0A50_u64;
    let expected = active_lanes(mask).fold(0u32, |acc, lane| acc | lane);
    let stores = eval_wave(&module, mask, [0; 3]);
    for lane in active_lanes(mask) {
        let index = usize::try_from(lane).unwrap_or(usize::MAX);
        assert_eq!(stores[&0][index], expected);
        assert_eq!(stores[&4][index], expected);
    }
}

#[test]
fn wave64_halves_combined_in_scalar_registers_become_one_reduction() {
    let ladder = Ladder {
        op: VOP_MIN_U32,
        identity: u32::MAX,
        wave_size: WaveSize::Wave64,
    };
    let mut words = ladder.seed();
    words.extend(ladder.half_wave_steps(&[PAIR_SWAP, QUAD_SWAP, OCT_SWAP]));
    words.extend(Ladder::read_lane(10, INLINE_0));
    words.extend(Ladder::read_lane(11, INLINE_32));
    words.push(crate::tests_exec_waterfall::sop2(
        SOP2_OP_MIN_U32,
        12,
        10,
        11,
    ));
    words.extend(ladder.finish(12));
    let module = lift_fragment(&words, WaveSize::Wave64);
    assert_eq!(
        subgroup_ops(&module),
        vec![SubgroupOp::Reduce(SubgroupReduceOp::Min)]
    );
}

#[test]
fn ladders_that_miss_or_repeat_lanes_keep_their_shuffles() {
    let partial = Ladder {
        op: VOP_MIN_U32,
        identity: u32::MAX,
        wave_size: WaveSize::Wave32,
    }
    .lift_with(&[PAIR_SWAP, QUAD_SWAP]);
    let repeated = Ladder {
        op: VOP_ADD_NC_U32,
        identity: 0,
        wave_size: WaveSize::Wave32,
    }
    .lift_with(&[PAIR_SWAP, PAIR_SWAP, QUAD_SWAP, OCT_SWAP]);
    let wrong_identity = Ladder {
        op: VOP_MIN_U32,
        identity: 0,
        wave_size: WaveSize::Wave32,
    }
    .lift();
    for module in [partial, repeated, wrong_identity] {
        let ops = subgroup_ops(&module);
        assert!(ops.contains(&SubgroupOp::Broadcast));
        assert!(!ops.iter().any(|op| matches!(op, SubgroupOp::Reduce(_))));
    }
}
