// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, BuiltInKind, InterpolationMode, IrOp, IrType, ScalarType, ShaderStage,
    ValueId,
};

use crate::lift::LiftContext;
use crate::root_user_data::seed_root_constant_sgprs;
use crate::ssa::RegKey;

impl LiftContext<'_> {
    fn seed_vertex_fetch_inputs(&mut self, entry: BlockId, zero_u32: ValueId) {
        let vertex_id = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::LoadBuiltIn(BuiltInKind::VertexId),
        );
        let instance_id = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::LoadBuiltIn(BuiltInKind::InstanceId),
        );
        self.ssa.write_reg(RegKey::Vgpr(0), entry, vertex_id);
        self.ssa.write_reg(RegKey::Vgpr(1), entry, instance_id);
        self.ssa.write_reg(RegKey::Vgpr(2), entry, zero_u32);
        self.ssa.write_reg(RegKey::Vgpr(3), entry, zero_u32);

        let locations: Vec<u32> = self
            .container
            .register_contract
            .interpolants
            .iter()
            .map(|&(loc, _)| loc)
            .collect();
        for loc in locations {
            let vec4 = self.ssa.emit(
                entry,
                IrType::Vector {
                    lanes: 4,
                    scalar: ScalarType::F32,
                },
                IrOp::LoadInput {
                    location: loc,
                    interpolation: InterpolationMode::Smooth,
                },
            );
            for chan in 0..4u32 {
                let vgpr = 4u32
                    .saturating_add(loc.saturating_mul(4))
                    .saturating_add(chan);
                if let Ok(reg) = u8::try_from(vgpr) {
                    let comp = self.ssa.emit(
                        entry,
                        IrType::Scalar(ScalarType::F32),
                        IrOp::Extract {
                            vector: vec4,
                            index: chan,
                        },
                    );
                    let raw = self.ensure_scalar(entry, comp, ScalarType::U32);
                    self.ssa.write_reg(RegKey::Vgpr(reg), entry, raw);
                }
            }
        }
    }

    fn seed_compute_inputs(&mut self, entry: BlockId, input_vgprs: u8) {
        let enables = self.container.register_contract.workgroup_id_enables;
        if enables.into_iter().any(|enabled| enabled) {
            let wgid = self.ssa.emit(
                entry,
                IrType::Vector {
                    lanes: 3,
                    scalar: ScalarType::U32,
                },
                IrOp::LoadBuiltIn(BuiltInKind::WorkgroupId),
            );
            let mut next_sgpr = self.container.register_contract.user_sgpr_count;
            for (axis, enabled) in [(0u32, enables[0]), (1, enables[1]), (2, enables[2])] {
                if enabled {
                    let comp = self.ssa.emit(
                        entry,
                        IrType::Scalar(ScalarType::U32),
                        IrOp::Extract {
                            vector: wgid,
                            index: axis,
                        },
                    );
                    self.ssa.write_reg(RegKey::Sgpr(next_sgpr), entry, comp);
                    next_sgpr = next_sgpr.saturating_add(1);
                }
            }
        }
        if input_vgprs > 0 {
            let lid = self.ssa.emit(
                entry,
                IrType::Vector {
                    lanes: 3,
                    scalar: ScalarType::U32,
                },
                IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId),
            );
            for reg in 0..input_vgprs.min(3) {
                let comp = self.ssa.emit(
                    entry,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Extract {
                        vector: lid,
                        index: u32::from(reg),
                    },
                );
                self.ssa.write_reg(RegKey::Vgpr(reg), entry, comp);
            }
        }
    }

    fn seed_mesh_inputs(&mut self, entry: BlockId, zero_u32: ValueId) {
        let local_idx = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
        );
        let wave_shift = self.ssa.emit_const(
            ScalarType::U32,
            u64::from(self.ssa.wave_size().lanes().trailing_zeros()),
        );
        let wave_id = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: local_idx,
                rhs: wave_shift,
            },
        );
        let mask_4 = self.ssa.emit_const(ScalarType::U32, 0xF);
        let wave_id_masked = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: wave_id,
                rhs: mask_4,
            },
        );
        let shift_24 = self.ssa.emit_const(ScalarType::U32, 24);
        let merged_wave_info = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs: wave_id_masked,
                rhs: shift_24,
            },
        );
        self.ssa.write_reg(RegKey::Sgpr(3), entry, merged_wave_info);

        for reg in 0..5u8 {
            self.ssa.write_reg(RegKey::Vgpr(reg), entry, zero_u32);
        }

        let wg_id = self.ssa.emit(
            entry,
            IrType::Vector {
                lanes: 3,
                scalar: ScalarType::U32,
            },
            IrOp::LoadBuiltIn(BuiltInKind::WorkgroupId),
        );
        let wg_x = self.ssa.emit(
            entry,
            IrType::Scalar(ScalarType::U32),
            IrOp::Extract {
                vector: wg_id,
                index: 0,
            },
        );
        let mesh_stride = self
            .container
            .register_contract
            .mesh
            .as_ref()
            .map_or(1, |m| m.mesh_stride);
        let mesh_group = if mesh_stride <= 1 {
            wg_x
        } else {
            let stride = self.ssa.emit_const(ScalarType::U32, u64::from(mesh_stride));
            self.ssa.emit(
                entry,
                IrType::Scalar(ScalarType::U32),
                IrOp::Binary {
                    op: BinaryOp::Mul,
                    lhs: wg_x,
                    rhs: stride,
                },
            )
        };
        self.ssa.write_reg(RegKey::Vgpr(5), entry, mesh_group);
    }

    pub fn seed_entry_registers(&mut self, has_vintrp: bool, has_fetch_shader: bool) {
        let entry = BlockId(0);
        let zero_u32 = self.ssa.emit_const(ScalarType::U32, 0);
        self.ssa.write_reg(RegKey::VccLo, entry, zero_u32);
        self.ssa.write_reg(RegKey::VccHi, entry, zero_u32);
        let scc_false = self.ssa.emit_const(ScalarType::Bool, 0);
        self.ssa.write_reg(RegKey::Scc, entry, scc_false);

        for reg in 0..self.container.register_contract.user_sgpr_count {
            let zero = self.ssa.emit_const(ScalarType::U32, 0);
            self.ssa.write_reg(RegKey::Sgpr(reg), entry, zero);
        }
        seed_root_constant_sgprs(self, entry);

        let input_vgprs = self.container.register_contract.input_vgpr_count;
        match self.container.stage {
            ShaderStage::Vertex if has_fetch_shader => {
                self.seed_vertex_fetch_inputs(entry, zero_u32);
            }
            ShaderStage::Vertex => {
                for reg in 0..input_vgprs {
                    let val = match reg {
                        0 => self.ssa.emit(
                            entry,
                            IrType::Scalar(ScalarType::U32),
                            IrOp::LoadBuiltIn(BuiltInKind::VertexId),
                        ),
                        1 => self.ssa.emit(
                            entry,
                            IrType::Scalar(ScalarType::U32),
                            IrOp::LoadBuiltIn(BuiltInKind::InstanceId),
                        ),
                        other => {
                            let f32_in = self.ssa.emit(
                                entry,
                                IrType::Scalar(ScalarType::F32),
                                IrOp::LoadInput {
                                    location: u32::from(other),
                                    interpolation: InterpolationMode::Smooth,
                                },
                            );
                            self.ensure_scalar(entry, f32_in, ScalarType::U32)
                        }
                    };
                    self.ssa.write_reg(RegKey::Vgpr(reg), entry, val);
                }
            }
            ShaderStage::Compute => self.seed_compute_inputs(entry, input_vgprs),
            ShaderStage::Mesh => self.seed_mesh_inputs(entry, zero_u32),
            ShaderStage::Fragment if has_vintrp => {
                for reg in 0..input_vgprs {
                    self.ssa.write_reg(RegKey::Vgpr(reg), entry, zero_u32);
                }
            }
            _ => {
                for reg in 0..input_vgprs {
                    let mode = self.interpolant_mode(u32::from(reg));
                    let f32_in = self.ssa.emit(
                        entry,
                        IrType::Scalar(ScalarType::F32),
                        IrOp::LoadInput {
                            location: u32::from(reg),
                            interpolation: mode,
                        },
                    );
                    let raw = self.ensure_scalar(entry, f32_in, ScalarType::U32);
                    self.ssa.write_reg(RegKey::Vgpr(reg), entry, raw);
                }
            }
        }
    }
}
