// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod cfg;
mod cfg_dom;
mod cfg_struct;
mod decoder;
mod decoder_six;
mod descriptor_track;
mod lift;
mod lift_bindings;
mod lift_eval;
mod lift_image;
mod lift_lanes;
mod lift_mem;
mod lift_scalar;
mod lift_sop2;
mod lift_vector;
mod lift_vop3;
mod lift_vop3p;
mod opcodes;
mod operand;
mod ssa;

#[cfg(test)]
mod tests_buffer_idxen;
#[cfg(test)]
mod tests_cfg;
#[cfg(test)]
mod tests_console_ops;
#[cfg(test)]
mod tests_decode;
#[cfg(test)]
mod tests_descriptor_track;
#[cfg(test)]
mod tests_shaders;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{DecodedContainer, IrModule, IsaLifter, IsaLifterSlot, ShaderError};

struct Gfx10IsaLifter;

impl IsaLifter for Gfx10IsaLifter {
    fn lift(&self, container: &DecodedContainer) -> Result<IrModule, ShaderError> {
        let program =
            decoder::decode_program(&container.bytecode, container.register_contract.wave_size)?;
        let cfg = cfg::build_cfg(&program)?;
        lift::lift_module(container, &program, &cfg)
    }
}

pub fn register(store: &mut LayerStore) {
    store.register::<IsaLifterSlot>(Box::new(Gfx10IsaLifter));
}
