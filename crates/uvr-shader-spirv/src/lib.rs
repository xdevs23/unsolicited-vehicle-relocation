// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod barrier_uniformity;
mod buffer_dword_offsets;
mod buffer_format_layout_switch;
mod cfg_order;
mod coherent_memory;
mod dual_analysis;
mod emit_alu;
mod emit_alu_bits;
mod emit_atomic;
mod emit_atomic_cas;
mod emit_atomic_float;
mod emit_buffer_format;
mod emit_buffer_format_decode;
mod emit_buffer_format_encode;
mod emit_buffer_format_resolve;
mod emit_buffer_guest_address;
mod emit_buffer_load;
mod emit_buffer_stride_table;
mod emit_cast;
mod emit_cast_pack;
mod emit_cfg;
mod emit_code_data;
mod emit_composite;
mod emit_fn_builder;
mod emit_global;
mod emit_global_va_table;
mod emit_image;
mod emit_image_load;
mod emit_image_query;
mod emit_image_rw;
mod emit_image_sample;
mod emit_io;
mod emit_io_wave64;
mod emit_mem;
mod emit_mem_typed;
mod emit_mesh;
mod emit_mul_legacy;
mod emit_ops;
mod emit_phi;
mod emit_resource_heap;
mod emit_resource_heap_image;
mod emit_resource_heap_length;
mod emit_select_branch;
mod emit_subgroup;
mod emit_subgroup_reduce;
mod emit_subgroup_w64;
mod emit_sync;
mod policy;
mod policy_precision;
mod policy_scan;
mod policy_scan_active_mask;
mod policy_scan_broadcast;
mod policy_scan_buffer;
mod policy_scan_heap_uav;
mod policy_scan_image;
mod policy_scan_image_ops;
mod policy_wave;
pub mod rectlist_gs;
mod rectlist_gs_decl;
mod resolved_buffer_format;
mod resources;
mod resources_buffers;
mod resources_caps;
mod resources_images;
mod resources_io;
mod resources_mesh;
mod types;
mod va_table_words;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_alu;
#[cfg(test)]
mod tests_barrier_uniformity;
#[cfg(test)]
mod tests_bindings_and_ops;
#[cfg(test)]
mod tests_buffer_byte_length;
#[cfg(test)]
mod tests_buffer_dword_index;
#[cfg(test)]
mod tests_buffer_format;
#[cfg(test)]
mod tests_buffer_format_edge;
#[cfg(test)]
mod tests_buffer_format_heap;
#[cfg(test)]
mod tests_buffer_format_hoist;
#[cfg(test)]
mod tests_buffer_format_reference;
#[cfg(test)]
mod tests_buffer_guest_address;
#[cfg(test)]
mod tests_buffer_stride;
#[cfg(test)]
mod tests_code_data;
#[cfg(test)]
mod tests_coherent_atomics;
#[cfg(test)]
mod tests_coherent_memory;
#[cfg(test)]
mod tests_compute_audit;
#[cfg(test)]
mod tests_exec_waterfall;
#[cfg(test)]
mod tests_gfx10_ops_emit;
#[cfg(test)]
mod tests_global_va;
#[cfg(test)]
mod tests_hardening;
#[cfg(test)]
mod tests_heap_uav_reaudit;
#[cfg(test)]
mod tests_image_dim;
#[cfg(test)]
mod tests_image_load_mip;
#[cfg(test)]
mod tests_image_msaa;
#[cfg(test)]
mod tests_image_query;
#[cfg(test)]
mod tests_image_shared_binding;
#[cfg(test)]
mod tests_image_validation;
#[cfg(test)]
mod tests_mesh;
#[cfg(test)]
mod tests_mesh_lane_id;
#[cfg(test)]
mod tests_mul_legacy;
#[cfg(test)]
mod tests_profile_control_flow;
#[cfg(test)]
mod tests_profile_precision;
#[cfg(test)]
mod tests_profile_subgroup;
#[cfg(test)]
mod tests_resource_heap;
#[cfg(test)]
mod tests_resource_heap_aliasing;
#[cfg(test)]
mod tests_resource_heap_ops;
#[cfg(test)]
mod tests_sampler_heap;
#[cfg(test)]
mod tests_spirv_audit;
#[cfg(test)]
mod tests_spirv_interp;
#[cfg(test)]
mod tests_spirv_interp_float;
#[cfg(test)]
mod tests_spirv_interp_wide;
#[cfg(test)]
mod tests_stage_abi;
#[cfg(test)]
mod tests_stage_abi_link;
#[cfg(test)]
mod tests_storage_image;
#[cfg(test)]
mod tests_storage_image_rw;
#[cfg(test)]
mod tests_storage_image_rw_narrow;
#[cfg(test)]
mod tests_subgroup_reduce;
#[cfg(test)]
mod tests_u64_buffer_offset;
#[cfg(test)]
mod tests_wave64_emulation;
#[cfg(test)]
mod tests_wave64_fragment_lane_broadcast;
#[cfg(test)]
mod tests_wave64_narrowing;
#[cfg(test)]
mod tests_wave64_padded;
#[cfg(test)]
mod tests_wave64_reduction;

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    IrModule, LoweringProfile, ShaderError, ShaderStage, SpirvBinary, SpirvEmitter,
    SpirvEmitterSlot,
};

pub use rectlist_gs::{RectListVaryingDesc, emit_rectlist_geometry_spirv};

struct SpirvIrEmitter;

impl SpirvEmitter for SpirvIrEmitter {
    fn emit_with_profile(
        &self,
        module: &IrModule,
        profile: &LoweringProfile,
    ) -> Result<SpirvBinary, ShaderError> {
        emit_cfg::emit_module_with_profile(module, profile)
    }

    fn emit_rectlist_geometry(
        &self,
        outputs: &[RectListVaryingDesc],
    ) -> Result<SpirvBinary, ShaderError> {
        let words = emit_rectlist_geometry_spirv(outputs)?;
        Ok(SpirvBinary {
            stage: ShaderStage::Geometry,
            words,
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
            image_component_types: BTreeMap::new(),
            image_view_kinds: BTreeMap::new(),
        })
    }
}

pub fn register(store: &mut LayerStore) {
    store.register::<SpirvEmitterSlot>(Box::new(SpirvIrEmitter));
}
