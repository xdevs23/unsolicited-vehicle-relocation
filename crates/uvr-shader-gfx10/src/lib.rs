// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod binding_usage;
mod buffer_format_op;
mod cache_control;
mod cfg;
mod cfg_dom;
mod cfg_execz_fold;
mod cfg_flow;
mod cfg_flow_solve;
mod cfg_graph;
mod cfg_ladder;
mod cfg_ladder_scope;
mod cfg_ladder_selector;
mod cfg_long_jump;
mod cfg_merge;
mod cfg_merge_exit;
mod cfg_reduce;
mod cfg_route;
mod cfg_scalar_effects;
mod cfg_scalar_liveness;
mod cfg_struct;
mod code_data;
mod code_data_offset;
mod code_pointer;
mod code_provenance;
mod code_provenance_add;
mod code_provenance_paths;
mod decoder;
mod decoder_inst;
mod decoder_six;
mod dense_val;
mod descriptor_flow;
mod descriptor_flow_cmp128;
mod descriptor_flow_exec;
mod descriptor_flow_exec_facts;
mod descriptor_flow_guard;
mod descriptor_flow_handle;
mod descriptor_flow_lattice;
mod descriptor_flow_meet;
mod descriptor_flow_resolve;
mod descriptor_flow_shortcircuit;
mod descriptor_flow_vgpr;
mod descriptor_index_uses;
mod descriptor_track;
mod image_descriptor_demand;
mod image_descriptor_dims;
mod image_descriptor_fields;
mod image_descriptor_word_emitter;
mod image_descriptor_words;
mod inline_sampler;
mod ir_dce;
mod ir_lane_fold;
mod ir_select_cse;
mod ir_select_fold;
mod ir_select_guard;
mod ir_select_implication;
mod lane_facts;
mod lane_logic;
mod lane_mask;
mod lift;
mod lift_atomic;
mod lift_bindings;
mod lift_buffer_format;
mod lift_buffer_format_static;
mod lift_bvh;
mod lift_bvh_intersect;
mod lift_bvh_node;
mod lift_bvh_word1;
mod lift_cfg;
mod lift_dispatch;
mod lift_dpp;
mod lift_ds;
mod lift_ds_permute;
mod lift_ds_sub_dword;
mod lift_ds_swizzle;
mod lift_entry;
mod lift_eval;
mod lift_exp;
mod lift_global;
mod lift_image;
mod lift_image_gather_level;
mod lift_image_sample;
mod lift_index_stride;
mod lift_lane_spill;
mod lift_lanes;
mod lift_mem;
mod lift_mem_inst;
mod lift_mimg_operands;
mod lift_scalar;
mod lift_scalar_bit;
mod lift_sdwa;
mod lift_smem;
mod lift_sop1_wrexec;
mod lift_sop2;
mod lift_sopk;
mod lift_vector;
mod lift_vop3;
mod lift_vop3_bit_and_cvt;
mod lift_vop3_ops;
mod lift_vop3_pack_sad;
mod lift_vop3p;
mod lift_vop3p_dot;
mod lift_vop_ext;
mod mimg_operands;
mod opcodes;
mod opcodes_scalar;
mod operand;
mod operand_sdwa;
mod path_facts;
mod program_scan;
mod reg_table;
mod root_user_data;
mod root_user_data_sampler;
mod spill_table;
mod ssa;
mod ssa_fold;
mod ssa_graph;
mod ssa_phi;
mod ssa_rewrite;
mod texel_float_flow;
mod texel_lane_paths;
mod texel_numeric;
mod texel_operand_use;
mod texel_origin;
mod texel_reads;
mod texel_scalar_infer;
mod texel_scalar_rewrite;
mod texel_shared;
mod texel_walk;
mod texel_writes;
mod uniformity;
mod vgpr_effects;
mod vop_arity;
mod wave_detect;

#[cfg(test)]
mod tests_buffer_format;
#[cfg(test)]
mod tests_buffer_idxen;
#[cfg(test)]
mod tests_bvh;
#[cfg(test)]
mod tests_bvh_audit;
#[cfg(test)]
mod tests_bvh_descriptor;
#[cfg(test)]
mod tests_bvh_fetched;
#[cfg(test)]
mod tests_bvh_nodes;
#[cfg(test)]
mod tests_bvh_support;
#[cfg(test)]
mod tests_bvh_word1;
#[cfg(test)]
mod tests_cfg;
#[cfg(test)]
mod tests_cfg_execz_fold;
#[cfg(test)]
mod tests_cfg_irreducible;
#[cfg(test)]
mod tests_cfg_ladder;
#[cfg(test)]
mod tests_cfg_ladder_selector;
#[cfg(test)]
mod tests_cfg_long_jump;
#[cfg(test)]
mod tests_cfg_long_jump_edge;
#[cfg(test)]
mod tests_cfg_merge_exit;
#[cfg(test)]
mod tests_cfg_route;
#[cfg(test)]
mod tests_cfg_route_pipeline;
#[cfg(test)]
mod tests_cfg_support;
#[cfg(test)]
mod tests_code_data;
#[cfg(test)]
mod tests_code_data_diamonds;
#[cfg(test)]
mod tests_code_data_lanes;
#[cfg(test)]
mod tests_code_data_paths;
#[cfg(test)]
mod tests_code_data_support;
#[cfg(test)]
mod tests_coherent_memory;
#[cfg(test)]
mod tests_compute_ops;
#[cfg(test)]
mod tests_console_ops;
#[cfg(test)]
mod tests_decode;
#[cfg(test)]
mod tests_descriptor_flow_conflicts;
#[cfg(test)]
mod tests_descriptor_track;
#[cfg(test)]
mod tests_dpp;
#[cfg(test)]
mod tests_ds_bpermute;
#[cfg(test)]
mod tests_ds_sub_dword;
#[cfg(test)]
mod tests_ds_swizzle;
#[cfg(test)]
mod tests_exec_waterfall;
#[cfg(test)]
mod tests_flat_atomics;
#[cfg(test)]
mod tests_frag_opcodes;
#[cfg(test)]
mod tests_gfx10_ops;
#[cfg(test)]
mod tests_gfx10_ops_vector;
#[cfg(test)]
mod tests_global_va;
#[cfg(test)]
mod tests_image_descriptor_audit;
#[cfg(test)]
mod tests_image_descriptor_reaudit;
#[cfg(test)]
mod tests_image_descriptor_words;
#[cfg(test)]
mod tests_image_dim;
#[cfg(test)]
mod tests_image_gather_level;
#[cfg(test)]
mod tests_image_run;
#[cfg(test)]
mod tests_inline_samplers;
#[cfg(test)]
mod tests_inline_samplers_cfg;
#[cfg(test)]
mod tests_ir_eval;
#[cfg(test)]
mod tests_ir_eval_float;
#[cfg(test)]
mod tests_ir_eval_ops;
#[cfg(test)]
mod tests_ir_lane_fold;
#[cfg(test)]
mod tests_ir_select_fold;
#[cfg(test)]
mod tests_ir_shrink;
#[cfg(test)]
mod tests_lane_spill;
#[cfg(test)]
mod tests_lift_bindings;
#[cfg(test)]
mod tests_mesh;
#[cfg(test)]
mod tests_mimg_operands;
#[cfg(test)]
mod tests_mtbuf_format;
#[cfg(test)]
mod tests_ops_extended;
#[cfg(test)]
mod tests_resource_heap;
#[cfg(test)]
mod tests_resource_heap_flow;
#[cfg(test)]
mod tests_root_descriptor_stride;
#[cfg(test)]
mod tests_sampler_heap;
#[cfg(test)]
mod tests_sampler_heap_edge;
#[cfg(test)]
mod tests_sampler_heap_exec;
#[cfg(test)]
mod tests_sampler_heap_handles;
#[cfg(test)]
mod tests_sampler_heap_soundness;
#[cfg(test)]
mod tests_saveexec_aliasing;
#[cfg(test)]
mod tests_sdwa;
#[cfg(test)]
mod tests_shaders;
#[cfg(test)]
mod tests_sop1_wrexec;
#[cfg(test)]
mod tests_sop_scc;
#[cfg(test)]
mod tests_spill_table;
#[cfg(test)]
mod tests_ssa;
#[cfg(test)]
mod tests_stage_abi;
#[cfg(test)]
mod tests_table_bindings;
#[cfg(test)]
mod tests_table_dispatch;
#[cfg(test)]
mod tests_texel_lane_paths;
#[cfg(test)]
mod tests_texel_reads;
#[cfg(test)]
mod tests_texel_shared;
#[cfg(test)]
mod tests_texel_shared_veto;
#[cfg(test)]
mod tests_texel_writes;
#[cfg(test)]
mod tests_vintrp_vopc16_flat;
#[cfg(test)]
mod tests_vop3_bit_and_cvt;
#[cfg(test)]
mod tests_vop3_f64;
#[cfg(test)]
mod tests_vop3_ops;
#[cfg(test)]
mod tests_vop_swap;
#[cfg(test)]
mod tests_wave_detect;
#[cfg(test)]
mod tests_wave_eval;
#[cfg(test)]
mod tests_wave_reduce;
#[cfg(test)]
mod tests_world_audit;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IrModule, IsaLifter, IsaLifterSlot, RootArgumentLayout, ShaderError,
};

struct Gfx10IsaLifter;

impl IsaLifter for Gfx10IsaLifter {
    fn lift(
        &self,
        container: &DecodedContainer,
        root_layout: Option<&RootArgumentLayout>,
    ) -> Result<IrModule, ShaderError> {
        let mut program =
            decoder::decode_program(&container.bytecode, container.register_contract.wave_size)?;
        program.wave_size = wave_detect::detect_effective_wave_size(
            &program,
            container.register_contract.wave_size,
        );
        let cfg = cfg::build_cfg(&program)?;
        lift::lift_module(container, &program, &cfg, root_layout)
    }
}

pub fn register(store: &mut LayerStore) {
    store.register::<IsaLifterSlot>(Box::new(Gfx10IsaLifter));
}
