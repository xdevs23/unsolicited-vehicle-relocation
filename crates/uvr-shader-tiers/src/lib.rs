// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod cache;
mod cache_actor;
mod cache_types;
mod compile;
mod disk_cache;
mod gpl_build;
mod gpl_link;
mod headroom;
mod inline_samplers;
mod keys;
mod resolver;
mod snapshot_worker;
mod worker;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_actor_concurrency;
#[cfg(test)]
mod tests_buffer_stride;
#[cfg(test)]
mod tests_cache_actor;
#[cfg(test)]
mod tests_disk_cache;
#[cfg(test)]
mod tests_driver_cache_hit;
#[cfg(test)]
mod tests_fixtures;
#[cfg(test)]
mod tests_global_va;
#[cfg(test)]
mod tests_inline_samplers;
#[cfg(test)]
mod tests_mesh;
#[cfg(test)]
mod tests_mock;
#[cfg(test)]
mod tests_mock_actor;
#[cfg(test)]
mod tests_sampler_heap;
#[cfg(test)]
mod tests_slot_count;
#[cfg(test)]
mod tests_snapshot_worker;
#[cfg(test)]
mod tests_tier2;
#[cfg(test)]
mod tests_vertex_inputs;

use std::sync::Arc;

use uvr_gfx_core::PipelineResolverFactory;
use uvr_registry_core::LayerStore;
use uvr_shader_core::{PipelineCompiler, PipelineCompilerSlot, ShaderStageTools};

use crate::resolver::Tier1ResolverFactory;

struct Tier1PipelineCompiler;

impl PipelineCompiler for Tier1PipelineCompiler {
    fn build_resolver_factory(&self, tools: ShaderStageTools) -> Arc<dyn PipelineResolverFactory> {
        Arc::new(Tier1ResolverFactory::new(tools))
    }
}

pub fn register(store: &mut LayerStore) {
    store.register::<PipelineCompilerSlot>(Box::new(Tier1PipelineCompiler));
}
