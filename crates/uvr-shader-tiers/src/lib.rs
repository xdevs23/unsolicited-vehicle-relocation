// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod bin_io;
mod cache;
mod cache_actor;
mod cache_actor_state;
mod cache_drain;
mod cache_types;
mod codec;
mod compile;
mod compile_lease;
mod cost_model;
mod disk_cache;
mod disk_cache_prune;
mod gpl_build;
mod gpl_link;
mod headroom;
mod inline_samplers;
mod keys;
mod lane_budget;
mod layout_desc;
mod observed_cache;
mod pending_queue;
mod prewarm;
mod prewarm_hints;
mod rectlist_stage;
mod registration_backlog;
mod resolver;
mod resolver_async;
mod resolver_lookup;
mod resolver_ops;
mod snapshot_io;
mod snapshot_worker;
mod stage_build;
mod stage_cache;
mod stage_codec;
mod stage_costs;
mod stage_slots;
mod tier2_build;
mod tier2_state;
mod tier2_trials;
mod vkcache_shards;
mod winners_codec;
mod worker;
mod worker_coord;
mod worker_coord_dispatch;
mod worker_coord_leases;
mod worker_exec;
mod worker_types;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_actor_concurrency;
#[cfg(test)]
mod tests_async_graphics;
#[cfg(test)]
mod tests_async_graphics_hardening;
#[cfg(test)]
mod tests_boot_prewarm;
#[cfg(test)]
mod tests_buffer_stride;
#[cfg(test)]
mod tests_cache_actor;
#[cfg(test)]
mod tests_compile_lanes;
#[cfg(test)]
mod tests_compile_observer;
#[cfg(test)]
mod tests_disk_cache;
#[cfg(test)]
mod tests_driver_cache_hit;
#[cfg(test)]
mod tests_fixtures;
#[cfg(test)]
mod tests_global_va;
#[cfg(test)]
mod tests_headroom;
#[cfg(test)]
mod tests_inline_samplers;
#[cfg(test)]
mod tests_inline_samplers_cache;
#[cfg(test)]
mod tests_lane_budget;
#[cfg(test)]
mod tests_mesh;
#[cfg(test)]
mod tests_mock;
#[cfg(test)]
mod tests_mock_actor;
#[cfg(test)]
mod tests_observed_cache;
#[cfg(test)]
mod tests_prewarm;
#[cfg(test)]
mod tests_prewarm_hints;
#[cfg(test)]
mod tests_registration_backlog;
#[cfg(test)]
mod tests_resource_heap;
#[cfg(test)]
mod tests_sampler_heap;
#[cfg(test)]
mod tests_slot_count;
#[cfg(test)]
mod tests_snapshot_worker;
#[cfg(test)]
mod tests_stage_abi;
#[cfg(test)]
mod tests_storage_image_bindings;
#[cfg(test)]
mod tests_tier2;
#[cfg(test)]
mod tests_tier2_cost_model;
#[cfg(test)]
mod tests_tier2_hardening;
#[cfg(test)]
mod tests_tier2_persistence;
#[cfg(test)]
mod tests_vertex_inputs;
#[cfg(test)]
mod tests_vkcache_mock;
#[cfg(test)]
mod tests_vkcache_shards;
#[cfg(test)]
mod tests_worker_pool;
#[cfg(test)]
mod tests_worker_priority;

use std::sync::Arc;

use uvr_gfx_core::{
    GfxError, GraphicsDevice, PipelineResolver, PipelineResolverConfig, PipelineResolverFactory,
    ShaderTelemetryConsumer, ShaderTelemetryConsumerSlot,
};
use uvr_profile_core::{
    ProfileActuator, ProfileActuatorSlot, ProfileObserverConsumer, ProfileObserverConsumerSlot,
};
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{TelemetryConsumer, TelemetryConsumerSlot};
use uvr_shader_core::{PipelineCompiler, PipelineCompilerSlot, ShaderStageTools};

use crate::prewarm_hints::ShaderPrewarmHub;
use crate::resolver::Tier1PipelineResolver;

struct Tier1ResolverFactory {
    tools: Arc<ShaderStageTools>,
    prewarm_hub: Arc<ShaderPrewarmHub>,
}

impl PipelineResolverFactory for Tier1ResolverFactory {
    fn create_resolver(
        &self,
        device: Arc<dyn GraphicsDevice>,
        config: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        let resolver = Arc::new(Tier1PipelineResolver::new(
            device,
            Arc::clone(&self.tools),
            config,
        )?);
        self.prewarm_hub
            .register_resolver(Arc::downgrade(&resolver));
        Ok(resolver)
    }
}

struct Tier1PipelineCompiler {
    prewarm_hub: Arc<ShaderPrewarmHub>,
}

impl PipelineCompiler for Tier1PipelineCompiler {
    fn build_resolver_factory(&self, tools: ShaderStageTools) -> Arc<dyn PipelineResolverFactory> {
        Arc::new(Tier1ResolverFactory {
            tools: Arc::new(tools),
            prewarm_hub: Arc::clone(&self.prewarm_hub),
        })
    }
}

pub fn register(store: &mut LayerStore) {
    let prewarm_hub = Arc::new(ShaderPrewarmHub::new());
    store.register::<PipelineCompilerSlot>(Box::new(Tier1PipelineCompiler {
        prewarm_hub: Arc::clone(&prewarm_hub),
    }));
    store.register::<ProfileActuatorSlot>(Arc::clone(&prewarm_hub) as Arc<dyn ProfileActuator>);
    store.register::<ProfileObserverConsumerSlot>(
        Arc::clone(&prewarm_hub) as Arc<dyn ProfileObserverConsumer>
    );
    store.register::<TelemetryConsumerSlot>(Arc::clone(&prewarm_hub) as Arc<dyn TelemetryConsumer>);
    store.register::<ShaderTelemetryConsumerSlot>(prewarm_hub as Arc<dyn ShaderTelemetryConsumer>);
}
