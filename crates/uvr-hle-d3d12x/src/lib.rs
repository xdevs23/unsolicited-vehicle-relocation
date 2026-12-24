// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod abi;
#[forbid(unsafe_code)]
mod abi_cmd;
mod blob_com;
#[forbid(unsafe_code)]
mod buffer_dirty_track;
#[forbid(unsafe_code)]
mod buffer_format_decode;
#[forbid(unsafe_code)]
mod buffer_page_sync;
#[forbid(unsafe_code)]
mod buffer_stride_table;
#[forbid(unsafe_code)]
mod buffer_sync_state;
#[forbid(unsafe_code)]
mod clear_color;
#[forbid(unsafe_code)]
mod cmdlist_apply_ops;
mod cmdlist_bind;
mod cmdlist_bundle;
mod cmdlist_com;
mod cmdlist_copy;
mod cmdlist_decode;
mod cmdlist_draw;
mod cmdlist_query;
mod cmdlist_render;
#[forbid(unsafe_code)]
mod cmdlist_upload;
#[forbid(unsafe_code)]
mod consumers;
#[forbid(unsafe_code)]
mod depth_color_alias;
mod descriptor_mem;
#[forbid(unsafe_code)]
mod descriptor_table_cache;
mod descriptor_write_collector;
mod device_com;
mod device_descriptors;
mod device_descriptors_copy;
mod device_placed_srv;
mod device_queues;
mod device_resources;
mod device_views;
#[forbid(unsafe_code)]
mod dxgi_abi;
mod dxgi_com;
#[forbid(unsafe_code)]
mod error;
mod exports;
#[forbid(unsafe_code)]
mod fast_cmd_ops;
mod fast_cmdlist;
#[forbid(unsafe_code)]
mod fast_cmdlist_apply;
#[forbid(unsafe_code)]
mod fast_cmdlist_decode;
mod fast_device;
#[forbid(unsafe_code)]
mod fast_views;
#[forbid(unsafe_code)]
mod fence_cascade;
#[forbid(unsafe_code)]
mod fence_com;
#[forbid(unsafe_code)]
mod fence_worker;
#[forbid(unsafe_code)]
mod global_va_table;
mod guest_address;
#[forbid(unsafe_code)]
mod guids;
mod heap_com;
#[forbid(unsafe_code)]
mod image_binding_resolve;
#[forbid(unsafe_code)]
mod image_descriptor_access;
#[forbid(unsafe_code)]
mod in_flight_writes;
mod memory_value;
#[forbid(unsafe_code)]
mod module_dispatch;
mod object_com;
#[forbid(unsafe_code)]
mod parallel_work;
mod pso_abi;
#[forbid(unsafe_code)]
mod pso_abi_types;
#[forbid(unsafe_code)]
mod pso_enums;
#[forbid(unsafe_code)]
mod pso_record;
#[forbid(unsafe_code)]
mod pso_resolve;
#[forbid(unsafe_code)]
mod pso_resolve_batch;
#[forbid(unsafe_code)]
mod pso_resolve_state;
mod pso_stream;
#[forbid(unsafe_code)]
mod pso_telemetry;
#[forbid(unsafe_code)]
mod queue_alias_sync;
#[forbid(unsafe_code)]
mod queue_batch;
#[forbid(unsafe_code)]
mod queue_clock;
mod queue_com;
#[forbid(unsafe_code)]
mod queue_flush;
#[forbid(unsafe_code)]
mod queue_op;
#[forbid(unsafe_code)]
mod queue_ops;
#[forbid(unsafe_code)]
mod queue_ops_clear;
#[forbid(unsafe_code)]
mod queue_ops_copy;
#[forbid(unsafe_code)]
mod queue_ops_descriptors;
#[forbid(unsafe_code)]
mod queue_ops_draw;
#[forbid(unsafe_code)]
mod queue_ops_query;
mod queue_page_mappings;
mod queue_present;
#[forbid(unsafe_code)]
mod queue_scheduler;
#[forbid(unsafe_code)]
mod queue_scheduler_actor;
#[forbid(unsafe_code)]
mod queue_scheduler_lane;
#[forbid(unsafe_code)]
mod queue_scheduler_wake;
mod queue_submit;
#[forbid(unsafe_code)]
mod queue_submit_diag;
#[forbid(unsafe_code)]
mod queue_submit_prepare;
#[forbid(unsafe_code)]
mod queue_submit_stages;
mod queue_write_value;
#[forbid(unsafe_code)]
mod raw_uma_bindings;
#[forbid(unsafe_code)]
mod raw_uma_heap_buffers;
#[forbid(unsafe_code)]
mod rectlist;
#[forbid(unsafe_code)]
mod release;
#[forbid(unsafe_code)]
mod resource_alloc;
mod resource_com;
#[forbid(unsafe_code)]
mod resource_heap_sync;
#[forbid(unsafe_code)]
mod resource_image;
#[forbid(unsafe_code)]
mod resource_image_adopt;
#[forbid(unsafe_code)]
mod resource_image_upgrade;
#[forbid(unsafe_code)]
mod resource_materialize;
#[forbid(unsafe_code)]
mod resource_materialize_batch;
#[forbid(unsafe_code)]
mod resource_materialize_ops;
mod resource_subresource;
#[forbid(unsafe_code)]
mod resource_table_scan;
#[forbid(unsafe_code)]
mod rootsig;
#[forbid(unsafe_code)]
mod rootsig_arena;
#[forbid(unsafe_code)]
mod rootsig_dxbc;
mod rootsig_guest;
#[forbid(unsafe_code)]
mod rootsig_rts0;
#[forbid(unsafe_code)]
mod sampler_decode;
#[forbid(unsafe_code)]
mod sampler_heap_sync;
#[forbid(unsafe_code)]
mod srv_decode;
#[forbid(unsafe_code)]
mod state;
#[forbid(unsafe_code)]
mod state_aux;
#[forbid(unsafe_code)]
mod state_inner;
#[forbid(unsafe_code)]
mod state_ops;
#[forbid(unsafe_code)]
mod state_services;
#[forbid(unsafe_code)]
mod storage_companion;
#[forbid(unsafe_code)]
mod submit_detail;
#[forbid(unsafe_code)]
mod submit_profile;
#[forbid(unsafe_code)]
mod tables_actor;
#[forbid(unsafe_code)]
mod tables_handle;
#[forbid(unsafe_code)]
mod tables_handle_queue;
#[forbid(unsafe_code)]
mod tables_msg;
#[cfg(test)]
mod tests;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_async_graphics_defer;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_buffer_element;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_buffer_view_format;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_bundle_root_state;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_clear_copy_aliasing;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_cmdlist_copy_mem;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_cmdlist_queries;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_cmdlist_x;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_console_samplers;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_copy_resource;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_depth_alias_fixture;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_depth_alias_promotion;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_depth_alias_reaudit;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_depth_alias_scenarios;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_dxgi;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_fast_path;
#[cfg(test)]
mod tests_guarded_pages;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_image_aliasing_and_upgrade;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_image_upgrade_hardening;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_inline_samplers;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_live_uma_fixture;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_memory_wait_fixture;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_memory_wait_ordering;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_memory_wait_reaudit;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_memory_wait_record;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_memory_wait_regressions;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_memory_wait_schedule;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_om_state;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_page_mappings;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_placed_srv;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_placed_uav;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_pso_guest_clock;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_pso_metrics;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_queue_sync;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_raw_image_routing;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_raw_image_tracking;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_raw_uma_bound_fixture;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_raw_uma_heap_buffers;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_redirected_images;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_render_pass_batching;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_resource_heap_sync;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_root_uma_and_upgrade;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_rtv_gaps_uav_only;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_runtime_invariants;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_sampler_encode;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_sampler_heap;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_sampler_heap_sync;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_samplers;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_srv_views;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_state_invariants;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_submit_pipeline;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_tsharp_decode;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uav_routing_regressions;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_dirty_track;
#[cfg(test)]
mod tests_uma_dirty_track_alias;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_image_background;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_image_sync;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_image_sync_state;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_read;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_uma_skip;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_write_value;
#[forbid(unsafe_code)]
mod uma_image_chunks;
#[forbid(unsafe_code)]
mod uma_image_detile;
#[forbid(unsafe_code)]
mod uma_image_layout;
#[forbid(unsafe_code)]
mod uma_image_pack;
#[forbid(unsafe_code)]
mod uma_image_source_read;
#[forbid(unsafe_code)]
mod uma_image_stream;
#[forbid(unsafe_code)]
mod uma_image_subresources;
#[forbid(unsafe_code)]
mod uma_image_sync;
#[forbid(unsafe_code)]
mod uma_mirror;
#[forbid(unsafe_code)]
mod uma_partial_read;
#[forbid(unsafe_code)]
mod uma_raw_pack;
mod uma_read;
#[forbid(unsafe_code)]
mod uma_readability;
#[forbid(unsafe_code)]
mod uma_readable_run;
#[forbid(unsafe_code)]
mod uma_staging_pool;
#[forbid(unsafe_code)]
mod uma_upload_metrics;
#[forbid(unsafe_code)]
mod uma_upload_pipeline;
#[forbid(unsafe_code)]
mod va_map;

use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GraphicsBackendConsumerSlot,
    PipelineResolverFactoryConsumerSlot, PresentSurfaceProviderConsumerSlot,
    ShaderTelemetrySourceSlot,
};
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiModuleSlot, CarrierHostConsumerSlot, ComDispatcherSlot, FenceSignalSinkSlot,
    GuestClockConsumerSlot, PhysicalPageStoreConsumerSlot, SurfaceLayoutCalculatorConsumerSlot,
    TelemetryConsumerSlot,
};

use crate::state::D3D12XInner;

pub const D3D12X_DLL_NAME: &str = "d3d12_xs.dll";

pub use error::{D3D12XError, RootSigErrorKind};

#[derive(Clone)]
pub struct D3D12XModule {
    pub(crate) inner: Arc<D3D12XInner>,
}

impl Default for D3D12XModule {
    fn default() -> Self {
        Self::new()
    }
}

impl D3D12XModule {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(D3D12XInner::new()),
        }
    }

    pub fn shader_touch_count(
        &self,
        pipeline_digest: ContentDigest,
        variant_key: DrawVariantKey,
    ) -> Result<Option<u64>, D3D12XError> {
        self.inner
            .pso_telemetry
            .touch_count(pipeline_digest, variant_key)
    }

    pub fn shader_touch_seen_count(&self) -> Result<usize, D3D12XError> {
        self.inner.pso_telemetry.seen_count()
    }
}

pub fn register(store: &mut LayerStore) {
    let module = D3D12XModule::new();
    store.register::<ApiModuleSlot>(Box::new(module.clone()));
    store.register::<ComDispatcherSlot>(Box::new(module.clone()));
    store.register::<GraphicsBackendConsumerSlot>(Box::new(module.clone()));
    store.register::<PresentSurfaceProviderConsumerSlot>(Box::new(module.clone()));
    store.register::<PipelineResolverFactoryConsumerSlot>(Box::new(module.clone()));
    store.register::<ShaderTelemetrySourceSlot>(Box::new(module.clone()));
    store.register::<CarrierHostConsumerSlot>(Box::new(module.clone()));
    store.register::<GuestClockConsumerSlot>(Box::new(module.clone()));
    store.register::<SurfaceLayoutCalculatorConsumerSlot>(Box::new(module.clone()));
    store.register::<TelemetryConsumerSlot>(Arc::new(module.clone()));
    store.register::<FenceSignalSinkSlot>(Arc::new(module.clone()));
    store.register::<PhysicalPageStoreConsumerSlot>(Box::new(module));
}
