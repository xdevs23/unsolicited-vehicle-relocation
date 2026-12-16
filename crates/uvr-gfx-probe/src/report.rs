// SPDX-License-Identifier: MIT

use std::fmt::Write;

use uvr_gfx_core::{GpuCapabilities, MemoryBudgetSnapshot, MemoryPoolStats, SwapchainInfo};
use uvr_shader_core::LoweringTarget;

use crate::memory_probe::MemoryProbeSummary;

fn format_uuid(bytes: [u8; 16]) -> String {
    let mut out = String::with_capacity(36);
    for (idx, byte) in bytes.iter().enumerate() {
        if matches!(idx, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        if write!(out, "{byte:02x}").is_err() {
            break;
        }
    }
    out
}

fn format_opt_u32(val: Option<u32>) -> String {
    val.map_or_else(|| String::from("n/a"), |v| v.to_string())
}

fn format_opt_u64(val: Option<u64>) -> String {
    val.map_or_else(|| String::from("n/a"), |v| v.to_string())
}

fn print_memory_and_queues(caps: &GpuCapabilities, live_snapshot: &MemoryBudgetSnapshot) {
    println!("queue_families: {}", caps.queue_families.len());
    for family in &caps.queue_families {
        println!(
            "  family[{}]: count={} caps={:?} ts_bits={} granularity={:?}",
            family.family_index,
            family.queue_count,
            family.capabilities,
            family.timestamp_valid_bits,
            family.min_image_transfer_granularity
        );
    }

    let pressure_text = live_snapshot
        .pressure
        .or(caps.memory_pressure)
        .map_or_else(|| String::from("unavailable"), |p| p.to_string());
    println!(
        "memory: heaps={} types={} pressure={pressure_text}",
        caps.memory_heaps.len(),
        caps.memory_types.len(),
    );
    for heap in &caps.memory_heaps {
        println!(
            "  heap[{}]: size_bytes={} device_local={}",
            heap.heap_index, heap.size_bytes, heap.device_local
        );
    }
    for mem_type in &caps.memory_types {
        println!(
            "  type[{}]: heap={} props={:?}",
            mem_type.type_index, mem_type.heap_index, mem_type.properties
        );
    }
    if let Some(budgets) = live_snapshot
        .budgets
        .as_deref()
        .or(caps.memory_budgets.as_deref())
    {
        for budget in budgets {
            println!(
                "  budget[{}]: budget_bytes={} usage_bytes={}",
                budget.heap_index, budget.budget_bytes, budget.usage_bytes
            );
        }
    }
}

fn print_memory_pool_stats(label: &str, stats: MemoryPoolStats) {
    println!(
        "{label}: slabs={} dedicated={} allocated_bytes={} slab_capacity_bytes={} staging_capacity_bytes={} staging_in_flight_bytes={} live_device_allocations={}",
        stats.slab_count,
        stats.dedicated_count,
        stats.allocated_bytes,
        stats.slab_capacity_bytes,
        stats.staging_capacity_bytes,
        stats.staging_in_flight_bytes,
        stats.live_device_allocations
    );
}

fn print_memory_probe_summary(summary: &MemoryProbeSummary) {
    for (idx, upload) in summary.uploads.iter().enumerate() {
        let ticket_text = upload
            .ticket
            .map_or_else(|| String::from("none"), |t| t.to_string());
        println!(
            "staging_upload[{idx}]: bytes={} route={} ticket={ticket_text}",
            upload.bytes_copied, upload.route
        );
    }
    print_memory_pool_stats("memory_stats_active", summary.active_stats);
    println!(
        "memory_reclaim: released_bytes={} slabs_freed={} staging_shrunk_bytes={}",
        summary.reclaim.released_bytes,
        summary.reclaim.slabs_freed,
        summary.reclaim.staging_shrunk_bytes
    );
    print_memory_pool_stats("memory_stats_after_reclaim", summary.post_reclaim_stats);
    let last_text = summary.last_pressure.map_or_else(
        || String::from("none"),
        |(lvl, cause)| format!("{lvl}/{cause}"),
    );
    println!(
        "pressure_observer: notifications={} last={last_text}",
        summary.pressure_notifications
    );
}

pub fn print_probe_report(
    backend_name: &str,
    caps: &GpuCapabilities,
    live_snapshot: &MemoryBudgetSnapshot,
    initial_swapchain: SwapchainInfo,
    recreated_swapchain: SwapchainInfo,
    memory_summary: &MemoryProbeSummary,
) {
    println!("backend: {backend_name}");
    println!("device: {}", caps.device_name);
    println!("device_kind: {}", caps.device_kind);
    println!(
        "pci_ids: vendor=0x{:04x} device=0x{:04x}",
        caps.vendor_id, caps.device_id
    );
    println!("device_uuid: {}", format_uuid(caps.device_uuid));
    println!("api_version: {}", caps.api_version);
    println!(
        "driver: {} ({}) version=0x{:08x} uuid={}",
        caps.driver.name,
        caps.driver.info,
        caps.driver.version,
        format_uuid(caps.driver.driver_uuid)
    );
    println!(
        "pipeline_cache_id: vendor=0x{:04x} device=0x{:04x} driver_version=0x{:08x} uuid={}",
        caps.pipeline_cache_id.vendor_id,
        caps.pipeline_cache_id.device_id,
        caps.pipeline_cache_id.driver_version,
        format_uuid(caps.pipeline_cache_id.cache_uuid)
    );
    match caps.pipeline_cache_probe {
        Some(probe) => println!(
            "pipeline_cache_probe: driver_internal_hit={} serialized_bytes={} imported_hit={}",
            probe.driver_internal_hit, probe.serialized_bytes, probe.imported_hit
        ),
        None => println!("pipeline_cache_probe: skipped"),
    }
    println!(
        "subgroup: size={} range=[{}, {}] max_workgroup_subgroups={} quad_all_stages={} ops={:?} controls={:?} stages={:?} required_size_stages={:?}",
        caps.subgroup.size,
        format_opt_u32(caps.subgroup.min_size),
        format_opt_u32(caps.subgroup.max_size),
        format_opt_u32(caps.subgroup.max_compute_workgroup_subgroups),
        caps.subgroup.quad_operations_in_all_stages,
        caps.subgroup.operations,
        caps.subgroup.controls,
        caps.subgroup.supported_stages,
        caps.subgroup.required_size_stages
    );
    println!(
        "limits: buf_img_gran={} non_coherent={} min_map={} ubo_align={} ssbo_align={} texel_align={} copy_off={} copy_pitch={} max_allocs={} max_alloc_bytes={} max_buf_bytes={} max_shared_bytes={} max_ubo_bytes={} max_sets={} max_push_bytes={}",
        caps.limits.buffer_image_granularity.get(),
        caps.limits.non_coherent_atom_size,
        caps.limits.min_memory_map_alignment,
        caps.limits.min_uniform_buffer_offset_alignment,
        caps.limits.min_storage_buffer_offset_alignment,
        caps.limits.min_texel_buffer_offset_alignment,
        caps.limits.optimal_buffer_copy_offset_alignment,
        caps.limits.optimal_buffer_copy_row_pitch_alignment,
        caps.limits.max_memory_allocation_count,
        caps.limits.max_memory_allocation_size,
        format_opt_u64(caps.limits.max_buffer_size),
        caps.limits.max_compute_shared_memory_size,
        caps.limits.max_uniform_buffer_range,
        caps.limits.max_bound_descriptor_sets,
        caps.limits.max_push_constants_size
    );

    print_memory_and_queues(caps, live_snapshot);

    println!("features: {}", caps.features);
    let lowering = LoweringTarget::from_gpu_capabilities(caps);
    println!(
        "lowering_target: subgroup={} range=[{}, {}] max_wg_subgroups={} max_shared_bytes={} max_ubo_bytes={} demote={} fp16={} int16={} fp64={} int64={}",
        lowering.subgroup_size,
        format_opt_u32(lowering.subgroup_min_size),
        format_opt_u32(lowering.subgroup_max_size),
        format_opt_u32(lowering.max_compute_workgroup_subgroups),
        lowering.max_compute_shared_memory_bytes,
        lowering.max_uniform_buffer_bytes,
        lowering.supports_demote_to_helper(),
        lowering.supports_float16(),
        lowering.supports_int16(),
        lowering.supports_float64(),
        lowering.supports_int64()
    );
    println!(
        "swapchain_initial: extent={} images={} format={} present_mode={}",
        initial_swapchain.extent,
        initial_swapchain.image_count,
        initial_swapchain.format,
        initial_swapchain.present_mode
    );
    println!(
        "swapchain_recreated: extent={} images={} format={} present_mode={}",
        recreated_swapchain.extent,
        recreated_swapchain.image_count,
        recreated_swapchain.format,
        recreated_swapchain.present_mode
    );
    print_memory_probe_summary(memory_summary);
}
