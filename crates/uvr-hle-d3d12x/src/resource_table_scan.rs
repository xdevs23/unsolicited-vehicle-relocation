// SPDX-License-Identifier: MIT

use uvr_gfx_core::RootArgumentLayout;

use crate::state::{CbvSrvUavDescriptor, FixedImageBindings, ObjectTables, RootBindingView};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableScanLimit {
    Skip,
    Bounded(u32),
    Unbounded,
}

#[must_use]
pub fn table_scan_limit(
    layout: &RootArgumentLayout,
    param_idx: u32,
    table_limits: Option<&[(u32, u32)]>,
) -> Option<u32> {
    if let Some(limits) = table_limits {
        return Some(
            limits
                .iter()
                .find_map(|&(param, count)| (param == param_idx).then_some(count))
                .unwrap_or(0),
        );
    }
    layout.table_slot_count(param_idx).flatten()
}

#[must_use]
pub fn resource_table_scan_limit(
    root_layout: Option<&RootArgumentLayout>,
    param_idx: u32,
    table_limits: Option<&[(u32, u32)]>,
    legacy_slot_limit: Option<u32>,
) -> TableScanLimit {
    let limit = if let Some(layout) = root_layout {
        if layout.table_is_sampler(param_idx) != Some(false) {
            return TableScanLimit::Skip;
        }
        table_scan_limit(layout, param_idx, table_limits)
    } else {
        legacy_slot_limit
    };
    match limit {
        Some(0) => TableScanLimit::Skip,
        Some(n) => TableScanLimit::Bounded(n),
        None => TableScanLimit::Unbounded,
    }
}

#[derive(Clone, Copy)]
pub struct ResourceTableScanPlan<'a> {
    root_layout: Option<&'a RootArgumentLayout>,
    table_slot_limits: Option<&'a [(u32, u32)]>,
    legacy_slot_limit: Option<u32>,
    image_bindings: FixedImageBindings<'a>,
}

impl ResourceTableScanPlan<'_> {
    pub(crate) fn route_descriptor(
        self,
        param_idx: u32,
        slot_idx: u32,
        desc: CbvSrvUavDescriptor,
    ) -> impl Iterator<Item = CbvSrvUavDescriptor> {
        let binding = self.root_layout.map_or(Some(slot_idx), |layout| {
            layout.table_binding(param_idx, slot_idx)
        });
        desc.route_at_binding(binding, self.image_bindings)
    }

    #[must_use]
    pub fn limit_for_param(self, param_idx: u32) -> TableScanLimit {
        resource_table_scan_limit(
            self.root_layout,
            param_idx,
            self.table_slot_limits,
            self.legacy_slot_limit,
        )
    }
}

impl ObjectTables {
    #[must_use]
    pub fn resolve_root_argument_layout<'a>(
        &'a self,
        root_signature: Option<u64>,
        pso_root_layout: Option<&'a RootArgumentLayout>,
    ) -> Option<&'a RootArgumentLayout> {
        pso_root_layout.or_else(|| {
            root_signature
                .and_then(|h| self.root_signatures.get(&h))
                .map(|rs| &rs.root_argument_layout)
        })
    }

    #[must_use]
    pub fn resource_table_scan_plan<'a>(
        &'a self,
        device_handle: u64,
        bindings: RootBindingView<'a>,
    ) -> Option<ResourceTableScanPlan<'a>> {
        let dev = self.devices.get(&device_handle)?;
        let pipeline = dev
            .resolved_pipelines
            .get(&(bindings.pipeline_digest, bindings.variant.clone()))
            .copied()?;
        Some(ResourceTableScanPlan {
            root_layout: self
                .resolve_root_argument_layout(bindings.root_signature, bindings.pso_root_layout),
            table_slot_limits: dev
                .pipeline_table_slot_limits
                .get(&pipeline)
                .map(Vec::as_slice),
            legacy_slot_limit: dev.pipeline_descriptor_slots.get(&pipeline).copied(),
            image_bindings: dev.fixed_image_bindings(pipeline),
        })
    }
}

#[cfg(test)]
#[path = "tests_per_param_table_scan.rs"]
mod tests;
