// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, ImageHandle, PipelineHandle, PixelFormat, RootArgumentKind,
    RootArgumentLayout,
};
use uvr_runtime_core::CreatedComObject;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ResourceDesc,
    descriptor_increment_size,
};
use crate::descriptor_mem::{
    DescriptorSlotState, DescriptorVaResolver, decode_raw_descriptor_bytes_with_va,
    encode_tagged_descriptor_bytes,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::queue_ops::{WrittenResources, collect_uav_writes};
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::resource_heap_sync::refresh_resource_heap_slots;
use crate::resource_materialize::mark_resource_attachment_usage;
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess, RootBindingView};
use crate::storage_companion::ensure_storage_companion;
use crate::tests::direct::DirectTables;
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::tex2d_desc;
use crate::tests_depth_alias_fixture::SHARED_VA;
use crate::tests_raw_image_routing::encode_red_tsharp;

const R16_TYPELESS: u32 = 53;
const R16_UNORM: u32 = 56;
const D16_UNORM_S8: u32 = 118;
const TSHARP_R16_UNORM: u32 = 7;

struct TrackingRig {
    dt: DirectTables,
    dev: CreatedComObject,
    heap: u64,
    cpu_start: u64,
    gpu_start: u64,
}

impl TrackingRig {
    fn new() -> Self {
        let mut dt = DirectTables::new();
        let dev = dt.create_device(None, None);
        let (heap, cpu_start, gpu_start) = dt.create_heap(
            dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        );
        Self {
            dt,
            dev,
            heap: heap.handle,
            cpu_start,
            gpu_start,
        }
    }

    fn texture(&mut self, format: u32, flags: u32, image_id: u64) -> (u64, ImageHandle) {
        let desc = tex2d_desc(64, 32, format, flags);
        let handle = self
            .dt
            .committed_resource(self.dev, D3D12_HEAP_TYPE_DEFAULT, &desc)
            .handle;
        let Some(image) = NonZeroU64::new(image_id).map(ImageHandle::new) else {
            panic!("image id must be non-zero");
        };
        if let Some(res) = self.dt.tables.resources.get_mut(&handle) {
            res.gpu_image = Some(image);
        }
        (handle, image)
    }

    fn place(&mut self, desc: &D3D12ResourceDesc) -> u64 {
        let mut out = 0u64;
        let args = [SHARED_VA, ptr_u64(desc), 0, 0, 0, ptr_u64(&raw mut out)];
        self.dt.create_com_obj(self.dev, 133, &args).handle
    }

    fn set_raw_slot(&mut self, slot: u64, resource_handle: u64) {
        let inc = u64::from(descriptor_increment_size(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        ));
        let cpu = self.cpu_start + slot * inc;
        let Some(dev) = self.dt.tables.devices.get_mut(&self.dev.handle) else {
            panic!("device must exist");
        };
        dev.set_cbv_srv_uav_view(
            cpu,
            Some(CbvSrvUavDescriptor::Image {
                resource_handle,
                access: ImageDescriptorAccess::RawTSharp,
                view: None,
            }),
            false,
        );
    }

    fn storage_slots(&mut self) -> Vec<(u32, u64)> {
        let refreshed = refresh_resource_heap_slots(
            &mut self.dt.tables,
            self.dev.handle,
            self.heap,
            false,
            None,
        );
        assert!(refreshed.is_ok());
        let Some(heap) = self.dt.tables.descriptor_heaps.get(&self.heap) else {
            panic!("heap must exist");
        };
        let mut slots: Vec<(u32, u64)> = heap
            .uav_image_slots
            .iter()
            .map(|(&slot, &resource)| (slot, resource))
            .collect();
        slots.sort_unstable();
        assert!(
            slots
                .iter()
                .all(|(slot, _)| heap.pending_storage_companion_slots.contains(slot))
        );
        slots
    }

    fn resolve_tsharp(&self) -> Option<u64> {
        let Some(dev) = self.dt.tables.devices.get(&self.dev.handle) else {
            panic!("device must exist");
        };
        let resolver = DescriptorVaResolver {
            va_map: &dev.va_map,
            resources: &self.dt.tables.resources,
            companions: &dev.storage_companions,
        };
        let raw = encode_red_tsharp(SHARED_VA, TSHARP_R16_UNORM);
        match decode_raw_descriptor_bytes_with_va(raw, |query| resolver.resolve(query)) {
            Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
                resource_handle,
                access: ImageDescriptorAccess::RawTSharp,
                ..
            })) => Some(resource_handle),
            None => None,
            other => panic!("unexpected descriptor {other:?}"),
        }
    }
}

#[test]
fn only_raw_images_at_storage_bindings_count_as_definite_writes() {
    let mut rig = TrackingRig::new();
    let (sampled, _) = rig.texture(R16_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 1);
    let (stored, stored_image) =
        rig.texture(R16_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 2);
    rig.set_raw_slot(0, sampled);
    rig.set_raw_slot(1, stored);
    let table_param = 3;
    let mut parameters = vec![RootArgumentKind::RootCbv; 3];
    parameters.push(RootArgumentKind::DescriptorTable {
        num_descriptors: Some(2),
        is_sampler: false,
    });
    let layout = RootArgumentLayout::new(parameters);
    let Some(storage_binding) = layout.table_binding(table_param, 1) else {
        panic!("table slot must have a binding");
    };
    let digest = ContentDigest::from_bytes([7; 32]);
    let variant = DrawVariantKey::default();
    let pipeline = PipelineHandle::new(NonZeroU64::MIN);
    let dev_handle = rig.dev.handle;
    if let Some(dev) = rig.dt.tables.devices.get_mut(&dev_handle) {
        dev.resolved_pipelines
            .extend([((digest, variant.clone()), pipeline)]);
        dev.pipeline_storage_image_bindings
            .extend([(pipeline, Arc::from([storage_binding]))]);
    }
    let root_tables = [(table_param, rig.gpu_start)];
    let mut written = WrittenResources::default();
    collect_uav_writes(
        &rig.dt.tables,
        dev_handle,
        &mut DescriptorTableCache::new(&rig.dt.tables, dev_handle),
        &PooledRawUmaBindings::default(),
        RootBindingView {
            pipeline_digest: digest,
            variant: &variant,
            root_views: &[],
            root_tables: &root_tables,
            root_signature: None,
            pso_root_layout: Some(&layout),
            bound_resource_heap: None,
        },
        false,
        &mut written,
    );
    let translated = written.into_translated(Vec::new(), 0, false);
    assert_eq!(translated.definite_written_images, vec![stored_image]);
    assert_eq!(translated.written_images, vec![stored_image]);
}

#[test]
fn raw_heap_slots_track_storage_capable_resources_including_late_depth_use() {
    let mut rig = TrackingRig::new();
    let (plain, _) = rig.texture(R16_UNORM, 0, 1);
    let (unordered, _) = rig.texture(R16_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 2);
    let (typeless, _) = rig.texture(R16_TYPELESS, 0, 3);
    rig.set_raw_slot(0, plain);
    rig.set_raw_slot(1, unordered);
    rig.set_raw_slot(2, typeless);
    assert_eq!(rig.storage_slots(), vec![(1, unordered)]);

    mark_resource_attachment_usage(&mut rig.dt.tables, typeless, true);
    mark_resource_attachment_usage(&mut rig.dt.tables, plain, false);
    assert_eq!(rig.storage_slots(), vec![(1, unordered), (2, typeless)]);
}

#[test]
fn tsharp_address_shared_by_placed_resources_picks_the_image_it_describes() {
    let described = tex2d_desc(64, 32, R16_UNORM, 0);
    let mut rig = TrackingRig::new();
    let image = rig.place(&described);
    let buffer = D3D12ResourceDesc {
        dimension: 1,
        width: 65_536,
        height: 1,
        format: 0,
        layout: 1,
        ..described
    };
    let other_shapes = [
        buffer,
        D3D12ResourceDesc {
            width: 128,
            ..described
        },
        D3D12ResourceDesc {
            mip_levels: 4,
            ..described
        },
    ];
    for desc in &other_shapes {
        assert_ne!(rig.place(desc), image);
        assert_eq!(rig.resolve_tsharp(), Some(image));
    }
    let newer = rig.place(&described);
    assert_eq!(rig.resolve_tsharp(), Some(newer));

    let mut buffer_only = TrackingRig::new();
    assert_ne!(buffer_only.place(&buffer), 0);
    assert_eq!(buffer_only.resolve_tsharp(), None);
}

#[test]
fn tsharp_on_a_depth_address_keeps_resolving_to_the_depth_owner_after_companion_creation() {
    let mut rig = TrackingRig::new();
    let depth = rig.place(&tex2d_desc(64, 32, D16_UNORM_S8, 0));
    let companion = ensure_storage_companion(&rig.dt.services, &mut rig.dt.tables, depth);
    assert!(companion.is_some_and(|handle| handle != depth));
    assert_eq!(rig.resolve_tsharp(), Some(depth));
}

#[test]
fn image_access_survives_the_tagged_guest_encoding() {
    let view = crate::srv_decode::decode_image_uav_view(
        &crate::srv_decode::D3D12UnorderedAccessViewDescRaw {
            format: R16_UNORM,
            ..crate::srv_decode::D3D12UnorderedAccessViewDescRaw::default()
        },
    );
    assert_eq!(view.format, PixelFormat::R16Unorm);
    for access in [
        ImageDescriptorAccess::Srv,
        ImageDescriptorAccess::Uav,
        ImageDescriptorAccess::RawTSharp,
    ] {
        for view in [None, Some(view)] {
            let desc = CbvSrvUavDescriptor::Image {
                resource_handle: 42,
                access,
                view,
            };
            assert_eq!(
                decode_raw_descriptor_bytes_with_va(
                    encode_tagged_descriptor_bytes(Some(desc)),
                    |_| None
                ),
                Some(DescriptorSlotState::Valid(desc))
            );
        }
    }
}
