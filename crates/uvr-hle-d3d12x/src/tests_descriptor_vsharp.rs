// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorBindingWrite, DescriptorResourceRef, DrawVariantKey,
    FrameOptimizationReport, FramePaceSample, GfxError, GraphicsBackendConsumer, GraphicsDevice,
    InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineResolverFactory, PipelineResolverFactoryConsumer,
    PipelineStateDescriptor, PipelineTier, PresentSurfaceProviderConsumer, RecordedGpuOp,
    ResolvedPipeline, StageBytecodeRef,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use super::{buf, create_exec_objects, heap, setup_mock, tex};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12DescriptorHeapDesc, descriptor_increment_size,
};
use crate::descriptor_mem::{
    DescriptorSlotState, ResolvedVaTarget, decode_raw_descriptor_bytes_with_va,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::state::CbvSrvUavDescriptor;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_device_with_iid, make_proxy, ptr_u64};

const LIVE_CTX: ComInvokeContext = ComInvokeContext {
    has_host_allocator: true,
    host_alloc_result: None,
    com_alloc_result: None,
    guest_callback_result: None,
};

fn encode_words(words: [u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (idx, word) in words.into_iter().enumerate() {
        out[idx * 4..(idx + 1) * 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn encode_vsharp(gpu_va: u64, stride: u32, num_records: u32, word3: u32) -> [u8; 32] {
    let lo = u32::try_from(gpu_va & 0xFFFF_FFFF).unwrap_or(0);
    let hi = u32::try_from((gpu_va >> 32) & 0xFFFF).unwrap_or(0);
    let word1 = hi | ((stride & 0x3FFF) << 16);
    encode_words([lo, word1, num_records, word3, 0, 0, 0, 0])
}

fn vertex_like_bytes() -> [u8; 32] {
    encode_words([
        0x3F80_0000,
        0x4000_0000,
        0x4040_0000,
        0x3F00_0000,
        0xBF80_0000,
        0x4120_0000,
        0x0000_0000,
        0x3F80_0000,
    ])
}

fn new_guest_buf(len: usize) -> GuestBuffer {
    match GuestBuffer::new_zeroed(len) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer allocation failed: {err}"),
    }
}

fn ok_live(m: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    let outcome = m.invoke_com_with_context(obj.iface_id, obj.handle, slot, args, LIVE_CTX);
    let ComInvokeOutcome::Completed(done) = outcome else {
        panic!("expected completed outcome for live slot {slot}");
    };
    assert_eq!(done.return_value, HRESULT_S_OK);
}

fn create_live_sv_heap(
    m: &D3D12XModule,
    dev: CreatedComObject,
    num_descriptors: u32,
    backing: &GuestBuffer,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out = 0u64;
    let args = [ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)];
    let created = m.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(backing.addr()),
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(done) = created else {
        panic!("expected completed descriptor heap creation");
    };
    assert_eq!(done.return_value, HRESULT_S_OK);
    let Some(obj) = done.created_object else {
        panic!("missing descriptor heap COM object");
    };
    let host_h = m.invoke_com(obj.iface_id, obj.handle, 9, &[]).return_value;
    let shader_h = m.invoke_com(obj.iface_id, obj.handle, 10, &[]).return_value;
    (obj, host_h, shader_h)
}

struct FixedSlotResolver(u32);

impl PipelineResolver for FixedSlotResolver {
    fn resolve_graphics(
        &self,
        _: &PipelineStateDescriptor,
        _: &DrawVariantKey,
        _: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn resolve_compute(
        &self,
        _: &PipelineStateDescriptor,
        _: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn on_frame_boundary(&self, _: FramePaceSample) -> Result<FrameOptimizationReport, GfxError> {
        Ok(FrameOptimizationReport::default())
    }
    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        Ok(())
    }
    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }
    fn pipeline_descriptor_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        Some(self.0)
    }
    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }
    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        None
    }
    fn pipeline_uses_sampler_heap(&self, _: PipelineHandle) -> bool {
        false
    }
    fn pipeline_uses_global_va_table(&self, _: PipelineHandle) -> bool {
        false
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

struct FixedSlotResolverFactory(u32);

impl PipelineResolverFactory for FixedSlotResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(FixedSlotResolver(self.0)))
    }
}

#[test]
fn decode_gfx10_vsharp_with_stride_zero_stride_and_vertex_rejection() {
    let va = 0x0000_1234_5678_9000u64;
    let raw_strided = encode_vsharp(va, 16, 30, 0x0002_403C);

    let mapped = decode_raw_descriptor_bytes_with_va(raw_strided, |addr| {
        assert_eq!(addr, va);
        Some(ResolvedVaTarget {
            resource_handle: 77,
            offset: 128,
            byte_size: 4096,
            is_image: false,
            is_uav: false,
        })
    });
    assert_eq!(
        mapped,
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: 77,
            offset: 128,
            size: 480,
            is_uav: false,
        }))
    );

    let unmapped = decode_raw_descriptor_bytes_with_va(raw_strided, |_| None);
    assert_eq!(
        unmapped,
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: va,
                size: 480,
            }
        ))
    );

    let raw_unstrided = encode_vsharp(va, 0, 1024, 0x0002_403C);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(raw_unstrided, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: va,
                size: 1024,
            }
        ))
    );

    assert_eq!(
        decode_raw_descriptor_bytes_with_va([0u8; 32], |_| None),
        Some(DescriptorSlotState::Zeroed)
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(vertex_like_bytes(), |_| None),
        None
    );

    let bad_type = encode_vsharp(va, 16, 30, 0xC002_403C);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(bad_type, |_| None),
        None
    );
    let low_va = encode_vsharp(0x4000, 16, 30, 0x0002_403C);
    assert_eq!(decode_raw_descriptor_bytes_with_va(low_va, |_| None), None);
    let zero_records = encode_vsharp(va, 16, 0, 0x0002_403C);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(zero_records, |_| None),
        None
    );
}

#[test]
fn mixed_table_bounded_scan_skips_zeroed_and_non_descriptor_slots_while_unbounded_stops() {
    let (m, _mock, dev) = setup_mock();
    let srv_tex = tex(&m, dev, 32, 0);
    let mapped_buf = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 4096, 0);
    let mapped_va = m
        .invoke_com(mapped_buf.iface_id, mapped_buf.handle, 11, &[])
        .return_value;

    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let inc_usize = usize::try_from(inc).unwrap_or(32);
    let ring_mem = new_guest_buf(6 * inc_usize);
    let (ring_heap, ring_host, ring_gpu) = create_live_sv_heap(&m, dev, 6, &ring_mem);

    let srv_p = make_proxy(ComInterfaceId::D3D12Resource, srv_tex.handle);
    ok_live(
        &m,
        dev,
        18,
        &[ptr_u64(&raw const srv_p), 0, ring_host + inc],
    );
    let vsharp_mapped = encode_vsharp(mapped_va + 64, 16, 30, 0x0002_403C);
    assert!(ring_mem.write_at(2 * inc_usize, &vsharp_mapped));
    assert!(ring_mem.write_at(3 * inc_usize, &vertex_like_bytes()));
    let trailing_vsharp = encode_vsharp(mapped_va + 256, 0, 128, 0x0002_403C);
    assert!(ring_mem.write_at(4 * inc_usize, &trailing_vsharp));

    {
        let Ok(t) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let expected = vec![
            (
                1,
                CbvSrvUavDescriptor::Image {
                    resource_handle: srv_tex.handle,
                    is_uav: false,
                    view: None,
                },
            ),
            (
                2,
                CbvSrvUavDescriptor::Buffer {
                    resource_handle: mapped_buf.handle,
                    offset: 64,
                    size: 480,
                    is_uav: false,
                },
            ),
        ];
        let mut cache = DescriptorTableCache::new(&t, dev.handle);
        assert_eq!(
            cache.get_or_scan(&t, ring_gpu, true, Some(3)).as_ref(),
            expected.as_slice()
        );
        let mut expected_all = expected.clone();
        expected_all.push((
            4,
            CbvSrvUavDescriptor::Buffer {
                resource_handle: mapped_buf.handle,
                offset: 256,
                size: 128,
                is_uav: false,
            },
        ));
        assert_eq!(
            cache.get_or_scan(&t, ring_gpu, true, Some(6)).as_ref(),
            expected_all.as_slice()
        );
        assert_eq!(cache.get_or_scan(&t, ring_gpu, true, None).as_ref(), &[]);
    }

    let uma_va = 0x0000_7000_1234_0000u64;
    assert!(ring_mem.write_at(2 * inc_usize, &encode_vsharp(uma_va, 16, 30, 0x0002_403C)));
    {
        let Ok(t) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        assert_eq!(
            DescriptorTableCache::new(&t, dev.handle)
                .get_or_scan(&t, ring_gpu, true, Some(3))
                .as_ref(),
            &[
                (
                    1,
                    CbvSrvUavDescriptor::Image {
                        resource_handle: srv_tex.handle,
                        is_uav: false,
                        view: None,
                    },
                ),
                (
                    2,
                    CbvSrvUavDescriptor::RawUmaBuffer {
                        gpu_va: uma_va,
                        size: 480,
                    },
                ),
            ]
        );
    }

    for obj in [ring_heap, mapped_buf, srv_tex, dev] {
        m.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn draw_uses_pipeline_slot_limit_to_bind_mixed_zeroed_uvrd_and_vsharp_uma_table() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let m = D3D12XModule::new();
    m.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    m.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
    m.attach_pipeline_resolver_factory(Arc::new(FixedSlotResolverFactory(3)));
    let dev = create_device_with_iid(&m, IID_ID3D12DEVICE);

    let rt = tex(&m, dev, 64, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let srv_tex = tex(&m, dev, 32, 0);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let inc_usize = usize::try_from(inc).unwrap_or(32);
    let ring_mem = new_guest_buf(4 * inc_usize);
    let (ring_heap, ring_host, ring_gpu) = create_live_sv_heap(&m, dev, 4, &ring_mem);
    let uma_buf = new_guest_buf(480);
    let uma_payload: Vec<u8> = (0u16..480)
        .map(|i| u8::try_from(i % 251).unwrap_or(0))
        .collect();
    assert!(uma_buf.write_at(0, &uma_payload));

    let srv_p = make_proxy(ComInterfaceId::D3D12Resource, srv_tex.handle);
    ok_live(
        &m,
        dev,
        18,
        &[ptr_u64(&raw const srv_p), 0, ring_host + inc],
    );
    assert!(ring_mem.write_at(
        2 * inc_usize,
        &encode_vsharp(uma_buf.addr(), 16, 30, 0x0002_403C),
    ));
    assert!(ring_mem.write_at(3 * inc_usize, &vertex_like_bytes()));

    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);
    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, ring_gpu]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let srv_img = {
        let Ok(t) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(img) = t.resources.get(&srv_tex.handle).and_then(|r| r.gpu_image) else {
            panic!("missing srv_tex GPU image");
        };
        img
    };
    let (staging_buf, binds) = {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        assert_eq!(guard.uploads.len(), 1);
        assert_eq!(guard.uploads[0].2, uma_payload);
        let binds: Vec<BindDescriptorsOp> = guard
            .submitted_ops
            .iter()
            .filter_map(|op| match op {
                RecordedGpuOp::BindDescriptors(b) => Some(b.clone()),
                _ => None,
            })
            .collect();
        (guard.uploads[0].0, binds)
    };
    assert_eq!(binds.len(), 1);
    assert_eq!(
        binds[0].writes,
        vec![
            DescriptorBindingWrite {
                set: 1,
                binding: 1,
                resource: DescriptorResourceRef::Image {
                    image: srv_img,
                    view: None,
                },
            },
            DescriptorBindingWrite {
                set: 0,
                binding: 2,
                resource: DescriptorResourceRef::Buffer {
                    buffer: staging_buf,
                    offset: 0,
                    range: 480,
                },
            },
        ]
    );

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, ring_heap, rtv_heap, srv_tex, rt, dev,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
}
