// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    FillBufferOp, GraphicsBackendConsumer, ImageUsageFlags, PipelineResolverFactoryConsumer,
    PixelFormat, PresentSurfaceProviderConsumer, RecordedGpuOp, ScissorOp,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use super::{align_buffer_fill_range, uav_float_to_clear_color, uav_uint_to_clear_color};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12CommandQueueDesc, D3D12DescriptorHeapDesc, D3D12Rect, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::queue_flush::snapshot_source_flushes;
use crate::state::{CbvSrvUavDescriptor, RecordedCmdOp};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct ClearUavFixture {
    module: D3D12XModule,
    mock_state: Arc<Mutex<MockGpuState>>,
    dev: CreatedComObject,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    uav_cpu: u64,
    uav_gpu: u64,
    owned: Vec<CreatedComObject>,
}

impl ClearUavFixture {
    fn new() -> Self {
        clear_com_vtables();
        let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: Arc::clone(&mock_state),
        }));
        module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
        module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));

        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
        let heap_desc = D3D12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: 1,
            node_mask: 1,
        };
        let mut out = 0u64;
        let heap = create_com_obj(
            &module,
            dev,
            14,
            &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
        );
        let cpu_handle = module
            .invoke_com(heap.iface_id, heap.handle, 9, &[])
            .return_value;
        let gpu_handle = module
            .invoke_com(heap.iface_id, heap.handle, 10, &[])
            .return_value;

        let q_desc = D3D12CommandQueueDesc::default();
        let queue = create_com_obj(
            &module,
            dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
        );
        let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
        let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
        let cmd = create_com_obj(
            &module,
            dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_proxy),
                0,
                0,
                ptr_u64(&raw mut out),
            ],
        );
        Self {
            module,
            mock_state,
            dev,
            queue,
            cmd,
            uav_cpu: cpu_handle,
            uav_gpu: gpu_handle,
            owned: vec![heap, alloc],
        }
    }

    fn execute(&self) {
        ok_slot(&self.module, self.cmd, 9, &[]);
        let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, self.cmd.handle);
        let list = [ptr_u64(&raw const cmd_proxy)];
        ok_slot(&self.module, self.queue, 10, &[1, ptr_u64(list.as_ptr())]);
    }
}

impl Drop for ClearUavFixture {
    fn drop(&mut self) {
        for obj in self.owned.drain(..) {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.release_com(self.cmd.iface_id, self.cmd.handle);
        self.module
            .release_com(self.queue.iface_id, self.queue.handle);
        self.module.release_com(self.dev.iface_id, self.dev.handle);
    }
}

fn buffer_uav_desc(size: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..D3D12ResourceDesc::default()
    }
}

fn record_uav_uint(
    fix: &ClearUavFixture,
    cpu_handle: u64,
    res_handle: u64,
    values: &[u32; 4],
    rect: Option<&D3D12Rect>,
) -> u64 {
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, res_handle);
    let (num_rects, rects_ptr) = rect.map_or((0, 0), |r| (1, ptr_u64(r)));
    fix.module
        .invoke_com(
            fix.cmd.iface_id,
            fix.cmd.handle,
            53,
            &[
                fix.uav_gpu,
                cpu_handle,
                ptr_u64(&raw const proxy),
                ptr_u64(values.as_ptr()),
                num_rects,
                rects_ptr,
            ],
        )
        .return_value
}

fn record_uav_float(
    fix: &ClearUavFixture,
    cpu_handle: u64,
    res_handle: u64,
    values: &[f32; 4],
    rect: Option<&D3D12Rect>,
) -> u64 {
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, res_handle);
    let (num_rects, rects_ptr) = rect.map_or((0, 0), |r| (1, ptr_u64(r)));
    fix.module
        .invoke_com(
            fix.cmd.iface_id,
            fix.cmd.handle,
            54,
            &[
                fix.uav_gpu,
                cpu_handle,
                ptr_u64(&raw const proxy),
                ptr_u64(values.as_ptr()),
                num_rects,
                rects_ptr,
            ],
        )
        .return_value
}

fn recorded_ops(fix: &ClearUavFixture) -> Vec<RecordedCmdOp> {
    let Ok(tables) = fix.module.inner.lock_tables() else {
        panic!("lock tables");
    };
    tables
        .command_lists
        .get(&fix.cmd.handle)
        .map(|c| c.recorded_ops.clone())
        .unwrap_or_default()
}

fn assert_fill_flush_is_baseline_only(fix: &ClearUavFixture, res_handle: u64) {
    let Ok(tables) = fix.module.inner.lock_tables() else {
        panic!("lock tables");
    };
    let mut cache = DescriptorTableCache::new(&tables, fix.dev.handle);
    let fill_only = [RecordedCmdOp::FillBuffer {
        resource: res_handle,
        offset: 16,
        size: 64,
        value: 0xDEAD_BEEF,
    }];
    let Ok(snap) = snapshot_source_flushes(&tables, fix.dev.handle, &fill_only, false, &mut cache)
    else {
        panic!("snapshot source flushes");
    };
    assert_eq!(snap.candidates.len(), 1);
    assert_eq!(snap.candidates[0].runs.len(), 1);
    assert!(!snap.candidates[0].runs[0].upload);
}

#[test]
fn aligns_buffer_fill_range_without_escaping_bounds() {
    assert_eq!(align_buffer_fill_range(0, 0, 64), Some((0, 64)));
    assert_eq!(align_buffer_fill_range(16, 32, 64), Some((16, 32)));
    assert_eq!(align_buffer_fill_range(16, 35, 64), Some((16, 32)));
    assert_eq!(align_buffer_fill_range(1, 10, 64), Some((4, 4)));
    assert_eq!(align_buffer_fill_range(50, 100, 64), Some((52, 12)));
    assert_eq!(align_buffer_fill_range(0, 3, 64), None);
    assert_eq!(align_buffer_fill_range(64, 16, 64), None);
}

#[test]
fn converts_uav_uint_and_float_values_for_unorm_f16_and_integer_formats() {
    let unorm = uav_uint_to_clear_color(PixelFormat::Rgba8Unorm, [0, 255, 0x101, 512]);
    assert_eq!(unorm, [0.0, 1.0, 1.0 / 255.0, 0.0]);

    let half = uav_uint_to_clear_color(PixelFormat::Rgba16Float, [0x3C00, 0xBC00, 0x3800, 0x0000]);
    assert_eq!(half, [1.0, -1.0, 0.5, 0.0]);

    let raw = [0xFFFF_FFFFu32, 0x1234_5678, 0, 7];
    let uint_bits = uav_uint_to_clear_color(PixelFormat::Rgba32Uint, raw);
    assert_eq!(uint_bits.map(f32::to_bits), raw);

    let flt_to_uint =
        uav_float_to_clear_color(PixelFormat::Rgba32Uint, [-5.0, 42.9, 0.0, f32::NAN]);
    assert_eq!(flt_to_uint.map(f32::to_bits), [0, 42, 0, 0]);
    let signed_from_float =
        uav_float_to_clear_color(PixelFormat::Rgba32Sint, [-5.9, 12.1, 0.0, f32::NAN]);
    assert_eq!(
        signed_from_float.map(|f| f.to_bits().cast_signed()),
        [-5, 12, 0, 0]
    );
}

#[test]
fn clears_buffer_uav_uint_and_float_with_tracked_and_fallback_ranges() {
    let mut fix = ClearUavFixture::new();
    let buf = committed_resource(
        &fix.module,
        fix.dev,
        D3D12_HEAP_TYPE_UPLOAD,
        &buffer_uav_desc(128),
    );
    {
        let Ok(mut tables) = fix.module.inner.lock_tables() else {
            panic!("lock tables");
        };
        if let Some(dev) = tables.devices.get_mut(&fix.dev.handle) {
            dev.cbv_srv_uav_views.extend([(
                fix.uav_cpu,
                CbvSrvUavDescriptor::Buffer {
                    resource_handle: buf.handle,
                    offset: 16,
                    size: 67,
                    is_uav: true,
                    stride: 0,
                },
            )]);
        }
    }

    assert_eq!(
        record_uav_uint(&fix, fix.uav_cpu, buf.handle, &[0xDEAD_BEEF, 1, 2, 3], None),
        HRESULT_S_OK
    );
    assert_eq!(
        record_uav_float(
            &fix,
            fix.uav_cpu + 64,
            buf.handle,
            &[0.5, 0.25, 0.75, 1.0],
            None,
        ),
        HRESULT_S_OK
    );
    assert_eq!(
        recorded_ops(&fix),
        vec![
            RecordedCmdOp::FillBuffer {
                resource: buf.handle,
                offset: 16,
                size: 64,
                value: 0xDEAD_BEEF,
            },
            RecordedCmdOp::FillBuffer {
                resource: buf.handle,
                offset: 0,
                size: 128,
                value: 0.5f32.to_bits(),
            },
        ]
    );

    let mut mapped_ptr = 0u64;
    ok_slot(&fix.module, buf, 8, &[0, 0, ptr_u64(&raw mut mapped_ptr)]);
    fix.execute();
    assert_fill_flush_is_baseline_only(&fix, buf.handle);

    let Ok(guard) = fix.mock_state.lock() else {
        panic!("lock mock state");
    };
    let fills: Vec<FillBufferOp> = guard
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::FillBuffer(fill) => Some(*fill),
            _ => None,
        })
        .collect();
    assert_eq!(fills.len(), 2);
    assert_eq!(
        (fills[0].offset, fills[0].size, fills[0].value),
        (16, 64, 0xDEAD_BEEF)
    );
    assert_eq!(
        (fills[1].offset, fills[1].size, fills[1].value),
        (0, 128, 0.5f32.to_bits())
    );
    drop(guard);
    fix.owned.push(buf);
}

#[test]
fn rejects_invalid_clear_uav_arguments() {
    let mut fix = ClearUavFixture::new();
    let tex = committed_resource(
        &fix.module,
        fix.dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 42, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    let proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    let null_values_args = [fix.uav_gpu, fix.uav_cpu, ptr_u64(&raw const proxy), 0, 0, 0];
    assert_eq!(
        fix.module
            .invoke_com(fix.cmd.iface_id, fix.cmd.handle, 53, &null_values_args)
            .return_value,
        HRESULT_E_INVALIDARG
    );
    let null_rects_args = [
        fix.uav_gpu,
        fix.uav_cpu,
        ptr_u64(&raw const proxy),
        ptr_u64([0.0f32; 4].as_ptr()),
        1,
        0,
    ];
    assert_eq!(
        fix.module
            .invoke_com(fix.cmd.iface_id, fix.cmd.handle, 54, &null_rects_args)
            .return_value,
        HRESULT_E_INVALIDARG
    );
    fix.owned.push(tex);
}

#[test]
fn clears_image_uav_uint_and_float_with_rects() {
    let mut fix = ClearUavFixture::new();
    let uint_image = committed_resource(
        &fix.module,
        fix.dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 42, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    let float_image = committed_resource(
        &fix.module,
        fix.dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    let uint_vals = [0xFFFF_FFFFu32, 0, 0, 0];
    let float_vals = [0.2f32, 0.4, 0.6, 1.0];
    let rect = D3D12Rect {
        left: 4,
        top: 8,
        right: 20,
        bottom: 24,
    };
    let degenerate = D3D12Rect {
        left: 10,
        top: 10,
        right: 10,
        bottom: 20,
    };
    assert_eq!(
        record_uav_uint(&fix, fix.uav_cpu, uint_image.handle, &uint_vals, None),
        HRESULT_S_OK
    );
    assert_eq!(
        record_uav_float(
            &fix,
            fix.uav_cpu,
            float_image.handle,
            &float_vals,
            Some(&rect)
        ),
        HRESULT_S_OK
    );
    assert_eq!(
        record_uav_float(
            &fix,
            fix.uav_cpu,
            float_image.handle,
            &float_vals,
            Some(&degenerate),
        ),
        HRESULT_S_OK
    );
    fix.execute();

    let Ok(guard) = fix.mock_state.lock() else {
        panic!("lock mock state");
    };
    assert_eq!(guard.submitted_ops.len(), 2);
    match &guard.submitted_ops[0] {
        RecordedGpuOp::ClearColorImage(c) => {
            assert_eq!(c.view_format, PixelFormat::R32Uint);
            assert_eq!(c.color.map(f32::to_bits), uint_vals);
            assert_eq!(c.rects, [] as [ScissorOp; 0]);
        }
        other => panic!("expected uint ClearColorImage, got {other:?}"),
    }
    match &guard.submitted_ops[1] {
        RecordedGpuOp::ClearColorImage(c) => {
            assert_eq!(c.view_format, PixelFormat::Rgba8Unorm);
            assert_eq!(c.color, float_vals);
            assert_eq!(
                c.rects,
                vec![ScissorOp {
                    x: 4,
                    y: 8,
                    width: 16,
                    height: 16,
                }]
            );
        }
        other => panic!("expected float ClearColorImage, got {other:?}"),
    }
    assert!(
        guard
            .created_image_formats
            .iter()
            .zip(&guard.created_image_usages)
            .any(|((_, fmt), (_, u))| *fmt == PixelFormat::Rgba8Unorm
                && u.contains(ImageUsageFlags::COLOR_ATTACHMENT))
    );
    drop(guard);

    fix.owned.push(uint_image);
    fix.owned.push(float_image);
}
