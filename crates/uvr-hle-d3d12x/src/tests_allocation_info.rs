// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::clear_com_vtables;
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, RuntimeError, SurfaceDesc, SurfaceLayout, SurfaceLayoutCalculator,
    SurfaceLayoutCalculatorConsumer, SurfaceLayoutCalculatorConsumerSlot, SwizzleMode,
};

use crate::abi::{
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT, D3D12ResourceAllocationInfo, D3D12ResourceDesc,
    D3D12ResourceDesc1, DxgiSampleDesc,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::resource_alloc::compute_resource_allocation_info;
use crate::tests::{create_device_with_iid, ptr_u64};
use crate::{D3D12XModule, register};

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;

struct RecordingSurfaceCalculator {
    calls: Mutex<Vec<SurfaceDesc>>,
    fail_all: bool,
}

impl RecordingSurfaceCalculator {
    fn new(fail_all: bool) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            fail_all,
        }
    }

    fn recorded_calls(&self) -> Vec<SurfaceDesc> {
        match self.calls.lock() {
            Ok(guard) => guard.clone(),
            Err(err) => panic!("recording calculator lock poisoned: {err}"),
        }
    }
}

fn tile_extent_2d(swizzle: SwizzleMode, bpe: u32) -> (u32, u32, u64) {
    match (swizzle, bpe) {
        (SwizzleMode::Standard4K, 8) => (32, 16, 4_096),
        (SwizzleMode::Standard4K, 16) => (16, 16, 4_096),
        (SwizzleMode::Standard4K, _) => (32, 32, 4_096),
        (_, 8) => (128, 64, 65_536),
        (_, 16) => (64, 64, 65_536),
        (_, _) => (128, 128, 65_536),
    }
}

impl SurfaceLayoutCalculator for RecordingSurfaceCalculator {
    fn compute_layout(&self, desc: &SurfaceDesc) -> Result<SurfaceLayout, RuntimeError> {
        if let Ok(mut guard) = self.calls.lock() {
            guard.push(*desc);
        }
        if self.fail_all {
            return Err(RuntimeError::InvalidSurface {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            });
        }
        if desc.swizzle == SwizzleMode::Linear {
            let elem_w = desc.width.div_ceil(desc.block_width);
            let elem_h = desc.height.div_ceil(desc.block_height);
            let row_pitch =
                (u64::from(elem_w) * u64::from(desc.bytes_per_element)).next_multiple_of(256);
            let slice_pitch = row_pitch * u64::from(elem_h);
            let total_bytes = slice_pitch * u64::from(desc.depth) * u64::from(desc.array_layers);
            return Ok(SurfaceLayout {
                total_bytes: total_bytes.next_multiple_of(256),
                alignment: 256,
                row_pitch,
                slice_pitch,
            });
        }
        let (tile_w, tile_h, tile_bytes) = tile_extent_2d(desc.swizzle, desc.bytes_per_element);
        let mut slice_bytes = 0u64;
        let mut in_tail = false;
        for mip in 0..desc.mip_levels {
            let w = (desc.width >> mip).max(1).div_ceil(desc.block_width);
            let h = (desc.height >> mip).max(1).div_ceil(desc.block_height);
            if in_tail || (w <= tile_w / 2 && h <= tile_h) {
                in_tail = true;
            } else {
                let tiles_x = u64::from(w.div_ceil(tile_w));
                let tiles_y = u64::from(h.div_ceil(tile_h));
                slice_bytes += tiles_x * tiles_y * tile_bytes;
            }
        }
        if in_tail {
            slice_bytes += tile_bytes;
        }
        let total_bytes = slice_bytes * u64::from(desc.array_layers);
        Ok(SurfaceLayout {
            total_bytes,
            alignment: tile_bytes,
            row_pitch: u64::from(tile_w) * u64::from(desc.bytes_per_element),
            slice_pitch: slice_bytes,
        })
    }

    fn detile_subresource(
        &self,
        desc: &SurfaceDesc,
        subresource: u32,
        tiled_src: &[u8],
        linear_dst: &mut [u8],
        linear_row_pitch: u64,
        linear_slice_pitch: u64,
    ) -> Result<(), RuntimeError> {
        let total_subresources = desc
            .mip_levels
            .max(1)
            .saturating_mul(desc.array_layers.max(1));
        if self.fail_all
            || subresource >= total_subresources
            || linear_row_pitch == 0
            || linear_slice_pitch < linear_row_pitch
            || tiled_src.len() < linear_dst.len()
        {
            return Err(RuntimeError::InvalidSurface {
                width: desc.width,
                height: desc.height,
                depth: desc.depth,
            });
        }
        linear_dst.copy_from_slice(&tiled_src[..linear_dst.len()]);
        Ok(())
    }
}

fn tex2d_desc(
    width: u64,
    height: u32,
    array_size: u16,
    mip_levels: u16,
    format: u32,
    alignment: u64,
) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment,
        width,
        height,
        depth_or_array_size: array_size,
        mip_levels,
        format,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0,
        ..D3D12ResourceDesc::default()
    }
}

fn invoke_alloc_info(
    module: &D3D12XModule,
    dev_iface: u32,
    dev_handle: u64,
    descs: &[D3D12ResourceDesc],
) -> D3D12ResourceAllocationInfo {
    let mut info = D3D12ResourceAllocationInfo::default();
    let ret_ptr = ptr_u64(&raw mut info);
    let count = u64::try_from(descs.len()).unwrap_or(0);
    let outcome = module.invoke_com(
        dev_iface,
        dev_handle,
        25,
        &[ret_ptr, 0, count, ptr_u64(descs.as_ptr())],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, ret_ptr);
    info
}

#[test]
fn get_resource_allocation_info_uses_attached_surface_layout_calculator() {
    clear_com_vtables();
    let mut store = LayerStore::new();
    register(&mut store);
    assert_eq!(
        store
            .all::<SurfaceLayoutCalculatorConsumerSlot>()
            .map(|v| v.len()),
        Ok(1)
    );

    let calc = Arc::new(RecordingSurfaceCalculator::new(false));
    let module = D3D12XModule::new();
    module.attach_surface_layout_calculator(Arc::clone(&calc) as Arc<dyn SurfaceLayoutCalculator>);
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let small_bc1 = tex2d_desc(
        16,
        16,
        4,
        0,
        DXGI_FORMAT_BC1_UNORM,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
    );
    let small_info = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[small_bc1]);
    assert_eq!(
        small_info.alignment,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT
    );
    assert_eq!(small_info.size_in_bytes, 16_384);

    let large_bc7_1mip = tex2d_desc(
        512,
        512,
        1,
        1,
        DXGI_FORMAT_BC7_UNORM,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
    );
    let large_1mip_info = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[large_bc7_1mip]);
    assert_eq!(
        large_1mip_info.alignment,
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
    );
    assert_eq!(large_1mip_info.size_in_bytes, 262_144);

    let large_bc7_full = tex2d_desc(
        512,
        512,
        1,
        0,
        DXGI_FORMAT_BC7_UNORM,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
    );
    let large_full_info = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[large_bc7_full]);
    assert_eq!(
        large_full_info.alignment,
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
    );
    assert_eq!(large_full_info.size_in_bytes, 393_216);

    let mut info1_total = D3D12ResourceAllocationInfo::default();
    let mut entries = [[0u64; 3]; 2];
    let descs_1 = [
        D3D12ResourceDesc1::from_desc(small_bc1),
        D3D12ResourceDesc1::from_desc(large_bc7_1mip),
    ];
    let ret1_ptr = ptr_u64(&raw mut info1_total);
    let out1 = module.invoke_com(
        dev.iface_id,
        dev.handle,
        68,
        &[
            ret1_ptr,
            0,
            2,
            ptr_u64(descs_1.as_ptr()),
            ptr_u64(entries.as_mut_ptr()),
        ],
    );
    assert_eq!(out1.return_value, ret1_ptr);
    assert_eq!(entries[0], [0, 4_096, 16_384]);
    assert_eq!(entries[1], [65_536, 65_536, 262_144]);
    assert_eq!(info1_total.alignment, 65_536);
    assert_eq!(info1_total.size_in_bytes, 65_536 + 262_144);

    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn get_resource_allocation_info_handles_rt_1d_3d_and_buffers() {
    clear_com_vtables();
    let calc = Arc::new(RecordingSurfaceCalculator::new(false));
    let module = D3D12XModule::new();
    module.attach_surface_layout_calculator(Arc::clone(&calc) as Arc<dyn SurfaceLayoutCalculator>);
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let mut rt_tiny = tex2d_desc(
        16,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
    );
    rt_tiny.flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    let rt_info = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[rt_tiny]);
    assert_eq!(
        rt_info.alignment,
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
    );
    assert_eq!(rt_info.size_in_bytes, 65_536);

    let tex1d_small = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        ..tex2d_desc(
            512,
            4,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
        )
    };
    let tex1d_small_info = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[tex1d_small]);
    assert_eq!(
        tex1d_small_info.alignment,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT
    );
    assert_eq!(tex1d_small_info.size_in_bytes, 65_536);

    let tex1d_linear = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        ..tex2d_desc(128, 4, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 131_072)
    };
    let tex1d_linear_info = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[tex1d_linear]);
    assert_eq!(tex1d_linear_info.alignment, 131_072);
    assert_eq!(tex1d_linear_info.size_in_bytes, 131_072);

    let vol_depth_one = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        ..tex2d_desc(16, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 0)
    };
    let vol_info = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[vol_depth_one]);
    assert_eq!(
        vol_info.alignment,
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
    );

    let buf = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        layout: 1,
        ..tex2d_desc(512, 1, 1, 1, 0, 0)
    };
    let calls_before_buf = calc.recorded_calls().len();
    let buf_info = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[buf]);
    assert_eq!(
        buf_info.alignment,
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
    );
    assert_eq!(
        buf_info.size_in_bytes,
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
    );
    let recorded = calc.recorded_calls();
    assert_eq!(recorded.len(), calls_before_buf);
    assert!(
        recorded
            .iter()
            .any(|d| d.swizzle == SwizzleMode::Linear && d.width == 128 && d.height == 1)
    );
    assert!(
        recorded
            .iter()
            .any(|d| d.is_3d && d.depth == 1 && d.array_layers == 1)
    );

    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn get_resource_allocation_info_falls_back_when_calculator_returns_error() {
    clear_com_vtables();
    let calc = Arc::new(RecordingSurfaceCalculator::new(true));
    let module = D3D12XModule::new();
    module.attach_surface_layout_calculator(calc);
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let desc = tex2d_desc(128, 64, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
    let got = invoke_alloc_info(&module, dev.iface_id, dev.handle, &[desc]);
    assert_eq!(Some(got), compute_resource_allocation_info(&desc));

    let wide_thin = tex2d_desc(
        4096,
        4,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
    );
    assert_eq!(
        compute_resource_allocation_info(&wide_thin).map(|a| a.alignment),
        Some(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)
    );

    let small_1d = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        ..tex2d_desc(
            512,
            1,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
        )
    };
    assert_eq!(
        compute_resource_allocation_info(&small_1d).map(|a| a.alignment),
        Some(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT)
    );

    module.release_com(dev.iface_id, dev.handle);
}
