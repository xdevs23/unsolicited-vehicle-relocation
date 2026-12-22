// SPDX-License-Identifier: MIT

#[path = "tests_dxgi_lifecycle.rs"]
mod lifecycle;

use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    DisplayHandle, GfxError, GraphicsBackendConsumer, PresentSurfaceProvider,
    PresentSurfaceProviderConsumer, PresentTarget, PresentationFailureKind, SurfaceExtent,
    SurfaceHandleOwner, WindowHandle,
};
use uvr_runtime_core::{
    ComDispatcher, CreatedComObject, DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent,
    MissingApiKind, ShaderCompileActivity, TelemetryConsumer, TelemetrySink,
};

use crate::D3D12XModule;
use crate::abi::D3D12Luid;
use crate::dxgi_abi::{
    DxgiAdapterDesc, DxgiAdapterDesc1, DxgiModeDesc, DxgiModeDescX, DxgiOutputDesc,
    IID_IDXGI_DEVICE,
};
use crate::error::{
    HRESULT_DXGI_ERROR_INVALID_CALL, HRESULT_DXGI_ERROR_MORE_DATA, HRESULT_DXGI_ERROR_NOT_FOUND,
    HRESULT_E_INVALIDARG, HRESULT_S_OK,
};
use crate::guids::{Guid, IID_ID3D12DEVICE};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::{create_com_obj, create_device_with_iid, ptr_u64};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RecordedMissing {
    pub(super) kind: MissingApiKind,
    pub(super) iid: Option<String>,
    pub(super) symbol: Option<String>,
}

pub(super) struct RecordingTelemetrySink {
    events: ConsistentCell<Vec<RecordedMissing>>,
}

impl RecordingTelemetrySink {
    pub(super) fn new() -> Self {
        Self {
            events: ConsistentCell::new(Vec::new()),
        }
    }

    pub(super) fn snapshot(&self) -> Vec<RecordedMissing> {
        (*self.events.read()).clone()
    }
}

impl TelemetrySink for RecordingTelemetrySink {
    fn metrics_enabled(&self) -> bool {
        true
    }

    fn record_dx_metric(&self, _kind: DxMetricKind, _count: u64) {}

    fn dx_trace_enabled(&self) -> bool {
        false
    }

    fn record_dx_trace(&self, _event: DxTraceEvent<'_>) {}

    fn record_io(&self, _kind: IoMetricKind, _ops: u64, _bytes: u64) {}

    fn record_io_file(&self, _path: &str, _bytes: u64) {}

    fn record_audio_playback(&self, _: uvr_runtime_core::AudioPlaybackTelemetry) {}
    fn record_missing_api(&self, event: MissingApiEvent<'_>) {
        self.events.modify(|current| {
            let mut next = current.clone();
            next.push(RecordedMissing {
                kind: event.kind,
                iid: event.iid.map(str::to_owned),
                symbol: event.symbol.map(str::to_owned),
            });
            (next, ())
        });
    }

    fn set_shader_compile_activity(&self, _token: u64, _activity: Option<ShaderCompileActivity>) {}
}

struct FixedExtentOwner {
    extent: SurfaceExtent,
}

impl SurfaceHandleOwner for FixedExtentOwner {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, GfxError> {
        Err(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedWindowHandle,
        })
    }

    fn window_handle(&self) -> Result<WindowHandle<'_>, GfxError> {
        Err(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedWindowHandle,
        })
    }

    fn current_extent(&self) -> Option<SurfaceExtent> {
        Some(self.extent)
    }
}

struct FixedExtentSurfaceProvider {
    extent: SurfaceExtent,
}

impl PresentSurfaceProvider for FixedExtentSurfaceProvider {
    fn create_present_target(&self) -> Result<(PresentTarget, Option<SurfaceExtent>), GfxError> {
        Ok((
            PresentTarget::Window(Arc::new(FixedExtentOwner {
                extent: self.extent,
            })),
            Some(self.extent),
        ))
    }
}

pub(super) fn create_live_module_and_device(
    width: u32,
    height: u32,
) -> (D3D12XModule, CreatedComObject) {
    let Ok(extent) = SurfaceExtent::new(width, height) else {
        panic!("invalid test surface extent {width}x{height}");
    };
    let module = D3D12XModule::new();
    let mock_gpu = MockGpuHandle::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend { state: mock_gpu }));
    module.attach_present_surface_provider(Arc::new(FixedExtentSurfaceProvider { extent }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    (module, dev)
}

pub(super) fn create_headless_device(module: &D3D12XModule) -> CreatedComObject {
    create_device_with_iid(module, IID_ID3D12DEVICE)
}

pub(super) fn hr_slot(
    module: &D3D12XModule,
    obj: CreatedComObject,
    slot: u16,
    args: &[u64],
) -> u64 {
    module
        .invoke_com(obj.iface_id, obj.handle, slot, args)
        .return_value
}

pub(super) fn open_dxgi_chain(
    module: &D3D12XModule,
    dev: CreatedComObject,
    device_iid: &Guid,
) -> (CreatedComObject, CreatedComObject, CreatedComObject) {
    let mut ppv = 0u64;
    let dxgi_dev = create_com_obj(
        module,
        dev,
        0,
        &[ptr_u64(device_iid), ptr_u64(&raw mut ppv)],
    );
    assert_eq!(dxgi_dev.iface_id, ComInterfaceId::DxgiDevice.as_u32());
    assert_eq!(dxgi_dev.out_arg_index, 1);

    let mut adapter_slot = 0u64;
    let adapter = create_com_obj(module, dxgi_dev, 7, &[ptr_u64(&raw mut adapter_slot)]);
    assert_eq!(adapter.iface_id, ComInterfaceId::DxgiAdapter.as_u32());
    assert_eq!(adapter.out_arg_index, 0);

    let mut output_slot = 0u64;
    let output = create_com_obj(module, adapter, 7, &[0, ptr_u64(&raw mut output_slot)]);
    assert_eq!(output.iface_id, ComInterfaceId::DxgiOutput.as_u32());
    assert_eq!(output.out_arg_index, 1);
    (dxgi_dev, adapter, output)
}

pub(super) const fn zeroed_mode_desc() -> DxgiModeDesc {
    DxgiModeDesc {
        width: 0,
        height: 0,
        refresh_rate_num: 0,
        refresh_rate_den: 0,
        format: 0,
        scanline_ordering: 0,
        scaling: 0,
    }
}

pub(super) const fn zeroed_mode_desc_x() -> DxgiModeDescX {
    DxgiModeDescX {
        width: 0,
        height: 0,
        refresh_rate_num: 0,
        refresh_rate_den: 0,
        format: 0,
        scanline_ordering: 0,
        scaling: 0,
        flags: 0,
    }
}

pub(super) const fn zeroed_adapter_desc() -> DxgiAdapterDesc {
    DxgiAdapterDesc {
        description: [0; 128],
        vendor_id: 0,
        device_id: 0,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: 0,
        dedicated_system_memory: 0,
        shared_system_memory: 0,
        adapter_luid: D3D12Luid {
            low_part: 0,
            high_part: 0,
        },
    }
}

pub(super) const fn zeroed_adapter_desc1() -> DxgiAdapterDesc1 {
    DxgiAdapterDesc1 {
        description: [0; 128],
        vendor_id: 0,
        device_id: 0,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: 0,
        dedicated_system_memory: 0,
        shared_system_memory: 0,
        adapter_luid: D3D12Luid {
            low_part: 0,
            high_part: 0,
        },
        flags: 0,
        pad: 0,
    }
}

pub(super) const fn zeroed_output_desc() -> DxgiOutputDesc {
    DxgiOutputDesc {
        device_name: [0; 32],
        desktop_left: 0,
        desktop_top: 0,
        desktop_right: 0,
        desktop_bottom: 0,
        attached_to_desktop: 0,
        rotation: 0,
        monitor: 0,
    }
}

fn assert_live_adapter_and_output_descs(
    module: &D3D12XModule,
    adapter: CreatedComObject,
    output: CreatedComObject,
    dev_luid: D3D12Luid,
) {
    let mut adesc = zeroed_adapter_desc();
    assert_eq!(
        hr_slot(module, adapter, 8, &[ptr_u64(&raw mut adesc)]),
        HRESULT_S_OK
    );
    assert_eq!(adesc.vendor_id, 0x1002);
    assert_eq!(adesc.device_id, 0x744C);
    assert_eq!(adesc.adapter_luid, dev_luid);
    let name_len = adesc
        .description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(adesc.description.len());
    assert_eq!(
        String::from_utf16(&adesc.description[..name_len]).ok(),
        Some(String::from("MockGPU"))
    );

    let mut adesc1 = DxgiAdapterDesc1 {
        flags: 7,
        pad: 7,
        ..zeroed_adapter_desc1()
    };
    assert_eq!(
        hr_slot(module, adapter, 10, &[ptr_u64(&raw mut adesc1)]),
        HRESULT_S_OK
    );
    assert_eq!(adesc1.adapter_luid, dev_luid);
    assert_eq!(adesc1.flags, 0);

    let mut odesc = DxgiOutputDesc {
        desktop_left: -1,
        desktop_top: -1,
        ..zeroed_output_desc()
    };
    assert_eq!(
        hr_slot(module, output, 7, &[ptr_u64(&raw mut odesc)]),
        HRESULT_S_OK
    );
    assert_eq!((odesc.desktop_left, odesc.desktop_top), (0, 0));
    assert_eq!((odesc.desktop_right, odesc.desktop_bottom), (2560, 1440));
    assert_eq!(odesc.attached_to_desktop, 1);
}

#[test]
fn d3d12_device_qi_dxgi_chain_derives_live_capabilities_and_modes_without_misses() {
    assert_eq!(
        IID_IDXGI_DEVICE.to_string(),
        "{54EC77FA-1377-44E6-8C32-88FD5F44C84C}"
    );
    let (module, dev) = create_live_module_and_device(2560, 1440);
    let sink = Arc::new(RecordingTelemetrySink::new());
    module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);

    let mut dev_luid = D3D12Luid::default();
    assert_eq!(
        hr_slot(&module, dev, 43, &[ptr_u64(&raw mut dev_luid)]),
        ptr_u64(&raw mut dev_luid)
    );
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

    assert!(module.handles_interface(ComInterfaceId::DxgiDevice.as_u32()));
    assert!(module.handles_interface(ComInterfaceId::DxgiAdapter.as_u32()));
    assert!(module.handles_interface(ComInterfaceId::DxgiOutput.as_u32()));
    assert_live_adapter_and_output_descs(&module, adapter, output, dev_luid);

    let mut missing_output_slot = 0xDEAD_BEEFu64;
    let missing_output = module.invoke_com(
        adapter.iface_id,
        adapter.handle,
        7,
        &[1, ptr_u64(&raw mut missing_output_slot)],
    );
    assert_eq!(missing_output.return_value, HRESULT_DXGI_ERROR_NOT_FOUND);
    assert!(missing_output.created_object.is_none());
    assert_eq!(missing_output_slot, 0);

    let mut mode_count = 0u32;
    assert_eq!(
        hr_slot(
            &module,
            output,
            21,
            &[0, 0, ptr_u64(&raw mut mode_count), 0]
        ),
        HRESULT_S_OK
    );
    assert_eq!(mode_count, 1);

    let mut modes_x = [DxgiModeDescX {
        flags: 0xFFFF,
        ..zeroed_mode_desc_x()
    }; 2];
    assert_eq!(
        hr_slot(
            &module,
            output,
            21,
            &[
                0,
                0,
                ptr_u64(&raw mut mode_count),
                ptr_u64(modes_x.as_mut_ptr()),
            ],
        ),
        HRESULT_S_OK
    );
    assert_eq!(mode_count, 1);
    assert_eq!(modes_x[0].width, 2560);
    assert_eq!(modes_x[0].height, 1440);
    assert_eq!(modes_x[0].refresh_rate_num, 0);
    assert_eq!(modes_x[0].refresh_rate_den, 1);
    assert_eq!(modes_x[0].format, 87);
    assert_eq!(modes_x[0].flags, 0);
    assert_eq!(sink.snapshot(), Vec::new());

    module.release_com(output.iface_id, output.handle);
    module.release_com(adapter.iface_id, adapter.handle);
    module.release_com(dxgi_dev.iface_id, dxgi_dev.handle);
    assert_eq!(hr_slot(&module, dev, 7, &[]), 1);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn dxgi_output_mode_list_variants_validate_capacity_formats_missing_arg_and_vblank() {
    let (module, dev) = create_live_module_and_device(1280, 720);
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

    let mut base_count = 1u32;
    let mut base_mode = zeroed_mode_desc();
    assert_eq!(
        hr_slot(
            &module,
            output,
            8,
            &[
                28,
                0,
                ptr_u64(&raw mut base_count),
                ptr_u64(&raw mut base_mode),
            ],
        ),
        HRESULT_S_OK
    );
    assert_eq!(base_count, 1);
    assert_eq!(base_mode.width, 1280);
    assert_eq!(base_mode.height, 720);
    assert_eq!(base_mode.format, 28);
    assert_eq!(base_mode.refresh_rate_den, 1);

    let mut mode1 = zeroed_mode_desc_x();
    let mut zero_cap = 0u32;
    assert_eq!(
        hr_slot(
            &module,
            output,
            19,
            &[87, 0, ptr_u64(&raw mut zero_cap), ptr_u64(&raw mut mode1)],
        ),
        HRESULT_DXGI_ERROR_MORE_DATA
    );
    assert_eq!(zero_cap, 0);

    let mut typeless_count = 5u32;
    assert_eq!(
        hr_slot(
            &module,
            output,
            21,
            &[27, 0, ptr_u64(&raw mut typeless_count), 0],
        ),
        HRESULT_S_OK
    );
    assert_eq!(typeless_count, 0);

    let mut unsupported_count = 5u32;
    assert_eq!(
        hr_slot(
            &module,
            output,
            21,
            &[999, 0, ptr_u64(&raw mut unsupported_count), 0],
        ),
        HRESULT_S_OK
    );
    assert_eq!(unsupported_count, 0);

    let mut missing_arg_count = 7u32;
    assert_eq!(
        hr_slot(
            &module,
            output,
            21,
            &[0, 0, ptr_u64(&raw mut missing_arg_count)]
        ),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(missing_arg_count, 7);

    assert_eq!(
        hr_slot(&module, output, 21, &[0, 0, 0, 0]),
        HRESULT_DXGI_ERROR_INVALID_CALL
    );
    assert_eq!(hr_slot(&module, output, 10, &[]), HRESULT_S_OK);

    module.release_com(output.iface_id, output.handle);
    module.release_com(adapter.iface_id, adapter.handle);
    module.release_com(dxgi_dev.iface_id, dxgi_dev.handle);
    module.release_com(dev.iface_id, dev.handle);
}
