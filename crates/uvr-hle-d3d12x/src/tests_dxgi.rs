// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComDispatcher, CreatedComObject, DxMetricKind, DxTraceEvent,
    IoMetricKind, MissingApiEvent, MissingApiKind, ShaderCompileActivity, SymbolKey,
    TelemetryConsumer, TelemetrySink,
};

use crate::D3D12XModule;
use crate::abi::D3D12Luid;
use crate::dxgi_abi::{
    DxgiAdapterDesc, DxgiAdapterDesc1, DxgiModeDesc, DxgiModeDescX, DxgiOutputDesc,
    IID_IDXGI_ADAPTER, IID_IDXGI_ADAPTER1, IID_IDXGI_DEVICE, IID_IDXGI_DEVICE1, IID_IDXGI_OUTPUT,
    IID_IDXGI_OUTPUT1,
};
use crate::error::{
    HRESULT_DXGI_ERROR_INVALID_CALL, HRESULT_DXGI_ERROR_MORE_DATA, HRESULT_DXGI_ERROR_NOT_FOUND,
    HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK,
};
use crate::guids::{Guid, IID_ID3D12DEVICE};
use crate::tests::{create_com_obj, ptr_u64};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecordedMissing {
    kind: MissingApiKind,
    iid: Option<String>,
    symbol: Option<String>,
}

struct RecordingTelemetrySink {
    events: ConsistentCell<Vec<RecordedMissing>>,
}

impl RecordingTelemetrySink {
    fn new() -> Self {
        Self {
            events: ConsistentCell::new(Vec::new()),
        }
    }

    fn snapshot(&self) -> Vec<RecordedMissing> {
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

fn create_test_device(module: &D3D12XModule) -> CreatedComObject {
    let dev_params = [0u8; 64];
    let mut out_slot = 0u64;
    let res = module.invoke(
        &SymbolKey::Name(String::from("D3D12XboxCreateDevice")),
        &[
            0,
            ptr_u64(dev_params.as_ptr()),
            ptr_u64(&IID_ID3D12DEVICE),
            ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(res.status, ApiStatus::Ok);
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(dev) = res.created_object else {
        panic!("D3D12XboxCreateDevice returned no object");
    };
    dev
}

fn hr_slot(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) -> u64 {
    module
        .invoke_com(obj.iface_id, obj.handle, slot, args)
        .return_value
}

fn open_dxgi_chain(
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

#[test]
fn d3d12_device_qi_dxgi_device_adapter_output_and_display_mode_list_x_have_zero_misses() {
    assert_eq!(
        IID_IDXGI_DEVICE.to_string(),
        "{54EC77FA-1377-44E6-8C32-88FD5F44C84C}"
    );
    let module = D3D12XModule::new();
    let sink = Arc::new(RecordingTelemetrySink::new());
    module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let dev = create_test_device(&module);
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

    assert!(module.handles_interface(ComInterfaceId::DxgiDevice.as_u32()));
    assert!(module.handles_interface(ComInterfaceId::DxgiAdapter.as_u32()));
    assert!(module.handles_interface(ComInterfaceId::DxgiOutput.as_u32()));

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
        ..DxgiModeDescX::default()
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
    assert_eq!(modes_x[0].width, 1920);
    assert_eq!(modes_x[0].height, 1080);
    assert_eq!(modes_x[0].refresh_rate_num, 60);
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
fn dxgi_output_mode_list_variants_validate_capacity_formats_and_vblank() {
    let module = D3D12XModule::new();
    let dev = create_test_device(&module);
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

    let mut base_count = 1u32;
    let mut base_mode = DxgiModeDesc::default();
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
    assert_eq!(base_mode.format, 28);
    assert_eq!(base_mode.refresh_rate_num, 60);

    let mut mode1 = DxgiModeDescX::default();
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

#[test]
fn dxgi_device_manages_frame_latency_thread_priority_and_private_data() {
    let module = D3D12XModule::new();
    let dev = create_test_device(&module);
    let mut ppv = 0u64;
    let dxgi_dev = create_com_obj(
        &module,
        dev,
        0,
        &[ptr_u64(&IID_IDXGI_DEVICE1), ptr_u64(&raw mut ppv)],
    );

    let mut latency = 0u32;
    assert_eq!(
        hr_slot(&module, dxgi_dev, 13, &[ptr_u64(&raw mut latency)]),
        HRESULT_S_OK
    );
    assert_eq!(latency, 3);
    assert_eq!(hr_slot(&module, dxgi_dev, 12, &[2]), HRESULT_S_OK);
    assert_eq!(
        hr_slot(&module, dxgi_dev, 13, &[ptr_u64(&raw mut latency)]),
        HRESULT_S_OK
    );
    assert_eq!(latency, 2);
    assert_eq!(
        hr_slot(&module, dxgi_dev, 12, &[17]),
        HRESULT_DXGI_ERROR_INVALID_CALL
    );

    let mut prio = 99i32;
    assert_eq!(
        hr_slot(&module, dxgi_dev, 10, &[u64::from((-2i32).cast_unsigned())],),
        HRESULT_S_OK
    );
    assert_eq!(
        hr_slot(&module, dxgi_dev, 11, &[ptr_u64(&raw mut prio)]),
        HRESULT_S_OK
    );
    assert_eq!(prio, -2);
    assert_eq!(hr_slot(&module, dxgi_dev, 10, &[8]), HRESULT_E_INVALIDARG);

    let key = Guid::new(1, 2, 3, [4, 5, 6, 7, 8, 9, 10, 11]);
    let payload = [0x11u8, 0x22, 0x33, 0x44];
    assert_eq!(
        hr_slot(
            &module,
            dxgi_dev,
            3,
            &[ptr_u64(&raw const key), 4, ptr_u64(payload.as_ptr())],
        ),
        HRESULT_S_OK
    );
    let mut read_len = 4u32;
    let mut read_buf = [0u8; 4];
    assert_eq!(
        hr_slot(
            &module,
            dxgi_dev,
            5,
            &[
                ptr_u64(&raw const key),
                ptr_u64(&raw mut read_len),
                ptr_u64(read_buf.as_mut_ptr()),
            ],
        ),
        HRESULT_S_OK
    );
    assert_eq!(read_len, 4);
    assert_eq!(read_buf, payload);

    module.release_com(dxgi_dev.iface_id, dxgi_dev.handle);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn dxgi_adapter_and_output_expose_descriptors_and_parents() {
    let module = D3D12XModule::new();
    let dev = create_test_device(&module);

    let mut dev_luid = D3D12Luid::default();
    assert_eq!(
        hr_slot(&module, dev, 43, &[ptr_u64(&raw mut dev_luid)]),
        ptr_u64(&raw mut dev_luid)
    );
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

    let mut ppv = 0u64;
    let parent_adapter = create_com_obj(
        &module,
        dxgi_dev,
        6,
        &[ptr_u64(&IID_IDXGI_ADAPTER), ptr_u64(&raw mut ppv)],
    );
    assert_eq!(
        parent_adapter.iface_id,
        ComInterfaceId::DxgiAdapter.as_u32()
    );

    let mut adesc = DxgiAdapterDesc::default();
    assert_eq!(
        hr_slot(&module, parent_adapter, 8, &[ptr_u64(&raw mut adesc)]),
        HRESULT_S_OK
    );
    assert_eq!(adesc.adapter_luid, dev_luid);

    let mut adesc1 = DxgiAdapterDesc1 {
        flags: 7,
        pad: 7,
        ..DxgiAdapterDesc1::default()
    };
    assert_eq!(
        hr_slot(&module, parent_adapter, 10, &[ptr_u64(&raw mut adesc1)]),
        HRESULT_S_OK
    );
    assert_eq!(adesc1.adapter_luid, dev_luid);
    assert_eq!(adesc1.flags, 0);

    let output_qi = create_com_obj(
        &module,
        output,
        0,
        &[ptr_u64(&IID_IDXGI_OUTPUT1), ptr_u64(&raw mut ppv)],
    );
    assert_eq!(output_qi.handle, output.handle);
    let output_parent = create_com_obj(
        &module,
        output,
        6,
        &[ptr_u64(&IID_IDXGI_ADAPTER1), ptr_u64(&raw mut ppv)],
    );
    assert_eq!(output_parent.iface_id, ComInterfaceId::DxgiAdapter.as_u32());

    let mut odesc = DxgiOutputDesc {
        desktop_left: -1,
        desktop_top: -1,
        ..DxgiOutputDesc::default()
    };
    assert_eq!(
        hr_slot(&module, output, 7, &[ptr_u64(&raw mut odesc)]),
        HRESULT_S_OK
    );
    assert_eq!((odesc.desktop_left, odesc.desktop_top), (0, 0));
    assert_eq!((odesc.desktop_right, odesc.desktop_bottom), (1920, 1080));
    assert_eq!(odesc.attached_to_desktop, 1);

    let mut bad_parent_out = 0x5678u64;
    assert_eq!(
        hr_slot(
            &module,
            dxgi_dev,
            6,
            &[ptr_u64(&IID_IDXGI_OUTPUT), ptr_u64(&raw mut bad_parent_out)],
        ),
        HRESULT_E_NOINTERFACE
    );
    assert_eq!(bad_parent_out, 0);

    for obj in [
        output_parent,
        output,
        adapter,
        parent_adapter,
        dxgi_dev,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn d3d12_device_unknown_qi_still_records_missing_api_telemetry() {
    let module = D3D12XModule::new();
    let sink = Arc::new(RecordingTelemetrySink::new());
    module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let dev = create_test_device(&module);

    let bad_iid = Guid::new(0x1111_2222, 0x3333, 0x4444, [5, 6, 7, 8, 9, 10, 11, 12]);
    let mut bad_out = 0x1234u64;
    assert_eq!(
        hr_slot(
            &module,
            dev,
            0,
            &[ptr_u64(&raw const bad_iid), ptr_u64(&raw mut bad_out)],
        ),
        HRESULT_E_NOINTERFACE
    );
    assert_eq!(bad_out, 0);
    assert_eq!(
        sink.snapshot(),
        vec![RecordedMissing {
            kind: MissingApiKind::QueryInterface,
            iid: Some(bad_iid.to_string()),
            symbol: Some(String::from("D3D12Device")),
        }]
    );
    module.release_com(dev.iface_id, dev.handle);
}
