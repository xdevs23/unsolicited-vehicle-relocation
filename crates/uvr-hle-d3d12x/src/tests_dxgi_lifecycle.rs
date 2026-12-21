// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ComDispatcher, MissingApiKind, TelemetryConsumer, TelemetrySink};

use crate::D3D12XModule;
use crate::abi::D3D12Luid;
use crate::dxgi_abi::{
    DxgiOutputDesc, IID_IDXGI_ADAPTER, IID_IDXGI_ADAPTER1, IID_IDXGI_DEVICE, IID_IDXGI_DEVICE1,
    IID_IDXGI_OUTPUT, encode_utf16_fixed,
};
use crate::error::{
    HRESULT_DXGI_ERROR_DEVICE_REMOVED, HRESULT_DXGI_ERROR_INVALID_CALL, HRESULT_E_INVALIDARG,
    HRESULT_E_NOINTERFACE, HRESULT_S_OK,
};
use crate::guids::{Guid, IID_ID3D12DEVICE, IID_IUNKNOWN};
use crate::tests::{create_com_obj, ptr_u64};
use crate::tests_dxgi::{
    RecordedMissing, RecordingTelemetrySink, create_headless_device, create_live_module_and_device,
    hr_slot, open_dxgi_chain, zeroed_adapter_desc, zeroed_adapter_desc1, zeroed_output_desc,
};

#[test]
fn dxgi_com_identity_reuses_canonical_handles_and_refcounts_device_qi() {
    let module = D3D12XModule::new();
    let dev = create_headless_device(&module);

    let mut ppv = 0u64;
    let dxgi1 = create_com_obj(
        &module,
        dev,
        0,
        &[ptr_u64(&IID_IDXGI_DEVICE), ptr_u64(&raw mut ppv)],
    );
    let dxgi2 = create_com_obj(
        &module,
        dev,
        0,
        &[ptr_u64(&IID_IDXGI_DEVICE1), ptr_u64(&raw mut ppv)],
    );
    assert_eq!(dxgi1.handle, dxgi2.handle);

    let dev_from_dxgi = create_com_obj(
        &module,
        dxgi1,
        0,
        &[ptr_u64(&IID_ID3D12DEVICE), ptr_u64(&raw mut ppv)],
    );
    assert_eq!(dev_from_dxgi.iface_id, ComInterfaceId::D3D12Device.as_u32());
    assert_eq!(dev_from_dxgi.handle, dev.handle);

    let unk_from_dxgi = create_com_obj(
        &module,
        dxgi1,
        0,
        &[ptr_u64(&IID_IUNKNOWN), ptr_u64(&raw mut ppv)],
    );
    assert_eq!(unk_from_dxgi.iface_id, ComInterfaceId::D3D12Device.as_u32());
    assert_eq!(unk_from_dxgi.handle, dev.handle);

    module.release_com(dev_from_dxgi.iface_id, dev_from_dxgi.handle);
    module.release_com(unk_from_dxgi.iface_id, unk_from_dxgi.handle);
    assert_eq!(hr_slot(&module, dev, 7, &[]), 1);

    let mut out_slot = 0u64;
    let adapter1 = create_com_obj(&module, dxgi1, 7, &[ptr_u64(&raw mut out_slot)]);
    let adapter2 = create_com_obj(
        &module,
        dxgi2,
        6,
        &[ptr_u64(&IID_IDXGI_ADAPTER), ptr_u64(&raw mut out_slot)],
    );
    let output1 = create_com_obj(&module, adapter1, 7, &[0, ptr_u64(&raw mut out_slot)]);
    let output2 = create_com_obj(&module, adapter2, 7, &[0, ptr_u64(&raw mut out_slot)]);
    let output_parent = create_com_obj(
        &module,
        output1,
        6,
        &[ptr_u64(&IID_IDXGI_ADAPTER1), ptr_u64(&raw mut out_slot)],
    );
    assert_eq!(adapter1.handle, adapter2.handle);
    assert_eq!(adapter1.handle, output_parent.handle);
    assert_eq!(output1.handle, output2.handle);

    for obj in [
        output_parent,
        output2,
        output1,
        adapter2,
        adapter1,
        dxgi2,
        dxgi1,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn dxgi_device_shares_frame_latency_priority_and_private_data_across_handles() {
    let module = D3D12XModule::new();
    let dev = create_headless_device(&module);

    let mut ppv = 0u64;
    let dxgi1 = create_com_obj(
        &module,
        dev,
        0,
        &[ptr_u64(&IID_IDXGI_DEVICE), ptr_u64(&raw mut ppv)],
    );
    let dxgi2 = create_com_obj(
        &module,
        dev,
        0,
        &[ptr_u64(&IID_IDXGI_DEVICE1), ptr_u64(&raw mut ppv)],
    );

    let mut latency = 0u32;
    assert_eq!(
        hr_slot(&module, dxgi1, 13, &[ptr_u64(&raw mut latency)]),
        HRESULT_S_OK
    );
    assert_eq!(latency, 3);
    assert_eq!(hr_slot(&module, dxgi1, 12, &[2]), HRESULT_S_OK);
    assert_eq!(
        hr_slot(&module, dxgi2, 13, &[ptr_u64(&raw mut latency)]),
        HRESULT_S_OK
    );
    assert_eq!(latency, 2);
    assert_eq!(hr_slot(&module, dxgi2, 12, &[0]), HRESULT_S_OK);
    assert_eq!(
        hr_slot(&module, dxgi1, 13, &[ptr_u64(&raw mut latency)]),
        HRESULT_S_OK
    );
    assert_eq!(latency, 3);
    assert_eq!(
        hr_slot(&module, dxgi1, 12, &[17]),
        HRESULT_DXGI_ERROR_INVALID_CALL
    );

    let mut prio = 99i32;
    assert_eq!(
        hr_slot(&module, dxgi1, 10, &[u64::from((-2i32).cast_unsigned())]),
        HRESULT_S_OK
    );
    assert_eq!(
        hr_slot(&module, dxgi2, 11, &[ptr_u64(&raw mut prio)]),
        HRESULT_S_OK
    );
    assert_eq!(prio, -2);
    assert_eq!(hr_slot(&module, dxgi1, 10, &[8]), HRESULT_E_INVALIDARG);

    let key = Guid::new(1, 2, 3, [4, 5, 6, 7, 8, 9, 10, 11]);
    let payload = [0x11u8, 0x22, 0x33, 0x44];
    assert_eq!(
        hr_slot(
            &module,
            dxgi1,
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
            dev,
            3,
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

    for obj in [dxgi2, dxgi1, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn dxgi_get_parent_zeroes_out_pointer_before_iid_read_and_adapter_parent_avoids_trap() {
    let module = D3D12XModule::new();
    let sink = Arc::new(RecordingTelemetrySink::new());
    module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let dev = create_headless_device(&module);
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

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

    let mut null_iid_out = 0x9ABCu64;
    assert_eq!(
        hr_slot(&module, dxgi_dev, 6, &[0, ptr_u64(&raw mut null_iid_out)]),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(null_iid_out, 0);

    let mut output_null_iid_out = 0xDEF0u64;
    assert_eq!(
        hr_slot(
            &module,
            output,
            6,
            &[0, ptr_u64(&raw mut output_null_iid_out)],
        ),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(output_null_iid_out, 0);

    let factory_iid = Guid::new(
        0x7B71_66EC,
        0x21C7,
        0x44AE,
        [0xB2, 0x1A, 0xC9, 0xAE, 0x32, 0x1A, 0xE3, 0x69],
    );
    let mut adapter_parent_out = 0xCAFEu64;
    assert_eq!(
        hr_slot(
            &module,
            adapter,
            6,
            &[
                ptr_u64(&raw const factory_iid),
                ptr_u64(&raw mut adapter_parent_out),
            ],
        ),
        HRESULT_E_NOINTERFACE
    );
    assert_eq!(adapter_parent_out, 0);

    let mut adapter_null_iid_out = 0xBEEFu64;
    assert_eq!(
        hr_slot(
            &module,
            adapter,
            6,
            &[0, ptr_u64(&raw mut adapter_null_iid_out)],
        ),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(adapter_null_iid_out, 0);
    assert_eq!(sink.snapshot(), Vec::new());

    for obj in [output, adapter, dxgi_dev, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn dxgi_output_rejects_desktop_output1_iid_and_supports_base_output_iid() {
    let module = D3D12XModule::new();
    let dev = create_headless_device(&module);
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

    let mut ppv = 0u64;
    let output_qi = create_com_obj(
        &module,
        output,
        0,
        &[ptr_u64(&IID_IDXGI_OUTPUT), ptr_u64(&raw mut ppv)],
    );
    assert_eq!(output_qi.handle, output.handle);

    let desktop_output1_iid = Guid::new(
        0x00CD_DEA8,
        0x939B,
        0x4B83,
        [0xA3, 0x40, 0xA6, 0x85, 0x22, 0x66, 0x66, 0xCC],
    );
    let mut rejected_out = 0x1234u64;
    assert_eq!(
        hr_slot(
            &module,
            output,
            0,
            &[
                ptr_u64(&raw const desktop_output1_iid),
                ptr_u64(&raw mut rejected_out),
            ],
        ),
        HRESULT_E_NOINTERFACE
    );
    assert_eq!(rejected_out, 0);

    for obj in [output, adapter, dxgi_dev, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn dxgi_calls_after_device_release_fail_cleanly_without_panicking() {
    let (module, dev) = create_live_module_and_device(1920, 1080);
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

    module.release_com(dev.iface_id, dev.handle);

    let mut ppv = 0x1111u64;
    assert_eq!(
        hr_slot(
            &module,
            dxgi_dev,
            0,
            &[ptr_u64(&IID_ID3D12DEVICE), ptr_u64(&raw mut ppv)],
        ),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    assert_eq!(ppv, 0);

    let mut adapter_out = 0x2222u64;
    assert_eq!(
        hr_slot(&module, dxgi_dev, 7, &[ptr_u64(&raw mut adapter_out)]),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    assert_eq!(adapter_out, 0);

    let mut parent_out = 0x3333u64;
    assert_eq!(
        hr_slot(
            &module,
            dxgi_dev,
            6,
            &[ptr_u64(&IID_IDXGI_ADAPTER), ptr_u64(&raw mut parent_out)],
        ),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    assert_eq!(parent_out, 0);

    let mut latency = 0u32;
    assert_eq!(
        hr_slot(&module, dxgi_dev, 12, &[2]),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    assert_eq!(
        hr_slot(&module, dxgi_dev, 13, &[ptr_u64(&raw mut latency)]),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );

    let mut adesc = zeroed_adapter_desc();
    let mut adesc1 = zeroed_adapter_desc1();
    assert_eq!(
        hr_slot(&module, adapter, 8, &[ptr_u64(&raw mut adesc)]),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    assert_eq!(
        hr_slot(&module, adapter, 10, &[ptr_u64(&raw mut adesc1)]),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    let mut enum_out = 0x4444u64;
    assert_eq!(
        hr_slot(&module, adapter, 7, &[0, ptr_u64(&raw mut enum_out)]),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    assert_eq!(enum_out, 0);

    let mut odesc = zeroed_output_desc();
    let mut mode_count = 0u32;
    assert_eq!(
        hr_slot(&module, output, 7, &[ptr_u64(&raw mut odesc)]),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    assert_eq!(
        hr_slot(
            &module,
            output,
            21,
            &[0, 0, ptr_u64(&raw mut mode_count), 0],
        ),
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );

    for obj in [output, adapter, dxgi_dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn encode_utf16_fixed_never_emits_lone_high_surrogate() {
    let truncated = encode_utf16_fixed::<4>("ab😀");
    assert_eq!(truncated, [u16::from(b'a'), u16::from(b'b'), 0, 0]);
    assert_eq!(
        String::from_utf16(&truncated[..2]).ok(),
        Some(String::from("ab"))
    );

    let fitted = encode_utf16_fixed::<4>("a😀");
    assert_eq!(fitted[3], 0);
    assert_eq!(
        String::from_utf16(&fitted[..3]).ok(),
        Some(String::from("a😀"))
    );

    let empty = encode_utf16_fixed::<1>("😀");
    assert_eq!(empty, [0]);
}

#[test]
fn headless_dxgi_reports_empty_adapter_and_zero_modes_without_placeholders() {
    let module = D3D12XModule::new();
    let dev = create_headless_device(&module);
    let mut dev_luid = D3D12Luid::default();
    assert_eq!(
        hr_slot(&module, dev, 43, &[ptr_u64(&raw mut dev_luid)]),
        ptr_u64(&raw mut dev_luid)
    );
    let (dxgi_dev, adapter, output) = open_dxgi_chain(&module, dev, &IID_IDXGI_DEVICE);

    let mut adesc = zeroed_adapter_desc();
    assert_eq!(
        hr_slot(&module, adapter, 8, &[ptr_u64(&raw mut adesc)]),
        HRESULT_S_OK
    );
    assert_eq!(adesc.description, [0; 128]);
    assert_eq!(adesc.vendor_id, 0);
    assert_eq!(adesc.device_id, 0);
    assert_eq!(adesc.adapter_luid, dev_luid);

    let mut odesc = DxgiOutputDesc {
        attached_to_desktop: 1,
        desktop_right: 99,
        monitor: 9,
        ..zeroed_output_desc()
    };
    assert_eq!(
        hr_slot(&module, output, 7, &[ptr_u64(&raw mut odesc)]),
        HRESULT_S_OK
    );
    assert_eq!(odesc.device_name, [0; 32]);
    assert_eq!(odesc.attached_to_desktop, 0);
    assert_eq!((odesc.desktop_right, odesc.desktop_bottom), (0, 0));
    assert_eq!(odesc.monitor, 0);

    let mut mode_count = 9u32;
    assert_eq!(
        hr_slot(
            &module,
            output,
            21,
            &[0, 0, ptr_u64(&raw mut mode_count), 0]
        ),
        HRESULT_S_OK
    );
    assert_eq!(mode_count, 0);

    for obj in [output, adapter, dxgi_dev, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn d3d12_device_unknown_qi_still_records_missing_api_telemetry() {
    let module = D3D12XModule::new();
    let sink = Arc::new(RecordingTelemetrySink::new());
    module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let dev = create_headless_device(&module);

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
