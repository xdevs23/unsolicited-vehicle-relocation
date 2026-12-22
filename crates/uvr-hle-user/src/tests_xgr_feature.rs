// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::format_guid_bytes;
use uvr_runtime_core::{
    ComDispatcher, DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent, MissingApiKind,
    ShaderCompileActivity, TelemetryConsumer, TelemetrySink,
};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_NOTIMPL, HRESULT_S_OK};
use crate::tests_xgr_support::{com_hr, ptr_u64, query_api};
use crate::xgameruntime::{IID_IUNKNOWN_BYTES, XGameRuntimeModule};
use crate::xgr_feature::{API_XGAMERUNTIME_FEATURE, XGameRuntimeFeature};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecordedMissingApi {
    kind: MissingApiKind,
    api_id: Option<String>,
    iid: Option<String>,
}

struct RecordingMissingApiSink {
    events: ConsistentCell<Vec<RecordedMissingApi>>,
}

impl RecordingMissingApiSink {
    fn new() -> Self {
        Self {
            events: ConsistentCell::new(Vec::new()),
        }
    }

    fn snapshot(&self) -> Vec<RecordedMissingApi> {
        (*self.events.read()).clone()
    }
}

impl TelemetrySink for RecordingMissingApiSink {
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
            next.push(RecordedMissingApi {
                kind: event.kind,
                api_id: event.api_id.map(str::to_owned),
                iid: event.iid.map(str::to_owned),
            });
            (next, ())
        });
    }

    fn set_shader_compile_activity(&self, _token: u64, _activity: Option<ShaderCompileActivity>) {}
}

#[test]
fn query_api_impl_resolves_feature_api_without_recording_missing_api() {
    assert_eq!(
        format_guid_bytes(&API_XGAMERUNTIME_FEATURE, false),
        "{8836fe87-edb9-4fe3-8dad-05f0d2cd5b40}"
    );
    let module = XGameRuntimeModule::new();
    let sink = Arc::new(RecordingMissingApiSink::new());
    module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);

    let handle = query_api(
        &module,
        &API_XGAMERUNTIME_FEATURE,
        &API_XGAMERUNTIME_FEATURE,
        ComInterfaceId::XGameRuntimeFeatureApi,
    );
    let iface = ComInterfaceId::XGameRuntimeFeatureApi.as_u32();
    assert!(module.handles_interface(iface));
    assert_eq!(sink.snapshot(), Vec::new());

    let unknown_handle = query_api(
        &module,
        &API_XGAMERUNTIME_FEATURE,
        &IID_IUNKNOWN_BYTES,
        ComInterfaceId::XGameRuntimeFeatureApi,
    );
    assert_ne!(handle, unknown_handle);
    assert_eq!(sink.snapshot(), Vec::new());

    module.release_com(iface, handle);
    module.release_com(iface, unknown_handle);
    assert_eq!(
        com_hr(
            &module,
            iface,
            handle,
            3,
            &[u64::from(XGameRuntimeFeature::XNetworking as u32)],
        ),
        HRESULT_E_INVALIDARG
    );
}

#[test]
fn feature_availability_matches_implemented_xgr_subsystems() {
    let module = XGameRuntimeModule::new();
    let iface = ComInterfaceId::XGameRuntimeFeatureApi.as_u32();
    let handle = query_api(
        &module,
        &API_XGAMERUNTIME_FEATURE,
        &API_XGAMERUNTIME_FEATURE,
        ComInterfaceId::XGameRuntimeFeatureApi,
    );

    let available = [
        XGameRuntimeFeature::XAsync,
        XGameRuntimeFeature::XAsyncProvider,
        XGameRuntimeFeature::XDisplay,
        XGameRuntimeFeature::XGame,
        XGameRuntimeFeature::XGameSave,
        XGameRuntimeFeature::XNetworking,
        XGameRuntimeFeature::XPackage,
        XGameRuntimeFeature::XPersistentLocalStorage,
        XGameRuntimeFeature::XSpeechSynthesizer,
        XGameRuntimeFeature::XStore,
        XGameRuntimeFeature::XSystem,
        XGameRuntimeFeature::XTaskQueue,
        XGameRuntimeFeature::XUser,
        XGameRuntimeFeature::XError,
    ];
    for feature in available {
        let raw = feature as u32;
        assert_eq!(XGameRuntimeFeature::from_u32(raw), Some(feature));
        assert_eq!(com_hr(&module, iface, handle, 3, &[u64::from(raw)]), 1);
    }

    let unavailable = [
        XGameRuntimeFeature::XAccessibility,
        XGameRuntimeFeature::XAppCapture,
        XGameRuntimeFeature::XGameInvite,
        XGameRuntimeFeature::XGameUI,
        XGameRuntimeFeature::XLauncher,
        XGameRuntimeFeature::XThread,
        XGameRuntimeFeature::XGameEvent,
    ];
    for feature in unavailable {
        let raw = feature as u32;
        assert_eq!(XGameRuntimeFeature::from_u32(raw), Some(feature));
        assert_eq!(com_hr(&module, iface, handle, 3, &[u64::from(raw)]), 0);
    }

    assert_eq!(com_hr(&module, iface, handle, 3, &[99]), 0);
    assert_eq!(com_hr(&module, iface, handle, 3, &[u64::from(u32::MAX)]), 0);
    assert_eq!(com_hr(&module, iface, handle, 3, &[]), 0);
    assert_eq!(com_hr(&module, iface, handle, 4, &[]), HRESULT_E_NOTIMPL);

    let mut qi_out: u64 = 0xDEAD_BEEF;
    let qi_ok = module.invoke_com(
        iface,
        handle,
        0,
        &[
            ptr_u64(API_XGAMERUNTIME_FEATURE.as_ptr()),
            ptr_u64(&raw mut qi_out),
        ],
    );
    assert_eq!(qi_ok.return_value, HRESULT_S_OK);
    let Some(created) = qi_ok.created_object else {
        panic!("QueryInterface for API_XGAMERUNTIME_FEATURE returned no object");
    };
    assert_eq!(created.iface_id, iface);
    assert_eq!(created.handle, handle);

    let bad_iid = [0xAAu8; 16];
    let qi_miss = module.invoke_com(
        iface,
        handle,
        0,
        &[ptr_u64(bad_iid.as_ptr()), ptr_u64(&raw mut qi_out)],
    );
    assert_eq!(qi_miss.return_value, HRESULT_E_NOINTERFACE);
    assert!(qi_miss.created_object.is_none());
    assert_eq!(qi_out, 0);

    module.release_com(iface, handle);
}
