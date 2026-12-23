// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::Instant;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    AudioBackend, AudioBackendConsumer, AudioDemandCadence, CarrierHost, CarrierHostConsumer,
    ComDispatcher,
};

use crate::error::HRESULT_S_OK;
use crate::sink::SilentAudioSink;
use crate::tests_demand_pacing::DemandingDevice;
use crate::tests_wasapi_harness::{RecordingCarrierHost, create_default_device, invoke_start};
use crate::tests_wasapi_lifecycle::initialize_event_client;
use crate::tests_xaudio2_submix::{create_master, create_source, new_engine_on, submit_f32};
use crate::wasapi::WasapiModule;
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_mixer_reactor::MIXER_DEMAND_SOURCE_ID;

#[test]
fn wasapi_attaches_period_paced_with_start_time_and_xaudio2_attaches_on_demand() {
    let wasapi = WasapiModule::new(Arc::new(SilentAudioSink::new()));
    let wasapi_device = Arc::new(DemandingDevice::new());
    let host = Arc::new(RecordingCarrierHost::new());
    wasapi.attach_audio_backend(Arc::clone(&wasapi_device) as Arc<dyn AudioBackend>);
    wasapi.attach_carrier_host(Arc::clone(&host) as Arc<dyn CarrierHost>);

    let (_factory, _enumerator, dev) = create_default_device(&wasapi);
    let (cl_id, cl_h) = initialize_event_client(&wasapi, dev);
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 13, &[0x7400]).return_value,
        HRESULT_S_OK
    );
    let before_start = Instant::now();
    assert_eq!(invoke_start(&wasapi, cl_id, cl_h, 10), (HRESULT_S_OK, true));
    let after_start = Instant::now();
    let (wasapi_source_id, wasapi_cadence) = wasapi_device.attached_cadence();
    assert_eq!(wasapi_source_id, cl_h);
    match wasapi_cadence {
        AudioDemandCadence::PeriodPaced {
            last_tick_at: Some(started_at),
        } => {
            assert!(started_at >= before_start);
            assert!(started_at <= after_start);
        }
        other => panic!("expected PeriodPaced with start timestamp, got {other:?}"),
    }
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 11, &[]).return_value,
        HRESULT_S_OK
    );

    let xaudio2 = XAudio2Module::new(Arc::new(SilentAudioSink::new()));
    let xaudio2_device = Arc::new(DemandingDevice::new());
    xaudio2.attach_audio_backend(Arc::clone(&xaudio2_device) as Arc<dyn AudioBackend>);
    let engine = new_engine_on(&xaudio2);
    assert_ne!(create_master(&xaudio2, engine, 2, 48_000), 0);
    let voice = create_source(&xaudio2, engine, 1, 2.0);
    submit_f32(&xaudio2, voice, &vec![0.5f32; 48_000]);
    assert_eq!(
        xaudio2
            .invoke_com(
                ComInterfaceId::XAudio2SourceVoice.as_u32(),
                voice,
                19,
                &[0, 0],
            )
            .return_value,
        HRESULT_S_OK
    );
    let (xaudio2_source_id, xaudio2_cadence) = xaudio2_device.attached_cadence();
    assert_eq!(xaudio2_source_id, MIXER_DEMAND_SOURCE_ID);
    assert_eq!(xaudio2_cadence, AudioDemandCadence::OnDemand);
    xaudio2.shutdown();
}
