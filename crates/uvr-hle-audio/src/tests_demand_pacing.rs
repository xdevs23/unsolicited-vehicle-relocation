// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_actor::{Actor, ConsistentCell, ReactorWaker, ThreadSchedulingClass};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    AudioBackend, AudioBackendConsumer, AudioBuffer, AudioDemandCadence, AudioDemandListener,
    AudioDemandSource, AudioPacing, CarrierHost, CarrierHostConsumer, ComDispatcher,
    OUTPUT_CHANNELS, RuntimeError,
};

use crate::error::HRESULT_S_OK;
use crate::quantum_cadence::{CadenceStep, DemandSignal, QuantumCadence};
use crate::reactor_wake::EventFdWaker;
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::tests_wasapi_harness::{
    DUP_HANDLE_OFFSET, RecordingCarrierHost, create_default_device, invoke_start,
};
use crate::tests_wasapi_lifecycle::{acquire_render_client, initialize_event_client, read_padding};
use crate::tests_xaudio2_submix::{create_master, create_source, new_engine_on, submit_f32};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::{AudioClientShareMode, mix_stereo_48k_f32_extensible_bytes};
use crate::wasapi_constants::{WASAPI_OUTPUT_QUANTUM_FRAMES, WASAPI_QUANTUM_DURATION};
use crate::wasapi_guids::IID_IAUDIOCLIENT;
use crate::xaudio2::XAudio2Module;
use crate::xaudio2_actor::XAudio2Actor;
use crate::xaudio2_mixer_reactor::MIXER_DEMAND_SOURCE_ID;
use crate::xaudio2_render_clock::RenderClock;

#[derive(Clone, Default)]
pub(super) struct DeviceLog {
    pub(super) source: Option<(u64, AudioDemandCadence, Arc<dyn AudioDemandListener>)>,
    detached: Vec<u64>,
    activated: Vec<u64>,
    deactivated: Vec<u64>,
    quanta: Vec<(u64, u64, usize)>,
}

pub(super) struct DemandingDevice {
    pub(super) log: ConsistentCell<DeviceLog>,
    changed: EventFdWaker,
}

impl DemandingDevice {
    pub(super) fn new() -> Self {
        let changed = match EventFdWaker::new() {
            Ok(waker) => waker,
            Err(err) => panic!("device eventfd creation failed: {err}"),
        };
        Self {
            log: ConsistentCell::new(DeviceLog::default()),
            changed,
        }
    }

    fn update(&self, apply: impl Fn(&mut DeviceLog)) {
        self.log.modify(|cur| {
            let mut next = DeviceLog::clone(cur);
            apply(&mut next);
            (next, ())
        });
        self.changed.wake();
    }

    fn wait_for<R>(&self, mut select: impl FnMut(&DeviceLog) -> Option<R>) -> R {
        loop {
            if let Some(found) = select(&self.log.read()) {
                return found;
            }
            if let Err(err) = self.changed.wait_until(None) {
                panic!("device wait failed: {err}");
            }
        }
    }

    pub(super) fn attached_source(&self) -> (u64, Arc<dyn AudioDemandListener>) {
        let (source_id, _, listener) = self.wait_for(|log| log.source.clone());
        (source_id, listener)
    }

    pub(super) fn attached_cadence(&self) -> (u64, AudioDemandCadence) {
        let (source_id, cadence, _) = self.wait_for(|log| log.source.clone());
        (source_id, cadence)
    }
}

impl AudioBackend for DemandingDevice {
    fn submit_buffer(&self, _buffer: AudioBuffer) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn flush(&self) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn submit_source_quantum(
        &self,
        source_id: u64,
        voices: &[(u64, Vec<f32>)],
    ) -> Result<(), RuntimeError> {
        self.update(|log| {
            log.quanta.extend(voices.iter().map(|(voice_id, stereo)| {
                (
                    source_id,
                    *voice_id,
                    stereo.len() / usize::from(OUTPUT_CHANNELS),
                )
            }));
        });
        Ok(())
    }

    fn attach_demand_source(&self, source: AudioDemandSource) -> Result<(), RuntimeError> {
        source.listener.pacing_changed(AudioPacing::DeviceDemand);
        self.update(|log| {
            log.source = Some((
                source.source_id,
                source.cadence,
                Arc::clone(&source.listener),
            ));
        });
        Ok(())
    }

    fn detach_demand_source(&self, source_id: u64) -> Result<(), RuntimeError> {
        self.update(|log| {
            log.source = None;
            log.detached.push(source_id);
        });
        Ok(())
    }

    fn activate_stream(&self, source_id: u64) -> Result<(), RuntimeError> {
        self.update(|log| log.activated.push(source_id));
        Ok(())
    }

    fn deactivate_stream(&self, source_id: u64) -> Result<(), RuntimeError> {
        self.update(|log| log.deactivated.push(source_id));
        Ok(())
    }
}

#[test]
fn device_demand_replaces_the_timer_until_the_device_is_lost() {
    let origin = Instant::now();
    let far_later = origin + Duration::from_secs(60);
    let mut cadence = QuantumCadence::new(WASAPI_QUANTUM_DURATION);
    let first_deadline = origin + WASAPI_QUANTUM_DURATION;
    assert_eq!(
        cadence.next_step(origin),
        CadenceStep::TickAt(first_deadline)
    );
    assert_eq!(cadence.next_step(first_deadline), CadenceStep::TickDue);

    cadence.apply(DemandSignal::PacingChanged(AudioPacing::DeviceDemand));
    assert_eq!(cadence.next_step(far_later), CadenceStep::AwaitDemand);
    cadence.apply(DemandSignal::QuantumRequested);
    assert_eq!(cadence.next_step(far_later), CadenceStep::TickDue);
    cadence.complete_tick(far_later);
    assert_eq!(cadence.next_step(far_later), CadenceStep::AwaitDemand);

    cadence.apply(DemandSignal::PacingChanged(AudioPacing::MonotonicFallback));
    assert_eq!(
        cadence.next_step(far_later),
        CadenceStep::TickAt(far_later + WASAPI_QUANTUM_DURATION)
    );
}

#[test]
fn render_clock_only_advances_by_demanded_quanta_and_never_jumps_on_handover() {
    let origin = Instant::now();
    let after = |ms: u64| origin + Duration::from_millis(ms);
    let mut clock = RenderClock::new(WASAPI_QUANTUM_DURATION);
    assert_eq!(clock.resolve(after(5)), after(5));

    clock.set_pacing(AudioPacing::DeviceDemand, after(5));
    assert_eq!(clock.resolve(after(900)), after(5));
    clock.begin_pump();
    clock.begin_pump();
    assert_eq!(clock.resolve(after(6)), after(25));

    clock.set_pacing(AudioPacing::MonotonicFallback, after(1000));
    assert_eq!(clock.resolve(after(1000)), after(25));
    clock.begin_pump();
    assert_eq!(clock.resolve(after(1010)), after(35));
}

#[test]
fn audio_client_frees_one_period_and_signals_once_per_device_request() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let wasapi = WasapiModule::new(fallback);
    let device = Arc::new(DemandingDevice::new());
    let host = Arc::new(RecordingCarrierHost::new());
    wasapi.attach_audio_backend(Arc::clone(&device) as Arc<dyn AudioBackend>);
    wasapi.attach_carrier_host(Arc::clone(&host) as Arc<dyn CarrierHost>);

    let (_factory, _enumerator, dev) = create_default_device(&wasapi);
    let (cl_id, cl_h) = initialize_event_client(&wasapi, dev);
    let render = acquire_render_client(&wasapi, cl_id, cl_h);
    let set_event = |raw: u64| {
        assert_eq!(
            wasapi.invoke_com(cl_id, cl_h, 13, &[raw]).return_value,
            HRESULT_S_OK
        );
    };
    set_event(0x7100);
    assert_eq!(invoke_start(&wasapi, cl_id, cl_h, 10), (HRESULT_S_OK, true));
    let (source_id, listener) = device.attached_source();
    assert_eq!(source_id, cl_h);
    set_event(0x7200);

    let mut buffer_frames = 0u32;
    assert_eq!(
        wasapi
            .invoke_com(cl_id, cl_h, 4, &[ptr_u64(&raw mut buffer_frames)])
            .return_value,
        HRESULT_S_OK
    );
    let mut guest_ptr = 0u64;
    let frames = u64::from(buffer_frames);
    let written = wasapi.invoke_com(
        render.iface_id,
        render.handle,
        3,
        &[frames, ptr_u64(&raw mut guest_ptr)],
    );
    assert_eq!(written.return_value, HRESULT_S_OK);
    assert_eq!(
        wasapi
            .invoke_com(render.iface_id, render.handle, 4, &[frames, 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(read_padding(&wasapi, cl_id, cl_h), buffer_frames);

    let Some(event) = NonZeroU64::new(0x7200 + DUP_HANDLE_OFFSET) else {
        panic!("non-zero event");
    };
    let mut expected = buffer_frames;
    for request in 1..=2 {
        listener.request_quantum();
        assert_eq!(host.wait_for_signals(event, request), request);
        expected -= WASAPI_OUTPUT_QUANTUM_FRAMES;
        assert_eq!(read_padding(&wasapi, cl_id, cl_h), expected);
    }

    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 11, &[]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(device.log.read().detached, [cl_h]);
}

#[test]
fn xaudio2_mixer_renders_exactly_one_quantum_per_device_request_and_detaches_when_drained() {
    let xaudio2 = XAudio2Module::new(Arc::new(SilentAudioSink::new()));
    let device = Arc::new(DemandingDevice::new());
    xaudio2.attach_audio_backend(Arc::clone(&device) as Arc<dyn AudioBackend>);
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
    let (source_id, listener) = device.attached_source();
    assert_eq!(source_id, MIXER_DEMAND_SOURCE_ID);

    let rendered_before_demand = device.log.read().quanta.len();
    let quantum = usize::try_from(WASAPI_OUTPUT_QUANTUM_FRAMES).unwrap_or(0);
    let mut requests = 0;
    while device.log.read().detached.is_empty() {
        requests += 1;
        listener.request_quantum();
        let expected = rendered_before_demand + requests;
        device.wait_for(|log| (log.quanta.len() >= expected).then_some(()));
        if device.log.read().quanta.iter().map(|q| q.2).sum::<usize>() == 48_000 {
            device.wait_for(|log| (!log.detached.is_empty()).then_some(()));
        }
    }

    let log = device.log.read();
    assert_eq!(log.detached, [MIXER_DEMAND_SOURCE_ID]);
    assert_eq!(log.quanta.len(), rendered_before_demand + requests);
    assert!(
        log.quanta
            .iter()
            .all(|quanta| (quanta.0, quanta.1) == (MIXER_DEMAND_SOURCE_ID, voice))
    );
    let on_demand = &log.quanta[rendered_before_demand..];
    assert!(on_demand[0].2 >= quantum);
    assert!(
        on_demand[1..on_demand.len() - 1]
            .iter()
            .all(|quanta| quanta.2 == quantum)
    );
    drop(log);
    xaudio2.shutdown();
}

#[test]
fn reissued_tick_signals_wasapi_event_without_crediting_extra_period() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let wasapi = WasapiModule::new(fallback);
    let device = Arc::new(DemandingDevice::new());
    let host = Arc::new(RecordingCarrierHost::new());
    wasapi.attach_audio_backend(Arc::clone(&device) as Arc<dyn AudioBackend>);
    wasapi.attach_carrier_host(Arc::clone(&host) as Arc<dyn CarrierHost>);

    let (_factory, _enumerator, dev) = create_default_device(&wasapi);
    let (cl_id, cl_h) = initialize_event_client(&wasapi, dev);
    let render = acquire_render_client(&wasapi, cl_id, cl_h);
    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 13, &[0x7300]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(invoke_start(&wasapi, cl_id, cl_h, 10), (HRESULT_S_OK, true));
    let (_source_id, listener) = device.attached_source();

    let mut buffer_frames = 0u32;
    assert_eq!(
        wasapi
            .invoke_com(cl_id, cl_h, 4, &[ptr_u64(&raw mut buffer_frames)])
            .return_value,
        HRESULT_S_OK
    );
    let mut guest_ptr = 0u64;
    let frames = u64::from(buffer_frames);
    assert_eq!(
        wasapi
            .invoke_com(
                render.iface_id,
                render.handle,
                3,
                &[frames, ptr_u64(&raw mut guest_ptr)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        wasapi
            .invoke_com(render.iface_id, render.handle, 4, &[frames, 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(read_padding(&wasapi, cl_id, cl_h), buffer_frames);

    let Some(event) = NonZeroU64::new(0x7300 + DUP_HANDLE_OFFSET) else {
        panic!("non-zero event");
    };
    let before_signals = host.wait_for_signals(event, 1);
    listener.request_quantum();
    let after_request = host.wait_for_signals(event, before_signals + 1);
    let expected = buffer_frames - WASAPI_OUTPUT_QUANTUM_FRAMES;
    assert_eq!(read_padding(&wasapi, cl_id, cl_h), expected);

    listener.reissue_quantum();
    assert_eq!(
        host.wait_for_signals(event, after_request + 1),
        after_request + 1
    );
    assert_eq!(read_padding(&wasapi, cl_id, cl_h), expected);

    assert_eq!(
        wasapi.invoke_com(cl_id, cl_h, 11, &[]).return_value,
        HRESULT_S_OK
    );
}

#[test]
fn non_event_wasapi_client_activates_and_deactivates_stream_on_start_stop() {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let wasapi = WasapiModule::new(fallback);
    let device = Arc::new(DemandingDevice::new());
    wasapi.attach_audio_backend(Arc::clone(&device) as Arc<dyn AudioBackend>);

    let (_factory, _enumerator, dev) = create_default_device(&wasapi);
    let iid_client = IID_IAUDIOCLIENT;
    let mut out_client: u64 = 0;
    let Some(cl_obj) = wasapi
        .invoke_com(
            ComInterfaceId::MMDevice.as_u32(),
            dev,
            3,
            &[
                ptr_u64(&raw const iid_client),
                0,
                0,
                ptr_u64(&raw mut out_client),
            ],
        )
        .created_object
    else {
        panic!("expected IAudioClient");
    };
    let mix = mix_stereo_48k_f32_extensible_bytes();
    assert_eq!(
        wasapi
            .invoke_com(
                cl_obj.iface_id,
                cl_obj.handle,
                3,
                &[
                    u64::from(AudioClientShareMode::Shared as u32),
                    0,
                    200_000,
                    0,
                    ptr_u64(mix.as_ptr()),
                    0,
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        invoke_start(&wasapi, cl_obj.iface_id, cl_obj.handle, 10),
        (HRESULT_S_OK, false)
    );
    assert_eq!(device.log.read().activated, [cl_obj.handle]);
    assert_eq!(device.log.read().deactivated, [] as [u64; 0]);

    assert_eq!(
        wasapi
            .invoke_com(cl_obj.iface_id, cl_obj.handle, 11, &[])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(device.log.read().deactivated, [cl_obj.handle]);
}

#[test]
fn xaudio2_actor_stays_on_normal_scheduling_class_for_cpu_decoding() {
    let actor = XAudio2Actor::new();
    assert_eq!(actor.scheduling_class(), ThreadSchedulingClass::Normal);
}

#[test]
fn swapping_xaudio2_backend_while_playing_moves_demand_pacing_to_new_backend() {
    let xaudio2 = XAudio2Module::new(Arc::new(SilentAudioSink::new()));
    let first = Arc::new(DemandingDevice::new());
    let second = Arc::new(DemandingDevice::new());
    xaudio2.attach_audio_backend(Arc::clone(&first) as Arc<dyn AudioBackend>);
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
    let (_source_id, first_listener) = first.attached_source();

    xaudio2.attach_audio_backend(Arc::clone(&second) as Arc<dyn AudioBackend>);
    first.wait_for(|log| (!log.detached.is_empty()).then_some(()));
    assert_eq!(first.log.read().detached, [MIXER_DEMAND_SOURCE_ID]);
    let (second_id, second_listener) = second.attached_source();
    assert_eq!(second_id, MIXER_DEMAND_SOURCE_ID);

    let first_count_before = first.log.read().quanta.len();
    first_listener.request_quantum();
    second_listener.request_quantum();
    second.wait_for(|log| (!log.quanta.is_empty()).then_some(()));
    assert_eq!(first.log.read().quanta.len(), first_count_before);
    assert!(
        second
            .log
            .read()
            .quanta
            .iter()
            .all(|q| (q.0, q.1) == (MIXER_DEMAND_SOURCE_ID, voice))
    );
    xaudio2.shutdown();
}
