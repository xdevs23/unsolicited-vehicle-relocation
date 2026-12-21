// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_actor::{ActorHandle, ConsistentCell, Intake, Latest, ReplySender, spawn};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, ApiStatus, AudioBackend, AudioBackendConsumer, CallOutcome, CarrierHost,
    CarrierHostConsumer, ComCallOutcome, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    SymbolKey,
};

use crate::error::{AudioActorRole, AudioError, HRESULT_E_NOTIMPL, report_error};
use crate::wasapi_actor::WasapiActor;
use crate::wasapi_cmd::WasapiCommand;
use crate::wasapi_constants::{HRESULT_S_FALSE, MMDEVAPI_DLL_NAME};
use crate::wasapi_io::{call_hresult, com_not_impl, completed};

const fn is_wasapi_interface(iface: ComInterfaceId) -> bool {
    matches!(
        iface,
        ComInterfaceId::WasapiClassFactory
            | ComInterfaceId::MMDeviceEnumerator
            | ComInterfaceId::MMDeviceCollection
            | ComInterfaceId::MMDevice
            | ComInterfaceId::AudioFormatEnumerator
            | ComInterfaceId::SpatialAudioClient
            | ComInterfaceId::SpatialAudioObjectRenderStream
            | ComInterfaceId::SpatialAudioObject
            | ComInterfaceId::AudioClient
            | ComInterfaceId::AudioRenderClient
            | ComInterfaceId::PropertyStore
    )
}

pub(crate) struct WasapiInner {
    actor: Option<ActorHandle<WasapiCommand>>,
    backend: ConsistentCell<Arc<dyn AudioBackend>>,
    fallback: Arc<dyn AudioBackend>,
    carrier_host: Latest<Option<Arc<dyn CarrierHost>>>,
}

impl WasapiInner {
    fn new(fallback: Arc<dyn AudioBackend>) -> Self {
        let backend = ConsistentCell::new(Arc::clone(&fallback));
        let actor = match spawn(
            "uvr-wasapi",
            Intake::unbounded(),
            WasapiActor::new(backend.reader()),
        ) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to spawn wasapi actor: {err}");
                None
            }
        };
        Self {
            actor,
            backend,
            fallback,
            carrier_host: Latest::new(None),
        }
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, AudioError>
    where
        F: FnOnce(ReplySender<R>) -> WasapiCommand,
        R: Send + 'static,
    {
        let Some(actor) = &self.actor else {
            return Err(AudioError::ActorUnavailable {
                actor: AudioActorRole::Wasapi,
            });
        };
        actor
            .ask(build)
            .map_err(|source| AudioError::ActorAskFailed {
                actor: AudioActorRole::Wasapi,
                source,
            })
    }

    pub(crate) fn has_object(
        &self,
        iface: ComInterfaceId,
        handle: u64,
    ) -> Result<bool, AudioError> {
        self.ask(|reply| WasapiCommand::HasObject {
            iface,
            handle,
            reply,
        })
    }

    pub(crate) fn backend(&self) -> Arc<dyn AudioBackend> {
        Arc::clone(&self.backend.read())
    }

    pub(crate) fn carrier_host(&self) -> Option<Arc<dyn CarrierHost>> {
        self.carrier_host.load().as_ref().as_ref().map(Arc::clone)
    }

    fn shutdown_all(&self) {
        let retired = match self.ask(|reply| WasapiCommand::Shutdown { reply }) {
            Ok(retired) => retired,
            Err(err) => {
                report_error(&err);
                None
            }
        };
        if let Some(resources) = &retired {
            for pacer in &resources.pacers {
                pacer.shutdown();
            }
        }
        let prev = self
            .backend
            .modify(|cur| (Arc::clone(&self.fallback), Arc::clone(cur)));
        if let Some(resources) = retired {
            for voice_id in resources.voice_ids {
                if let Err(err) = prev.remove_voice(voice_id) {
                    eprintln!(
                        "uvr-hle-audio: WASAPI remove_voice on shutdown failed (0x{voice_id:x}): {err}"
                    );
                }
            }
            drop(resources.pacers);
            drop(resources.events);
        }
        if let Err(err) = prev.flush() {
            eprintln!("uvr-hle-audio: WASAPI audio backend flush on shutdown failed: {err}");
        }
    }
}

impl Drop for WasapiInner {
    fn drop(&mut self) {
        self.shutdown_all();
        if let Some(actor) = self.actor.take()
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-hle-audio: wasapi actor stop failed: {err}");
        }
    }
}

#[derive(Clone)]
pub(crate) struct WasapiModule {
    pub(crate) inner: Arc<WasapiInner>,
}

impl WasapiModule {
    #[must_use]
    pub(crate) fn new(fallback: Arc<dyn AudioBackend>) -> Self {
        Self {
            inner: Arc::new(WasapiInner::new(fallback)),
        }
    }
}

impl ApiModule for WasapiModule {
    fn dll_name(&self) -> &'static str {
        MMDEVAPI_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            };
        };
        match name.as_str() {
            "DllGetClassObject" => self.dll_get_class_object(args),
            "DllCanUnloadNow" => call_hresult(HRESULT_S_FALSE),
            "ActivateAudioInterfaceAsync" => call_hresult(HRESULT_E_NOTIMPL),
            _ => CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            },
        }
    }
}

impl ComDispatcher for WasapiModule {
    fn handles_interface(&self, iface_id: u32) -> bool {
        ComInterfaceId::from_u32(iface_id).is_some_and(is_wasapi_interface)
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match self.invoke_com_with_context(
            iface_id,
            handle,
            slot,
            args,
            ComInvokeContext::default(),
        ) {
            ComInvokeOutcome::Completed(outcome) => outcome,
            ComInvokeOutcome::Callback(_) => com_not_impl(),
        }
    }

    fn invoke_com_with_context(
        &self,
        iface_id: u32,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        if ctx.host_alloc_result.is_some() || ctx.guest_callback_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let Some(iface) = ComInterfaceId::from_u32(iface_id) else {
            return completed(com_not_impl());
        };
        match iface {
            ComInterfaceId::MMDevice => return self.invoke_device(handle, slot, args, ctx),
            ComInterfaceId::PropertyStore => {
                return self.invoke_property_store(handle, slot, args, ctx);
            }
            ComInterfaceId::AudioClient => {
                return self.invoke_audio_client(handle, slot, args, ctx);
            }
            ComInterfaceId::SpatialAudioObjectRenderStream => {
                return self.invoke_spatial_stream(handle, slot, args, ctx);
            }
            _ => {}
        }
        if ctx.com_alloc_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let outcome = match iface {
            ComInterfaceId::WasapiClassFactory => self.invoke_class_factory(handle, slot, args),
            ComInterfaceId::MMDeviceEnumerator => self.invoke_enumerator(handle, slot, args),
            ComInterfaceId::MMDeviceCollection => self.invoke_collection(handle, slot, args),
            ComInterfaceId::AudioFormatEnumerator => {
                self.invoke_format_enumerator(handle, slot, args)
            }
            ComInterfaceId::SpatialAudioClient => self.invoke_spatial_client(handle, slot, args),
            ComInterfaceId::SpatialAudioObject => self.invoke_spatial_object(handle, slot, args),
            ComInterfaceId::AudioRenderClient => self.invoke_render_client(handle, slot, args),
            _ => com_not_impl(),
        };
        completed(outcome)
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        let Some(iface) = ComInterfaceId::from_u32(iface_id) else {
            return;
        };
        match self.inner.ask(|reply| WasapiCommand::ReleaseCom {
            iface,
            handle,
            reply,
        }) {
            Ok(Some(retired)) => {
                if let Some(pacer) = retired.pacer {
                    pacer.shutdown();
                }
                drop(retired.event);
                let backend = self.inner.backend();
                if let Err(err) = backend.remove_voice(retired.voice_id) {
                    eprintln!("uvr-hle-audio: WASAPI remove_voice on release failed: {err}");
                }
            }
            Ok(None) => {}
            Err(err) => report_error(&err),
        }
    }

    fn shutdown(&self) {
        self.inner.shutdown_all();
    }
}

impl AudioBackendConsumer for WasapiModule {
    fn attach_audio_backend(&self, backend: Arc<dyn AudioBackend>) {
        let prev = self.inner.backend.modify(|cur| (backend, Arc::clone(cur)));
        drop(prev);
    }
}

impl CarrierHostConsumer for WasapiModule {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        if self.inner.carrier_host.publish(Some(host)) == 0 {
            eprintln!("uvr-hle-audio: wasapi carrier host version wrapped");
        }
    }
}
