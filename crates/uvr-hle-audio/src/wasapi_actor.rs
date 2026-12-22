// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use uvr_actor::{Actor, ConsistentReader, Flow, ThreadSchedulingClass};
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::AudioBackend;

use crate::error::{AudioError, HRESULT_E_INVALIDARG};
use crate::wasapi_client_state::AudioClientInner;
use crate::wasapi_cmd::{RetiredVoice, RetiredWasapiResources, WasapiCmdError, WasapiCommand};
use crate::wasapi_spatial_mix::SpatialStreamInner;
use crate::wasapi_spatial_object::SpatialObjectInner;

const WASAPI_HANDLE_PREFIX: u64 = 0x5741_0000_0000_0000;

pub(crate) struct WasapiActor {
    next_handle: u64,
    backend: ConsistentReader<Arc<dyn AudioBackend>>,
    pub(crate) shutting_down: bool,
    pub(crate) class_factories: HashSet<u64>,
    pub(crate) enumerators: HashSet<u64>,
    pub(crate) collections: HashMap<u64, u32>,
    pub(crate) devices: HashSet<u64>,
    pub(crate) property_stores: HashSet<u64>,
    pub(crate) format_enumerators: HashMap<u64, GuestBuffer>,
    pub(crate) spatial_clients: HashSet<u64>,
    pub(crate) spatial_stream_handles: HashMap<u64, u64>,
    pub(crate) spatial_streams: HashMap<u64, SpatialStreamInner>,
    pub(crate) spatial_objects: HashMap<u64, SpatialObjectInner>,
    pub(crate) audio_client_handles: HashMap<u64, u64>,
    pub(crate) render_client_handles: HashMap<u64, u64>,
    pub(crate) audio_clients: HashMap<u64, AudioClientInner>,
}

impl WasapiActor {
    pub(crate) fn new(backend: ConsistentReader<Arc<dyn AudioBackend>>) -> Self {
        Self {
            next_handle: 1,
            backend,
            shutting_down: false,
            class_factories: HashSet::new(),
            enumerators: HashSet::new(),
            collections: HashMap::new(),
            devices: HashSet::new(),
            property_stores: HashSet::new(),
            format_enumerators: HashMap::new(),
            spatial_clients: HashSet::new(),
            spatial_stream_handles: HashMap::new(),
            spatial_streams: HashMap::new(),
            spatial_objects: HashMap::new(),
            audio_client_handles: HashMap::new(),
            render_client_handles: HashMap::new(),
            audio_clients: HashMap::new(),
        }
    }

    pub(crate) fn alloc_handle(&mut self, iface: ComInterfaceId) -> u64 {
        let seq = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        WASAPI_HANDLE_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
    }

    fn has_object(&self, iface: ComInterfaceId, handle: u64) -> bool {
        match iface {
            ComInterfaceId::WasapiClassFactory => self.class_factories.contains(&handle),
            ComInterfaceId::MMDeviceEnumerator => self.enumerators.contains(&handle),
            ComInterfaceId::MMDeviceCollection => self.collections.contains_key(&handle),
            ComInterfaceId::MMDevice => self.devices.contains(&handle),
            ComInterfaceId::PropertyStore => self.property_stores.contains(&handle),
            ComInterfaceId::AudioFormatEnumerator => self.format_enumerators.contains_key(&handle),
            ComInterfaceId::SpatialAudioClient => self.spatial_clients.contains(&handle),
            ComInterfaceId::SpatialAudioObjectRenderStream => {
                self.spatial_stream_handles.contains_key(&handle)
            }
            ComInterfaceId::SpatialAudioObject => self.spatial_objects.contains_key(&handle),
            ComInterfaceId::AudioClient => self.audio_client_handles.contains_key(&handle),
            ComInterfaceId::AudioRenderClient => self.render_client_handles.contains_key(&handle),
            _ => false,
        }
    }

    fn release_com(&mut self, iface: ComInterfaceId, handle: u64) -> Option<RetiredVoice> {
        match iface {
            ComInterfaceId::WasapiClassFactory => {
                self.class_factories.retain(|&id| id != handle);
                None
            }
            ComInterfaceId::MMDeviceEnumerator => {
                self.enumerators.retain(|&id| id != handle);
                None
            }
            ComInterfaceId::MMDeviceCollection => {
                self.collections.retain(|&id, _| id != handle);
                None
            }
            ComInterfaceId::MMDevice => {
                self.devices.retain(|&id| id != handle);
                None
            }
            ComInterfaceId::PropertyStore => {
                self.property_stores.retain(|&id| id != handle);
                None
            }
            ComInterfaceId::AudioFormatEnumerator => {
                drop(self.format_enumerators.remove(&handle));
                None
            }
            ComInterfaceId::SpatialAudioClient => {
                self.spatial_clients.retain(|&id| id != handle);
                None
            }
            ComInterfaceId::SpatialAudioObjectRenderStream => self.release_spatial_stream(handle),
            ComInterfaceId::SpatialAudioObject => {
                self.release_spatial_object(handle);
                None
            }
            ComInterfaceId::AudioClient => self.release_audio_client_handle(handle, false),
            ComInterfaceId::AudioRenderClient => self.release_audio_client_handle(handle, true),
            _ => None,
        }
    }

    fn shutdown_streams_and_clients(&mut self) -> Option<RetiredWasapiResources> {
        if self.shutting_down {
            return None;
        }
        self.shutting_down = true;
        let mut voice_ids = Vec::new();
        let mut pacers = Vec::new();
        let mut events = Vec::new();
        for stream in self.spatial_streams.values_mut() {
            stream.started = false;
            if let Some(pacer) = stream.pacer.take() {
                pacers.push(pacer);
            }
            if let Some(event) = stream.event_handle.take() {
                events.push(event);
            }
            voice_ids.push(stream.voice_id);
        }
        for client in self.audio_clients.values_mut() {
            client.started = false;
            if let Some(pacer) = client.pacer.take() {
                pacers.push(pacer);
            }
            if let Some(event) = client.event_handle.take() {
                events.push(event);
            }
            voice_ids.push(client.voice_id);
        }
        Some(RetiredWasapiResources {
            voice_ids,
            pacers,
            events,
        })
    }

    fn create_enumerator(&mut self, factory_handle: u64) -> Result<u64, AudioError> {
        if !self.class_factories.contains(&factory_handle) {
            return Err(AudioError::InvalidHandle);
        }
        let h = self.alloc_handle(ComInterfaceId::MMDeviceEnumerator);
        self.enumerators
            .insert(h)
            .then_some(h)
            .ok_or(AudioError::Overflow)
    }

    fn create_collection(&mut self, enum_handle: u64, count: u32) -> Result<u64, AudioError> {
        if !self.enumerators.contains(&enum_handle) {
            return Err(AudioError::InvalidHandle);
        }
        let h = self.alloc_handle(ComInterfaceId::MMDeviceCollection);
        match self.collections.entry(h) {
            Entry::Vacant(vacant) => Ok(*vacant.insert_entry(count).key()),
            Entry::Occupied(_) => Err(AudioError::Overflow),
        }
    }

    fn create_device_from_enumerator(&mut self, enum_handle: u64) -> Result<u64, AudioError> {
        if !self.enumerators.contains(&enum_handle) {
            return Err(AudioError::InvalidHandle);
        }
        let h = self.alloc_handle(ComInterfaceId::MMDevice);
        self.devices
            .insert(h)
            .then_some(h)
            .ok_or(AudioError::Overflow)
    }

    fn collection_item(&mut self, handle: u64, index: u32) -> Result<u64, WasapiCmdError> {
        let Some(&count) = self.collections.get(&handle) else {
            return Err(AudioError::InvalidHandle.into());
        };
        if index >= count {
            return Err(WasapiCmdError::Hresult(HRESULT_E_INVALIDARG));
        }
        let h = self.alloc_handle(ComInterfaceId::MMDevice);
        self.devices
            .insert(h)
            .then_some(h)
            .ok_or_else(|| AudioError::Overflow.into())
    }

    fn activate_spatial_client(&mut self, device_handle: u64) -> Result<u64, AudioError> {
        if !self.devices.contains(&device_handle) {
            return Err(AudioError::InvalidHandle);
        }
        let h = self.alloc_handle(ComInterfaceId::SpatialAudioClient);
        self.spatial_clients
            .insert(h)
            .then_some(h)
            .ok_or(AudioError::Overflow)
    }

    fn open_property_store(&mut self, device_handle: u64) -> Result<u64, AudioError> {
        if !self.devices.contains(&device_handle) {
            return Err(AudioError::InvalidHandle);
        }
        let h = self.alloc_handle(ComInterfaceId::PropertyStore);
        self.property_stores
            .insert(h)
            .then_some(h)
            .ok_or(AudioError::Overflow)
    }
}

impl Actor for WasapiActor {
    type Message = WasapiCommand;

    fn scheduling_class(&self) -> ThreadSchedulingClass {
        ThreadSchedulingClass::Realtime
    }

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            WasapiCommand::CreateClassFactory { reply } => {
                let h = self.alloc_handle(ComInterfaceId::WasapiClassFactory);
                reply.send(
                    self.class_factories
                        .insert(h)
                        .then_some(h)
                        .ok_or(AudioError::Overflow),
                );
            }
            WasapiCommand::HasObject {
                iface,
                handle,
                reply,
            } => reply.send(self.has_object(iface, handle)),
            WasapiCommand::CreateEnumerator {
                factory_handle,
                reply,
            } => reply.send(self.create_enumerator(factory_handle)),
            WasapiCommand::CreateCollection {
                enum_handle,
                count,
                reply,
            } => reply.send(self.create_collection(enum_handle, count)),
            WasapiCommand::CreateDeviceFromEnumerator { enum_handle, reply } => {
                reply.send(self.create_device_from_enumerator(enum_handle));
            }
            WasapiCommand::CollectionCount { handle, reply } => {
                reply.send(
                    self.collections
                        .get(&handle)
                        .copied()
                        .ok_or(AudioError::InvalidHandle),
                );
            }
            WasapiCommand::CollectionItem {
                handle,
                index,
                reply,
            } => reply.send(self.collection_item(handle, index)),
            WasapiCommand::ActivateSpatialClient {
                device_handle,
                reply,
            } => reply.send(self.activate_spatial_client(device_handle)),
            WasapiCommand::ActivateAudioClient {
                device_handle,
                reply,
            } => reply.send(self.activate_audio_client(device_handle)),
            WasapiCommand::OpenPropertyStore {
                device_handle,
                reply,
            } => reply.send(self.open_property_store(device_handle)),
            WasapiCommand::CreateFormatEnumerator { fmt_buf, reply } => {
                let h = self.alloc_handle(ComInterfaceId::AudioFormatEnumerator);
                let res = match self.format_enumerators.entry(h) {
                    Entry::Vacant(vacant) => Ok(*vacant.insert_entry(fmt_buf).key()),
                    Entry::Occupied(_) => Err(AudioError::Overflow),
                };
                reply.send(res);
            }
            WasapiCommand::FormatEnumeratorAddr { handle, reply } => {
                reply.send(
                    self.format_enumerators
                        .get(&handle)
                        .map(GuestBuffer::addr)
                        .ok_or(AudioError::InvalidHandle),
                );
            }
            WasapiCommand::ReleaseCom {
                iface,
                handle,
                reply,
            } => reply.send(self.release_com(iface, handle)),
            WasapiCommand::Shutdown { reply } => reply.send(self.shutdown_streams_and_clients()),
            WasapiCommand::Client(cmd) => self.handle_client_command(cmd),
            WasapiCommand::Spatial(cmd) => self.handle_spatial_command(cmd),
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        if let Some(retired) = self.shutdown_streams_and_clients() {
            for pacer in &retired.pacers {
                pacer.shutdown();
            }
            let backend = self.backend.read();
            for voice_id in retired.voice_ids {
                if let Err(err) = backend.remove_voice(voice_id) {
                    eprintln!(
                        "uvr-hle-audio: WASAPI remove_voice on actor stop failed (0x{voice_id:x}): {err}"
                    );
                }
            }
            drop(retired.pacers);
            drop(retired.events);
        }
        self.spatial_streams.clear();
        self.audio_clients.clear();
        self.spatial_objects.clear();
        self.format_enumerators.clear();
    }
}
