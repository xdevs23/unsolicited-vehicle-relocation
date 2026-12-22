// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_FAIL};
use crate::wasapi_actor::WasapiActor;
use crate::wasapi_cmd::{
    RetiredVoice, StartCommit, StartPrep, StopPrep, WasapiCmdError, WasapiSpatialCommand,
};
use crate::wasapi_constants::{
    SPTLAUDCLNT_E_NO_MORE_OBJECTS, SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE, SPTLAUDCLNT_E_OUT_OF_ORDER,
    SPTLAUDCLNT_E_RESOURCES_INVALIDATED, SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE,
    SPTLAUDCLNT_E_STREAM_NOT_STOPPED,
};
use crate::wasapi_io::com_error;
use crate::wasapi_pacer::QuantumPacer;
use crate::wasapi_spatial_abi::AudioObjectType;
use crate::wasapi_spatial_mix::{
    begin_spatial_update_pass, count_active_dynamic, end_spatial_update_pass, has_active_static,
};
use crate::wasapi_spatial_object::SpatialObjectInner;

impl WasapiActor {
    pub(crate) fn release_spatial_stream(&mut self, handle: u64) -> Option<RetiredVoice> {
        let stream_id = self.spatial_stream_handles.remove(&handle)?;
        let should_drop = match self.spatial_streams.get_mut(&stream_id) {
            Some(stream) => {
                stream.ref_count = stream.ref_count.saturating_sub(1);
                stream.ref_count == 0
            }
            None => false,
        };
        if !should_drop {
            return None;
        }
        let mut stream = self.spatial_streams.remove(&stream_id)?;
        stream.updating = false;
        let pacer = stream.pacer.take();
        let event = stream.event_handle.take();
        for obj_handle in &stream.object_handles {
            if let Some(obj) = self.spatial_objects.get_mut(obj_handle) {
                obj.active = false;
            }
        }
        let voice_id = stream.voice_id;
        drop(stream);
        Some(RetiredVoice {
            voice_id,
            pacer,
            event,
        })
    }

    pub(crate) fn release_spatial_object(&mut self, handle: u64) {
        if let Some(obj) = self.spatial_objects.remove(&handle) {
            if let Some(stream) = self.spatial_streams.get_mut(&obj.stream_id) {
                stream.object_handles.retain(|&id| id != handle);
            }
            drop(obj);
        }
    }

    fn spatial_stream_id(&self, handle: u64) -> Result<u64, AudioError> {
        self.spatial_stream_handles
            .get(&handle)
            .copied()
            .ok_or(AudioError::InvalidHandle)
    }

    fn is_object_stream_updating(&self, stream_id: u64) -> bool {
        self.spatial_streams
            .get(&stream_id)
            .is_some_and(|s| s.updating)
    }

    pub(crate) fn handle_spatial_command(&mut self, command: WasapiSpatialCommand) {
        match command {
            WasapiSpatialCommand::ActivateStream { mut stream, reply } => {
                let handle = self.alloc_handle(ComInterfaceId::SpatialAudioObjectRenderStream);
                if self.spatial_streams.contains_key(&handle)
                    || self.spatial_stream_handles.contains_key(&handle)
                {
                    reply.send(Err(AudioError::Overflow));
                } else {
                    stream.voice_id = handle;
                    stream.ref_count = 1;
                    self.spatial_streams
                        .extend(std::iter::once((handle, stream)));
                    self.spatial_stream_handles
                        .extend(std::iter::once((handle, handle)));
                    reply.send(Ok(handle));
                }
            }
            WasapiSpatialCommand::AvailableDynamic { handle, reply } => {
                reply.send(self.spatial_stream_available_dynamic(handle));
            }
            WasapiSpatialCommand::Alias { handle, reply } => {
                reply.send(self.spatial_stream_alias(handle));
            }
            WasapiSpatialCommand::PrepareStart { handle, reply } => {
                reply.send(self.spatial_stream_prepare_start(handle));
            }
            WasapiSpatialCommand::CommitStart {
                handle,
                pacer,
                reply,
            } => reply.send(self.spatial_stream_commit_start(handle, pacer)),
            WasapiSpatialCommand::RollbackStart { handle, reply } => {
                if let Ok(stream_id) = self.spatial_stream_id(handle)
                    && let Some(stream) = self.spatial_streams.get_mut(&stream_id)
                {
                    stream.started = false;
                }
                reply.send(());
            }
            WasapiSpatialCommand::PrepareStop { handle, reply } => {
                reply.send(self.spatial_stream_prepare_stop(handle));
            }
            WasapiSpatialCommand::CommitStop { handle, reply } => {
                reply.send(self.spatial_stream_commit_stop(handle));
            }
            WasapiSpatialCommand::Reset { handle, reply } => {
                reply.send(self.spatial_stream_reset(handle));
            }
            WasapiSpatialCommand::BeginUpdate { handle, reply } => {
                reply.send(self.spatial_stream_begin_update(handle));
            }
            WasapiSpatialCommand::EndUpdate { handle, reply } => {
                reply.send(self.spatial_stream_end_update(handle));
            }
            WasapiSpatialCommand::ActivateObject {
                handle,
                obj_type,
                reply,
            } => reply.send(self.spatial_stream_activate_object(handle, obj_type)),
            WasapiSpatialCommand::ObjectGetBuffer { handle, reply } => {
                reply.send(self.spatial_object_get_buffer(handle));
            }
            WasapiSpatialCommand::ObjectSetEos {
                handle,
                frames,
                reply,
            } => reply.send(self.spatial_object_set_eos(handle, frames)),
            WasapiSpatialCommand::ObjectIsActive { handle, reply } => {
                reply.send(
                    self.spatial_objects
                        .get(&handle)
                        .map(|o| o.active)
                        .ok_or(AudioError::InvalidHandle),
                );
            }
            WasapiSpatialCommand::ObjectGetType { handle, reply } => {
                reply.send(
                    self.spatial_objects
                        .get(&handle)
                        .map(|o| o.object_type.as_u32())
                        .ok_or(AudioError::InvalidHandle),
                );
            }
            WasapiSpatialCommand::ObjectSetPosition {
                handle,
                position,
                reply,
            } => reply.send(self.spatial_object_set_position(handle, position)),
            WasapiSpatialCommand::ObjectSetVolume {
                handle,
                volume,
                reply,
            } => reply.send(self.spatial_object_set_volume(handle, volume)),
        }
    }

    fn spatial_stream_available_dynamic(&mut self, handle: u64) -> Result<u32, AudioError> {
        let stream_id = self.spatial_stream_id(handle)?;
        let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
            return Err(AudioError::InvalidHandle);
        };
        let active_dyn = count_active_dynamic(&mut stream.object_handles, &self.spatial_objects)?;
        Ok(stream.max_dynamic.saturating_sub(active_dyn))
    }

    fn spatial_stream_alias(&mut self, handle: u64) -> Result<u64, AudioError> {
        let stream_id = self.spatial_stream_id(handle)?;
        if !self.spatial_streams.contains_key(&stream_id) {
            return Err(AudioError::InvalidHandle);
        }
        let alias = self.alloc_handle(ComInterfaceId::SpatialAudioObjectRenderStream);
        let Entry::Vacant(vacant) = self.spatial_stream_handles.entry(alias) else {
            return Err(AudioError::Overflow);
        };
        let inserted = *vacant.insert_entry(stream_id).key();
        if let Some(stream) = self.spatial_streams.get_mut(&stream_id) {
            stream.ref_count = stream.ref_count.saturating_add(1);
        }
        Ok(inserted)
    }

    fn spatial_stream_prepare_start(&mut self, handle: u64) -> Result<StartPrep, WasapiCmdError> {
        if self.shutting_down {
            return Err(WasapiCmdError::Hresult(HRESULT_E_FAIL));
        }
        let stream_id = self.spatial_stream_id(handle)?;
        let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
            return Err(AudioError::InvalidHandle.into());
        };
        if let Some(ev) = stream.event_handle.as_ref().map(Arc::clone) {
            return Ok(StartPrep::NeedsPacer {
                voice_id: stream.voice_id,
                event_handle: ev,
                existing_pacer: stream.pacer.as_ref().map(Arc::clone),
            });
        }
        stream.started = true;
        Ok(StartPrep::StartedNoEvent {
            voice_id: stream.voice_id,
        })
    }

    fn spatial_stream_commit_start(
        &mut self,
        handle: u64,
        pacer: Arc<QuantumPacer>,
    ) -> Result<StartCommit, WasapiCmdError> {
        if self.shutting_down {
            return Err(WasapiCmdError::Hresult(HRESULT_E_FAIL));
        }
        let stream_id = self.spatial_stream_id(handle)?;
        let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
            return Err(AudioError::InvalidHandle.into());
        };
        let Some(event_handle) = stream.event_handle.as_ref().map(Arc::clone) else {
            return Err(WasapiCmdError::Hresult(HRESULT_E_FAIL));
        };
        let was_started = stream.started;
        stream.started = true;
        let (active_pacer, extra_pacer) = if let Some(existing) = stream.pacer.as_ref() {
            let extra = (!Arc::ptr_eq(existing, &pacer)).then_some(pacer);
            (Arc::clone(existing), extra)
        } else {
            let installed = Arc::clone(&pacer);
            stream.pacer = Some(pacer);
            (installed, None)
        };
        Ok(StartCommit {
            active_pacer,
            event_handle,
            extra_pacer,
            was_started,
        })
    }

    fn spatial_stream_prepare_stop(&mut self, handle: u64) -> Result<StopPrep, WasapiCmdError> {
        let stream_id = self.spatial_stream_id(handle)?;
        let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
            return Err(AudioError::InvalidHandle.into());
        };
        if let Some(pacer) = stream.pacer.as_ref() {
            return Ok(StopPrep::NeedsPacerStop(Arc::clone(pacer)));
        }
        stream.started = false;
        Ok(StopPrep::StoppedNoEvent {
            voice_id: stream.voice_id,
        })
    }

    fn spatial_stream_commit_stop(&mut self, handle: u64) -> Result<(), WasapiCmdError> {
        let stream_id = self.spatial_stream_id(handle)?;
        let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
            return Err(AudioError::InvalidHandle.into());
        };
        stream.started = false;
        Ok(())
    }

    fn spatial_stream_reset(&mut self, handle: u64) -> Result<u64, WasapiCmdError> {
        let stream_id = self.spatial_stream_id(handle)?;
        let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
            return Err(AudioError::InvalidHandle.into());
        };
        if stream.started {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_STREAM_NOT_STOPPED));
        }
        stream.updating = false;
        stream.object_handles.retain(|obj_handle| {
            let Some(obj) = self.spatial_objects.get_mut(obj_handle) else {
                return false;
            };
            obj.active = false;
            true
        });
        Ok(stream.voice_id)
    }

    fn spatial_stream_begin_update(&mut self, handle: u64) -> Result<(u32, u32), ComCallOutcome> {
        let stream_id = self
            .spatial_stream_id(handle)
            .map_err(|err| com_error(&err))?;
        let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
            return Err(com_error(&AudioError::InvalidHandle));
        };
        begin_spatial_update_pass(stream, &mut self.spatial_objects)
    }

    fn spatial_stream_end_update(
        &mut self,
        handle: u64,
    ) -> Result<(u64, Vec<f32>), ComCallOutcome> {
        let stream_id = self
            .spatial_stream_id(handle)
            .map_err(|err| com_error(&err))?;
        let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
            return Err(com_error(&AudioError::InvalidHandle));
        };
        let voice_id = stream.voice_id;
        let mix = end_spatial_update_pass(stream, &mut self.spatial_objects)?;
        Ok((voice_id, mix))
    }

    fn spatial_stream_activate_object(
        &mut self,
        handle: u64,
        obj_type: AudioObjectType,
    ) -> Result<u64, WasapiCmdError> {
        let stream_id = self.spatial_stream_id(handle)?;
        let (encoding, quantum_frames) = {
            let Some(stream) = self.spatial_streams.get_mut(&stream_id) else {
                return Err(AudioError::InvalidHandle.into());
            };
            if obj_type == AudioObjectType::Dynamic {
                if stream.started && !stream.updating {
                    return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_OUT_OF_ORDER));
                }
                let active_dyn =
                    count_active_dynamic(&mut stream.object_handles, &self.spatial_objects)?;
                if active_dyn >= stream.max_dynamic {
                    return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_NO_MORE_OBJECTS));
                }
            } else {
                if (stream.static_mask & obj_type.as_u32()) == 0 {
                    return Err(WasapiCmdError::Hresult(
                        SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE,
                    ));
                }
                if has_active_static(&mut stream.object_handles, &self.spatial_objects, obj_type) {
                    return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE));
                }
            }
            (stream.encoding, stream.quantum_frames)
        };
        let Ok(qframes_usize) = usize::try_from(quantum_frames) else {
            return Err(AudioError::Overflow.into());
        };
        let Some(buf_len) = qframes_usize.checked_mul(encoding.bytes_per_sample()) else {
            return Err(AudioError::Overflow.into());
        };
        let buffer = GuestBuffer::new_zeroed(buf_len).map_err(AudioError::from)?;
        let obj_handle = self.alloc_handle(ComInterfaceId::SpatialAudioObject);
        let Entry::Vacant(vacant) = self.spatial_objects.entry(obj_handle) else {
            return Err(AudioError::Overflow.into());
        };
        let obj = SpatialObjectInner {
            stream_id,
            object_type: obj_type,
            encoding,
            active: true,
            end_of_stream_frames: None,
            position: obj_type.default_position(),
            volume: 1.0,
            last_gains: None,
            buffer,
        };
        let inserted = *vacant.insert_entry(obj).key();
        if let Some(stream) = self.spatial_streams.get_mut(&stream_id) {
            stream.object_handles.push(inserted);
        }
        Ok(inserted)
    }

    fn spatial_object_get_buffer(&self, handle: u64) -> Result<(u64, u32), WasapiCmdError> {
        let obj = self
            .spatial_objects
            .get(&handle)
            .ok_or(AudioError::InvalidHandle)?;
        if !obj.active {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_RESOURCES_INVALIDATED));
        }
        if !self.is_object_stream_updating(obj.stream_id) {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_OUT_OF_ORDER));
        }
        let len_u32 = u32::try_from(obj.buffer.len()).map_err(|_| AudioError::Overflow)?;
        Ok((obj.buffer.addr(), len_u32))
    }

    fn spatial_object_set_eos(&mut self, handle: u64, frames: u32) -> Result<(), WasapiCmdError> {
        let stream_id = self
            .spatial_objects
            .get(&handle)
            .map(|o| (o.active, o.stream_id))
            .ok_or(AudioError::InvalidHandle)?;
        if !stream_id.0 {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_RESOURCES_INVALIDATED));
        }
        if !self.is_object_stream_updating(stream_id.1) {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_OUT_OF_ORDER));
        }
        if let Some(obj) = self.spatial_objects.get_mut(&handle) {
            obj.end_of_stream_frames = Some(frames);
        }
        Ok(())
    }

    fn spatial_object_set_position(
        &mut self,
        handle: u64,
        position: (f32, f32, f32),
    ) -> Result<(), WasapiCmdError> {
        let info = self
            .spatial_objects
            .get(&handle)
            .map(|o| (o.active, o.stream_id))
            .ok_or(AudioError::InvalidHandle)?;
        if !info.0 {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_RESOURCES_INVALIDATED));
        }
        if !self.is_object_stream_updating(info.1) {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_OUT_OF_ORDER));
        }
        if let Some(obj) = self.spatial_objects.get_mut(&handle) {
            obj.position = position;
        }
        Ok(())
    }

    fn spatial_object_set_volume(
        &mut self,
        handle: u64,
        volume: f32,
    ) -> Result<(), WasapiCmdError> {
        let info = self
            .spatial_objects
            .get(&handle)
            .map(|o| (o.active, o.stream_id))
            .ok_or(AudioError::InvalidHandle)?;
        if !info.0 {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_RESOURCES_INVALIDATED));
        }
        if !self.is_object_stream_updating(info.1) {
            return Err(WasapiCmdError::Hresult(SPTLAUDCLNT_E_OUT_OF_ORDER));
        }
        if let Some(obj) = self.spatial_objects.get_mut(&handle) {
            obj.volume = volume;
        }
        Ok(())
    }
}
