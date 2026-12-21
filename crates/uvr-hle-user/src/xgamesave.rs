// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::{ActorHandle, ConsistentCell, Intake, ReplySender, spawn};
use uvr_guest_mem::write_aligned;
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome, TelemetrySink};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::xasync_queue::{XAsyncTaskQueueState, completion_to_outcome, fault_outcome};
use crate::xgameruntime::com_outcome;
use crate::xgamesave_actor::{GameSaveActor, GameSaveCommand, GameSaveProviderCommand};
use crate::xgamesave_ops::{
    ContainerLocation, delete_container_in_store, open_default_store, parse_container_key,
    remaining_quota_in_store,
};
use crate::xgamesave_repo::{SaveKey, SaveStore};
use crate::xgamesave_wire::{query_xgamesave_interface, read_utf8_cstr};
use crate::xgr_wire::{take_async_status, take_async_u64};

pub(crate) const API_XGAMESAVE: [u8; 16] = [
    0x58, 0x3f, 0x4c, 0x70, 0x29, 0xe6, 0xc2, 0x4c, 0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2,
];
pub(crate) const IID_XGAMESAVE: [u8; 16] = [
    0xaf, 0xf3, 0xff, 0x1b, 0x4a, 0xf1, 0xa3, 0x40, 0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9,
];

fn spawn_gamesave_actor() -> Option<ActorHandle<GameSaveCommand>> {
    match spawn("uvr-xgamesave", Intake::unbounded(), GameSaveActor::new()) {
        Ok(handle) => Some(handle),
        Err(err) => {
            eprintln!("uvr-hle-user: failed to spawn xgamesave actor: {err}");
            None
        }
    }
}

pub(crate) struct XGameSaveState {
    actor: ConsistentCell<Option<ActorHandle<GameSaveCommand>>>,
    pub(crate) store: Arc<dyn SaveStore>,
    pub(crate) telemetry: ConsistentCell<Option<Arc<dyn TelemetrySink>>>,
}

impl Drop for XGameSaveState {
    fn drop(&mut self) {
        if let Some(actor) = self.actor.read().as_ref()
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-hle-user: xgamesave actor stop failed: {err}");
        }
    }
}

impl XGameSaveState {
    pub(crate) fn new(telemetry: ConsistentCell<Option<Arc<dyn TelemetrySink>>>) -> Self {
        Self {
            actor: ConsistentCell::new(spawn_gamesave_actor()),
            store: open_default_store(),
            telemetry,
        }
    }

    fn ensure_actor(&self) -> Result<ActorHandle<GameSaveCommand>, ComCallOutcome> {
        if let Some(handle) = self.actor.read().as_ref() {
            return Ok(handle.clone());
        }
        self.actor.modify(|current| {
            if let Some(handle) = current {
                return (Some(handle.clone()), Ok(handle.clone()));
            }
            match spawn_gamesave_actor() {
                Some(handle) => (Some(handle.clone()), Ok(handle)),
                None => (None, Err(fault_outcome())),
            }
        })
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, ComCallOutcome>
    where
        F: FnOnce(ReplySender<R>) -> GameSaveCommand,
        R: Send + 'static,
    {
        let actor = self.ensure_actor()?;
        actor.ask(build).map_err(|err| {
            eprintln!("uvr-hle-user: xgamesave actor ask failed: {err}");
            fault_outcome()
        })
    }

    pub(crate) fn tell(&self, command: GameSaveCommand) {
        match self.ensure_actor() {
            Ok(actor) => {
                if let Err(err) = actor.tell(command) {
                    eprintln!("uvr-hle-user: xgamesave actor tell failed: {err}");
                }
            }
            Err(_) => {
                eprintln!("uvr-hle-user: xgamesave actor unavailable for tell command");
            }
        }
    }

    pub(crate) fn resolve_provider(&self, provider: u64) -> Result<SaveKey, ComCallOutcome> {
        match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::ResolveProvider { provider, reply })
        }) {
            Ok(Ok(scid)) => Ok(scid),
            Ok(Err(hr)) => Err(com_outcome(hr, None)),
            Err(fault) => Err(fault),
        }
    }

    pub(crate) fn resolve_container(
        &self,
        container: u64,
    ) -> Result<ContainerLocation, ComCallOutcome> {
        match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::ResolveContainer {
                container,
                reply,
            })
        }) {
            Ok(Ok(loc)) => Ok(loc),
            Ok(Err(hr)) => Err(com_outcome(hr, None)),
            Err(fault) => Err(fault),
        }
    }

    pub(crate) fn invoke_com(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        match slot {
            0 => ComInvokeOutcome::Completed(query_xgamesave_interface(handle, args)),
            3 => ComInvokeOutcome::Completed(self.initialize_provider(args)),
            4 => self.initialize_provider_async(args, xasync),
            5 | 9 => ComInvokeOutcome::Completed(take_async_u64(args, xasync)),
            6 => ComInvokeOutcome::Completed(self.close_provider(args)),
            7 => ComInvokeOutcome::Completed(self.get_remaining_quota(args)),
            8 => self.get_remaining_quota_async(args, xasync),
            10 => ComInvokeOutcome::Completed(self.delete_container(args)),
            11 => self.delete_container_async(args, xasync),
            12 | 29 => ComInvokeOutcome::Completed(take_async_status(args, xasync)),
            13 => self.get_container_info(args),
            14 => self.enumerate_container_info(args),
            15 => self.enumerate_container_info_by_name(args),
            16 => ComInvokeOutcome::Completed(self.create_container(args)),
            17 => ComInvokeOutcome::Completed(self.close_container(args)),
            18 => self.enumerate_blob_info(args),
            19 => self.enumerate_blob_info_by_name(args),
            20 => ComInvokeOutcome::Completed(self.read_blob_data(args)),
            21 => self.read_blob_data_async(args, xasync),
            22 => ComInvokeOutcome::Completed(self.read_blob_data_result(args, xasync)),
            23 => ComInvokeOutcome::Completed(self.create_update(args)),
            24 => ComInvokeOutcome::Completed(self.close_update(args)),
            25 => ComInvokeOutcome::Completed(self.submit_blob_write(args)),
            26 => ComInvokeOutcome::Completed(self.submit_blob_delete(args)),
            27 => ComInvokeOutcome::Completed(self.submit_update(args)),
            28 => self.submit_update_async(args, xasync),
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }

    fn initialize_provider(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&user), Some(&scid_ptr), Some(&out_provider)) =
            (args.first(), args.get(1), args.get(3))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if user == 0 || scid_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        if out_provider == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XGameSaveInitializeProvider` passes a NUL-terminated UTF-8 `configurationId` C string.
        let Ok(scid) = (unsafe { read_utf8_cstr(scid_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let provider_handle = match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::OpenProvider { scid, reply })
        }) {
            Ok(Ok(id)) => id,
            Ok(Err(hr)) => return com_outcome(hr, None),
            Err(fault) => return fault,
        };
        // SAFETY: Guest `XGameSaveInitializeProvider` passes a writable `XGameSaveProviderHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_provider, provider_handle) }.is_err() {
            if let Err(fault) = self.ask(|reply| {
                GameSaveCommand::Provider(GameSaveProviderCommand::CloseProvider {
                    provider: provider_handle,
                    reply,
                })
            }) {
                return fault;
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn initialize_provider_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&user), Some(&scid_ptr), Some(&async_ptr)) =
            (args.first(), args.get(1), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if user == 0 || scid_ptr == 0 || async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XGameSaveInitializeProviderAsync` passes a NUL-terminated UTF-8 `configurationId` C string.
        let Ok(scid) = (unsafe { read_utf8_cstr(scid_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let provider_handle = match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::OpenProvider { scid, reply })
        }) {
            Ok(Ok(id)) => id,
            Ok(Err(hr)) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
            Err(fault) => return ComInvokeOutcome::Completed(fault),
        };
        let res =
            xasync.enqueue_async_completion(async_ptr, HRESULT_S_OK, provider_handle, Vec::new());
        if res.is_err()
            && let Err(fault) = self.ask(|reply| {
                GameSaveCommand::Provider(GameSaveProviderCommand::CloseProvider {
                    provider: provider_handle,
                    reply,
                })
            })
        {
            return ComInvokeOutcome::Completed(fault);
        }
        completion_to_outcome(res)
    }

    fn close_provider(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&provider) = args.first()
            && provider != 0
            && let Err(fault) = self.ask(|reply| {
                GameSaveCommand::Provider(GameSaveProviderCommand::CloseProvider {
                    provider,
                    reply,
                })
            })
        {
            return fault;
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn get_remaining_quota(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&provider), Some(&out_quota)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_quota == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let scid = match self.resolve_provider(provider) {
            Ok(scid) => scid,
            Err(outcome) => return outcome,
        };
        let quota = match remaining_quota_in_store(self.store.as_ref(), &scid) {
            Ok(val) => val,
            Err(hr) => return com_outcome(hr, None),
        };
        // SAFETY: Guest `XGameSaveGetRemainingQuota` passes a writable `int64_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<i64>(out_quota, quota) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn get_remaining_quota_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&provider), Some(&async_ptr)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let scid = match self.resolve_provider(provider) {
            Ok(scid) => scid,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        let quota = match remaining_quota_in_store(self.store.as_ref(), &scid) {
            Ok(val) => val,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        completion_to_outcome(xasync.enqueue_async_completion(
            async_ptr,
            HRESULT_S_OK,
            quota.cast_unsigned(),
            Vec::new(),
        ))
    }

    fn delete_container(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&provider), Some(&name_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XGameSaveDeleteContainer` passes a NUL-terminated UTF-8 container name C string.
        let Ok(name) = (unsafe { read_utf8_cstr(name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let name_key = match parse_container_key(name) {
            Ok(key) => key,
            Err(hr) => return com_outcome(hr, None),
        };
        let scid = match self.resolve_provider(provider) {
            Ok(scid) => scid,
            Err(outcome) => return outcome,
        };
        match delete_container_in_store(self.store.as_ref(), &scid, &name_key) {
            Ok(()) => com_outcome(HRESULT_S_OK, None),
            Err(hr) => com_outcome(hr, None),
        }
    }

    fn delete_container_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&provider), Some(&name_ptr), Some(&async_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XGameSaveDeleteContainerAsync` passes a NUL-terminated UTF-8 container name C string.
        let Ok(name) = (unsafe { read_utf8_cstr(name_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let name_key = match parse_container_key(name) {
            Ok(key) => key,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        let scid = match self.resolve_provider(provider) {
            Ok(scid) => scid,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        if let Err(err_hr) = delete_container_in_store(self.store.as_ref(), &scid, &name_key) {
            return ComInvokeOutcome::Completed(com_outcome(err_hr, None));
        }
        completion_to_outcome(xasync.enqueue_async_completion(
            async_ptr,
            HRESULT_S_OK,
            0,
            Vec::new(),
        ))
    }

    fn create_container(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&provider), Some(&name_ptr), Some(&out_container)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_container == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XGameSaveCreateContainer` passes a NUL-terminated UTF-8 container name C string.
        let Ok(name) = (unsafe { read_utf8_cstr(name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let container_handle = match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::CreateContainer {
                provider,
                name,
                reply,
            })
        }) {
            Ok(Ok(id)) => id,
            Ok(Err(hr)) => return com_outcome(hr, None),
            Err(fault) => return fault,
        };
        // SAFETY: Guest `XGameSaveCreateContainer` passes a writable `XGameSaveContainerHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_container, container_handle) }.is_err() {
            if let Err(fault) = self.ask(|reply| {
                GameSaveCommand::Provider(GameSaveProviderCommand::CloseContainer {
                    container: container_handle,
                    reply,
                })
            }) {
                return fault;
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn close_container(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&container) = args.first()
            && container != 0
            && let Err(fault) = self.ask(|reply| {
                GameSaveCommand::Provider(GameSaveProviderCommand::CloseContainer {
                    container,
                    reply,
                })
            })
        {
            return fault;
        }
        com_outcome(HRESULT_S_OK, None)
    }
}
