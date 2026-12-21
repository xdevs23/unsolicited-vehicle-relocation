// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::ptr;

use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome, GuestCallbackResult,
};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::xgameruntime::com_outcome;
use crate::xgamesave::XGameSaveState;
use crate::xgamesave_actor::{GameSaveCommand, GameSaveProviderCommand};
use crate::xgamesave_ops::{
    container_info_in_store, list_blob_infos_in_store, list_container_infos_in_store,
    parse_container_key,
};
use crate::xgamesave_store::GameSaveTables;
use crate::xgamesave_wire::{read_optional_utf8_cstr, read_utf8_cstr};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContainerInfoItem {
    pub(crate) name: String,
    pub(crate) display_name: String,
    pub(crate) blob_count: u32,
    pub(crate) total_size: u64,
    pub(crate) last_modified_unix: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlobInfoItem {
    pub(crate) name: String,
    pub(crate) size: u32,
}

pub(crate) enum PendingItems {
    Containers(VecDeque<ContainerInfoItem>),
    Blobs(VecDeque<BlobInfoItem>),
}

impl PendingItems {
    fn is_empty(&self) -> bool {
        match self {
            Self::Containers(items) => items.is_empty(),
            Self::Blobs(items) => items.is_empty(),
        }
    }
}

#[repr(C)]
pub(crate) struct RawContainerInfo {
    pub(crate) name: u64,
    pub(crate) display_name: u64,
    pub(crate) blob_count: u32,
    pub(crate) pad0: u32,
    pub(crate) total_size: u64,
    pub(crate) last_modified_time: i64,
    pub(crate) needs_sync: u8,
    pub(crate) pad1: [u8; 7],
}

#[repr(C)]
pub(crate) struct RawBlobInfo {
    pub(crate) name: u64,
    pub(crate) size: u32,
    pub(crate) pad0: u32,
}

struct ContainerInfoStorage {
    raw: RawContainerInfo,
    name_bytes: Box<[u8]>,
    display_name_bytes: Box<[u8]>,
}

impl ContainerInfoStorage {
    fn from_item(item: &ContainerInfoItem) -> Self {
        Self {
            raw: RawContainerInfo {
                name: 0,
                display_name: 0,
                blob_count: item.blob_count,
                pad0: 0,
                total_size: item.total_size,
                last_modified_time: item.last_modified_unix,
                needs_sync: 0,
                pad1: [0; 7],
            },
            name_bytes: encode_cstr(&item.name),
            display_name_bytes: encode_cstr(&item.display_name),
        }
    }

    fn activate(&mut self) -> Result<u64, u64> {
        self.raw.name = expose_ptr(self.name_bytes.as_ptr())?;
        self.raw.display_name = expose_ptr(self.display_name_bytes.as_ptr())?;
        expose_ptr(ptr::from_ref(&self.raw))
    }
}

struct BlobInfoStorage {
    raw: RawBlobInfo,
    name_bytes: Box<[u8]>,
}

impl BlobInfoStorage {
    fn from_item(item: &BlobInfoItem) -> Self {
        Self {
            raw: RawBlobInfo {
                name: 0,
                size: item.size,
                pad0: 0,
            },
            name_bytes: encode_cstr(&item.name),
        }
    }

    fn activate(&mut self) -> Result<u64, u64> {
        self.raw.name = expose_ptr(self.name_bytes.as_ptr())?;
        expose_ptr(ptr::from_ref(&self.raw))
    }
}

enum ActiveCallbackInfo {
    Container(Box<ContainerInfoStorage>),
    Blob(Box<BlobInfoStorage>),
}

pub(crate) struct PendingEnumeration {
    pub(crate) provider: u64,
    callback: u64,
    context: u64,
    remaining: PendingItems,
    current: Option<ActiveCallbackInfo>,
}

impl PendingEnumeration {
    fn advance(&mut self) -> Result<Option<u64>, u64> {
        self.current = None;
        match &mut self.remaining {
            PendingItems::Containers(items) => {
                let Some(item) = items.pop_front() else {
                    return Ok(None);
                };
                self.current = Some(ActiveCallbackInfo::Container(Box::new(
                    ContainerInfoStorage::from_item(&item),
                )));
            }
            PendingItems::Blobs(items) => {
                let Some(item) = items.pop_front() else {
                    return Ok(None);
                };
                self.current = Some(ActiveCallbackInfo::Blob(Box::new(
                    BlobInfoStorage::from_item(&item),
                )));
            }
        }
        match &mut self.current {
            Some(ActiveCallbackInfo::Container(storage)) => storage.activate().map(Some),
            Some(ActiveCallbackInfo::Blob(storage)) => storage.activate().map(Some),
            None => Ok(None),
        }
    }
}

pub(crate) fn begin_enumeration(
    tables: &mut GameSaveTables,
    provider: u64,
    items: PendingItems,
    callback: u64,
    context: u64,
) -> ComInvokeOutcome {
    if items.is_empty() {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None));
    }
    let token = match tables.insert_enumeration(PendingEnumeration {
        provider,
        callback,
        context,
        remaining: items,
        current: None,
    }) {
        Ok(tok) => tok,
        Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
    };
    let first_addr = match tables
        .enumeration_mut(token)
        .map(PendingEnumeration::advance)
    {
        Some(Ok(Some(addr))) => addr,
        Some(Ok(None)) => {
            tables.remove_enumeration(token);
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None));
        }
        Some(Err(hr)) => {
            tables.remove_enumeration(token);
            return ComInvokeOutcome::Completed(com_outcome(hr, None));
        }
        None => return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None)),
    };
    ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr: callback,
        args: [first_addr, context, 0, 0, 0, 0],
        continuation_token: token,
        ensure_async_worker: false,
    })
}

pub(crate) fn continue_enumeration(
    tables: &mut GameSaveTables,
    cb_res: GuestCallbackResult,
) -> ComInvokeOutcome {
    let token = cb_res.continuation_token;
    if !tables.has_enumeration(token) {
        return invalid_enum_outcome();
    }
    if cb_res.return_value.to_le_bytes()[0] == 0 {
        tables.remove_enumeration(token);
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None));
    }
    let next = tables.enumeration_mut(token).map(|pending| {
        let callback = pending.callback;
        let context = pending.context;
        pending
            .advance()
            .map(|opt| opt.map(|addr| (callback, context, addr)))
    });
    match next {
        Some(Ok(Some((callback, context, addr)))) => {
            ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
                fn_ptr: callback,
                args: [addr, context, 0, 0, 0, 0],
                continuation_token: token,
                ensure_async_worker: false,
            })
        }
        Some(Ok(None)) => {
            tables.remove_enumeration(token);
            ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None))
        }
        Some(Err(hr)) => {
            tables.remove_enumeration(token);
            ComInvokeOutcome::Completed(com_outcome(hr, None))
        }
        None => invalid_enum_outcome(),
    }
}

const fn invalid_enum_outcome() -> ComInvokeOutcome {
    ComInvokeOutcome::Completed(ComCallOutcome {
        status: ApiStatus::InvalidArgument,
        return_value: 0,
        created_object: None,
    })
}

impl XGameSaveState {
    pub(crate) fn continue_guest_callback(&self, cb_res: GuestCallbackResult) -> ComInvokeOutcome {
        match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::ContinueEnumeration {
                cb_res,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }

    pub(crate) fn enumerate_container_info_by_name(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&provider), Some(&prefix_ptr), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        // SAFETY: Guest `XGameSaveEnumerateContainerInfoByName` passes an optional NUL-terminated UTF-8 prefix C string.
        let Ok(prefix) = (unsafe { read_optional_utf8_cstr(prefix_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.enumerate_container_with_prefix(provider, prefix.as_deref(), context, callback)
    }

    pub(crate) fn get_container_info(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&provider), Some(&name_ptr), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if callback == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XGameSaveGetContainerInfo` passes a NUL-terminated UTF-8 container name C string.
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
        let item = match container_info_in_store(self.store.as_ref(), &scid, &name_key) {
            Ok(Some(item)) => item,
            Ok(None) => return ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None)),
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::BeginEnumeration {
                provider,
                items: PendingItems::Containers(VecDeque::from([item])),
                callback,
                context,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }

    pub(crate) fn enumerate_container_info(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&provider), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.enumerate_container_with_prefix(provider, None, context, callback)
    }

    fn enumerate_container_with_prefix(
        &self,
        provider: u64,
        prefix: Option<&str>,
        context: u64,
        callback: u64,
    ) -> ComInvokeOutcome {
        if callback == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let scid = match self.resolve_provider(provider) {
            Ok(scid) => scid,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        let list =
            match list_container_infos_in_store(self.store.as_ref(), &scid, prefix.unwrap_or("")) {
                Ok(list) => list,
                Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
            };
        match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::BeginEnumeration {
                provider,
                items: PendingItems::Containers(list),
                callback,
                context,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }

    pub(crate) fn enumerate_blob_info(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&container), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.enumerate_blob_with_prefix(container, None, context, callback)
    }

    pub(crate) fn enumerate_blob_info_by_name(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&container), Some(&prefix_ptr), Some(&context), Some(&callback)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        // SAFETY: Guest `XGameSaveEnumerateBlobInfoByName` passes an optional NUL-terminated UTF-8 prefix C string.
        let Ok(prefix) = (unsafe { read_optional_utf8_cstr(prefix_ptr) }) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.enumerate_blob_with_prefix(container, prefix.as_deref(), context, callback)
    }

    fn enumerate_blob_with_prefix(
        &self,
        container: u64,
        prefix: Option<&str>,
        context: u64,
        callback: u64,
    ) -> ComInvokeOutcome {
        if callback == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let loc = match self.resolve_container(container) {
            Ok(loc) => loc,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        let list = match list_blob_infos_in_store(
            self.store.as_ref(),
            &loc.scid,
            &loc.name,
            prefix.unwrap_or(""),
        ) {
            Ok(list) => list,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        match self.ask(|reply| {
            GameSaveCommand::Provider(GameSaveProviderCommand::BeginEnumeration {
                provider: loc.provider,
                items: PendingItems::Blobs(list),
                callback,
                context,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }
}

fn encode_cstr(text: &str) -> Box<[u8]> {
    let mut bytes = Vec::with_capacity(text.len().saturating_add(1));
    bytes.extend_from_slice(text.as_bytes());
    bytes.push(0);
    bytes.into_boxed_slice()
}

fn expose_ptr<T>(ptr: *const T) -> Result<u64, u64> {
    u64::try_from(ptr.expose_provenance()).map_err(|_| HRESULT_E_INVALIDARG)
}
