// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::ptr;

use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome, GuestCallbackResult,
};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::xgameruntime::com_outcome;
use crate::xgamesave_store::GameSaveTables;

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
            drop(tables.remove_enumeration(token));
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None));
        }
        Some(Err(hr)) => {
            drop(tables.remove_enumeration(token));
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
        drop(tables.remove_enumeration(token));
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
            drop(tables.remove_enumeration(token));
            ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None))
        }
        Some(Err(hr)) => {
            drop(tables.remove_enumeration(token));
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

fn encode_cstr(text: &str) -> Box<[u8]> {
    let mut bytes = Vec::with_capacity(text.len().saturating_add(1));
    bytes.extend_from_slice(text.as_bytes());
    bytes.push(0);
    bytes.into_boxed_slice()
}

fn expose_ptr<T>(ptr: *const T) -> Result<u64, u64> {
    u64::try_from(ptr.expose_provenance()).map_err(|_| HRESULT_E_INVALIDARG)
}
