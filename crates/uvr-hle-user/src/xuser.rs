// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU64, Ordering};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{read_bytes, write_aligned, write_slice, write_unaligned};
use uvr_runtime_core::{ApiStatus, ComCallOutcome, ComInvokeOutcome, CreatedComObject};

use crate::error::{
    HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_NOTIMPL,
    HRESULT_E_PENDING, HRESULT_E_POINTER, HRESULT_S_OK, UserError,
};
use crate::xasync_queue::{XAsyncTaskQueueState, completion_to_outcome};
use crate::xgameruntime::{IID_IUNKNOWN_BYTES, com_outcome};

pub(crate) const API_XUSER: [u8; 16] = [
    0x77, 0xd1, 0xac, 0x01, 0xf9, 0x91, 0x63, 0x47, 0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0,
];
pub(crate) const IID_XUSER_GAMERTAG: [u8; 16] = [
    0xc0, 0xfa, 0xf4, 0xce, 0x76, 0x76, 0x94, 0x4a, 0xa1, 0x19, 0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74,
];

pub(crate) const LOCAL_USER_HANDLE: u64 = 0x1001;
pub(crate) const LOCAL_USER_LOCAL_ID: u64 = 1;
pub(crate) const LOCAL_USER_XUID: u64 = 0x0009_0000_0000_0001;
pub(crate) const LOCAL_USER_GAMERTAG: &[u8] = b"LocalPlayer\0";
const MAX_LOCAL_USERS: u32 = 4;
const USER_STATE_SIGNED_IN: u32 = 0;
const USER_AGE_GROUP_ADULT: u32 = 3;

pub(crate) struct XUserState {
    next_change_token: AtomicU64,
}

impl XUserState {
    pub(crate) fn new() -> Self {
        Self {
            next_change_token: AtomicU64::new(1),
        }
    }

    pub(crate) fn invoke_user_com<F>(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
        alloc_gamertag_handle: F,
    ) -> ComInvokeOutcome
    where
        F: FnOnce() -> Result<u64, UserError>,
    {
        match slot {
            0 => ComInvokeOutcome::Completed(query_xuser_interface(
                handle,
                args,
                alloc_gamertag_handle,
            )),
            3 => ComInvokeOutcome::Completed(duplicate_handle(args)),
            4 => ComInvokeOutcome::Completed(com_outcome(0, None)),
            5 => ComInvokeOutcome::Completed(compare_users(args)),
            6 => ComInvokeOutcome::Completed(get_max_users(args)),
            7 => add_async(args, xasync),
            8 => ComInvokeOutcome::Completed(add_result(args, xasync)),
            9 => ComInvokeOutcome::Completed(get_local_id(args)),
            10 => ComInvokeOutcome::Completed(find_user_by_local_id(args)),
            11 => ComInvokeOutcome::Completed(get_id(args)),
            12 => ComInvokeOutcome::Completed(find_user_by_id(args)),
            13 => ComInvokeOutcome::Completed(get_is_guest(args)),
            14 => ComInvokeOutcome::Completed(get_state(args)),
            15 => ComInvokeOutcome::Completed(get_gamertag(args)),
            19 => ComInvokeOutcome::Completed(get_age_group(args)),
            20 => ComInvokeOutcome::Completed(check_privilege(args)),
            21 => resolve_privilege_with_ui_async(args, xasync),
            22 => ComInvokeOutcome::Completed(resolve_privilege_with_ui_result(args, xasync)),
            33 => ComInvokeOutcome::Completed(self.register_for_change_event(args)),
            34 => ComInvokeOutcome::Completed(com_outcome(1, None)),
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }

    pub(crate) fn invoke_gamertag_com(handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => query_gamertag_interface(handle, args),
            3 => get_gamertag(args),
            _ => com_outcome(HRESULT_E_NOTIMPL, None),
        }
    }

    fn register_for_change_event(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&out_token_ptr) = args.get(3) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_token_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let mut token = self.next_change_token.fetch_add(1, Ordering::Relaxed);
        if token == 0 {
            token = self.next_change_token.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Guest `XUserRegisterForChangeEvent` passes a writable `XTaskQueueRegistrationToken *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_token_ptr, token) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }
}

fn query_xuser_interface<F>(handle: u64, args: &[u64], alloc_gamertag_handle: F) -> ComCallOutcome
where
    F: FnOnce() -> Result<u64, UserError>,
{
    let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if ppv_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    // SAFETY: Caller passes a valid `REFIID` pointer for `QueryInterface`.
    let Ok(riid) = (unsafe { read_bytes::<16>(riid_ptr) }) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if riid == API_XUSER || riid == IID_IUNKNOWN_BYTES {
        return com_outcome(
            HRESULT_S_OK,
            Some(CreatedComObject {
                iface_id: ComInterfaceId::XUserApi.as_u32(),
                handle,
                out_arg_index: 1,
                flags: 0,
            }),
        );
    }
    if riid == IID_XUSER_GAMERTAG {
        let gamertag_handle = match alloc_gamertag_handle() {
            Ok(id) => id,
            Err(err) => {
                let status = if matches!(err, UserError::StatePoisoned) {
                    ApiStatus::Fault
                } else {
                    ApiStatus::Ok
                };
                return ComCallOutcome {
                    status,
                    return_value: HRESULT_E_INVALIDARG,
                    created_object: None,
                };
            }
        };
        return com_outcome(
            HRESULT_S_OK,
            Some(CreatedComObject {
                iface_id: ComInterfaceId::XUserGamertagApi.as_u32(),
                handle: gamertag_handle,
                out_arg_index: 1,
                flags: 0,
            }),
        );
    }
    // SAFETY: Caller passes a writable `void **` out slot; clear to NULL on `E_NOINTERFACE`.
    if unsafe { write_aligned::<u64>(ppv_ptr, 0) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_E_NOINTERFACE, None)
}

fn query_gamertag_interface(handle: u64, args: &[u64]) -> ComCallOutcome {
    let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if ppv_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    // SAFETY: Caller passes a valid `REFIID` pointer for `QueryInterface`.
    let Ok(riid) = (unsafe { read_bytes::<16>(riid_ptr) }) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if riid == IID_XUSER_GAMERTAG || riid == IID_IUNKNOWN_BYTES {
        return com_outcome(
            HRESULT_S_OK,
            Some(CreatedComObject {
                iface_id: ComInterfaceId::XUserGamertagApi.as_u32(),
                handle,
                out_arg_index: 1,
                flags: 0,
            }),
        );
    }
    // SAFETY: Caller passes a writable `void **` out slot; clear to NULL on `E_NOINTERFACE`.
    if unsafe { write_aligned::<u64>(ppv_ptr, 0) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_E_NOINTERFACE, None)
}

fn duplicate_handle(args: &[u64]) -> ComCallOutcome {
    let (Some(&user), Some(&out_user)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if user == 0 || out_user == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserDuplicateHandle` passes a writable `XUserHandle *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u64>(out_user, LOCAL_USER_HANDLE) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn compare_users(args: &[u64]) -> ComCallOutcome {
    let (Some(&a), Some(&b)) = (args.first(), args.get(1)) else {
        return com_outcome(1, None);
    };
    com_outcome(u64::from(a != b), None)
}

fn get_max_users(args: &[u64]) -> ComCallOutcome {
    let Some(&out_max) = args.first() else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if out_max == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    // SAFETY: Guest `XUserGetMaxUsers` passes a writable `uint32_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u32>(out_max, MAX_LOCAL_USERS) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn add_async(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComInvokeOutcome {
    let Some(&async_ptr) = args.get(1) else {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    };
    completion_to_outcome(xasync.enqueue_async_completion(
        async_ptr,
        HRESULT_S_OK,
        LOCAL_USER_HANDLE,
        Vec::new(),
    ))
}

fn add_result(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComCallOutcome {
    let (Some(&async_ptr), Some(&out_user_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if async_ptr == 0 || out_user_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    let completed = match xasync.take_completed_async(async_ptr) {
        Ok(Some(entry)) => entry,
        Ok(None) => return com_outcome(HRESULT_E_PENDING, None),
        Err(hr) => return com_outcome(hr, None),
    };
    if completed.hr != HRESULT_S_OK {
        return com_outcome(completed.hr, None);
    }
    let user_handle = if completed.result_u64 != 0 {
        completed.result_u64
    } else {
        LOCAL_USER_HANDLE
    };
    // SAFETY: Guest `XUserAddResult` passes a writable `XUserHandle *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u64>(out_user_ptr, user_handle) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn get_local_id(args: &[u64]) -> ComCallOutcome {
    let (Some(&user), Some(&out_local_id_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if user == 0 || out_local_id_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserGetLocalId` passes a writable `XUserLocalId *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u64>(out_local_id_ptr, LOCAL_USER_LOCAL_ID) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn find_user_by_local_id(args: &[u64]) -> ComCallOutcome {
    let (Some(&local_id), Some(&out_user_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if out_user_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    if local_id != LOCAL_USER_LOCAL_ID {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserFindUserByLocalId` passes a writable `XUserHandle *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u64>(out_user_ptr, LOCAL_USER_HANDLE) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn get_id(args: &[u64]) -> ComCallOutcome {
    let (Some(&user), Some(&out_xuid_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if user == 0 || out_xuid_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserGetId` passes a writable `uint64_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u64>(out_xuid_ptr, LOCAL_USER_XUID) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn find_user_by_id(args: &[u64]) -> ComCallOutcome {
    let (Some(&xuid), Some(&out_user_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if out_user_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    if xuid != LOCAL_USER_XUID {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserFindUserById` passes a writable `XUserHandle *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u64>(out_user_ptr, LOCAL_USER_HANDLE) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn get_is_guest(args: &[u64]) -> ComCallOutcome {
    let (Some(&user), Some(&out_bool_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if user == 0 || out_bool_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserGetIsGuest` passes a writable `bool *` out pointer; `write_unaligned` validates non-null and non-overflowing bounds.
    if unsafe { write_unaligned::<u8>(out_bool_ptr, 0) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn get_state(args: &[u64]) -> ComCallOutcome {
    let (Some(&user), Some(&out_state_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if user == 0 || out_state_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserGetState` passes a writable `XUserState *` (`u32`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u32>(out_state_ptr, USER_STATE_SIGNED_IN) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn get_age_group(args: &[u64]) -> ComCallOutcome {
    let (Some(&user), Some(&out_age_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if user == 0 || out_age_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserGetAgeGroup` passes a writable `XUserAgeGroup *` (`u32`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
    if unsafe { write_aligned::<u32>(out_age_ptr, USER_AGE_GROUP_ADULT) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_S_OK, None)
}

fn check_privilege(args: &[u64]) -> ComCallOutcome {
    let (Some(&user), Some(&out_has_priv_ptr)) = (args.first(), args.get(3)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if user == 0 || out_has_priv_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    // SAFETY: Guest `XUserCheckPrivilege` passes a writable `bool *` out pointer; `write_unaligned` validates non-null and non-overflowing bounds.
    if unsafe { write_unaligned::<u8>(out_has_priv_ptr, 1) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    if let Some(&out_reason_ptr) = args.get(4)
        && out_reason_ptr != 0
    {
        // SAFETY: Guest `XUserCheckPrivilege` passes an optional writable `XUserPrivilegeDenyReason *` (`u32`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u32>(out_reason_ptr, 0) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
    }
    com_outcome(HRESULT_S_OK, None)
}

fn resolve_privilege_with_ui_async(
    args: &[u64],
    xasync: &XAsyncTaskQueueState,
) -> ComInvokeOutcome {
    let (Some(&user), Some(&async_ptr)) = (args.first(), args.get(3)) else {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    };
    if user == 0 {
        return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
    }
    completion_to_outcome(xasync.enqueue_async_completion(async_ptr, HRESULT_S_OK, 0, Vec::new()))
}

fn resolve_privilege_with_ui_result(args: &[u64], xasync: &XAsyncTaskQueueState) -> ComCallOutcome {
    let Some(&async_ptr) = args.first() else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if async_ptr == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    match xasync.take_completed_async(async_ptr) {
        Ok(Some(entry)) => com_outcome(entry.hr, None),
        Ok(None) => com_outcome(HRESULT_S_OK, None),
        Err(hr) => com_outcome(hr, None),
    }
}

fn get_gamertag(args: &[u64]) -> ComCallOutcome {
    let (Some(&user), Some(&buf_size), Some(&buf_ptr)) = (args.first(), args.get(2), args.get(3))
    else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if user == 0 {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    }
    let Ok(required) = u64::try_from(LOCAL_USER_GAMERTAG.len()) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    let out_used_ptr = args.get(4).copied().unwrap_or(0);
    if buf_size < required {
        if out_used_ptr != 0 {
            // SAFETY: Guest `XUserGetGamertag` passes an optional writable `size_t *` out pointer for required byte length; `write_aligned` validates non-null, alignment, and bounds.
            if unsafe { write_aligned::<u64>(out_used_ptr, required) }.is_err() {
                return com_outcome(HRESULT_E_POINTER, None);
            }
        }
        return com_outcome(HRESULT_E_INSUFFICIENT_BUFFER, None);
    }
    if buf_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    // SAFETY: Guest `XUserGetGamertag` passes a writable buffer of at least `buf_size >= required` bytes; `write_slice` validates non-null and non-overflowing bounds.
    if unsafe { write_slice(buf_ptr, LOCAL_USER_GAMERTAG) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    if out_used_ptr != 0 {
        // SAFETY: Guest `XUserGetGamertag` passes an optional writable `size_t *` out pointer for written byte length; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_used_ptr, required) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
    }
    com_outcome(HRESULT_S_OK, None)
}
