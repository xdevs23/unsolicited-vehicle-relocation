// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    SymbolKey,
};

use crate::error::{
    HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK,
};
use crate::xasync_queue::API_XASYNC_TASK_QUEUE;
use crate::xgameruntime::XGameRuntimeModule;
use crate::xuser::{
    API_XUSER, IID_XUSER_GAMERTAG, LOCAL_USER_GAMERTAG, LOCAL_USER_HANDLE, LOCAL_USER_LOCAL_ID,
    LOCAL_USER_XUID,
};

#[repr(C)]
struct TestAsyncBlock {
    queue: u64,
    context: u64,
    callback: u64,
    internal: [u64; 4],
}

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

fn query_api_handle(
    module: &XGameRuntimeModule,
    api_id: &[u8; 16],
    iid: &[u8; 16],
    expected_iface: ComInterfaceId,
) -> u64 {
    let mut out_ppv: u64 = 0;
    let outcome = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[
            ptr_u64(api_id.as_ptr()),
            ptr_u64(iid.as_ptr()),
            ptr_u64(&raw mut out_ppv),
        ],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    let Some(created) = outcome.created_object else {
        panic!("QueryApiImpl returned no COM object for {expected_iface:?}");
    };
    assert_eq!(created.iface_id, expected_iface.as_u32());
    created.handle
}

#[test]
fn xuser_add_async_dispatches_callback_and_resolves_user_handle() {
    let module = XGameRuntimeModule::new();
    let xasync_iface = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let xuser_iface = ComInterfaceId::XUserApi.as_u32();
    let xasync_handle = query_api_handle(
        &module,
        &API_XASYNC_TASK_QUEUE,
        &API_XASYNC_TASK_QUEUE,
        ComInterfaceId::XAsyncTaskQueueApi,
    );
    let xuser_handle = query_api_handle(&module, &API_XUSER, &API_XUSER, ComInterfaceId::XUserApi);

    let mut queue: u64 = 0;
    let create_args = [0, 0, ptr_u64(&raw mut queue)];
    assert_eq!(
        module
            .invoke_com(xasync_iface, xasync_handle, 12, &create_args)
            .return_value,
        HRESULT_S_OK
    );

    let mut async_block = TestAsyncBlock {
        queue,
        context: 0x5555,
        callback: 0x0000_7FF0_0001_0000,
        internal: [0; 4],
    };
    let async_ptr = ptr_u64(&raw mut async_block);
    assert_eq!(
        module
            .invoke_com(xuser_iface, xuser_handle, 7, &[1, async_ptr])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com_with_context(
            xasync_iface,
            xasync_handle,
            16,
            &[queue, 1, 0],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x0000_7FF0_0001_0000,
            async_ptr,
            0,
            1,
        ))
    );

    let mut user_handle: u64 = 0;
    let res_args = [async_ptr, ptr_u64(&raw mut user_handle)];
    assert_eq!(
        module
            .invoke_com(xuser_iface, xuser_handle, 8, &res_args)
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(user_handle, LOCAL_USER_HANDLE);

    let mut priv_async = TestAsyncBlock {
        queue,
        context: 0,
        callback: 0x0000_7FF0_0002_0000,
        internal: [0; 4],
    };
    let priv_ptr = ptr_u64(&raw mut priv_async);
    let priv_args = [user_handle, 0, 254, priv_ptr];
    assert_eq!(
        module
            .invoke_com(xuser_iface, xuser_handle, 21, &priv_args)
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com_with_context(
            xasync_iface,
            xasync_handle,
            16,
            &[queue, 1, 0],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x0000_7FF0_0002_0000,
            priv_ptr,
            0,
            1,
        ))
    );
    assert_eq!(
        module
            .invoke_com(xuser_iface, xuser_handle, 22, &[priv_ptr])
            .return_value,
        HRESULT_S_OK
    );
}

#[test]
fn xuser_identity_state_privilege_and_change_event_queries() {
    let module = XGameRuntimeModule::new();
    let xuser_iface = ComInterfaceId::XUserApi.as_u32();
    let xuser_handle = query_api_handle(&module, &API_XUSER, &API_XUSER, ComInterfaceId::XUserApi);

    let mut dup_user: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                3,
                &[LOCAL_USER_HANDLE, ptr_u64(&raw mut dup_user)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(dup_user, LOCAL_USER_HANDLE);
    assert_eq!(
        module
            .invoke_com(xuser_iface, xuser_handle, 5, &[LOCAL_USER_HANDLE, dup_user])
            .return_value,
        0
    );
    assert_eq!(
        module
            .invoke_com(xuser_iface, xuser_handle, 5, &[LOCAL_USER_HANDLE, 0x2002])
            .return_value,
        1
    );

    let mut max_users: u32 = 0;
    assert_eq!(
        module
            .invoke_com(xuser_iface, xuser_handle, 6, &[ptr_u64(&raw mut max_users)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(max_users, 4);

    let mut local_id: u64 = 0;
    let mut xuid: u64 = 0;
    let mut found: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                9,
                &[LOCAL_USER_HANDLE, ptr_u64(&raw mut local_id)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(local_id, LOCAL_USER_LOCAL_ID);
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                10,
                &[LOCAL_USER_LOCAL_ID, ptr_u64(&raw mut found)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(found, LOCAL_USER_HANDLE);
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                10,
                &[999, ptr_u64(&raw mut found)]
            )
            .return_value,
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                11,
                &[LOCAL_USER_HANDLE, ptr_u64(&raw mut xuid)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(xuid, LOCAL_USER_XUID);
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                12,
                &[LOCAL_USER_XUID, ptr_u64(&raw mut found)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(found, LOCAL_USER_HANDLE);
}

#[test]
fn xuser_guest_state_age_privilege_and_events() {
    let module = XGameRuntimeModule::new();
    let xuser_iface = ComInterfaceId::XUserApi.as_u32();
    let xuser_handle = query_api_handle(&module, &API_XUSER, &API_XUSER, ComInterfaceId::XUserApi);

    let mut is_guest: u8 = 1;
    let mut state: u32 = 99;
    let mut age_group: u32 = 0;
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                13,
                &[LOCAL_USER_HANDLE, ptr_u64(&raw mut is_guest)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(is_guest, 0);
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                14,
                &[LOCAL_USER_HANDLE, ptr_u64(&raw mut state)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(state, 0);
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                19,
                &[LOCAL_USER_HANDLE, ptr_u64(&raw mut age_group)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(age_group, 3);

    let mut has_priv: u8 = 0;
    let mut deny_reason: u32 = 99;
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                20,
                &[
                    LOCAL_USER_HANDLE,
                    0,
                    254,
                    ptr_u64(&raw mut has_priv),
                    ptr_u64(&raw mut deny_reason),
                ]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(has_priv, 1);
    assert_eq!(deny_reason, 0);

    let mut tok1: u64 = 0;
    let mut tok2: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                33,
                &[0, 0, 0x1000, ptr_u64(&raw mut tok1)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                33,
                &[0, 0, 0x1000, ptr_u64(&raw mut tok2)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert!(tok1 >= 1 && tok2 > tok1);
    assert_eq!(
        module
            .invoke_com(xuser_iface, xuser_handle, 34, &[tok1, 1])
            .return_value,
        1
    );
}

#[test]
fn xuser_gamertag_via_query_interface_and_query_api_impl() {
    let module = XGameRuntimeModule::new();
    let xuser_iface = ComInterfaceId::XUserApi.as_u32();
    let xtag_iface = ComInterfaceId::XUserGamertagApi.as_u32();
    let xuser_handle = query_api_handle(&module, &API_XUSER, &API_XUSER, ComInterfaceId::XUserApi);

    let mut qi_out: u64 = 0;
    let qi_tag = module.invoke_com(
        xuser_iface,
        xuser_handle,
        0,
        &[
            ptr_u64(IID_XUSER_GAMERTAG.as_ptr()),
            ptr_u64(&raw mut qi_out),
        ],
    );
    assert_eq!(qi_tag.return_value, HRESULT_S_OK);
    let Some(tag_obj) = qi_tag.created_object else {
        panic!("QueryInterface(IID_XUSER_GAMERTAG) returned no COM object");
    };
    assert_eq!(tag_obj.iface_id, xtag_iface);
    assert_ne!(tag_obj.handle, xuser_handle);

    let mut small_buf = [0u8; 4];
    let mut used: u64 = 0;
    let small_args = [
        LOCAL_USER_HANDLE,
        0,
        4,
        ptr_u64(small_buf.as_mut_ptr()),
        ptr_u64(&raw mut used),
    ];
    assert_eq!(
        module
            .invoke_com(xtag_iface, tag_obj.handle, 3, &small_args)
            .return_value,
        HRESULT_E_INSUFFICIENT_BUFFER
    );
    assert_eq!(used, 12);

    let mut tag_buf = [0u8; 32];
    used = 0;
    let ok_args = [
        LOCAL_USER_HANDLE,
        0,
        32,
        ptr_u64(tag_buf.as_mut_ptr()),
        ptr_u64(&raw mut used),
    ];
    assert_eq!(
        module
            .invoke_com(xtag_iface, tag_obj.handle, 3, &ok_args)
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(used, 12);
    assert_eq!(&tag_buf[..12], LOCAL_USER_GAMERTAG);

    let bad_iid = [0xAAu8; 16];
    qi_out = 0xDEAD_BEEF;
    assert_eq!(
        module
            .invoke_com(
                xtag_iface,
                tag_obj.handle,
                0,
                &[ptr_u64(bad_iid.as_ptr()), ptr_u64(&raw mut qi_out)]
            )
            .return_value,
        HRESULT_E_NOINTERFACE
    );
    assert_eq!(qi_out, 0);

    module.release_com(xtag_iface, tag_obj.handle);
    let mut state: u32 = 99;
    assert_eq!(
        module
            .invoke_com(
                xuser_iface,
                xuser_handle,
                14,
                &[LOCAL_USER_HANDLE, ptr_u64(&raw mut state)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(state, 0);

    let direct_tag = query_api_handle(
        &module,
        &API_XUSER,
        &IID_XUSER_GAMERTAG,
        ComInterfaceId::XUserGamertagApi,
    );
    let direct_args = [LOCAL_USER_HANDLE, 0, 32, ptr_u64(tag_buf.as_mut_ptr()), 0];
    assert_eq!(
        module
            .invoke_com(xtag_iface, direct_tag, 3, &direct_args)
            .return_value,
        HRESULT_S_OK
    );
}
