// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;
use uvr_bridge_abi::{BridgeOp, BridgeStatus, GuestClockBlock, GuestClockRegisterArgs};
use uvr_runtime_core::{
    CompileStallGuard, GuestClock, GuestClockStallReason, feature_enabled_for_disable_env,
};

use crate::bridge::uvr_runtime_dispatch;
use crate::guest_clock::{
    CARRIER_GUEST_CLOCK, CarrierGuestClock, GuestClockCounters, GuestClockTotals,
    RuntimeGuestClock, boottime_ticks,
};
use crate::tests::{addr_u64, lock_runtime_tests};
use crate::tests_monitor::{parse_json, snapshot_checked, start_monitor};

const TICKS_PER_MS: u64 = 10_000;

fn enter_compile(clock: &Arc<RuntimeGuestClock>) -> CompileStallGuard {
    CompileStallGuard::enter(
        Arc::clone(clock) as Arc<dyn GuestClock>,
        GuestClockStallReason::PipelineCompile,
    )
}

fn untouched(block: &GuestClockBlock) -> bool {
    let segment = block.current_segment();
    block.active_gen.load(Ordering::Acquire) == 0
        && segment.base_raw == 0
        && segment.base_guest == 0
        && !segment.stall_active
}

#[test]
fn enabled_clock_withholds_guest_time_and_releases_on_stack_unwind() {
    static RAW: AtomicU64 = AtomicU64::new(1_000 * TICKS_PER_MS);
    static BLOCK: GuestClockBlock = GuestClockBlock::new();
    let advance_ms = |ms: u64| RAW.fetch_add(ms * TICKS_PER_MS, Ordering::Relaxed);

    let carrier = CarrierGuestClock::new();
    assert!(carrier.is_dilation_available(true));
    assert!(carrier.register(&BLOCK, true));
    let counters = Arc::new(GuestClockCounters::default());
    let clock = Arc::new(RuntimeGuestClock::new(
        &carrier,
        true,
        Arc::clone(&counters),
        || RAW.load(Ordering::Relaxed),
    ));

    let outer = enter_compile(&clock);
    let inner = enter_compile(&clock);
    assert_eq!(advance_ms(210), 1_000 * TICKS_PER_MS);
    assert_eq!(
        counters.snapshot(),
        GuestClockTotals {
            compile_stall_ms: 210,
            guest_clock_withheld_ms: 150,
        }
    );
    drop(outer);
    assert_eq!(
        counters.snapshot(),
        GuestClockTotals {
            compile_stall_ms: 210,
            guest_clock_withheld_ms: 150,
        }
    );
    drop(inner);
    assert_eq!(
        counters.snapshot(),
        GuestClockTotals {
            compile_stall_ms: 210,
            guest_clock_withheld_ms: 150,
        }
    );
    assert_eq!(BLOCK.current_segment().base_guest, 1_060 * TICKS_PER_MS);

    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let guard = enter_compile(&clock);
        assert_eq!(advance_ms(50), 1_210 * TICKS_PER_MS);
        assert!(BLOCK.is_stall_active());
        assert!(
            !BLOCK.is_stall_active(),
            "unwind must drop CompileStallGuard on stack"
        );
        drop(guard);
    }));
    assert!(unwound.is_err());
    assert_eq!(BLOCK.scope_depth.load(Ordering::Relaxed), 0);
    assert!(!BLOCK.is_stall_active());
    assert_eq!(
        counters.snapshot(),
        GuestClockTotals {
            compile_stall_ms: 260,
            guest_clock_withheld_ms: 150,
        }
    );
}

#[test]
fn disabled_or_uncommitted_clock_never_touches_guest_time_or_picks_up_stale_block() {
    static RAW: AtomicU64 = AtomicU64::new(0);
    static BLOCK: GuestClockBlock = GuestClockBlock::new();

    let carrier = CarrierGuestClock::new();
    assert!(carrier.is_dilation_available(true));
    assert!(carrier.get().is_none());

    let counters_uncommitted = Arc::new(GuestClockCounters::default());
    let clock_uncommitted = Arc::new(RuntimeGuestClock::new(
        &carrier,
        true,
        Arc::clone(&counters_uncommitted),
        || RAW.load(Ordering::Relaxed),
    ));
    let guard = enter_compile(&clock_uncommitted);
    RAW.store(370 * TICKS_PER_MS, Ordering::Relaxed);
    assert_eq!(
        counters_uncommitted.snapshot(),
        GuestClockTotals {
            compile_stall_ms: 370,
            guest_clock_withheld_ms: 0,
        }
    );
    drop(guard);
    assert!(untouched(&BLOCK));
    assert_eq!(
        counters_uncommitted.snapshot(),
        GuestClockTotals {
            compile_stall_ms: 370,
            guest_clock_withheld_ms: 0,
        }
    );

    assert!(carrier.register(&BLOCK, true));
    assert!(!carrier.register(&BLOCK, feature_enabled_for_disable_env(Some("1"))));
    assert!(carrier.get().is_none());

    let counters_disabled = Arc::new(GuestClockCounters::default());
    let clock_disabled = Arc::new(RuntimeGuestClock::new(
        &carrier,
        true,
        Arc::clone(&counters_disabled),
        || RAW.load(Ordering::Relaxed),
    ));
    let guard = enter_compile(&clock_disabled);
    RAW.store(2_370 * TICKS_PER_MS, Ordering::Relaxed);
    drop(guard);

    assert!(untouched(&BLOCK));
    assert_eq!(
        counters_disabled.snapshot(),
        GuestClockTotals {
            compile_stall_ms: 2_000,
            guest_clock_withheld_ms: 0,
        }
    );

    assert!(carrier.register(&BLOCK, true));
    let counters_env_off = Arc::new(GuestClockCounters::default());
    let clock_env_off = Arc::new(RuntimeGuestClock::new(
        &carrier,
        false,
        Arc::clone(&counters_env_off),
        || RAW.load(Ordering::Relaxed),
    ));
    let guard = enter_compile(&clock_env_off);
    RAW.store(3_370 * TICKS_PER_MS, Ordering::Relaxed);
    drop(guard);
    assert!(untouched(&BLOCK));
    assert_eq!(
        counters_env_off.snapshot(),
        GuestClockTotals {
            compile_stall_ms: 1_000,
            guest_clock_withheld_ms: 0,
        }
    );
}

#[test]
fn boottime_ticks_never_step_backwards() {
    let mut previous = boottime_ticks();
    assert!(previous > 0);
    for _ in 0..10_000 {
        let current = boottime_ticks();
        assert!(current >= previous);
        previous = current;
    }
}

#[test]
fn monitor_metrics_report_live_and_final_guest_clock_totals_without_double_counting() {
    #[derive(Debug, PartialEq, Eq, Deserialize)]
    struct WireGuestClock {
        compile_stall_ms: u64,
        guest_clock_withheld_ms: u64,
    }
    static RAW: AtomicU64 = AtomicU64::new(0);
    static BLOCK: GuestClockBlock = GuestClockBlock::new();

    let guard = lock_runtime_tests();
    let monitor = start_monitor(None, None);
    let carrier = CarrierGuestClock::new();
    assert!(carrier.register(&BLOCK, true));
    let clock = Arc::new(RuntimeGuestClock::new(
        &carrier,
        true,
        monitor.client.guest_clock_counters(),
        || RAW.load(Ordering::Relaxed),
    ));
    let read_wire = || {
        let line = match serde_json::to_string(&snapshot_checked(&monitor, &mut None)) {
            Ok(line) => line,
            Err(err) => panic!("metrics snapshot serialization failed: {err}"),
        };
        parse_json::<WireGuestClock>(&line)
    };

    let stall = enter_compile(&clock);
    RAW.store(210 * TICKS_PER_MS, Ordering::Relaxed);
    assert_eq!(
        read_wire(),
        WireGuestClock {
            compile_stall_ms: 210,
            guest_clock_withheld_ms: 150,
        }
    );
    RAW.store(370 * TICKS_PER_MS, Ordering::Relaxed);
    assert_eq!(
        read_wire(),
        WireGuestClock {
            compile_stall_ms: 370,
            guest_clock_withheld_ms: 300,
        }
    );
    drop(stall);
    assert_eq!(
        read_wire(),
        WireGuestClock {
            compile_stall_ms: 370,
            guest_clock_withheld_ms: 300,
        }
    );
    monitor.shutdown();
    drop(guard);
}

fn register_block(block_ptr: u64) -> (i32, GuestClockRegisterArgs) {
    let mut args = GuestClockRegisterArgs {
        block_ptr,
        dilation_enabled: 7,
        status: 7,
    };
    // SAFETY: `args` is a valid aligned stack-owned packet for this synchronous call, and every caller in this module passes an address that is zero, misaligned, or a `static` block.
    let status = unsafe {
        uvr_runtime_dispatch(
            BridgeOp::RegisterGuestClock.as_u32(),
            (&raw mut args).cast::<c_void>(),
        )
    };
    (status, args)
}

#[test]
fn register_op_supports_two_step_query_and_commit_handshake() {
    static BLOCK: GuestClockBlock = GuestClockBlock::new();
    static OTHER_BLOCK: GuestClockBlock = GuestClockBlock::new();
    let guard = lock_runtime_tests();
    // SAFETY: `Shutdown` ignores `args` and clears prior test registrations.
    let reset_status =
        unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
    assert_eq!(reset_status, BridgeStatus::Success.code());
    let block_addr = addr_u64((&raw const BLOCK).cast::<u8>());

    // SAFETY: Null is rejected before any dereference.
    let null_status =
        unsafe { uvr_runtime_dispatch(BridgeOp::RegisterGuestClock.as_u32(), ptr::null_mut()) };
    assert_eq!(null_status, BridgeStatus::InvalidParameter.code());

    let (query_status, query_args) = register_block(0);
    assert_eq!(query_status, BridgeStatus::Success.code());
    assert_eq!((query_args.status, query_args.dilation_enabled), (0, 1));
    assert!(CARRIER_GUEST_CLOCK.get().is_none());

    let (misaligned_status, misaligned_args) = register_block(block_addr + 8);
    assert_eq!(misaligned_status, BridgeStatus::InvalidParameter.code());
    assert_eq!(misaligned_args.status, misaligned_status);
    assert_eq!(misaligned_args.dilation_enabled, 0);
    assert!(CARRIER_GUEST_CLOCK.get().is_none());

    let (status, args) = register_block(block_addr);
    assert_eq!(status, BridgeStatus::Success.code());
    assert_eq!((args.status, args.dilation_enabled), (status, 1));
    assert!(CARRIER_GUEST_CLOCK.get().is_some());

    let (post_query_status, post_query_args) = register_block(0);
    assert_eq!(post_query_status, BridgeStatus::Success.code());
    assert_eq!(post_query_args.dilation_enabled, 0);

    let other_addr = addr_u64((&raw const OTHER_BLOCK).cast::<u8>());
    let (other_status, other_args) = register_block(other_addr);
    assert_eq!(other_status, BridgeStatus::Success.code());
    assert_eq!(other_args.dilation_enabled, 0);

    // SAFETY: `Shutdown` ignores `args` and clears test registration state.
    let cleanup_status =
        unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
    assert_eq!(cleanup_status, BridgeStatus::Success.code());
    assert!(CARRIER_GUEST_CLOCK.get().is_none());
    drop(guard);
}
