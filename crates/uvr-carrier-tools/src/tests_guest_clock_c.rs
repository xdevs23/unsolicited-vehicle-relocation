// SPDX-License-Identifier: MIT

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::carrier_gen::render_carrier_c;
use crate::guest_clock_gen::{append_guest_clock_reader, append_guest_clock_types};
use crate::guest_clock_import_gen::append_clock_redirects;
use crate::guest_clock_sleep_gen::append_guest_clock_sleep;

static C_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = C_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "uvr-carrier-c-test-{label}-{}-{seq}",
            std::process::id()
        ));
        if let Err(err) = fs::create_dir_all(&root) {
            panic!("failed to create temp dir {}: {err}", root.display());
        }
        Self { root }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!("failed to remove temp dir {}: {err}", self.root.display());
        }
    }
}

#[test]
fn carrier_c_uses_two_step_guest_clock_handshake_and_subdirectory_matching() {
    let carrier_c = match render_carrier_c() {
        Ok(src) => src,
        Err(err) => panic!("render_carrier_c failed: {err}"),
    };
    assert!(
        carrier_c.contains(
            "if (uvr_query_guest_clock_enabled() && uvr_install_guest_clock(hinst, ntdll))"
        )
    );
    assert!(carrier_c.contains("(void)uvr_commit_guest_clock();"));
    assert!(carrier_c.contains("UVR_GET_MODULE_HANDLE_EX_FLAG_PIN"));
    assert!(carrier_c.contains("LdrUnregisterDllNotification"));
    assert!(carrier_c.contains("uvr_is_under_directory("));
    assert!(carrier_c.contains("uvr_guest_clock_publish_monotonic("));
    assert!(!carrier_c.contains("__builtin_ia32_pause"));
}

const C_FAKE_WIN32: &str = "#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define __stdcall
#define __declspec(x)
typedef int BOOL;
typedef uint32_t DWORD;
typedef void *HMODULE;
typedef void *FARPROC;

static int64_t g_fake_raw_qpc = 0;

BOOL QueryPerformanceCounter(int64_t *out_ticks) {
    *out_ticks = g_fake_raw_qpc;
    return 1;
}
";

const C_PUBLISH_SLOT: &str = "
static void publish_slot(uint64_t epoch, uint64_t base_raw, uint64_t base_guest, uint32_t stall_active) {
    struct uvr_guest_clock_epoch_slot *slot = &g_guest_clock.slots[epoch & 3u];
    __atomic_store_n(&slot->slot_gen, epoch, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_store_n(&slot->base_raw, base_raw, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->base_guest, base_guest, __ATOMIC_RELAXED);
    __atomic_store_n(&slot->stall_active, stall_active, __ATOMIC_RELAXED);
    __atomic_store_n(&g_guest_clock.active_gen, epoch, __ATOMIC_RELEASE);
}
";

fn render_c_reader() -> String {
    let mut source = String::from(C_FAKE_WIN32);
    if let Err(err) = append_guest_clock_types(&mut source) {
        panic!("append_guest_clock_types failed: {err}");
    }
    if let Err(err) = append_guest_clock_reader(&mut source) {
        panic!("append_guest_clock_reader failed: {err}");
    }
    source.push_str(C_PUBLISH_SLOT);
    source
}

fn run_c_program(source: &str, scenario: &str) {
    let dir = TempDir::new(scenario);
    let src_path = dir.root.join("guest_clock_test.c");
    let bin_path = dir.root.join("guest_clock_test");
    if let Err(err) = fs::write(&src_path, source) {
        panic!("failed to write C test source: {err}");
    }
    let compile = Command::new("cc")
        .args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"])
        .arg(&bin_path)
        .arg(&src_path)
        .output();
    let compile_out = match compile {
        Ok(out) => out,
        Err(err) => panic!("failed invoking cc: {err}"),
    };
    assert!(
        compile_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&compile_out.stderr)
    );
    let run = match Command::new(&bin_path).arg(scenario).output() {
        Ok(out) => out,
        Err(err) => panic!("failed running {scenario}: {err}"),
    };
    assert!(
        run.status.success(),
        "{scenario} exited with {:?}: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
}

fn render_c_reader_harness() -> String {
    let mut source = render_c_reader();
    source.push_str(
        "
static void expect_eq(uint64_t actual, uint64_t expected, int code) {
    if (actual != expected) {
        exit(code);
    }
}

int main(void) {
    int64_t qpc = 0;

    g_fake_raw_qpc = 10000000ll;
    expect_eq((uint64_t)uvr_guest_query_performance_counter(&qpc), 1u, 10);
    expect_eq((uint64_t)qpc, 10000000ull, 11);
    expect_eq(uvr_guest_get_tick_count64(), 1000ull, 12);

    publish_slot(1u, 10000000ull, 10000000ull, 1u);

    g_fake_raw_qpc = 10400000ll;
    expect_eq((uint64_t)uvr_guest_query_performance_counter(&qpc), 1u, 20);
    expect_eq((uint64_t)qpc, 10400000ull, 21);
    expect_eq(uvr_guest_get_tick_count64(), 1040ull, 22);

    g_fake_raw_qpc = 12100000ll;
    expect_eq((uint64_t)uvr_guest_query_performance_counter(&qpc), 1u, 30);
    expect_eq((uint64_t)qpc, 10600000ull, 31);
    expect_eq(uvr_guest_get_tick_count64(), 1060ull, 32);

    publish_slot(2u, 12100000ull, 10600000ull, 0u);

    g_fake_raw_qpc = 12200000ll;
    expect_eq((uint64_t)uvr_guest_query_performance_counter(&qpc), 1u, 40);
    expect_eq((uint64_t)qpc, 10700000ull, 41);
    expect_eq(uvr_guest_get_tick_count64(), 1070ull, 42);

    g_fake_raw_qpc = 11000000ll;
    expect_eq((uint64_t)uvr_guest_query_performance_counter(&qpc), 1u, 50);
    expect_eq((uint64_t)qpc, 10700000ull, 51);
    expect_eq(uvr_guest_get_tick_count64(), 1070ull, 52);

    __atomic_store_n(&g_guest_clock.writer_lock, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_guest_clock.slots[3].slot_gen, 3u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_guest_clock.slots[3].base_raw, UINT64_MAX, __ATOMIC_RELAXED);
    __atomic_store_n(&g_guest_clock.slots[3].base_guest, 0u, __ATOMIC_RELAXED);
    g_fake_raw_qpc = 12300000ll;
    expect_eq((uint64_t)uvr_guest_query_performance_counter(&qpc), 1u, 60);
    expect_eq((uint64_t)qpc, 10800000ull, 61);
    expect_eq(uvr_guest_get_tick_count64(), 1080ull, 62);
    return 0;
}
",
    );
    source
}

#[test]
fn generated_c_guest_clock_reader_dilates_and_stays_wait_free() {
    run_c_program(&render_c_reader_harness(), "guest-clock-reader");
}

fn run_c_sleep_scenario(scenario: &str) {
    let mut source = render_c_reader();
    if let Err(err) = append_guest_clock_sleep(&mut source) {
        panic!("append_guest_clock_sleep failed: {err}");
    }
    source.push_str(C_FAKE_MODULES);
    append_clock_redirects(&mut source);
    source.push_str(C_SLEEP_SCENARIOS);
    run_c_program(&source, scenario);
}

const C_FAKE_MODULES: &str = include_str!("tests_guest_clock_modules.c");
const C_SLEEP_SCENARIOS: &str = include_str!("tests_guest_clock_sleep.c");

#[test]
fn long_sleep_lasts_until_the_stalled_guest_clock_covers_it() {
    run_c_sleep_scenario("sustained-stall");
}

#[test]
fn stall_starting_during_a_sleep_extends_it() {
    run_c_sleep_scenario("stall-starts-during-sleep");
}

#[test]
fn stall_ending_during_a_sleep_wakes_on_target() {
    run_c_sleep_scenario("stall-ends-during-sleep");
}

#[test]
fn short_and_infinite_sleeps_stay_on_real_time() {
    run_c_sleep_scenario("real-time-sleeps");
}

#[test]
fn completed_io_ends_an_alertable_sleep_before_target() {
    run_c_sleep_scenario("io-completion");
}

#[test]
fn longest_finite_sleep_never_wraps_or_becomes_infinite() {
    run_c_sleep_scenario("longest-sleep");
}

#[test]
fn clock_redirects_resolve_when_either_exporter_is_missing() {
    run_c_sleep_scenario("redirect-resolution");
}
