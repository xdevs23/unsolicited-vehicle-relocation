// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::panic;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use super::{Signal, TestBarrier, TestError, join_thread, non_zero};
use crate::{
    ThreadSchedulingClass, current_thread_scheduling, default_parallelism, fork_join,
    fork_join_all, fork_join_indexed, set_current_thread_scheduling,
};

const LANES: usize = 4;

fn on_idle_class_thread(
    body: impl FnOnce() -> Result<(), TestError> + Send + 'static,
) -> Result<(), TestError> {
    let handle = thread::spawn(move || {
        if let Err(err) = set_current_thread_scheduling(ThreadSchedulingClass::Idle) {
            panic!("idle scheduling refused: {err}");
        }
        body()
    });
    join_thread(handle, "idle-class fork_join test")?
}

fn helper_thread_ids(barrier: &TestBarrier) -> Result<BTreeSet<String>, TestError> {
    let caller = thread::current().id();
    let ids = fork_join_indexed(LANES, non_zero(LANES), |_| {
        barrier.wait();
        thread::current().id()
    })?;
    Ok(ids
        .into_iter()
        .filter(|&id| id != caller)
        .map(|id| format!("{id:?}"))
        .collect())
}

#[test]
fn batches_reuse_helpers_of_the_caller_scheduling_class_even_after_a_panic() -> Result<(), TestError>
{
    let (normal, ()) = fork_join(current_thread_scheduling, || ())?;
    assert_eq!(normal.ok(), Some(ThreadSchedulingClass::Normal));
    on_idle_class_thread(|| {
        let barrier = TestBarrier::new(LANES);
        let first = helper_thread_ids(&barrier)?;
        assert_eq!(first.len(), LANES - 1);
        for _ in 0..100 {
            assert_eq!(helper_thread_ids(&barrier)?, first);
        }

        let panicked = panic::catch_unwind(|| {
            fork_join_indexed(LANES, non_zero(LANES), |idx| {
                barrier.wait();
                assert_ne!(idx, 2, "lane panic");
            })
        });
        assert!(panicked.is_err());
        for _ in 0..100 {
            assert_eq!(helper_thread_ids(&barrier)?, first);
        }
        let (idle, ()) = fork_join(current_thread_scheduling, || ())?;
        assert_eq!(idle.ok(), Some(ThreadSchedulingClass::Idle));
        Ok(())
    })?;
    let (normal_again, ()) = fork_join(current_thread_scheduling, || ())?;
    assert_eq!(normal_again.ok(), Some(ThreadSchedulingClass::Normal));
    Ok(())
}

#[test]
fn both_sides_of_a_fork_join_run_concurrently_at_every_nesting_depth() -> Result<(), TestError> {
    fn meet(depth: usize) -> Result<usize, TestError> {
        let opened = Signal::new();
        let (left, right) = fork_join(
            || {
                opened.notify();
                if depth == 0 { Ok(1) } else { meet(depth - 1) }
            },
            || {
                opened.wait();
                if depth == 0 { Ok(1) } else { meet(depth - 1) }
            },
        )?;
        Ok(left? + right?)
    }
    assert_eq!(meet(5)?, 64);
    Ok(())
}

#[test]
fn caller_panic_waits_for_helpers_and_wins_over_a_helper_panic() {
    let finished = AtomicUsize::new(0);
    let caller = thread::current().id();
    let barrier = TestBarrier::new(LANES);
    let caught = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        fork_join_all(vec![(); LANES], non_zero(LANES), |()| {
            barrier.wait();
            if thread::current().id() == caller {
                panic::panic_any("caller");
            }
            let earlier = finished.fetch_add(1, Ordering::AcqRel);
            assert_ne!(earlier, 0, "helper");
        })
    }));
    assert_eq!(finished.load(Ordering::Acquire), LANES - 1);
    let Err(payload) = caught else {
        panic!("caller panic was swallowed");
    };
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"caller"));
}

#[test]
fn borrowed_inputs_and_results_survive_many_wide_batches() -> Result<(), TestError> {
    let input: Vec<String> = (0..257).map(|value| value.to_string()).collect();
    for _ in 0..50 {
        let borrowed = fork_join_all(
            input.iter().collect::<Vec<_>>(),
            default_parallelism(),
            String::as_str,
        )?;
        assert_eq!(borrowed, input);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn nice_caller_does_not_leak_nice_value_to_normal_priority_caller() -> Result<(), TestError> {
    let nice_handle = thread::spawn(|| {
        if let Err(err) = rustix::process::setpriority_process(None, 15) {
            panic!("setpriority_process(15) failed: {err}");
        }
        let (helper_nice, ()) = fork_join(|| rustix::process::getpriority_process(None), || ())?;
        assert_eq!(helper_nice.ok(), Some(15));
        Ok::<(), TestError>(())
    });
    join_thread(nice_handle, "nice-15 fork_join caller")??;

    let normal_handle = thread::spawn(|| {
        assert_eq!(rustix::process::getpriority_process(None).ok(), Some(0));
        let (helper_nice, ()) = fork_join(|| rustix::process::getpriority_process(None), || ())?;
        assert_eq!(helper_nice.ok(), Some(0));
        Ok::<(), TestError>(())
    });
    join_thread(normal_handle, "nice-0 fork_join caller")??;
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn closure_changing_scheduling_class_retires_worker_instead_of_poisoning_pool()
-> Result<(), TestError> {
    let (mutated, ()) = fork_join(
        || set_current_thread_scheduling(ThreadSchedulingClass::Idle),
        || (),
    )?;
    assert!(mutated.is_ok());

    let barrier = TestBarrier::new(LANES);
    let classes = fork_join_indexed(LANES, non_zero(LANES), |_| {
        barrier.wait();
        current_thread_scheduling().ok()
    })?;
    assert!(
        classes
            .into_iter()
            .all(|class| class == Some(ThreadSchedulingClass::Normal))
    );
    Ok(())
}

struct PanicOnDrop(usize);

impl Drop for PanicOnDrop {
    fn drop(&mut self) {
        panic!("panic payload drop fault for lane {}", self.0);
    }
}

#[test]
fn helper_panics_whose_payloads_panic_on_drop_do_not_deadlock_wait_all() {
    let caller = thread::current().id();
    let barrier = TestBarrier::new(3);
    let caught = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        fork_join_indexed(3, non_zero(3), |idx| {
            barrier.wait();
            if thread::current().id() != caller {
                panic::panic_any(PanicOnDrop(idx));
            }
        })
    }));
    let Err(payload) = caught else {
        panic!("helper panic must propagate");
    };
    assert!(panic::catch_unwind(panic::AssertUnwindSafe(move || drop(payload))).is_err());
}
