// SPDX-License-Identifier: MIT

use std::io;
use std::thread;

use rustix::process::{Resource, getrlimit};
use rustix::thread::{CapabilitySet, capabilities, set_capabilities};

use crate::{
    Actor, Flow, Intake, ReplySender, ThreadSchedulingClass, current_thread_scheduling,
    enter_scheduling_class, set_current_thread_scheduling, spawn,
};

fn scheduling_now() -> ThreadSchedulingClass {
    match current_thread_scheduling() {
        Ok(class) => class,
        Err(err) => panic!("scheduling query failed: {err}"),
    }
}

fn on_own_thread<R: Send + 'static>(body: impl FnOnce() -> R + Send + 'static) -> R {
    match thread::spawn(body).join() {
        Ok(result) => result,
        Err(payload) => panic!("scheduling thread panicked: {payload:?}"),
    }
}

fn class_granted_by_os() -> ThreadSchedulingClass {
    on_own_thread(
        || match set_current_thread_scheduling(ThreadSchedulingClass::Realtime) {
            Ok(()) => ThreadSchedulingClass::Realtime,
            Err(_) => ThreadSchedulingClass::Normal,
        },
    )
}

#[test]
fn realtime_entry_runs_realtime_when_granted_and_stays_normal_when_refused() {
    let expected = class_granted_by_os();
    let entered = on_own_thread(|| {
        enter_scheduling_class(ThreadSchedulingClass::Realtime);
        scheduling_now()
    });
    assert_eq!(entered, expected);
}

#[test]
fn unprivileged_thread_follows_its_realtime_limit_and_keeps_running_normally_on_refusal() {
    let permitted = getrlimit(Resource::Rtprio)
        .current
        .is_none_or(|soft| soft > 0);
    let (requested, entered) = on_own_thread(|| {
        let mut sets = match capabilities(None) {
            Ok(sets) => sets,
            Err(err) => panic!("capability query failed: {err}"),
        };
        sets.effective.remove(CapabilitySet::SYS_NICE);
        if let Err(err) = set_capabilities(None, sets) {
            panic!("dropping the nice capability failed: {err}");
        }
        let requested = set_current_thread_scheduling(ThreadSchedulingClass::Realtime);
        enter_scheduling_class(ThreadSchedulingClass::Realtime);
        (requested.map_err(|err| err.kind()), scheduling_now())
    });
    if permitted {
        assert_eq!(
            (requested, entered),
            (Ok(()), ThreadSchedulingClass::Realtime)
        );
    } else {
        assert_eq!(
            (requested, entered),
            (
                Err(io::ErrorKind::PermissionDenied),
                ThreadSchedulingClass::Normal
            )
        );
    }
}

#[test]
fn realtime_is_not_inherited_by_child_threads_and_can_be_left_again() {
    let (child, after) = on_own_thread(|| {
        enter_scheduling_class(ThreadSchedulingClass::Realtime);
        let child = on_own_thread(scheduling_now);
        if let Err(err) = set_current_thread_scheduling(ThreadSchedulingClass::Normal) {
            panic!("leaving realtime failed: {err}");
        }
        (child, scheduling_now())
    });
    assert_eq!(child, ThreadSchedulingClass::Normal);
    assert_eq!(after, ThreadSchedulingClass::Normal);
}

struct ClassProbe;

impl Actor for ClassProbe {
    type Message = ReplySender<ThreadSchedulingClass>;

    fn handle(&mut self, message: Self::Message) -> Flow {
        message.send(scheduling_now());
        Flow::Continue
    }

    fn scheduling_class(&self) -> ThreadSchedulingClass {
        ThreadSchedulingClass::Realtime
    }
}

#[test]
fn actor_thread_enters_its_declared_scheduling_class() {
    let expected = class_granted_by_os();
    let handle = match spawn("uvr-test-rt", Intake::unbounded(), ClassProbe) {
        Ok(handle) => handle,
        Err(err) => panic!("probe spawn failed: {err}"),
    };
    assert_eq!(handle.ask(|reply| reply), Ok(expected));
    assert!(handle.stop_and_wait().is_ok());
}
