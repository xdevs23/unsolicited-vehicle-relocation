// SPDX-License-Identifier: MIT

mod actor;
mod fork_join;
mod mailbox;
mod persistent_map;
mod pool;
mod priority;
mod reactor;
mod ring;
mod snapshot;

use std::error::Error;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::{Condvar, Mutex};
use std::thread::JoinHandle;

use crate::sync::{lock_unpoisoned, wait_unpoisoned};
use crate::{AskError, PoolClosedError, SpawnError, WaitError};

#[derive(Debug)]
pub(super) enum TestError {
    Spawn(SpawnError),
    Ask(AskError),
    Wait(WaitError),
    PoolClosed(PoolClosedError),
    ThreadPanicked(&'static str),
}

impl fmt::Display for TestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(err) => write!(f, "spawn error: {err}"),
            Self::Ask(err) => write!(f, "ask error: {err}"),
            Self::Wait(err) => write!(f, "wait error: {err}"),
            Self::PoolClosed(err) => write!(f, "pool closed: {err}"),
            Self::ThreadPanicked(label) => write!(f, "thread panicked: {label}"),
        }
    }
}

impl Error for TestError {}

impl From<SpawnError> for TestError {
    fn from(value: SpawnError) -> Self {
        Self::Spawn(value)
    }
}

impl From<AskError> for TestError {
    fn from(value: AskError) -> Self {
        Self::Ask(value)
    }
}

impl From<WaitError> for TestError {
    fn from(value: WaitError) -> Self {
        Self::Wait(value)
    }
}

impl From<PoolClosedError> for TestError {
    fn from(value: PoolClosedError) -> Self {
        Self::PoolClosed(value)
    }
}

pub(super) fn non_zero(value: usize) -> NonZeroUsize {
    match NonZeroUsize::new(value) {
        Some(nz) => nz,
        None => panic!("test passed zero capacity"),
    }
}

pub(super) fn join_thread<T>(handle: JoinHandle<T>, label: &'static str) -> Result<T, TestError> {
    handle.join().map_err(|_| TestError::ThreadPanicked(label))
}

pub(super) struct TestBarrier {
    state: Mutex<(usize, usize)>,
    cv: Condvar,
    parties: usize,
}

impl TestBarrier {
    pub(super) fn new(parties: usize) -> Self {
        Self {
            state: Mutex::new((0, 0)),
            cv: Condvar::new(),
            parties,
        }
    }

    pub(super) fn wait(&self) {
        let mut guard = lock_unpoisoned(&self.state);
        let generation = guard.1;
        guard.0 += 1;
        if guard.0 >= self.parties {
            guard.0 = 0;
            guard.1 += 1;
            drop(guard);
            self.cv.notify_all();
        } else {
            while guard.1 == generation {
                guard = wait_unpoisoned(&self.cv, guard);
            }
        }
    }
}

pub(super) struct Signal {
    done: Mutex<bool>,
    cv: Condvar,
}

impl Signal {
    pub(super) fn new() -> Self {
        Self {
            done: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    pub(super) fn notify(&self) {
        let mut guard = lock_unpoisoned(&self.done);
        *guard = true;
        drop(guard);
        self.cv.notify_all();
    }

    pub(super) fn wait(&self) {
        let mut guard = lock_unpoisoned(&self.done);
        while !*guard {
            guard = wait_unpoisoned(&self.cv, guard);
        }
    }
}
