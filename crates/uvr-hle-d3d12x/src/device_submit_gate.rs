// SPDX-License-Identifier: MIT

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use uvr_actor::ReplySender;

use crate::error::D3D12XError;
use crate::state::D3D12XInner;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubmitGateOutcome {
    Acquired,
    Closed,
}

#[derive(Default)]
pub(crate) struct DeviceSubmitGate {
    in_flight: bool,
    waiters: VecDeque<ReplySender<SubmitGateOutcome>>,
}

impl DeviceSubmitGate {
    pub(crate) const fn new() -> Self {
        Self {
            in_flight: false,
            waiters: VecDeque::new(),
        }
    }

    pub(crate) fn acquire(&mut self, reply: ReplySender<SubmitGateOutcome>) {
        if !self.in_flight {
            if reply.try_send(SubmitGateOutcome::Acquired).is_ok() {
                self.in_flight = true;
            }
            return;
        }
        self.waiters.push_back(reply);
    }

    pub(crate) fn release(&mut self) {
        while let Some(next) = self.waiters.pop_front() {
            if next.try_send(SubmitGateOutcome::Acquired).is_ok() {
                return;
            }
        }
        self.in_flight = false;
    }

    pub(crate) fn close(&mut self) {
        self.in_flight = false;
        for waiter in self.waiters.drain(..) {
            waiter.send(SubmitGateOutcome::Closed);
        }
    }
}

impl Drop for DeviceSubmitGate {
    fn drop(&mut self) {
        self.close();
    }
}

pub(crate) struct DeviceSubmitGuard<'a> {
    inner: &'a D3D12XInner,
    dev_handle: u64,
    acquired: bool,
}

impl<'a> DeviceSubmitGuard<'a> {
    pub(crate) fn acquire(inner: &'a D3D12XInner, dev_handle: u64) -> Result<Self, D3D12XError> {
        let acquired =
            inner.tables.acquire_device_submit(dev_handle)? == SubmitGateOutcome::Acquired;
        Ok(Self {
            inner,
            dev_handle,
            acquired,
        })
    }
}

impl Drop for DeviceSubmitGuard<'_> {
    fn drop(&mut self) {
        if self.acquired {
            self.inner.tables.release_device_submit(self.dev_handle);
        }
    }
}

#[cfg(test)]
#[path = "device_submit_gate_tests.rs"]
mod tests;
