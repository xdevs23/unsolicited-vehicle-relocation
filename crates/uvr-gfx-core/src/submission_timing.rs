// SPDX-License-Identifier: MIT

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SubmissionTiming {
    pub command_slot_wait_us: u64,
    pub gpu_busy_us: u64,
}
