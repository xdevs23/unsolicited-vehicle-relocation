// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PhaseCountersSnapshot {
    pub(crate) io_bytes: u64,
    pub(crate) uma_upload_bytes: u64,
    pub(crate) resource_creates: u64,
    pub(crate) presents: u64,
}

#[must_use]
pub(crate) fn log2_bin(rate_per_s: u64) -> u8 {
    if rate_per_s == 0 {
        return 0;
    }
    let bits = 64u32.saturating_sub(rate_per_s.leading_zeros());
    u8::try_from(bits).unwrap_or(64)
}

#[must_use]
pub(crate) fn quantize_phase_rates(
    io_bytes_per_s: u64,
    uma_upload_bytes_per_s: u64,
    resource_creates_per_s: u64,
    presents_per_s: u64,
) -> [u8; 4] {
    [
        log2_bin(io_bytes_per_s),
        log2_bin(uma_upload_bytes_per_s),
        log2_bin(resource_creates_per_s),
        log2_bin(presents_per_s),
    ]
}

#[must_use]
pub(crate) fn phase_key_for_bins(bins: [u8; 4]) -> u64 {
    let mut input = [0u8; 16];
    input[0..12].copy_from_slice(b"uvr-phase-v1");
    input[12..16].copy_from_slice(&bins);
    let digest = blake3::hash(&input);
    let b = digest.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

fn rate_per_sec(delta: u64, dt_ns: u64) -> u64 {
    if delta == 0 || dt_ns == 0 {
        return 0;
    }
    let scaled = u128::from(delta).saturating_mul(1_000_000_000) / u128::from(dt_ns);
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

#[derive(Debug, Default)]
pub(crate) struct PhaseTracker {
    prev: Option<(u64, PhaseCountersSnapshot)>,
    last_bins: Option<[u8; 4]>,
}

impl PhaseTracker {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            prev: None,
            last_bins: None,
        }
    }

    pub(crate) fn sample(&mut self, at_ns: u64, curr: PhaseCountersSnapshot) -> Option<u64> {
        let Some((prev_ns, prev)) = self.prev else {
            self.prev = Some((at_ns, curr));
            return None;
        };
        let dt_ns = at_ns.saturating_sub(prev_ns);
        if dt_ns == 0 {
            return None;
        }
        self.prev = Some((at_ns, curr));

        let io_rate = rate_per_sec(curr.io_bytes.saturating_sub(prev.io_bytes), dt_ns);
        let uma_rate = rate_per_sec(
            curr.uma_upload_bytes.saturating_sub(prev.uma_upload_bytes),
            dt_ns,
        );
        let res_rate = rate_per_sec(
            curr.resource_creates.saturating_sub(prev.resource_creates),
            dt_ns,
        );
        let present_rate = rate_per_sec(curr.presents.saturating_sub(prev.presents), dt_ns);
        let bins = quantize_phase_rates(io_rate, uma_rate, res_rate, present_rate);
        if self.last_bins == Some(bins) {
            return None;
        }
        self.last_bins = Some(bins);
        Some(phase_key_for_bins(bins))
    }
}
