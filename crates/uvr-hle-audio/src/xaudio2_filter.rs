// SPDX-License-Identifier: MIT

use crate::xaudio2_abi::XAudio2FilterParameters;

const MIN_ONE_OVER_Q: f32 = 1.0e-4;
const MAX_ONE_OVER_Q: f32 = 1.5;
const MAX_FREQUENCY: f32 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SvFilterMode {
    LowPass,
    BandPass,
    HighPass,
    Notch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OnePoleMode {
    LowPass,
    HighPass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterKind {
    Svf(SvFilterMode),
    OnePole(OnePoleMode),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterTopology {
    Svf,
    OnePole,
}

impl FilterKind {
    const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Svf(SvFilterMode::LowPass)),
            1 => Some(Self::Svf(SvFilterMode::BandPass)),
            2 => Some(Self::Svf(SvFilterMode::HighPass)),
            3 => Some(Self::Svf(SvFilterMode::Notch)),
            4 => Some(Self::OnePole(OnePoleMode::LowPass)),
            5 => Some(Self::OnePole(OnePoleMode::HighPass)),
            _ => None,
        }
    }

    const fn topology(self) -> FilterTopology {
        match self {
            Self::Svf(_) => FilterTopology::Svf,
            Self::OnePole(_) => FilterTopology::OnePole,
        }
    }
}

pub(crate) fn validate_filter_parameters(params: XAudio2FilterParameters) -> bool {
    FilterKind::from_raw(params.filter_type).is_some()
        && params.frequency.is_finite()
        && (0.0..=MAX_FREQUENCY).contains(&params.frequency)
        && params.one_over_q.is_finite()
        && params.one_over_q > 0.0
        && params.one_over_q <= MAX_ONE_OVER_Q
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedFilter {
    kind: FilterKind,
    frequency: f32,
    one_over_q: f32,
    a1: f32,
    a2: f32,
    a3: f32,
}

impl ResolvedFilter {
    pub(crate) fn from_parameters(params: XAudio2FilterParameters) -> Option<Self> {
        let kind = FilterKind::from_raw(params.filter_type)?;
        let freq = if params.frequency.is_finite() {
            params.frequency.clamp(0.0, MAX_FREQUENCY)
        } else {
            MAX_FREQUENCY
        };
        let q = if params.one_over_q.is_finite() {
            params.one_over_q.clamp(MIN_ONE_OVER_Q, MAX_ONE_OVER_Q)
        } else {
            1.0
        };
        if kind == FilterKind::Svf(SvFilterMode::LowPass)
            && freq.to_bits() == MAX_FREQUENCY.to_bits()
            && q.to_bits() == 1.0f32.to_bits()
        {
            return None;
        }
        let half_f = freq * 0.5;
        let g = half_f / (1.0 - half_f * half_f).sqrt();
        let a1 = 1.0 / (1.0 + g * (g + q));
        let a2 = g * a1;
        let a3 = g * a2;
        Some(Self {
            kind,
            frequency: freq,
            one_over_q: q,
            a1,
            a2,
            a3,
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ChannelFilterState {
    lp: f32,
    bp: f32,
}

impl ChannelFilterState {
    fn process_sample(&mut self, filter: ResolvedFilter, sample: f32) -> f32 {
        let input = if sample.is_finite() { sample } else { 0.0 };
        match filter.kind {
            FilterKind::OnePole(mode) => {
                let lp = self.lp + filter.frequency * (input - self.lp);
                self.lp = lp;
                match mode {
                    OnePoleMode::LowPass => lp,
                    OnePoleMode::HighPass => input - lp,
                }
            }
            FilterKind::Svf(mode) => {
                let v3 = input - self.lp;
                let v1 = filter.a1 * self.bp + filter.a2 * v3;
                let v2 = self.lp + filter.a2 * self.bp + filter.a3 * v3;
                self.bp = 2.0 * v1 - self.bp;
                self.lp = 2.0 * v2 - self.lp;
                let hp = input - filter.one_over_q * v1 - v2;
                match mode {
                    SvFilterMode::LowPass => v2,
                    SvFilterMode::BandPass => v1,
                    SvFilterMode::HighPass => hp,
                    SvFilterMode::Notch => v2 + hp,
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct VoiceFilterState {
    active_topology: Option<FilterTopology>,
    channels: Vec<ChannelFilterState>,
}

impl VoiceFilterState {
    pub(crate) fn reset(&mut self) {
        self.active_topology = None;
        self.channels.clear();
    }

    pub(crate) fn has_energy(&self) -> bool {
        self.active_topology.is_some()
            && self
                .channels
                .iter()
                .any(|c| c.lp.abs() > 1.0e-7 || c.bp.abs() > 1.0e-7)
    }

    pub(crate) fn process_frame(&mut self, resolved: Option<ResolvedFilter>, frame: &mut [f32]) {
        let Some(filter) = resolved else {
            if self.active_topology.is_some() {
                self.reset();
            }
            for sample in frame.iter_mut() {
                if !sample.is_finite() {
                    *sample = 0.0;
                }
            }
            return;
        };
        let topology = filter.kind.topology();
        if self.active_topology != Some(topology) || self.channels.len() != frame.len() {
            self.active_topology = Some(topology);
            self.channels.clear();
            self.channels
                .resize(frame.len(), ChannelFilterState::default());
        }
        for (state, sample) in self.channels.iter_mut().zip(frame.iter_mut()) {
            *sample = state.process_sample(filter, *sample);
        }
    }
}
