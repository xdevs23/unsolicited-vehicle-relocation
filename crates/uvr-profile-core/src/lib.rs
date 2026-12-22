// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

pub mod codec;
pub mod contracts;
pub mod model;
mod model_evict;
mod model_math;
mod model_predict;

#[cfg(test)]
mod tests;

pub use codec::{ProfileCodecError, decode_profile, encode_profile};
pub use contracts::{
    HintBatch, HostHeadroom, Observation, ProfileActuator, ProfileActuatorSlot, ProfileHint,
    ProfileObserver, ProfileObserverConsumer, ProfileObserverConsumerSlot, ProfileStream,
};
pub use model::AdaptiveProfileModel;
