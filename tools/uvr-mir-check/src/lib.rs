// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

pub mod cli;
pub mod error;
pub mod facts;
pub mod reachability;
pub mod runner;

#[cfg(test)]
mod tests;
