// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AskError {
    ActorStopped,
    MailboxFull,
    SelfCall,
}

impl fmt::Display for AskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::ActorStopped => "actor stopped before replying",
            Self::MailboxFull => "actor mailbox is full",
            Self::SelfCall => "cannot call blocking ask from the actor's own thread",
        };
        f.write_str(label)
    }
}

impl Error for AskError {}

#[derive(Debug, PartialEq, Eq)]
pub enum SendError<M> {
    ActorStopped(M),
    Full(M),
    SelfCall(M),
}

impl<M> SendError<M> {
    pub fn into_inner(self) -> M {
        match self {
            Self::ActorStopped(message) | Self::Full(message) | Self::SelfCall(message) => message,
        }
    }
}

impl<M> fmt::Display for SendError<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::ActorStopped(_) => "actor stopped before accepting message",
            Self::Full(_) => "actor mailbox is full",
            Self::SelfCall(_) => "cannot block on full mailbox from the actor's own thread",
        };
        f.write_str(label)
    }
}

impl<M: fmt::Debug> Error for SendError<M> {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitError {
    SelfCall,
}

impl fmt::Display for WaitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SelfCall => f.write_str("cannot wait for stop from the actor's own thread"),
        }
    }
}

impl Error for WaitError {}

#[derive(Debug)]
pub enum SpawnError {
    InvalidName,
    ThreadSpawn { source: io::Error },
}

impl fmt::Display for SpawnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName => f.write_str("worker thread name must not contain NUL bytes"),
            Self::ThreadSpawn { source } => {
                write!(f, "failed to spawn worker thread: {source}")
            }
        }
    }
}

impl Error for SpawnError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidName => None,
            Self::ThreadSpawn { source } => Some(source),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolClosedError;

impl fmt::Display for PoolClosedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("priority pool has been shut down")
    }
}

impl Error for PoolClosedError {}

#[derive(Debug, PartialEq, Eq)]
pub enum DrainPushError<T> {
    Full(T),
    Disconnected(T),
}

impl<T> DrainPushError<T> {
    pub fn into_inner(self) -> T {
        match self {
            Self::Full(value) | Self::Disconnected(value) => value,
        }
    }
}

impl<T> fmt::Display for DrainPushError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.write_str("drain queue is full"),
            Self::Disconnected(_) => f.write_str("drain queue receiver was dropped"),
        }
    }
}

impl<T: fmt::Debug> Error for DrainPushError<T> {}
