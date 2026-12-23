// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod actor;
mod affinity;
mod drain_queue;
#[forbid(unsafe_code)]
mod error;
#[forbid(unsafe_code)]
mod fork_join;
mod fork_join_workers;
#[forbid(unsafe_code)]
mod handle;
#[forbid(unsafe_code)]
mod mailbox;
#[forbid(unsafe_code)]
mod once;
#[forbid(unsafe_code)]
mod persistent_map;
#[forbid(unsafe_code)]
mod persistent_map_iter;
#[forbid(unsafe_code)]
mod persistent_node;
#[forbid(unsafe_code)]
mod pool;
#[forbid(unsafe_code)]
mod pool_types;
mod priority;
#[forbid(unsafe_code)]
mod reactor;
#[forbid(unsafe_code)]
mod reply;
mod ring;
#[forbid(unsafe_code)]
mod snapshot;
#[forbid(unsafe_code)]
mod sync;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests;

pub use actor::{
    Actor, ActorHandle, Flow, WeakActorHandle, spawn, spawn_coalescing, spawn_coalescing_with_weak,
    spawn_with_weak,
};
pub use drain_queue::{DrainQueue, DrainReceiver, DrainSender};
pub use error::{AskError, DrainPushError, PoolClosedError, SendError, SpawnError, WaitError};
pub use fork_join::{default_parallelism, fork_join, fork_join_all, fork_join_indexed};
pub use mailbox::{Backpressure, Coalesce, DeliveryMode, Intake, MergeQueue};
pub use once::OnceInit;
pub use persistent_map::{MapEntry, OccupiedMapEntry, PersistentMap, VacantMapEntry};
pub use persistent_map_iter::{MapIter, MapRange};
pub use pool::{PriorityPool, PriorityPoolHandle};
pub use pool_types::{HeadroomGate, PoolMetrics, Priority, UnlimitedHeadroom};
pub use priority::{
    LOWEST_LINUX_NICE, ThreadSchedulingClass, current_thread_scheduling, enter_scheduling_class,
    set_current_thread_scheduling, set_thread_scheduling,
};
pub use reactor::{
    ReactorBackend, ReactorHandle, ReactorWaker, WeakReactorHandle, spawn_reactor,
    spawn_reactor_with_weak,
};
pub use reply::{ReplyReceiver, ReplySender, reply_channel};
pub use ring::{SpscConsumer, SpscProducer, SpscRing};
pub use snapshot::{
    ConsistentCell, ConsistentReader, Latest, LatestReader, MapSnapshot, PublishedMap,
    PublishedMapReader, Snapshot,
};
