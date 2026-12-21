// SPDX-License-Identifier: MIT

use uvr_actor::{Actor, Flow, ReplySender};
use uvr_runtime_core::{ComInvokeOutcome, GuestCallbackResult};

use crate::xgamesave_callbacks::{PendingItems, begin_enumeration, continue_enumeration};
use crate::xgamesave_ops::{ContainerLocation, PreparedCommit};
use crate::xgamesave_repo::{SaveKey, SaveUpdateOp};
use crate::xgamesave_store::{BlobSnapshot, GameSaveTables};

pub(crate) enum GameSaveProviderCommand {
    ContinueEnumeration {
        cb_res: GuestCallbackResult,
        reply: ReplySender<ComInvokeOutcome>,
    },
    BeginEnumeration {
        provider: u64,
        items: PendingItems,
        callback: u64,
        context: u64,
        reply: ReplySender<ComInvokeOutcome>,
    },
    OpenProvider {
        scid: String,
        reply: ReplySender<Result<u64, u64>>,
    },
    CloseProvider {
        provider: u64,
        reply: ReplySender<()>,
    },
    ResolveProvider {
        provider: u64,
        reply: ReplySender<Result<SaveKey, u64>>,
    },
    CreateContainer {
        provider: u64,
        name: String,
        reply: ReplySender<Result<u64, u64>>,
    },
    CloseContainer {
        container: u64,
        reply: ReplySender<()>,
    },
    ResolveContainer {
        container: u64,
        reply: ReplySender<Result<ContainerLocation, u64>>,
    },
}

pub(crate) enum GameSaveReadCommand {
    StorePendingRead {
        async_ptr: u64,
        blobs: Vec<BlobSnapshot>,
        reply: ReplySender<()>,
    },
    RemovePendingRead {
        async_ptr: u64,
    },
    PendingReadRequiredSize {
        async_ptr: u64,
        reply: ReplySender<Option<Result<usize, u64>>>,
    },
    TakePendingRead {
        async_ptr: u64,
        reply: ReplySender<Option<Vec<BlobSnapshot>>>,
    },
}

pub(crate) enum GameSaveUpdateCommand {
    CreateUpdate {
        container: u64,
        display_name: Option<String>,
        reply: ReplySender<Result<u64, u64>>,
    },
    CloseUpdate {
        update: u64,
        reply: ReplySender<()>,
    },
    StageOp {
        update: u64,
        blob_name: String,
        op: SaveUpdateOp,
        reply: ReplySender<Result<(), u64>>,
    },
    BeginCommitUpdate {
        update: u64,
        reply: ReplySender<Result<PreparedCommit, u64>>,
    },
    FinishCommitUpdate {
        update: u64,
        succeeded: bool,
        reply: ReplySender<()>,
    },
}

pub(crate) enum GameSaveCommand {
    Provider(GameSaveProviderCommand),
    Read(GameSaveReadCommand),
    Update(GameSaveUpdateCommand),
}

pub(crate) struct GameSaveActor {
    tables: GameSaveTables,
}

impl GameSaveActor {
    pub(crate) fn new() -> Self {
        Self {
            tables: GameSaveTables::new(),
        }
    }

    fn handle_provider(&mut self, command: GameSaveProviderCommand) {
        match command {
            GameSaveProviderCommand::ContinueEnumeration { cb_res, reply } => {
                reply.send(continue_enumeration(&mut self.tables, cb_res));
            }
            GameSaveProviderCommand::BeginEnumeration {
                provider,
                items,
                callback,
                context,
                reply,
            } => {
                reply.send(begin_enumeration(
                    &mut self.tables,
                    provider,
                    items,
                    callback,
                    context,
                ));
            }
            GameSaveProviderCommand::OpenProvider { scid, reply } => {
                reply.send(self.tables.open_provider(scid));
            }
            GameSaveProviderCommand::CloseProvider { provider, reply } => {
                self.tables.close_provider(provider);
                reply.send(());
            }
            GameSaveProviderCommand::ResolveProvider { provider, reply } => {
                reply.send(self.tables.resolve_provider(provider));
            }
            GameSaveProviderCommand::CreateContainer {
                provider,
                name,
                reply,
            } => {
                reply.send(self.tables.create_container(provider, name));
            }
            GameSaveProviderCommand::CloseContainer { container, reply } => {
                self.tables.close_container(container);
                reply.send(());
            }
            GameSaveProviderCommand::ResolveContainer { container, reply } => {
                reply.send(self.tables.resolve_container(container));
            }
        }
    }

    fn handle_read(&mut self, command: GameSaveReadCommand) {
        match command {
            GameSaveReadCommand::StorePendingRead {
                async_ptr,
                blobs,
                reply,
            } => {
                self.tables.store_pending_read(async_ptr, blobs);
                reply.send(());
            }
            GameSaveReadCommand::RemovePendingRead { async_ptr } => {
                self.tables.remove_pending_read(async_ptr);
            }
            GameSaveReadCommand::PendingReadRequiredSize { async_ptr, reply } => {
                reply.send(self.tables.pending_read_required_size(async_ptr));
            }
            GameSaveReadCommand::TakePendingRead { async_ptr, reply } => {
                reply.send(self.tables.take_pending_read(async_ptr));
            }
        }
    }

    fn handle_update(&mut self, command: GameSaveUpdateCommand) {
        match command {
            GameSaveUpdateCommand::CreateUpdate {
                container,
                display_name,
                reply,
            } => {
                reply.send(self.tables.create_update(container, display_name));
            }
            GameSaveUpdateCommand::CloseUpdate { update, reply } => {
                self.tables.close_update(update);
                reply.send(());
            }
            GameSaveUpdateCommand::StageOp {
                update,
                blob_name,
                op,
                reply,
            } => {
                reply.send(self.tables.stage_op(update, blob_name, op));
            }
            GameSaveUpdateCommand::BeginCommitUpdate { update, reply } => {
                reply.send(self.tables.begin_commit_update(update));
            }
            GameSaveUpdateCommand::FinishCommitUpdate {
                update,
                succeeded,
                reply,
            } => {
                self.tables.finish_commit_update(update, succeeded);
                reply.send(());
            }
        }
    }
}

impl Actor for GameSaveActor {
    type Message = GameSaveCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            GameSaveCommand::Provider(cmd) => self.handle_provider(cmd),
            GameSaveCommand::Read(cmd) => self.handle_read(cmd),
            GameSaveCommand::Update(cmd) => self.handle_update(cmd),
        }
        Flow::Continue
    }
}
