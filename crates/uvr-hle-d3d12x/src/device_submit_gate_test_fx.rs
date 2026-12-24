// SPDX-License-Identifier: MIT

#[path = "device_submit_gate_test_dev.rs"]
mod dev;

use std::sync::Arc;

use uvr_actor::{
    Actor, ActorHandle, Flow, Intake, ReplyReceiver, ReplySender, reply_channel, spawn,
};
use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{GraphicsBackendConsumer, PipelineResolverFactoryConsumer};
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use self::dev::{CoordinatedBackend, CoordinatedResolverFactory};
use crate::D3D12XModule;
use crate::abi::D3D12CommandQueueDesc;
use crate::guids::IID_ID3D12DEVICE;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_resource_heap_sync::{bind_heap_on_cmd, create_comp_pso};

const LIVE_CTX: ComInvokeContext = ComInvokeContext {
    has_host_allocator: true,
    host_alloc_result: None,
    com_alloc_result: None,
    guest_callback_result: None,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CoordStats {
    pub(super) create_calls: usize,
    pub(super) upload_calls: usize,
    pub(super) max_concurrent_gpu_work: usize,
    pub(super) peers_resolved: usize,
}

enum CoordMsg {
    EnterCreate(ReplySender<Option<ReplyReceiver<()>>>),
    ExitCreate(ReplySender<()>),
    WaitCreateEntered(ReplySender<Option<ReplyReceiver<()>>>),
    ReleaseCreate(ReplySender<()>),
    EnterUpload(ReplySender<Option<ReplyReceiver<()>>>),
    ExitUpload(ReplySender<()>),
    WaitUploadEntered(ReplySender<Option<ReplyReceiver<()>>>),
    ReleaseUpload(ReplySender<()>),
    NotePeerResolved(ReplySender<()>),
    WaitPeersResolved(usize, ReplySender<Option<ReplyReceiver<()>>>),
    Stats(ReplySender<CoordStats>),
}

struct PauseGate {
    enabled: bool,
    entered: bool,
    released: bool,
    wait_entered: Vec<ReplySender<()>>,
    wait_release: Vec<ReplySender<()>>,
}

impl PauseGate {
    const fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entered: false,
            released: false,
            wait_entered: Vec::new(),
            wait_release: Vec::new(),
        }
    }

    fn enter_first(&mut self) -> Option<ReplyReceiver<()>> {
        if !self.enabled {
            return None;
        }
        self.entered = true;
        for waiter in self.wait_entered.drain(..) {
            waiter.send(());
        }
        if self.released {
            return None;
        }
        let (tx, rx) = reply_channel();
        self.wait_release.push(tx);
        Some(rx)
    }

    fn wait_entered(&mut self) -> Option<ReplyReceiver<()>> {
        if self.entered {
            return None;
        }
        let (tx, rx) = reply_channel();
        self.wait_entered.push(tx);
        Some(rx)
    }

    fn release(&mut self) {
        self.released = true;
        for waiter in self.wait_release.drain(..) {
            waiter.send(());
        }
    }
}

struct SubmitCoordActor {
    create_calls: usize,
    upload_calls: usize,
    active_gpu_work: usize,
    max_concurrent_gpu_work: usize,
    create_gate: PauseGate,
    upload_gate: PauseGate,
    peers_resolved: usize,
    wait_peers: Vec<(usize, ReplySender<()>)>,
}

impl SubmitCoordActor {
    const fn new(pause_first_create: bool, pause_first_upload: bool) -> Self {
        Self {
            create_calls: 0,
            upload_calls: 0,
            active_gpu_work: 0,
            max_concurrent_gpu_work: 0,
            create_gate: PauseGate::new(pause_first_create),
            upload_gate: PauseGate::new(pause_first_upload),
            peers_resolved: 0,
            wait_peers: Vec::new(),
        }
    }

    fn begin_work(&mut self) {
        self.active_gpu_work += 1;
        self.max_concurrent_gpu_work = self.max_concurrent_gpu_work.max(self.active_gpu_work);
    }

    fn end_work(&mut self) {
        self.active_gpu_work = self.active_gpu_work.saturating_sub(1);
    }
}

impl Actor for SubmitCoordActor {
    type Message = CoordMsg;

    fn handle(&mut self, msg: Self::Message) -> Flow {
        match msg {
            CoordMsg::EnterCreate(reply) => {
                self.create_calls += 1;
                self.begin_work();
                let wait = if self.create_calls == 1 {
                    self.create_gate.enter_first()
                } else {
                    None
                };
                reply.send(wait);
            }
            CoordMsg::ExitCreate(reply) | CoordMsg::ExitUpload(reply) => {
                self.end_work();
                reply.send(());
            }
            CoordMsg::WaitCreateEntered(reply) => reply.send(self.create_gate.wait_entered()),
            CoordMsg::ReleaseCreate(reply) => {
                self.create_gate.release();
                reply.send(());
            }
            CoordMsg::EnterUpload(reply) => {
                self.upload_calls += 1;
                self.begin_work();
                let wait = if self.upload_calls == 1 {
                    self.upload_gate.enter_first()
                } else {
                    None
                };
                reply.send(wait);
            }
            CoordMsg::WaitUploadEntered(reply) => reply.send(self.upload_gate.wait_entered()),
            CoordMsg::ReleaseUpload(reply) => {
                self.upload_gate.release();
                reply.send(());
            }
            CoordMsg::NotePeerResolved(reply) => {
                self.peers_resolved += 1;
                let existing = std::mem::take(&mut self.wait_peers);
                for (target, waiter) in existing {
                    if self.peers_resolved >= target {
                        waiter.send(());
                    } else {
                        self.wait_peers.push((target, waiter));
                    }
                }
                reply.send(());
            }
            CoordMsg::WaitPeersResolved(target, reply) => {
                if self.peers_resolved >= target {
                    reply.send(None);
                } else {
                    let (tx, rx) = reply_channel();
                    self.wait_peers.push((target, tx));
                    reply.send(Some(rx));
                }
            }
            CoordMsg::Stats(reply) => reply.send(CoordStats {
                create_calls: self.create_calls,
                upload_calls: self.upload_calls,
                max_concurrent_gpu_work: self.max_concurrent_gpu_work,
                peers_resolved: self.peers_resolved,
            }),
        }
        Flow::Continue
    }
}

struct CoordActorGuard {
    handle: ActorHandle<CoordMsg>,
}

impl Drop for CoordActorGuard {
    fn drop(&mut self) {
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-hle-d3d12x test coord actor shutdown wait failed: {err}");
        }
    }
}

#[derive(Clone)]
pub(super) struct SubmitCoordHandle {
    actor: Arc<CoordActorGuard>,
}

impl SubmitCoordHandle {
    pub(super) fn new(pause_first_create: bool, pause_first_upload: bool) -> Self {
        let handle = match spawn(
            "uvr-d3d12-submit-coord",
            Intake::unbounded(),
            SubmitCoordActor::new(pause_first_create, pause_first_upload),
        ) {
            Ok(handle) => handle,
            Err(err) => panic!("failed spawning submit coord actor: {err}"),
        };
        Self {
            actor: Arc::new(CoordActorGuard { handle }),
        }
    }

    fn ask<R: Send + 'static>(&self, build: impl FnOnce(ReplySender<R>) -> CoordMsg) -> R {
        match self.actor.handle.ask(build) {
            Ok(value) => value,
            Err(err) => panic!("submit coord ask failed: {err}"),
        }
    }

    fn wait_opt(&self, build: impl FnOnce(ReplySender<Option<ReplyReceiver<()>>>) -> CoordMsg) {
        if let Some(rx) = self.ask(build)
            && let Err(err) = rx.recv()
        {
            panic!("submit coord wait interrupted: {err}");
        }
    }

    fn enter_create(&self) {
        self.wait_opt(CoordMsg::EnterCreate);
    }

    fn enter_upload(&self) {
        self.wait_opt(CoordMsg::EnterUpload);
    }

    fn note_peer_resolved(&self) {
        self.ask(CoordMsg::NotePeerResolved);
    }

    pub(super) fn wait_create_entered(&self) {
        self.wait_opt(CoordMsg::WaitCreateEntered);
    }

    pub(super) fn release_create(&self) {
        self.ask(CoordMsg::ReleaseCreate);
    }

    pub(super) fn wait_upload_entered(&self) {
        self.wait_opt(CoordMsg::WaitUploadEntered);
    }

    pub(super) fn release_upload(&self) {
        self.ask(CoordMsg::ReleaseUpload);
    }

    pub(super) fn wait_peers_resolved(&self, count: usize) {
        self.wait_opt(|reply| CoordMsg::WaitPeersResolved(count, reply));
    }

    pub(super) fn stats(&self) -> CoordStats {
        self.ask(CoordMsg::Stats)
    }
}

struct WorkExitGuard<'a> {
    coord: &'a SubmitCoordHandle,
    is_create: bool,
}

impl<'a> WorkExitGuard<'a> {
    const fn new(coord: &'a SubmitCoordHandle, is_create: bool) -> Self {
        Self { coord, is_create }
    }
}

impl Drop for WorkExitGuard<'_> {
    fn drop(&mut self) {
        if self.is_create {
            self.coord.ask(CoordMsg::ExitCreate);
        } else {
            self.coord.ask(CoordMsg::ExitUpload);
        }
    }
}

pub(super) fn setup_coordinated_module(
    pause_first_create: bool,
    pause_first_upload: bool,
) -> (
    D3D12XModule,
    MockGpuHandle,
    SubmitCoordHandle,
    CreatedComObject,
) {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let coord = SubmitCoordHandle::new(pause_first_create, pause_first_upload);
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(CoordinatedBackend {
        inner: Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        }),
        coord: coord.clone(),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(CoordinatedResolverFactory {
        coord: coord.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    (module, mock, coord, dev)
}

pub(super) struct QueueSubmitKit {
    pub(super) pso: CreatedComObject,
    pub(super) queue: CreatedComObject,
    pub(super) alloc: CreatedComObject,
    pub(super) cmd: CreatedComObject,
}

impl QueueSubmitKit {
    pub(super) fn new(
        module: &D3D12XModule,
        dev: CreatedComObject,
        res_heap: CreatedComObject,
        queue_type: u32,
        marker: &[u8],
    ) -> Self {
        let pso = create_comp_pso(module, dev, marker);
        let q_desc = D3D12CommandQueueDesc {
            queue_type,
            ..D3D12CommandQueueDesc::default()
        };
        let mut out = 0u64;
        let queue = create_com_obj(
            module,
            dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
        );
        let alloc = create_com_obj(
            module,
            dev,
            9,
            &[u64::from(queue_type), 0, ptr_u64(&raw mut out)],
        );
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
        let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
        let cmd = create_com_obj(
            module,
            dev,
            12,
            &[
                0,
                u64::from(queue_type),
                ptr_u64(&raw const alloc_p),
                ptr_u64(&raw const pso_p),
                0,
                ptr_u64(&raw mut out),
            ],
        );
        bind_heap_on_cmd(module, cmd, res_heap);
        ok_slot(module, cmd, 14, &[1, 1, 1]);
        ok_slot(module, cmd, 9, &[]);
        Self {
            pso,
            queue,
            alloc,
            cmd,
        }
    }

    pub(super) fn release_all(self, module: &D3D12XModule) {
        for obj in [self.cmd, self.alloc, self.queue, self.pso] {
            module.release_com(obj.iface_id, obj.handle);
        }
    }
}

pub(super) fn submit_list_live_hr(
    module: &D3D12XModule,
    queue: CreatedComObject,
    cmd: CreatedComObject,
) -> u64 {
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    let outcome = module.invoke_com_with_context(
        queue.iface_id,
        queue.handle,
        10,
        &[1, ptr_u64(lists.as_ptr())],
        LIVE_CTX,
    );
    let ComInvokeOutcome::Completed(res) = outcome else {
        panic!("unexpected callback during ExecuteCommandLists");
    };
    res.return_value
}
