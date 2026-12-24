// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread;

use uvr_actor::ConsistentCell;
use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{GraphicsBackendConsumer, PresentSurfaceProviderConsumer};
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject, DxMetricKind,
    PageMappingBatch, PhysicalPageStore, PhysicalPageStoreConsumer, RuntimeError,
    TelemetryConsumer, TelemetrySink,
};

use super::{QueueWriteWait, parse_copy_page_mappings_batch_x};
use crate::D3D12XModule;
use crate::abi::D3D12CommandQueueDesc;
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::tests::mock_gfx::{
    MockGpuHandle, MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider, TicketWaitMode,
};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_async_graphics_defer::fixture::CountingTelemetrySink;
use crate::tests_live_uma_fixture::remapped_by;

struct OrderingPageStore {
    marker: Arc<AtomicU32>,
    remap_invoked: AtomicBool,
    observed_at_remap: ConsistentCell<Vec<u32>>,
}

impl OrderingPageStore {
    fn new(marker: Arc<AtomicU32>) -> Arc<Self> {
        Arc::new(Self {
            marker,
            remap_invoked: AtomicBool::new(false),
            observed_at_remap: ConsistentCell::new(Vec::new()),
        })
    }

    fn observed(&self) -> Vec<u32> {
        self.observed_at_remap.read().to_vec()
    }
}

impl PhysicalPageStore for OrderingPageStore {
    fn write_pages(&self, _: &[u64], _: usize, _: &[u8]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_pages(&self, _: &[u64], _: usize, _: &mut [u8]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_virtual_range(&self, _: u64, _: &mut [u8]) -> Result<bool, RuntimeError> {
        Ok(false)
    }

    fn copy_page_mappings(
        &self,
        _: u64,
        _: u32,
        batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError> {
        let seen = self.marker.load(Ordering::Acquire);
        self.remap_invoked.store(true, Ordering::Release);
        self.observed_at_remap.modify(|current| {
            let mut next = current.clone();
            next.push(seen);
            (next, ())
        });
        Ok(remapped_by(batches))
    }
}

fn execute_live(module: &D3D12XModule, queue: CreatedComObject, cmd: CreatedComObject) {
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    let ctx = ComInvokeContext {
        has_host_allocator: true,
        ..ComInvokeContext::default()
    };
    let outcome = module.invoke_com_with_context(
        queue.iface_id,
        queue.handle,
        10,
        &[1, ptr_u64(lists.as_ptr())],
        ctx,
    );
    let ComInvokeOutcome::Completed(done) = outcome else {
        panic!("expected Completed outcome from ExecuteCommandLists");
    };
    assert_eq!(done.status, ApiStatus::Ok);
    assert_eq!(done.return_value, HRESULT_S_OK);
}

fn invoke_single_page_remap(module: &D3D12XModule, queue: CreatedComObject, dst_va: u64) {
    let ranges = [D3D12PageMappingRangeRaw {
        range_type: 0,
        pool_page_start: 0,
        page_count: 1,
    }];
    let batches = [D3D12PageMappingBatchRaw {
        destination: dst_va,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(ranges.as_ptr()),
    }];
    let outcome = module.invoke_com(
        queue.iface_id,
        queue.handle,
        31,
        &[1, ptr_u64(batches.as_ptr()), 0x0000_7000_0000_0000, 4],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
}

struct DeferredOrderingFixture {
    mock: MockGpuHandle,
    module: D3D12XModule,
    marker: Arc<AtomicU32>,
    store: Arc<OrderingPageStore>,
    dev: CreatedComObject,
    queue_a: CreatedComObject,
    queue_b: CreatedComObject,
    alloc: CreatedComObject,
    owned_cmds: Vec<CreatedComObject>,
}

impl DeferredOrderingFixture {
    fn new() -> Self {
        clear_com_vtables();
        let mut state = MockGpuState::new();
        state.ticket_wait_mode = TicketWaitMode::DeferredHeld;
        let mock = MockGpuHandle::with_state(state);
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        }));
        module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));

        let marker = Arc::new(AtomicU32::new(0));
        let store = OrderingPageStore::new(Arc::clone(&marker));
        module.attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
        let mut out = 0u64;
        let q_desc = D3D12CommandQueueDesc::default();
        let q_args = [ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)];
        let queue_a = create_com_obj(&module, dev, 8, &q_args);
        let queue_b = create_com_obj(&module, dev, 8, &q_args);
        let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
        Self {
            mock,
            module,
            marker,
            store,
            dev,
            queue_a,
            queue_b,
            alloc,
            owned_cmds: Vec::new(),
        }
    }

    fn execute_write_u32(&mut self, queue: CreatedComObject, target_addr: u64, value: u64) {
        self.execute_single(queue, 71, &[target_addr, value]);
    }

    fn execute_single(&mut self, queue: CreatedComObject, slot: u16, args: &[u64]) {
        let mut out = 0u64;
        let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, self.alloc.handle);
        let cmd = create_com_obj(
            &self.module,
            self.dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_proxy),
                0,
                0,
                ptr_u64(&raw mut out),
            ],
        );
        ok_slot(&self.module, cmd, slot, args);
        ok_slot(&self.module, cmd, 9, &[]);
        execute_live(&self.module, queue, cmd);
        self.owned_cmds.push(cmd);
    }

    fn release_all(self) {
        for obj in self.owned_cmds {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        for obj in [self.alloc, self.queue_b, self.queue_a, self.dev] {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.shutdown();
    }
}

#[test]
fn copy_page_mappings_waits_for_deferred_write_value_before_remapping() {
    let mut fx = DeferredOrderingFixture::new();
    let tail_marker = AtomicU32::new(0);
    let marker_addr = ptr_u64(Arc::as_ptr(&fx.marker));
    fx.execute_write_u32(fx.queue_a, marker_addr, 0xCAFE_BABE);
    fx.execute_write_u32(fx.queue_b, ptr_u64(&raw const tail_marker), 0x1234_5678);

    fx.mock.wait_for_wait_ticket_calls(1);
    assert_eq!(fx.marker.load(Ordering::Acquire), 0);

    let ranges = [D3D12PageMappingRangeRaw {
        range_type: 0,
        pool_page_start: 0,
        page_count: 1,
    }];
    let batches = [D3D12PageMappingBatchRaw {
        destination: 0x0000_6000_0001_0000,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(ranges.as_ptr()),
    }];
    let args = [1, ptr_u64(batches.as_ptr()), 0x0000_7000_0000_0000, 4];
    let copy = match parse_copy_page_mappings_batch_x(&fx.module.inner, fx.queue_a.handle, &args) {
        Ok(copy) => copy,
        Err(outcome) => panic!("expected parsed remap, got hr=0x{:x}", outcome.return_value),
    };
    let writes = match QueueWriteWait::register(&fx.module.inner, fx.queue_a.handle) {
        Ok(writes) => writes,
        Err(err) => panic!("failed registering queue write wait: {err}"),
    };
    assert!(writes.landed.is_some());
    assert!(!fx.store.remap_invoked.load(Ordering::Acquire));

    thread::scope(|scope| {
        let inner_ref = &fx.module.inner;
        let remapper = scope.spawn(move || copy.finish(inner_ref, writes));

        fx.mock.release_held_tickets(Some(1));

        let outcome = match remapper.join() {
            Ok(outcome) => outcome,
            Err(err) => panic!("remap thread panicked: {err:?}"),
        };
        assert_eq!(outcome.status, ApiStatus::Ok);
        assert_eq!(outcome.return_value, HRESULT_S_OK);
    });

    assert!(fx.store.remap_invoked.load(Ordering::Acquire));
    assert_eq!(fx.marker.load(Ordering::Acquire), 0xCAFE_BABE);
    assert_eq!(fx.store.observed(), vec![0xCAFE_BABE]);
    assert_eq!(tail_marker.load(Ordering::Acquire), 0);

    fx.mock.set_completed_point(2);
    fx.release_all();
}

#[test]
fn cross_queue_copy_page_mappings_does_not_stall_on_unrelated_queue_write_value() {
    let mut fx = DeferredOrderingFixture::new();
    let marker_addr = ptr_u64(Arc::as_ptr(&fx.marker));
    fx.execute_write_u32(fx.queue_a, marker_addr, 0xCAFE_BABE);

    fx.mock.wait_for_wait_ticket_calls(1);
    assert_eq!(fx.marker.load(Ordering::Acquire), 0);

    invoke_single_page_remap(&fx.module, fx.queue_b, 0x0000_6000_0001_0000);
    assert!(fx.store.remap_invoked.load(Ordering::Acquire));
    assert_eq!(fx.marker.load(Ordering::Acquire), 0);
    assert_eq!(fx.store.observed(), vec![0]);

    fx.mock.release_held_tickets(Some(1));
    fx.release_all();
}

#[test]
fn copy_page_mappings_behind_a_blocked_memory_wait_returns_and_remaps_after_the_wait() {
    let mut fx = DeferredOrderingFixture::new();
    let sink = CountingTelemetrySink::new();
    fx.module
        .attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let gate = AtomicU32::new(0);
    let gate_addr = ptr_u64(&raw const gate);
    fx.execute_single(fx.queue_a, 73, &[gate_addr, 7, 1]);
    invoke_single_page_remap(&fx.module, fx.queue_a, 0x0000_6000_0001_0000);
    invoke_single_page_remap(&fx.module, fx.queue_b, 0x0000_6000_0002_0000);
    assert_eq!(fx.store.observed().len(), 1);

    fx.execute_write_u32(fx.queue_b, gate_addr, 1);
    sink.wait_for_total(DxMetricKind::PageMappingBatch, 2);
    assert_eq!(fx.store.observed().len(), 2);

    fx.mock.release_held_tickets(Some(2));
    fx.release_all();
}
