// SPDX-License-Identifier: MIT

use uvr_guest_mem::{arg_u32_at, read_aligned, read_slice, write_aligned};
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome, IoMetricKind};

use crate::error::{
    HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::xasync_queue::{XAsyncTaskQueueState, completion_to_outcome};
use crate::xgameruntime::com_outcome;
use crate::xgamesave::XGameSaveState;
use crate::xgamesave_actor::{GameSaveCommand, GameSaveReadCommand, GameSaveUpdateCommand};
use crate::xgamesave_ops::{commit_update_in_store, snapshot_blobs_in_store};
use crate::xgamesave_repo::SaveUpdateOp;
use crate::xgamesave_store::{
    BlobSnapshot, HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL, packed_blobs_size,
};
use crate::xgamesave_wire::{
    blobs_byte_len, pack_blobs_into_guest, read_blob_name_list, read_optional_utf8_cstr,
    read_utf8_cstr,
};

impl XGameSaveState {
    fn load_and_measure_blobs(
        &self,
        scid: &crate::xgamesave_repo::SaveKey,
        container_name: &crate::xgamesave_repo::SaveKey,
        requested_names: Option<&[String]>,
    ) -> Result<(Vec<BlobSnapshot>, usize), u64> {
        let blobs =
            snapshot_blobs_in_store(self.store.as_ref(), scid, container_name, requested_names)?;
        let required_size = packed_blobs_size(&blobs)?;
        Ok((blobs, required_size))
    }

    fn execute_commit(&self, update: u64) -> Result<Result<(u64, u64), u64>, ComCallOutcome> {
        let prepared = match self.ask(|reply| {
            GameSaveCommand::Update(GameSaveUpdateCommand::BeginCommitUpdate { update, reply })
        }) {
            Ok(Ok(prepared)) => prepared,
            Ok(Err(hr)) => return Err(com_outcome(hr, None)),
            Err(fault) => return Err(fault),
        };
        let commit_res = commit_update_in_store(self.store.as_ref(), &prepared);
        self.ask(|reply| {
            GameSaveCommand::Update(GameSaveUpdateCommand::FinishCommitUpdate {
                update,
                succeeded: commit_res.is_ok(),
                reply,
            })
        })?;
        Ok(commit_res)
    }

    pub(crate) fn read_blob_data(&self, args: &[u64]) -> ComCallOutcome {
        let (
            Some(&container),
            Some(&blob_names_ptr),
            Some(&count_ptr),
            Some(&blobs_size),
            Some(&blob_data_ptr),
        ) = (
            args.first(),
            args.get(1),
            args.get(2),
            args.get(3),
            args.get(4),
        )
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if count_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XGameSaveReadBlobData` passes a readable/writable `uint32_t *countOfBlobs` pointer; `read_aligned` validates non-null, alignment, and bounds.
        let Ok(requested_count) = (unsafe { read_aligned::<u32>(count_ptr) }) else {
            return com_outcome(HRESULT_E_POINTER, None);
        };
        // SAFETY: Guest `XGameSaveReadBlobData` passes an array of `requested_count` NUL-terminated UTF-8 blob name pointers when `requested_count > 0`.
        let requested_names = match unsafe { read_blob_name_list(blob_names_ptr, requested_count) }
        {
            Ok(names) => names,
            Err(hr) => return com_outcome(hr, None),
        };
        let loc = match self.resolve_container(container) {
            Ok(loc) => loc,
            Err(outcome) => return outcome,
        };
        let blobs = match snapshot_blobs_in_store(
            self.store.as_ref(),
            &loc.scid,
            &loc.name,
            requested_names.as_deref(),
        ) {
            Ok(list) => list,
            Err(hr) => return com_outcome(hr, None),
        };
        // SAFETY: Guest `XGameSaveReadBlobData` passes a writable `blobData` buffer of `blobs_size` bytes.
        let count_written =
            match unsafe { pack_blobs_into_guest(&blobs, blobs_size, blob_data_ptr) } {
                Ok(count) => count,
                Err(hr) => return com_outcome(hr, None),
            };
        // SAFETY: Guest `XGameSaveReadBlobData` passes a writable `uint32_t *countOfBlobs` pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u32>(count_ptr, count_written) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let telemetry = self.telemetry.read();
        if count_written > 0
            && let Some(sink) = telemetry.as_ref()
            && sink.metrics_enabled()
        {
            let total_bytes = blobs_byte_len(&blobs);
            sink.record_io(IoMetricKind::Read, u64::from(count_written), total_bytes);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn read_blob_data_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&container), Some(&blob_names_ptr), Some(count_u32), Some(&async_ptr)) =
            (args.first(), args.get(1), arg_u32_at(args, 2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        // SAFETY: Guest `XGameSaveReadBlobDataAsync` passes an array of `count_u32` NUL-terminated UTF-8 blob name pointers when `count_u32 > 0`.
        let requested_names = match unsafe { read_blob_name_list(blob_names_ptr, count_u32) } {
            Ok(names) => names,
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        };
        let loc = match self.resolve_container(container) {
            Ok(loc) => loc,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        let (hr, required_size, stored_pending) =
            match self.load_and_measure_blobs(&loc.scid, &loc.name, requested_names.as_deref()) {
                Ok((blobs, required_size)) => {
                    if let Err(fault) = self.ask(|reply| {
                        GameSaveCommand::Read(GameSaveReadCommand::StorePendingRead {
                            async_ptr,
                            blobs,
                            reply,
                        })
                    }) {
                        return ComInvokeOutcome::Completed(fault);
                    }
                    (HRESULT_S_OK, required_size, true)
                }
                Err(err_hr) => {
                    self.tell(GameSaveCommand::Read(
                        GameSaveReadCommand::RemovePendingRead { async_ptr },
                    ));
                    (err_hr, 0, false)
                }
            };
        let res =
            xasync.enqueue_async_completion_with_size(async_ptr, hr, required_size, 0, Vec::new());
        if res.is_err() && stored_pending {
            self.tell(GameSaveCommand::Read(
                GameSaveReadCommand::RemovePendingRead { async_ptr },
            ));
        }
        completion_to_outcome(res)
    }

    pub(crate) fn read_blob_data_result(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComCallOutcome {
        let (Some(&async_ptr), Some(&blobs_size), Some(&blob_data_ptr), Some(&out_count_ptr)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if async_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        if out_count_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let req_opt = match self.ask(|reply| {
            GameSaveCommand::Read(GameSaveReadCommand::PendingReadRequiredSize { async_ptr, reply })
        }) {
            Ok(opt) => opt,
            Err(fault) => return fault,
        };
        if let Some(req_result) = req_opt {
            let required = match req_result {
                Ok(size) => size,
                Err(hr) => return com_outcome(hr, None),
            };
            let Ok(required_u64) = u64::try_from(required) else {
                return com_outcome(HRESULT_E_INVALIDARG, None);
            };
            if blobs_size < required_u64 {
                return com_outcome(HRESULT_E_GS_PROVIDED_BUFFER_TOO_SMALL, None);
            }
        }
        let completed = match xasync.take_completed_async(async_ptr) {
            Ok(Some(entry)) => entry,
            Ok(None) => return com_outcome(HRESULT_E_PENDING, None),
            Err(hr) => return com_outcome(hr, None),
        };
        if completed.hr != HRESULT_S_OK {
            self.tell(GameSaveCommand::Read(
                GameSaveReadCommand::RemovePendingRead { async_ptr },
            ));
            return com_outcome(completed.hr, None);
        }
        let blobs = match self.ask(|reply| {
            GameSaveCommand::Read(GameSaveReadCommand::TakePendingRead { async_ptr, reply })
        }) {
            Ok(Some(blobs)) => blobs,
            Ok(None) => {
                eprintln!(
                    "uvr-hle-user: missing pending save read payload for async block 0x{async_ptr:016x}"
                );
                return com_outcome(HRESULT_E_FAIL, None);
            }
            Err(fault) => return fault,
        };
        // SAFETY: Guest `XGameSaveReadBlobDataResult` passes a writable `blobData` buffer of `blobs_size` bytes.
        let count_written =
            match unsafe { pack_blobs_into_guest(&blobs, blobs_size, blob_data_ptr) } {
                Ok(count) => count,
                Err(hr) => return com_outcome(hr, None),
            };
        // SAFETY: Guest `XGameSaveReadBlobDataResult` passes a writable `uint32_t *countOfBlobs` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u32>(out_count_ptr, count_written) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let telemetry = self.telemetry.read();
        if count_written > 0
            && let Some(sink) = telemetry.as_ref()
            && sink.metrics_enabled()
        {
            let total_bytes = blobs_byte_len(&blobs);
            sink.record_io(IoMetricKind::Read, u64::from(count_written), total_bytes);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn create_update(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&container), Some(&display_name_ptr), Some(&out_update)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_update == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        // SAFETY: Guest `XGameSaveCreateUpdate` passes an optional NUL-terminated UTF-8 display name C string.
        let Ok(display_name) = (unsafe { read_optional_utf8_cstr(display_name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let update_handle = match self.ask(|reply| {
            GameSaveCommand::Update(GameSaveUpdateCommand::CreateUpdate {
                container,
                display_name,
                reply,
            })
        }) {
            Ok(Ok(id)) => id,
            Ok(Err(hr)) => return com_outcome(hr, None),
            Err(fault) => return fault,
        };
        // SAFETY: Guest `XGameSaveCreateUpdate` passes a writable `XGameSaveUpdateHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_update, update_handle) }.is_err() {
            if let Err(fault) = self.ask(|reply| {
                GameSaveCommand::Update(GameSaveUpdateCommand::CloseUpdate {
                    update: update_handle,
                    reply,
                })
            }) {
                return fault;
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn close_update(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&update) = args.first()
            && update != 0
            && let Err(fault) = self.ask(|reply| {
                GameSaveCommand::Update(GameSaveUpdateCommand::CloseUpdate { update, reply })
            })
        {
            return fault;
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn submit_blob_write(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&update), Some(&blob_name_ptr), Some(&data_ptr), Some(&size_u64)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XGameSaveSubmitBlobWrite` passes a NUL-terminated UTF-8 blob name C string.
        let Ok(blob_name) = (unsafe { read_utf8_cstr(blob_name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(size) = usize::try_from(size_u64) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XGameSaveSubmitBlobWrite` passes `size` readable bytes at `data_ptr` when `size > 0`; `read_slice` validates non-null and bounds.
        let Ok(data) = (unsafe { read_slice(data_ptr, size) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        match self.ask(|reply| {
            GameSaveCommand::Update(GameSaveUpdateCommand::StageOp {
                update,
                blob_name,
                op: SaveUpdateOp::Write(data),
                reply,
            })
        }) {
            Ok(Ok(())) => com_outcome(HRESULT_S_OK, None),
            Ok(Err(hr)) => com_outcome(hr, None),
            Err(fault) => fault,
        }
    }

    pub(crate) fn submit_blob_delete(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&update), Some(&blob_name_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XGameSaveSubmitBlobDelete` passes a NUL-terminated UTF-8 blob name C string.
        let Ok(blob_name) = (unsafe { read_utf8_cstr(blob_name_ptr) }) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        match self.ask(|reply| {
            GameSaveCommand::Update(GameSaveUpdateCommand::StageOp {
                update,
                blob_name,
                op: SaveUpdateOp::Delete,
                reply,
            })
        }) {
            Ok(Ok(())) => com_outcome(HRESULT_S_OK, None),
            Ok(Err(hr)) => com_outcome(hr, None),
            Err(fault) => fault,
        }
    }

    pub(crate) fn submit_update(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&update) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        match self.execute_commit(update) {
            Ok(Ok((ops, bytes))) => {
                let telemetry = self.telemetry.read();
                if ops > 0
                    && let Some(sink) = telemetry.as_ref()
                    && sink.metrics_enabled()
                {
                    sink.record_io(IoMetricKind::Write, ops, bytes);
                }
                com_outcome(HRESULT_S_OK, None)
            }
            Ok(Err(hr)) => com_outcome(hr, None),
            Err(outcome) => outcome,
        }
    }

    pub(crate) fn submit_update_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&update), Some(&async_ptr)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let commit_res = match self.execute_commit(update) {
            Ok(res) => res,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        let hr = match commit_res {
            Ok((ops, bytes)) => {
                let telemetry = self.telemetry.read();
                if ops > 0
                    && let Some(sink) = telemetry.as_ref()
                    && sink.metrics_enabled()
                {
                    sink.record_io(IoMetricKind::Write, ops, bytes);
                }
                HRESULT_S_OK
            }
            Err(err_hr) => err_hr,
        };
        completion_to_outcome(xasync.enqueue_async_completion(async_ptr, hr, 0, Vec::new()))
    }
}
