// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::fmt;
use std::hash::Hash;

use uvr_gfx_core::{
    BufferHandle, DriverStatus, GfxError, PipelineHandle, QueueRole, RecordedGpuOp,
};

use crate::error::D3D12XError;
use crate::state::D3D12XInner;

#[derive(Debug, PartialEq, Eq)]
struct DeviceLostSummary {
    dev_handle: u64,
    role: QueueRole,
    op_count: usize,
    dispatch: usize,
    dispatch_indirect: usize,
    draw: usize,
    draw_indexed: usize,
    draw_indirect: usize,
    draw_indexed_indirect: usize,
    draw_mesh_tasks: usize,
    draw_mesh_tasks_indirect: usize,
    pipelines: Vec<u64>,
    indirect_buffers: Vec<u64>,
}

fn push_unique<H: Copy + Eq + Hash>(
    seen: &mut HashSet<H>,
    out: &mut Vec<u64>,
    handle: H,
    raw: u64,
) {
    if seen.insert(handle) {
        out.push(raw);
    }
}

fn push_indirect_pair(
    seen: &mut HashSet<BufferHandle>,
    out: &mut Vec<u64>,
    buffer: BufferHandle,
    count_buffer: Option<(BufferHandle, u64)>,
) {
    push_unique(seen, out, buffer, buffer.get());
    if let Some((count_buf, _)) = count_buffer {
        push_unique(seen, out, count_buf, count_buf.get());
    }
}

impl DeviceLostSummary {
    fn from_ops(dev_handle: u64, role: QueueRole, ops: &[RecordedGpuOp]) -> Self {
        let mut summary = Self {
            dev_handle,
            role,
            op_count: ops.len(),
            dispatch: 0,
            dispatch_indirect: 0,
            draw: 0,
            draw_indexed: 0,
            draw_indirect: 0,
            draw_indexed_indirect: 0,
            draw_mesh_tasks: 0,
            draw_mesh_tasks_indirect: 0,
            pipelines: Vec::new(),
            indirect_buffers: Vec::new(),
        };
        let mut seen_pipelines: HashSet<PipelineHandle> = HashSet::new();
        let mut seen_indirect: HashSet<BufferHandle> = HashSet::new();

        for op in ops {
            match op {
                RecordedGpuOp::BindGraphicsPipeline(p) | RecordedGpuOp::BindComputePipeline(p) => {
                    push_unique(&mut seen_pipelines, &mut summary.pipelines, *p, p.get());
                }
                RecordedGpuOp::BindDescriptors(d) => {
                    push_unique(
                        &mut seen_pipelines,
                        &mut summary.pipelines,
                        d.pipeline,
                        d.pipeline.get(),
                    );
                }
                RecordedGpuOp::PushConstants(p) => {
                    push_unique(
                        &mut seen_pipelines,
                        &mut summary.pipelines,
                        p.pipeline,
                        p.pipeline.get(),
                    );
                }
                RecordedGpuOp::Dispatch(_) => summary.dispatch += 1,
                RecordedGpuOp::DispatchIndirect(d) => {
                    summary.dispatch_indirect += 1;
                    push_indirect_pair(
                        &mut seen_indirect,
                        &mut summary.indirect_buffers,
                        d.buffer,
                        None,
                    );
                }
                RecordedGpuOp::Draw(_) => summary.draw += 1,
                RecordedGpuOp::DrawIndexed(_) => summary.draw_indexed += 1,
                RecordedGpuOp::DrawIndirect(d) => {
                    summary.draw_indirect += 1;
                    push_indirect_pair(
                        &mut seen_indirect,
                        &mut summary.indirect_buffers,
                        d.buffer,
                        d.count_buffer,
                    );
                }
                RecordedGpuOp::DrawIndexedIndirect(d) => {
                    summary.draw_indexed_indirect += 1;
                    push_indirect_pair(
                        &mut seen_indirect,
                        &mut summary.indirect_buffers,
                        d.buffer,
                        d.count_buffer,
                    );
                }
                RecordedGpuOp::DrawMeshTasks(_) => summary.draw_mesh_tasks += 1,
                RecordedGpuOp::DrawMeshTasksIndirect(d) => {
                    summary.draw_mesh_tasks_indirect += 1;
                    push_indirect_pair(
                        &mut seen_indirect,
                        &mut summary.indirect_buffers,
                        d.buffer,
                        d.count_buffer,
                    );
                }
                _ => {}
            }
        }
        summary
    }
}

impl fmt::Display for DeviceLostSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "uvr-hle-d3d12x: device lost on dev=0x{:x} role={:?} ops={} dispatch={} dispatch_indirect={} draw={} draw_indexed={} draw_indirect={} draw_indexed_indirect={} draw_mesh_tasks={} draw_mesh_tasks_indirect={} pipelines={:?} indirect_buffers={:?}",
            self.dev_handle,
            self.role,
            self.op_count,
            self.dispatch,
            self.dispatch_indirect,
            self.draw,
            self.draw_indexed,
            self.draw_indirect,
            self.draw_indexed_indirect,
            self.draw_mesh_tasks,
            self.draw_mesh_tasks_indirect,
            self.pipelines,
            self.indirect_buffers,
        )
    }
}

pub(crate) fn map_submit_ops_error(
    inner: &D3D12XInner,
    dev_handle: u64,
    role: QueueRole,
    ops: &[RecordedGpuOp],
    err: GfxError,
) -> D3D12XError {
    if matches!(
        err,
        GfxError::DriverCallFailed {
            status: DriverStatus::DeviceLost,
            ..
        }
    ) && inner.services.should_log_device_lost(dev_handle)
    {
        let summary = DeviceLostSummary::from_ops(dev_handle, role, ops);
        eprintln!("{summary} err={err}");
    }
    D3D12XError::from(err)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use uvr_gfx_core::{
        BufferHandle, DispatchIndirectOp, DispatchOp, DrawIndexedIndirectOp, DrawIndexedOp,
        DrawIndirectOp, DrawMeshTasksIndirectOp, DrawMeshTasksOp, DrawOp, DriverStatus, GfxError,
        GfxOperation, PipelineHandle, QueueRole, RecordedGpuOp,
    };

    use super::{DeviceLostSummary, map_submit_ops_error};
    use crate::error::D3D12XError;
    use crate::state::D3D12XInner;

    fn pipe(v: u64) -> PipelineHandle {
        let Some(nz) = NonZeroU64::new(v) else {
            panic!("pipeline handle must be non-zero");
        };
        PipelineHandle::new(nz)
    }

    fn buf(v: u64) -> BufferHandle {
        let Some(nz) = NonZeroU64::new(v) else {
            panic!("buffer handle must be non-zero");
        };
        BufferHandle::new(nz)
    }

    #[test]
    fn device_lost_summary_counts_ops_and_deduplicates_handles_in_order() {
        let ops = vec![
            RecordedGpuOp::BindComputePipeline(pipe(10)),
            RecordedGpuOp::Dispatch(DispatchOp {
                group_x: 1,
                group_y: 1,
                group_z: 1,
            }),
            RecordedGpuOp::DispatchIndirect(DispatchIndirectOp {
                buffer: buf(101),
                offset: 0,
            }),
            RecordedGpuOp::BindGraphicsPipeline(pipe(20)),
            RecordedGpuOp::BindGraphicsPipeline(pipe(10)),
            RecordedGpuOp::Draw(DrawOp {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
            RecordedGpuOp::DrawIndexed(DrawIndexedOp {
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            }),
            RecordedGpuOp::DrawIndirect(DrawIndirectOp {
                buffer: buf(102),
                offset: 0,
                draw_count: 1,
                stride: 16,
                count_buffer: Some((buf(103), 0)),
            }),
            RecordedGpuOp::DrawIndexedIndirect(DrawIndexedIndirectOp {
                buffer: buf(101),
                offset: 0,
                draw_count: 1,
                stride: 20,
                count_buffer: None,
            }),
            RecordedGpuOp::DrawMeshTasks(DrawMeshTasksOp {
                group_x: 1,
                group_y: 1,
                group_z: 1,
            }),
            RecordedGpuOp::DrawMeshTasksIndirect(DrawMeshTasksIndirectOp {
                buffer: buf(104),
                offset: 0,
                draw_count: 1,
                stride: 12,
                count_buffer: Some((buf(103), 4)),
            }),
        ];

        let summary = DeviceLostSummary::from_ops(0x42, QueueRole::Graphics, &ops);
        assert_eq!(summary.op_count, ops.len());
        assert_eq!(summary.dispatch, 1);
        assert_eq!(summary.dispatch_indirect, 1);
        assert_eq!(summary.draw, 1);
        assert_eq!(summary.draw_indexed, 1);
        assert_eq!(summary.draw_indirect, 1);
        assert_eq!(summary.draw_indexed_indirect, 1);
        assert_eq!(summary.draw_mesh_tasks, 1);
        assert_eq!(summary.draw_mesh_tasks_indirect, 1);
        assert_eq!(summary.pipelines, vec![10, 20]);
        assert_eq!(summary.indirect_buffers, vec![101, 102, 103, 104]);

        let text = summary.to_string();
        assert!(text.contains("dev=0x42"));
        assert!(text.contains("role=Graphics"));
        assert!(text.contains("pipelines=[10, 20]"));
        assert!(text.contains("indirect_buffers=[101, 102, 103, 104]"));

        let inner = D3D12XInner::new();
        let err = GfxError::DriverCallFailed {
            operation: GfxOperation::SubmitQueue,
            status: DriverStatus::DeviceLost,
        };
        let mapped = map_submit_ops_error(&inner, 0x42, QueueRole::Graphics, &ops, err);
        assert!(matches!(
            mapped,
            D3D12XError::Graphics(GfxError::DriverCallFailed {
                status: DriverStatus::DeviceLost,
                ..
            })
        ));
        assert!(!inner.services.should_log_device_lost(0x42));
        assert!(inner.services.should_log_device_lost(0x43));
    }
}
