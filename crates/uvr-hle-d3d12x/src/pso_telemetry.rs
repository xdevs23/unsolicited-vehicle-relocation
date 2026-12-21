// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::env;
use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::Write as _;

use uvr_actor::{Actor, ActorHandle, Flow, Intake, OnceInit, ReplySender, spawn};
use uvr_gfx_core::{
    ContentDigest, DrawSequence, DrawVariantKey, PipelineStateDescriptor, ShaderTouchEvent,
};

use crate::error::D3D12XError;
use crate::pso_enums::{encode_dxgi_format, encode_primitive_topology};
use crate::state::RecordedTouch;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TouchStats {
    first_sequence: DrawSequence,
    touch_count: u64,
}

struct ShaderTouchTelemetry {
    next_submit_ordinal: Option<u64>,
    seen: HashMap<(ContentDigest, DrawVariantKey), TouchStats>,
    log_file: Option<File>,
}

impl ShaderTouchTelemetry {
    #[must_use]
    fn new() -> Self {
        Self {
            next_submit_ordinal: Some(0),
            seen: HashMap::new(),
            log_file: open_telemetry_log_file(),
        }
    }

    fn next_submit_ordinal(&mut self) -> Result<u64, D3D12XError> {
        let ordinal = self
            .next_submit_ordinal
            .ok_or(D3D12XError::HandleSpaceExhausted)?;
        self.next_submit_ordinal = ordinal.checked_add(1);
        Ok(ordinal)
    }

    fn record_touch(
        &mut self,
        descriptor: &PipelineStateDescriptor,
        variant_key: DrawVariantKey,
        draw_sequence: DrawSequence,
    ) -> Option<ShaderTouchEvent> {
        let key = (descriptor.pipeline_digest, variant_key.clone());
        let event = match self.seen.entry(key) {
            Entry::Occupied(mut occupied) => {
                let stats = occupied.get_mut();
                stats.touch_count = stats.touch_count.saturating_add(1);
                None
            }
            Entry::Vacant(vacant) => {
                let stats = vacant.insert(TouchStats {
                    first_sequence: draw_sequence,
                    touch_count: 1,
                });
                Some(ShaderTouchEvent {
                    pipeline_digest: descriptor.pipeline_digest,
                    variant_key,
                    stages: descriptor.stages,
                    stage_digests: descriptor.stage_digests.clone(),
                    draw_sequence: stats.first_sequence,
                })
            }
        };
        if let Some(ref event) = event {
            self.write_jsonl_line(event);
        }
        event
    }

    fn record_touches(
        &mut self,
        per_list_touches: &[Vec<RecordedTouch>],
    ) -> Result<Vec<ShaderTouchEvent>, D3D12XError> {
        let submit_ordinal = self.next_submit_ordinal()?;
        if per_list_touches.iter().all(Vec::is_empty) {
            return Ok(Vec::new());
        }
        let mut emitted = Vec::new();
        for (list_idx, touches) in per_list_touches.iter().enumerate() {
            let list_index = u32::try_from(list_idx).map_err(|_| D3D12XError::InvalidArgument)?;
            for (draw_idx, touch) in touches.iter().enumerate() {
                let draw_ordinal =
                    u32::try_from(draw_idx).map_err(|_| D3D12XError::InvalidArgument)?;
                let seq = DrawSequence {
                    submit_ordinal,
                    list_index,
                    draw_ordinal,
                };
                if let Some(event) =
                    self.record_touch(&touch.descriptor, touch.variant.clone(), seq)
                {
                    emitted.push(event);
                }
            }
        }
        Ok(emitted)
    }

    fn touch_count(&self, key: &(ContentDigest, DrawVariantKey)) -> Option<u64> {
        self.seen.get(key).map(|stats| stats.touch_count)
    }

    fn write_jsonl_line(&mut self, event: &ShaderTouchEvent) {
        let Some(file) = &mut self.log_file else {
            return;
        };
        match format_touch_jsonl_line(event) {
            Ok(line) => {
                if let Err(err) = file.write_all(line.as_bytes()) {
                    eprintln!("uvr-hle-d3d12x: failed writing shader telemetry log: {err}");
                }
            }
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed formatting shader telemetry line: {err}");
            }
        }
    }
}

enum PsoTelemetryMsg {
    RecordTouches {
        per_list_touches: Vec<Vec<RecordedTouch>>,
        reply: ReplySender<Result<Vec<ShaderTouchEvent>, D3D12XError>>,
    },
    TouchCount {
        key: (ContentDigest, DrawVariantKey),
        reply: ReplySender<Option<u64>>,
    },
    SeenCount {
        reply: ReplySender<usize>,
    },
}

struct PsoTelemetryActor {
    telemetry: ShaderTouchTelemetry,
}

impl Actor for PsoTelemetryActor {
    type Message = PsoTelemetryMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            PsoTelemetryMsg::RecordTouches {
                per_list_touches,
                reply,
            } => {
                reply.send(self.telemetry.record_touches(&per_list_touches));
            }
            PsoTelemetryMsg::TouchCount { key, reply } => {
                reply.send(self.telemetry.touch_count(&key));
            }
            PsoTelemetryMsg::SeenCount { reply } => {
                reply.send(self.telemetry.seen.len());
            }
        }
        Flow::Continue
    }
}

pub(crate) struct PsoTelemetryHandle {
    handle: OnceInit<ActorHandle<PsoTelemetryMsg>>,
}

impl PsoTelemetryHandle {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            handle: OnceInit::new(),
        }
    }

    fn actor_handle(&self) -> Result<&ActorHandle<PsoTelemetryMsg>, D3D12XError> {
        self.handle
            .get_or_try_init(|| {
                spawn(
                    "uvr-d3d12-pso-telemetry",
                    Intake::unbounded(),
                    PsoTelemetryActor {
                        telemetry: ShaderTouchTelemetry::new(),
                    },
                )
            })
            .map_err(D3D12XError::ActorSpawn)
    }

    pub(crate) fn record_touches(
        &self,
        per_list_touches: Vec<Vec<RecordedTouch>>,
    ) -> Result<Vec<ShaderTouchEvent>, D3D12XError> {
        self.actor_handle()?
            .ask(|reply| PsoTelemetryMsg::RecordTouches {
                per_list_touches,
                reply,
            })?
    }

    pub(crate) fn touch_count(
        &self,
        pipeline_digest: ContentDigest,
        variant_key: DrawVariantKey,
    ) -> Result<Option<u64>, D3D12XError> {
        let Some(handle) = self.handle.get() else {
            return Ok(None);
        };
        handle
            .ask(|reply| PsoTelemetryMsg::TouchCount {
                key: (pipeline_digest, variant_key),
                reply,
            })
            .map_err(D3D12XError::from)
    }

    pub(crate) fn seen_count(&self) -> Result<usize, D3D12XError> {
        let Some(handle) = self.handle.get() else {
            return Ok(0);
        };
        handle
            .ask(|reply| PsoTelemetryMsg::SeenCount { reply })
            .map_err(D3D12XError::from)
    }

    pub(crate) fn stop_and_wait(&self) {
        if let Some(handle) = self.handle.get()
            && let Err(err) = handle.stop_and_wait()
        {
            eprintln!("uvr-hle-d3d12x: pso telemetry actor shutdown wait failed: {err}");
        }
    }
}

fn open_telemetry_log_file() -> Option<File> {
    let path = env::var_os("UVR_SHADER_TELEMETRY_LOG")?;
    if path.is_empty() {
        return None;
    }
    match OpenOptions::new().create(true).append(true).open(&path) {
        Ok(file) => Some(file),
        Err(err) => {
            eprintln!(
                "uvr-hle-d3d12x: failed opening UVR_SHADER_TELEMETRY_LOG ({}): {err}",
                path.to_string_lossy()
            );
            None
        }
    }
}

fn write_u32_json_array(out: &mut String, values: &[u32]) -> fmt::Result {
    out.push('[');
    for (idx, value) in values.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write!(out, "{value}")?;
    }
    out.push(']');
    Ok(())
}

fn format_touch_jsonl_line(event: &ShaderTouchEvent) -> Result<String, fmt::Error> {
    let mut line = String::new();
    let rtv_wire: Vec<u32> = event
        .variant_key
        .bound_rtv_formats
        .iter()
        .copied()
        .map(encode_dxgi_format)
        .collect();
    write!(
        line,
        "{{\"submit_ordinal\":{},\"list_index\":{},\"draw_ordinal\":{},\"pipeline\":\"{}\",\"stages\":{},\"primitive_topology\":{},\"vertex_strides\":",
        event.draw_sequence.submit_ordinal,
        event.draw_sequence.list_index,
        event.draw_sequence.draw_ordinal,
        event.pipeline_digest,
        event.stages.bits(),
        encode_primitive_topology(event.variant_key.primitive_topology),
    )?;
    write_u32_json_array(&mut line, &event.variant_key.vertex_strides)?;
    write!(
        line,
        ",\"index_format\":{},\"bound_rtv_formats\":",
        encode_dxgi_format(event.variant_key.index_format)
    )?;
    write_u32_json_array(&mut line, &rtv_wire)?;
    write!(
        line,
        ",\"bound_dsv_format\":{},\"shaders\":{{",
        encode_dxgi_format(event.variant_key.bound_dsv_format)
    )?;
    for (idx, (stage, digest)) in event.stage_digests.iter().enumerate() {
        if idx > 0 {
            line.push(',');
        }
        write!(line, "\"{}\":\"{digest}\"", stage.short_label())?;
    }
    line.push_str("}}\n");
    Ok(line)
}
