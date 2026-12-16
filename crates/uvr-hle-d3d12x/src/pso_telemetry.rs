// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::env;
use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::Write as _;

use uvr_gfx_core::{
    ContentDigest, DrawSequence, DrawVariantKey, PipelineStateDescriptor, ShaderTouchEvent,
};

use crate::error::D3D12XError;
use crate::pso_enums::{encode_dxgi_format, encode_primitive_topology};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TouchStats {
    pub(crate) first_sequence: DrawSequence,
    pub(crate) touch_count: u64,
}

pub(crate) struct ShaderTouchTelemetry {
    next_submit_ordinal: Option<u64>,
    pub(crate) seen: HashMap<(ContentDigest, DrawVariantKey), TouchStats>,
    log_file: Option<File>,
}

impl ShaderTouchTelemetry {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            next_submit_ordinal: Some(0),
            seen: HashMap::new(),
            log_file: open_telemetry_log_file(),
        }
    }

    pub(crate) fn next_submit_ordinal(&mut self) -> Result<u64, D3D12XError> {
        let ordinal = self
            .next_submit_ordinal
            .ok_or(D3D12XError::HandleSpaceExhausted)?;
        self.next_submit_ordinal = ordinal.checked_add(1);
        Ok(ordinal)
    }

    pub(crate) fn record_touch(
        &mut self,
        descriptor: &PipelineStateDescriptor,
        variant_key: DrawVariantKey,
        draw_sequence: DrawSequence,
    ) -> Option<ShaderTouchEvent> {
        let key = (descriptor.pipeline_digest, variant_key.clone());
        match self.seen.entry(key) {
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
                let event = ShaderTouchEvent {
                    pipeline_digest: descriptor.pipeline_digest,
                    variant_key,
                    stages: descriptor.stages,
                    stage_digests: descriptor.stage_digests.clone(),
                    draw_sequence: stats.first_sequence,
                };
                self.write_jsonl_line(&event);
                Some(event)
            }
        }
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
