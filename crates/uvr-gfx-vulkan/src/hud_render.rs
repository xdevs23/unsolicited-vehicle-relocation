// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::{HudActivityState, HudOverlaySnapshot};

use crate::hud_canvas::{ArgbCanvas, Rgba};
use crate::hud_font::{FontWeight, HudFont};
use crate::hud_format::{
    format_active_shader, format_bytes_mb, format_mb, format_rate, format_shader_row,
};

pub(crate) const HUD_WIDTH: usize = 468;
const PAD_X: usize = 12;
const PAD_TOP: usize = 10;
const PAD_BOTTOM: usize = 9;
const MIN_ROW_H: usize = 20;
const ROW_PADDING_Y: usize = 4;
const BADGE_PAD_X: usize = 7;
const BADGE_GAP_X: usize = 10;
const BADGE_RADIUS: usize = 4;
const SPARKLINE_LEN: usize = 48;
const SPARKLINE_H: usize = 22;
const SPARKLINE_GAP: usize = 8;

const ACCENT_AMBER: Rgba = Rgba(245, 166, 35, 244);
const DIVIDER: Rgba = Rgba(255, 255, 255, 26);
const SPARK_BG: Rgba = Rgba(6, 8, 12, 160);
const SPARK_GRID: Rgba = Rgba(255, 255, 255, 22);
const TEXT_MAIN: Rgba = Rgba(238, 242, 248, 255);
const TEXT_MUTED: Rgba = Rgba(148, 160, 178, 255);
const TEXT_LABEL: Rgba = Rgba(245, 180, 66, 255);
const TEXT_OK: Rgba = Rgba(110, 224, 152, 255);
const TEXT_WARN: Rgba = Rgba(250, 178, 72, 255);
const TEXT_ALERT: Rgba = Rgba(248, 118, 108, 255);
const TEXT_CYAN: Rgba = Rgba(104, 210, 246, 255);
const BADGE_SHADERS_BG: Rgba = Rgba(245, 150, 32, 232);
const BADGE_IO_BG: Rgba = Rgba(42, 172, 224, 232);
const BADGE_LIVE_BG: Rgba = Rgba(46, 184, 108, 232);
const BADGE_GPU_BG: Rgba = Rgba(168, 130, 246, 232);
const BADGE_IDLE_BG: Rgba = Rgba(88, 98, 114, 220);
const BADGE_TEXT_DARK: Rgba = Rgba(14, 16, 20, 255);

pub(crate) fn format_perf(fps: f64, frame_ms: f64) -> String {
    if !fps.is_finite() || !frame_ms.is_finite() || fps <= 0.0 {
        String::from("-- FPS --ms")
    } else if fps >= 1.0 {
        format!("{fps:4.1} FPS {frame_ms:4.1}ms")
    } else {
        format!("{fps:.2} FPS {frame_ms:.0}ms")
    }
}

pub(crate) struct HudSurfaceImage {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<u8>,
}

#[derive(Clone, Copy)]
struct RowLayout {
    row_h: usize,
    text_y_offset: usize,
    content_w: usize,
    indent_w: usize,
    label_col_w: usize,
}

impl RowLayout {
    const fn indented_content_w(self) -> usize {
        self.content_w.saturating_sub(self.indent_w)
    }
}

struct HudFrame<'a> {
    canvas: &'a mut ArgbCanvas,
    font: &'a mut HudFont,
    layout: RowLayout,
}

impl HudFrame<'_> {
    fn draw_header(&mut self, y: usize, snapshot: &HudOverlaySnapshot) {
        let text_y = y + self.layout.text_y_offset;
        self.canvas.draw_text(
            self.font,
            FontWeight::Bold,
            PAD_X,
            text_y,
            "UVR",
            ACCENT_AMBER,
        );
        let (badge_label, badge_bg) = match snapshot.activity {
            HudActivityState::CompilingShaders => ("SHADERS", BADGE_SHADERS_BG),
            HudActivityState::StreamingIo => ("I/O", BADGE_IO_BG),
            HudActivityState::Rendering => ("LIVE", BADGE_LIVE_BG),
            HudActivityState::GpuBusy => ("GPU", BADGE_GPU_BG),
            HudActivityState::Idle => ("IDLE", BADGE_IDLE_BG),
        };
        let uvr_w = self.font.measure_text(FontWeight::Bold, "UVR");
        let badge_x = PAD_X + uvr_w + BADGE_GAP_X;
        let badge_w = self.font.measure_text(FontWeight::Bold, badge_label) + BADGE_PAD_X * 2;
        self.canvas.fill_rounded_rect(
            badge_x,
            y + 1,
            badge_w,
            self.layout.row_h.saturating_sub(2),
            BADGE_RADIUS,
            badge_bg,
        );
        self.canvas.draw_text_no_shadow(
            self.font,
            FontWeight::Bold,
            badge_x + BADGE_PAD_X,
            text_y,
            badge_label,
            BADGE_TEXT_DARK,
        );

        let perf_raw = format_perf(snapshot.fps, snapshot.frame_ms);
        let min_perf_x = badge_x.saturating_add(badge_w).saturating_add(BADGE_GAP_X);
        let max_perf_w = HUD_WIDTH.saturating_sub(min_perf_x.saturating_add(PAD_X));
        let perf = self.font.fit_text(FontWeight::Bold, &perf_raw, max_perf_w);
        let perf_w = self.font.measure_text(FontWeight::Bold, &perf);
        let perf_x = HUD_WIDTH
            .saturating_sub(PAD_X.saturating_add(perf_w))
            .max(min_perf_x);
        let perf_color = if snapshot.fps.is_finite() && snapshot.fps > 0.0 {
            TEXT_MAIN
        } else {
            TEXT_MUTED
        };
        self.canvas.draw_text(
            self.font,
            FontWeight::Bold,
            perf_x,
            text_y,
            &perf,
            perf_color,
        );
    }

    fn draw_body_rows(&mut self, mut y: usize, snapshot: &HudOverlaySnapshot) -> usize {
        let gpu_text = format!(
            "SUB {}/s DRW {}/s DSP {}/s",
            format_rate(snapshot.submits_per_s),
            format_rate(snapshot.draws_per_s),
            format_rate(snapshot.dispatches_per_s)
        );
        self.draw_labeled_row(y, "GPU", &gpu_text, TEXT_MAIN);
        y += self.layout.row_h;

        let shd_text = format_shader_row(snapshot);
        let shd_color =
            if snapshot.shaders_compiling > 0 || snapshot.active_shader_compile.is_some() {
                TEXT_WARN
            } else {
                TEXT_MAIN
            };
        self.draw_labeled_row(y, "SHD", &shd_text, shd_color);
        y += self.layout.row_h;

        if let Some(ref active) = snapshot.active_shader_compile {
            let detail = format_active_shader(active);
            self.draw_indented_row(y, &detail, TEXT_WARN);
            y += self.layout.row_h;
        }

        let io_text = format!(
            "R {}({}) W {} D {} Q{}",
            format_mb(snapshot.io_read_bytes_per_s),
            format_rate(snapshot.io_read_iops),
            format_mb(snapshot.io_write_bytes_per_s),
            format_mb(snapshot.decomp_out_bytes_per_s),
            snapshot.io_inflight
        );
        let io_color = if snapshot.io_inflight > 0
            || snapshot.io_read_bytes_per_s > 0.0
            || snapshot.io_write_bytes_per_s > 0.0
            || snapshot.decomp_in_bytes_per_s > 0.0
            || snapshot.decomp_out_bytes_per_s > 0.0
        {
            TEXT_CYAN
        } else {
            TEXT_MAIN
        };
        self.draw_labeled_row(y, "I/O", &io_text, io_color);
        y += self.layout.row_h;

        let value_max_w = self
            .layout
            .content_w
            .saturating_sub(self.layout.label_col_w);
        if let Some((ref name, total_bytes)) = snapshot.active_file {
            let size_tag = format!(" ({})", format_bytes_mb(total_bytes));
            let tag_w = self.font.measure_text(FontWeight::Regular, &size_tag);
            let trimmed =
                self.font
                    .fit_text(FontWeight::Regular, name, value_max_w.saturating_sub(tag_w));
            let file_text = format!("{trimmed}{size_tag}");
            self.draw_labeled_row(y, "FIL", &file_text, TEXT_MAIN);
            y += self.layout.row_h;
        }

        if snapshot.missing_api_unique == 0 {
            self.draw_labeled_row(y, "API", "MISS 0", TEXT_OK);
        } else {
            let api_text = format!(
                "MISS {} ({})",
                snapshot.missing_api_unique, snapshot.missing_api_total
            );
            self.draw_labeled_row(y, "API", &api_text, TEXT_ALERT);
        }
        y += self.layout.row_h;

        let api_line_max_w = self.layout.indented_content_w();
        for entry in snapshot.top_missing_apis.iter().take(2) {
            let count_tag = format!(" x{}", entry.count);
            let tag_w = self.font.measure_text(FontWeight::Regular, &count_tag);
            let label = self.font.fit_text(
                FontWeight::Regular,
                &entry.label,
                api_line_max_w.saturating_sub(tag_w),
            );
            let line = format!("{label}{count_tag}");
            self.draw_indented_row(y, &line, TEXT_WARN);
            y += self.layout.row_h;
        }
        y
    }

    fn draw_indented_row(&mut self, y: usize, text: &str, color: Rgba) {
        let fitted =
            self.font
                .fit_text(FontWeight::Regular, text, self.layout.indented_content_w());
        self.canvas.draw_text(
            self.font,
            FontWeight::Regular,
            PAD_X + self.layout.indent_w,
            y + self.layout.text_y_offset,
            &fitted,
            color,
        );
    }

    fn draw_labeled_row(&mut self, y: usize, label: &str, value: &str, color: Rgba) {
        let text_y = y + self.layout.text_y_offset;
        self.canvas.draw_text(
            self.font,
            FontWeight::Bold,
            PAD_X,
            text_y,
            label,
            TEXT_LABEL,
        );
        let value_x = PAD_X + self.layout.label_col_w;
        let value_max_w = self
            .layout
            .content_w
            .saturating_sub(self.layout.label_col_w);
        let fitted = self.font.fit_text(FontWeight::Regular, value, value_max_w);
        self.canvas.draw_text(
            self.font,
            FontWeight::Regular,
            value_x,
            text_y,
            &fitted,
            color,
        );
    }
}

pub(crate) struct HudRenderer {
    font: HudFont,
    history: [f64; SPARKLINE_LEN],
    history_cursor: usize,
    history_count: usize,
}

impl HudRenderer {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            font: HudFont::load_from_env(),
            history: [0.0; SPARKLINE_LEN],
            history_cursor: 0,
            history_count: 0,
        }
    }

    pub(crate) fn render(&mut self, snapshot: &HudOverlaySnapshot) -> HudSurfaceImage {
        self.push_frame_ms(snapshot.frame_ms);

        let layout = self.compute_layout();
        let active_shader_rows = usize::from(snapshot.active_shader_compile.is_some());
        let extra_missing_rows = snapshot.top_missing_apis.len().min(2);
        let file_rows = usize::from(snapshot.active_file.is_some());
        let body_rows = 4 + active_shader_rows + file_rows + extra_missing_rows;
        let height = PAD_TOP
            + layout.row_h
            + SPARKLINE_GAP
            + SPARKLINE_H
            + SPARKLINE_GAP
            + body_rows * layout.row_h
            + 6
            + layout.row_h
            + PAD_BOTTOM;

        let mut canvas = ArgbCanvas::new(HUD_WIDTH, height);
        canvas.draw_card();

        let mut y = PAD_TOP;
        {
            let mut frame = HudFrame {
                canvas: &mut canvas,
                font: &mut self.font,
                layout,
            };
            frame.draw_header(y, snapshot);
        }
        y += layout.row_h + SPARKLINE_GAP;

        self.draw_sparkline(&mut canvas, PAD_X, y, layout.content_w, SPARKLINE_H);
        y += SPARKLINE_H + SPARKLINE_GAP;

        let mut frame = HudFrame {
            canvas: &mut canvas,
            font: &mut self.font,
            layout,
        };
        y = frame.draw_body_rows(y, snapshot);
        frame
            .canvas
            .fill_rect(PAD_X, y + 1, layout.content_w, 1, DIVIDER);
        y += 6;
        frame.canvas.draw_text(
            frame.font,
            FontWeight::Regular,
            PAD_X,
            y + layout.text_y_offset,
            "Shift+F12 hide",
            TEXT_MUTED,
        );

        HudSurfaceImage {
            width: u32::try_from(HUD_WIDTH).unwrap_or(u32::MAX),
            height: u32::try_from(height).unwrap_or(u32::MAX),
            pixels: canvas.into_bytes(),
        }
    }

    fn compute_layout(&mut self) -> RowLayout {
        let row_h = self
            .font
            .line_height()
            .saturating_add(ROW_PADDING_Y)
            .max(MIN_ROW_H);
        let text_y_offset = row_h.saturating_sub(self.font.line_height()) / 2;
        let content_w = HUD_WIDTH.saturating_sub(PAD_X * 2);
        let indent_w = self.font.cell_pitch().saturating_mul(2);
        let label_col_w = self
            .font
            .measure_text(FontWeight::Bold, "GPU")
            .saturating_add(self.font.cell_pitch());
        RowLayout {
            row_h,
            text_y_offset,
            content_w,
            indent_w,
            label_col_w,
        }
    }

    fn push_frame_ms(&mut self, frame_ms: f64) {
        let sanitized = if frame_ms.is_finite() && frame_ms > 0.0 {
            frame_ms
        } else {
            0.0
        };
        self.history[self.history_cursor] = sanitized;
        self.history_cursor = (self.history_cursor + 1) % SPARKLINE_LEN;
        if self.history_count < SPARKLINE_LEN {
            self.history_count += 1;
        }
    }

    fn draw_sparkline(&self, canvas: &mut ArgbCanvas, x: usize, y: usize, w: usize, h: usize) {
        canvas.fill_rect(x, y, w, h, SPARK_BG);
        canvas.fill_rect(x, y + h / 2, w, 1, SPARK_GRID);
        canvas.fill_rect(x, y + h - 1, w, 1, SPARK_GRID);
        if self.history_count == 0 {
            return;
        }
        let start = if self.history_count == SPARKLINE_LEN {
            self.history_cursor
        } else {
            0
        };
        let slot_w = (w / SPARKLINE_LEN).max(1);
        let bar_w = slot_w.saturating_sub(2).max(1);
        let offset_x = x + (SPARKLINE_LEN - self.history_count) * slot_w;

        for idx in 0..self.history_count {
            let sample = self.history[(start + idx) % SPARKLINE_LEN];
            let bar_h = sparkline_bar_height(sample, h.saturating_sub(2));
            if bar_h == 0 {
                continue;
            }
            let color = if sample <= 17.0 {
                TEXT_OK
            } else if sample <= 34.0 {
                TEXT_WARN
            } else {
                TEXT_ALERT
            };
            canvas.fill_rect(
                offset_x + idx * slot_w + 1,
                y + h - 1 - bar_h,
                bar_w,
                bar_h,
                color,
            );
        }
    }
}

fn sparkline_bar_height(frame_ms: f64, max_h: usize) -> usize {
    if !frame_ms.is_finite() || frame_ms <= 0.0 || max_h == 0 {
        return 0;
    }
    let ceiling_ms = 50.0;
    let clamped = frame_ms.min(ceiling_ms);
    let max_h_f = f64::from(u32::try_from(max_h).unwrap_or(1));
    let mut best = 1usize;
    for step in 1..=max_h {
        let threshold = ceiling_ms * f64::from(u32::try_from(step).unwrap_or(u32::MAX)) / max_h_f;
        if clamped >= threshold {
            best = step;
        }
    }
    best
}
