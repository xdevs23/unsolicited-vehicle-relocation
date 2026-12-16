// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::hud_font::{FontWeight, HudFont, f32_round_i32, usize_to_f32};

#[derive(Clone, Copy)]
pub(crate) struct Rgba(pub(crate) u8, pub(crate) u8, pub(crate) u8, pub(crate) u8);

const BG_CARD: Rgba = Rgba(12, 14, 18, 208);
const BORDER_CARD: Rgba = Rgba(255, 255, 255, 32);
const ACCENT_AMBER: Rgba = Rgba(245, 166, 35, 244);
const SHADOW: Rgba = Rgba(0, 0, 0, 175);
const ACCENT_H: usize = 3;
const CORNER_RADIUS: usize = 6;

pub(crate) struct ArgbCanvas {
    width: usize,
    height: usize,
    pixels: Vec<u32>,
}

impl ArgbCanvas {
    #[must_use]
    pub(crate) fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![0; width.saturating_mul(height)],
        }
    }

    pub(crate) fn draw_card(&mut self) {
        for y in 0..self.height {
            for x in 0..self.width {
                if !inside_rounded_rect(x, y, self.width, self.height, CORNER_RADIUS) {
                    continue;
                }
                self.blend_px(x, y, BG_CARD);
                if y < ACCENT_H {
                    self.blend_px(x, y, ACCENT_AMBER);
                } else if is_rounded_border(x, y, self.width, self.height, CORNER_RADIUS) {
                    self.blend_px(x, y, BORDER_CARD);
                }
            }
        }
    }

    pub(crate) fn fill_rect(&mut self, x: usize, y: usize, w: usize, h: usize, color: Rgba) {
        let x_end = x.saturating_add(w).min(self.width);
        let y_end = y.saturating_add(h).min(self.height);
        for py in y..y_end {
            for px in x..x_end {
                self.blend_px(px, py, color);
            }
        }
    }

    pub(crate) fn fill_rounded_rect(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        radius: usize,
        color: Rgba,
    ) {
        let x_end = x.saturating_add(w).min(self.width);
        let y_end = y.saturating_add(h).min(self.height);
        for py in y..y_end {
            for px in x..x_end {
                if inside_rounded_rect(px - x, py - y, w, h, radius) {
                    self.blend_px(px, py, color);
                }
            }
        }
    }

    pub(crate) fn draw_text(
        &mut self,
        font: &mut HudFont,
        weight: FontWeight,
        x: usize,
        y: usize,
        text: &str,
        color: Rgba,
    ) {
        self.draw_text_raw(
            font,
            weight,
            x.saturating_add(1),
            y.saturating_add(1),
            text,
            SHADOW,
        );
        self.draw_text_raw(font, weight, x, y, text, color);
    }

    pub(crate) fn draw_text_no_shadow(
        &mut self,
        font: &mut HudFont,
        weight: FontWeight,
        x: usize,
        y: usize,
        text: &str,
        color: Rgba,
    ) {
        self.draw_text_raw(font, weight, x, y, text, color);
    }

    fn draw_text_raw(
        &mut self,
        font: &mut HudFont,
        weight: FontWeight,
        x: usize,
        y: usize,
        text: &str,
        color: Rgba,
    ) {
        let mut pen_x = usize_to_f32(x);
        let baseline_y = i32::try_from(y)
            .unwrap_or(i32::MAX)
            .saturating_add(font.ascent());
        for ch in text.chars() {
            let cursor_x = f32_round_i32(pen_x);
            if usize::try_from(cursor_x).is_ok_and(|px| px >= self.width) {
                break;
            }
            let glyph = font.rasterize(weight, ch);
            let origin_x = cursor_x.saturating_add(glyph.offset_x);
            let origin_y = baseline_y.saturating_add(glyph.offset_y);
            for gy in 0..glyph.height {
                let Ok(dy) = i32::try_from(gy) else {
                    break;
                };
                let Ok(py) = usize::try_from(origin_y.saturating_add(dy)) else {
                    continue;
                };
                if py >= self.height {
                    continue;
                }
                let row_offset = gy * glyph.width;
                for gx in 0..glyph.width {
                    let cov = glyph.coverage[row_offset + gx];
                    if cov == 0 {
                        continue;
                    }
                    let Ok(dx) = i32::try_from(gx) else {
                        break;
                    };
                    let Ok(px) = usize::try_from(origin_x.saturating_add(dx)) else {
                        continue;
                    };
                    if px < self.width {
                        self.blend_px_coverage(px, py, color, cov);
                    }
                }
            }
            pen_x += glyph.advance_x;
        }
    }

    fn blend_px(&mut self, x: usize, y: usize, src: Rgba) {
        self.blend_px_coverage(x, y, src, 255);
    }

    fn blend_px_coverage(&mut self, x: usize, y: usize, src: Rgba, coverage: u8) {
        if x >= self.width || y >= self.height || src.3 == 0 || coverage == 0 {
            return;
        }
        let sa = (u16::from(src.3) * u16::from(coverage) + 127) / 255;
        if sa == 0 {
            return;
        }
        let idx = y * self.width + x;
        let dst = self.pixels[idx];
        let da = u16::from(u8::try_from((dst >> 24) & 0xFF).unwrap_or(0));
        let dr = u16::from(u8::try_from((dst >> 16) & 0xFF).unwrap_or(0));
        let dg = u16::from(u8::try_from((dst >> 8) & 0xFF).unwrap_or(0));
        let db = u16::from(u8::try_from(dst & 0xFF).unwrap_or(0));

        let sr = (u16::from(src.0) * sa + 127) / 255;
        let sg = (u16::from(src.1) * sa + 127) / 255;
        let sb = (u16::from(src.2) * sa + 127) / 255;
        let inv = 255 - sa;

        let out_a = (sa + (da * inv + 127) / 255).min(255);
        let out_r = (sr + (dr * inv + 127) / 255).min(out_a);
        let out_g = (sg + (dg * inv + 127) / 255).min(out_a);
        let out_b = (sb + (db * inv + 127) / 255).min(out_a);

        self.pixels[idx] = (u32::from(out_a) << 24)
            | (u32::from(out_r) << 16)
            | (u32::from(out_g) << 8)
            | u32::from(out_b);
    }

    #[must_use]
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.pixels.len().saturating_mul(4));
        for px in self.pixels {
            bytes.extend_from_slice(&px.to_le_bytes());
        }
        bytes
    }
}

fn inside_rounded_rect(px: usize, py: usize, width: usize, height: usize, radius: usize) -> bool {
    if width == 0 || height == 0 || px >= width || py >= height {
        return false;
    }
    let eff_radius = radius.min(width / 2).min(height / 2);
    let dx = if px < eff_radius {
        eff_radius - px
    } else if px >= width.saturating_sub(eff_radius) {
        px - (width - 1 - eff_radius)
    } else {
        0
    };
    let dy = if py < eff_radius {
        eff_radius - py
    } else if py >= height.saturating_sub(eff_radius) {
        py - (height - 1 - eff_radius)
    } else {
        0
    };
    dx * dx + dy * dy <= eff_radius * eff_radius
}

fn is_rounded_border(px: usize, py: usize, width: usize, height: usize, radius: usize) -> bool {
    px == 0
        || py == 0
        || px + 1 == width
        || py + 1 == height
        || !inside_rounded_rect(px.saturating_sub(1), py, width, height, radius)
        || !inside_rounded_rect(px + 1, py, width, height, radius)
        || !inside_rounded_rect(px, py.saturating_sub(1), width, height, radius)
        || !inside_rounded_rect(px, py + 1, width, height, radius)
}
