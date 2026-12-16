// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont, point};

use crate::hud_bitmap::{BITMAP_LINE_HEIGHT, BITMAP_PITCH, rasterize_bitmap_glyph};

const ENV_HUD_FONT_REGULAR: &str = "UVR_HUD_FONT";
const ENV_HUD_FONT_BOLD: &str = "UVR_HUD_FONT_BOLD";
const HUD_FONT_PT_SIZE: f32 = 12.0;
const HUD_FONT_FALLBACK_PX_SCALE: f32 = 16.0;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum FontWeight {
    Regular,
    Bold,
}

#[derive(Clone, Copy, Debug)]
struct FontMetrics {
    cell_pitch: usize,
    ascent: i32,
    line_height: usize,
}

pub(crate) struct RasterGlyph {
    pub(crate) offset_x: i32,
    pub(crate) offset_y: i32,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) advance_x: f32,
    pub(crate) coverage: Vec<u8>,
}

enum FontBackend {
    Vector {
        regular: FontVec,
        bold: Option<FontVec>,
    },
    Bitmap,
}

pub(crate) struct HudFont {
    backend: FontBackend,
    metrics: FontMetrics,
    cache: HashMap<(FontWeight, char), RasterGlyph>,
}

impl HudFont {
    #[must_use]
    pub(crate) fn load_from_env() -> Self {
        let regular = env::var_os(ENV_HUD_FONT_REGULAR).filter(|v| !v.is_empty());
        let bold = env::var_os(ENV_HUD_FONT_BOLD).filter(|v| !v.is_empty());
        Self::from_paths(
            regular.as_deref().map(Path::new),
            bold.as_deref().map(Path::new),
        )
    }

    #[must_use]
    pub(crate) fn from_paths(regular: Option<&Path>, bold: Option<&Path>) -> Self {
        let regular_font = regular.and_then(load_font_vec);
        let bold_font = bold.and_then(load_font_vec);
        let backend = match (regular_font, bold_font) {
            (Some(reg), bold_opt) => FontBackend::Vector {
                regular: reg,
                bold: bold_opt,
            },
            (None, Some(bold_only)) => FontBackend::Vector {
                regular: bold_only,
                bold: None,
            },
            (None, None) => FontBackend::Bitmap,
        };
        let metrics = compute_metrics(&backend);
        Self {
            backend,
            metrics,
            cache: HashMap::new(),
        }
    }

    #[must_use]
    pub(crate) const fn cell_pitch(&self) -> usize {
        self.metrics.cell_pitch
    }

    #[must_use]
    pub(crate) const fn ascent(&self) -> i32 {
        self.metrics.ascent
    }

    #[must_use]
    pub(crate) const fn line_height(&self) -> usize {
        self.metrics.line_height
    }

    pub(crate) fn rasterize(&mut self, weight: FontWeight, ch: char) -> &RasterGlyph {
        let backend = &self.backend;
        self.cache
            .entry((weight, ch))
            .or_insert_with(|| rasterize_uncached(backend, weight, ch))
    }

    pub(crate) fn measure_text(&mut self, weight: FontWeight, text: &str) -> usize {
        let mut width = 0.0_f32;
        for ch in text.chars() {
            width += self.rasterize(weight, ch).advance_x;
        }
        f32_ceil_usize(width)
    }

    pub(crate) fn fit_text(&mut self, weight: FontWeight, text: &str, max_width: usize) -> String {
        if max_width == 0 {
            return String::new();
        }
        if self.measure_text(weight, text) <= max_width {
            return text.to_owned();
        }
        let ellipsis = "..";
        let ellipsis_w = self.measure_text(weight, ellipsis);
        let limit = if max_width <= ellipsis_w {
            usize_to_f32(max_width)
        } else {
            usize_to_f32(max_width - ellipsis_w)
        };
        let mut out = String::new();
        let mut acc = 0.0_f32;
        for ch in text.chars() {
            let adv = self.rasterize(weight, ch).advance_x;
            if acc + adv > limit {
                break;
            }
            acc += adv;
            out.push(ch);
        }
        if max_width > ellipsis_w {
            out.push_str(ellipsis);
        }
        out
    }
}

fn load_font_vec(path: &Path) -> Option<FontVec> {
    let bytes = fs::read(path).ok()?;
    FontVec::try_from_vec(bytes).ok()
}

fn font_px_scale(font: &FontVec) -> PxScale {
    font.pt_to_px_scale(HUD_FONT_PT_SIZE)
        .unwrap_or_else(|| PxScale::from(HUD_FONT_FALLBACK_PX_SCALE))
}

fn compute_metrics(backend: &FontBackend) -> FontMetrics {
    match backend {
        FontBackend::Vector { regular, .. } => {
            let scaled = regular.as_scaled(font_px_scale(regular));
            let cell_pitch = f32_ceil_usize(scaled.h_advance(scaled.glyph_id('M'))).max(1);
            let ascent = f32_ceil_i32(scaled.ascent()).max(1);
            let line_height = f32_ceil_usize(scaled.height() + scaled.line_gap().max(0.0)).max(1);
            FontMetrics {
                cell_pitch,
                ascent,
                line_height,
            }
        }
        FontBackend::Bitmap => FontMetrics {
            cell_pitch: BITMAP_PITCH,
            ascent: i32::try_from(BITMAP_LINE_HEIGHT).unwrap_or(14),
            line_height: BITMAP_LINE_HEIGHT,
        },
    }
}

fn rasterize_uncached(backend: &FontBackend, weight: FontWeight, ch: char) -> RasterGlyph {
    match backend {
        FontBackend::Vector { regular, bold } => {
            let font = match weight {
                FontWeight::Regular => regular,
                FontWeight::Bold => bold.as_ref().unwrap_or(regular),
            };
            rasterize_vector_glyph(font, ch)
        }
        FontBackend::Bitmap => rasterize_bitmap_glyph(ch),
    }
}

fn rasterize_vector_glyph(font: &FontVec, ch: char) -> RasterGlyph {
    let scale = font_px_scale(font);
    let scaled = font.as_scaled(scale);
    let glyph_id = font.glyph_id(ch);
    let advance_x = scaled.h_advance(glyph_id).max(0.0);
    let positioned = glyph_id.with_scale_and_position(scale, point(0.0, 0.0));
    let Some(outlined) = font.outline_glyph(positioned) else {
        return RasterGlyph {
            offset_x: 0,
            offset_y: 0,
            width: 0,
            height: 0,
            advance_x,
            coverage: Vec::new(),
        };
    };

    let bounds = outlined.px_bounds();
    let width = f32_ceil_usize(bounds.width());
    let height = f32_ceil_usize(bounds.height());
    let mut coverage = vec![0u8; width.saturating_mul(height)];
    outlined.draw(|gx, gy, cov| {
        if let (Ok(px), Ok(py)) = (usize::try_from(gx), usize::try_from(gy))
            && px < width
            && py < height
        {
            coverage[py * width + px] = coverage_to_u8(cov);
        }
    });

    RasterGlyph {
        offset_x: f32_floor_i32(bounds.min.x),
        offset_y: f32_floor_i32(bounds.min.y),
        width,
        height,
        advance_x,
        coverage,
    }
}

#[must_use]
pub(crate) fn usize_to_f32(value: usize) -> f32 {
    f32::from(u16::try_from(value).unwrap_or(u16::MAX))
}

#[must_use]
pub(crate) fn f32_round_i32(value: f32) -> i32 {
    f32_trunc_i32(value.round())
}

fn f32_floor_i32(value: f32) -> i32 {
    f32_trunc_i32(value.floor())
}

fn f32_ceil_i32(value: f32) -> i32 {
    f32_trunc_i32(value.ceil())
}

fn f32_ceil_usize(value: f32) -> usize {
    usize::try_from(f32_ceil_i32(value).max(0)).unwrap_or(0)
}

fn coverage_to_u8(coverage: f32) -> u8 {
    let clamped = coverage.clamp(0.0, 1.0);
    let rounded = f32_round_i32(clamped * 255.0).clamp(0, 255);
    u8::try_from(rounded).unwrap_or(0)
}

fn f32_trunc_i32(value: f32) -> i32 {
    if !value.is_finite() {
        return 0;
    }
    let bits = value.to_bits();
    let negative = (bits >> 31) != 0;
    let exp_bits = (bits >> 23) & 0xFF;
    if exp_bits < 127 {
        return 0;
    }
    let exp = exp_bits - 127;
    if exp >= 30 {
        return if negative { i32::MIN } else { i32::MAX };
    }
    let sig = (1u32 << 23) | (bits & 0x007F_FFFF);
    let mag = if exp >= 23 {
        sig << (exp - 23)
    } else {
        sig >> (23 - exp)
    };
    let mag_i32 = i32::try_from(mag).unwrap_or(i32::MAX);
    if negative { -mag_i32 } else { mag_i32 }
}

#[cfg(test)]
mod tests {
    use super::{
        FontBackend, FontWeight, HudFont, coverage_to_u8, f32_ceil_i32, f32_floor_i32,
        f32_round_i32, f32_trunc_i32,
    };

    #[test]
    fn float_conversion_helpers_handle_boundaries_and_coverage() {
        assert_eq!(f32_trunc_i32(0.0), 0);
        assert_eq!(f32_trunc_i32(-0.0), 0);
        assert_eq!(f32_trunc_i32(13.9), 13);
        assert_eq!(f32_trunc_i32(-13.9), -13);
        assert_eq!(f32_floor_i32(-13.1), -14);
        assert_eq!(f32_ceil_i32(13.08), 14);
        assert_eq!(f32_round_i32(7.5), 8);
        assert_eq!(f32_trunc_i32(f32::NAN), 0);
        assert_eq!(f32_trunc_i32(f32::INFINITY), 0);
        assert_eq!(coverage_to_u8(-0.2), 0);
        assert_eq!(coverage_to_u8(0.0), 0);
        assert_eq!(coverage_to_u8(0.5), 128);
        assert_eq!(coverage_to_u8(1.0), 255);
        assert_eq!(coverage_to_u8(1.5), 255);
    }

    #[test]
    fn bitmap_fallback_caches_glyphs_and_measures_text() {
        let mut font = HudFont::from_paths(None, None);
        assert!(matches!(font.backend, FontBackend::Bitmap));
        assert_eq!(font.measure_text(FontWeight::Bold, "UVR"), 36);
        let cached_after_first = font.cache.len();
        assert_eq!(cached_after_first, 3);
        assert_eq!(font.measure_text(FontWeight::Bold, "UVR"), 36);
        assert_eq!(font.cache.len(), cached_after_first);
        assert_eq!(
            font.fit_text(FontWeight::Regular, "world_chunk.bin", 60),
            "wor.."
        );
    }

    #[test]
    fn env_vector_font_rasterizes_antialiased_glyphs_when_present() {
        let mut font = HudFont::load_from_env();
        if !matches!(font.backend, FontBackend::Vector { .. }) {
            return;
        }
        let regular_coverage = font.rasterize(FontWeight::Regular, 'O').coverage.clone();
        assert!(regular_coverage.iter().any(|&c| c > 0 && c < 255));
        let bold_coverage = font.rasterize(FontWeight::Bold, 'O').coverage.clone();
        assert!(bold_coverage.iter().any(|&c| c > 0 && c < 255));
        let cached = font.cache.len();
        assert_eq!(cached, 2);
        assert!(font.measure_text(FontWeight::Regular, "O") > 0);
        assert_eq!(font.cache.len(), cached);
    }
}
