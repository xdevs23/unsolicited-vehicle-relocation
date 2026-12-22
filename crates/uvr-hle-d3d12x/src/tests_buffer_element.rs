// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferElement, BufferFormat, BufferFormatLayout, BufferNumericFormat};

fn element(stride: u32, format: BufferFormat) -> BufferElement {
    let Some(element) = BufferElement::new(stride, format) else {
        panic!("stride {stride} must be representable");
    };
    element
}

pub(crate) fn raw_element(stride: u32) -> BufferElement {
    element(stride, BufferFormat::RAW)
}

pub(crate) fn typed_element(
    stride: u32,
    layout: BufferFormatLayout,
    numeric: BufferNumericFormat,
) -> BufferElement {
    let Some(format) = BufferFormat::typed(layout, numeric) else {
        panic!("{layout:?} {numeric:?} must be a buffer format");
    };
    element(stride, format)
}

pub(crate) fn packed_float_element(stride: u32) -> BufferElement {
    typed_element(
        stride,
        BufferFormatLayout::R11G11B10,
        BufferNumericFormat::Float,
    )
}
