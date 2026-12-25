// SPDX-License-Identifier: MIT

use crate::descriptor_mem::va_target::ResolvedVaTarget;
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::state::CbvSrvUavDescriptor;
use crate::tests_buffer_element::packed_float_element;

const VALID_VA: u64 = 0x0000_2345_6789_0000;
const VALID_W3: u32 = 0x0002_4FAC;

fn encode_words(words: [u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (idx, word) in words.into_iter().enumerate() {
        out[idx * 4..(idx + 1) * 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn encode_vsharp_raw(
    gpu_va: u64,
    w1_extra: u32,
    stride: u32,
    num_records: u32,
    word3: u32,
    upper: [u32; 4],
) -> [u8; 32] {
    let Ok(lo) = u32::try_from(gpu_va & 0xFFFF_FFFF) else {
        panic!("low 32-bit mask must fit in u32");
    };
    let Ok(hi) = u32::try_from((gpu_va >> 32) & 0xFFFF) else {
        panic!("high 16-bit mask must fit in u32");
    };
    let w1 = hi | ((stride & 0x3FFF) << 16) | w1_extra;
    encode_words([
        lo,
        w1,
        num_records,
        word3,
        upper[0],
        upper[1],
        upper[2],
        upper[3],
    ])
}

fn registered_target() -> ResolvedVaTarget {
    ResolvedVaTarget {
        resource_handle: 55,
        offset: 64,
        byte_size: 4096,
        is_image: false,
        resource_format: uvr_gfx_core::PixelFormat::Unknown,
    }
}

#[test]
fn vsharp_accepts_w1_swizzle_enable_and_rejects_noncanonical_va() {
    let swizzle_enabled = encode_vsharp_raw(VALID_VA, 1u32 << 31, 16, 8, VALID_W3, [0; 4]);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(swizzle_enabled, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: VALID_VA,
                size: 128,
                is_uav: false,
                element: packed_float_element(16),
            }
        ))
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(swizzle_enabled, |_| Some(registered_target())),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: 55,
            offset: 64,
            size: 128,
            is_uav: false,
            element: packed_float_element(16),
        }))
    );

    let noncanonical_min = encode_vsharp_raw(0x0000_8000_0000_0000, 0, 16, 8, VALID_W3, [0; 4]);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(noncanonical_min, |_| None),
        None
    );
    let noncanonical_high = encode_vsharp_raw(0x0000_FFFF_1234_0000, 0, 16, 8, VALID_W3, [0; 4]);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(noncanonical_high, |_| Some(registered_target())),
        None
    );

    let max_canonical_va = 0x0000_7FFF_FFFF_0000u64;
    let valid_canonical = encode_vsharp_raw(max_canonical_va, 0, 16, 8, VALID_W3, [0; 4]);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(valid_canonical, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: max_canonical_va,
                size: 128,
                is_uav: false,
                element: packed_float_element(16),
            }
        ))
    );
}

#[test]
fn vsharp_rejects_zero_format_and_reserved_dst_selectors() {
    let format_zero_w3 = VALID_W3 & !(0x7Fu32 << 12);
    assert_ne!(format_zero_w3, 0);
    let format_zero = encode_vsharp_raw(VALID_VA, 0, 16, 8, format_zero_w3, [0; 4]);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(format_zero, |_| None),
        None
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(format_zero, |_| Some(registered_target())),
        None
    );

    let three_ch_base = (36u32 << 12) | 4 | (5 << 3) | (6 << 6) | (1 << 9);
    let four_ch_base = (56u32 << 12) | 4 | (5 << 3) | (6 << 6) | (7 << 9);
    for shift in [0u32, 3, 6, 9] {
        for bad_sel in [2u32, 3] {
            let bad_w3 = (VALID_W3 & !(0x7u32 << shift)) | (bad_sel << shift);
            let bad_desc = encode_vsharp_raw(VALID_VA, 0, 16, 8, bad_w3, [0; 4]);
            assert_eq!(
                decode_raw_descriptor_bytes_with_va(bad_desc, |_| None),
                None
            );
            assert_eq!(
                decode_raw_descriptor_bytes_with_va(bad_desc, |_| Some(registered_target())),
                None
            );
        }
        for ok_sel in [0u32, 1, 4, 5, 6] {
            let ok_w3 = (three_ch_base & !(0x7u32 << shift)) | (ok_sel << shift);
            let ok_desc = encode_vsharp_raw(VALID_VA, 0, 16, 8, ok_w3, [0; 4]);
            assert_eq!(
                decode_raw_descriptor_bytes_with_va(ok_desc, |_| None),
                Some(DescriptorSlotState::Valid(
                    CbvSrvUavDescriptor::RawUmaBuffer {
                        gpu_va: VALID_VA,
                        size: 128,
                        is_uav: false,
                        element: packed_float_element(16),
                    }
                ))
            );
        }
        let bad_alpha_3ch = (three_ch_base & !(0x7u32 << shift)) | (7u32 << shift);
        let expected_3ch_alpha = shift == 9;
        assert_eq!(
            decode_raw_descriptor_bytes_with_va(
                encode_vsharp_raw(VALID_VA, 0, 16, 8, bad_alpha_3ch, [0; 4]),
                |_| None,
            )
            .is_some(),
            expected_3ch_alpha
        );
        for ok_sel in [0u32, 1, 4, 5, 6, 7] {
            let ok_w3 = (four_ch_base & !(0x7u32 << shift)) | (ok_sel << shift);
            let ok_desc = encode_vsharp_raw(VALID_VA, 0, 16, 8, ok_w3, [0; 4]);
            assert!(decode_raw_descriptor_bytes_with_va(ok_desc, |_| None).is_some());
        }
    }
}

#[test]
fn vsharp_accepts_oob_select_raw_regardless_of_stride() {
    let oob_raw_w3 = VALID_W3 | (3u32 << 28);
    let nonzero_stride = encode_vsharp_raw(VALID_VA, 0, 16, 512, oob_raw_w3, [0; 4]);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(nonzero_stride, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: VALID_VA,
                size: 512,
                is_uav: false,
                element: packed_float_element(16),
            }
        ))
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(nonzero_stride, |_| Some(registered_target())),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: 55,
            offset: 64,
            size: 512,
            is_uav: false,
            element: packed_float_element(16),
        }))
    );

    let zero_stride = encode_vsharp_raw(VALID_VA, 0, 0, 512, oob_raw_w3, [0; 4]);
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(zero_stride, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: VALID_VA,
                size: 512,
                is_uav: false,
                element: packed_float_element(0),
            }
        ))
    );
}
