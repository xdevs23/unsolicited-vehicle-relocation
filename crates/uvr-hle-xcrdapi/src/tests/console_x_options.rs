// SPDX-License-Identifier: MIT

use uvr_runtime_core::{BcPackFormat, DecompressionCodec};

use crate::abi::{
    DSTORAGE_SOURCE_MEMORY, DSTORAGE_X_BCPACK_SHIFT, DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT,
    DSTORAGE_X_SOURCE_PHYSICAL_PAGES_BIT, DSTORAGE_X_SOURCE_TYPE_SHIFT, DSTORAGE_X_SWIZZLE_SHIFT,
    DSTORAGE_X_ZLIB_BIT, DStorageRequestX, decode_console_x_options,
};

#[test]
fn console_x_options_bitfield_and_bcpack_decode() {
    let options = DSTORAGE_X_ZLIB_BIT
        | (3u64 << DSTORAGE_X_BCPACK_SHIFT)
        | (0x1234u64 << DSTORAGE_X_SWIZZLE_SHIFT)
        | DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT
        | (u64::from(DSTORAGE_SOURCE_MEMORY) << DSTORAGE_X_SOURCE_TYPE_SHIFT)
        | DSTORAGE_X_SOURCE_PHYSICAL_PAGES_BIT;
    let req = DStorageRequestX {
        options,
        destination: 0,
        destination_reserved: 0x0003_ABCD,
        destination_size: 0,
        destination_pad: 0,
        source_file_or_ptr: 0,
        source_offset: 0x0005_1234,
        source_size: 0,
        intermediate_size: 0,
        cancellation_tag: 0,
        name_ptr: 0,
    };
    assert!(req.zlib_decompress());
    assert_eq!(req.bcpack_mode(), 3);
    assert_eq!(req.swizzle_mode(), 0x1234);
    assert!(req.destination_is_physical_pages());
    assert_eq!(req.destination_page_offset(), 0xABCD);
    assert_eq!(req.source_type(), DSTORAGE_SOURCE_MEMORY);
    assert!(req.source_is_physical_pages());
    assert_eq!(req.source_page_offset(), 0x1234);
    assert_eq!(
        decode_console_x_options(0, 0),
        Some(DecompressionCodec::None)
    );
    assert_eq!(
        decode_console_x_options(DSTORAGE_X_ZLIB_BIT, 0),
        Some(DecompressionCodec::Zlib)
    );
    for (mode, format) in [
        (1u64, BcPackFormat::Bc1),
        (3, BcPackFormat::Bc3),
        (4, BcPackFormat::Bc4),
        (5, BcPackFormat::Bc5),
        (6, BcPackFormat::Bc6h),
        (7, BcPackFormat::Bc7),
    ] {
        let bc_opts = mode << DSTORAGE_X_BCPACK_SHIFT;
        let chained = DSTORAGE_X_ZLIB_BIT | bc_opts;
        assert_eq!(
            decode_console_x_options(bc_opts, 0),
            Some(DecompressionCodec::BcPack(format))
        );
        assert!(decode_console_x_options(chained, 0).is_none());
        assert_eq!(
            decode_console_x_options(chained, 256),
            Some(DecompressionCodec::ZlibThenBcPack {
                format,
                intermediate_len: 256,
            })
        );
    }
    for mode in [2u64, 8, 9, 10, 11, 12, 13, 14, 15] {
        let bc_opts = mode << DSTORAGE_X_BCPACK_SHIFT;
        assert!(decode_console_x_options(bc_opts, 0).is_none());
        assert!(decode_console_x_options(DSTORAGE_X_ZLIB_BIT | bc_opts, 256).is_none());
    }
}
