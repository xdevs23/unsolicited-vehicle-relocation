// SPDX-License-Identifier: MIT

use crate::com::{
    ComMethodSpec, IUNKNOWN_BASE_METHODS, REF_COUNTED_BASE_METHODS, join_and_pad_methods,
    join_methods, m, mf,
};

const XAUDIO2_VOICE_BASE_METHODS: [ComMethodSpec; 19] = [
    m(1),
    m(1),
    m(1),
    m(2),
    m(2),
    m(2),
    m(4),
    m(3),
    m(2),
    m(1),
    m(3),
    m(2),
    mf(2, 1 << 0),
    m(1),
    m(3),
    m(2),
    m(5),
    m(4),
    m(0),
];

pub(crate) const DSTORAGE_FACTORY_METHODS: [ComMethodSpec; 8] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(3), m(3), m(4), m(1), m(1)]);

pub(crate) const DSTORAGE_FACTORY_X_METHODS: [ComMethodSpec; 12] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [m(3), m(3), m(4), m(1), m(1), m(1), m(1), m(3), m(2)],
);

pub(crate) const DSTORAGE_QUEUE_METHODS: [ComMethodSpec; 24] = join_and_pad_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(1),
        m(2),
        m(2),
        m(0),
        m(2),
        m(0),
        m(0),
        m(1),
        m(1),
        m(1),
        m(1),
    ],
    m(4),
);

pub(crate) const DSTORAGE_FILE_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(0), m(1)]);

pub(crate) const DSTORAGE_STATUS_ARRAY_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(1), m(1)]);

pub(crate) const XG_TEXTURE_COMPUTER_METHODS: [ComMethodSpec; 12] = join_methods(
    REF_COUNTED_BASE_METHODS,
    [m(1), m(0), m(0), m(2), m(6), m(7), m(6), m(7), m(6), m(2)],
);

pub(crate) const GAME_INPUT_METHODS: [ComMethodSpec; 22] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(0),
        m(3),
        m(4),
        m(4),
        m(3),
        mf(6, 1 << 2),
        m(7),
        m(5),
        m(4),
        m(1),
        m(2),
        m(1),
        m(2),
        m(2),
        m(2),
        m(2),
        m(2),
        m(4),
        m(1),
    ],
);

pub(crate) const GAME_INPUT_READING_METHODS: [ComMethodSpec; 25] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(0),
        m(1),
        m(0),
        m(1),
        m(1),
        m(0),
        m(2),
        m(0),
        m(2),
        m(0),
        m(2),
        m(0),
        m(2),
        m(1),
        m(0),
        m(2),
        m(1),
        m(1),
        m(1),
        m(1),
        m(1),
        m(1),
    ],
);

pub(crate) const GAME_INPUT_DEVICE_METHODS: [ComMethodSpec; 19] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(0),
        m(0),
        m(1),
        m(3),
        m(1),
        mf(2, 1 << 1),
        m(1),
        m(1),
        m(0),
        m(0),
        m(3),
        m(2),
        m(1),
        m(1),
        m(2),
        m(6),
    ],
);

pub(crate) const XAUDIO2_METHODS: [ComMethodSpec; 13] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(1),
        m(1),
        mf(7, 1 << 3),
        m(7),
        m(7),
        m(0),
        m(0),
        m(1),
        m(1),
        m(2),
    ],
);

pub(crate) const XAUDIO2_MASTERING_VOICE_METHODS: [ComMethodSpec; 20] =
    join_methods(XAUDIO2_VOICE_BASE_METHODS, [m(1)]);

pub(crate) const XAUDIO2_SUBMIX_VOICE_METHODS: [ComMethodSpec; 19] = XAUDIO2_VOICE_BASE_METHODS;

pub(crate) const XAUDIO2_SOURCE_VOICE_METHODS: [ComMethodSpec; 29] = join_methods(
    XAUDIO2_VOICE_BASE_METHODS,
    [
        m(2),
        m(2),
        m(2),
        m(0),
        m(0),
        m(1),
        m(2),
        mf(2, 1 << 0),
        m(1),
        m(1),
    ],
);

pub(crate) const XSYSTEM_SANDBOX_API_METHODS: [ComMethodSpec; 8] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(3), m(3), m(3), m(3), m(3)]);

pub(crate) const ACP_HAL_METHODS: [ComMethodSpec; 12] = [
    m(2),
    m(0),
    m(5),
    m(1),
    m(0),
    m(0),
    m(1),
    m(0),
    m(2),
    m(2),
    m(2),
    m(0),
];
