// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::com::{ComMethodSpec, IUNKNOWN_BASE_METHODS, join_methods, m, mf};

pub(crate) const WASAPI_CLASS_FACTORY_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(3), m(1)]);

pub(crate) const MM_DEVICE_ENUMERATOR_METHODS: [ComMethodSpec; 8] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(3), m(3), m(2), m(1), m(1)]);

pub(crate) const MM_DEVICE_COLLECTION_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(1), m(2)]);

pub(crate) const MM_DEVICE_METHODS: [ComMethodSpec; 7] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(4), m(2), m(1), m(1)]);

pub(crate) const AUDIO_FORMAT_ENUMERATOR_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(1), m(2)]);

pub(crate) const SPATIAL_AUDIO_CLIENT_METHODS: [ComMethodSpec; 11] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [m(4), m(1), m(1), m(1), m(2), m(1), m(2), m(3)],
);

pub(crate) const SPATIAL_AUDIO_OBJECT_RENDER_STREAM_METHODS: [ComMethodSpec; 11] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [m(1), m(2), m(0), m(0), m(0), m(2), m(0), m(2)],
);

pub(crate) const SPATIAL_AUDIO_OBJECT_METHODS: [ComMethodSpec; 9] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(2),
        m(1),
        m(1),
        m(1),
        mf(3, (1 << 0) | (1 << 1) | (1 << 2)),
        mf(1, 1 << 0),
    ],
);

pub(crate) const AUDIO_CLIENT_METHODS: [ComMethodSpec; 15] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(6),
        m(1),
        m(1),
        m(1),
        m(3),
        m(1),
        m(2),
        m(0),
        m(0),
        m(0),
        m(1),
        m(2),
    ],
);

pub(crate) const AUDIO_RENDER_CLIENT_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(2), m(2)]);

pub(crate) const PROPERTY_STORE_METHODS: [ComMethodSpec; 8] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(1), m(2), m(2), m(2), m(0)]);
