// SPDX-License-Identifier: MIT

use crate::com::{ComMethodSpec, IUNKNOWN_BASE_METHODS, join_methods, join_pad_with_slots, m};

pub(crate) const XNETWORKING_API_METHODS: [ComMethodSpec; 18] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(1),
        m(1),
        m(2),
        m(4),
        m(2),
        m(2),
        m(2),
        m(5),
        m(2),
        m(2),
        m(5),
        m(2),
        m(1),
        m(4),
        m(2),
    ],
);

pub(crate) const XPACKAGE_API_METHODS: [ComMethodSpec; 40] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(2),
        m(0),
        m(6),
        m(1),
        m(2),
        m(1),
        m(4),
        m(3),
        m(2),
        m(4),
        m(5),
        m(3),
        m(5),
        m(6),
        m(2),
        m(5),
        m(3),
        m(4),
        m(4),
        m(4),
        m(4),
        m(4),
        m(3),
        m(1),
        m(4),
        m(4),
        m(4),
        m(4),
        m(4),
        m(4),
        m(4),
        m(1),
        m(4),
        m(4),
        m(2),
        m(2),
        m(4),
    ],
);

pub(crate) const XSTORE_API_METHODS: [ComMethodSpec; 76] = join_pad_with_slots(
    IUNKNOWN_BASE_METHODS,
    [],
    m(4),
    [
        (3, m(2)),
        (4, m(1)),
        (5, m(4)),
        (6, m(2)),
        (9, m(4)),
        (10, m(2)),
        (15, m(3)),
        (16, m(1)),
        (17, m(2)),
        (18, m(2)),
        (19, m(1)),
        (20, m(3)),
        (21, m(2)),
        (22, m(1)),
        (23, m(1)),
        (28, m(2)),
        (29, m(2)),
        (33, m(3)),
        (34, m(2)),
        (35, m(5)),
        (36, m(1)),
        (37, m(4)),
        (38, m(2)),
        (39, m(3)),
        (40, m(4)),
        (41, m(2)),
        (42, m(3)),
        (49, m(5)),
        (50, m(1)),
        (53, m(6)),
        (54, m(1)),
        (55, m(2)),
        (56, m(2)),
        (57, m(3)),
        (60, m(4)),
        (61, m(1)),
        (62, m(4)),
        (63, m(2)),
        (64, m(3)),
        (65, m(3)),
        (66, m(5)),
        (67, m(3)),
        (68, m(5)),
        (69, m(3)),
        (71, m(3)),
        (72, m(2)),
        (75, m(3)),
    ],
);

pub(crate) const XGAME_API_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(1), m(3)]);

pub(crate) const XPERSISTENT_LOCAL_STORAGE_API_METHODS: [ComMethodSpec; 8] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(1), m(3), m(1), m(2), m(1)]);

pub(crate) const XDISPLAY_HDR_API_METHODS: [ComMethodSpec; 5] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(0), m(2)]);

pub(crate) const XGAMERUNTIME_FEATURE_API_METHODS: [ComMethodSpec; 4] =
    join_methods(IUNKNOWN_BASE_METHODS, [m(1)]);

pub(crate) const XSPEECH_SYNTHESIZER_API_METHODS: [ComMethodSpec; 22] = join_methods(
    IUNKNOWN_BASE_METHODS,
    [
        m(3),
        m(3),
        m(3),
        m(3),
        m(3),
        m(2),
        m(1),
        m(1),
        m(1),
        m(2),
        m(3),
        m(1),
        m(2),
        m(4),
        m(3),
        m(3),
        m(3),
        m(3),
        m(3),
    ],
);
