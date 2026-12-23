// SPDX-License-Identifier: MIT

use std::fmt::Write as _;

use uvr_bridge_abi::{GUEST_CLOCK_STALL_GRACE_TICKS, GUEST_CLOCK_TICKS_PER_MILLISECOND};

use crate::shim_gen::ShimGenError;

const GUEST_CLOCK_STALL_GRACE_MILLISECONDS: u64 =
    GUEST_CLOCK_STALL_GRACE_TICKS / GUEST_CLOCK_TICKS_PER_MILLISECOND;

pub(crate) fn append_guest_clock_sleep(out: &mut String) -> Result<(), ShimGenError> {
    write!(
        out,
        "
__declspec(dllimport) DWORD __stdcall SleepEx(DWORD milliseconds, BOOL alertable);

enum uvr_guest_sleep_constant {{
    UVR_GUEST_CLOCK_STALL_GRACE_MS = {GUEST_CLOCK_STALL_GRACE_MILLISECONDS}u,
    UVR_GUEST_CLOCK_TICKS_PER_MS = {GUEST_CLOCK_TICKS_PER_MILLISECOND}u
}};

static const DWORD UVR_SLEEP_INFINITE = UINT32_MAX;

static uint64_t uvr_guest_sleep_target(uint64_t start, DWORD milliseconds) {{
    uint64_t duration = (uint64_t)milliseconds * UVR_GUEST_CLOCK_TICKS_PER_MS;
    return duration > UINT64_MAX - start ? UINT64_MAX : start + duration;
}}

static DWORD uvr_finite_sleep_milliseconds(uint64_t ticks) {{
    uint64_t milliseconds = ticks / UVR_GUEST_CLOCK_TICKS_PER_MS;
    if (ticks % UVR_GUEST_CLOCK_TICKS_PER_MS != 0u) {{
        milliseconds += 1u;
    }}
    return milliseconds < UVR_SLEEP_INFINITE ? (DWORD)milliseconds : UVR_SLEEP_INFINITE - 1u;
}}

static DWORD __stdcall uvr_guest_sleep_ex(DWORD milliseconds, BOOL alertable) {{
    if (milliseconds <= UVR_GUEST_CLOCK_STALL_GRACE_MS || milliseconds == UVR_SLEEP_INFINITE) {{
        return SleepEx(milliseconds, alertable);
    }}
    uint64_t target = uvr_guest_sleep_target(uvr_guest_clock_ticks(), milliseconds);
    DWORD wake_reason = SleepEx(milliseconds, alertable);
    while (wake_reason == 0u) {{
        uint64_t now = uvr_guest_clock_ticks();
        if (now >= target) {{
            break;
        }}
        wake_reason = SleepEx(uvr_finite_sleep_milliseconds(target - now), alertable);
    }}
    return wake_reason;
}}

static void __stdcall uvr_guest_sleep(DWORD milliseconds) {{
    (void)uvr_guest_sleep_ex(milliseconds, 0);
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}
