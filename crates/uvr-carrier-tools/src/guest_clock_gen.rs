// SPDX-License-Identifier: MIT

use std::fmt::Write as _;
use std::mem::{align_of, offset_of, size_of};

use uvr_bridge_abi::{
    GUEST_CLOCK_EPOCH_SLOTS, GUEST_CLOCK_STALL_GRACE_TICKS, GUEST_CLOCK_STALL_SLOWDOWN,
    GUEST_CLOCK_TICKS_PER_MILLISECOND, GuestClockBlock, GuestClockEpochSlot,
    GuestClockRegisterArgs,
};

use crate::guest_clock_import_gen::append_guest_clock_imports;
use crate::guest_clock_sleep_gen::append_guest_clock_sleep;
use crate::shim_gen::ShimGenError;

pub(crate) fn append_guest_clock_types(out: &mut String) -> Result<(), ShimGenError> {
    let slot_size = size_of::<GuestClockEpochSlot>();
    let slot_align = align_of::<GuestClockEpochSlot>();
    let slot_off_gen = offset_of!(GuestClockEpochSlot, slot_gen);
    let slot_off_raw = offset_of!(GuestClockEpochSlot, base_raw);
    let slot_off_guest = offset_of!(GuestClockEpochSlot, base_guest);
    let slot_off_active = offset_of!(GuestClockEpochSlot, stall_active);
    let slot_off_reserved = offset_of!(GuestClockEpochSlot, reserved);

    let block_size = size_of::<GuestClockBlock>();
    let block_align = align_of::<GuestClockBlock>();
    let block_off_active_gen = offset_of!(GuestClockBlock, active_gen);
    let block_off_last_guest = offset_of!(GuestClockBlock, last_guest);
    let block_off_depth = offset_of!(GuestClockBlock, scope_depth);
    let block_off_lock = offset_of!(GuestClockBlock, writer_lock);
    let block_off_slots = offset_of!(GuestClockBlock, slots);

    let args_size = size_of::<GuestClockRegisterArgs>();
    let args_off_ptr = offset_of!(GuestClockRegisterArgs, block_ptr);
    let args_off_enabled = offset_of!(GuestClockRegisterArgs, dilation_enabled);
    let args_off_status = offset_of!(GuestClockRegisterArgs, status);

    write!(
        out,
        "
struct uvr_guest_clock_epoch_slot {{
    uint64_t slot_gen;
    uint64_t base_raw;
    uint64_t base_guest;
    uint32_t stall_active;
    uint32_t reserved;
}};

struct uvr_guest_clock_block {{
    uint64_t active_gen;
    uint64_t last_guest;
    uint32_t scope_depth;
    uint32_t writer_lock;
    struct uvr_guest_clock_epoch_slot slots[{GUEST_CLOCK_EPOCH_SLOTS}];
}} __attribute__((aligned({block_align})));

struct uvr_guest_clock_register_args {{
    uint64_t block_ptr;
    uint32_t dilation_enabled;
    int32_t status;
}};

_Static_assert(sizeof(struct uvr_guest_clock_epoch_slot) == {slot_size}, \"uvr_guest_clock_epoch_slot size\");
_Static_assert(_Alignof(struct uvr_guest_clock_epoch_slot) == {slot_align}, \"uvr_guest_clock_epoch_slot align\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, slot_gen) == {slot_off_gen}, \"uvr_guest_clock_epoch_slot.slot_gen\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, base_raw) == {slot_off_raw}, \"uvr_guest_clock_epoch_slot.base_raw\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, base_guest) == {slot_off_guest}, \"uvr_guest_clock_epoch_slot.base_guest\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, stall_active) == {slot_off_active}, \"uvr_guest_clock_epoch_slot.stall_active\");
_Static_assert(offsetof(struct uvr_guest_clock_epoch_slot, reserved) == {slot_off_reserved}, \"uvr_guest_clock_epoch_slot.reserved\");

_Static_assert(sizeof(struct uvr_guest_clock_block) == {block_size}, \"uvr_guest_clock_block size\");
_Static_assert(_Alignof(struct uvr_guest_clock_block) == {block_align}, \"uvr_guest_clock_block align\");
_Static_assert(offsetof(struct uvr_guest_clock_block, active_gen) == {block_off_active_gen}, \"uvr_guest_clock_block.active_gen\");
_Static_assert(offsetof(struct uvr_guest_clock_block, last_guest) == {block_off_last_guest}, \"uvr_guest_clock_block.last_guest\");
_Static_assert(offsetof(struct uvr_guest_clock_block, scope_depth) == {block_off_depth}, \"uvr_guest_clock_block.scope_depth\");
_Static_assert(offsetof(struct uvr_guest_clock_block, writer_lock) == {block_off_lock}, \"uvr_guest_clock_block.writer_lock\");
_Static_assert(offsetof(struct uvr_guest_clock_block, slots) == {block_off_slots}, \"uvr_guest_clock_block.slots\");

_Static_assert(sizeof(struct uvr_guest_clock_register_args) == {args_size}, \"uvr_guest_clock_register_args size\");
_Static_assert(offsetof(struct uvr_guest_clock_register_args, block_ptr) == {args_off_ptr}, \"uvr_guest_clock_register_args.block_ptr\");
_Static_assert(offsetof(struct uvr_guest_clock_register_args, dilation_enabled) == {args_off_enabled}, \"uvr_guest_clock_register_args.dilation_enabled\");
_Static_assert(offsetof(struct uvr_guest_clock_register_args, status) == {args_off_status}, \"uvr_guest_clock_register_args.status\");
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

pub(crate) fn append_guest_clock_reader(out: &mut String) -> Result<(), ShimGenError> {
    let slot_mask = GUEST_CLOCK_EPOCH_SLOTS - 1;
    write!(
        out,
        "
__declspec(dllimport) BOOL __stdcall QueryPerformanceCounter(int64_t *out_ticks);

static struct uvr_guest_clock_block g_guest_clock;

static uint64_t uvr_guest_clock_publish_monotonic(uint64_t candidate) {{
    uint64_t prev = __atomic_load_n(&g_guest_clock.last_guest, __ATOMIC_ACQUIRE);
    while (candidate > prev) {{
        if (__atomic_compare_exchange_n(
                &g_guest_clock.last_guest,
                &prev,
                candidate,
                1,
                __ATOMIC_ACQ_REL,
                __ATOMIC_ACQUIRE)) {{
            return candidate;
        }}
    }}
    return prev;
}}

static uint64_t uvr_guest_clock_ticks(void) {{
    uint32_t attempt = 0u;
    for (attempt = 0u; attempt < 64u; ++attempt) {{
        uint64_t epoch = __atomic_load_n(&g_guest_clock.active_gen, __ATOMIC_ACQUIRE);
        const struct uvr_guest_clock_epoch_slot *slot = &g_guest_clock.slots[epoch & {slot_mask}u];
        uint64_t slot_gen_before = __atomic_load_n(&slot->slot_gen, __ATOMIC_ACQUIRE);
        if (slot_gen_before != epoch) {{
            continue;
        }}
        uint64_t base_raw = __atomic_load_n(&slot->base_raw, __ATOMIC_RELAXED);
        uint64_t base_guest = __atomic_load_n(&slot->base_guest, __ATOMIC_RELAXED);
        uint32_t stall_active = __atomic_load_n(&slot->stall_active, __ATOMIC_RELAXED);
        int64_t sampled = 0;
        (void)QueryPerformanceCounter(&sampled);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint64_t slot_gen_after = __atomic_load_n(&slot->slot_gen, __ATOMIC_ACQUIRE);
        uint64_t epoch_after = __atomic_load_n(&g_guest_clock.active_gen, __ATOMIC_ACQUIRE);
        if (epoch_after != epoch || slot_gen_after != epoch) {{
            continue;
        }}
        uint64_t raw = sampled > 0 ? (uint64_t)sampled : 0u;
        uint64_t elapsed = raw > base_raw ? raw - base_raw : 0u;
        if (stall_active != 0u && elapsed > {GUEST_CLOCK_STALL_GRACE_TICKS}ull) {{
            elapsed = {GUEST_CLOCK_STALL_GRACE_TICKS}ull
                + (elapsed - {GUEST_CLOCK_STALL_GRACE_TICKS}ull) / {GUEST_CLOCK_STALL_SLOWDOWN}ull;
        }}
        uint64_t candidate = base_guest + elapsed;
        if (candidate < base_guest) {{
            candidate = UINT64_MAX;
        }}
        return uvr_guest_clock_publish_monotonic(candidate);
    }}
    return __atomic_load_n(&g_guest_clock.last_guest, __ATOMIC_ACQUIRE);
}}

static BOOL __stdcall uvr_guest_query_performance_counter(int64_t *out_ticks) {{
    *out_ticks = (int64_t)uvr_guest_clock_ticks();
    return 1;
}}

static uint64_t __stdcall uvr_guest_get_tick_count64(void) {{
    return uvr_guest_clock_ticks() / {GUEST_CLOCK_TICKS_PER_MILLISECOND}ull;
}}
"
    )
    .map_err(|source| ShimGenError::Format { source })
}

pub(crate) fn append_guest_clock_runtime(out: &mut String) -> Result<(), ShimGenError> {
    append_guest_clock_reader(out)?;
    append_guest_clock_sleep(out)?;
    append_guest_clock_imports(out);
    Ok(())
}
