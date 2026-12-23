// SPDX-License-Identifier: MIT

enum fake_time {
    TICKS_PER_MS = 10000,
    STALL_GRACE_TICKS = 50 * TICKS_PER_MS,
    STALL_SLOWDOWN = 16,
    START_TICKS = 1000 * TICKS_PER_MS,
    IO_COMPLETION = 0xC0
};

struct fake_sleeper {
    uint32_t calls;
    uint32_t alertable_calls;
    uint32_t infinite_calls;
    DWORD last_ms;
    DWORD longest_ms;
    uint32_t io_completion_call;
    int64_t transition_raw;
    uint32_t transition_stall;
};

static struct fake_sleeper g_fake_sleeper;

DWORD SleepEx(DWORD milliseconds, BOOL alertable) {
    g_fake_sleeper.calls += 1u;
    g_fake_sleeper.alertable_calls += alertable != 0;
    g_fake_sleeper.last_ms = milliseconds;
    if (milliseconds > g_fake_sleeper.longest_ms) {
        g_fake_sleeper.longest_ms = milliseconds;
    }
    if (milliseconds == UINT32_MAX) {
        g_fake_sleeper.infinite_calls += 1u;
        return 0u;
    }
    if (alertable && g_fake_sleeper.calls == g_fake_sleeper.io_completion_call) {
        return IO_COMPLETION;
    }
    int64_t wake_raw = g_fake_raw_qpc + (int64_t)milliseconds * TICKS_PER_MS;
    if (g_fake_sleeper.transition_raw > g_fake_raw_qpc
        && g_fake_sleeper.transition_raw <= wake_raw) {
        g_fake_raw_qpc = g_fake_sleeper.transition_raw;
        publish_slot(
            g_guest_clock.active_gen + 1u,
            (uint64_t)g_fake_raw_qpc,
            uvr_guest_clock_ticks(),
            g_fake_sleeper.transition_stall
        );
    }
    g_fake_raw_qpc = wake_raw;
    return 0u;
}

static void expect(int condition, const char *rule) {
    if (!condition) {
        fprintf(
            stderr,
            "%s (calls %u, last %u ms, raw %lld, guest %llu)\n",
            rule,
            g_fake_sleeper.calls,
            g_fake_sleeper.last_ms,
            (long long)g_fake_raw_qpc,
            (unsigned long long)uvr_guest_clock_ticks()
        );
        exit(1);
    }
}

static void begin_at_guest_ticks(uint64_t guest_ticks, uint32_t stall_active) {
    g_guest_clock = (struct uvr_guest_clock_block){ 0 };
    g_fake_sleeper = (struct fake_sleeper){ 0 };
    g_fake_raw_qpc = START_TICKS;
    publish_slot(
        1u,
        START_TICKS - STALL_GRACE_TICKS,
        guest_ticks - STALL_GRACE_TICKS,
        stall_active
    );
}

static void begin(uint32_t stall_active) {
    begin_at_guest_ticks(START_TICKS, stall_active);
}

static void schedule_transition(int64_t raw_offset, uint32_t stall_active) {
    g_fake_sleeper.transition_raw = START_TICKS + raw_offset;
    g_fake_sleeper.transition_stall = stall_active;
}

static int64_t raw_elapsed(void) {
    return g_fake_raw_qpc - START_TICKS;
}

static int64_t guest_elapsed(void) {
    return (int64_t)(uvr_guest_clock_ticks() - START_TICKS);
}

static void test_sustained_stall(void) {
    const int64_t requested = 1000ll * TICKS_PER_MS;
    begin(1u);
    uvr_guest_sleep(1000u);
    expect(guest_elapsed() >= requested, "sleep covers the requested guest time");
    expect(raw_elapsed() >= requested * STALL_SLOWDOWN, "sleep spans the dilated real time");
    expect(raw_elapsed() < requested * STALL_SLOWDOWN + TICKS_PER_MS, "sleep ends within 1 ms");

    begin(1u);
    expect(uvr_guest_sleep_ex(51u, 0) == 0u, "completed sleep returns zero");
    expect(guest_elapsed() >= 51ll * TICKS_PER_MS, "first sleep past the grace period is covered");

    begin(0u);
    uvr_guest_sleep(1000u);
    expect(g_fake_sleeper.calls == 1u, "sleep without a stall needs one real sleep");
    expect(raw_elapsed() == requested, "sleep without a stall takes the requested time");
}

static void test_stall_starts_during_sleep(void) {
    const int64_t expected_raw = (550ll + 450ll * STALL_SLOWDOWN) * TICKS_PER_MS;
    begin(0u);
    schedule_transition(500ll * TICKS_PER_MS, 1u);
    uvr_guest_sleep(1000u);
    expect(guest_elapsed() >= 1000ll * TICKS_PER_MS, "sleep covers a stall that starts late");
    expect(raw_elapsed() >= expected_raw, "sleep spans the dilated remainder");
    expect(raw_elapsed() < expected_raw + TICKS_PER_MS, "sleep ends within 1 ms");
}

static void test_stall_ends_during_sleep(void) {
    begin(1u);
    schedule_transition(160ll * TICKS_PER_MS, 0u);
    uvr_guest_sleep(1000u);
    expect(guest_elapsed() == 1000ll * TICKS_PER_MS, "stall ending in the first real sleep");
    expect(raw_elapsed() == 1150ll * TICKS_PER_MS, "real time after the first real sleep");

    begin(1u);
    schedule_transition(1760ll * TICKS_PER_MS, 0u);
    uvr_guest_sleep(1600u);
    expect(guest_elapsed() == 1600ll * TICKS_PER_MS, "stall ending in a repeated real sleep");
    expect(raw_elapsed() == 3250ll * TICKS_PER_MS, "real time after a repeated real sleep");

    const int64_t last_transition = 1000ll * STALL_SLOWDOWN * TICKS_PER_MS;
    for (int64_t raw_offset = 1; raw_offset < last_transition; raw_offset += 12345) {
        begin(1u);
        schedule_transition(raw_offset, 0u);
        uvr_guest_sleep(1000u);
        expect(guest_elapsed() >= 1000ll * TICKS_PER_MS, "sleep never ends early");
        expect(guest_elapsed() < 1001ll * TICKS_PER_MS, "sleep overshoots by rounding only");
    }
}

static void test_real_time_sleeps(void) {
    static const DWORD durations[] = { 0u, 1u, 16u, 50u, UINT32_MAX };
    for (size_t i = 0u; i < sizeof(durations) / sizeof(durations[0]); ++i) {
        begin(1u);
        uvr_guest_sleep(durations[i]);
        expect(g_fake_sleeper.calls == 1u, "Sleep makes one real sleep");
        expect(g_fake_sleeper.last_ms == durations[i], "Sleep keeps the duration");
        expect(g_fake_sleeper.alertable_calls == 0u, "Sleep is not alertable");

        begin(1u);
        g_fake_sleeper.io_completion_call = durations[i] == UINT32_MAX ? 0u : 1u;
        DWORD expected = durations[i] == UINT32_MAX ? 0u : IO_COMPLETION;
        expect(uvr_guest_sleep_ex(durations[i], 1) == expected, "SleepEx keeps the result");
        expect(g_fake_sleeper.calls == 1u, "SleepEx makes one real sleep");
        expect(g_fake_sleeper.last_ms == durations[i], "SleepEx keeps the duration");
        expect(g_fake_sleeper.alertable_calls == 1u, "SleepEx stays alertable");
    }
}

static void test_io_completion(void) {
    for (uint32_t call = 1u; call <= 3u; ++call) {
        begin(1u);
        g_fake_sleeper.io_completion_call = call;
        expect(uvr_guest_sleep_ex(1000u, 1) == IO_COMPLETION, "completed I/O is reported");
        expect(g_fake_sleeper.calls == call, "completed I/O ends the sleep");
        expect(g_fake_sleeper.alertable_calls == call, "every real sleep is alertable");
        expect(guest_elapsed() < 1000ll * TICKS_PER_MS, "completed I/O ends the sleep early");
    }

    begin(1u);
    g_fake_sleeper.io_completion_call = 1u;
    expect(uvr_guest_sleep_ex(1000u, 0) == 0u, "non-alertable sleep ignores completed I/O");
    expect(g_fake_sleeper.alertable_calls == 0u, "no real sleep is alertable");
    expect(guest_elapsed() >= 1000ll * TICKS_PER_MS, "non-alertable sleep covers the guest time");
}

static void test_longest_sleep(void) {
    const DWORD longest = UINT32_MAX - 1u;
    begin(1u);
    uvr_guest_sleep(longest);
    expect(guest_elapsed() >= (int64_t)longest * TICKS_PER_MS, "longest sleep is covered");
    expect(g_fake_sleeper.longest_ms == longest, "longest sleep keeps the duration");
    expect(g_fake_sleeper.infinite_calls == 0u, "longest sleep stays finite");

    begin_at_guest_ticks(UINT64_MAX - 1000ull * TICKS_PER_MS, 1u);
    uvr_guest_sleep(2000u);
    expect(uvr_guest_clock_ticks() == UINT64_MAX, "target past the clock range saturates");
    expect(g_fake_sleeper.infinite_calls == 0u, "saturated sleep stays finite");
}

static void *find_replacement(const void *exported) {
    for (size_t i = 0u; i < UVR_IMPORT_REDIRECTS; ++i) {
        if (g_guest_clock_redirects[i].exported == exported) {
            return g_guest_clock_redirects[i].replacement;
        }
    }
    return NULL;
}

static void expect_module_redirects(size_t module, int redirected) {
    void *const replacements[FAKE_EXPORTS] = {
        (void *)(uintptr_t)uvr_guest_query_performance_counter,
        (void *)(uintptr_t)uvr_guest_get_tick_count64,
        (void *)(uintptr_t)uvr_guest_sleep,
        (void *)(uintptr_t)uvr_guest_sleep_ex
    };
    for (size_t i = 0u; i < FAKE_EXPORTS; ++i) {
        void *expected = redirected ? replacements[i] : NULL;
        expect(
            find_replacement(&g_fake_modules[module].exports[i]) == expected,
            g_fake_export_names[i]
        );
    }
}

static void test_redirect_resolution(void) {
    expect(uvr_resolve_clock_redirects(), "both exporters loaded");
    expect_module_redirects(0u, 1);
    expect_module_redirects(1u, 1);

    for (size_t missing = 0u; missing < FAKE_MODULES; ++missing) {
        g_fake_modules[missing].loaded = 0;
        expect(uvr_resolve_clock_redirects(), "one exporter loaded");
        expect_module_redirects(missing, 0);
        expect_module_redirects(1u - missing, 1);
        g_fake_modules[missing].loaded = 1;
    }

    g_fake_modules[0].missing_export = "SleepEx";
    expect(uvr_resolve_clock_redirects(), "one exporter provides SleepEx");
    g_fake_modules[1].missing_export = "SleepEx";
    expect(!uvr_resolve_clock_redirects(), "no exporter provides SleepEx");

    g_fake_modules[0].loaded = 0;
    g_fake_modules[1].loaded = 0;
    expect(!uvr_resolve_clock_redirects(), "no exporter loaded");
}

struct scenario {
    const char *name;
    void (*run)(void);
};

int main(int argc, char **argv) {
    static const struct scenario scenarios[] = {
        { "sustained-stall", test_sustained_stall },
        { "stall-starts-during-sleep", test_stall_starts_during_sleep },
        { "stall-ends-during-sleep", test_stall_ends_during_sleep },
        { "real-time-sleeps", test_real_time_sleeps },
        { "io-completion", test_io_completion },
        { "longest-sleep", test_longest_sleep },
        { "redirect-resolution", test_redirect_resolution }
    };
    for (size_t i = 0u; argc == 2 && i < sizeof(scenarios) / sizeof(scenarios[0]); ++i) {
        if (strcmp(argv[1], scenarios[i].name) == 0) {
            scenarios[i].run();
            return 0;
        }
    }
    return 2;
}
