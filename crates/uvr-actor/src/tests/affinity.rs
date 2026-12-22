// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{c_int, c_void};
    use std::io;
    use std::mem;
    use std::thread;

    use crate::affinity::linux::{
        parse_cgroup_v1_controller_path, parse_cgroup_v1_cpu_quota, parse_cgroup_v2_path,
        parse_cpu_list, parse_cpu_max_quota, resolve_allowed_cpus, subtract_sorted_cpus,
    };
    use crate::tests::{TestBarrier, TestError, join_thread, non_zero};
    use crate::{
        Actor, Flow, Intake, Priority, PriorityPool, ReplySender, default_parallelism, fork_join,
        fork_join_all, fork_join_indexed, spawn,
    };

    const EINVAL: i32 = 22;
    const STANDARD_CPU_SET_BYTES: usize = 128;

    // SAFETY: Standard Linux libc symbols linked by std; required in tests to pin a test thread to one CPU and inspect observed worker thread affinity masks.
    unsafe extern "C" {
        fn sched_getaffinity(pid: c_int, cpusetsize: usize, mask: *mut c_void) -> c_int;
        fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const c_void) -> c_int;
    }

    fn current_affinity_mask() -> Result<Vec<usize>, io::Error> {
        let mut word_count = STANDARD_CPU_SET_BYTES.div_ceil(mem::size_of::<usize>());
        loop {
            let mut words = vec![0_usize; word_count];
            let bytes = mem::size_of_val(words.as_slice());
            // SAFETY: `words` is a valid writable buffer of `bytes` bytes; `sched_getaffinity(0, ...)` writes the calling thread's CPU affinity bitmask into it.
            let rc = unsafe { sched_getaffinity(0, bytes, words.as_mut_ptr().cast()) };
            if rc == 0 {
                return Ok(words);
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINVAL) && word_count < 1024 {
                word_count *= 2;
                continue;
            }
            return Err(err);
        }
    }

    fn count_mask_cpus(words: &[usize]) -> usize {
        words
            .iter()
            .map(|word| usize::try_from(word.count_ones()).unwrap_or(0))
            .sum()
    }

    fn first_cpu_in_mask(words: &[usize]) -> Option<usize> {
        let bits_per_word = mem::size_of::<usize>() * 8;
        for (word_index, &word) in words.iter().enumerate() {
            if word != 0 {
                let bit_index = usize::try_from(word.trailing_zeros()).unwrap_or(0);
                return Some(word_index * bits_per_word + bit_index);
            }
        }
        None
    }

    fn current_affinity_cpu_count() -> usize {
        match current_affinity_mask() {
            Ok(mask) => count_mask_cpus(&mask),
            Err(err) => panic!("sched_getaffinity failed: {err}"),
        }
    }

    fn pin_current_thread_to_cpu(cpu: usize) {
        let bits_per_word = mem::size_of::<usize>() * 8;
        let min_words = STANDARD_CPU_SET_BYTES.div_ceil(mem::size_of::<usize>());
        let word_count = (cpu / bits_per_word).saturating_add(1).max(min_words);
        let mut words = vec![0_usize; word_count];
        words[cpu / bits_per_word] |= 1_usize << (cpu % bits_per_word);
        let bytes = mem::size_of_val(words.as_slice());
        // SAFETY: `words` is an initialized buffer of `bytes` bytes containing a single enabled CPU bit; `sched_setaffinity(0, ...)` pins only the calling test thread.
        let rc = unsafe { sched_setaffinity(0, bytes, words.as_ptr().cast()) };
        assert_eq!(
            rc,
            0,
            "sched_setaffinity failed: {}",
            io::Error::last_os_error()
        );
    }

    struct AffinityProbeActor;

    impl Actor for AffinityProbeActor {
        type Message = ReplySender<usize>;

        fn handle(&mut self, reply: Self::Message) -> Flow {
            reply.send(current_affinity_cpu_count());
            Flow::Continue
        }
    }

    #[test]
    fn parse_cpu_list_handles_ranges_singles_and_invalid_inputs() {
        assert_eq!(parse_cpu_list("0-31"), Some((0..=31).collect()));
        assert_eq!(parse_cpu_list("0-31\n"), Some((0..=31).collect()));
        assert_eq!(parse_cpu_list("0,2-4,7"), Some(vec![0, 2, 3, 4, 7]));
        assert_eq!(
            parse_cpu_list("8-11,0-3,2-5"),
            Some(vec![0, 1, 2, 3, 4, 5, 8, 9, 10, 11])
        );
        assert_eq!(parse_cpu_list(""), None);
        assert_eq!(parse_cpu_list("   \n"), None);
        assert_eq!(parse_cpu_list("abc"), None);
        assert_eq!(parse_cpu_list("4-2"), None);
        assert_eq!(parse_cpu_list("0-"), None);
        assert_eq!(parse_cpu_list("-3"), None);
        assert_eq!(parse_cpu_list("0,,2"), None);
        assert_eq!(parse_cpu_list("0-1-2"), None);
    }

    #[test]
    fn parse_cpu_max_quota_handles_unlimited_ceil_and_invalid_inputs() {
        assert_eq!(parse_cpu_max_quota("max 100000\n"), None);
        assert_eq!(parse_cpu_max_quota("200000 100000\n"), Some(2));
        assert_eq!(parse_cpu_max_quota("150000 100000\n"), Some(2));
        assert_eq!(parse_cpu_max_quota("50000 100000\n"), Some(1));
        assert_eq!(parse_cpu_max_quota("100000 0\n"), None);
        assert_eq!(parse_cpu_max_quota(""), None);
        assert_eq!(parse_cpu_max_quota("invalid"), None);
    }

    #[test]
    fn parse_cgroup_v1_and_v2_paths_and_quotas_handle_valid_and_invalid_inputs() {
        let hybrid = "11:memory:/docker/abc\n5:cpu,cpuacct:/kubepods/pod1\n4:cpuset:/kubepods/pod1\n0::/user.slice/app.scope\n";
        assert_eq!(parse_cgroup_v2_path(hybrid), Some("user.slice/app.scope"));
        assert_eq!(
            parse_cgroup_v1_controller_path(hybrid, "cpuset"),
            Some(("cpuset", "kubepods/pod1"))
        );
        assert_eq!(
            parse_cgroup_v1_controller_path(hybrid, "cpu"),
            Some(("cpu,cpuacct", "kubepods/pod1"))
        );
        assert_eq!(
            parse_cgroup_v1_controller_path(hybrid, "cpuacct"),
            Some(("cpu,cpuacct", "kubepods/pod1"))
        );
        assert_eq!(parse_cgroup_v1_controller_path(hybrid, "blkio"), None);

        let v1_only = "3:cpuset:/\n2:cpu:/group\n";
        assert_eq!(parse_cgroup_v2_path(v1_only), None);
        assert_eq!(
            parse_cgroup_v1_controller_path(v1_only, "cpuset"),
            Some(("cpuset", ""))
        );
        assert_eq!(
            parse_cgroup_v1_controller_path(v1_only, "cpu"),
            Some(("cpu", "group"))
        );

        assert_eq!(parse_cgroup_v1_cpu_quota("-1\n", "100000\n"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("200000\n", "100000\n"), Some(2));
        assert_eq!(parse_cgroup_v1_cpu_quota("150000\n", "100000\n"), Some(2));
        assert_eq!(parse_cgroup_v1_cpu_quota("50000\n", "100000\n"), Some(1));
        assert_eq!(parse_cgroup_v1_cpu_quota("100000\n", "0\n"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("bad", "100000"), None);
    }

    #[test]
    fn subtract_and_resolve_allowed_cpus_exclude_isolated_and_fallback_when_empty() {
        assert_eq!(
            subtract_sorted_cpus(&[0, 1, 2, 3, 4, 5], &[2, 3, 9]),
            vec![0, 1, 4, 5]
        );
        assert_eq!(subtract_sorted_cpus(&[0, 1], &[0, 1]), Vec::<usize>::new());

        assert_eq!(
            resolve_allowed_cpus(None, Some(vec![0, 1, 2, 3]), Some(vec![2, 3]), || vec![99],),
            vec![0, 1]
        );
        assert_eq!(
            resolve_allowed_cpus(
                None,
                Some(vec![0, 1, 2, 3]),
                Some(vec![0, 1, 2, 3]),
                || vec![99],
            ),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            resolve_allowed_cpus(
                Some(vec![2, 3]),
                Some(vec![0, 1, 2, 3]),
                Some(vec![2, 3]),
                || vec![99],
            ),
            vec![2, 3]
        );
        assert_eq!(
            resolve_allowed_cpus(None, None, Some(vec![1]), || vec![0, 1, 2]),
            vec![0, 2]
        );
    }

    #[test]
    fn pinned_caller_keeps_mask_while_parallelism_and_workers_use_host_cpus()
    -> Result<(), TestError> {
        let expected_host = default_parallelism().get();
        if expected_host < 2 {
            return Ok(());
        }

        let handle = thread::spawn(move || -> Result<(), TestError> {
            let initial_mask = match current_affinity_mask() {
                Ok(mask) => mask,
                Err(err) => panic!("initial sched_getaffinity failed: {err}"),
            };
            let Some(pinned_cpu) = first_cpu_in_mask(&initial_mask) else {
                panic!("initial affinity mask had no CPUs");
            };

            pin_current_thread_to_cpu(pinned_cpu);
            assert_eq!(current_affinity_cpu_count(), 1);
            assert_eq!(default_parallelism().get(), expected_host);

            let pool = PriorityPool::with_workers("affinity-check", non_zero(2))?;
            let pool_reply =
                pool.submit_with_reply(Priority::Critical, current_affinity_cpu_count)?;
            let pool_worker_cpus = pool_reply.recv()?;
            assert!(pool_worker_cpus >= 2);
            assert!(pool_worker_cpus >= expected_host);
            drop(pool);

            let caller_tid = thread::current().id();
            let results = fork_join_all(vec![0_usize, 1, 2, 3], non_zero(4), |_| {
                (thread::current().id(), current_affinity_cpu_count())
            })?;
            let mut remote_observations = 0_usize;
            for (tid, observed_cpus) in results {
                if tid == caller_tid {
                    assert_eq!(observed_cpus, 1);
                } else {
                    assert!(observed_cpus >= 2);
                    assert!(observed_cpus >= expected_host);
                    remote_observations += 1;
                }
            }
            assert!(remote_observations >= 1);

            let indexed_barrier = TestBarrier::new(2);
            let indexed = fork_join_indexed(8, non_zero(4), |idx| {
                if idx < 2 {
                    indexed_barrier.wait();
                }
                (idx, thread::current().id(), current_affinity_cpu_count())
            })?;
            assert_eq!(indexed.len(), 8);
            let mut indexed_remote_observations = 0_usize;
            for (expected_idx, (idx, tid, observed_cpus)) in indexed.into_iter().enumerate() {
                assert_eq!(idx, expected_idx);
                if tid == caller_tid {
                    assert_eq!(observed_cpus, 1);
                } else {
                    assert!(observed_cpus >= 2);
                    assert!(observed_cpus >= expected_host);
                    indexed_remote_observations += 1;
                }
            }
            assert!(indexed_remote_observations >= 1);

            let (left_cpus, right_cpus) =
                fork_join(current_affinity_cpu_count, current_affinity_cpu_count)?;
            assert!(left_cpus >= 2);
            assert!(left_cpus >= expected_host);
            assert_eq!(right_cpus, 1);

            let actor = spawn("affinity-actor", Intake::Unbounded, AffinityProbeActor)?;
            let actor_cpus = actor.ask(|reply| reply)?;
            assert!(actor_cpus >= 2);
            assert!(actor_cpus >= expected_host);
            actor.stop_and_wait()?;

            assert_eq!(current_affinity_cpu_count(), 1);
            Ok(())
        });

        join_thread(handle, "pinned-affinity-test")??;
        Ok(())
    }
}
