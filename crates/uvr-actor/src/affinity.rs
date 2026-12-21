// SPDX-License-Identifier: MIT

#[cfg(not(target_os = "linux"))]
use std::num::NonZeroUsize;

#[cfg(target_os = "linux")]
pub(crate) mod linux {
    use std::cmp::Ordering;
    use std::ffi::{c_int, c_long, c_void};
    use std::fs;
    use std::io;
    use std::mem;
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

    const SC_NPROCESSORS_ONLN: c_int = 84;
    const STANDARD_CPU_SET_BYTES: usize = 128;
    const CGROUP_ROOT: &str = "/sys/fs/cgroup";
    const CPU_ONLINE_PATH: &str = "/sys/devices/system/cpu/online";
    const CPU_ISOLATED_PATH: &str = "/sys/devices/system/cpu/isolated";
    const PROC_SELF_CGROUP_PATH: &str = "/proc/self/cgroup";

    // SAFETY: Standard Linux libc symbols linked by std; no safe std API queries `_SC_NPROCESSORS_ONLN` or sets a thread's CPU affinity mask.
    unsafe extern "C" {
        fn sysconf(name: c_int) -> c_long;
        fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const c_void) -> c_int;
    }

    struct HostAffinity {
        parallelism: NonZeroUsize,
        mask: Box<[usize]>,
    }

    static HOST_AFFINITY: OnceLock<HostAffinity> = OnceLock::new();
    static RESTORE_AFFINITY_WARNED: AtomicBool = AtomicBool::new(false);

    pub(crate) fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut cpus = Vec::new();
        for part in trimmed.split(',') {
            let token = part.trim();
            if token.is_empty() {
                return None;
            }
            if let Some((start_str, end_str)) = token.split_once('-') {
                let start = start_str.parse::<usize>().ok()?;
                let end = end_str.parse::<usize>().ok()?;
                if start > end {
                    return None;
                }
                cpus.extend(start..=end);
            } else {
                let cpu = token.parse::<usize>().ok()?;
                cpus.push(cpu);
            }
        }
        cpus.sort_unstable();
        cpus.dedup();
        if cpus.is_empty() { None } else { Some(cpus) }
    }

    pub(crate) fn parse_cpu_max_quota(text: &str) -> Option<usize> {
        let mut parts = text.split_ascii_whitespace();
        let quota_token = parts.next()?;
        let period_token = parts.next()?;
        if quota_token == "max" {
            return None;
        }
        let quota = quota_token.parse::<u128>().ok()?;
        let period = period_token.parse::<u128>().ok()?;
        if period == 0 {
            return None;
        }
        let ceil_cpus = quota.div_ceil(period).max(1);
        Some(usize::try_from(ceil_cpus).unwrap_or(usize::MAX))
    }

    pub(crate) fn parse_cgroup_v1_cpu_quota(quota_text: &str, period_text: &str) -> Option<usize> {
        let quota = quota_text.trim().parse::<i128>().ok()?;
        if quota < 0 {
            return None;
        }
        let quota_u128 = u128::try_from(quota).ok()?;
        let period = period_text.trim().parse::<u128>().ok()?;
        if period == 0 {
            return None;
        }
        let ceil_cpus = quota_u128.div_ceil(period).max(1);
        Some(usize::try_from(ceil_cpus).unwrap_or(usize::MAX))
    }

    pub(crate) fn parse_cgroup_v2_path(proc_cgroup: &str) -> Option<&str> {
        for line in proc_cgroup.lines() {
            if let Some(rel) = line.strip_prefix("0::") {
                return Some(rel.trim().trim_start_matches('/'));
            }
        }
        None
    }

    pub(crate) fn parse_cgroup_v1_controller_path<'a>(
        proc_cgroup: &'a str,
        controller: &str,
    ) -> Option<(&'a str, &'a str)> {
        for line in proc_cgroup.lines() {
            let mut parts = line.splitn(3, ':');
            let id = parts.next()?.trim();
            let controllers = parts.next()?.trim();
            let rel = parts.next()?.trim();
            if id == "0" || controllers.is_empty() {
                continue;
            }
            if controllers.split(',').any(|entry| entry == controller) {
                return Some((controllers, rel.trim_start_matches('/')));
            }
        }
        None
    }

    fn resolve_cgroup_v2_dir(proc_cgroup: Option<&str>) -> Option<PathBuf> {
        let root = PathBuf::from(CGROUP_ROOT);
        let Some(content) = proc_cgroup else {
            return Some(root);
        };
        let rel = parse_cgroup_v2_path(content)?;
        if rel.is_empty() {
            return Some(root);
        }
        let candidate = root.join(rel);
        if candidate.is_dir() {
            Some(candidate)
        } else {
            Some(root)
        }
    }

    fn resolve_cgroup_v1_dir(proc_cgroup: &str, controller: &str) -> Option<(PathBuf, PathBuf)> {
        let (controllers, rel) = parse_cgroup_v1_controller_path(proc_cgroup, controller)?;
        let root = Path::new(CGROUP_ROOT);
        let combined_root = root.join(controllers);
        let controller_root = if combined_root.is_dir() {
            combined_root
        } else {
            let single_root = root.join(controller);
            if single_root.is_dir() {
                single_root
            } else {
                return None;
            }
        };
        if rel.is_empty() {
            return Some((controller_root.clone(), controller_root));
        }
        let candidate = controller_root.join(rel);
        let target = if candidate.is_dir() {
            candidate
        } else {
            controller_root.clone()
        };
        Some((controller_root, target))
    }

    fn read_cgroup_v2_cpuset(cgroup_dir: &Path) -> Option<Vec<usize>> {
        let root = Path::new(CGROUP_ROOT);
        let mut current = Some(cgroup_dir);
        while let Some(dir) = current {
            if let Ok(text) = fs::read_to_string(dir.join("cpuset.cpus.effective"))
                && let Some(cpus) = parse_cpu_list(&text)
            {
                return Some(cpus);
            }
            if dir == root || !dir.starts_with(root) {
                break;
            }
            current = dir.parent();
        }
        None
    }

    fn read_cgroup_v1_cpuset(proc_cgroup: &str) -> Option<Vec<usize>> {
        let (root, target_dir) = resolve_cgroup_v1_dir(proc_cgroup, "cpuset")?;
        let mut current = Some(target_dir.as_path());
        while let Some(dir) = current {
            if let Ok(text) = fs::read_to_string(dir.join("cpuset.cpus"))
                && let Some(cpus) = parse_cpu_list(&text)
            {
                return Some(cpus);
            }
            if dir == root.as_path() || !dir.starts_with(&root) {
                break;
            }
            current = dir.parent();
        }
        None
    }

    fn read_cgroup_v2_cpu_quota(cgroup_dir: &Path) -> Option<usize> {
        let root = Path::new(CGROUP_ROOT);
        let mut min_quota: Option<usize> = None;
        let mut current = Some(cgroup_dir);
        while let Some(dir) = current {
            if let Ok(text) = fs::read_to_string(dir.join("cpu.max"))
                && let Some(quota) = parse_cpu_max_quota(&text)
            {
                min_quota = Some(match min_quota {
                    Some(existing) => existing.min(quota),
                    None => quota,
                });
            }
            if dir == root || !dir.starts_with(root) {
                break;
            }
            current = dir.parent();
        }
        min_quota
    }

    fn read_cgroup_v1_cpu_quota(proc_cgroup: &str) -> Option<usize> {
        let (root, target_dir) = resolve_cgroup_v1_dir(proc_cgroup, "cpu")
            .or_else(|| resolve_cgroup_v1_dir(proc_cgroup, "cpuacct"))?;
        let mut min_quota: Option<usize> = None;
        let mut current = Some(target_dir.as_path());
        while let Some(dir) = current {
            if let (Ok(quota_text), Ok(period_text)) = (
                fs::read_to_string(dir.join("cpu.cfs_quota_us")),
                fs::read_to_string(dir.join("cpu.cfs_period_us")),
            ) && let Some(quota) = parse_cgroup_v1_cpu_quota(&quota_text, &period_text)
            {
                min_quota = Some(match min_quota {
                    Some(existing) => existing.min(quota),
                    None => quota,
                });
            }
            if dir == root.as_path() || !dir.starts_with(&root) {
                break;
            }
            current = dir.parent();
        }
        min_quota
    }

    fn intersect_sorted_cpus(left: &[usize], right: &[usize]) -> Vec<usize> {
        let mut result = Vec::new();
        let mut left_idx = 0;
        let mut right_idx = 0;
        while left_idx < left.len() && right_idx < right.len() {
            match left[left_idx].cmp(&right[right_idx]) {
                Ordering::Less => left_idx += 1,
                Ordering::Greater => right_idx += 1,
                Ordering::Equal => {
                    result.push(left[left_idx]);
                    left_idx += 1;
                    right_idx += 1;
                }
            }
        }
        result
    }

    pub(crate) fn subtract_sorted_cpus(cpus: &[usize], excluded: &[usize]) -> Vec<usize> {
        let mut result = Vec::with_capacity(cpus.len());
        let mut cpu_idx = 0;
        let mut ex_idx = 0;
        while cpu_idx < cpus.len() {
            while ex_idx < excluded.len() && excluded[ex_idx] < cpus[cpu_idx] {
                ex_idx += 1;
            }
            if ex_idx < excluded.len() && excluded[ex_idx] == cpus[cpu_idx] {
                ex_idx += 1;
            } else {
                result.push(cpus[cpu_idx]);
            }
            cpu_idx += 1;
        }
        result
    }

    fn sysconf_online_cpus() -> Vec<usize> {
        // SAFETY: `sysconf(_SC_NPROCESSORS_ONLN)` takes a valid POSIX constant and performs no pointer dereference; std provides no affinity-independent online CPU count.
        let raw = unsafe { sysconf(SC_NPROCESSORS_ONLN) };
        let count = usize::try_from(raw).ok().filter(|&n| n > 0).unwrap_or(1);
        (0..count).collect()
    }

    pub(crate) fn resolve_allowed_cpus(
        cpuset: Option<Vec<usize>>,
        online: Option<Vec<usize>>,
        isolated: Option<Vec<usize>>,
        sysconf_fallback: impl FnOnce() -> Vec<usize>,
    ) -> Vec<usize> {
        let base = match (cpuset, online) {
            (Some(cpuset_list), Some(online_list)) => {
                let both = intersect_sorted_cpus(&cpuset_list, &online_list);
                if both.is_empty() { online_list } else { both }
            }
            (Some(cpuset_list), None) => cpuset_list,
            (None, Some(online_list)) => online_list,
            (None, None) => sysconf_fallback(),
        };
        if let Some(isolated_list) = isolated {
            let filtered = subtract_sorted_cpus(&base, &isolated_list);
            if !filtered.is_empty() {
                return filtered;
            }
        }
        base
    }

    fn discover_allowed_cpus(cpuset: Option<Vec<usize>>) -> Vec<usize> {
        let online = fs::read_to_string(CPU_ONLINE_PATH)
            .ok()
            .and_then(|text| parse_cpu_list(&text));
        let isolated = fs::read_to_string(CPU_ISOLATED_PATH)
            .ok()
            .and_then(|text| parse_cpu_list(&text));
        resolve_allowed_cpus(cpuset, online, isolated, sysconf_online_cpus)
    }

    fn build_cpu_mask(cpus: &[usize]) -> Box<[usize]> {
        let bits_per_word = mem::size_of::<usize>() * 8;
        let min_words = STANDARD_CPU_SET_BYTES.div_ceil(mem::size_of::<usize>());
        let max_cpu = cpus.iter().copied().max().unwrap_or(0);
        let needed_words = (max_cpu / bits_per_word).saturating_add(1);
        let word_count = needed_words.max(min_words);
        let mut words = vec![0_usize; word_count];
        for &cpu in cpus {
            let word_index = cpu / bits_per_word;
            let bit_index = cpu % bits_per_word;
            if let Some(word) = words.get_mut(word_index) {
                *word |= 1_usize << bit_index;
            }
        }
        words.into_boxed_slice()
    }

    fn discover_host_affinity() -> HostAffinity {
        let proc_cgroup = fs::read_to_string(PROC_SELF_CGROUP_PATH).ok();
        let v2_dir = resolve_cgroup_v2_dir(proc_cgroup.as_deref());
        let cpuset = v2_dir
            .as_deref()
            .and_then(read_cgroup_v2_cpuset)
            .or_else(|| proc_cgroup.as_deref().and_then(read_cgroup_v1_cpuset));
        let allowed_cpus = discover_allowed_cpus(cpuset);
        let quota_limit = v2_dir
            .as_deref()
            .and_then(read_cgroup_v2_cpu_quota)
            .or_else(|| proc_cgroup.as_deref().and_then(read_cgroup_v1_cpu_quota));
        let raw_count = match quota_limit {
            Some(quota) => allowed_cpus.len().min(quota),
            None => allowed_cpus.len(),
        };
        let parallelism = NonZeroUsize::new(raw_count).unwrap_or(NonZeroUsize::MIN);
        let mask = build_cpu_mask(&allowed_cpus);
        HostAffinity { parallelism, mask }
    }

    fn host_affinity() -> &'static HostAffinity {
        HOST_AFFINITY.get_or_init(discover_host_affinity)
    }

    #[must_use]
    pub(crate) fn host_parallelism() -> NonZeroUsize {
        host_affinity().parallelism
    }

    pub(crate) fn restore_host_affinity() {
        let mask = host_affinity().mask.as_ref();
        let bytes = mem::size_of_val(mask);
        // SAFETY: `sched_setaffinity(0, bytes, mask.as_ptr().cast())` reads `bytes` bytes from the initialized `mask` slice for the calling thread (`pid == 0`); std provides no safe API to restore thread CPU affinity.
        let rc = unsafe { sched_setaffinity(0, bytes, mask.as_ptr().cast()) };
        if rc != 0 && !RESTORE_AFFINITY_WARNED.swap(true, AtomicOrdering::AcqRel) {
            let err = io::Error::last_os_error();
            eprintln!("uvr-actor: sched_setaffinity failed when restoring host affinity: {err}");
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) use linux::host_parallelism;
#[cfg(target_os = "linux")]
pub(crate) use linux::restore_host_affinity;

#[cfg(not(target_os = "linux"))]
#[must_use]
pub(crate) fn host_parallelism() -> NonZeroUsize {
    std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn restore_host_affinity() {}

#[cfg(test)]
#[path = "tests/affinity.rs"]
mod tests;
