// SPDX-License-Identifier: MIT

#[derive(Debug, Clone, Default)]
pub struct ReadableVmaMap {
    ranges: Vec<(u64, u64)>,
}

impl ReadableVmaMap {
    #[must_use]
    pub fn from_proc_maps_text(text: &str) -> Self {
        let mut ranges = Vec::new();
        for line in text.lines() {
            let mut fields = line.split_ascii_whitespace();
            let Some(addr_range) = fields.next() else {
                continue;
            };
            let Some(perms) = fields.next() else {
                continue;
            };
            if !perms.starts_with('r') {
                continue;
            }
            let Some((start_hex, end_hex)) = addr_range.split_once('-') else {
                continue;
            };
            let (Ok(start), Ok(end)) = (
                u64::from_str_radix(start_hex, 16),
                u64::from_str_radix(end_hex, 16),
            ) else {
                continue;
            };
            if end <= start {
                continue;
            }
            ranges.push((start, end));
        }
        Self::from_intervals(ranges)
    }

    #[must_use]
    pub fn from_intervals(mut ranges: Vec<(u64, u64)>) -> Self {
        ranges.retain(|&(start, end)| end > start);
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            if let Some(last) = merged.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                merged.push((start, end));
            }
        }
        Self { ranges: merged }
    }

    #[cfg(target_os = "linux")]
    #[must_use]
    pub fn snapshot_current_process() -> Option<Self> {
        let text = std::fs::read_to_string("/proc/self/maps").ok()?;
        let map = Self::from_proc_maps_text(&text);
        (!map.ranges.is_empty()).then_some(map)
    }

    #[cfg(not(target_os = "linux"))]
    #[must_use]
    pub fn snapshot_current_process() -> Option<Self> {
        None
    }

    #[must_use]
    pub fn contains_range(&self, start: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        let idx = self.ranges.partition_point(|&(s, _)| s <= start);
        let Some(&(vma_start, vma_end)) = idx.checked_sub(1).and_then(|i| self.ranges.get(i))
        else {
            return false;
        };
        start >= vma_start && end <= vma_end
    }

    #[must_use]
    pub fn overlaps_range(&self, start: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        let idx = self.ranges.partition_point(|&(s, _)| s < end);
        idx > 0 && self.ranges[idx - 1].1 > start
    }

    #[must_use]
    pub fn readable_subranges(&self, start: u64, len: u64) -> Vec<(u64, u64)> {
        if len == 0 {
            return Vec::new();
        }
        let Some(end) = start.checked_add(len) else {
            return Vec::new();
        };
        let idx = self.ranges.partition_point(|&(_, e)| e <= start);
        let mut out = Vec::new();
        for &(vma_start, vma_end) in &self.ranges[idx..] {
            if vma_start >= end {
                break;
            }
            let s = vma_start.max(start);
            let e = vma_end.min(end);
            if e > s {
                out.push((s, e));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::ReadableVmaMap;

    #[test]
    fn parses_merges_adjacent_readable_vmas_and_rejects_holes() {
        let sample = "\
00010000-00011000 r--p 00000000 00:00 0 [low]
00020000-00030000 ---p 00000000 00:00 0 [guard]
7f000000-7f004000 rw-p 00000000 00:00 0
7f004000-7f008000 r--p 00000000 00:00 0
7f009000-7f00a000 rw-p 00000000 00:00 0
";
        let map = ReadableVmaMap::from_proc_maps_text(sample);
        assert!(map.contains_range(0x10000, 0x1000));
        assert!(!map.contains_range(0x10000, 0x20000));
        assert!(!map.contains_range(0x20000, 0x1000));
        assert!(map.contains_range(0x7f00_0000, 0x8000));
        assert!(!map.contains_range(0x7f00_0000, 0xa000));
        assert!(map.contains_range(0x7f00_9000, 0x1000));
    }

    #[test]
    fn overlaps_range_detects_partial_full_and_disjoint_intervals() {
        let empty = ReadableVmaMap::from_intervals(Vec::new());
        assert!(!empty.overlaps_range(0x1000, 0x1000));

        let map = ReadableVmaMap::from_intervals(vec![(0x1000, 0x3000), (0x5000, 0x8000)]);
        assert!(!map.overlaps_range(0x1000, 0));
        assert!(!map.overlaps_range(u64::MAX, 1));
        assert!(!map.overlaps_range(0x0, 0x1000));
        assert!(map.overlaps_range(0x0800, 0x1000));
        assert!(map.overlaps_range(0x1000, 0x2000));
        assert!(map.overlaps_range(0x1500, 0x0500));
        assert!(map.overlaps_range(0x2800, 0x1000));
        assert!(!map.overlaps_range(0x3000, 0x2000));
        assert!(map.overlaps_range(0x3000, 0x2001));
        assert!(map.overlaps_range(0x0, 0x1_0000));
        assert!(!map.overlaps_range(0x8000, 0x1000));
        assert_eq!(
            map.readable_subranges(0x0, 0xA000),
            vec![(0x1000, 0x3000), (0x5000, 0x8000)]
        );
        assert_eq!(
            map.readable_subranges(0x2000, 0x4000),
            vec![(0x2000, 0x3000), (0x5000, 0x6000)]
        );
    }

    #[test]
    fn snapshot_current_process_contains_stack_local() {
        let local = [0xAAu8; 64];
        let ptr = local.as_ptr() as usize as u64;
        if let Some(map) = ReadableVmaMap::snapshot_current_process() {
            assert!(map.contains_range(ptr, 64));
            assert!(!map.contains_range(0, 4096));
        }
    }
}
