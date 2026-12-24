// SPDX-License-Identifier: MIT

use std::time::Duration;

use super::{
    BackgroundImageBudget, BackgroundImagePacer, BackgroundImageReport, BackgroundImageUsage,
    SUBMIT_STREAM_TIME,
};

const MIB: u64 = 1 << 20;
const MAX_BYTES: u64 = 1 << 30;

fn report(admitted_bytes: u64, has_deferred: bool, elapsed: Duration) -> BackgroundImageReport {
    BackgroundImageReport {
        usage: BackgroundImageUsage {
            admitted_bytes,
            has_deferred,
        },
        elapsed,
    }
}

#[test]
fn budget_admits_up_to_its_limit_but_never_blocks_the_first_image() {
    let budget = BackgroundImageBudget::new(10);
    assert!(budget.try_admit(6));
    assert!(!budget.try_admit(5));
    assert!(budget.try_admit(4));
    assert_eq!(
        budget.usage(),
        BackgroundImageUsage {
            admitted_bytes: 10,
            has_deferred: true
        }
    );

    let oversized = BackgroundImageBudget::new(10);
    assert!(oversized.try_admit(1000));
    assert!(!oversized.try_admit(1));

    let refunded = BackgroundImageBudget::new(10);
    assert!(refunded.try_admit(10));
    refunded.refund(10);
    assert!(refunded.try_admit(10));
    assert!(!refunded.usage().has_deferred);
}

#[test]
fn limit_doubles_only_while_it_defers_images_and_the_submit_stays_fast() {
    let mut pacer = BackgroundImagePacer::default();
    let start = pacer.limit_bytes();
    let fast = SUBMIT_STREAM_TIME / 100;
    pacer.note_submit(report(start, false, fast), MAX_BYTES);
    assert_eq!(pacer.limit_bytes(), start);
    pacer.note_submit(report(start, true, fast), MAX_BYTES);
    assert_eq!(pacer.limit_bytes(), start * 2);
    pacer.note_submit(report(0, true, fast), MAX_BYTES);
    assert_eq!(pacer.limit_bytes(), start * 2);
    for _ in 0..64 {
        pacer.note_submit(report(pacer.limit_bytes(), true, fast), MAX_BYTES);
    }
    assert_eq!(pacer.limit_bytes(), MAX_BYTES);
}

#[test]
fn a_slow_submit_shrinks_the_limit_to_what_fits_its_measured_rate() {
    let mut pacer = BackgroundImagePacer::default();
    let start = pacer.limit_bytes();
    let affordable = start * 3;
    pacer.note_submit(
        report(affordable * 8, true, SUBMIT_STREAM_TIME * 8),
        MAX_BYTES,
    );
    assert_eq!(pacer.limit_bytes(), affordable);
    pacer.note_submit(report(MIB, true, Duration::from_secs(26)), MAX_BYTES);
    assert_eq!(pacer.limit_bytes(), start);
}
