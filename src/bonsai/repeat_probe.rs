//! Read-only telemetry for bit-exact repetition within one head's pre-softmax score row.
//! Counts occurrences, not consecutive runs. No weights, scores or outputs are modified.

use std::cell::RefCell;
use std::collections::HashMap;

const MAX_EVENTS: usize = 256;

#[derive(Debug, PartialEq, Eq)]
pub struct RepeatEvent {
    pub layer: usize,
    pub head: usize,
    pub query_position: usize,
    pub first_key_position: usize,
    pub value_bits: u32,
    pub occurrences: usize,
    pub row_len: usize,
}

#[derive(Debug, Default)]
pub struct RepeatReport {
    pub rows_scanned: usize,
    pub values_scanned: usize,
    pub events: Vec<RepeatEvent>,
    pub dropped_events: usize,
}

thread_local! {
    static PROBE: RefCell<Option<RepeatReport>> = const { RefCell::new(None) };
}

/// Enable/reset collection on the inference calling thread. Retains at most 256 events.
pub fn start() {
    PROBE.with(|p| *p.borrow_mut() = Some(RepeatReport::default()));
}

/// Disable collection and return telemetry. Reporting/storage happens outside inference.
pub fn finish() -> RepeatReport {
    PROBE.with(|p| p.borrow_mut().take().unwrap_or_default())
}

/// Whether a collection interval is open on this thread (observers must then stay serial).
pub(super) fn active() -> bool {
    PROBE.with(|p| p.borrow().is_some())
}

pub(super) fn observe(layer: usize, head: usize, query_position: usize, scores: &[f32]) {
    PROBE.with(|p| {
        let mut p = p.borrow_mut();
        let Some(report) = p.as_mut() else { return };
        report.rows_scanned += 1;
        report.values_scanned += scores.len();
        if scores.len() <= 4 {
            return;
        }
        let mut counts = HashMap::new();
        for (key, value) in scores.iter().enumerate() {
            let entry = counts.entry(value.to_bits()).or_insert((0, key));
            entry.0 += 1;
        }
        // Source order makes capped telemetry deterministic despite HashMap iteration order.
        for (key, value) in scores.iter().enumerate() {
            let &(occurrences, first) = &counts[&value.to_bits()];
            if occurrences <= 4 || key != first {
                continue;
            }
            if report.events.len() == MAX_EVENTS {
                report.dropped_events += 1;
                continue;
            }
            report.events.push(RepeatEvent {
                layer,
                head,
                query_position,
                first_key_position: first,
                value_bits: value.to_bits(),
                occurrences,
                row_len: scores.len(),
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_bit_identity_and_read_only_observation() {
        start();
        observe(3, 2, 3, &[1.0; 4]);
        let nan = f32::from_bits(0x7fc00001);
        let values = [
            0.0, -0.0, nan, 0.0, -0.0, nan, 0.0, -0.0, nan, 0.0, -0.0, nan, 0.0, -0.0, nan,
        ];
        let before = values.map(f32::to_bits);
        observe(3, 2, 14, &values);
        let report = finish();
        assert_eq!((report.rows_scanned, report.values_scanned), (2, 19));
        assert_eq!(report.events.len(), 3);
        for (event, (bits, first)) in
            report
                .events
                .iter()
                .zip([(0, 0), (0x80000000, 1), (0x7fc00001, 2)])
        {
            assert_eq!(
                *event,
                RepeatEvent {
                    layer: 3,
                    head: 2,
                    query_position: 14,
                    first_key_position: first,
                    value_bits: bits,
                    occurrences: 5,
                    row_len: 15
                }
            );
        }
        assert_eq!(values.map(f32::to_bits), before);
        observe(0, 0, 4, &[1.0; 5]);
        assert_eq!(finish().rows_scanned, 0);
    }

    #[test]
    fn collection_is_bounded_and_resettable() {
        start();
        for query in 0..MAX_EVENTS + 2 {
            observe(7, 0, query, &[2.0; 5]);
        }
        let report = finish();
        assert_eq!(report.events.len(), MAX_EVENTS);
        assert_eq!(report.dropped_events, 2);
        assert_eq!(report.rows_scanned, MAX_EVENTS + 2);
        start();
        observe(0, 0, 4, &[0.0; 5]);
        start();
        assert!(finish().events.is_empty());
    }
}
