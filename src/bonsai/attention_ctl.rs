//! Attention observation and control surfaces for the sidecar / Declarative Attention
//! (arXiv 2609.02737) experiments.
//!
//! * **Mass observer**: per (layer, head, query position), the softmax mass that lands in
//!   each declared context chunk, plus one "outside any chunk" bucket. Collected on the
//!   calling thread (attention stays serial while active), like `repeat_probe`.
//! * **Visibility mask**: key-position ranges hidden from every global-attention layer,
//!   so a decode can run under a declared `<focus>`/`<local>` mask. Process-wide, read
//!   once per attention call; the GDN layers are untouched (as in the paper).
//! * `parse_mode`: the DA tag state machine input, one transition per closing `>`.
//!
//! Nothing here runs unless started; the parity path is unchanged.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::RwLock;

#[derive(Debug, Clone)]
pub struct MassRow {
    pub layer: usize,
    pub head: usize,
    pub query_position: usize,
    /// One entry per chunk in `MassReport::chunks`, then the outside-chunks remainder.
    pub mass: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct MassReport {
    /// Half-open token-position ranges `[start, end)`.
    pub chunks: Vec<(usize, usize)>,
    pub rows: Vec<MassRow>,
}

thread_local! {
    static MASS: RefCell<Option<MassReport>> = const { RefCell::new(None) };
}

/// Begin collecting attention mass per chunk on this thread.
pub fn start_mass(chunks: Vec<(usize, usize)>) {
    MASS.with(|m| {
        *m.borrow_mut() = Some(MassReport {
            chunks,
            rows: Vec::new(),
        })
    });
}

pub fn finish_mass() -> MassReport {
    MASS.with(|m| m.borrow_mut().take().unwrap_or_default())
}

pub(super) fn mass_active() -> bool {
    MASS.with(|m| m.borrow().is_some())
}

/// `weights[j]` are the unnormalised softmax numerators for keys `0..=last`, `denom` their sum.
pub(super) fn observe_mass(
    layer: usize,
    head: usize,
    query_position: usize,
    weights: &[f32],
    denom: f32,
) {
    MASS.with(|m| {
        let mut m = m.borrow_mut();
        let Some(report) = m.as_mut() else { return };
        let mut mass = vec![0f32; report.chunks.len() + 1];
        let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        for (j, &w) in weights.iter().enumerate() {
            let p = w * inv;
            match report.chunks.iter().position(|&(a, b)| j >= a && j < b) {
                Some(c) => mass[c] += p,
                None => *mass.last_mut().unwrap() += p,
            }
        }
        report.rows.push(MassRow {
            layer,
            head,
            query_position,
            mass,
        });
    });
}

static HIDDEN: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
/// KV block size for mask rounding; 0 = token granularity.
static BLOCK: AtomicUsize = AtomicUsize::new(0);
static ATTENDED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Hide key positions in these half-open ranges from all attention layers (empty = none).
pub fn set_hidden(ranges: Vec<(usize, usize)>) {
    *HIDDEN.write().unwrap() = ranges;
}

/// Round masks to whole KV blocks of `size` tokens (0 = exact). Kept spans are rounded
/// outward as in the paper, i.e. a hidden range shrinks to the blocks it fully covers.
pub fn set_block_size(size: usize) {
    BLOCK.store(size, Ordering::Relaxed);
}

pub(super) fn hidden_ranges() -> Vec<(usize, usize)> {
    let bs = BLOCK.load(Ordering::Relaxed);
    let ranges = HIDDEN.read().unwrap();
    if bs == 0 {
        return ranges.clone();
    }
    ranges
        .iter()
        .map(|&(a, b)| (a.div_ceil(bs) * bs, b / bs * bs))
        .filter(|(a, b)| a < b)
        .collect()
}

/// Visible key spans within `0..=last`: the complement of `hidden`, in order.
pub(super) fn visible_spans(hidden: &[(usize, usize)], last: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(hidden.len() + 1);
    let mut cur = 0;
    let mut sorted: Vec<(usize, usize)> = hidden
        .iter()
        .copied()
        .filter(|&(a, b)| a < b && a <= last)
        .collect();
    sorted.sort_unstable();
    for (a, b) in sorted {
        if a > cur {
            spans.push((cur, a.min(last + 1)));
        }
        cur = cur.max(b);
    }
    if cur <= last {
        spans.push((cur, last + 1));
    }
    spans
}

/// Count keys read / skipped by one (head, query) step.
pub(super) fn count(attended: usize, skipped: usize) {
    ATTENDED.fetch_add(attended as u64, Ordering::Relaxed);
    SKIPPED.fetch_add(skipped as u64, Ordering::Relaxed);
}

/// `(attended, skipped)` key counts since the last call (summed over layers and heads).
pub fn take_stats() -> (u64, u64) {
    (
        ATTENDED.swap(0, Ordering::Relaxed),
        SKIPPED.swap(0, Ordering::Relaxed),
    )
}

#[cfg(test)]
fn is_hidden(ranges: &[(usize, usize)], j: usize) -> bool {
    ranges.iter().any(|&(a, b)| j >= a && j < b)
}

/// Declarative Attention modes as emitted by the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    Global,
    /// 1-based chunk ids as written in `magic_chunks="2,7"`.
    Focus(Vec<usize>),
    Local,
}

/// The mode declared by the *last complete* DA tag in `text`, if any. Closing tags
/// (`</focus>` etc.) return to `Global`, matching the paper's state machine.
pub fn parse_mode(text: &str) -> Option<Mode> {
    let mut mode = None;
    let mut rest = text;
    while let Some(i) = rest.find('<') {
        let tag = &rest[i + 1..];
        let Some(end) = tag.find('>') else { break };
        let body = tag[..end].trim();
        mode = match body {
            "global" | "/focus" | "/local" | "/global" => Some(Mode::Global),
            "local" => Some(Mode::Local),
            _ if body.starts_with("focus") => {
                let ids = body
                    .split_once("magic_chunks=")
                    .map(|(_, v)| v.trim_matches(|c| c == '"' || c == '\''))
                    .unwrap_or("");
                Some(Mode::Focus(
                    ids.split(',')
                        .filter_map(|s| s.trim().parse().ok())
                        .collect(),
                ))
            }
            _ => mode,
        };
        rest = &tag[end + 1..];
    }
    mode
}

/// Ranges to hide for `mode` given the chunk table (chunk ids are 1-based).
pub fn hidden_for(mode: &Mode, chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    match mode {
        Mode::Global => Vec::new(),
        Mode::Local => chunks.to_vec(),
        Mode::Focus(ids) => chunks
            .iter()
            .enumerate()
            .filter(|(i, _)| !ids.contains(&(i + 1)))
            .map(|(_, &r)| r)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_sums_per_chunk_and_outside() {
        start_mass(vec![(2, 4), (6, 8)]);
        observe_mass(
            1,
            2,
            9,
            &[1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 4.0, 4.0, 4.0, 0.0],
            20.0,
        );
        let r = finish_mass();
        assert_eq!(r.rows.len(), 1);
        let m = &r.rows[0].mass;
        assert!((m[0] - 0.2).abs() < 1e-6 && (m[1] - 0.4).abs() < 1e-6);
        assert!((m[2] - 0.4).abs() < 1e-6, "outside mass {}", m[2]);
        assert!(!mass_active());
    }

    #[test]
    fn parse_mode_follows_last_complete_tag() {
        assert_eq!(parse_mode("hello"), None);
        assert_eq!(parse_mode("<global> scan"), Some(Mode::Global));
        assert_eq!(
            parse_mode("<global> x </global> <focus magic_chunks=\"2, 7\"> text"),
            Some(Mode::Focus(vec![2, 7]))
        );
        assert_eq!(
            parse_mode("<focus magic_chunks=\"3\"> a </focus>"),
            Some(Mode::Global)
        );
        assert_eq!(parse_mode("<local> plan <foc"), Some(Mode::Local));
        let chunks = vec![(0, 10), (10, 20), (20, 30)];
        assert_eq!(
            hidden_for(&Mode::Focus(vec![2]), &chunks),
            vec![(0, 10), (20, 30)]
        );
        assert_eq!(hidden_for(&Mode::Local, &chunks), chunks);
        assert!(hidden_for(&Mode::Global, &chunks).is_empty());
        assert!(is_hidden(&[(0, 10)], 9) && !is_hidden(&[(0, 10)], 10));
    }

    #[test]
    fn visible_spans_and_block_rounding() {
        assert_eq!(visible_spans(&[], 5), vec![(0, 6)]);
        assert_eq!(visible_spans(&[(2, 4)], 5), vec![(0, 2), (4, 6)]);
        assert_eq!(
            visible_spans(&[(0, 3), (3, 6)], 5),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(visible_spans(&[(4, 100)], 5), vec![(0, 4)]);
        set_block_size(16);
        set_hidden(vec![(5, 40), (48, 50)]);
        assert_eq!(hidden_ranges(), vec![(16, 32)]);
        set_block_size(0);
        assert_eq!(hidden_ranges(), vec![(5, 40), (48, 50)]);
        set_hidden(Vec::new());
    }
}
