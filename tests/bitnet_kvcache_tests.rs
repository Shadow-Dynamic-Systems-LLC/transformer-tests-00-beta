//! Integration tests for BitNet in-memory layer cache and KV cache.
//!
//! Tests that require the `bitnet-b1.58-2B-4T` model on disk are gated
//! behind a check for that path.  Run them with:
//!
//! ```sh
//! cargo test --test bitnet_kvcache_tests -- --include-ignored
//! ```
//!
//! or set `BITNET_MODEL_DIR` to override the default search path.

use std::path::PathBuf;
use sds_quantization::bitnet::BitNetModel;

fn model_dir() -> Option<PathBuf> {
    // Allow override via environment variable
    if let Ok(dir) = std::env::var("BITNET_MODEL_DIR") {
        let p = PathBuf::from(dir);
        if p.exists() { return Some(p); }
    }
    let default = PathBuf::from(
        "experiments/bitnet-b1.58-2B-4T"
    );
    if default.exists() { Some(default) } else { None }
}

// ============================================================================
// Phase 1: In-memory layer cache
// ============================================================================

/// After `BitNetModel::load()`, `num_layers()` must report 30 (from config).
#[test]
#[ignore = "requires bitnet-b1.58-2B-4T on disk"]
fn test_model_layers_populated_after_load() {
    let dir = match model_dir() {
        Some(d) => d,
        None => { eprintln!("model dir not found, skipping"); return; }
    };

    let model = BitNetModel::load(&dir).expect("load failed");
    assert_eq!(model.num_layers(), 30,
        "num_layers() must return 30 for bitnet-b1.58-2B-4T");
}

/// Verify `forward()` is pure: two calls with the same input produce
/// identical logits.  With the layer cache, both calls use in-memory
/// weights (no I/O on the second call).
#[test]
#[ignore = "requires bitnet-b1.58-2B-4T on disk"]
fn test_forward_is_deterministic() {
    let dir = match model_dir() {
        Some(d) => d,
        None => { eprintln!("model dir not found, skipping"); return; }
    };

    let model = BitNetModel::load(&dir).expect("load failed");
    let ids: &[u32] = &[128000, 791, 6864, 315, 9822, 374];

    let logits1 = model.forward(ids);
    let logits2 = model.forward(ids);

    let last1 = logits1.row(logits1.nrows() - 1);
    let last2 = logits2.row(logits2.nrows() - 1);
    for (a, b) in last1.iter().zip(last2.iter()) {
        assert_eq!(a, b, "forward() must be deterministic");
    }
}

// ============================================================================
// Phase 2: KV-cache equivalence
// ============================================================================

/// The primary correctness invariant: `generate()` with KV cache must produce
/// an identical token sequence to the original O(n²) generate loop.
///
/// We run both on "The capital of France is" and verify token-for-token
/// agreement up to 10 generated tokens.
#[test]
#[ignore = "requires bitnet-b1.58-2B-4T on disk"]
fn test_generate_kvcache_matches_uncached() {
    let dir = match model_dir() {
        Some(d) => d,
        None => { eprintln!("model dir not found, skipping"); return; }
    };

    let model = BitNetModel::load(&dir).expect("load failed");
    let prompt: &[u32] = &[128000, 791, 6864, 315, 9822, 374];
    let max_new = 10;
    let eos = 128001u32;

    let uncached = model.generate(prompt, max_new, eos);
    let cached   = model.generate_cached(prompt, max_new, eos);

    assert_eq!(uncached, cached,
        "KV-cached generation must produce identical output to uncached\n\
         uncached: {:?}\n  cached: {:?}", uncached, cached);
}

/// Decode steps must attend to ALL previously generated positions.
/// Specifically: token at step k uses absolute position `prompt_len + k`.
/// We verify by checking that the first generated token is " Paris"
/// regardless of whether the KV cache is used.
#[test]
#[ignore = "requires bitnet-b1.58-2B-4T on disk"]
fn test_kvcache_first_token_is_paris() {
    let dir = match model_dir() {
        Some(d) => d,
        None => { eprintln!("model dir not found, skipping"); return; }
    };

    let model = BitNetModel::load(&dir).expect("load failed");
    let prompt: &[u32] = &[128000, 791, 6864, 315, 9822, 374];

    let tokens = model.generate_cached(prompt, 1, 128001);
    let new_token = *tokens.last().unwrap();
    assert_eq!(new_token, 12366,
        "first generated token must be ' Paris' (12366), got {}", new_token);
}
