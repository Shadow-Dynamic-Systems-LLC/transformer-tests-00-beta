# Gemma 4 implementation and transfer handoff

Last verified: 2026-07-15

## Execution location

Continuation is moving to `the reference Mac` (Apple ARM64 with 64 GB
unified memory). The `/opt/sds/research` copy is a retained handoff and is not
expected to be instrumented locally again in the near term. the reference Mac's memory
is sufficient for the measured 17.31 GiB FP32 text-weight load plus working
headroom; performance limitations below still apply.

## Current state

**Validation status (2026-07-27): the E2B text path now matches HF.** On
`[2, 3, 4]` the Rust forward reproduces the Transformers 5.9.0 float32 top-10
(token IDs and logits) to ~4 decimals, incl. top1 `106` @ `20.527086` and
greedy `[106, 106]`; on `[5, 6, 7]` it matches top1 `5` @ `8.4156` and greedy
`[5, 6, 7]`. The first real-checkpoint run had exposed four forward-pass bugs,
all since fixed and each verified against the local `modeling_gemma4.py`:

1. Attention scaling used `1/sqrt(head_dim)`; Gemma4 uses `scaling = 1.0`
   (the score scale is absorbed by the per-head q_norm/k_norm). — `gemma4.rs`
2. RoPE `rope_type="proportional"` (full-attention layers) was unimplemented:
   the inv_freq exponent denominator was the rotated-dim count, not `head_dim`.
3. Partial-rotary applied RoPE to a contiguous prefix with the wrong dim
   pairing; HF rotates the full head and zero-pads `inv_freq` past
   `partial_dim/2` pairs (pairing `i` with `i + head_dim/2`). — `rope.rs`
4. Per-Layer-Embedding gate consumed the pre-FFN residual; HF feeds the
   post-FFN layer output. — `gemma4.rs`

Note: Gemma4 RMSNorm is plain `x_norm * weight` (weights initialised to ones),
**not** the Gemma2/3 `(1 + weight)` convention — the existing code was already
correct here; do not "fix" it.

Commit `85ffb0f` added the complete Gemma4 text path: safetensors loading,
transformer blocks, tied embeddings/LM head, generation, and MoE router/expert
scaling.

The path now parses dense Gemma4 configs (including null `num_experts`-style
fields), supports per-layer embedding (PLE), RoPE variant handling, cross-layer KV
sharing (`num_kv_shared_layers`), and optional Gemma4 MoE paths. The local
fixture is Google's `google/gemma-4-E2B-it`:

- `experiments/gemma-4-E2B-it/model.safetensors` (10,246,621,918 bytes)
- SHA-256 `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550`
- the official `tokenizer.json`, `tokenizer_config.json`,
  `chat_template.jinja`, and `generation_config.json` are present beside it
- the fixture directory is intentionally ignored by Git
- `cargo run --release --example gemma4_generate -- experiments/gemma-4-E2B-it 2,3,4 2`
  and
  `cargo run --release --example gemma4_probe -- experiments/gemma-4-E2B-it`
  currently run against the checkpoint path for local smoke checks (requires
  Rust toolchain on the host).
- one-shot equivalent:
  `./tools/gemma4_inference_checkpoint_smoke.sh experiments/gemma-4-E2B-it 2,3,4 2`

The authoritative reference for matching behavior is Hugging Face
Transformers' `modeling_gemma4.py`:
<https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py>.

## Required work, in order

### P0: load and execute the dense E2B text checkpoint

1. Make model variants explicit in the parsed config.
   - Parse `enable_moe_block`; allow `num_experts`, `top_k_experts`, and
     `moe_intermediate_size`/`expert_intermediate_size` to be null for dense
     models.
   - Parse `attention_k_eq_v`, `hidden_activation`,
     `hidden_size_per_layer_input`, `num_kv_shared_layers`,
     `final_logit_softcapping`, and the per-attention-type
     `rope_parameters` objects.
   - Treat null `num_global_key_value_heads` according to the reference
     fallback rather than rejecting the config.

2. Make MoE weights and execution optional.
   - E2B has a normal dense MLP and no router/expert tensors.
   - Preserve the existing MoE path for the larger checkpoints.
   - Do not manufacture dummy experts to pass the existing constructor.

3. Implement Per-Layer Embeddings (PLE).
   - Load `embed_tokens_per_layer.weight`,
     `per_layer_model_projection.weight`, and
     `per_layer_projection_norm.weight`.
   - Load each layer's `per_layer_input_gate.weight`,
     `per_layer_projection.weight`, and
     `post_per_layer_input_norm.weight`.
   - Reproduce the token-identity plus context-aware PLE combination and
     inject its gated residual after each decoder layer.

4. Match attention variant behavior.
   - Select V projection presence from `attention_k_eq_v`/actual tensors;
     the E2B full-attention layers have a separate V projection.
   - Implement type-specific RoPE. Sliding attention uses theta 10,000.
     Full attention uses proportional RoPE, theta 1,000,000, and partial
     rotary factor 0.25. The current single-theta, full-head rotation is not
     equivalent.
   - Implement the checkpoint's cross-layer KV sharing controlled by
     `num_kv_shared_layers`; this is separate from autoregressive caching.

5. Match the dense MLP and output behavior.
   - Dispatch the configured `gelu_pytorch_tanh` activation rather than
     always using SiLU.
   - Parse and apply `final_logit_softcapping` exactly once. The current
     assembled model applies its optional softcap twice.

### P1: checkpoint-backed correctness

1. Add config and tensor-shape tests using the E2B metadata without loading
   the full weight file in ordinary CI. *Baseline parser/tensor-name checks are in
   place; full shape parity still needs full checkpoint CI coverage.*
2. Add a real-checkpoint smoke test, ignored unless a model path is supplied:
   config parse, layer 0 load, layer 4 load, one-token forward, finite logits.
3. Produce reference logits from the same checkpoint and token IDs with the
   current official Transformers implementation; compare top-k IDs, cosine
   similarity, and maximum/mean absolute error at selected layer boundaries.
   A concrete baseline on `google/gemma-4-E2B-it` with input IDs `[2, 3, 4]`
   from Transformers 5.9.0 (`torch_dtype=torch.float32`) gives:
   - top10 token IDs: `[106, 107, 108, 100, 4, 236743, 1, 236761, 236782, 12218]`
     (an earlier revision of this doc listed `[106, 107, 108, 100, 4, 1, 101,
     50, 110, 52]`; that tail was from different tooling and is superseded)
   - top1 logit: `20.527086`
  - short greedy continuation with `max_new_tokens=1`: `[2, 3, 4, 106]`
  - short greedy continuation with `max_new_tokens=2`: `[2, 3, 4, 106, 106]`
4. Only call the text path complete after at least one multi-token forward
   and short generation agree with the reference. Synthetic tests alone are
   insufficient.

### P2: usable inference

1. Wire the retained tokenizer assets into a text-facing example. This branch now
   supports `--text` mode via `tokenizer.json` and applies `chat_template.jinja`
   when present.
2. ~~Add a real incremental decode path with a KV cache.~~ **Done 2026-09-08
   on the reference Mac.** `Gemma4Model::new_cache` / `forward_with_cache` append
   per-layer FP32 K/V (post q/k-norm, post-RoPE, absolute-position indexed);
   KV-shared layers read the storing layer's full history via
   `shared_kv_states`. `generate` prefills once then decodes one token per
   step. Parity vs. the uncached `forward` on the real E2B checkpoint
   (`[2,3,4]` prefill + two single-token steps): max abs logit error `0.0`,
   greedy `[2,3,4,106,106]`. Rerun with
   `GEMMA4_MODEL_DIR=experiments/gemma-4-E2B-it cargo test --release --lib
   real_checkpoint_kv_cache_parity -- --ignored --nocapture` (~17 s incl.
   load on 64 GB M-series). Caches are never truncated to the sliding
   window; sliding layers could drop rows older than `window` if memory
   matters at long context.
3. Stream or memory-map layers, retain BF16 where possible, or quantize on
   load. Header accounting shows 8.66 GiB of text tensors, which the current
   loader expands to about 17.31 GiB of resident FP32 arrays before
   activations and temporary matrices. Vision/audio tensors are not loaded by
   the text path.
4. Add ARM64 NEON or an optimized matrix backend if Apple execution is more
   than a correctness target.
5. Multimodal vision/audio wiring remains out of scope for the text-first
   milestone and should not block text checkpoint validation.

## the reference Mac status (2026-09-08)

- Full FP32 E2B load + forward works natively on the reference Mac (64 GB, arm64);
  no cross-compilation needed.
- `cargo test --release` is green again: four integration test targets
  (`gqa_tests`, `rope_tests`, `selective_rope_tests`, `smollm3_e2e`) had
  stopped compiling when `RoPEConfig` gained `rotary_pairs` in `0eee567`, and
  `test_complete_model_from_parts_applies_config_logit_softcap` carried stale
  expected logits from before the RMSNorm/softcap fixes.
- The crate is **not** rustfmt-clean repo-wide. A bare `cargo fmt` (even with
  file args, since rustfmt follows `mod` declarations) rewrites ~40 files;
  format only via `rustfmt <file>` and keep unrelated files out of commits.

## Apple ARM64 assessment

The core Rust crate was cross-checked successfully on 2026-07-14 with
`cargo check -p sds_quantization --target aarch64-apple-darwin`. The AVX2/SSE modules
are compiled only on x86/x86_64, and `Dispatch` selects scalar kernels on
other architectures. The dependency set (`ndarray`, `serde`, `bitvec`, and
pure Rust utilities) has no repository-level x86-only requirement.

The full `--workspace` cross-check stops in PyO3 because cross-compiling a
Python extension requires `PYO3_CROSS_PYTHON_VERSION` or a destination Python
library/ABI. Build the Python binding natively on the Mac (preferred), or set
the documented PyO3 cross-compilation inputs. This does not affect the core
Rust transformer.

The present implementation is not an efficient Apple inference engine:

- no ARM NEON kernel exists, so custom quantization kernels use scalar code;
- model matrix operations are FP32 and the full model is resident;
- decode has no KV cache and repeatedly evaluates the entire prefix;
- a 16 GB unified-memory machine is not a credible target for the current
  full-FP32 load; 32 GB is a minimum smoke-test class, with more headroom
  preferred.

Use the reference Mac for compilation, unit tests, metadata probing, and correctness
work if it has at least 32 GB unified memory. Use Phoenix for repeated full
forward/generation experiments or performance work until streaming/BF16,
incremental decoding, and ARM acceleration exist.

## Transfer and cleanup manifest

Transfer or reproduce on the destination:

- the Git repository and committed documentation;
- corrected experiment scripts and small result reports;
- retained GPT-2/evaluation weights only if those experiments will continue;
- the Gemma E2B checkpoint, either by transferring the ignored directory or
  re-downloading it and verifying the SHA-256 above.

Do not transfer these host-specific/reproducible directories:

- `target/` (about 3.9 GB; Linux/x86 build products);
- `python/.venv/` (about 7.0 GB; Linux/x86 environment with CUDA packages);
- `experiments/06_model_evaluation/.venv/` (about 6.8 GB, likewise);
- `__pycache__/`, `.pytest_cache/`, logs, and other generated caches.

Those three large directories alone account for about 17.7 GB and must be
rebuilt for Apple ARM64 rather than copied. No deletion should occur until
the destination or archive is verified.
