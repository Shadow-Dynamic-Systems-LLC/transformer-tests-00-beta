# Gemma 4 implementation and transfer handoff

Last verified: 2026-07-14

## Execution location

Continuation is moving to `the reference Mac` (Apple ARM64 with 64 GB
unified memory). The `/opt/sds/research` copy is a retained handoff and is not
expected to be instrumented locally again in the near term. the reference Mac's memory
is sufficient for the measured 17.31 GiB FP32 text-weight load plus working
headroom; performance limitations below still apply.

## Current state

Commit `85ffb0f` added a complete *structural* text path: safetensors
loading, transformer blocks, tied embeddings/LM head, generation, sampling,
and MoE router/expert scaling. The unit and integration suite passed after
that change.

The first real-checkpoint smoke test changed the status from "complete" to
"structurally assembled, not checkpoint-compatible." The local fixture is
Google's `google/gemma-4-E2B-it`:

- `experiments/gemma-4-E2B-it/model.safetensors` (10,246,621,918 bytes)
- SHA-256 `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550`
- the official `tokenizer.json`, `tokenizer_config.json`,
  `chat_template.jinja`, and `generation_config.json` are present beside it
- the fixture directory is intentionally ignored by Git
- `cargo run --release --example gemma4_probe -- experiments/gemma-4-E2B-it`
  currently stops while parsing `config.json` because `num_experts` is null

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
   the full weight file in ordinary CI.
2. Add a real-checkpoint smoke test, ignored unless a model path is supplied:
   config parse, layer 0 load, layer 4 load, one-token forward, finite logits.
3. Produce reference logits from the same checkpoint and token IDs with the
   current official Transformers implementation; compare top-k IDs, cosine
   similarity, and maximum/mean absolute error at selected layer boundaries.
4. Only call the text path complete after at least one multi-token forward
   and short generation agree with the reference. Synthetic tests alone are
   insufficient.

### P2: usable inference

1. Wire the retained tokenizer/chat-template assets into a text-facing
   example. The current Rust example accepts integer token IDs only.
2. Add a real incremental decode path with a KV cache. Current generation
   recomputes the full sequence for every token.
3. Stream or memory-map layers, retain BF16 where possible, or quantize on
   load. Header accounting shows 8.66 GiB of text tensors, which the current
   loader expands to about 17.31 GiB of resident FP32 arrays before
   activations and temporary matrices. Vision/audio tensors are not loaded by
   the text path.
4. Add ARM64 NEON or an optimized matrix backend if Apple execution is more
   than a correctness target.
5. Multimodal vision/audio wiring remains out of scope for the text-first
   milestone and should not block text checkpoint validation.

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
