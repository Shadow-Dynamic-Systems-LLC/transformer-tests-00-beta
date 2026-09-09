# SDS inference sidecars: discovering cheaper execution

Research direction captured 2026-09-09. This is a working hypothesis and experiment
plan, not an implemented adaptive inference architecture.

## Aim

Develop an expert, operation-level view of inference: discover structure that lets
us calculate a required result more cheaply, move fewer bytes, or avoid retaining
a large intermediate/state tensor. Compression is one route; the broader target
is an alternative execution of the same useful computation.

The proposed **prosthesis/sidecar** focuses on one operation. It is not another
attention head learning the model's language task. Initially it is simple
instrumentation. Later it may learn which execution opportunities are worth trying.
The core model weights remain frozen through observation, evaluation, and initial
sidecar training. No spare processing capacity inside an attention head is assumed:
observation, decisions and bookkeeping all have a cost.

## Central idea

An instrumented inference path emits auxiliary signals alongside its result.
External analysis evaluates those signals and tests candidate interventions.
**The signals are evidence; measured usefulness supplies the training labels.**
The model need not already know which details are expendable or which patterns
matter. The first implementation uses explicit diagnostic records, not hidden
information in generated tokens or additional learned latent dimensions.

The first successful sidecar could teach others what to observe and which rules
to test. Transfer the detection strategy and useful examples; do not assume that
every head or operation has the same patterns. Each recipient validates local
benefit and numerical behavior. Whether this transfer works is an experiment.

## What counts as useful

Distinguish three outcomes:

1. **Storage compression:** produce the tensor, then store/transmit it more cheaply.
2. **Computation on an encoded representation:** avoid fully expanding that tensor
   when applying the next operation.
3. **Computational substitution:** recognize a condition and skip the expensive
   production step, using a cheaper rule, update, or reusable intermediate instead.

The third is the main ambition. Discovering a pattern after an expensive operation
is acceptable during research; production detection must use cheaper information
available before the work it replaces. A rule that merely reconstructs an already
computed result has not saved its computation.

An arithmetic identity is not automatically a bit-exact floating-point replacement.
Different summation order, fused operations, rounding or underflow can change bits.
Classify each candidate as exact under specified execution semantics or approximate;
verify the classification rather than inferring it from algebra.

## Probe ladder

| Probe | Evidence collected | Candidate benefit / limitation |
|---|---|---|
| Exact repetitions, distinct-value count | Counts and locations per block | Dictionary or reuse opportunities; repetition alone does not justify skipping work |
| Zeros and runs | Zero density, run lengths, clustering | Sparse representation or skipped contributions if inputs reveal them cheaply |
| Bit planes and exponents | Constant/biased planes, exponent concentration | Exact shared structure; retaining residual bits may still be necessary |
| Adjacent / temporal XOR | Changed bits between neighbors or matching state coordinates | Exact delta encoding; distinguish actual redundancy from append-only cache behavior |
| Differences, ratios, periodicity | Fit and exceptions for simple generating rules | Generate values from compact parameters; include residual and rule costs |
| Cross-channel dependence / separability | Predictability or factorization of blocks | Smaller operations or less state; fitted relationships may be approximate |
| Shared expressions and repeated operands | Reuse across outputs or steps | Cache an intermediate, subject to lookup and invalidation costs |
| Structured state updates | Rank/representation growth and application cost over time | Apply an implicit state without materializing it; update history may grow too large |

Begin with cheap, explicit probes. More elaborate pattern discovery belongs offline
until a low-cost recognizer is established. Do not silently replace exact equality
with a tolerance: near-equality starts a different, potentially lossy experiment.

## A concrete intermediate question: DeltaNet state

Bonsai has 48 DeltaNet layers and 16 conventional attention layers. Its recurrent
state update contains decay and outer-product structure. Investigate whether a
compact representation of that state can support the required matrix-vector
applications without materializing the dense state.

Outer-product updates do **not** establish that the accumulated state stays low
rank or cheap. Factors can grow with sequence length, and maintaining them can
cost more than the dense operation. Rank truncation introduces approximation;
even untruncated factorization may alter floating-point summation. Measure factor
growth, update/application time, memory and error before choosing this direction.

This is a candidate research target, not a claim that the present recurrence can
already be replaced by shifts or compact factors.

## Experimental phases

1. **Observe:** choose an operation and observation window; record bounded signals
   without changing weights, tensors or decisions. Establish probe-off behavior.
2. **Evaluate offline:** use recorded inputs/state to test candidate representations
   or computations. Count parameters, exceptions, residuals, metadata and workspace.
   Compare outputs and measure the complete proposed execution, including detection.
3. **Train a detector if warranted:** label which candidate wins, by how much, and
   where it fails. Train only the sidecar; test on held-out prompts, heads and
   sequence lengths. A fixed rule is sufficient if it performs the job.
4. **Deploy conditionally:** dispatch to a validated candidate with an ordinary
   execution fallback. Measure net benefit in full inference, not just isolated
   kernel time. Retain sampling/shadow checks for assumptions that may stop holding.
5. **Transfer:** use successful detectors and evaluated examples to accelerate
   exploration elsewhere, with independent local acceptance checks.

Lossy substitutions are a later branch. Local reconstruction error is not enough:
evaluate downstream model loss, task behavior and sequence-length sensitivity.
Fine-tuning may become necessary, but it is not a prerequisite for the first three
phases or for a verified lossless implementation change.

## Measurement contract

For each candidate retain operation/layer/head identity, shape, position, operand
definition, baseline cost, candidate cost, numerical comparison and applicability
conditions. Report negative findings and rejected candidates as well as successes.

- **Time:** include detection, encoding, dispatch, updates, decoding and fallback.
  An offline discovery pass is not an inference speedup.
- **Memory:** include metadata, factors, residuals, caches and peak workspace.
- **Correctness:** bitwise comparison for exact claims; declared error and
  downstream acceptance criteria for approximate ones.
- **Generalization:** hold out workloads; a rule fitted to one prompt is a lead.
- **Execution context:** distinguish CPU/GPU, warmup, cache state, sequence length
  and instrumentation overhead. Avoid turning uncontrolled timing variation into
  a causal performance claim.

## Implemented starting point

`bonsai_probe --repeat-probe` observes causally valid **pre-softmax score rows**,
one head/query at a time. It flags a raw f32 bit pattern occurring at least five
times, preserving signed-zero and NaN-payload distinctions. Events identify the
layer/head/query, first matching key, bit pattern, count and row length. Collection
is bounded to 256 retained events per trial, with coverage and dropped-event counts.
It does not instrument DeltaNet state or perform compression.

The first run examined **12,288 rows / 313,344 values**, finding **zero qualifying
events**. Generated IDs matched the uninstrumented continuation. This is a narrow
negative finding for exact score repetition, not evidence against other patterns.
See [probe design and results](../experiments/08_bonsai_weight_study/REPEAT_PROBE.md).

## Handoff to Fable: execution optimization remains separate

The current SDS Bonsai runtime is **CPU-only NEON/Rayon**. The historical
32.9 tok/s Metal result belongs to a separate mlx-lm execution, not this runtime.
A Metal path remains to be implemented; 20+ tok/s for SDS is a target, not a result.

The loader rebuild and benchmark study are complete. Warm-cache ternary loading
fell from 193.4 s to 1.7–2.1 s. Short-context int8 profiling puts ~90% of time inside
matmul calls, including scheduling. Small control projections suggest a serial
dispatch experiment; validate it against full-model throughput. These conventional
optimizations can proceed independently of sidecar research.

Continue from [Bonsai handoff](BONSAI_HANDOFF.md) and the
[benchmark study](../experiments/08_bonsai_weight_study/LOADER_BENCHMARK.md).
Preserve the loader's exceptional affine-group fallback and oracle conventions.
Near-term sidecar follow-up: add distinct-value/bit-plane probes to the current
observer, or choose a specific state operation for temporal-change measurements.
Do not expand scope to lossy execution or core-weight training without choosing
that experiment explicitly.
