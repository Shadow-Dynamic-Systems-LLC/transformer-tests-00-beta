# Model Evaluation Suite

Comprehensive evaluation framework for testing transformer models across multiple domains.

## Domains

| Domain | Description | Prompts |
|--------|-------------|---------|
| **Math** | Arithmetic, algebra, geometry | 8 |
| **English** | Grammar, vocabulary, literary devices | 8 |
| **History** | Factual recall, historical analysis | 8 |
| **Coding** | Python syntax, algorithms, concepts | 8 |
| **Fiction** | Creative writing, storytelling | 8 |

Each domain has prompts at three difficulty levels: Easy, Medium, Hard.

## Supported Models

| Model | Architecture | Size | Special Features |
|-------|--------------|------|------------------|
| GPT-2 | Transformer | 117M-1.5B | Baseline (no RoPE) |
| TinyLlama | Llama | 1.1B | RoPE, GQA (32:4) |
| SmolLM3-3B | Llama-like | 3B | Selective RoPE, GQA (16:4) |

## Quick Start

```bash
# Install dependencies
pip install transformers torch numpy

# Run all evaluations (HuggingFace reference)
python run_all.py

# Run quick test (math only)
python run_all.py --quick

# Run specific model
python test_gpt2.py --model gpt2 --domains math coding

# Run SmolLM3 with architecture info
python test_smollm3.py --show-architecture
```

## Files

| File | Description |
|------|-------------|
| `prompts.py` | Evaluation prompts with validation patterns |
| `eval_harness.py` | Core evaluation infrastructure |
| `test_gpt2.py` | GPT-2 family evaluation |
| `test_llama.py` | Llama/TinyLlama evaluation |
| `test_smollm3.py` | SmolLM3-3B evaluation |
| `run_all.py` | Batch runner with comparison |

## Usage Examples

### Single Model Evaluation

```bash
# GPT-2 Small on all domains
python test_gpt2.py --model gpt2 --mode huggingface

# TinyLlama on math and coding
python test_llama.py --model tinyllama --domains math coding

# SmolLM3 with custom output
python test_smollm3.py --output results/smollm3_test.json
```

### Comparative Analysis

```bash
# Run all models and generate comparison
python run_all.py --models gpt2 tinyllama smollm3

# Generate comparison from existing results
python run_all.py --compare-only
```

### Ternary Model Testing

```bash
# Once ternary inference is implemented:
python test_gpt2.py --mode ternary --weights path/to/gpt2_ternary.bin
python test_smollm3.py --mode ternary --weights path/to/smollm3_ternary.bin
```

## Output Format

Results are saved as JSON with the following structure:

```json
{
  "model_name": "gpt2 (huggingface)",
  "timestamp": "2024-01-15T10:30:00",
  "summary": {
    "total_prompts": 40,
    "total_passed": 32,
    "overall_accuracy": 0.80,
    "avg_tokens_per_second": 25.5
  },
  "domain_scores": {
    "math": {"total": 8, "passed": 7, "accuracy": 0.875},
    ...
  },
  "results": [...]
}
```

## Evaluation Criteria

### Validation Methods

1. **Pattern Matching**: Regex patterns for expected answers
   - Math: `\b12\b` for "7 + 5 = ?"
   - History: `\b1945\b` for "When did WWII end?"

2. **Contains Check**: Required keywords in response
   - English: ["short", "brief", "temporary"] for "ephemeral"
   - Fiction: Check for narrative elements

3. **Creative Assessment**: Minimum length and coherence
   - Fiction prompts without expected patterns

### Difficulty Levels

| Level | Description | Example |
|-------|-------------|---------|
| Easy | Basic recall/syntax | "What is 7 + 5?" |
| Medium | Multi-step reasoning | "If x + 5 = 12, what is x?" |
| Hard | Complex analysis | "Compare French and American Revolutions" |

## Architecture Testing

The evaluation tests key architectural features:

### RoPE (Rotary Position Embeddings)
- Standard RoPE: TinyLlama (theta=10K)
- High-theta RoPE: SmolLM3 (theta=5M)
- Selective RoPE: SmolLM3 pattern [1,1,1,0]

### GQA (Grouped Query Attention)
- MHA baseline: GPT-2 (all heads)
- GQA 8:1: TinyLlama (32 Q, 4 KV)
- GQA 4:1: SmolLM3 (16 Q, 4 KV)

## Adding New Prompts

Edit `prompts.py` to add new evaluation prompts:

```python
from prompts import EvalPrompt

new_prompt = EvalPrompt(
    domain="math",
    difficulty="hard",
    prompt="What is the derivative of x^2?",
    expected_pattern=r"2x",
    description="Basic calculus"
)

MATH_PROMPTS.append(new_prompt)
```

## Ternary Quantization Findings

**Key Result**: Post-training ternary quantization (PTQ) causes model collapse for GPT-2.

### Analysis Results

| Metric | Global Scale | Optimal Per-Channel | INT8 (reference) |
|--------|--------------|---------------------|------------------|
| Relative Error | 30-50% | 20-34% | <1% |
| RMSE / std | 44% | 36% | <1% |

### Why Ternary Fails

Ternary quantization reduces weights to `{-1, 0, +1} × scale`:
- Only ~2 bits per weight
- ~44% sparsity (zeros)
- 30-50% reconstruction error relative to weight variance

For comparison, acceptable quantization levels:
- **INT8**: ~0.1-1% relative error → works well
- **INT4**: ~1-5% relative error → mostly works
- **Ternary**: 30-50% relative error → **model collapse**

### Making Ternary Work

Ternary quantization requires one of:
1. **Quantization-Aware Training (QAT)** - train model to be robust to ternary noise
2. **BitNet-style architecture** - design specifically for 1-2 bit weights
3. **Much larger models** - overparameterized models can absorb the error

See `analyze_reconstruction.py` for detailed reconstruction quality analysis.

### Running Analysis

```bash
# Analyze reconstruction quality
python analyze_reconstruction.py

# Test with calibrated scales (still produces garbage)
python test_gpt2.py --mode ternary --weights weights/gpt2
```

---

## Troubleshooting

### Model Loading Issues

```bash
# For gated models (Llama-2, etc.)
huggingface-cli login

# For memory issues
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

### Missing Dependencies

```bash
pip install transformers torch numpy
pip install approx  # For test assertions
```

## Results Interpretation

| Accuracy | Rating |
|----------|--------|
| >80% | Excellent |
| 60-80% | Good |
| 40-60% | Fair |
| <40% | Poor |

**Note**: Small models (GPT-2, TinyLlama) typically score 40-70% on harder prompts. Larger models like SmolLM3-3B are expected to perform better.
