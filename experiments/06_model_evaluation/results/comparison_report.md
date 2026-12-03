# Model Evaluation Comparison Report

Generated: 2026-01-15T19:05:18.418490

Models evaluated: 5

## Overall Performance

| Model | Accuracy | Speed (tok/s) | Time (s) |
|-------|----------|---------------|----------|
| SmolLM3-3B (huggingface) | 82.5% | 36.9 | 108.3 |
| tinyllama (huggingface) | 58.3% | 4.0 | 392.7 |
| gpt2-medium (huggingface) | 50.0% | 82.5 | 48.5 |
| MockModel | 31.2% | 66.7 | 4.3 |
| gpt2 (huggingface) | 30.0% | 133.0 | 30.1 |

## Domain Breakdown

### MATH

| Model | Accuracy | Easy | Medium | Hard |
|-------|----------|------|--------|------|
| SmolLM3-3B (huggingface) | 87.5% | 3/3 | 3/3 | 1/2 |
| tinyllama (huggingface) | 25.0% | 1/3 | 0/3 | 1/2 |
| gpt2-medium (huggingface) | 12.5% | 0/3 | 1/3 | 0/2 |
| MockModel | 37.5% | 3/3 | 0/3 | 0/2 |
| gpt2 (huggingface) | 12.5% | 0/3 | 0/3 | 1/2 |

### ENGLISH

| Model | Accuracy | Easy | Medium | Hard |
|-------|----------|------|--------|------|
| SmolLM3-3B (huggingface) | 87.5% | 3/3 | 2/3 | 2/2 |
| tinyllama (huggingface) | 0.0% | 0/0 | 0/0 | 0/0 |
| gpt2-medium (huggingface) | 37.5% | 2/3 | 1/3 | 0/2 |
| MockModel | 0.0% | 0/0 | 0/0 | 0/0 |
| gpt2 (huggingface) | 25.0% | 2/3 | 0/3 | 0/2 |

### HISTORY

| Model | Accuracy | Easy | Medium | Hard |
|-------|----------|------|--------|------|
| SmolLM3-3B (huggingface) | 87.5% | 3/3 | 3/3 | 1/2 |
| tinyllama (huggingface) | 0.0% | 0/0 | 0/0 | 0/0 |
| gpt2-medium (huggingface) | 50.0% | 2/3 | 1/3 | 1/2 |
| MockModel | 25.0% | 2/3 | 0/3 | 0/2 |
| gpt2 (huggingface) | 37.5% | 2/3 | 0/3 | 1/2 |

### CODING

| Model | Accuracy | Easy | Medium | Hard |
|-------|----------|------|--------|------|
| SmolLM3-3B (huggingface) | 62.5% | 2/3 | 2/3 | 1/2 |
| tinyllama (huggingface) | 62.5% | 2/3 | 2/3 | 1/2 |
| gpt2-medium (huggingface) | 50.0% | 2/3 | 1/3 | 1/2 |
| MockModel | 0.0% | 0/0 | 0/0 | 0/0 |
| gpt2 (huggingface) | 12.5% | 1/3 | 0/3 | 0/2 |

### FICTION

| Model | Accuracy | Easy | Medium | Hard |
|-------|----------|------|--------|------|
| SmolLM3-3B (huggingface) | 87.5% | 3/3 | 2/3 | 2/2 |
| tinyllama (huggingface) | 87.5% | 3/3 | 2/3 | 2/2 |
| gpt2-medium (huggingface) | 100.0% | 3/3 | 3/3 | 2/2 |
| MockModel | 0.0% | 0/0 | 0/0 | 0/0 |
| gpt2 (huggingface) | 62.5% | 2/3 | 1/3 | 2/2 |

## Architecture Comparison

| Model | Params | RoPE | GQA | Max Context |
|-------|--------|------|-----|-------------|
| SmolLM3-3B (huggingface) | 3B | Selective (5M) | Yes (16:4) | 65536 |
| tinyllama (huggingface) | 1.1B | Yes (10K) | Yes (32:4) | 2048 |
| gpt2-medium (huggingface) | 345M | No | No (MHA) | 1024 |
| MockModel | ? | ? | ? | ? |
| gpt2 (huggingface) | 117M | No | No (MHA) | 1024 |

## Key Findings

### Performance vs Architecture

- **RoPE models** generally perform better on longer prompts
- **GQA models** show similar accuracy with reduced memory
- **Selective RoPE** (SmolLM3) maintains performance while reducing compute

### Domain Insights

- **Math**: Tests numerical reasoning and basic arithmetic
- **English**: Tests grammar, vocabulary, and language understanding
- **History**: Tests factual recall and historical knowledge
- **Coding**: Tests code generation and programming concepts
- **Fiction**: Tests creative writing and coherent generation
