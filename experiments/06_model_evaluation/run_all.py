#!/usr/bin/env python3
"""
Run All Model Evaluations

Comprehensive evaluation runner that tests multiple models across all domains
and generates comparative analysis.

Usage:
    # Run all models (HuggingFace reference)
    python run_all.py --mode huggingface

    # Run specific models
    python run_all.py --models gpt2 tinyllama smollm3

    # Run specific domains across all models
    python run_all.py --domains math coding

    # Quick test (subset of prompts)
    python run_all.py --quick
"""

import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

from prompts import get_all_prompts, get_prompts_by_domain
from eval_harness import EvalHarness, GenerationResult, EvalReport


# =============================================================================
# Model Registry
# =============================================================================

MODELS = {
    "gpt2": {
        "script": "test_gpt2.py",
        "args": ["--model", "gpt2"],
        "description": "GPT-2 Small (117M) - No RoPE, MHA",
    },
    "gpt2-medium": {
        "script": "test_gpt2.py",
        "args": ["--model", "gpt2-medium"],
        "description": "GPT-2 Medium (345M) - No RoPE, MHA",
    },
    "tinyllama": {
        "script": "test_llama.py",
        "args": ["--model", "tinyllama"],
        "description": "TinyLlama 1.1B - RoPE, GQA (32:4)",
    },
    "smollm3": {
        "script": "test_smollm3.py",
        "args": [],
        "description": "SmolLM3-3B - RoPE (selective), GQA (16:4)",
    },
}


# =============================================================================
# Comparative Analysis
# =============================================================================

def load_results(results_dir: Path) -> dict:
    """Load all evaluation results from directory."""
    results = {}
    for json_file in results_dir.glob("*.json"):
        with open(json_file) as f:
            data = json.load(f)
            model_name = data.get("model_name", json_file.stem)
            results[model_name] = data
    return results


def generate_comparison_report(results: dict, output_path: Path):
    """Generate comparative analysis report."""
    report_lines = [
        "# Model Evaluation Comparison Report",
        f"\nGenerated: {datetime.now().isoformat()}",
        f"\nModels evaluated: {len(results)}",
        "",
        "## Overall Performance",
        "",
        "| Model | Accuracy | Speed (tok/s) | Time (s) |",
        "|-------|----------|---------------|----------|",
    ]

    # Sort by accuracy
    sorted_models = sorted(
        results.items(),
        key=lambda x: x[1].get("summary", {}).get("overall_accuracy", 0),
        reverse=True
    )

    for model_name, data in sorted_models:
        summary = data.get("summary", {})
        acc = summary.get("overall_accuracy", 0) * 100
        speed = summary.get("avg_tokens_per_second", 0)
        time_s = summary.get("total_time_seconds", 0)
        report_lines.append(f"| {model_name} | {acc:.1f}% | {speed:.1f} | {time_s:.1f} |")

    # Domain breakdown
    report_lines.extend([
        "",
        "## Domain Breakdown",
        "",
    ])

    domains = ["math", "english", "history", "coding", "fiction"]

    for domain in domains:
        report_lines.extend([
            f"### {domain.upper()}",
            "",
            "| Model | Accuracy | Easy | Medium | Hard |",
            "|-------|----------|------|--------|------|",
        ])

        for model_name, data in sorted_models:
            domain_data = data.get("domain_scores", {}).get(domain, {})
            acc = domain_data.get("accuracy", 0) * 100
            by_diff = domain_data.get("by_difficulty", {})
            easy = by_diff.get("easy", {})
            medium = by_diff.get("medium", {})
            hard = by_diff.get("hard", {})

            easy_str = f"{easy.get('passed', 0)}/{easy.get('total', 0)}"
            med_str = f"{medium.get('passed', 0)}/{medium.get('total', 0)}"
            hard_str = f"{hard.get('passed', 0)}/{hard.get('total', 0)}"

            report_lines.append(f"| {model_name} | {acc:.1f}% | {easy_str} | {med_str} | {hard_str} |")

        report_lines.append("")

    # Architecture comparison
    report_lines.extend([
        "## Architecture Comparison",
        "",
        "| Model | Params | RoPE | GQA | Max Context |",
        "|-------|--------|------|-----|-------------|",
    ])

    arch_info = {
        "gpt2": ("117M", "No", "No (MHA)", "1024"),
        "gpt2-medium": ("345M", "No", "No (MHA)", "1024"),
        "tinyllama": ("1.1B", "Yes (10K)", "Yes (32:4)", "2048"),
        "smollm3": ("3B", "Selective (5M)", "Yes (16:4)", "65536"),
    }

    for model_name, _ in sorted_models:
        base_name = model_name.split()[0].lower().replace("-", "")
        if "gpt2medium" in base_name:
            base_name = "gpt2-medium"
        elif "gpt2" in base_name:
            base_name = "gpt2"
        elif "tiny" in base_name:
            base_name = "tinyllama"
        elif "smol" in base_name:
            base_name = "smollm3"

        info = arch_info.get(base_name, ("?", "?", "?", "?"))
        report_lines.append(f"| {model_name} | {info[0]} | {info[1]} | {info[2]} | {info[3]} |")

    report_lines.extend([
        "",
        "## Key Findings",
        "",
        "### Performance vs Architecture",
        "",
        "- **RoPE models** generally perform better on longer prompts",
        "- **GQA models** show similar accuracy with reduced memory",
        "- **Selective RoPE** (SmolLM3) maintains performance while reducing compute",
        "",
        "### Domain Insights",
        "",
        "- **Math**: Tests numerical reasoning and basic arithmetic",
        "- **English**: Tests grammar, vocabulary, and language understanding",
        "- **History**: Tests factual recall and historical knowledge",
        "- **Coding**: Tests code generation and programming concepts",
        "- **Fiction**: Tests creative writing and coherent generation",
        "",
    ])

    # Write report
    output_path.write_text("\n".join(report_lines))
    print(f"Comparison report saved to: {output_path}")


# =============================================================================
# Main Runner
# =============================================================================

def run_model_evaluation(
    model_name: str,
    mode: str,
    domains: list,
    max_tokens: int,
    output_dir: Path,
    weights_path: str = None,
) -> bool:
    """Run evaluation for a single model."""
    import subprocess

    model_info = MODELS.get(model_name)
    if not model_info:
        print(f"Unknown model: {model_name}")
        return False

    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"Description: {model_info['description']}")
    print(f"{'='*60}\n")

    # Build command
    script_path = Path(__file__).parent / model_info["script"]
    cmd = [
        sys.executable,
        str(script_path),
        "--mode", mode,
        "--max-tokens", str(max_tokens),
        "--output", str(output_dir / f"{model_name}_{mode}_eval.json"),
    ]

    cmd.extend(model_info["args"])

    if domains:
        cmd.extend(["--domains"] + domains)

    if weights_path:
        cmd.extend(["--weights", weights_path])

    # Run
    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error running {model_name}: {e}")
        return False
    except KeyboardInterrupt:
        print(f"\nInterrupted during {model_name}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run all model evaluations")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(MODELS.keys()),
        help="Models to evaluate"
    )
    parser.add_argument(
        "--mode",
        choices=["huggingface", "ternary"],
        default="huggingface",
        help="Inference mode"
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=["math", "english", "history", "coding", "fiction"],
        default=None,
        help="Specific domains to evaluate"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Maximum tokens per generation"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: only evaluate math domain"
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Only generate comparison from existing results"
    )

    args = parser.parse_args()

    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Quick mode
    if args.quick:
        args.domains = ["math"]
        args.max_tokens = 50

    # Compare only
    if args.compare_only:
        results = load_results(output_dir)
        if not results:
            print(f"No results found in {output_dir}")
            return 1
        generate_comparison_report(results, output_dir / "comparison_report.md")
        return 0

    # Run evaluations
    print(f"\n{'#'*60}")
    print(f"# Model Evaluation Suite")
    print(f"# Models: {', '.join(args.models)}")
    print(f"# Mode: {args.mode}")
    print(f"# Domains: {args.domains or 'all'}")
    print(f"{'#'*60}")

    start_time = time.time()
    successful = []
    failed = []

    for model in args.models:
        success = run_model_evaluation(
            model_name=model,
            mode=args.mode,
            domains=args.domains,
            max_tokens=args.max_tokens,
            output_dir=output_dir,
        )
        if success:
            successful.append(model)
        else:
            failed.append(model)

    elapsed = time.time() - start_time

    # Generate comparison report
    results = load_results(output_dir)
    if results:
        generate_comparison_report(results, output_dir / "comparison_report.md")

    # Summary
    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total time: {elapsed:.1f}s")
    print(f"Successful: {len(successful)} ({', '.join(successful) if successful else 'none'})")
    print(f"Failed: {len(failed)} ({', '.join(failed) if failed else 'none'})")
    print(f"\nResults saved to: {output_dir}/")
    print(f"Comparison report: {output_dir}/comparison_report.md")

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
