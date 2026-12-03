"""
Evaluation harness for testing ternary models across domains.

This module provides the infrastructure for running evaluations
and collecting metrics.
"""

import json
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Callable, Any
from datetime import datetime
from pathlib import Path

from prompts import EvalPrompt, get_all_prompts, get_prompts_by_domain, validate_response


@dataclass
class GenerationResult:
    """Result of a single generation."""
    prompt: str
    response: str
    tokens_generated: int
    time_seconds: float
    tokens_per_second: float


@dataclass
class EvalResult:
    """Result of evaluating a single prompt."""
    prompt: EvalPrompt
    generation: GenerationResult
    validation: dict
    passed: bool


@dataclass
class DomainScore:
    """Scores for a single domain."""
    domain: str
    total: int = 0
    passed: int = 0
    by_difficulty: Dict[str, Dict[str, int]] = field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        return self.passed / self.total if self.total > 0 else 0.0


@dataclass
class EvalReport:
    """Complete evaluation report."""
    model_name: str
    model_config: dict
    timestamp: str
    total_prompts: int
    total_passed: int
    total_time_seconds: float
    avg_tokens_per_second: float
    domain_scores: Dict[str, DomainScore]
    results: List[EvalResult]

    @property
    def overall_accuracy(self) -> float:
        return self.total_passed / self.total_prompts if self.total_prompts > 0 else 0.0


class EvalHarness:
    """
    Evaluation harness for testing models.

    Usage:
        harness = EvalHarness(
            model_name="GPT-2",
            generate_fn=my_generate_function,
            model_config={"n_layers": 12, "d_model": 768}
        )
        report = harness.run_evaluation()
        harness.save_report(report, "results/gpt2_eval.json")
    """

    def __init__(
        self,
        model_name: str,
        generate_fn: Callable[[str, int], GenerationResult],
        model_config: Optional[dict] = None,
        max_tokens: int = 100,
    ):
        """
        Initialize evaluation harness.

        Args:
            model_name: Name of the model being evaluated
            generate_fn: Function that takes (prompt, max_tokens) and returns GenerationResult
            model_config: Optional dict of model configuration
            max_tokens: Maximum tokens to generate per prompt
        """
        self.model_name = model_name
        self.generate_fn = generate_fn
        self.model_config = model_config or {}
        self.max_tokens = max_tokens

    def evaluate_prompt(self, prompt: EvalPrompt) -> EvalResult:
        """Evaluate a single prompt."""
        # Generate response
        generation = self.generate_fn(prompt.prompt, self.max_tokens)

        # Validate response
        validation = validate_response(prompt, generation.response)

        return EvalResult(
            prompt=prompt,
            generation=generation,
            validation=validation,
            passed=validation["passed"]
        )

    def run_evaluation(
        self,
        prompts: Optional[List[EvalPrompt]] = None,
        domains: Optional[List[str]] = None,
        verbose: bool = True
    ) -> EvalReport:
        """
        Run full evaluation.

        Args:
            prompts: Specific prompts to evaluate (default: all)
            domains: Specific domains to evaluate (default: all)
            verbose: Print progress
        """
        # Get prompts
        if prompts is None:
            if domains:
                prompts = []
                for domain in domains:
                    prompts.extend(get_prompts_by_domain(domain))
            else:
                prompts = get_all_prompts()

        if verbose:
            print(f"\n{'='*60}")
            print(f"Evaluating {self.model_name}")
            print(f"{'='*60}")
            print(f"Total prompts: {len(prompts)}")
            print()

        results: List[EvalResult] = []
        domain_scores: Dict[str, DomainScore] = {}
        total_time = 0.0
        total_tokens = 0

        for i, prompt in enumerate(prompts):
            if verbose:
                print(f"[{i+1}/{len(prompts)}] {prompt.domain}/{prompt.difficulty}: {prompt.description}...", end=" ")

            # Evaluate
            result = self.evaluate_prompt(prompt)
            results.append(result)

            # Update stats
            total_time += result.generation.time_seconds
            total_tokens += result.generation.tokens_generated

            # Update domain scores
            if prompt.domain not in domain_scores:
                domain_scores[prompt.domain] = DomainScore(domain=prompt.domain)

            ds = domain_scores[prompt.domain]
            ds.total += 1
            if result.passed:
                ds.passed += 1

            # Track by difficulty
            if prompt.difficulty not in ds.by_difficulty:
                ds.by_difficulty[prompt.difficulty] = {"total": 0, "passed": 0}
            ds.by_difficulty[prompt.difficulty]["total"] += 1
            if result.passed:
                ds.by_difficulty[prompt.difficulty]["passed"] += 1

            if verbose:
                status = "PASS" if result.passed else "FAIL"
                print(f"{status} ({result.generation.tokens_per_second:.1f} tok/s)")

        # Build report
        report = EvalReport(
            model_name=self.model_name,
            model_config=self.model_config,
            timestamp=datetime.now().isoformat(),
            total_prompts=len(prompts),
            total_passed=sum(1 for r in results if r.passed),
            total_time_seconds=total_time,
            avg_tokens_per_second=total_tokens / total_time if total_time > 0 else 0,
            domain_scores=domain_scores,
            results=results,
        )

        if verbose:
            self.print_summary(report)

        return report

    def print_summary(self, report: EvalReport):
        """Print evaluation summary."""
        print(f"\n{'='*60}")
        print(f"EVALUATION SUMMARY: {report.model_name}")
        print(f"{'='*60}")
        print(f"Overall Accuracy: {report.overall_accuracy*100:.1f}% ({report.total_passed}/{report.total_prompts})")
        print(f"Total Time: {report.total_time_seconds:.2f}s")
        print(f"Avg Speed: {report.avg_tokens_per_second:.1f} tokens/sec")
        print()
        print("Domain Breakdown:")
        print("-" * 50)
        print(f"{'Domain':<12} {'Accuracy':>10} {'Easy':>8} {'Medium':>8} {'Hard':>8}")
        print("-" * 50)

        for domain, score in report.domain_scores.items():
            easy = score.by_difficulty.get("easy", {"total": 0, "passed": 0})
            medium = score.by_difficulty.get("medium", {"total": 0, "passed": 0})
            hard = score.by_difficulty.get("hard", {"total": 0, "passed": 0})

            easy_str = f"{easy['passed']}/{easy['total']}" if easy['total'] > 0 else "-"
            med_str = f"{medium['passed']}/{medium['total']}" if medium['total'] > 0 else "-"
            hard_str = f"{hard['passed']}/{hard['total']}" if hard['total'] > 0 else "-"

            print(f"{domain:<12} {score.accuracy*100:>9.1f}% {easy_str:>8} {med_str:>8} {hard_str:>8}")

        print("-" * 50)

    def save_report(self, report: EvalReport, filepath: str):
        """Save evaluation report to JSON."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable format
        data = {
            "model_name": report.model_name,
            "model_config": report.model_config,
            "timestamp": report.timestamp,
            "summary": {
                "total_prompts": report.total_prompts,
                "total_passed": report.total_passed,
                "overall_accuracy": report.overall_accuracy,
                "total_time_seconds": report.total_time_seconds,
                "avg_tokens_per_second": report.avg_tokens_per_second,
            },
            "domain_scores": {
                domain: {
                    "total": score.total,
                    "passed": score.passed,
                    "accuracy": score.accuracy,
                    "by_difficulty": score.by_difficulty,
                }
                for domain, score in report.domain_scores.items()
            },
            "results": [
                {
                    "domain": r.prompt.domain,
                    "difficulty": r.prompt.difficulty,
                    "description": r.prompt.description,
                    "prompt": r.prompt.prompt,
                    "response": r.generation.response,
                    "passed": r.passed,
                    "validation_reason": r.validation["reason"],
                    "tokens_generated": r.generation.tokens_generated,
                    "time_seconds": r.generation.time_seconds,
                    "tokens_per_second": r.generation.tokens_per_second,
                }
                for r in report.results
            ],
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        print(f"\nReport saved to: {filepath}")


# =============================================================================
# Mock generator for testing the harness
# =============================================================================

def mock_generate(prompt: str, max_tokens: int) -> GenerationResult:
    """Mock generator for testing the harness."""
    import random

    # Simulate some "smart" responses
    response = ""
    if "7 + 5" in prompt:
        response = "The answer is 12."
    elif "15 - 8" in prompt:
        response = "15 minus 8 equals 7."
    elif "6 times 9" in prompt:
        response = "6 times 9 is 54."
    elif "World War II" in prompt:
        response = "World War II ended in 1945."
    elif "Washington" in prompt.lower() or "president" in prompt.lower():
        response = "George Washington was the first President."
    elif "python" in prompt.lower() and "print" in prompt.lower():
        response = "print('Hello')"
    elif "cat" in prompt.lower():
        response = "A cat has soft fur and whiskers."
    else:
        response = "I'm not sure about that. " + "Lorem ipsum " * random.randint(5, 15)

    time_taken = random.uniform(0.1, 0.5)
    tokens = len(response.split())

    return GenerationResult(
        prompt=prompt,
        response=response,
        tokens_generated=tokens,
        time_seconds=time_taken,
        tokens_per_second=tokens / time_taken,
    )


if __name__ == "__main__":
    # Test the harness with mock generator
    print("Testing evaluation harness with mock generator...")

    harness = EvalHarness(
        model_name="MockModel",
        generate_fn=mock_generate,
        model_config={"type": "mock", "version": "1.0"},
        max_tokens=50,
    )

    # Run on subset of domains
    report = harness.run_evaluation(domains=["math", "history"])
    harness.save_report(report, "results/mock_eval.json")
