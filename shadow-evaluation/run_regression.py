#!/usr/bin/env python3
"""
Shadow Evaluation — Regression Test Runner.

Runs the entire golden dataset against baseline and candidate models,
then prints and saves a regression report.

Usage:
    python run_regression.py
    python run_regression.py --dataset golden_dataset.json --baseline gpt-4.1 --candidate gpt-5.1
"""

import argparse
import json
import sys
from pathlib import Path

from config import MODEL_BASELINE, MODEL_CANDIDATE, SYSTEM_PROMPT
from evaluator import evaluate_case


def run_regression_test(
    golden_dataset_path: str,
    system_prompt: str,
    model_baseline: str,
    model_candidate: str,
) -> dict:
    """Runs the entire regression suite and produces the report."""

    with open(golden_dataset_path) as f:
        cases = json.load(f)

    results = []
    for case in cases:
        print(f"  Evaluating [{case['id']}]...", end=" ", flush=True)
        result = evaluate_case(case, model_baseline, model_candidate, system_prompt)
        results.append(result)

        icon = {"regression": "🔴", "improvement": "🟢", "equivalent": "⚪"}
        print(f"{icon[result['verdict']]} {result['verdict']} ({result['confidence']})")

    # Compute aggregate metrics
    total = len(results)
    regressions = [r for r in results if r["verdict"] == "regression"]
    improvements = [r for r in results if r["verdict"] == "improvement"]
    equivalents = [r for r in results if r["verdict"] == "equivalent"]
    judge_calls = sum(1 for r in results if r["judge_used"])

    avg_latency_baseline = sum(r["latency_baseline_ms"] for r in results) / total
    avg_latency_candidate = sum(r["latency_candidate_ms"] for r in results) / total

    report = {
        "summary": {
            "model_baseline": model_baseline,
            "model_candidate": model_candidate,
            "total_cases": total,
            "regressions": len(regressions),
            "improvements": len(improvements),
            "equivalent": len(equivalents),
            "regression_rate": f"{len(regressions)/total:.0%}",
            "judge_calls": judge_calls,
            "judge_calls_saved": f"{(total - judge_calls)/total:.0%}",
            "avg_latency_baseline_ms": round(avg_latency_baseline),
            "avg_latency_candidate_ms": round(avg_latency_candidate),
        },
        "regressions": [
            {
                "test_id": r["test_id"],
                "reason": r["reason"],
                "confidence": r["confidence"],
            }
            for r in regressions
        ],
        "improvements": [
            {
                "test_id": r["test_id"],
                "reason": r["reason"],
                "confidence": r["confidence"],
            }
            for r in improvements
        ],
        "all_results": results,
    }

    return report


def print_report(report: dict) -> None:
    s = report["summary"]
    print("\n" + "=" * 60)
    print("REGRESSION REPORT")
    print("=" * 60)
    print(f"Baseline:  {s['model_baseline']}")
    print(f"Candidate: {s['model_candidate']}")
    print(f"Total cases: {s['total_cases']}")
    print(f"Judge calls: {s['judge_calls']} (saved: {s['judge_calls_saved']})")
    print(
        f"Avg latency: {s['avg_latency_baseline_ms']}ms → {s['avg_latency_candidate_ms']}ms"
    )
    print()

    if report["regressions"]:
        print(f"🔴 REGRESSIONS: {s['regressions']}")
        for r in report["regressions"]:
            print(
                f"   - [{r['test_id']}] {r['reason']} (confidence: {r['confidence']})"
            )
    else:
        print("🟢 No regressions detected")

    if report["improvements"]:
        print(f"\n🟢 IMPROVEMENTS: {s['improvements']}")
        for r in report["improvements"]:
            print(
                f"   + [{r['test_id']}] {r['reason']} (confidence: {r['confidence']})"
            )

    print(f"\n⚪ Equivalent: {s['equivalent']}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Run shadow evaluation regression tests on a golden dataset."
    )
    parser.add_argument(
        "--dataset",
        default="golden_dataset.json",
        help="Path to the golden dataset JSON file (default: golden_dataset.json)",
    )
    parser.add_argument(
        "--baseline",
        default=MODEL_BASELINE,
        help=f"Baseline model name (default: {MODEL_BASELINE})",
    )
    parser.add_argument(
        "--candidate",
        default=MODEL_CANDIDATE,
        help=f"Candidate model name (default: {MODEL_CANDIDATE})",
    )
    parser.add_argument(
        "--output",
        default="regression_report.json",
        help="Path to save the JSON report (default: regression_report.json)",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Error: dataset file not found: {dataset_path}")
        sys.exit(1)

    print(f"Shadow Evaluation: {args.baseline} vs {args.candidate}")
    print(f"Dataset: {dataset_path}")
    print()

    report = run_regression_test(
        golden_dataset_path=str(dataset_path),
        system_prompt=SYSTEM_PROMPT,
        model_baseline=args.baseline,
        model_candidate=args.candidate,
    )

    print_report(report)

    # Save full report
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nFull report saved to: {output_path}")

    # Exit with non-zero code if regressions found (useful for CI/CD)
    if report["summary"]["regressions"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
