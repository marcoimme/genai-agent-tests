"""
Complete evaluation pipeline.

Combines hard checks → embedding similarity → LLM-as-judge
to evaluate a single test case against two models.
"""

import time

from config import SIMILARITY_THRESHOLD, SYSTEM_PROMPT, TEMPERATURE, client
from hard_checks import run_hard_checks
from judge import llm_judge_with_position_swap
from similarity import similarity_check


def run_chat(model: str, messages: list[dict]) -> tuple[str, float]:
    """Runs a chat completion and returns (response_text, latency_ms)."""
    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=TEMPERATURE,
    )
    latency = (time.time() - start) * 1000
    return response.choices[0].message.content, latency


def build_messages(case: dict, system_prompt: str) -> list[dict]:
    """Builds the message list from a test case."""
    messages = [{"role": "system", "content": system_prompt}]
    if "turns" in case:
        for turn in case["turns"]:
            messages.append(turn)
    else:
        messages.append({"role": "user", "content": case["input"]})
    return messages


def evaluate_case(
    case: dict,
    model_baseline: str,
    model_candidate: str,
    system_prompt: str | None = None,
    similarity_threshold: float | None = None,
) -> dict:
    """
    Evaluates a single test case against both models.

    Flow:
    1. Generate responses from both models
    2. Hard checks on both
    3. Embedding similarity
    4. If needed, LLM-as-judge
    """
    system_prompt = system_prompt or SYSTEM_PROMPT
    similarity_threshold = similarity_threshold or SIMILARITY_THRESHOLD

    messages = build_messages(case, system_prompt)
    input_text = case.get("input") or case["turns"][-1]["content"]

    # 1. Generate responses
    output_a, latency_a = run_chat(model_baseline, messages)
    output_b, latency_b = run_chat(model_candidate, messages)

    # 2. Hard checks on both responses
    hard_a = run_hard_checks(output_a, case["criteria"])
    hard_b = run_hard_checks(output_b, case["criteria"])

    # If candidate fails hard checks that the baseline passed → certain regression
    if hard_a["passed"] and not hard_b["passed"]:
        return {
            "test_id": case["id"],
            "verdict": "regression",
            "confidence": "high",
            "reason": "Candidate model fails deterministic checks that the baseline passed",
            "hard_checks_baseline": hard_a,
            "hard_checks_candidate": hard_b,
            "output_baseline": output_a,
            "output_candidate": output_b,
            "latency_baseline_ms": latency_a,
            "latency_candidate_ms": latency_b,
            "judge_used": False,
        }

    # 3. Embedding similarity
    sim = similarity_check(output_a, output_b, similarity_threshold)

    # If similarity is very high, the responses are essentially identical
    if sim["skip_judge"]:
        return {
            "test_id": case["id"],
            "verdict": "equivalent",
            "confidence": "medium",
            "reason": f"High embedding similarity ({sim['similarity']}), responses equivalent",
            "similarity": sim["similarity"],
            "hard_checks_baseline": hard_a,
            "hard_checks_candidate": hard_b,
            "output_baseline": output_a,
            "output_candidate": output_b,
            "latency_baseline_ms": latency_a,
            "latency_candidate_ms": latency_b,
            "judge_used": False,
        }

    # 4. LLM-as-judge with position swap to eliminate bias
    judge_result = llm_judge_with_position_swap(input_text, output_a, output_b)

    # Determine the verdict
    if judge_result["winner"] == "B":
        verdict = "improvement"
    elif judge_result["winner"] == "A":
        verdict = "regression"
    else:
        verdict = "equivalent"

    return {
        "test_id": case["id"],
        "verdict": verdict,
        "confidence": judge_result["confidence"],
        "reason": judge_result["reasoning"],
        "similarity": sim["similarity"],
        "judge": judge_result,
        "hard_checks_baseline": hard_a,
        "hard_checks_candidate": hard_b,
        "output_baseline": output_a,
        "output_candidate": output_b,
        "latency_baseline_ms": latency_a,
        "latency_candidate_ms": latency_b,
        "judge_used": True,
    }
