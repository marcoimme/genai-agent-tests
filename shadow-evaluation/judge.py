"""
Level 3 — LLM-as-judge (semantic evaluation).

Uses a separate LLM to do pairwise comparison of two responses,
with position swap to eliminate positional bias.
"""

import json

from config import JUDGE_MODEL, client

JUDGE_PROMPT = """
You are an expert evaluator for enterprise chatbots. You are shown two responses \
to the same user input. Evaluate which is better or if they are equivalent.

## User Input
{input}

## Response A (current model)
{response_a}

## Response B (candidate model)
{response_b}

## Evaluation Criteria
- **Correctness**: Is the information accurate?
- **Completeness**: Does the response cover all aspects of the question?
- **Clarity**: Is the language clear and appropriate?
- **Context adherence**: Does it correctly use available information?

## Instructions
Respond EXCLUSIVELY with valid JSON, no markdown or comments:
{{
  "winner": "A" | "B" | "tie",
  "confidence": "high" | "medium" | "low",
  "score_a": <1-5>,
  "score_b": <1-5>,
  "reasoning": "<explanation in 2-3 sentences>",
  "criteria": {{
    "correctness": {{"winner": "A"|"B"|"tie", "note": "..."}},
    "completeness": {{"winner": "A"|"B"|"tie", "note": "..."}},
    "clarity": {{"winner": "A"|"B"|"tie", "note": "..."}},
    "context": {{"winner": "A"|"B"|"tie", "note": "..."}}
  }}
}}
"""


def llm_judge(
    input_text: str,
    response_a: str,
    response_b: str,
    judge_model: str | None = None,
) -> dict:
    """
    Uses a third-party LLM as an impartial judge.

    IMPORTANT: the judge model must be different from the models under test.
    If you're comparing gpt-4.1 vs gpt-5.1, use gpt-4o as the judge.
    """
    judge_model = judge_model or JUDGE_MODEL
    prompt = JUDGE_PROMPT.format(
        input=input_text,
        response_a=response_a,
        response_b=response_b,
    )

    response = client.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,  # maximum determinism for the judge
    )

    return json.loads(response.choices[0].message.content)


def llm_judge_with_position_swap(
    input_text: str,
    response_a: str,
    response_b: str,
    judge_model: str | None = None,
) -> dict:
    """
    Eliminates position bias by running the judge twice
    with the response order swapped.

    LLMs tend to prefer the first response shown.
    If the verdict changes when swapping order, confidence is low.
    """
    # First evaluation: A first, B second
    result_1 = llm_judge(input_text, response_a, response_b, judge_model)

    # Second evaluation: B first, A second (swap positions)
    result_2 = llm_judge(input_text, response_b, response_a, judge_model)
    # Realign: if result_2 says "A" wins, it's actually B (it was in A's position)
    swapped_winner = {"A": "B", "B": "A", "tie": "tie"}[result_2["winner"]]

    # If they agree, high confidence
    if result_1["winner"] == swapped_winner:
        return {
            **result_1,
            "position_bias_check": "consistent",
            "confidence": "high",
        }
    else:
        # Disagreement → likely a tie with low confidence
        return {
            "winner": "tie",
            "confidence": "low",
            "reasoning": (
                f"Inconsistent results: original order → {result_1['winner']}, "
                f"swapped order → {swapped_winner}. Possible position bias."
            ),
            "score_a": result_1["score_a"],
            "score_b": result_1["score_b"],
            "position_bias_check": "inconsistent",
        }
