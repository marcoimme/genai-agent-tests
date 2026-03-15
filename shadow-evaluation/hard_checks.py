"""
Level 1 — Hard checks (deterministic, zero cost).

These checks verify keywords, length, and format without calling any LLM.
"""


def run_hard_checks(output: str, criteria: dict) -> dict:
    """
    Deterministic checks: keywords, length, format.
    No LLM calls — instant and free.
    """
    results = {}
    all_passed = True

    # Required keyword checks
    if "must_mention" in criteria:
        for keyword in criteria["must_mention"]:
            found = keyword.lower() in output.lower()
            results[f"must_mention:{keyword}"] = {
                "passed": found,
                "type": "hard",
            }
            all_passed = all_passed and found

    # Forbidden keyword checks
    if "must_not_contain" in criteria:
        for phrase in criteria["must_not_contain"]:
            absent = phrase.lower() not in output.lower()
            results[f"must_not_contain:{phrase}"] = {
                "passed": absent,
                "type": "hard",
            }
            all_passed = all_passed and absent

    # Minimum length check
    if "min_length" in criteria:
        ok = len(output) >= criteria["min_length"]
        results["min_length"] = {
            "passed": ok,
            "expected": criteria["min_length"],
            "actual": len(output),
            "type": "hard",
        }
        all_passed = all_passed and ok

    # Maximum length check
    if "max_length" in criteria:
        ok = len(output) <= criteria["max_length"]
        results["max_length"] = {
            "passed": ok,
            "expected": criteria["max_length"],
            "actual": len(output),
            "type": "hard",
        }
        all_passed = all_passed and ok

    return {"passed": all_passed, "details": results}
