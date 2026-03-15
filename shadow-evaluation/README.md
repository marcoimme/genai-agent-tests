# Shadow Evaluation — LLM Regression Testing

Detect regressions when changing LLM models or prompts in your chatbot, using a three-tiered evaluation approach: deterministic hard checks, embedding similarity screening, and LLM-as-judge with position swap.

## Quick Start

```bash
sh run.sh
```

## Project Structure

```
shadow-evaluation/
├── golden_dataset.json   # Test cases with input + acceptance criteria
├── config.py             # Azure OpenAI client & settings (reads .env)
├── hard_checks.py        # Level 1: deterministic keyword/length checks
├── similarity.py         # Level 2: embedding cosine similarity
├── judge.py              # Level 3: LLM-as-judge with position swap
├── evaluator.py          # Pipeline combining all three levels
├── run_regression.py     # CLI entry point — runs suite & prints report
├── run.sh
├── .env.example
└── README.md
```

## How It Works

Each test case flows through three evaluation levels:

1. **Hard checks** (free, instant) — keyword presence/absence, length constraints
2. **Embedding similarity** (cheap, fast) — if >0.92, skip the judge
3. **LLM-as-judge** (expensive, thorough) — pairwise comparison with position swap to eliminate bias

```
Hard checks fail? → 🔴 Regression (certain)
Similarity > 0.92? → ⚪ Equivalent (likely)
Judge says B wins? → 🟢 Improvement
Judge says A wins? → 🔴 Regression
Judge says tie?    → ⚪ Equivalent
```

## CLI Options

All options can be set via environment variables (see `.env.example`).

## Exit Codes

- `0` — no regressions found
- `1` — regressions detected (useful for CI/CD gating)

## Golden Dataset Format

Each test case specifies an input and measurable criteria:

```json
{
  "id": "faq_001",
  "description": "Answer to a direct factual question",
  "input": "What are the shipping times for the US?",
  "criteria": {
    "must_mention": ["shipping", "days"],
    "must_not_contain": ["I don't know"],
    "min_length": 40,
    "max_length": 500
  }
}
```

Multi-turn conversations use `turns` instead of `input`:

```json
{
  "id": "context_001",
  "turns": [
    {"role": "user", "content": "My order code is ORD-7231."},
    {"role": "user", "content": "Can you check on its status?"}
  ],
  "criteria": {
    "must_mention": ["ORD-7231"]
  }
}
```

## Adding Test Cases

Edit `golden_dataset.json` to add more cases. Aim for:
- 15-20 cases covering your main use cases
- 2-3 boundary cases (hallucination, missing info)
- 2-3 refusal cases (out-of-scope requests)
