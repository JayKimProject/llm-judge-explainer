"""
LLM Judge/Explainer — End-to-End Demo Pipeline

Demonstrates all four judges and all four explainers on realistic
examples. Requires ANTHROPIC_API_KEY in the environment.

Usage
-----
  export ANTHROPIC_API_KEY=sk-...
  python pipeline.py                 # full demo
  python pipeline.py --judges-only   # skip explainers
  python pipeline.py --model sonnet  # use claude-sonnet-4-6
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.client import LLMClient, DEFAULT_MODEL, STRONG_MODEL

# ------------------------------------------------------------------
# Demo data
# ------------------------------------------------------------------

JUDGE_TASK = "Explain why the sky is blue in terms a 10-year-old would understand."

RESPONSE_GOOD = (
    "The sky looks blue because of something called Rayleigh scattering. "
    "Sunlight is actually made of all the colours of the rainbow mixed together. "
    "When sunlight enters the air, it bumps into tiny air molecules. "
    "Blue light bounces around much more than other colours because its waves "
    "are shorter — imagine throwing a small ball versus a big ball through a "
    "fence. The small ball bounces everywhere! So blue light scatters all over "
    "the sky, and that's what we see."
)

RESPONSE_MEDIOCRE = (
    "The sky is blue because of the way sunlight interacts with the atmosphere. "
    "Light scatters, and blue light scatters more than other colours."
)

RESPONSE_BAD = "The sky is blue because water reflects onto it from the ocean."

CODING_TASK = "Write a Python function to check if a number is prime."
CODING_GOOD = '''\
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(n**0.5) + 1, 2):
        return n % i != 0
    return True
'''
CODING_REFERENCE = '''\
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True
'''

CODING_CRITERIA = [
    "Defines a function named is_prime.",
    "Accepts a single integer argument.",
    "Returns a boolean value.",
    "Handles edge cases: n < 2 returns False.",
    "Correctly identifies prime numbers.",
    "Uses an efficient algorithm (not trial division up to n).",
]

PREDICTION = "HIGH CREDIT RISK — loan likely to default (probability: 0.78)"
FEATURES = {
    "annual_income":        "$31,000",
    "credit_score":         510,
    "debt_to_income_ratio": "0.58",
    "employment_length":    "6 months",
    "loan_amount":          "$12,000",
    "previous_defaults":    1,
    "home_ownership":       "renting",
}

COT_QUESTION = (
    "A car travels 120 km at 60 km/h, then 120 km at 40 km/h. "
    "What is the average speed for the whole journey?"
)
COT_ANSWER = "48 km/h"

TECHNICAL_OUTPUT = (
    "Anomaly detected: bearing fault signature. "
    "Bearing defect frequency amplitude: 3.2× baseline. "
    "BPFO sideband energy: 0.47 (threshold: 0.15). "
    "Recommended action: schedule maintenance within 72 hours."
)
TECHNICAL_CONTEXT = (
    "Industrial motor health monitoring system that analyses electrical "
    "current signals to detect mechanical faults without physical sensors."
)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def run_judges(client: LLMClient) -> None:
    from judges.score_judge    import ScoreJudge
    from judges.criteria_judge import CriteriaJudge
    from judges.pairwise_judge import PairwiseJudge
    from judges.reference_judge import ReferenceJudge

    # ── Score Judge ────────────────────────────────────────────────
    section("1 · Score Judge  (1–10 quality rating)")
    sj = ScoreJudge(client=client)

    for label, resp in [("Good", RESPONSE_GOOD),
                         ("Mediocre", RESPONSE_MEDIOCRE),
                         ("Bad", RESPONSE_BAD)]:
        r = sj.judge(JUDGE_TASK, resp)
        print(f"\n  [{label}]  {r.summary()}")
        print(f"  Reasoning : {r.reasoning[:120]}…")
        if r.weaknesses:
            print(f"  Weaknesses: {r.weaknesses[0]}")

    # ── Criteria Judge ─────────────────────────────────────────────
    section("2 · Criteria Judge  (rubric pass/fail)")
    cj = CriteriaJudge(client=client, criteria=CODING_CRITERIA)
    r = cj.judge(CODING_TASK, CODING_GOOD)
    print(f"\n  {r.summary()}")
    for cr in r.criteria_results:
        icon = "✓" if cr.passed() else "✗"
        print(f"  {icon} {cr.criterion[:55]:55s} | {cr.justification[:55]}")

    # ── Pairwise Judge ─────────────────────────────────────────────
    section("3 · Pairwise Judge  (A vs B comparison)")
    pj = PairwiseJudge(client=client, debias=False)   # debias=False saves API calls
    r = pj.judge(JUDGE_TASK, RESPONSE_GOOD, RESPONSE_BAD)
    print(f"\n  {r.summary()}")
    print(f"  Reasoning: {r.reasoning[:180]}…")
    for d in r.dimension_breakdown:
        print(f"  [{d.dimension:14s}] winner={d.winner}  {d.note[:55]}")

    # ── Reference Judge ────────────────────────────────────────────
    section("4 · Reference Judge  (vs gold standard)")
    rj = ReferenceJudge(client=client, threshold=0.7)
    r = rj.judge(CODING_TASK, CODING_REFERENCE, CODING_GOOD)
    print(f"\n  {r.summary()}")
    print(f"  Covered    : {r.covered_points}")
    print(f"  Missed     : {r.missed_points}")
    print(f"  Halluc.    : {r.hallucinations}")


def run_explainers(client: LLMClient) -> None:
    from explainers.feature_explainer   import FeatureExplainer
    from explainers.counterfactual      import CounterfactualExplainer
    from explainers.chain_of_thought    import ChainOfThoughtExplainer
    from explainers.summary_explainer   import SummaryExplainer

    # ── Feature Explainer ──────────────────────────────────────────
    section("5 · Feature Explainer  (which inputs drove the prediction)")
    fe = FeatureExplainer(client=client)
    r = fe.explain(PREDICTION, FEATURES)
    print(f"\n  {r.summary()}")
    print(f"\n  {r.overall_explanation}")
    print("\n  Top 3 drivers:")
    for d in r.top_drivers(3):
        arrow = "↑" if d.direction == "supporting" else "↓"
        print(f"    {arrow} [{d.impact:6s}] {d.feature}={d.value}")
        print(f"              {d.explanation[:100]}")

    # ── Counterfactual Explainer ───────────────────────────────────
    section("6 · Counterfactual Explainer  (what-if scenarios)")
    ce = CounterfactualExplainer(client=client, n=3)
    r = ce.explain(PREDICTION, FEATURES)
    print(f"\n  {r.summary()}")
    print(f"\n  Summary: {r.summary_text}")
    print(f"\n  Minimal counterfactual: {r.minimal()}")

    # ── Chain-of-Thought Explainer ─────────────────────────────────
    section("7 · Chain-of-Thought Explainer  (step-by-step reasoning)")
    cot = ChainOfThoughtExplainer(client=client)
    r = cot.explain(COT_QUESTION, COT_ANSWER)
    print(f"\n  {r.summary()}")
    print()
    print(r.render())

    # ── Summary Explainer ──────────────────────────────────────────
    section("8 · Summary Explainer  (plain-language translation)")
    se = SummaryExplainer(client=client)
    r = se.explain(TECHNICAL_OUTPUT, TECHNICAL_CONTEXT)
    print(f"\n  {r.summary()}")
    print()
    print(r.render())


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LLM Judge/Explainer Pipeline Demo")
    parser.add_argument("--judges-only", action="store_true")
    parser.add_argument("--explainers-only", action="store_true")
    parser.add_argument("--model", choices=["haiku", "sonnet"],
                        default="haiku",
                        help="haiku=fast/cheap  sonnet=higher quality")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        sys.exit(1)

    model = DEFAULT_MODEL if args.model == "haiku" else STRONG_MODEL
    print(f"Using model: {model}")

    client = LLMClient(model=model, max_tokens=1024)

    if not args.explainers_only:
        run_judges(client)
    if not args.judges_only:
        run_explainers(client)

    section("Token Usage")
    print(f"  {client.report()}")


if __name__ == "__main__":
    main()
