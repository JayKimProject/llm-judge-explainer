# LLM Judge / Explainer Design

> Use Claude as a quality judge and as an explainability layer — no task-specific training required.

This portfolio implements two complementary roles for a large language model:

- **Judge** — evaluate the quality of AI-generated outputs using structured rubrics
- **Explainer** — translate model decisions into human-readable reasoning

Both roles operate via the Anthropic API with **prompt caching** enabled on long system prompts, reducing cost on repeated evaluations.

---

## Why LLM-as-Judge?

Traditional evaluation metrics (BLEU, ROUGE, accuracy) measure surface similarity but miss semantic quality. Human evaluation is accurate but slow and expensive. LLM judges fill the gap:

| Method | Speed | Cost | Semantic Quality | Scalable |
|---|---|---|---|---|
| Rule-based metrics | Fast | Free | Low | Yes |
| Human annotation | Slow | High | High | No |
| **LLM judge** | Fast | Low | High | Yes |

LLM explainers address the complementary problem: a model gives an answer or prediction, but the user needs to understand *why*.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        core/                                │
│  ┌──────────────────┐   ┌─────────────────────────────┐    │
│  │  LLMClient       │   │  Prompt Templates            │    │
│  │  • API wrapper   │   │  • System prompts (cached)  │    │
│  │  • Caching       │   │  • User message formatters  │    │
│  │  • Usage tracker │   │  • JSON output schemas      │    │
│  └──────────────────┘   └─────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
           │                              │
    ┌──────┴──────┐               ┌───────┴──────┐
    ▼             ▼               ▼              ▼
  judges/      judges/       explainers/   explainers/
  ────────     ────────      ──────────    ──────────
  Score        Pairwise      Feature       Summary
  Criteria     Reference     Counterfact.  Chain-of-Thought
           │                              │
    ┌──────┴──────────────────────────────┘
    ▼
calibration/            evaluation/
─────────────           ─────────────────
JudgeCalibrator         score_distribution
ConsistencyChecker      position_bias_test
                        self_consistency
                        agreement_with_human
```

---

## Repository Structure

```
llm_judge_explainer/
│
├── core/
│   ├── client.py             # Anthropic API client with prompt caching & usage tracking
│   └── prompts.py            # All system/user prompt templates (versioned here)
│
├── judges/
│   ├── base.py               # Abstract BaseJudge + JudgeResult dataclass
│   ├── score_judge.py        # Numeric 1–10 quality rating
│   ├── criteria_judge.py     # Pass/fail rubric evaluation
│   ├── pairwise_judge.py     # A vs B comparison with position-bias mitigation
│   └── reference_judge.py    # Coverage + accuracy vs gold-standard answer
│
├── explainers/
│   ├── base.py               # Abstract BaseExplainer + ExplainerResult dataclass
│   ├── feature_explainer.py  # Which features drove the prediction
│   ├── counterfactual.py     # What-if scenarios that flip the outcome
│   ├── chain_of_thought.py   # Step-by-step reasoning reconstruction
│   └── summary_explainer.py  # Plain-language translation for non-technical users
│
├── calibration/
│   └── calibrator.py         # Align LLM scores to human ratings (linear fit + κ)
│
├── evaluation/
│   └── metrics.py            # Score distribution, position bias, self-consistency
│
└── pipeline.py               # End-to-end demo (run this)
```

---

## Quickstart

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set API key
export ANTHROPIC_API_KEY=sk-ant-...

# 3. Run full demo
python pipeline.py

# 4. Judges only (faster)
python pipeline.py --judges-only

# 5. Use Sonnet for higher quality
python pipeline.py --model sonnet
```

---

## Judges

### Score Judge — `judges/score_judge.py`

Rates a response 1–10 with reasoning, strengths, and weaknesses.

```python
from judges.score_judge import ScoreJudge

judge = ScoreJudge()
result = judge.judge(
    task="Explain gradient descent in two sentences.",
    response="It's a way machines learn by doing math."
)
print(result.score)          # 3
print(result.weaknesses)     # ["Too vague", "No mention of loss function", ...]
print(result.passed())       # False  (default threshold=7)
```

**Batch ranking:**
```python
results = judge.rank(task, responses=[resp_a, resp_b, resp_c])
# → [(1, ScoreResult), (2, ScoreResult), (3, ScoreResult)]
```

---

### Criteria Judge — `judges/criteria_judge.py`

Evaluates a response against an explicit rubric. Each criterion is independently PASS/FAIL.

```python
from judges.criteria_judge import CriteriaJudge

criteria = [
    "Response is factually accurate.",
    "Response is under 100 words.",
    "Response uses an example.",
    "No harmful content present.",
]

judge = CriteriaJudge(criteria=criteria)
result = judge.judge(task, response)

print(result.overall)            # "PASS" or "FAIL"
print(result.score)              # 0.75  (3/4 criteria passed)
print(result.failed_criteria())  # [CriterionResult(...)]
```

---

### Pairwise Judge — `judges/pairwise_judge.py`

Compares two responses (A vs B) across accuracy, clarity, completeness, and helpfulness. Includes **position-bias mitigation** — the pair is evaluated in both orders; if they disagree, the result is "tie".

```python
from judges.pairwise_judge import PairwiseJudge

judge = PairwiseJudge(debias=True)
result = judge.judge(task, response_a, response_b)

print(result.winner)        # "A", "B", or "tie"
print(result.score_a)       # 8
print(result.score_b)       # 4

for dim in result.dimension_breakdown:
    print(f"{dim.dimension}: winner={dim.winner}")
    # accuracy: winner=A
    # clarity: winner=A
    # ...
```

**Round-robin tournament:**
```python
ranking = judge.tournament(task, responses=[r1, r2, r3, r4])
# → [("Response 0", 3), ("Response 2", 2), ...]
```

---

### Reference Judge — `judges/reference_judge.py`

Compares a response to a gold-standard answer. Measures fact coverage and detects hallucinations.

```python
from judges.reference_judge import ReferenceJudge

judge = ReferenceJudge(threshold=0.7)
result = judge.judge(task, reference=gold_answer, response=model_output)

print(result.coverage_score)   # 0.85  — fraction of gold facts present
print(result.accuracy_score)   # 0.90  — 1 - hallucination rate
print(result.overall_score)    # 0.87  — harmonic mean
print(result.hallucinations)   # ["The sky is blue because of the ocean", ...]
print(result.passed())         # True
```

---

## Explainers

### Feature Explainer — `explainers/feature_explainer.py`

Identifies which input features drove a prediction and explains each one.

```python
from explainers.feature_explainer import FeatureExplainer

exp = FeatureExplainer()
result = exp.explain(
    prediction="HIGH CREDIT RISK — default probability: 0.78",
    features={
        "credit_score": 510,
        "debt_to_income_ratio": "0.58",
        "previous_defaults": 1,
        ...
    }
)

for driver in result.top_drivers(3):
    print(f"[{driver.impact}] {driver.feature}: {driver.explanation}")
# [high]   credit_score: A score of 510 is well below the 620 threshold...
# [high]   debt_to_income_ratio: At 0.58, the applicant owes more than...
# [medium] previous_defaults: One prior default significantly raises...
```

---

### Counterfactual Explainer — `explainers/counterfactual.py`

Generates "what would need to change" scenarios that flip the model's prediction.

```python
from explainers.counterfactual import CounterfactualExplainer

exp = CounterfactualExplainer(n=3)
result = exp.explain(prediction, features)

# Minimal counterfactual (fewest changes needed)
cf = result.minimal()
print(cf)
# CF#1 [credit_score: 510 → 640, previous_defaults: 1 → 0]
# → LOW CREDIT RISK (probability: 0.31)
```

---

### Chain-of-Thought Explainer — `explainers/chain_of_thought.py`

Reconstructs the logical steps from question to answer.

```python
from explainers.chain_of_thought import ChainOfThoughtExplainer

exp = ChainOfThoughtExplainer()
result = exp.explain(
    question="A car travels 120 km at 60 km/h, then 120 km at 40 km/h. Average speed?",
    answer="48 km/h"
)

print(result.render())
# Question: Find the average speed for a two-leg journey...
# Step 1: Calculate time for leg 1
#   120 km ÷ 60 km/h = 2 hours
# Step 2: Calculate time for leg 2
#   120 km ÷ 40 km/h = 3 hours
# Step 3: Compute average speed using total distance and total time
#   240 km ÷ 5 h = 48 km/h
# Conclusion: ...
# Confidence: high
```

---

### Summary Explainer — `explainers/summary_explainer.py`

Translates technical AI output into plain language for non-technical users.

```python
from explainers.summary_explainer import SummaryExplainer

exp = SummaryExplainer()
result = exp.explain(
    technical_output="Anomaly detected: bearing fault. BPFO amplitude: 3.2× baseline...",
    context="Industrial motor monitoring system."
)

print(result.headline)     # "Your motor has an early-stage bearing fault."
print(result.explanation)  # "The monitoring system detected an unusual vibration..."
print(result.analogy)      # "Think of it like a squeaky wheel that's just starting..."
print(result.caveats)      # ["This is a prediction, not a confirmed diagnosis", ...]
```

---

## Calibration

Align LLM judge scores to human annotation scores using linear regression:

```python
from calibration.calibrator import JudgeCalibrator

cal = JudgeCalibrator(n_bins=3)
result = cal.fit(llm_scores=[7, 8, 6, 9, 5], human_scores=[6, 7, 5, 8, 4])

print(result)
# n=5  slope=1.00  intercept=-1.00  r=1.000  MAE=1.00→0.00  κ=1.000

calibrated = cal.calibrate([7.5, 8.0])  # → [6.5, 7.0]
```

---

## Evaluation

Measure judge quality without labels (self-consistency) or with labels (agreement):

```python
from evaluation.metrics import (
    score_distribution, self_consistency,
    position_bias_test, agreement_with_human,
)

# Distribution of scores from a batch run
dist = score_distribution(scores)
# → {"mean": 7.2, "std": 1.4, "median": 7.0, ...}

# Position bias in pairwise judge
bias = position_bias_test(results_ab, results_ba)
# → {"bias_detected": False, "first_position_win_rate": 0.52, ...}

# Agreement with human raters
agr = agreement_with_human(llm_scores, human_scores)
# → {"pearson_r": 0.87, "cohens_kappa": 0.72,
#    "interpretation": "substantial agreement", ...}
```

---

## Design Principles

**Structured JSON output** — all judges and explainers return typed dataclasses parsed from JSON. This makes downstream processing reliable and avoids brittle string parsing.

**Reasoning before verdict** — every prompt instructs the model to reason step-by-step *before* assigning a score or label. This reduces anchoring bias and produces more consistent results.

**Prompt caching** — system prompts are cached at the Anthropic API level. The first call in a session pays full price; subsequent calls with the same system prompt reuse the cache, cutting cost significantly on batch runs.

**Position-bias mitigation** — the pairwise judge evaluates each pair in both orders (A→B and B→A). A final verdict is only declared when both orderings agree; otherwise the result is "tie".

**Shared client** — a single `LLMClient` instance is shared across all judges and explainers in a session. This gives a single cumulative token-usage counter for the entire run.

---

## Requirements

```
anthropic>=0.40
numpy>=1.24
```

Python 3.9+. No GPU required.
