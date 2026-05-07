"""
LLM Judge/Explainer — Feature Explainer

Given a model prediction and its input features, the LLM identifies
which features most influenced the outcome, their direction (supporting
vs. opposing), and their relative impact.

Use case: explaining credit decisions, medical diagnoses, content
          moderation flags, or any tabular ML prediction.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.client import LLMClient
from core.prompts import FEATURE_EXPLAINER_SYSTEM, FEATURE_EXPLAINER_USER
from explainers.base import BaseExplainer, ExplainerResult


@dataclass
class FeatureContribution:
    feature:     str
    value:       str
    direction:   str   # "supporting" | "opposing"
    impact:      str   # "high" | "medium" | "low"
    explanation: str


@dataclass
class FeatureExplanation(ExplainerResult):
    prediction_summary: str                    = ""
    key_drivers:        List[FeatureContribution] = field(default_factory=list)
    overall_explanation: str                   = ""

    def summary(self) -> str:
        high = [d for d in self.key_drivers if d.impact == "high"]
        return (
            f"[FeatureExplainer] "
            f"drivers={len(self.key_drivers)}  "
            f"high_impact={len(high)}  "
            f"prediction={self.prediction_summary[:80]}"
        )

    def top_drivers(self, n: int = 3) -> List[FeatureContribution]:
        order = {"high": 0, "medium": 1, "low": 2}
        return sorted(self.key_drivers, key=lambda d: order.get(d.impact, 3))[:n]


class FeatureExplainer(BaseExplainer):
    """
    Explains a prediction in terms of its input features using an LLM.

    Parameters
    ----------
    client : shared LLMClient
    """

    def explain(
        self,
        prediction: str,
        features: Dict[str, Any],
    ) -> FeatureExplanation:
        """
        Parameters
        ----------
        prediction : text description of what the model predicted
        features   : dict mapping feature name → value
        """
        features_text = "\n".join(
            f"  {k}: {v}" for k, v in features.items()
        )
        user_msg = FEATURE_EXPLAINER_USER.format(
            prediction=prediction, features=features_text
        )
        data = self.client.call_json(user_msg, system_prompt=FEATURE_EXPLAINER_SYSTEM)

        drivers = [
            FeatureContribution(
                feature=d.get("feature", ""),
                value=str(d.get("value", "")),
                direction=d.get("direction", "supporting"),
                impact=d.get("impact", "medium"),
                explanation=d.get("explanation", ""),
            )
            for d in data.get("key_drivers", [])
        ]

        return FeatureExplanation(
            explainer_type="FeatureExplainer",
            input_hash=self._short_hash(prediction + features_text),
            raw_response=data,
            prediction_summary=data.get("prediction_summary", ""),
            key_drivers=drivers,
            overall_explanation=data.get("overall_explanation", ""),
        )


# ------------------------------------------------------------------
# Smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    prediction = "HIGH CREDIT RISK — loan application likely to default (probability: 0.82)"
    features = {
        "annual_income":        "$28,000",
        "credit_score":         520,
        "debt_to_income_ratio": "0.61",
        "employment_length":    "8 months",
        "loan_amount":          "$15,000",
        "previous_defaults":    2,
        "loan_purpose":         "debt consolidation",
        "home_ownership":       "renting",
    }

    exp = FeatureExplainer()
    result = exp.explain(prediction, features)
    print(result.summary())
    print(f"\nOverall explanation:\n  {result.overall_explanation}")
    print("\nTop drivers:")
    for d in result.top_drivers(5):
        arrow = "↑" if d.direction == "supporting" else "↓"
        print(f"  {arrow} [{d.impact:6s}] {d.feature}={d.value}")
        print(f"           {d.explanation[:100]}")

    print(f"\n{exp.client.report()}")
