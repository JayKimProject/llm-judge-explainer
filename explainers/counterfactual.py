"""
LLM Judge/Explainer — Counterfactual Explainer

Generates "what-if" scenarios that would flip or significantly change
a model's prediction. Each counterfactual is minimal (fewest feature
changes) and plausible.

Use case: regulatory fairness explanations ("what would I need to change
          to get approved?"), debugging unexpected model outputs,
          sensitivity analysis.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.client import LLMClient
from core.prompts import COUNTERFACTUAL_EXPLAINER_SYSTEM, COUNTERFACTUAL_EXPLAINER_USER
from explainers.base import BaseExplainer, ExplainerResult


@dataclass
class FeatureChange:
    feature: str
    from_value: str
    to_value:   str


@dataclass
class Counterfactual:
    id:                   int
    changes:              List[FeatureChange]
    resulting_prediction: str
    explanation:          str

    def n_changes(self) -> int:
        return len(self.changes)

    def __str__(self) -> str:
        changes_str = ", ".join(
            f"{c.feature}: {c.from_value} → {c.to_value}" for c in self.changes
        )
        return f"CF#{self.id} [{changes_str}] → {self.resulting_prediction}"


@dataclass
class CounterfactualExplanation(ExplainerResult):
    original_prediction: str              = ""
    counterfactuals:     List[Counterfactual] = field(default_factory=list)
    summary_text:        str              = ""

    def summary(self) -> str:
        return (
            f"[CounterfactualExplainer] "
            f"n={len(self.counterfactuals)}  "
            f"original={self.original_prediction[:60]}"
        )

    def minimal(self) -> Optional[Counterfactual]:
        """Return the counterfactual requiring fewest feature changes."""
        if not self.counterfactuals:
            return None
        return min(self.counterfactuals, key=lambda cf: cf.n_changes())


class CounterfactualExplainer(BaseExplainer):
    """
    Generates counterfactual explanations for model predictions.

    Parameters
    ----------
    client : shared LLMClient
    n      : number of counterfactuals to generate per call
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        n: int = 3,
        **kwargs,
    ):
        super().__init__(client, **kwargs)
        self.n = n

    def explain(
        self,
        prediction: str,
        features: Dict[str, Any],
        n: Optional[int] = None,
    ) -> CounterfactualExplanation:
        """
        Parameters
        ----------
        prediction : the model's current prediction (text)
        features   : dict of current feature name → value
        n          : override number of counterfactuals to generate
        """
        n_cf = n or self.n
        features_text = "\n".join(f"  {k}: {v}" for k, v in features.items())
        user_msg = COUNTERFACTUAL_EXPLAINER_USER.format(
            prediction=prediction, features=features_text, n=n_cf
        )
        data = self.client.call_json(
            user_msg, system_prompt=COUNTERFACTUAL_EXPLAINER_SYSTEM
        )

        cfs = []
        for cf_raw in data.get("counterfactuals", []):
            changes = [
                FeatureChange(
                    feature=ch.get("feature", ""),
                    from_value=str(ch.get("from", "")),
                    to_value=str(ch.get("to", "")),
                )
                for ch in cf_raw.get("changes", [])
            ]
            cfs.append(
                Counterfactual(
                    id=cf_raw.get("id", 0),
                    changes=changes,
                    resulting_prediction=cf_raw.get("resulting_prediction", ""),
                    explanation=cf_raw.get("explanation", ""),
                )
            )

        return CounterfactualExplanation(
            explainer_type="CounterfactualExplainer",
            input_hash=self._short_hash(prediction + features_text),
            raw_response=data,
            original_prediction=data.get("original_prediction", prediction),
            counterfactuals=cfs,
            summary_text=data.get("summary", ""),
        )


# ------------------------------------------------------------------
# Smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    prediction = "REJECTED — loan application denied (default probability: 0.82)"
    features = {
        "annual_income":        "$28,000",
        "credit_score":         520,
        "debt_to_income_ratio": "0.61",
        "employment_length":    "8 months",
        "loan_amount":          "$15,000",
        "previous_defaults":    2,
        "home_ownership":       "renting",
    }

    exp = CounterfactualExplainer(n=3)
    result = exp.explain(prediction, features)
    print(result.summary())
    print(f"\nSummary: {result.summary_text}")
    print(f"\nMinimal counterfactual: {result.minimal()}")
    print("\nAll counterfactuals:")
    for cf in result.counterfactuals:
        print(f"\n  {cf}")
        print(f"  Explanation: {cf.explanation[:120]}")

    print(f"\n{exp.client.report()}")
