"""
LLM Judge/Explainer — Summary Explainer

Translates any technical AI output into a plain-language explanation
targeting a non-technical audience. Returns a headline, a short
explanation, an optional analogy, and key caveats.

Use case: user-facing explanations in production apps, regulatory
          disclosures, medical result summaries, audit reports.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from core.client import LLMClient
from core.prompts import SUMMARY_EXPLAINER_SYSTEM, SUMMARY_EXPLAINER_USER
from explainers.base import BaseExplainer, ExplainerResult


@dataclass
class SummaryExplanation(ExplainerResult):
    headline:    str        = ""
    explanation: str        = ""
    analogy:     Optional[str] = None
    caveats:     List[str]  = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"[SummaryExplainer] "
            f"headline={self.headline[:60]}  "
            f"caveats={len(self.caveats)}"
        )

    def render(self) -> str:
        lines = [
            f"Headline   : {self.headline}",
            f"Explanation: {self.explanation}",
        ]
        if self.analogy:
            lines.append(f"Analogy    : {self.analogy}")
        if self.caveats:
            lines.append("Caveats    :")
            lines += [f"  • {c}" for c in self.caveats]
        return "\n".join(lines)


class SummaryExplainer(BaseExplainer):
    """
    Produces plain-language summaries of technical AI outputs.

    Parameters
    ----------
    client : shared LLMClient
    """

    def explain(
        self,
        technical_output: str,
        context: str = "",
    ) -> SummaryExplanation:
        """
        Parameters
        ----------
        technical_output : the raw AI/ML output text to explain
        context          : optional description of the system that produced it
        """
        user_msg = SUMMARY_EXPLAINER_USER.format(
            technical_output=technical_output,
            context=context or "An AI system produced this output.",
        )
        data = self.client.call_json(user_msg, system_prompt=SUMMARY_EXPLAINER_SYSTEM)

        return SummaryExplanation(
            explainer_type="SummaryExplainer",
            input_hash=self._short_hash(technical_output),
            raw_response=data,
            headline=data.get("headline", ""),
            explanation=data.get("explanation", ""),
            analogy=data.get("analogy") or None,
            caveats=data.get("caveats", []),
        )


# ------------------------------------------------------------------
# Smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    technical_output = (
        "Patient classification: HIGH RISK — predicted 5-year cardiovascular event "
        "probability = 0.73 (95% CI: 0.61–0.84). SHAP top contributors: "
        "LDL_cholesterol=+0.31, systolic_BP=+0.28, smoking_status=+0.19, "
        "BMI=+0.12, HbA1c=+0.09. Model: XGBoost v2.1, AUC=0.87 on test cohort."
    )
    context = (
        "A cardiovascular risk prediction model used in a clinical decision "
        "support system to help doctors triage patients for preventive treatment."
    )

    exp = SummaryExplainer()
    result = exp.explain(technical_output, context)
    print(result.summary())
    print()
    print(result.render())
    print(f"\n{exp.client.report()}")
