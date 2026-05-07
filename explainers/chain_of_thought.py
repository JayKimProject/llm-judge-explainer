"""
LLM Judge/Explainer — Chain-of-Thought Explainer

Reconstructs the step-by-step reasoning that leads from a question
to an answer. Useful for auditing whether a model's answer is well
founded, or for teaching by showing the derivation.

Use case: tutoring systems, medical/legal reasoning audit,
          math problem walkthroughs, debugging LLM reasoning chains.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from core.client import LLMClient
from core.prompts import COT_EXPLAINER_SYSTEM, COT_EXPLAINER_USER
from explainers.base import BaseExplainer, ExplainerResult


@dataclass
class ReasoningStep:
    step:       int
    action:     str
    reasoning:  str
    assumption: Optional[str]  # None if no assumption made

    def __str__(self) -> str:
        lines = [f"Step {self.step}: {self.action}", f"  {self.reasoning}"]
        if self.assumption:
            lines.append(f"  [Assumption] {self.assumption}")
        return "\n".join(lines)


@dataclass
class ChainOfThoughtExplanation(ExplainerResult):
    question_restatement: str                = ""
    steps:                List[ReasoningStep] = field(default_factory=list)
    conclusion:           str                = ""
    confidence:           str                = "medium"

    def summary(self) -> str:
        assumptions = sum(1 for s in self.steps if s.assumption)
        return (
            f"[CoTExplainer] steps={len(self.steps)}  "
            f"assumptions={assumptions}  "
            f"confidence={self.confidence}"
        )

    def has_assumptions(self) -> bool:
        return any(s.assumption for s in self.steps)

    def assumptions(self) -> List[str]:
        return [s.assumption for s in self.steps if s.assumption]

    def render(self) -> str:
        """Pretty-print the full chain of thought."""
        lines = [
            f"Question: {self.question_restatement}",
            "",
        ]
        for step in self.steps:
            lines.append(str(step))
        lines += ["", f"Conclusion: {self.conclusion}",
                  f"Confidence: {self.confidence}"]
        return "\n".join(lines)


class ChainOfThoughtExplainer(BaseExplainer):
    """
    Reconstructs step-by-step reasoning behind a question–answer pair.

    Parameters
    ----------
    client : shared LLMClient
    """

    def explain(
        self,
        question: str,
        answer: str,
    ) -> ChainOfThoughtExplanation:
        """
        Parameters
        ----------
        question : the original question posed to the model
        answer   : the model's final answer
        """
        user_msg = COT_EXPLAINER_USER.format(question=question, answer=answer)
        data = self.client.call_json(user_msg, system_prompt=COT_EXPLAINER_SYSTEM)

        steps = [
            ReasoningStep(
                step=s.get("step", i + 1),
                action=s.get("action", ""),
                reasoning=s.get("reasoning", ""),
                assumption=s.get("assumption") or None,
            )
            for i, s in enumerate(data.get("steps", []))
        ]

        return ChainOfThoughtExplanation(
            explainer_type="ChainOfThoughtExplainer",
            input_hash=self._short_hash(question + answer),
            raw_response=data,
            question_restatement=data.get("question_restatement", ""),
            steps=steps,
            conclusion=data.get("conclusion", ""),
            confidence=data.get("confidence", "medium"),
        )


# ------------------------------------------------------------------
# Smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    question = (
        "A train travels from City A to City B at 60 mph. "
        "The return journey is at 40 mph. What is the average speed for the round trip?"
    )
    answer = "48 mph"

    exp = ChainOfThoughtExplainer()
    result = exp.explain(question, answer)
    print(result.summary())
    print()
    print(result.render())
    if result.has_assumptions():
        print(f"\nAssumptions made: {result.assumptions()}")
    print(f"\n{exp.client.report()}")
