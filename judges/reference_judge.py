"""
LLM Judge/Explainer — Reference Judge

Compares a model response to a gold-standard reference answer.
Measures:
  • Coverage score  — fraction of reference facts present in the response
  • Accuracy score  — 1 minus hallucination rate
  • Overall score   — harmonic mean of the two above (like F1)

Use case: RAG answer grading, exam marking, factual QA evaluation.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from core.client import LLMClient
from core.prompts import REFERENCE_JUDGE_SYSTEM, REFERENCE_JUDGE_USER
from judges.base import BaseJudge, JudgeResult


@dataclass
class ReferenceResult(JudgeResult):
    coverage_score:  float      = 0.0
    accuracy_score:  float      = 0.0
    overall_score:   float      = 0.0
    covered_points:  List[str]  = field(default_factory=list)
    missed_points:   List[str]  = field(default_factory=list)
    hallucinations:  List[str]  = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"[ReferenceJudge] overall={self.overall_score:.2f}  "
            f"coverage={self.coverage_score:.2f}  "
            f"accuracy={self.accuracy_score:.2f}  "
            f"hallucinations={len(self.hallucinations)}"
        )

    def passed(self, threshold: float = 0.7) -> bool:
        return self.overall_score >= threshold


class ReferenceJudge(BaseJudge):
    """
    Grades a model response by comparison to a gold-standard answer.

    Parameters
    ----------
    client    : shared LLMClient
    threshold : minimum overall_score to consider a response passing
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        threshold: float = 0.7,
        **kwargs,
    ):
        super().__init__(client, **kwargs)
        self.threshold = threshold

    def judge(
        self,
        task: str,
        reference: str,
        response: str,
    ) -> ReferenceResult:
        """
        Parameters
        ----------
        task      : the question / instruction
        reference : the gold-standard correct answer
        response  : the model output to evaluate
        """
        user_msg = REFERENCE_JUDGE_USER.format(
            task=task, reference=reference, response=response
        )
        data = self.client.call_json(user_msg, system_prompt=REFERENCE_JUDGE_SYSTEM)

        return ReferenceResult(
            judge_type="ReferenceJudge",
            input_hash=self._short_hash(task + reference + response),
            raw_response=data,
            reasoning=data.get("reasoning", ""),
            coverage_score=float(data.get("coverage_score", 0.0)),
            accuracy_score=float(data.get("accuracy_score", 0.0)),
            overall_score=float(data.get("overall_score", 0.0)),
            covered_points=data.get("covered_points", []),
            missed_points=data.get("missed_points", []),
            hallucinations=data.get("hallucinations", []),
        )

    def grade_batch(
        self,
        task: str,
        reference: str,
        responses: List[str],
    ) -> List[ReferenceResult]:
        return [self.judge(task, reference, r) for r in responses]


# ------------------------------------------------------------------
# Smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    task = "What causes the seasons on Earth?"
    reference = (
        "Earth's seasons are caused by the axial tilt of approximately 23.5 degrees. "
        "As Earth orbits the Sun, this tilt means that different hemispheres receive "
        "more direct sunlight at different times of year. The hemisphere tilted toward "
        "the Sun experiences summer (more direct sunlight, longer days), while the "
        "opposite hemisphere experiences winter. The distance from the Sun is not "
        "the primary cause — Earth is actually closest to the Sun in January."
    )
    good_response = (
        "Seasons occur because Earth's axis is tilted at about 23.5°. This causes "
        "each hemisphere to alternately tilt toward and away from the Sun as Earth "
        "orbits, changing the angle and duration of sunlight. Summer happens when "
        "your hemisphere tilts toward the Sun; winter when it tilts away. "
        "Notably, seasons are not caused by Earth's distance from the Sun."
    )
    bad_response = (
        "The seasons are caused by Earth moving closer and farther from the Sun "
        "during its elliptical orbit. When we are closest to the Sun it is summer, "
        "and when we are farthest away it is winter."
    )

    judge = ReferenceJudge(threshold=0.7)
    for label, resp in [("Good", good_response), ("Bad", bad_response)]:
        result = judge.judge(task, reference, resp)
        print(f"\n{label} response:")
        print(f"  {result.summary()}")
        print(f"  Covered : {result.covered_points}")
        print(f"  Missed  : {result.missed_points}")
        print(f"  Halluc. : {result.hallucinations}")

    print(f"\n{judge.client.report()}")
