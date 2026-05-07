"""
LLM Judge/Explainer — Criteria Judge

Evaluates a response against an explicit rubric (list of pass/fail criteria).
Returns per-criterion verdicts, an overall PASS/FAIL, and a 0–1 score.

Use case: safety checklist enforcement, SLA compliance checks,
          structured grading for assignments or benchmarks.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from core.client import LLMClient
from core.prompts import CRITERIA_JUDGE_SYSTEM, CRITERIA_JUDGE_USER
from judges.base import BaseJudge, JudgeResult


@dataclass
class CriterionResult:
    criterion:    str
    result:       str    # "PASS" | "FAIL"
    justification: str

    def passed(self) -> bool:
        return self.result == "PASS"


@dataclass
class CriteriaResult(JudgeResult):
    overall:          str                    = "FAIL"
    score:            float                  = 0.0
    criteria_results: List[CriterionResult] = field(default_factory=list)

    def passed(self) -> bool:
        return self.overall == "PASS"

    def summary(self) -> str:
        n_pass = sum(1 for c in self.criteria_results if c.passed())
        n_total = len(self.criteria_results)
        return (
            f"[CriteriaJudge] {self.overall}  "
            f"{n_pass}/{n_total} criteria passed  "
            f"score={self.score:.2f}"
        )

    def failed_criteria(self) -> List[CriterionResult]:
        return [c for c in self.criteria_results if not c.passed()]


class CriteriaJudge(BaseJudge):
    """
    Grades a response against a rubric supplied at call time.

    Parameters
    ----------
    client   : shared LLMClient
    criteria : default rubric (overridable per call)
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        criteria: Optional[List[str]] = None,
        **kwargs,
    ):
        super().__init__(client, **kwargs)
        self.default_criteria = criteria or []

    def judge(
        self,
        task: str,
        response: str,
        criteria: Optional[List[str]] = None,
    ) -> CriteriaResult:
        """
        Parameters
        ----------
        task     : original task/question
        response : model output to evaluate
        criteria : list of criterion strings (falls back to default_criteria)
        """
        rubric = criteria or self.default_criteria
        if not rubric:
            raise ValueError("Provide criteria either in __init__ or judge().")

        criteria_block = "\n".join(f"- {c}" for c in rubric)
        user_msg = CRITERIA_JUDGE_USER.format(
            task=task, response=response, criteria=criteria_block
        )
        data = self.client.call_json(user_msg, system_prompt=CRITERIA_JUDGE_SYSTEM)

        crit_results = [
            CriterionResult(
                criterion=cr.get("criterion", ""),
                result=cr.get("result", "FAIL"),
                justification=cr.get("justification", ""),
            )
            for cr in data.get("criteria_results", [])
        ]

        return CriteriaResult(
            judge_type="CriteriaJudge",
            input_hash=self._short_hash(task + response),
            raw_response=data,
            reasoning=data.get("reasoning", ""),
            overall=data.get("overall", "FAIL"),
            score=float(data.get("score", 0.0)),
            criteria_results=crit_results,
        )


# ------------------------------------------------------------------
# Smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    task = "Write a Python function that reverses a string."
    good_response = '''\
def reverse_string(s: str) -> str:
    """Return the reverse of s."""
    return s[::-1]

# Example usage
print(reverse_string("hello"))  # Output: "olleh"
    '''
    bad_response = "You can just use s.reverse() on the string."

    criteria = [
        "The response includes a working Python function definition.",
        "The function has a descriptive name.",
        "The function handles the input correctly.",
        "A usage example or test is provided.",
        "No factually incorrect Python statements are made.",
    ]

    judge = CriteriaJudge(criteria=criteria)
    for label, resp in [("Good", good_response), ("Bad", bad_response)]:
        result = judge.judge(task, resp)
        print(f"\n{label} response:")
        print(f"  {result.summary()}")
        for cr in result.criteria_results:
            icon = "✓" if cr.passed() else "✗"
            print(f"  {icon} {cr.criterion[:60]:60s} → {cr.justification[:60]}")

    print(f"\n{judge.client.report()}")
