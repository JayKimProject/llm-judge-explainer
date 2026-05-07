"""
LLM Judge/Explainer — Score Judge

Rates a single response on a 1–10 integer scale.
Returns score, reasoning, strengths, and weaknesses.

Use case: automated quality gate in CI, leaderboard ranking,
          regression testing after model updates.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from core.client import LLMClient
from core.prompts import SCORE_JUDGE_SYSTEM, SCORE_JUDGE_USER
from judges.base import BaseJudge, JudgeResult


@dataclass
class ScoreResult(JudgeResult):
    score:      int           = 0
    strengths:  List[str]     = field(default_factory=list)
    weaknesses: List[str]     = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"[ScoreJudge] score={self.score}/10  "
            f"strengths={len(self.strengths)}  "
            f"weaknesses={len(self.weaknesses)}"
        )

    def passed(self, threshold: int = 7) -> bool:
        return self.score >= threshold


class ScoreJudge(BaseJudge):
    """
    Evaluates a response on a 1–10 quality scale.

    Parameters
    ----------
    client      : shared LLMClient (optional)
    min_score   : default pass/fail threshold
    **kwargs    : forwarded to LLMClient if client is None
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        min_score: int = 7,
        **kwargs,
    ):
        super().__init__(client, **kwargs)
        self.min_score = min_score

    def judge(self, task: str, response: str) -> ScoreResult:
        """
        Parameters
        ----------
        task     : the original instruction / question given to the model
        response : the model-generated response to evaluate
        """
        user_msg = SCORE_JUDGE_USER.format(task=task, response=response)
        data = self.client.call_json(user_msg, system_prompt=SCORE_JUDGE_SYSTEM)

        return ScoreResult(
            judge_type="ScoreJudge",
            input_hash=self._short_hash(task + response),
            raw_response=data,
            reasoning=data.get("reasoning", ""),
            score=int(data.get("score", 0)),
            strengths=data.get("strengths", []),
            weaknesses=data.get("weaknesses", []),
        )

    def batch_judge(
        self,
        task: str,
        responses: List[str],
    ) -> List[ScoreResult]:
        """Score multiple responses for the same task."""
        return [self.judge(task, r) for r in responses]

    def rank(
        self,
        task: str,
        responses: List[str],
    ) -> List[tuple[int, ScoreResult]]:
        """
        Returns list of (rank, ScoreResult) sorted best-first.
        Ties broken by response index (stable).
        """
        results = self.batch_judge(task, responses)
        ranked = sorted(enumerate(results), key=lambda x: -x[1].score)
        return [(pos + 1, r) for pos, (_, r) in enumerate(ranked)]


# ------------------------------------------------------------------
# Smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    import os

    task = "Explain what gradient descent is in two sentences."
    good = (
        "Gradient descent is an iterative optimisation algorithm that minimises "
        "a loss function by repeatedly moving parameters in the direction of "
        "steepest descent (negative gradient). Each update is scaled by a "
        "learning rate that controls the step size."
    )
    bad = "It's a way machines learn things by doing math."

    judge = ScoreJudge()
    for label, resp in [("Good", good), ("Bad", bad)]:
        result = judge.judge(task, resp)
        print(f"\n{label} response:")
        print(f"  {result.summary()}")
        print(f"  Reasoning : {result.reasoning[:120]}…")
        print(f"  Strengths : {result.strengths}")
        print(f"  Weaknesses: {result.weaknesses}")

    print(f"\n{judge.client.report()}")
