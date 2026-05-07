"""
LLM Judge/Explainer — Pairwise Judge

Compares two responses (A vs B) to the same task across four dimensions:
accuracy, clarity, completeness, helpfulness.

Includes positional-bias mitigation: each pair is judged in both
A→B and B→A order; the final verdict is the majority decision.

Use case: model comparison, A/B testing, RLHF preference labelling.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.client import LLMClient
from core.prompts import PAIRWISE_JUDGE_SYSTEM, PAIRWISE_JUDGE_USER
from judges.base import BaseJudge, JudgeResult


@dataclass
class DimensionVerdict:
    dimension: str
    winner:    str          # "A" | "B" | "tie"
    note:      str


@dataclass
class PairwiseResult(JudgeResult):
    winner:              str                   = "tie"
    score_a:             int                   = 5
    score_b:             int                   = 5
    dimension_breakdown: List[DimensionVerdict] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"[PairwiseJudge] winner={self.winner}  "
            f"A={self.score_a}/10  B={self.score_b}/10"
        )


class PairwiseJudge(BaseJudge):
    """
    Compares two model responses to the same task.

    Parameters
    ----------
    client         : shared LLMClient
    debias         : if True, run the comparison twice (A→B and B→A)
                     and take the majority verdict to reduce position bias
    """

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        debias: bool = True,
        **kwargs,
    ):
        super().__init__(client, **kwargs)
        self.debias = debias

    def _single_call(
        self, task: str, response_a: str, response_b: str
    ) -> dict:
        user_msg = PAIRWISE_JUDGE_USER.format(
            task=task, response_a=response_a, response_b=response_b
        )
        return self.client.call_json(user_msg, system_prompt=PAIRWISE_JUDGE_SYSTEM)

    def judge(
        self,
        task: str,
        response_a: str,
        response_b: str,
    ) -> PairwiseResult:
        """
        Compare response_a vs response_b on the given task.

        With debias=True the pair is evaluated in both orders; if they
        disagree the result is "tie".
        """
        data1 = self._single_call(task, response_a, response_b)
        winner1 = data1.get("winner", "tie")

        if self.debias:
            # Swap order; remap winner labels so A/B still refer to originals
            data2   = self._single_call(task, response_b, response_a)
            winner2_raw = data2.get("winner", "tie")
            # Invert: if judge says "A" in swapped order, original A was "B"
            flip = {"A": "B", "B": "A", "tie": "tie"}
            winner2 = flip[winner2_raw]

            if winner1 == winner2:
                final_winner = winner1
            else:
                final_winner = "tie"   # disagreement → conservative tie
        else:
            final_winner = winner1
            data2 = data1

        scores = data1.get("scores", {})
        breakdown_raw = data1.get("dimension_breakdown", {})
        breakdown = [
            DimensionVerdict(
                dimension=dim,
                winner=info.get("winner", "tie"),
                note=info.get("note", ""),
            )
            for dim, info in breakdown_raw.items()
        ]

        return PairwiseResult(
            judge_type="PairwiseJudge",
            input_hash=self._short_hash(task + response_a + response_b),
            raw_response=data1,
            reasoning=data1.get("reasoning", ""),
            winner=final_winner,
            score_a=int(scores.get("A", 5)),
            score_b=int(scores.get("B", 5)),
            dimension_breakdown=breakdown,
        )

    def tournament(
        self,
        task: str,
        responses: List[str],
    ) -> List[Tuple[str, int]]:
        """
        Round-robin tournament among N responses.

        Returns responses sorted by win count (descending),
        labelled "Response 0", "Response 1", …
        """
        n = len(responses)
        wins: Dict[int, int] = {i: 0 for i in range(n)}

        for i in range(n):
            for j in range(i + 1, n):
                result = self.judge(task, responses[i], responses[j])
                if result.winner == "A":
                    wins[i] += 1
                elif result.winner == "B":
                    wins[j] += 1

        ranking = sorted(wins.items(), key=lambda x: -x[1])
        return [(f"Response {idx}", w) for idx, w in ranking]


# ------------------------------------------------------------------
# Smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    task = "What is the difference between supervised and unsupervised learning?"
    response_a = (
        "Supervised learning trains a model on labelled data — each example "
        "has a known output — and the model learns to map inputs to outputs. "
        "Unsupervised learning works with unlabelled data, finding hidden "
        "structure such as clusters or compressed representations."
    )
    response_b = "Supervised uses labels. Unsupervised doesn't."

    judge = PairwiseJudge(debias=True)
    result = judge.judge(task, response_a, response_b)
    print(result.summary())
    print(f"  Reasoning: {result.reasoning[:200]}…")
    for d in result.dimension_breakdown:
        print(f"  [{d.dimension:15s}] winner={d.winner}  {d.note[:60]}")
    print(f"\n{judge.client.report()}")
