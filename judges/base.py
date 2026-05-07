"""
LLM Judge/Explainer — Abstract Judge Base

All judge classes inherit from BaseJudge and store their results
as typed dataclasses so downstream code never parses raw strings.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from core.client import LLMClient


@dataclass
class JudgeResult:
    """Common fields returned by every judge."""
    judge_type:  str
    input_hash:  str                    # short hash for deduplication
    raw_response: dict = field(repr=False)
    reasoning:   str  = ""
    metadata:    dict = field(default_factory=dict)

    def summary(self) -> str:
        """One-line human-readable summary — overridden by subclasses."""
        return f"[{self.judge_type}] reasoning={self.reasoning[:80]}..."


class BaseJudge(ABC):
    """
    Interface contract for all judge types.

    Subclasses must implement `judge()` and return a JudgeResult subclass.
    The client is injected so multiple judges can share one session's
    token-usage counter.
    """

    def __init__(self, client: Optional[LLMClient] = None, **kwargs):
        self.client = client or LLMClient(**kwargs)

    @abstractmethod
    def judge(self, **kwargs) -> JudgeResult:
        ...

    @staticmethod
    def _short_hash(text: str, length: int = 8) -> str:
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()[:length]
