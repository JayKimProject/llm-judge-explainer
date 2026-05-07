"""
LLM Judge/Explainer — Abstract Explainer Base
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from core.client import LLMClient


@dataclass
class ExplainerResult:
    explainer_type:  str
    input_hash:      str
    raw_response:    dict = field(repr=False)
    metadata:        dict = field(default_factory=dict)

    def summary(self) -> str:
        return f"[{self.explainer_type}]"


class BaseExplainer(ABC):
    def __init__(self, client: Optional[LLMClient] = None, **kwargs):
        self.client = client or LLMClient(**kwargs)

    @abstractmethod
    def explain(self, **kwargs) -> ExplainerResult:
        ...

    @staticmethod
    def _short_hash(text: str, length: int = 8) -> str:
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()[:length]
