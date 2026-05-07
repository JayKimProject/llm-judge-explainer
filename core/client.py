"""
LLM Judge/Explainer — Anthropic API Client

Thin wrapper around the Anthropic SDK that provides:
  • Prompt caching on large system prompts (saves cost on repeated calls)
  • Structured JSON response parsing
  • Token usage tracking per session
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import anthropic

DEFAULT_MODEL  = "claude-haiku-4-5-20251001"
STRONG_MODEL   = "claude-sonnet-4-6"

MIN_CACHE_CHARS = 1024   # only cache system prompts above this length


@dataclass
class Usage:
    input_tokens:         int = 0
    output_tokens:        int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens:    int = 0
    calls:                int = 0

    def add(self, response_usage) -> None:
        self.input_tokens          += getattr(response_usage, "input_tokens", 0)
        self.output_tokens         += getattr(response_usage, "output_tokens", 0)
        self.cache_creation_tokens += getattr(response_usage, "cache_creation_input_tokens", 0)
        self.cache_read_tokens     += getattr(response_usage, "cache_read_input_tokens", 0)
        self.calls                 += 1

    def __str__(self) -> str:
        return (
            f"calls={self.calls}  "
            f"in={self.input_tokens}  out={self.output_tokens}  "
            f"cache_create={self.cache_creation_tokens}  "
            f"cache_read={self.cache_read_tokens}"
        )


class LLMClient:
    """
    Stateful client for a single session.
    Tracks cumulative token usage across all calls.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
    ):
        self.model      = model
        self.max_tokens = max_tokens
        self.usage      = Usage()
        self._client    = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

    # ------------------------------------------------------------------
    # Core call
    # ------------------------------------------------------------------

    def call(
        self,
        user_message: str,
        system_prompt: str = "",
        temperature: float = 0.0,
    ) -> str:
        """
        Send a single-turn message and return the text response.
        System prompts ≥ MIN_CACHE_CHARS are automatically cache-controlled.
        """
        messages = [{"role": "user", "content": user_message}]
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=temperature,
            messages=messages,
        )

        if system_prompt:
            if len(system_prompt) >= MIN_CACHE_CHARS:
                kwargs["system"] = [
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                kwargs["system"] = system_prompt

        response = self._client.messages.create(**kwargs)
        self.usage.add(response.usage)
        return response.content[0].text

    # ------------------------------------------------------------------
    # JSON helper
    # ------------------------------------------------------------------

    def call_json(
        self,
        user_message: str,
        system_prompt: str = "",
        temperature: float = 0.0,
    ) -> dict:
        """
        Like call(), but extracts and parses the first JSON object in the response.
        Raises ValueError if no valid JSON is found.
        """
        raw = self.call(user_message, system_prompt, temperature)
        # find first {...} block (handles markdown code fences)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object found in response:\n{raw}")
        try:
            return json.loads(match.group())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in response: {exc}\n{raw}") from exc

    # ------------------------------------------------------------------
    # Usage report
    # ------------------------------------------------------------------

    def report(self) -> str:
        return f"[{self.model}] {self.usage}"
