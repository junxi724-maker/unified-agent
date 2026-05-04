"""
Model adapters for the unified agent system.

Each adapter normalises a provider's API into a single contract:
  generate_response(messages, tools, model, system) -> AgentResponse

Key design decisions (learned from reading Claude Code source):
- One adapter call = one model round-trip (no agentic loop inside the adapter)
- The agentic loop lives in agent.py
- Tool results are always sent as proper content blocks, not faked strings
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Shared data structures
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class AgentResponse:
    """Normalised response from any provider."""
    text: str                          # final text (may be empty when tool_calls present)
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"      # "end_turn" | "tool_use" | "max_tokens"
    input_tokens: int = 0
    output_tokens: int = 0


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class ModelAdapter(ABC):

    @abstractmethod
    async def generate_response(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        system: str = "",
    ) -> AgentResponse:
        """One round-trip to the model. No agentic loop here."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """Static list of known model ids."""


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

class AnthropicAdapter(ModelAdapter):
    """
    Correct implementation of the Anthropic Messages API.

    The original code had several critical bugs:
    1. response.tool_calls does NOT exist — tool use comes as blocks in response.content
    2. Tool results must be sent as user-role messages with type "tool_result"
    3. response.content is a list, not a single text value
    """

    KNOWN_MODELS = [
        "claude-opus-4-7",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
    ]

    def __init__(self) -> None:
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY is not set")
        from anthropic import Anthropic
        base_url = os.getenv("ANTHROPIC_BASE_URL")
        if base_url:
            self._client = Anthropic(api_key=api_key, base_url=base_url)
        else:
            self._client = Anthropic(api_key=api_key)

    async def generate_response(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        system: str = "",
    ) -> AgentResponse:
        """
        Single call to the Anthropic Messages API.

        messages format expected:
          {"role": "user", "content": "text"} or
          {"role": "user", "content": [{"type": "tool_result", ...}]} or
          {"role": "assistant", "content": [{"type": "text", ...}, {"type": "tool_use", ...}]}

        tools format expected (Anthropic native):
          {"name": str, "description": str, "input_schema": {"type": "object", ...}}
        """
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": 8096,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        response = self._client.messages.create(**kwargs)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=dict(block.input),
                ))

        stop_reason = response.stop_reason or "end_turn"

        return AgentResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def list_models(self) -> list[str]:
        return self.KNOWN_MODELS


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

class OpenAIAdapter(ModelAdapter):

    KNOWN_MODELS = ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"]

    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is not set")
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key)

    async def generate_response(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        system: str = "",
    ) -> AgentResponse:
        all_messages = messages
        if system:
            all_messages = [{"role": "system", "content": system}] + messages

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tools
        ] if tools else []

        resp = self._client.chat.completions.create(
            model=model,
            messages=all_messages,
            tools=openai_tools or None,
            max_tokens=4096,
        )
        choice = resp.choices[0]
        msg = choice.message

        tool_calls: list[ToolCall] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments),
                ))

        stop_reason = "tool_use" if tool_calls else "end_turn"

        return AgentResponse(
            text=msg.content or "",
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
        )

    def list_models(self) -> list[str]:
        return self.KNOWN_MODELS


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

_ADAPTER_CLASSES: dict[str, type[ModelAdapter]] = {
    "anthropic": AnthropicAdapter,
    "openai": OpenAIAdapter,
}

_MODEL_TO_PROVIDER: dict[str, str] = {
    **{m: "anthropic" for m in AnthropicAdapter.KNOWN_MODELS},
    **{m: "openai" for m in OpenAIAdapter.KNOWN_MODELS},
}


def get_adapter(provider: str) -> ModelAdapter:
    cls = _ADAPTER_CLASSES.get(provider)
    if cls is None:
        raise ValueError(f"Unknown provider: {provider!r}")
    return cls()


def provider_for_model(model: str) -> str:
    if model in _MODEL_TO_PROVIDER:
        return _MODEL_TO_PROVIDER[model]
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith("gpt"):
        return "openai"
    raise ValueError(f"Cannot infer provider for model: {model!r}")


# Keep backward-compatible alias used by old ModelManager
def get_adapter_for_provider(provider: str):
    try:
        return get_adapter(provider)
    except (ValueError, EnvironmentError):
        return None
