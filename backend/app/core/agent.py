"""
AIAgent — the core agentic loop.

Design (mirrors Claude Code's architecture):
- One AIAgent instance per application (singleton via FastAPI dependency)
- Session state (history + plan mode) stored in ContextManager (disk)
- Each call to process_message() runs the full agentic loop:
    1. Build messages from session history
    2. Call model → get response
    3. If tool_use: execute tools, append results, loop
    4. If end_turn: return final text
    5. Detect special tool results (PLAN_APPROVAL_REQUIRED, QUESTION_FOR_USER)

Plan Mode lifecycle:
  user message
      │
      ▼
  model calls EnterPlanMode
      │ mode = PLAN
      ▼
  model explores (Read/Grep/Glob) → loop
      │
  model calls ExitPlanMode(plan=...)
      │ mode = AWAITING_APPROVAL
      │ returns AgentResult(status=plan_approval_required)
      ▼
  user approves / rejects (via /chat/plan-decision API)
      │
  approved → new user message "Plan approved, implement it"
  rejected → new user message "Plan rejected: {reason}. Revise."
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Optional

from app.core.context import ContextManager
from app.core.plan_executor import PlanExecution
from app.core.plan_mode import (
    PlanModeContext,
    PlanModeState,
    build_system_prompt,
    get_blocked_message,
    is_tool_allowed,
)
from app.models.adapters import (
    AgentResponse,
    get_adapter,
    provider_for_model,
)
from app.tools.builtin_tools import (
    ALL_BUILTIN_TOOLS,
    ToolContext,
    ToolDef,
    get_anthropic_tool_defs,
    get_tool_by_name,
)

# Max tool-call rounds per user turn before we force stop
MAX_TOOL_ROUNDS = 20


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class AgentResult:
    """Everything the API layer needs to respond to the client."""
    session_id: str
    status: str          # "done" | "plan_approval_required" | "question_for_user"
    text: str            # final assistant text (may be empty for plan/question)
    plan: Optional[str] = None      # set when status == "plan_approval_required"
    question: Optional[str] = None  # set when status == "question_for_user"
    progress: Optional[str] = None  # step execution summary (from PlanExecutor)
    input_tokens: int = 0
    output_tokens: int = 0


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class AIAgent:
    """
    Stateless-across-requests AI agent.

    State lives in ContextManager (session history + plan mode context).
    """

    def __init__(
        self,
        context_manager: Optional[ContextManager] = None,
        default_model: str = "claude-sonnet-4-6",
        default_provider: str = "anthropic",
        working_dir: str = ".",
        extra_tools: Optional[list[ToolDef]] = None,
    ) -> None:
        self._ctx = context_manager or ContextManager()
        self._default_model = default_model
        self._default_provider = default_provider
        self._working_dir = os.path.realpath(working_dir)
        self._tools: list[ToolDef] = list(ALL_BUILTIN_TOOLS) + (extra_tools or [])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def process_message(
        self,
        message: str,
        session_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> AgentResult:
        """
        Process a user message and return the agent's result.
        """
        sid = session_id or str(uuid.uuid4())
        model = model or self._default_model

        history = self._ctx.get_session_history(sid)
        plan_ctx = self._ctx.get_plan_mode_context(sid)

        history.append({"role": "user", "content": message})

        result = await self._agentic_loop(sid, history, plan_ctx, model)

        self._ctx.save_session_history(sid, history)
        self._ctx.save_plan_mode_context(sid, plan_ctx)

        return result

    async def plan_decision(
        self,
        session_id: str,
        approved: bool,
        feedback: str = "",
        model: Optional[str] = None,
    ) -> AgentResult:
        """
        Handle the user's plan approval/rejection.
        """
        model = model or self._default_model
        history = self._ctx.get_session_history(session_id)
        plan_ctx = self._ctx.get_plan_mode_context(session_id)

        if approved:
            plan_ctx.mode = PlanModeState.DEFAULT
            # 从计划内容提取步骤，创建执行追踪器（Trae PlanExecutor 融合）
            if plan_ctx.plan_content:
                execution = self._create_execution_from_plan(plan_ctx.plan_content)
                plan_ctx.execution = execution.to_dict()
            plan_ctx.plan_content = None
            inject = (
                "Plan approved by user. "
                "Now implement it exactly as described. "
                "Start with the first step and report progress after each step."
            )
        else:
            plan_ctx.mode = PlanModeState.PLAN
            plan_ctx.execution = None
            reason = feedback or "No reason given."
            inject = (
                f"Plan rejected. Reason: {reason}\n\n"
                "Please revise your plan. Re-explore if needed, then call ExitPlanMode again."
            )

        history.append({"role": "user", "content": inject})
        result = await self._agentic_loop(session_id, history, plan_ctx, model)

        self._ctx.save_session_history(session_id, history)
        self._ctx.save_plan_mode_context(session_id, plan_ctx)

        # 附加执行进度摘要（如果有追踪器）
        if approved and plan_ctx.execution:
            executor = PlanExecution.from_dict(plan_ctx.execution)
            result.progress = executor.summary()

        return result

    def get_session_mode(self, session_id: str) -> str:
        """Return the current plan mode for a session."""
        ctx = self._ctx.get_plan_mode_context(session_id)
        return ctx.mode.value

    # ------------------------------------------------------------------
    # Internal: agentic loop
    # ------------------------------------------------------------------

    async def _agentic_loop(
        self,
        session_id: str,
        history: list[dict],
        plan_ctx: PlanModeContext,
        model: str,
    ) -> AgentResult:
        """
        Core loop: call model → execute tools → repeat until done.
        """
        provider = provider_for_model(model)
        adapter = get_adapter(provider)
        tool_defs = get_anthropic_tool_defs(self._tools)
        system_prompt = build_system_prompt(plan_ctx.mode)

        total_in = 0
        total_out = 0

        for _round in range(MAX_TOOL_ROUNDS):
            response: AgentResponse = await adapter.generate_response(
                messages=history,
                tools=tool_defs,
                model=model,
                system=system_prompt,
            )
            total_in += response.input_tokens
            total_out += response.output_tokens

            assistant_content = self._build_assistant_content(response)
            history.append({"role": "assistant", "content": assistant_content})

            if not response.tool_calls or response.stop_reason == "end_turn":
                return AgentResult(
                    session_id=session_id,
                    status="done",
                    text=response.text,
                    input_tokens=total_in,
                    output_tokens=total_out,
                )

            # Execute all tool calls in this round
            tool_result_blocks: list[dict] = []
            interrupt: Optional[AgentResult] = None

            for tc in response.tool_calls:
                result_text, interrupt = await self._execute_tool_call(
                    tc.id, tc.name, tc.arguments, session_id, plan_ctx
                )
                tool_result_blocks.append({
                    "type": "tool_result",
                    "tool_use_id": tc.id,
                    "content": result_text,
                })
                if interrupt is not None:
                    history.append({"role": "user", "content": tool_result_blocks})
                    interrupt.input_tokens = total_in
                    interrupt.output_tokens = total_out
                    interrupt.session_id = session_id
                    return interrupt

            history.append({"role": "user", "content": tool_result_blocks})
            system_prompt = build_system_prompt(plan_ctx.mode)

        return AgentResult(
            session_id=session_id,
            status="done",
            text="[Agent stopped: maximum tool rounds reached]",
            input_tokens=total_in,
            output_tokens=total_out,
        )

    # ------------------------------------------------------------------
    # Internal: tool execution
    # ------------------------------------------------------------------

    async def _execute_tool_call(
        self,
        tool_id: str,
        tool_name: str,
        arguments: dict,
        session_id: str,
        plan_ctx: PlanModeContext,
    ) -> tuple[str, Optional[AgentResult]]:
        """
        Execute one tool call. Returns (result_text, interrupt_or_None).
        """
        if not is_tool_allowed(tool_name, plan_ctx.mode):
            return get_blocked_message(tool_name, plan_ctx.mode), None

        tool_def = get_tool_by_name(tool_name, self._tools)
        if tool_def is None:
            return f"Error: Unknown tool '{tool_name}'", None

        def _save_plan_ctx(new_ctx: PlanModeContext) -> None:
            plan_ctx.mode = new_ctx.mode
            plan_ctx.plan_content = new_ctx.plan_content
            plan_ctx.question_for_user = new_ctx.question_for_user

        tool_ctx = ToolContext(
            session_id=session_id,
            working_dir=self._working_dir,
            plan_mode_context=plan_ctx,
            set_plan_mode_context=_save_plan_ctx,
        )

        try:
            raw_result: str = await tool_def.handler(arguments, tool_ctx)
        except Exception as e:
            return f"Error executing {tool_name}: {e}", None

        if raw_result.startswith("__PLAN_APPROVAL_REQUIRED__\n"):
            plan_text = raw_result[len("__PLAN_APPROVAL_REQUIRED__\n"):]
            return (
                f"Plan submitted:\n{plan_text}",
                AgentResult(
                    session_id=session_id,
                    status="plan_approval_required",
                    text="",
                    plan=plan_text,
                ),
            )

        if raw_result.startswith("__QUESTION_FOR_USER__\n"):
            question_text = raw_result[len("__QUESTION_FOR_USER__\n"):]
            return (
                f"Question: {question_text}",
                AgentResult(
                    session_id=session_id,
                    status="question_for_user",
                    text="",
                    question=question_text,
                ),
            )

        return raw_result, None

    # ------------------------------------------------------------------
    # Internal: message builders
    # ------------------------------------------------------------------

    @staticmethod
    def _create_execution_from_plan(plan_content: str) -> PlanExecution:
        """
        从计划 Markdown 文本提取步骤，创建 PlanExecution 追踪器。
        识别 "1. " "2. " 或 "- " 开头的行作为步骤。
        """
        import re
        steps: list[str] = []
        for line in plan_content.splitlines():
            line = line.strip()
            # 编号列表：1. / 1) / **1.**
            m = re.match(r"^(?:\*{0,2})\d+[.)]\s*\*{0,2}\s*(.+)", line)
            if m:
                steps.append(m.group(1).strip(" *"))
                continue
            # 无序列表（仅采用有意义长度的条目）
            m2 = re.match(r"^[-*]\s+(.{10,})", line)
            if m2 and not line.startswith("|"):
                steps.append(m2.group(1).strip())

        goal = plan_content.splitlines()[0].lstrip("#").strip() if plan_content else "实现计划"
        return PlanExecution.from_plan_steps(goal, steps[:20])  # 最多 20 步

    @staticmethod
    def _build_assistant_content(response: AgentResponse) -> list[dict] | str:
        """
        Build assistant content. When tool_use blocks are present, the full
        list must be stored (Anthropic requires the tool_use blocks in history).
        """
        if not response.tool_calls:
            return response.text

        blocks: list[dict] = []
        if response.text:
            blocks.append({"type": "text", "text": response.text})
        for tc in response.tool_calls:
            blocks.append({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.arguments,
            })
        return blocks
