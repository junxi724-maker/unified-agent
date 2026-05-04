"""
Tests for AIAgent — agentic loop, tool execution, plan mode integration.

Uses a mock adapter so no real API calls are made.

Run with: pytest tests/test_agent.py -v
"""

import os
import tempfile
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.agent import AIAgent, AgentResult
from app.core.context import ContextManager
from app.core.plan_mode import PlanModeContext, PlanModeState
from app.models.adapters import AgentResponse, ToolCall
from app.tools.builtin_tools import ToolDef


# ---------------------------------------------------------------------------
# Helpers / Fixtures
# ---------------------------------------------------------------------------

def make_response(
    text: str = "",
    tool_calls: list[ToolCall] | None = None,
    stop_reason: str = "end_turn",
) -> AgentResponse:
    return AgentResponse(
        text=text,
        tool_calls=tool_calls or [],
        stop_reason=stop_reason,
        input_tokens=10,
        output_tokens=20,
    )


@pytest.fixture
def tmp_data_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def ctx_manager(tmp_data_dir):
    return ContextManager(data_dir=tmp_data_dir)


def make_agent(ctx_manager: ContextManager, extra_tools: list[ToolDef] | None = None) -> AIAgent:
    return AIAgent(
        context_manager=ctx_manager,
        default_model="claude-sonnet-4-6",
        working_dir=tmp_data_dir if False else ".",
        extra_tools=extra_tools,
    )


# ---------------------------------------------------------------------------
# Basic message processing
# ---------------------------------------------------------------------------

class TestBasicMessageProcessing:
    @pytest.mark.asyncio
    async def test_simple_text_response(self, ctx_manager):
        agent = make_agent(ctx_manager)
        mock_response = make_response(text="Hello! I can help with that.")

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, return_value=mock_response):
            result = await agent.process_message("Hi there", session_id="s1")

        assert result.status == "done"
        assert "Hello" in result.text
        assert result.session_id == "s1"

    @pytest.mark.asyncio
    async def test_assigns_session_id_when_none(self, ctx_manager):
        agent = make_agent(ctx_manager)
        mock_response = make_response(text="Hello")

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, return_value=mock_response):
            result = await agent.process_message("Hi")

        assert result.session_id  # not empty

    @pytest.mark.asyncio
    async def test_history_persisted_between_calls(self, ctx_manager):
        agent = make_agent(ctx_manager)
        responses = [
            make_response(text="First response"),
            make_response(text="Second response"),
        ]

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, side_effect=responses):
            await agent.process_message("Message 1", session_id="s1")
            await agent.process_message("Message 2", session_id="s1")

        history = ctx_manager.get_session_history("s1")
        # 2 user + 2 assistant messages
        assert len(history) == 4
        roles = [m["role"] for m in history]
        assert roles == ["user", "assistant", "user", "assistant"]

    @pytest.mark.asyncio
    async def test_token_counts_accumulated(self, ctx_manager):
        agent = make_agent(ctx_manager)
        mock_response = make_response(text="Done")

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, return_value=mock_response):
            result = await agent.process_message("Hi", session_id="s1")

        assert result.input_tokens > 0
        assert result.output_tokens > 0


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

class TestToolExecution:
    @pytest.mark.asyncio
    async def test_single_tool_call_then_done(self, ctx_manager):
        """Model calls one tool, gets result, then returns text."""
        agent = make_agent(ctx_manager)

        tool_call = ToolCall(id="tc1", name="Read", arguments={"path": "README.md"})
        responses = [
            make_response(tool_calls=[tool_call], stop_reason="tool_use"),
            make_response(text="I read the file. It says: My Project"),
        ]

        # Make a real README to read
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "README.md"), "w") as f:
                f.write("# My Project\n")
            agent._working_dir = d

            with patch("app.models.adapters.AnthropicAdapter.generate_response",
                       new_callable=AsyncMock, side_effect=responses):
                result = await agent.process_message("Read the README", session_id="s1")

        assert result.status == "done"
        assert "My Project" in result.text

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_not_crash(self, ctx_manager):
        """Unknown tool names should return an error string, not raise."""
        agent = make_agent(ctx_manager)
        tool_call = ToolCall(id="tc1", name="NonExistentTool", arguments={})
        responses = [
            make_response(tool_calls=[tool_call], stop_reason="tool_use"),
            make_response(text="Handled the error"),
        ]

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, side_effect=responses):
            result = await agent.process_message("Use unknown tool", session_id="s1")

        assert result.status == "done"

    @pytest.mark.asyncio
    async def test_max_tool_rounds_stops_loop(self, ctx_manager):
        """If the model keeps calling tools, we stop after MAX_TOOL_ROUNDS."""
        agent = make_agent(ctx_manager)
        agent2 = AIAgent.__new__(AIAgent)
        agent2.__dict__.update(agent.__dict__)

        # Patch MAX_TOOL_ROUNDS to 2 for speed
        import app.core.agent as agent_module
        original_max = agent_module.MAX_TOOL_ROUNDS

        try:
            agent_module.MAX_TOOL_ROUNDS = 2
            # Model always returns a tool call → loop must stop
            tool_call = ToolCall(id="tc1", name="Read", arguments={"path": "x.py"})
            infinite = make_response(tool_calls=[tool_call], stop_reason="tool_use")

            with patch("app.models.adapters.AnthropicAdapter.generate_response",
                       new_callable=AsyncMock, return_value=infinite):
                result = await agent.process_message("Loop forever", session_id="s1")

            assert "maximum" in result.text.lower() or result.status == "done"
        finally:
            agent_module.MAX_TOOL_ROUNDS = original_max


# ---------------------------------------------------------------------------
# Plan Mode integration (no real API calls)
# ---------------------------------------------------------------------------

class TestPlanModeIntegration:
    @pytest.mark.asyncio
    async def test_enter_plan_mode_tool_changes_state(self, ctx_manager):
        """Model calling EnterPlanMode switches session to PLAN mode."""
        agent = make_agent(ctx_manager)
        enter_call = ToolCall(id="tc1", name="EnterPlanMode", arguments={})
        responses = [
            make_response(tool_calls=[enter_call], stop_reason="tool_use"),
            make_response(text="I am now in plan mode, exploring codebase."),
        ]

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, side_effect=responses):
            result = await agent.process_message("Implement dark mode", session_id="pm1")

        # Check persisted state
        plan_ctx = ctx_manager.get_plan_mode_context("pm1")
        assert plan_ctx.mode == PlanModeState.PLAN
        assert result.status == "done"

    @pytest.mark.asyncio
    async def test_write_tool_blocked_in_plan_mode(self, ctx_manager, tmp_data_dir):
        """FileWrite is blocked during Plan Mode; the model gets an error back."""
        agent = make_agent(ctx_manager)

        # Pre-set session to PLAN mode
        plan_ctx = PlanModeContext(mode=PlanModeState.PLAN)
        ctx_manager.save_plan_mode_context("pm2", plan_ctx)
        ctx_manager.save_session_history("pm2", [])

        file_write_call = ToolCall(
            id="tc1", name="FileWrite",
            arguments={"path": "output.py", "content": "print('hi')"}
        )
        responses = [
            make_response(tool_calls=[file_write_call], stop_reason="tool_use"),
            make_response(text="Got blocked, understood."),
        ]

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, side_effect=responses) as mock_gen:
            result = await agent.process_message("Write a file", session_id="pm2")

        # The second call's messages should contain the blocked error
        second_call_messages = mock_gen.call_args_list[1][1]["messages"]
        # Find the tool result message
        tool_result_msg = next(
            m for m in second_call_messages
            if m["role"] == "user" and isinstance(m["content"], list)
        )
        tool_result_content = tool_result_msg["content"][0]["content"]
        assert "BLOCKED" in tool_result_content or "Plan Mode" in tool_result_content

    @pytest.mark.asyncio
    async def test_exit_plan_mode_returns_plan_approval_status(self, ctx_manager):
        """Model calling ExitPlanMode returns status=plan_approval_required."""
        agent = make_agent(ctx_manager)

        plan_text = "## My Plan\n1. Add auth\n2. Add tests"
        exit_call = ToolCall(
            id="tc1", name="ExitPlanMode",
            arguments={"plan": plan_text}
        )
        responses = [
            make_response(tool_calls=[exit_call], stop_reason="tool_use"),
        ]

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, side_effect=responses):
            result = await agent.process_message("I am done planning", session_id="pm3")

        assert result.status == "plan_approval_required"
        assert plan_text in (result.plan or "")

    @pytest.mark.asyncio
    async def test_plan_approval_resumes_implementation(self, ctx_manager):
        """Approving a plan switches mode to DEFAULT and triggers implementation."""
        agent = make_agent(ctx_manager)

        # Setup: session in AWAITING_APPROVAL with a plan
        plan_ctx = PlanModeContext(
            mode=PlanModeState.AWAITING_APPROVAL,
            plan_content="Step 1: add auth\nStep 2: add tests",
        )
        ctx_manager.save_plan_mode_context("pm4", plan_ctx)
        ctx_manager.save_session_history("pm4", [
            {"role": "user", "content": "Implement auth"},
        ])

        mock_response = make_response(text="Starting implementation of Step 1...")

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, return_value=mock_response):
            result = await agent.plan_decision(
                session_id="pm4", approved=True
            )

        assert result.status == "done"
        # Mode should be back to DEFAULT
        updated_ctx = ctx_manager.get_plan_mode_context("pm4")
        assert updated_ctx.mode == PlanModeState.DEFAULT

    @pytest.mark.asyncio
    async def test_plan_rejection_stays_in_plan_mode(self, ctx_manager):
        """Rejecting a plan keeps the session in PLAN mode."""
        agent = make_agent(ctx_manager)

        plan_ctx = PlanModeContext(
            mode=PlanModeState.AWAITING_APPROVAL,
            plan_content="My plan",
        )
        ctx_manager.save_plan_mode_context("pm5", plan_ctx)
        ctx_manager.save_session_history("pm5", [
            {"role": "user", "content": "Build feature X"},
        ])

        mock_response = make_response(text="I will revise the plan...")

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, return_value=mock_response):
            result = await agent.plan_decision(
                session_id="pm5",
                approved=False,
                feedback="Missing error handling steps",
            )

        assert result.status == "done"
        # History should contain the rejection message
        history = ctx_manager.get_session_history("pm5")
        injection = next(
            m["content"] for m in history
            if m["role"] == "user" and "rejected" in str(m["content"]).lower()
        )
        assert "Missing error handling" in injection

    @pytest.mark.asyncio
    async def test_ask_user_question_returns_question_status(self, ctx_manager):
        """Model calling AskUserQuestion returns status=question_for_user."""
        agent = make_agent(ctx_manager)

        # Set session in PLAN mode
        plan_ctx = PlanModeContext(mode=PlanModeState.PLAN)
        ctx_manager.save_plan_mode_context("pm6", plan_ctx)
        ctx_manager.save_session_history("pm6", [])

        question_call = ToolCall(
            id="tc1", name="AskUserQuestion",
            arguments={"question": "Should I use Redis or Postgres for caching?"}
        )
        responses = [make_response(tool_calls=[question_call], stop_reason="tool_use")]

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, side_effect=responses):
            result = await agent.process_message("Start planning", session_id="pm6")

        assert result.status == "question_for_user"
        assert "Redis or Postgres" in (result.question or "")


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

class TestContextManager:
    def test_empty_history_for_new_session(self, ctx_manager):
        assert ctx_manager.get_session_history("new-id") == []

    def test_save_and_retrieve_history(self, ctx_manager):
        history = [{"role": "user", "content": "hello"}]
        ctx_manager.save_session_history("s1", history)
        loaded = ctx_manager.get_session_history("s1")
        assert loaded == history

    def test_save_and_retrieve_plan_context(self, ctx_manager):
        ctx = PlanModeContext(mode=PlanModeState.PLAN, plan_content="My plan")
        ctx_manager.save_plan_mode_context("s1", ctx)
        loaded = ctx_manager.get_plan_mode_context("s1")
        assert loaded.mode == PlanModeState.PLAN
        assert loaded.plan_content == "My plan"

    def test_delete_session(self, ctx_manager):
        ctx_manager.save_session_history("s1", [{"role": "user", "content": "hi"}])
        ctx_manager.delete_session("s1")
        assert ctx_manager.get_session_history("s1") == []

    def test_list_sessions(self, ctx_manager):
        ctx_manager.save_session_history("s1", [{"role": "user", "content": "hi"}])
        ctx_manager.save_session_history("s2", [{"role": "user", "content": "hey"}])
        sessions = ctx_manager.list_sessions()
        ids = [s["session_id"] for s in sessions]
        assert "s1" in ids
        assert "s2" in ids
