"""
Tests for Plan Mode state machine and tools.

Run with:  pytest tests/test_plan_mode.py -v
"""

import pytest
from app.core.plan_mode import (
    PlanModeContext,
    PlanModeState,
    build_system_prompt,
    get_blocked_message,
    is_tool_allowed,
    should_suggest_plan_mode,
)


# ---------------------------------------------------------------------------
# PlanModeContext serialisation
# ---------------------------------------------------------------------------

class TestPlanModeContext:
    def test_default_state(self):
        ctx = PlanModeContext()
        assert ctx.mode == PlanModeState.DEFAULT
        assert ctx.plan_content is None
        assert ctx.question_for_user is None

    def test_round_trip_serialisation(self):
        ctx = PlanModeContext(
            mode=PlanModeState.PLAN,
            plan_content="Step 1: do X",
            question_for_user="Which DB?",
        )
        restored = PlanModeContext.from_dict(ctx.to_dict())
        assert restored.mode == PlanModeState.PLAN
        assert restored.plan_content == "Step 1: do X"
        assert restored.question_for_user == "Which DB?"

    def test_awaiting_approval_roundtrip(self):
        ctx = PlanModeContext(mode=PlanModeState.AWAITING_APPROVAL, plan_content="My plan")
        restored = PlanModeContext.from_dict(ctx.to_dict())
        assert restored.mode == PlanModeState.AWAITING_APPROVAL
        assert restored.plan_content == "My plan"


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

class TestBuildSystemPrompt:
    def test_default_mode_has_no_restrictions(self):
        prompt = build_system_prompt(PlanModeState.DEFAULT)
        assert "PLAN MODE" not in prompt
        assert "read-only" not in prompt.lower()

    def test_plan_mode_includes_restrictions(self):
        prompt = build_system_prompt(PlanModeState.PLAN)
        assert "PLAN MODE" in prompt
        assert "MUST NOT" in prompt or "DO NOT" in prompt
        assert "Read" in prompt
        assert "Grep" in prompt
        assert "Glob" in prompt

    def test_plan_mode_blocks_write_tools(self):
        prompt = build_system_prompt(PlanModeState.PLAN)
        assert "FileWrite" in prompt or "write" in prompt.lower()

    def test_awaiting_approval_prompt(self):
        prompt = build_system_prompt(PlanModeState.AWAITING_APPROVAL)
        assert "AWAITING" in prompt.upper() or "approval" in prompt.lower()


# ---------------------------------------------------------------------------
# Tool access control
# ---------------------------------------------------------------------------

class TestIsToolAllowed:
    def test_default_mode_allows_all(self):
        for tool in ["FileWrite", "FileEdit", "Bash", "Read", "Grep", "Glob", "EnterPlanMode"]:
            assert is_tool_allowed(tool, PlanModeState.DEFAULT), f"{tool} should be allowed in DEFAULT"

    def test_plan_mode_allows_read_tools(self):
        for tool in ["Read", "Grep", "Glob", "EnterPlanMode", "ExitPlanMode", "AskUserQuestion"]:
            assert is_tool_allowed(tool, PlanModeState.PLAN), f"{tool} should be allowed in PLAN"

    def test_plan_mode_blocks_write_tools(self):
        for tool in ["FileWrite", "FileEdit", "Bash"]:
            assert not is_tool_allowed(tool, PlanModeState.PLAN), f"{tool} should be BLOCKED in PLAN"

    def test_awaiting_approval_blocks_everything(self):
        for tool in ["Read", "Grep", "Glob", "FileWrite", "Bash", "ExitPlanMode"]:
            assert not is_tool_allowed(tool, PlanModeState.AWAITING_APPROVAL), \
                f"{tool} should be BLOCKED in AWAITING_APPROVAL"

    def test_blocked_message_mentions_tool_name(self):
        msg = get_blocked_message("FileWrite", PlanModeState.PLAN)
        assert "FileWrite" in msg
        assert "Plan Mode" in msg or "read-only" in msg.lower()


# ---------------------------------------------------------------------------
# Trigger detection
# ---------------------------------------------------------------------------

class TestShouldSuggestPlanMode:
    def test_suggests_for_implementation_tasks(self):
        assert should_suggest_plan_mode("implement a new feature for users")
        assert should_suggest_plan_mode("add feature: dark mode")
        assert should_suggest_plan_mode("refactor the auth system")
        assert should_suggest_plan_mode("实现新功能：用户认证")
        assert should_suggest_plan_mode("重构数据库层")

    def test_no_suggestion_for_simple_tasks(self):
        assert not should_suggest_plan_mode("fix typo in README")
        assert not should_suggest_plan_mode("what is the purpose of this file?")
        assert not should_suggest_plan_mode("explain how auth works")
        assert not should_suggest_plan_mode("list all python files")
