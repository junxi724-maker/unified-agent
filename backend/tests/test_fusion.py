"""
融合测试：验证 Trae AnalysisService + 我们的 Plan Mode 门禁正确集成。

Run with: pytest tests/test_fusion.py -v
"""

import pytest
from unittest.mock import AsyncMock, patch

from app.core.analysis_service import (
    AnalysisService,
    ExecutionReflection,
    PlanImprovement,
    PlanStep,
    TaskBreakdown,
    format_smart_plan,
)
from app.core.plan_executor import (
    ExecutionStep,
    PlanExecution,
    StepStatus,
)
from app.core.plan_mode import (
    PlanModeContext,
    PlanModeState,
    PermissionMode,
)


# ---------------------------------------------------------------------------
# AnalysisService — JSON 解析
# ---------------------------------------------------------------------------

class TestAnalysisServiceParsing:
    """测试 AnalysisService._parse_json 能正确解析各种模型输出格式。"""

    def test_parse_clean_json(self):
        raw = '{"goal": "test", "steps": [], "estimatedEffort": "1h", "complexity": "low"}'
        result = AnalysisService._parse_json(raw, {})
        assert result["goal"] == "test"

    def test_parse_json_in_code_block(self):
        raw = '```json\n{"goal": "x", "steps": []}\n```'
        result = AnalysisService._parse_json(raw, {})
        assert result["goal"] == "x"

    def test_parse_json_with_preamble(self):
        raw = 'Here is the result:\n{"goal": "y", "steps": []}\nEnd.'
        result = AnalysisService._parse_json(raw, {})
        assert result["goal"] == "y"

    def test_falls_back_to_default_on_invalid_json(self):
        default = {"goal": "fallback"}
        result = AnalysisService._parse_json("not json at all", default)
        assert result == default


# ---------------------------------------------------------------------------
# AnalysisService — break_down_task (mocked adapter)
# ---------------------------------------------------------------------------

def make_mock_adapter(json_response: str):
    from app.models.adapters import AgentResponse
    mock = AsyncMock()
    mock.generate_response = AsyncMock(return_value=AgentResponse(
        text=json_response, tool_calls=[], stop_reason="end_turn",
        input_tokens=10, output_tokens=20,
    ))
    return mock


class TestBreakDownTask:
    @pytest.mark.asyncio
    async def test_returns_task_breakdown(self):
        adapter = make_mock_adapter('''{
            "goal": "add user login",
            "steps": [
                {"id": "step_1", "description": "Create auth module", "estimatedMinutes": 30, "priority": "high", "dependencies": []},
                {"id": "step_2", "description": "Add JWT logic", "estimatedMinutes": 45, "priority": "high", "dependencies": ["step_1"]}
            ],
            "estimatedEffort": "约2小时",
            "complexity": "medium",
            "dependencies": []
        }''')
        svc = AnalysisService(adapter, "claude-sonnet-4-6")
        result = await svc.break_down_task("add user login")

        assert isinstance(result, TaskBreakdown)
        assert result.goal == "add user login"
        assert len(result.steps) == 2
        assert result.steps[0].priority == "high"
        assert result.steps[0].estimated_minutes == 30
        assert result.estimated_effort == "约2小时"
        assert result.complexity == "medium"

    @pytest.mark.asyncio
    async def test_handles_empty_steps_gracefully(self):
        adapter = make_mock_adapter('{"goal": "do x", "steps": [], "estimatedEffort": "", "complexity": "low"}')
        svc = AnalysisService(adapter, "claude-sonnet-4-6")
        result = await svc.break_down_task("do x")
        assert result.steps == []

    @pytest.mark.asyncio
    async def test_uses_fallback_on_bad_response(self):
        adapter = make_mock_adapter("Sorry, I cannot analyze this.")
        svc = AnalysisService(adapter, "claude-sonnet-4-6")
        result = await svc.break_down_task("do x")
        assert result.goal == "do x"  # fallback uses task as goal


class TestReflectOnPlan:
    @pytest.mark.asyncio
    async def test_returns_improvement(self):
        adapter = make_mock_adapter('''{
            "issues": ["Missing error handling", "No rollback plan"],
            "suggestions": ["Add try/catch", "Add database transaction"],
            "revisedSteps": ["Step 1 revised"],
            "risks": ["DB migration risk"],
            "confidence": 0.85
        }''')
        svc = AnalysisService(adapter, "claude-sonnet-4-6")
        result = await svc.reflect_on_plan(
            goal="add auth",
            steps=["Create model", "Add endpoint"],
        )
        assert isinstance(result, PlanImprovement)
        assert len(result.issues) == 2
        assert len(result.suggestions) == 2
        assert result.revised_steps == ["Step 1 revised"]
        assert result.confidence == 0.85
        assert "DB migration risk" in result.risks

    @pytest.mark.asyncio
    async def test_with_execution_history(self):
        adapter = make_mock_adapter('{"issues": [], "suggestions": ["Keep it up"], "confidence": 0.9}')
        svc = AnalysisService(adapter, "claude-sonnet-4-6")
        result = await svc.reflect_on_plan(
            goal="test",
            steps=["step 1"],
            execution_history=[{"stepId": "step_1", "success": True}],
        )
        assert result.confidence == 0.9


class TestReflectOnExecution:
    @pytest.mark.asyncio
    async def test_returns_reflection(self):
        adapter = make_mock_adapter('''{
            "review": "Good execution overall",
            "improvements": ["Could parallelize steps 2 and 3"],
            "alternativeApproaches": ["Use Redis instead of DB cache"],
            "lessonsLearned": ["Always add indexes first"]
        }''')
        svc = AnalysisService(adapter, "claude-sonnet-4-6")
        result = await svc.reflect_on_execution(
            goal="add caching",
            steps=["Add Redis", "Update queries"],
            execution_records=[{"stepId": "step_1", "success": True, "error": None}],
        )
        assert isinstance(result, ExecutionReflection)
        assert result.review == "Good execution overall"
        assert len(result.improvements) == 1
        assert len(result.lessons_learned) == 1


# ---------------------------------------------------------------------------
# format_smart_plan
# ---------------------------------------------------------------------------

class TestFormatSmartPlan:
    def test_includes_goal(self):
        breakdown = TaskBreakdown(
            goal="Add user login",
            steps=[PlanStep("Create auth module", priority="high", estimated_minutes=30)],
            estimated_effort="约2小时",
            complexity="medium",
        )
        improvement = PlanImprovement(
            issues=["No error handling"],
            suggestions=["Add try/catch"],
            risks=["DB migration"],
        )
        result = format_smart_plan(breakdown, improvement)
        assert "Add user login" in result
        assert "medium" in result
        assert "约2小时" in result

    def test_includes_steps_table(self):
        breakdown = TaskBreakdown(
            goal="Test",
            steps=[
                PlanStep("Step A", priority="high", estimated_minutes=30),
                PlanStep("Step B", priority="low", estimated_minutes=15),
            ],
        )
        improvement = PlanImprovement(issues=[], suggestions=[])
        result = format_smart_plan(breakdown, improvement)
        assert "Step A" in result
        assert "Step B" in result
        assert "30分钟" in result

    def test_includes_issues_section(self):
        breakdown = TaskBreakdown(goal="T", steps=[])
        improvement = PlanImprovement(
            issues=["Missing rollback"],
            suggestions=["Add transaction"],
            risks=["Data loss"],
        )
        result = format_smart_plan(breakdown, improvement)
        assert "Missing rollback" in result
        assert "Data loss" in result

    def test_no_issues_section_when_empty(self):
        breakdown = TaskBreakdown(goal="T", steps=[])
        improvement = PlanImprovement(issues=[], suggestions=[])
        result = format_smart_plan(breakdown, improvement)
        assert "注意事项" not in result


# ---------------------------------------------------------------------------
# PlanExecutor
# ---------------------------------------------------------------------------

class TestPlanExecutor:
    def test_create_from_plan_steps(self):
        plan = PlanExecution.from_plan_steps(
            goal="Add auth",
            steps=["Create model", "Add endpoint", "Write tests"],
        )
        assert len(plan.steps) == 3
        assert plan.steps[0].status == StepStatus.PENDING

    def test_get_next_step(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B", "C"])
        idx, step = plan.get_next_step()
        assert idx == 0
        assert step.description == "A"

    def test_start_step(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B"])
        plan.start_step(0)
        assert plan.steps[0].status == StepStatus.IN_PROGRESS
        assert plan.steps[0].started_at is not None

    def test_complete_step(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B"])
        plan.start_step(0)
        plan.complete_step(0)
        assert plan.steps[0].status == StepStatus.COMPLETED
        assert plan.steps[0].completed_at is not None

    def test_fail_step(self):
        plan = PlanExecution.from_plan_steps("goal", ["A"])
        plan.complete_step(0, error="Connection refused")
        assert plan.steps[0].status == StepStatus.FAILED
        assert plan.steps[0].error == "Connection refused"

    def test_progress_calculation(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B", "C", "D"])
        assert plan.get_progress() == 0
        plan.complete_step(0)
        assert plan.get_progress() == 25
        plan.complete_step(1)
        assert plan.get_progress() == 50
        plan.complete_step(2)
        plan.complete_step(3)
        assert plan.get_progress() == 100

    def test_auto_marks_completed_when_all_done(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B"])
        plan.complete_step(0)
        assert plan.completed_at is None
        plan.complete_step(1)
        assert plan.completed_at is not None

    def test_get_next_step_returns_none_when_all_done(self):
        plan = PlanExecution.from_plan_steps("goal", ["A"])
        plan.complete_step(0)
        assert plan.get_next_step() is None

    def test_execution_records(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B"])
        plan.start_step(0)
        plan.complete_step(0)
        plan.start_step(1)
        plan.complete_step(1, error="Timeout")
        records = plan.get_execution_records()
        assert len(records) == 2
        assert records[0]["success"] is True
        assert records[1]["success"] is False
        assert records[1]["error"] == "Timeout"

    def test_roundtrip_serialization(self):
        plan = PlanExecution.from_plan_steps("add auth", ["Step 1", "Step 2"])
        plan.start_step(0)
        plan.complete_step(0)
        restored = PlanExecution.from_dict(plan.to_dict())
        assert restored.goal == "add auth"
        assert len(restored.steps) == 2
        assert restored.steps[0].status == StepStatus.COMPLETED

    def test_summary_output(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B", "C"])
        plan.complete_step(0)
        summary = plan.summary()
        assert "33%" in summary or "1/3" in summary

    def test_skip_step(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B"])
        plan.skip_step(0)
        assert plan.steps[0].status == StepStatus.SKIPPED
        assert plan.get_progress() == 50


# ---------------------------------------------------------------------------
# agent._create_execution_from_plan
# ---------------------------------------------------------------------------

class TestCreateExecutionFromPlan:
    """测试 agent 从计划 Markdown 提取步骤。"""

    def test_extracts_numbered_steps(self):
        from app.core.agent import AIAgent
        plan = """## 实现计划
1. 创建数据库模型
2. 添加 API 端点
3. 编写测试用例
"""
        agent = AIAgent.__new__(AIAgent)
        execution = agent._create_execution_from_plan(plan)
        assert len(execution.steps) == 3
        assert execution.steps[0].description == "创建数据库模型"

    def test_extracts_steps_from_table(self):
        from app.core.agent import AIAgent
        plan = """## Plan
1. **Step A** — do X → verify: check logs
2. **Step B** — do Y → verify: run tests
"""
        agent = AIAgent.__new__(AIAgent)
        execution = agent._create_execution_from_plan(plan)
        assert len(execution.steps) >= 2

    def test_handles_empty_plan(self):
        from app.core.agent import AIAgent
        agent = AIAgent.__new__(AIAgent)
        execution = agent._create_execution_from_plan("")
        assert len(execution.steps) == 0


# ---------------------------------------------------------------------------
# PlanModeContext with execution field
# ---------------------------------------------------------------------------

class TestPlanModeContextExecution:
    def test_execution_field_defaults_none(self):
        ctx = PlanModeContext()
        assert ctx.execution is None

    def test_execution_roundtrip(self):
        plan = PlanExecution.from_plan_steps("goal", ["A", "B"])
        plan.complete_step(0)
        ctx = PlanModeContext(execution=plan.to_dict())
        restored = PlanModeContext.from_dict(ctx.to_dict())
        assert restored.execution is not None
        restored_plan = PlanExecution.from_dict(restored.execution)
        assert restored_plan.steps[0].status == StepStatus.COMPLETED
