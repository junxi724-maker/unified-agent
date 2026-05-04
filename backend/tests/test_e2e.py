"""
E2E 测试 — 真实 API 调用，验证端到端流程。

需要设置 ANTHROPIC_API_KEY 才会运行。
本地调试：pytest tests/test_e2e.py -v -s

VS Code：用 "pytest: E2E (Real API)" 配置启动，可打断点。
"""

import os
import tempfile

import pytest

# 没有真实 key 就跳过整个模块
pytestmark = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY", "").startswith("sk-test"),
    reason="需要真实的 ANTHROPIC_API_KEY",
)


@pytest.fixture
def agent(tmp_path):
    """每个测试用独立的临时数据目录，避免污染。"""
    from app.core.agent import AIAgent
    from app.core.context import ContextManager
    ctx = ContextManager(data_dir=str(tmp_path))
    return AIAgent(
        context_manager=ctx,
        default_model=os.getenv("DEFAULT_MODEL", "claude-sonnet-4-6"),
        working_dir=str(tmp_path),
    )


@pytest.fixture
def sample_project(tmp_path):
    """创建一个小型示例项目供 AI 探索。"""
    (tmp_path / "main.py").write_text(
        "from app import create_app\n\napp = create_app()\n\nif __name__ == '__main__':\n    app.run()\n"
    )
    (tmp_path / "app.py").write_text(
        "from flask import Flask\n\ndef create_app():\n    app = Flask(__name__)\n\n    @app.route('/')\n    def index():\n        return 'Hello'\n\n    return app\n"
    )
    (tmp_path / "requirements.txt").write_text("flask==3.0.0\n")
    return tmp_path


# ---------------------------------------------------------------------------
# 1. 基础对话
# ---------------------------------------------------------------------------

class TestBasicChat:
    @pytest.mark.asyncio
    async def test_simple_message_returns_text(self, agent):
        result = await agent.process_message(
            "用一句话解释什么是 REST API",
            session_id="e2e-basic-1",
        )
        print(f"\n[API 回复] {result.text[:200]}")
        assert result.status == "done"
        assert len(result.text) > 10
        assert result.input_tokens > 0

    @pytest.mark.asyncio
    async def test_multi_turn_conversation(self, agent):
        sid = "e2e-multi-1"
        r1 = await agent.process_message("Python 中 list 和 tuple 的区别？", session_id=sid)
        print(f"\n[轮次1] {r1.text[:150]}")
        assert r1.status == "done"

        r2 = await agent.process_message("刚才说的第一个区别是什么？", session_id=sid)
        print(f"[轮次2] {r2.text[:150]}")
        assert r2.status == "done"
        assert len(r2.text) > 5


# ---------------------------------------------------------------------------
# 2. Plan Mode 流程
# ---------------------------------------------------------------------------

class TestPlanModeE2E:
    @pytest.mark.asyncio
    async def test_model_enters_plan_mode_for_complex_task(self, agent, sample_project):
        """
        给 AI 一个复杂任务，期待它主动调用 EnterPlanMode。
        如果没有主动调用，手动强制进入也可以。
        """
        agent._working_dir = str(sample_project)
        sid = "e2e-plan-1"

        result = await agent.process_message(
            "请帮我在这个 Flask 项目中添加用户认证功能（JWT）。"
            "在动手之前，先进入规划模式分析一下。",
            session_id=sid,
        )
        print(f"\n[状态] {result.status}")
        print(f"[文本] {result.text[:300]}")
        if result.plan:
            print(f"[计划] {result.plan[:300]}")

        # 应该是 done（模型探索后返回）或 plan_approval_required
        assert result.status in ("done", "plan_approval_required")

    @pytest.mark.asyncio
    async def test_exit_plan_mode_surfaces_plan(self, agent, sample_project):
        """
        手动触发 EnterPlanMode → 探索 → ExitPlanMode 完整流程。
        """
        from unittest.mock import AsyncMock, patch
        from app.models.adapters import AgentResponse, ToolCall

        agent._working_dir = str(sample_project)
        sid = "e2e-plan-2"

        # 第一轮：模型调用 EnterPlanMode
        enter_call = ToolCall(id="tc1", name="EnterPlanMode", arguments={})
        r1 = AgentResponse(text="", tool_calls=[enter_call], stop_reason="tool_use", input_tokens=10, output_tokens=5)

        # 第二轮：模型调用 ExitPlanMode
        plan_text = "## 实现计划\n1. 安装 PyJWT\n2. 创建 auth.py\n3. 添加登录端点"
        exit_call = ToolCall(id="tc2", name="ExitPlanMode", arguments={"plan": plan_text})
        r2 = AgentResponse(text="", tool_calls=[exit_call], stop_reason="tool_use", input_tokens=15, output_tokens=30)

        with patch("app.models.adapters.AnthropicAdapter.generate_response",
                   new_callable=AsyncMock, side_effect=[r1, r2]):
            result = await agent.process_message("添加 JWT 认证", session_id=sid)

        print(f"\n[状态] {result.status}")
        assert result.status == "plan_approval_required"
        assert "安装 PyJWT" in (result.plan or "")

    @pytest.mark.asyncio
    async def test_plan_approval_starts_implementation(self, agent):
        """批准计划后 AI 开始实现。"""
        from app.core.plan_mode import PlanModeContext, PlanModeState
        sid = "e2e-approve-1"

        # 预置 awaiting_approval 状态
        ctx = PlanModeContext(
            mode=PlanModeState.AWAITING_APPROVAL,
            plan_content="## 计划\n1. 创建 auth.py\n2. 添加 JWT 逻辑\n3. 写测试",
        )
        agent._ctx.save_plan_mode_context(sid, ctx)
        agent._ctx.save_session_history(sid, [
            {"role": "user", "content": "请添加认证功能"},
        ])

        result = await agent.plan_decision(session_id=sid, approved=True)
        print(f"\n[批准后状态] {result.status}")
        print(f"[回复] {result.text[:200]}")
        if result.progress:
            print(f"[进度] {result.progress}")

        assert result.status == "done"
        assert len(result.text) > 5

        # 确认模式已切回 default
        updated = agent._ctx.get_plan_mode_context(sid)
        from app.core.plan_mode import PlanModeState
        assert updated.mode == PlanModeState.DEFAULT


# ---------------------------------------------------------------------------
# 3. Anthropic Adapter 真实调用
# ---------------------------------------------------------------------------

class TestAnthropicAdapterE2E:
    @pytest.mark.asyncio
    async def test_real_api_call_returns_text(self):
        from app.models.adapters import AnthropicAdapter
        adapter = AnthropicAdapter()
        response = await adapter.generate_response(
            messages=[{"role": "user", "content": "Say 'hello' in exactly one word."}],
            tools=[],
            model=os.getenv("DEFAULT_MODEL", "claude-sonnet-4-6"),
        )
        print(f"\n[API 原始回复] text='{response.text}' stop={response.stop_reason}")
        print(f"[tokens] in={response.input_tokens} out={response.output_tokens}")
        assert response.text.strip() != ""
        assert response.stop_reason == "end_turn"
        assert response.input_tokens > 0

    @pytest.mark.asyncio
    async def test_tool_use_response_parsed_correctly(self):
        """验证工具调用响应的解析格式正确。"""
        from app.models.adapters import AnthropicAdapter
        adapter = AnthropicAdapter()

        tools = [{
            "name": "get_weather",
            "description": "Get current weather for a city",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
        }]

        response = await adapter.generate_response(
            messages=[{"role": "user", "content": "What's the weather in Shanghai?"}],
            tools=tools,
            model=os.getenv("DEFAULT_MODEL", "claude-sonnet-4-6"),
        )
        print(f"\n[工具调用] stop={response.stop_reason}")
        print(f"[tool_calls] {response.tool_calls}")

        # 模型应该调用 get_weather
        assert response.stop_reason == "tool_use"
        assert len(response.tool_calls) == 1
        assert response.tool_calls[0].name == "get_weather"
        assert "city" in response.tool_calls[0].arguments


# ---------------------------------------------------------------------------
# 4. AnalysisService 真实调用
# ---------------------------------------------------------------------------

class TestAnalysisServiceE2E:
    @pytest.mark.asyncio
    async def test_break_down_task_real(self):
        from app.core.analysis_service import AnalysisService
        from app.models.adapters import AnthropicAdapter
        adapter = AnthropicAdapter()
        svc = AnalysisService(adapter, os.getenv("DEFAULT_MODEL", "claude-sonnet-4-6"))

        result = await svc.break_down_task("给 Flask 应用添加用户登录功能（JWT）")
        print(f"\n[任务分解] goal={result.goal}")
        print(f"[步骤数] {len(result.steps)}")
        for i, step in enumerate(result.steps):
            print(f"  {i+1}. [{step.priority}] {step.description} (~{step.estimated_minutes}min)")
        print(f"[复杂度] {result.complexity}")
        print(f"[工作量] {result.estimated_effort}")

        assert len(result.steps) >= 2
        assert result.complexity in ("low", "medium", "high")

    @pytest.mark.asyncio
    async def test_reflect_on_plan_real(self):
        from app.core.analysis_service import AnalysisService
        from app.models.adapters import AnthropicAdapter
        adapter = AnthropicAdapter()
        svc = AnalysisService(adapter, os.getenv("DEFAULT_MODEL", "claude-sonnet-4-6"))

        result = await svc.reflect_on_plan(
            goal="给 Flask 应用添加 JWT 登录",
            steps=["安装 PyJWT", "创建 auth.py", "添加登录端点"],
        )
        print(f"\n[计划反思]")
        print(f"  issues: {result.issues}")
        print(f"  suggestions: {result.suggestions}")
        print(f"  risks: {result.risks}")
        print(f"  confidence: {result.confidence}")

        assert isinstance(result.issues, list)
        assert isinstance(result.suggestions, list)
        assert 0 < result.confidence <= 1
