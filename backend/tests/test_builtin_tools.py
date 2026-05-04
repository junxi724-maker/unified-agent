"""
Tests for built-in tools: Read, Grep, Glob, EnterPlanMode, ExitPlanMode, AskUserQuestion.

Run with: pytest tests/test_builtin_tools.py -v
"""

import os
import tempfile
import pytest

from app.core.plan_mode import PlanModeContext, PlanModeState
from app.tools.builtin_tools import (
    ToolContext,
    _read_handler,
    _grep_handler,
    _glob_handler,
    _enter_plan_mode_handler,
    _exit_plan_mode_handler,
    _ask_user_question_handler,
    get_anthropic_tool_defs,
    get_tool_by_name,
    ALL_BUILTIN_TOOLS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def sample_files(tmp_dir):
    """Create a small file tree for testing."""
    files = {
        "main.py": "def hello():\n    print('hello world')\n\nhello()\n",
        "utils.py": "def add(a, b):\n    return a + b\n",
        "subdir/nested.py": "class Foo:\n    pass\n",
        "README.md": "# My Project\n\nA test project.\n",
    }
    for rel, content in files.items():
        full = os.path.join(tmp_dir, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
    return tmp_dir


def make_ctx(tmp_dir: str, plan_ctx: PlanModeContext | None = None) -> ToolContext:
    saved = {"ctx": plan_ctx or PlanModeContext()}

    def save(new_ctx):
        c = saved["ctx"]
        c.mode = new_ctx.mode
        c.plan_content = new_ctx.plan_content
        c.question_for_user = new_ctx.question_for_user

    return ToolContext(
        session_id="test-session",
        working_dir=tmp_dir,
        plan_mode_context=saved["ctx"],
        set_plan_mode_context=save,
    )


# ---------------------------------------------------------------------------
# Read tool
# ---------------------------------------------------------------------------

class TestReadTool:
    @pytest.mark.asyncio
    async def test_reads_full_file(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _read_handler({"path": "main.py"}, ctx)
        assert "hello world" in result
        assert "def hello" in result

    @pytest.mark.asyncio
    async def test_reads_line_range(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _read_handler({"path": "main.py", "start_line": 1, "end_line": 1}, ctx)
        assert "def hello" in result
        assert "print" not in result

    @pytest.mark.asyncio
    async def test_returns_error_for_missing_file(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _read_handler({"path": "nonexistent.py"}, ctx)
        assert "Error" in result or "not found" in result.lower()

    @pytest.mark.asyncio
    async def test_returns_error_for_missing_path_param(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _read_handler({}, ctx)
        assert "Error" in result or "required" in result.lower()

    @pytest.mark.asyncio
    async def test_rejects_path_traversal(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _read_handler({"path": "../../etc/passwd"}, ctx)
        assert "Error" in result or "rejected" in result.lower()

    @pytest.mark.asyncio
    async def test_includes_line_numbers(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _read_handler({"path": "main.py"}, ctx)
        assert "1 " in result or "   1" in result


# ---------------------------------------------------------------------------
# Grep tool
# ---------------------------------------------------------------------------

class TestGrepTool:
    @pytest.mark.asyncio
    async def test_finds_pattern_in_file(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _grep_handler({"pattern": "def hello", "path": "main.py"}, ctx)
        assert "main.py" in result
        assert "def hello" in result

    @pytest.mark.asyncio
    async def test_finds_pattern_across_directory(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _grep_handler({"pattern": "def ", "path": "."}, ctx)
        assert "main.py" in result
        assert "utils.py" in result

    @pytest.mark.asyncio
    async def test_case_insensitive(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _grep_handler(
            {"pattern": "HELLO", "path": "main.py", "case_sensitive": False}, ctx
        )
        assert "hello" in result.lower()

    @pytest.mark.asyncio
    async def test_no_matches_returns_message(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _grep_handler({"pattern": "xyznonexistent123"}, ctx)
        assert "No matches" in result

    @pytest.mark.asyncio
    async def test_invalid_regex_returns_error(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _grep_handler({"pattern": "[invalid"}, ctx)
        assert "Invalid regex" in result or "Error" in result

    @pytest.mark.asyncio
    async def test_returns_error_for_missing_pattern(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _grep_handler({}, ctx)
        assert "Error" in result or "required" in result.lower()

    @pytest.mark.asyncio
    async def test_respects_max_results(self, sample_files):
        ctx = make_ctx(sample_files)
        # 'a' will match many lines; cap at 2
        result = await _grep_handler({"pattern": "a", "max_results": 2}, ctx)
        assert "Truncated" in result or result.count("\n") <= 10


# ---------------------------------------------------------------------------
# Glob tool
# ---------------------------------------------------------------------------

class TestGlobTool:
    @pytest.mark.asyncio
    async def test_lists_python_files(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _glob_handler({"pattern": "*.py"}, ctx)
        assert "main.py" in result
        assert "utils.py" in result

    @pytest.mark.asyncio
    async def test_finds_nested_files(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _glob_handler({"pattern": "**/*.py"}, ctx)
        assert "nested.py" in result

    @pytest.mark.asyncio
    async def test_no_matches_returns_message(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _glob_handler({"pattern": "*.xyz"}, ctx)
        assert "No files" in result

    @pytest.mark.asyncio
    async def test_default_lists_all_files(self, sample_files):
        ctx = make_ctx(sample_files)
        result = await _glob_handler({}, ctx)
        assert "main.py" in result
        assert "README.md" in result


# ---------------------------------------------------------------------------
# EnterPlanMode tool
# ---------------------------------------------------------------------------

class TestEnterPlanModeTool:
    @pytest.mark.asyncio
    async def test_switches_mode_to_plan(self, tmp_dir):
        plan_ctx = PlanModeContext()
        ctx = make_ctx(tmp_dir, plan_ctx)
        result = await _enter_plan_mode_handler({}, ctx)
        assert plan_ctx.mode == PlanModeState.PLAN

    @pytest.mark.asyncio
    async def test_result_mentions_restrictions(self, tmp_dir):
        ctx = make_ctx(tmp_dir)
        result = await _enter_plan_mode_handler({}, ctx)
        assert "Plan Mode" in result or "plan mode" in result.lower()
        assert "read-only" in result.lower() or "DO NOT" in result

    @pytest.mark.asyncio
    async def test_clears_previous_plan(self, tmp_dir):
        plan_ctx = PlanModeContext(
            mode=PlanModeState.AWAITING_APPROVAL,
            plan_content="old plan",
        )
        ctx = make_ctx(tmp_dir, plan_ctx)
        await _enter_plan_mode_handler({}, ctx)
        assert plan_ctx.plan_content is None


# ---------------------------------------------------------------------------
# ExitPlanMode tool
# ---------------------------------------------------------------------------

class TestExitPlanModeTool:
    @pytest.mark.asyncio
    async def test_sets_awaiting_approval(self, tmp_dir):
        plan_ctx = PlanModeContext(mode=PlanModeState.PLAN)
        ctx = make_ctx(tmp_dir, plan_ctx)
        result = await _exit_plan_mode_handler({"plan": "Step 1: do X\nStep 2: do Y"}, ctx)
        assert plan_ctx.mode == PlanModeState.AWAITING_APPROVAL

    @pytest.mark.asyncio
    async def test_stores_plan_content(self, tmp_dir):
        plan_ctx = PlanModeContext(mode=PlanModeState.PLAN)
        ctx = make_ctx(tmp_dir, plan_ctx)
        await _exit_plan_mode_handler({"plan": "My detailed plan"}, ctx)
        assert plan_ctx.plan_content == "My detailed plan"

    @pytest.mark.asyncio
    async def test_emits_approval_signal(self, tmp_dir):
        ctx = make_ctx(tmp_dir)
        result = await _exit_plan_mode_handler({"plan": "Do stuff"}, ctx)
        assert "__PLAN_APPROVAL_REQUIRED__" in result

    @pytest.mark.asyncio
    async def test_error_on_empty_plan(self, tmp_dir):
        ctx = make_ctx(tmp_dir)
        result = await _exit_plan_mode_handler({"plan": ""}, ctx)
        assert "Error" in result or "required" in result.lower()

    @pytest.mark.asyncio
    async def test_error_on_missing_plan(self, tmp_dir):
        ctx = make_ctx(tmp_dir)
        result = await _exit_plan_mode_handler({}, ctx)
        assert "Error" in result or "required" in result.lower()


# ---------------------------------------------------------------------------
# AskUserQuestion tool
# ---------------------------------------------------------------------------

class TestAskUserQuestionTool:
    @pytest.mark.asyncio
    async def test_emits_question_signal(self, tmp_dir):
        ctx = make_ctx(tmp_dir)
        result = await _ask_user_question_handler({"question": "Which database?"}, ctx)
        assert "__QUESTION_FOR_USER__" in result

    @pytest.mark.asyncio
    async def test_stores_question(self, tmp_dir):
        plan_ctx = PlanModeContext()
        ctx = make_ctx(tmp_dir, plan_ctx)
        await _ask_user_question_handler({"question": "Redis or Postgres?"}, ctx)
        assert plan_ctx.question_for_user == "Redis or Postgres?"

    @pytest.mark.asyncio
    async def test_error_on_empty_question(self, tmp_dir):
        ctx = make_ctx(tmp_dir)
        result = await _ask_user_question_handler({"question": ""}, ctx)
        assert "Error" in result or "required" in result.lower()


# ---------------------------------------------------------------------------
# Tool registry helpers
# ---------------------------------------------------------------------------

class TestToolRegistry:
    def test_all_tools_have_required_fields(self):
        for tool in ALL_BUILTIN_TOOLS:
            assert tool.name, f"Tool missing name"
            assert tool.description, f"Tool {tool.name} missing description"
            assert isinstance(tool.input_schema, dict), f"Tool {tool.name} missing schema"
            assert tool.handler is not None, f"Tool {tool.name} missing handler"

    def test_get_anthropic_tool_defs_format(self):
        defs = get_anthropic_tool_defs()
        for d in defs:
            assert "name" in d
            assert "description" in d
            assert "input_schema" in d
            assert d["input_schema"]["type"] == "object"

    def test_get_tool_by_name_finds_existing(self):
        tool = get_tool_by_name("Read")
        assert tool is not None
        assert tool.name == "Read"

    def test_get_tool_by_name_returns_none_for_unknown(self):
        tool = get_tool_by_name("NonExistentTool")
        assert tool is None

    def test_expected_tools_registered(self):
        names = {t.name for t in ALL_BUILTIN_TOOLS}
        for expected in ["Read", "Grep", "Glob", "EnterPlanMode", "ExitPlanMode", "AskUserQuestion"]:
            assert expected in names, f"Expected tool {expected} not found"
