"""
Built-in tools: code exploration (Read, Grep, Glob) + Plan Mode (EnterPlanMode,
ExitPlanMode, AskUserQuestion).

Each tool is a plain dict with:
  name        – matches what the model calls
  description – shown to the model
  input_schema – JSON Schema for the parameters
  handler     – async callable(args: dict, context: ToolContext) -> str

The handler is NOT part of the Anthropic tool definition sent to the model;
it is used only by the agent loop.
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Optional


# ---------------------------------------------------------------------------
# Context passed to every tool handler
# ---------------------------------------------------------------------------

@dataclass
class ToolContext:
    """Runtime context available to tool handlers."""
    session_id: str
    working_dir: str                    # cwd for file operations
    plan_mode_context: Any             # PlanModeContext (imported by agent)
    set_plan_mode_context: Callable    # agent callback to persist state


# ---------------------------------------------------------------------------
# Tool definition type
# ---------------------------------------------------------------------------

@dataclass
class ToolDef:
    name: str
    description: str
    input_schema: dict
    handler: Callable[..., Coroutine]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_path(base: str, rel: str) -> str:
    """Resolve rel path under base, reject path traversal."""
    full = os.path.realpath(os.path.join(base, rel))
    real_base = os.path.realpath(base)
    if not full.startswith(real_base):
        raise ValueError(f"Path traversal rejected: {rel!r}")
    return full


# ---------------------------------------------------------------------------
# Read tool
# ---------------------------------------------------------------------------

async def _read_handler(args: dict, ctx: ToolContext) -> str:
    path = args.get("path", "")
    if not path:
        return "Error: 'path' is required"
    start_line = int(args.get("start_line", 1))
    end_line = args.get("end_line")

    try:
        full = _safe_path(ctx.working_dir, path)
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return f"Error: File not found: {path}"
    except Exception as e:
        return f"Error reading file: {e}"

    start = max(0, start_line - 1)
    end = len(lines) if end_line is None else min(int(end_line), len(lines))
    selected = lines[start:end]

    numbered = [f"{start + i + 1:4d}  {line}" for i, line in enumerate(selected)]
    header = f"File: {path} (lines {start+1}-{start+len(selected)})\n"
    return header + "".join(numbered)


READ_TOOL = ToolDef(
    name="Read",
    description=(
        "Read a file from the codebase. Returns the file content with line numbers. "
        "Use start_line and end_line to read a specific range."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file",
            },
            "start_line": {
                "type": "integer",
                "description": "First line to read (1-indexed, default 1)",
            },
            "end_line": {
                "type": "integer",
                "description": "Last line to read inclusive (default: end of file)",
            },
        },
        "required": ["path"],
    },
    handler=_read_handler,
)


# ---------------------------------------------------------------------------
# Grep tool
# ---------------------------------------------------------------------------

async def _grep_handler(args: dict, ctx: ToolContext) -> str:
    pattern = args.get("pattern", "")
    path = args.get("path", ".")
    case_sensitive = args.get("case_sensitive", True)
    max_results = int(args.get("max_results", 50))

    if not pattern:
        return "Error: 'pattern' is required"

    try:
        base = _safe_path(ctx.working_dir, path)
    except ValueError as e:
        return str(e)

    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(pattern, flags)
    except re.error as e:
        return f"Invalid regex: {e}"

    results: list[str] = []

    def search_file(file_path: str, rel: str) -> None:
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                for i, line in enumerate(f, 1):
                    if regex.search(line):
                        results.append(f"{rel}:{i}: {line.rstrip()}")
                        if len(results) >= max_results:
                            return
        except Exception:
            pass

    if os.path.isfile(base):
        search_file(base, path)
    else:
        for root, _, files in os.walk(base):
            for fname in files:
                if len(results) >= max_results:
                    break
                fp = os.path.join(root, fname)
                rel = os.path.relpath(fp, ctx.working_dir)
                search_file(fp, rel)

    if not results:
        return f"No matches for pattern {pattern!r} in {path}"

    out = f"Found {len(results)} match(es) for {pattern!r}:\n\n"
    out += "\n".join(results)
    if len(results) >= max_results:
        out += f"\n\n(Truncated at {max_results} results)"
    return out


GREP_TOOL = ToolDef(
    name="Grep",
    description=(
        "Search for a regex pattern in files. "
        "Returns matching lines with file paths and line numbers."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regular expression to search for",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search in (default: current directory)",
            },
            "case_sensitive": {
                "type": "boolean",
                "description": "Case-sensitive search (default true)",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return (default 50)",
            },
        },
        "required": ["pattern"],
    },
    handler=_grep_handler,
)


# ---------------------------------------------------------------------------
# Glob tool
# ---------------------------------------------------------------------------

async def _glob_handler(args: dict, ctx: ToolContext) -> str:
    pattern = args.get("pattern", "**/*")
    base_path = args.get("path", ".")
    max_results = int(args.get("max_results", 100))

    try:
        base = _safe_path(ctx.working_dir, base_path)
    except ValueError as e:
        return str(e)

    matches: list[str] = []

    for root, dirs, files in os.walk(base):
        # Skip hidden directories
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fname in files:
            if len(matches) >= max_results:
                break
            fp = os.path.join(root, fname)
            rel = os.path.relpath(fp, ctx.working_dir)
            if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(fname, pattern):
                matches.append(rel)

    if not matches:
        return f"No files match pattern {pattern!r} in {base_path}"

    out = f"Found {len(matches)} file(s) matching {pattern!r}:\n\n"
    out += "\n".join(sorted(matches))
    if len(matches) >= max_results:
        out += f"\n\n(Truncated at {max_results} results)"
    return out


GLOB_TOOL = ToolDef(
    name="Glob",
    description=(
        "List files matching a glob pattern. "
        "Use to understand directory structure and find relevant files."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern (e.g. '**/*.py', '*.ts')",
            },
            "path": {
                "type": "string",
                "description": "Base directory to search in (default: working directory)",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results (default 100)",
            },
        },
        "required": [],
    },
    handler=_glob_handler,
)


# ---------------------------------------------------------------------------
# EnterPlanMode tool
# ---------------------------------------------------------------------------

async def _enter_plan_mode_handler(args: dict, ctx: ToolContext) -> str:
    from app.core.plan_mode import PlanModeState

    ctx.plan_mode_context.mode = PlanModeState.PLAN
    ctx.plan_mode_context.plan_content = None
    ctx.plan_mode_context.question_for_user = None
    ctx.set_plan_mode_context(ctx.plan_mode_context)

    return """Entered Plan Mode.

## What you MUST do now:
1. Explore the codebase with Read, Grep, and Glob
2. Understand existing patterns and architecture
3. Design a concrete implementation plan
4. Call ExitPlanMode when your plan is complete

## What you MUST NOT do:
- Write or edit any files
- Execute any shell commands
- Make any changes whatsoever

This is a read-only exploration phase. Focus on understanding before acting."""


ENTER_PLAN_MODE_TOOL = ToolDef(
    name="EnterPlanMode",
    description=(
        "Switch to Plan Mode for complex implementation tasks. "
        "In Plan Mode you explore the codebase and design an approach BEFORE writing any code. "
        "Use this proactively when the task requires changes across multiple files, "
        "involves architectural decisions, or has multiple valid implementation approaches."
    ),
    input_schema={
        "type": "object",
        "properties": {},
        "required": [],
    },
    handler=_enter_plan_mode_handler,
)


# ---------------------------------------------------------------------------
# ExitPlanMode tool
# ---------------------------------------------------------------------------

async def _exit_plan_mode_handler(args: dict, ctx: ToolContext) -> str:
    from app.core.plan_mode import PlanModeState

    plan = args.get("plan", "").strip()
    if not plan:
        return (
            "Error: 'plan' parameter is required and must not be empty. "
            "Write your complete implementation plan before calling ExitPlanMode."
        )

    ctx.plan_mode_context.mode = PlanModeState.AWAITING_APPROVAL
    ctx.plan_mode_context.plan_content = plan
    ctx.set_plan_mode_context(ctx.plan_mode_context)

    # Signal to the agent loop that we need to surface this to the user.
    # The special prefix is detected by the agent and converted into a
    # PlanApprovalRequired response.
    return f"__PLAN_APPROVAL_REQUIRED__\n{plan}"


EXIT_PLAN_MODE_TOOL = ToolDef(
    name="ExitPlanMode",
    description=(
        "Submit your implementation plan for user approval and exit Plan Mode. "
        "Only call this when you have a COMPLETE, detailed plan. "
        "The user will review and either approve (you implement) or reject (you revise)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "plan": {
                "type": "string",
                "description": (
                    "Your complete implementation plan. Must include: "
                    "scope (which files), numbered steps with verification, "
                    "risks, and estimated effort."
                ),
            },
        },
        "required": ["plan"],
    },
    handler=_exit_plan_mode_handler,
)


# ---------------------------------------------------------------------------
# AskUserQuestion tool
# ---------------------------------------------------------------------------

async def _ask_user_question_handler(args: dict, ctx: ToolContext) -> str:
    question = args.get("question", "").strip()
    if not question:
        return "Error: 'question' parameter is required"

    ctx.plan_mode_context.question_for_user = question
    ctx.set_plan_mode_context(ctx.plan_mode_context)

    return f"__QUESTION_FOR_USER__\n{question}"


ASK_USER_QUESTION_TOOL = ToolDef(
    name="AskUserQuestion",
    description=(
        "Ask the user a clarifying question when requirements are ambiguous. "
        "Use sparingly — only when you genuinely cannot proceed without the answer. "
        "Do NOT use this to ask 'Is my plan okay?' — use ExitPlanMode for that."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The specific question you need answered to proceed",
            },
        },
        "required": ["question"],
    },
    handler=_ask_user_question_handler,
)


# ---------------------------------------------------------------------------
# Registry: all built-in tools
# ---------------------------------------------------------------------------

ALL_BUILTIN_TOOLS: list[ToolDef] = [
    READ_TOOL,
    GREP_TOOL,
    GLOB_TOOL,
    ENTER_PLAN_MODE_TOOL,
    EXIT_PLAN_MODE_TOOL,
    ASK_USER_QUESTION_TOOL,
]


def get_anthropic_tool_defs(tools: Optional[list[ToolDef]] = None) -> list[dict]:
    """Convert ToolDef list to Anthropic API format."""
    source = tools if tools is not None else ALL_BUILTIN_TOOLS
    return [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.input_schema,
        }
        for t in source
    ]


def get_tool_by_name(name: str, tools: Optional[list[ToolDef]] = None) -> Optional[ToolDef]:
    source = tools if tools is not None else ALL_BUILTIN_TOOLS
    for t in source:
        if t.name == name:
            return t
    return None
