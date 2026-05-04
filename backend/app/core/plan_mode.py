"""
Plan Mode state machine + 三层权限边界框架。

权限模式（PermissionMode）：
  yolo   — 完全自主，只保留硬性禁区
  auto   — 智能边界（默认），按规则判断每个操作
  manual — 全审批，所有写操作都需要用户明确同意

Plan Mode 工作流（manual / auto 大型任务下触发）：
  default ──EnterPlanMode──▶ plan ──ExitPlanMode──▶ awaiting_approval
                                                           │
                                           user approves / rejects
                                                           │
                                    approved ──────────▶ default
                                    rejected ──────────▶ plan
"""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# 权限模式
# ---------------------------------------------------------------------------

class PermissionMode(str, Enum):
    YOLO   = "yolo"    # 完全自主，只保留硬性禁区
    AUTO   = "auto"    # 智能边界（默认）
    MANUAL = "manual"  # 全审批


# ---------------------------------------------------------------------------
# 边界检查结果
# ---------------------------------------------------------------------------

class BoundaryResult(str, Enum):
    ALLOW  = "allow"   # 静默执行
    NOTIFY = "notify"  # 执行但告知用户
    ASK    = "ask"     # 停下来等用户批准
    BLOCK  = "block"   # 硬性禁止


# ---------------------------------------------------------------------------
# 操作类型
# ---------------------------------------------------------------------------

class OperationType(str, Enum):
    READ            = "read"
    GREP            = "grep"
    GLOB            = "glob"
    CREATE_NEW      = "create_new"
    MODIFY          = "modify"
    DELETE          = "delete"
    RUN_TEST        = "run_test"
    RUN_COMMAND     = "run_command"
    GIT_DIFF        = "git_diff"
    GIT_LOG         = "git_log"
    GIT_STATUS      = "git_status"
    GIT_ADD         = "git_add"
    GIT_COMMIT      = "git_commit"
    GIT_PUSH        = "git_push"
    INSTALL_PACKAGE = "install_package"
    NETWORK_REQUEST = "network_request"


# ---------------------------------------------------------------------------
# 硬性禁区（任何模式下永远 BLOCK）
# ---------------------------------------------------------------------------

_HARD_BLOCK_PATTERNS = [
    ".env", ".env.*",
    # Both **/* and bare * so basename matching works for flat paths
    "**/*secret*", "*secret*",
    "**/*credential*", "*credential*",
    "**/*password*", "*password*",
    "**/*.key", "*.key",
    "**/*.pem", "*.pem",
    ".github/workflows/**",
    "Dockerfile", "docker-compose*.yml",
]

# 操作级别的硬性禁止（不管文件）
_HARD_BLOCK_OPERATIONS = set()  # 目前无，可扩展


# ---------------------------------------------------------------------------
# auto 模式的操作规则
# ---------------------------------------------------------------------------

_OPERATION_RULES: dict[OperationType, BoundaryResult | str] = {
    OperationType.READ:            BoundaryResult.ALLOW,
    OperationType.GREP:            BoundaryResult.ALLOW,
    OperationType.GLOB:            BoundaryResult.ALLOW,
    OperationType.CREATE_NEW:      BoundaryResult.ALLOW,
    OperationType.MODIFY:          "by_file_rule",       # 看文件分类
    OperationType.DELETE:          BoundaryResult.ASK,
    OperationType.RUN_TEST:        BoundaryResult.ALLOW,
    OperationType.RUN_COMMAND:     BoundaryResult.NOTIFY,
    OperationType.GIT_DIFF:        BoundaryResult.ALLOW,
    OperationType.GIT_LOG:         BoundaryResult.ALLOW,
    OperationType.GIT_STATUS:      BoundaryResult.ALLOW,
    OperationType.GIT_ADD:         BoundaryResult.NOTIFY,
    OperationType.GIT_COMMIT:      BoundaryResult.NOTIFY,
    OperationType.GIT_PUSH:        BoundaryResult.ASK,
    OperationType.INSTALL_PACKAGE: BoundaryResult.ASK,
    OperationType.NETWORK_REQUEST: BoundaryResult.ASK,
}

# 文件分类规则（按优先级：block > ask > free > notify > default notify）
_FILE_RULES: dict[str, list[str]] = {
    "block": [
        ".env", ".env.*",
        "**/*secret*", "**/*credential*", "**/*password*",
        "**/*.key", "**/*.pem",
        ".github/workflows/**",
        "Dockerfile", "docker-compose*.yml",
        "**/migrations/**",
    ],
    "ask": [
        "**/main.py", "main.py",
        "**/main.ts", "main.ts",
        "**/index.ts", "index.ts",
        "**/index.js", "index.js",
        "**/App.tsx", "App.tsx",
        "**/App.ts", "App.ts",
        "**/settings.py", "settings.py",
        "**/config.py", "config.py",
        "package.json", "pyproject.toml", "Cargo.toml", "go.mod",
    ],
    "free": [
        "**/*.test.py", "*.test.py",
        "**/*.test.ts", "*.test.ts",
        "**/*.test.js", "*.test.js",
        "**/*.spec.ts", "*.spec.ts",
        "**/*.spec.js", "*.spec.js",
        "**/test_*.py", "test_*.py",
        "**/tests/**",
        "docs/**", "*.md",
        "/tmp/**", "**/.cache/**",
        "**/fixtures/**", "**/snapshots/**",
    ],
    "notify": [
        "src/**", "app/**", "lib/**",
        "**/*.py", "**/*.ts", "**/*.js",
        "**/*.tsx", "**/*.jsx",
        "**/*.go", "**/*.rs",
    ],
}

# 爆炸半径阈值
_BLAST_NOTIFY_ABOVE = 3
_BLAST_ASK_ABOVE    = 7


# ---------------------------------------------------------------------------
# 边界检查器
# ---------------------------------------------------------------------------

def _matches_any(path: str, patterns: list[str]) -> bool:
    """
    Match path against glob patterns. Supports ** via pathlib.PurePosixPath.match(),
    which handles patterns like **/main.py, **/*.spec.ts correctly.
    Falls back to fnmatch for simple patterns.
    """
    from pathlib import PurePosixPath
    basename = os.path.basename(path)
    # Normalise Windows separators just in case
    norm = path.replace("\\", "/")
    try:
        pp = PurePosixPath(norm)
    except Exception:
        pp = None

    for pat in patterns:
        # pathlib.match handles ** and relative patterns
        if pp is not None:
            try:
                if pp.match(pat):
                    return True
            except Exception:
                pass
        # Plain fnmatch fallback (handles *.md, .env, etc.)
        if fnmatch.fnmatch(norm, pat) or fnmatch.fnmatch(basename, pat):
            return True
    return False


def _classify_file(path: str) -> BoundaryResult:
    """按 file_rules 优先级分类一个文件。"""
    for category in ("block", "ask", "free", "notify"):
        if _matches_any(path, _FILE_RULES[category]):
            return BoundaryResult(category if category != "free" else "allow")
    return BoundaryResult.NOTIFY  # 默认 notify


def check_boundary(
    operation: OperationType,
    permission_mode: PermissionMode,
    file_path: str = "",
    files_count: int = 1,
) -> BoundaryResult:
    """
    核心边界检查函数。

    返回 BoundaryResult：
      ALLOW  — 直接执行
      NOTIFY — 执行但告知用户
      ASK    — 停下来等用户批准
      BLOCK  — 硬性拒绝
    """
    # ── 0. 硬性禁区（任何模式都检查）─────────────────────────────────────
    if file_path and _matches_any(file_path, _HARD_BLOCK_PATTERNS):
        return BoundaryResult.BLOCK

    # ── 1. yolo 模式：除禁区外全部 ALLOW ─────────────────────────────────
    if permission_mode == PermissionMode.YOLO:
        return BoundaryResult.ALLOW

    # ── 2. manual 模式：读操作 ALLOW，其余 ASK ────────────────────────────
    if permission_mode == PermissionMode.MANUAL:
        if operation in (
            OperationType.READ, OperationType.GREP, OperationType.GLOB,
            OperationType.GIT_DIFF, OperationType.GIT_LOG, OperationType.GIT_STATUS,
        ):
            return BoundaryResult.ALLOW
        return BoundaryResult.ASK

    # ── 3. auto 模式：完整边界检查 ────────────────────────────────────────

    # 3a. 爆炸半径
    blast = BoundaryResult.ALLOW
    if files_count >= _BLAST_ASK_ABOVE:
        blast = BoundaryResult.ASK
    elif files_count >= _BLAST_NOTIFY_ABOVE:
        blast = BoundaryResult.NOTIFY

    if blast == BoundaryResult.ASK:
        return BoundaryResult.ASK

    # 3b. 操作类型规则
    op_rule = _OPERATION_RULES.get(operation, BoundaryResult.NOTIFY)

    if op_rule == BoundaryResult.BLOCK:
        return BoundaryResult.BLOCK
    if op_rule == BoundaryResult.ASK:
        return BoundaryResult.ASK
    if op_rule != "by_file_rule" and op_rule == BoundaryResult.ALLOW:
        # 操作是 allow，但爆炸半径可能是 notify
        return blast if blast != BoundaryResult.ALLOW else BoundaryResult.ALLOW

    # 3c. 文件规则（当操作是 by_file_rule 或 notify）
    if file_path:
        file_result = _classify_file(file_path)
        # 取操作规则和文件规则中更严格的
        severity_order = [
            BoundaryResult.ALLOW,
            BoundaryResult.NOTIFY,
            BoundaryResult.ASK,
            BoundaryResult.BLOCK,
        ]
        if op_rule == "by_file_rule":
            result = file_result
        else:
            # op_rule 是 NOTIFY，取 max(notify, file_result)
            idx_op   = severity_order.index(BoundaryResult.NOTIFY)
            idx_file = severity_order.index(file_result)
            result   = severity_order[max(idx_op, idx_file)]

        # 再和爆炸半径取 max
        idx_result = severity_order.index(result)
        idx_blast  = severity_order.index(blast)
        return severity_order[max(idx_result, idx_blast)]

    # 无文件路径时
    if op_rule == "by_file_rule":
        return BoundaryResult.NOTIFY
    return BoundaryResult(op_rule) if isinstance(op_rule, str) else op_rule


def get_boundary_message(
    result: BoundaryResult,
    operation: OperationType,
    file_path: str = "",
    permission_mode: PermissionMode = PermissionMode.AUTO,
) -> str:
    """生成对应 boundary result 的提示消息。"""
    loc = f" `{file_path}`" if file_path else ""
    op_name = operation.value.replace("_", " ")

    if result == BoundaryResult.NOTIFY:
        return f"→ {op_name}{loc}"

    if result == BoundaryResult.ASK:
        return (
            f"需要你批准：\n"
            f"  操作：{op_name}{loc}\n"
            f"  继续还是跳过？"
        )

    if result == BoundaryResult.BLOCK:
        return (
            f"[BLOCKED] {op_name}{loc} 触碰硬性禁区。\n"
            f"受保护文件（.env / 密钥 / CI配置）在任何模式下都不允许修改。"
        )

    return ""


# ---------------------------------------------------------------------------
# Plan Mode 状态机（原有，不变）
# ---------------------------------------------------------------------------

class PlanModeState(str, Enum):
    DEFAULT            = "default"
    PLAN               = "plan"
    AWAITING_APPROVAL  = "awaiting_approval"


@dataclass
class PlanModeContext:
    """每个 session 的完整状态：plan mode + 权限模式 + 执行追踪。"""
    mode: PlanModeState             = PlanModeState.DEFAULT
    permission_mode: PermissionMode = PermissionMode.AUTO
    plan_content: Optional[str]     = None
    question_for_user: Optional[str] = None
    # 执行追踪：用户批准后创建，记录每步完成状态（Trae PlanManager 移植）
    execution: Optional[dict]       = None   # PlanExecution.to_dict()

    def to_dict(self) -> dict:
        return {
            "mode":              self.mode.value,
            "permission_mode":   self.permission_mode.value,
            "plan_content":      self.plan_content,
            "question_for_user": self.question_for_user,
            "execution":         self.execution,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PlanModeContext":
        return cls(
            mode=PlanModeState(d.get("mode", "default")),
            permission_mode=PermissionMode(d.get("permission_mode", "auto")),
            plan_content=d.get("plan_content"),
            question_for_user=d.get("question_for_user"),
            execution=d.get("execution"),
        )


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

_BASE_SYSTEM = """You are an expert AI programming assistant. You think deeply before acting.
You always read and understand the codebase before making changes.
You prefer surgical, minimal changes over large rewrites."""

_YOLO_ADDENDUM = """
## CURRENT MODE: YOLO (Full Autonomy)

Act freely and efficiently. No need to ask for approval.
Hard blocks still apply: never touch .env, secrets, or CI configs.
Report what you did after completion."""

_AUTO_ADDENDUM = """
## CURRENT MODE: AUTO (Smart Boundary)

Check the boundary before each write operation:
- ALLOW  → proceed silently
- NOTIFY → proceed but say "→ modifying X..."
- ASK    → stop and ask the user before proceeding
- BLOCK  → refuse and explain why

Read operations are always free."""

_MANUAL_PLAN_ADDENDUM = """
## CURRENT MODE: PLAN MODE (Read-Only)

You MUST NOT write or edit any files. Explore only.
Tools allowed: Read, Grep, Glob, AskUserQuestion
When your plan is ready, call ExitPlanMode with the complete plan.

Plan must include: scope (files), numbered steps with verification,
risks, and estimated effort (small/medium/large)."""

_AWAITING_APPROVAL_ADDENDUM = """
## CURRENT MODE: AWAITING PLAN APPROVAL

Your plan has been submitted. Wait for the user's decision.
- Approved → start implementation
- Rejected → revise based on feedback"""


def build_system_prompt(
    mode: PlanModeState,
    permission_mode: PermissionMode = PermissionMode.AUTO,
) -> str:
    if mode == PlanModeState.PLAN:
        return _BASE_SYSTEM + _MANUAL_PLAN_ADDENDUM
    if mode == PlanModeState.AWAITING_APPROVAL:
        return _BASE_SYSTEM + _AWAITING_APPROVAL_ADDENDUM
    # DEFAULT mode — append permission mode context
    if permission_mode == PermissionMode.YOLO:
        return _BASE_SYSTEM + _YOLO_ADDENDUM
    if permission_mode == PermissionMode.AUTO:
        return _BASE_SYSTEM + _AUTO_ADDENDUM
    # MANUAL in default mode — shouldn't normally happen, but handle gracefully
    return _BASE_SYSTEM + _AUTO_ADDENDUM


# ---------------------------------------------------------------------------
# Tool filter (unchanged from v1)
# ---------------------------------------------------------------------------

_WRITE_TOOLS = {"FileWrite", "FileEdit", "Bash"}
_READ_TOOLS  = {"Read", "Grep", "Glob", "EnterPlanMode", "ExitPlanMode", "AskUserQuestion"}


def is_tool_allowed(tool_name: str, mode: PlanModeState) -> bool:
    if mode == PlanModeState.DEFAULT:
        return True
    if mode == PlanModeState.PLAN:
        return tool_name not in _WRITE_TOOLS
    return False


def get_blocked_message(tool_name: str, mode: PlanModeState) -> str:
    if mode == PlanModeState.PLAN:
        return (
            f"[BLOCKED] Tool '{tool_name}' is not allowed in Plan Mode. "
            "Plan Mode is read-only. Explore with Read/Grep/Glob, "
            "then call ExitPlanMode when ready."
        )
    return f"[BLOCKED] Tool '{tool_name}' is not allowed in mode '{mode.value}'."


# ---------------------------------------------------------------------------
# Trigger detection
# ---------------------------------------------------------------------------

_PLAN_MODE_KEYWORDS = [
    "implement", "add feature", "new feature", "refactor", "redesign",
    "migrate", "架构", "实现", "新功能", "重构", "添加功能", "设计",
    "multi-file", "multiple files", "系统", "system",
]

_SIMPLE_KEYWORDS = [
    "fix typo", "rename", "what is", "explain", "show me", "list",
    "typo", "describe", "which file", "where is",
]


def should_suggest_plan_mode(message: str) -> bool:
    lower = message.lower()
    if any(k in lower for k in _SIMPLE_KEYWORDS):
        return False
    return any(k in lower for k in _PLAN_MODE_KEYWORDS)
