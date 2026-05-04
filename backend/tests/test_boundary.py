"""
Tests for the three-tier boundary permission system.

Run with: pytest tests/test_boundary.py -v
"""

import pytest

from app.core.plan_mode import (
    BoundaryResult,
    OperationType,
    PermissionMode,
    PlanModeContext,
    PlanModeState,
    build_system_prompt,
    check_boundary,
    get_boundary_message,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def check(
    op: OperationType,
    mode: PermissionMode,
    path: str = "",
    n: int = 1,
) -> BoundaryResult:
    return check_boundary(op, mode, file_path=path, files_count=n)


# ---------------------------------------------------------------------------
# yolo 模式
# ---------------------------------------------------------------------------

class TestYoloMode:
    def test_read_is_allow(self):
        assert check(OperationType.READ, PermissionMode.YOLO) == BoundaryResult.ALLOW

    def test_modify_src_is_allow(self):
        assert check(OperationType.MODIFY, PermissionMode.YOLO, "src/auth.py") == BoundaryResult.ALLOW

    def test_delete_is_allow(self):
        assert check(OperationType.DELETE, PermissionMode.YOLO, "old.py") == BoundaryResult.ALLOW

    def test_git_push_is_allow(self):
        assert check(OperationType.GIT_PUSH, PermissionMode.YOLO) == BoundaryResult.ALLOW

    def test_install_package_is_allow(self):
        assert check(OperationType.INSTALL_PACKAGE, PermissionMode.YOLO) == BoundaryResult.ALLOW

    def test_env_file_is_block_even_in_yolo(self):
        assert check(OperationType.MODIFY, PermissionMode.YOLO, ".env") == BoundaryResult.BLOCK

    def test_secret_file_is_block_even_in_yolo(self):
        assert check(OperationType.MODIFY, PermissionMode.YOLO, "config/secret_key.py") == BoundaryResult.BLOCK

    def test_ci_workflow_is_block_even_in_yolo(self):
        assert check(OperationType.MODIFY, PermissionMode.YOLO, ".github/workflows/deploy.yml") == BoundaryResult.BLOCK

    def test_env_local_is_block(self):
        assert check(OperationType.MODIFY, PermissionMode.YOLO, ".env.local") == BoundaryResult.BLOCK

    def test_pem_key_is_block(self):
        assert check(OperationType.MODIFY, PermissionMode.YOLO, "certs/server.pem") == BoundaryResult.BLOCK


# ---------------------------------------------------------------------------
# manual 模式
# ---------------------------------------------------------------------------

class TestManualMode:
    def test_read_is_allow(self):
        assert check(OperationType.READ, PermissionMode.MANUAL) == BoundaryResult.ALLOW

    def test_grep_is_allow(self):
        assert check(OperationType.GREP, PermissionMode.MANUAL) == BoundaryResult.ALLOW

    def test_glob_is_allow(self):
        assert check(OperationType.GLOB, PermissionMode.MANUAL) == BoundaryResult.ALLOW

    def test_git_diff_is_allow(self):
        assert check(OperationType.GIT_DIFF, PermissionMode.MANUAL) == BoundaryResult.ALLOW

    def test_modify_is_ask(self):
        assert check(OperationType.MODIFY, PermissionMode.MANUAL, "src/main.py") == BoundaryResult.ASK

    def test_delete_is_ask(self):
        assert check(OperationType.DELETE, PermissionMode.MANUAL, "old.py") == BoundaryResult.ASK

    def test_create_new_is_ask(self):
        assert check(OperationType.CREATE_NEW, PermissionMode.MANUAL) == BoundaryResult.ASK

    def test_git_commit_is_ask(self):
        assert check(OperationType.GIT_COMMIT, PermissionMode.MANUAL) == BoundaryResult.ASK

    def test_env_file_is_block_even_in_manual(self):
        assert check(OperationType.MODIFY, PermissionMode.MANUAL, ".env") == BoundaryResult.BLOCK


# ---------------------------------------------------------------------------
# auto 模式 — 操作类型规则
# ---------------------------------------------------------------------------

class TestAutoModeOperations:
    def test_read_is_allow(self):
        assert check(OperationType.READ, PermissionMode.AUTO) == BoundaryResult.ALLOW

    def test_grep_is_allow(self):
        assert check(OperationType.GREP, PermissionMode.AUTO) == BoundaryResult.ALLOW

    def test_glob_is_allow(self):
        assert check(OperationType.GLOB, PermissionMode.AUTO) == BoundaryResult.ALLOW

    def test_create_new_is_allow(self):
        assert check(OperationType.CREATE_NEW, PermissionMode.AUTO) == BoundaryResult.ALLOW

    def test_run_test_is_allow(self):
        assert check(OperationType.RUN_TEST, PermissionMode.AUTO) == BoundaryResult.ALLOW

    def test_git_diff_is_allow(self):
        assert check(OperationType.GIT_DIFF, PermissionMode.AUTO) == BoundaryResult.ALLOW

    def test_run_command_is_notify(self):
        assert check(OperationType.RUN_COMMAND, PermissionMode.AUTO) == BoundaryResult.NOTIFY

    def test_git_add_is_notify(self):
        assert check(OperationType.GIT_ADD, PermissionMode.AUTO) == BoundaryResult.NOTIFY

    def test_git_commit_is_notify(self):
        assert check(OperationType.GIT_COMMIT, PermissionMode.AUTO) == BoundaryResult.NOTIFY

    def test_git_push_is_ask(self):
        assert check(OperationType.GIT_PUSH, PermissionMode.AUTO) == BoundaryResult.ASK

    def test_delete_is_ask(self):
        assert check(OperationType.DELETE, PermissionMode.AUTO) == BoundaryResult.ASK

    def test_install_package_is_ask(self):
        assert check(OperationType.INSTALL_PACKAGE, PermissionMode.AUTO) == BoundaryResult.ASK

    def test_network_request_is_ask(self):
        assert check(OperationType.NETWORK_REQUEST, PermissionMode.AUTO) == BoundaryResult.ASK


# ---------------------------------------------------------------------------
# auto 模式 — 文件分类规则
# ---------------------------------------------------------------------------

class TestAutoModeFileRules:
    # 禁区文件
    def test_env_is_block(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, ".env") == BoundaryResult.BLOCK

    def test_env_local_is_block(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, ".env.local") == BoundaryResult.BLOCK

    def test_secret_file_is_block(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "db_secret_key.py") == BoundaryResult.BLOCK

    def test_github_workflow_is_block(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, ".github/workflows/ci.yml") == BoundaryResult.BLOCK

    def test_pem_is_block(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "ssl/server.pem") == BoundaryResult.BLOCK

    # 审批区文件
    def test_main_py_is_ask(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "main.py") == BoundaryResult.ASK

    def test_index_ts_is_ask(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "index.ts") == BoundaryResult.ASK

    def test_package_json_is_ask(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "package.json") == BoundaryResult.ASK

    def test_settings_py_is_ask(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "settings.py") == BoundaryResult.ASK

    # 自由区文件
    def test_test_file_is_allow(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "tests/test_auth.py") == BoundaryResult.ALLOW

    def test_spec_file_is_allow(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "auth.spec.ts") == BoundaryResult.ALLOW

    def test_pytest_file_is_allow(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "test_models.py") == BoundaryResult.ALLOW

    def test_markdown_is_allow(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "README.md") == BoundaryResult.ALLOW

    def test_docs_dir_is_allow(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "docs/guide.md") == BoundaryResult.ALLOW

    # 通知区文件
    def test_src_file_is_notify(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "src/auth.py") == BoundaryResult.NOTIFY

    def test_app_file_is_notify(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "app/models.py") == BoundaryResult.NOTIFY

    def test_lib_ts_is_notify(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "lib/utils.ts") == BoundaryResult.NOTIFY


# ---------------------------------------------------------------------------
# auto 模式 — 爆炸半径
# ---------------------------------------------------------------------------

class TestBlastRadius:
    def test_1_file_follows_file_rule(self):
        # 1 个文件，src 目录 → notify
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "src/a.py", n=1) == BoundaryResult.NOTIFY

    def test_3_files_upgrades_to_notify(self):
        # 3 个文件，即使文件本身是 free → 至少 notify
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "test_a.py", n=3) == BoundaryResult.NOTIFY

    def test_7_files_upgrades_to_ask(self):
        # 7 个文件，无论文件分类 → ask
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "test_a.py", n=7) == BoundaryResult.ASK

    def test_10_files_is_ask(self):
        assert check(OperationType.MODIFY, PermissionMode.AUTO, "src/a.py", n=10) == BoundaryResult.ASK

    def test_blast_radius_does_not_override_block(self):
        # 就算只有 1 个文件，禁区依然是 block
        assert check(OperationType.MODIFY, PermissionMode.AUTO, ".env", n=1) == BoundaryResult.BLOCK


# ---------------------------------------------------------------------------
# PlanModeContext 序列化（含权限模式）
# ---------------------------------------------------------------------------

class TestPlanModeContextWithPermission:
    def test_default_permission_is_auto(self):
        ctx = PlanModeContext()
        assert ctx.permission_mode == PermissionMode.AUTO

    def test_roundtrip_yolo(self):
        ctx = PlanModeContext(permission_mode=PermissionMode.YOLO)
        restored = PlanModeContext.from_dict(ctx.to_dict())
        assert restored.permission_mode == PermissionMode.YOLO

    def test_roundtrip_manual(self):
        ctx = PlanModeContext(permission_mode=PermissionMode.MANUAL)
        restored = PlanModeContext.from_dict(ctx.to_dict())
        assert restored.permission_mode == PermissionMode.MANUAL

    def test_roundtrip_full_state(self):
        ctx = PlanModeContext(
            mode=PlanModeState.PLAN,
            permission_mode=PermissionMode.AUTO,
            plan_content="my plan",
            question_for_user="which db?",
        )
        restored = PlanModeContext.from_dict(ctx.to_dict())
        assert restored.mode == PlanModeState.PLAN
        assert restored.permission_mode == PermissionMode.AUTO
        assert restored.plan_content == "my plan"
        assert restored.question_for_user == "which db?"


# ---------------------------------------------------------------------------
# System prompt 包含模式信息
# ---------------------------------------------------------------------------

class TestSystemPromptWithMode:
    def test_yolo_prompt_mentions_autonomy(self):
        prompt = build_system_prompt(PlanModeState.DEFAULT, PermissionMode.YOLO)
        assert "YOLO" in prompt or "Autonomy" in prompt or "freely" in prompt.lower()

    def test_auto_prompt_mentions_boundary(self):
        prompt = build_system_prompt(PlanModeState.DEFAULT, PermissionMode.AUTO)
        assert "boundary" in prompt.lower() or "NOTIFY" in prompt or "ASK" in prompt

    def test_plan_mode_prompt_unchanged(self):
        prompt = build_system_prompt(PlanModeState.PLAN, PermissionMode.YOLO)
        assert "Read-Only" in prompt or "PLAN MODE" in prompt

    def test_awaiting_approval_prompt_unchanged(self):
        prompt = build_system_prompt(PlanModeState.AWAITING_APPROVAL, PermissionMode.YOLO)
        assert "APPROVAL" in prompt or "Approved" in prompt


# ---------------------------------------------------------------------------
# 边界消息格式
# ---------------------------------------------------------------------------

class TestBoundaryMessages:
    def test_notify_message_has_arrow(self):
        msg = get_boundary_message(BoundaryResult.NOTIFY, OperationType.MODIFY, "src/auth.py")
        assert "→" in msg
        assert "src/auth.py" in msg

    def test_ask_message_asks_for_approval(self):
        msg = get_boundary_message(BoundaryResult.ASK, OperationType.GIT_PUSH)
        assert "批准" in msg or "approve" in msg.lower()

    def test_block_message_mentions_protected(self):
        msg = get_boundary_message(BoundaryResult.BLOCK, OperationType.MODIFY, ".env")
        assert "BLOCKED" in msg
        assert ".env" in msg

    def test_allow_message_is_empty(self):
        msg = get_boundary_message(BoundaryResult.ALLOW, OperationType.READ)
        assert msg == ""
