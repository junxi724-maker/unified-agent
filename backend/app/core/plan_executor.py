"""
PlanExecutor — 移植自 Trae 的 PlanManager 步骤追踪能力。

在用户批准计划后，追踪每个步骤的执行状态：
  - 开始 / 完成 / 失败各步骤
  - 记录时间戳
  - 计算整体进度
  - 保存执行记录供 reflectOnExecution 使用

与 PlanModeContext 的关系：
  - PlanModeContext.execution 保存 PlanExecution 实例
  - agent.plan_decision(approved=True) 时自动创建 PlanExecution
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class StepStatus(str, Enum):
    PENDING    = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED  = "completed"
    FAILED     = "failed"
    SKIPPED    = "skipped"


@dataclass
class ExecutionStep:
    step_id: str
    description: str
    priority: str = "medium"
    estimated_minutes: int = 0
    status: StepStatus = StepStatus.PENDING
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error: Optional[str] = None

    # --- serialization ---
    def to_dict(self) -> dict:
        return {
            "step_id":           self.step_id,
            "description":       self.description,
            "priority":          self.priority,
            "estimated_minutes": self.estimated_minutes,
            "status":            self.status.value,
            "started_at":        self.started_at,
            "completed_at":      self.completed_at,
            "error":             self.error,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExecutionStep":
        return cls(
            step_id=d["step_id"],
            description=d["description"],
            priority=d.get("priority", "medium"),
            estimated_minutes=d.get("estimated_minutes", 0),
            status=StepStatus(d.get("status", "pending")),
            started_at=d.get("started_at"),
            completed_at=d.get("completed_at"),
            error=d.get("error"),
        )


@dataclass
class PlanExecution:
    """
    追踪一个已批准计划的执行状态。
    存储在 PlanModeContext.execution 中，随会话持久化。
    """
    goal: str
    steps: list[ExecutionStep] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None

    # --- step operations ---

    def start_step(self, index: int) -> Optional[ExecutionStep]:
        if not (0 <= index < len(self.steps)):
            return None
        step = self.steps[index]
        step.status = StepStatus.IN_PROGRESS
        step.started_at = time.time()
        return step

    def complete_step(self, index: int, error: Optional[str] = None) -> Optional[ExecutionStep]:
        if not (0 <= index < len(self.steps)):
            return None
        step = self.steps[index]
        step.status = StepStatus.FAILED if error else StepStatus.COMPLETED
        step.completed_at = time.time()
        step.error = error
        # Auto-mark execution as completed if all steps done
        if all(s.status in (StepStatus.COMPLETED, StepStatus.FAILED, StepStatus.SKIPPED)
               for s in self.steps):
            self.completed_at = time.time()
        return step

    def skip_step(self, index: int) -> Optional[ExecutionStep]:
        if not (0 <= index < len(self.steps)):
            return None
        self.steps[index].status = StepStatus.SKIPPED
        return self.steps[index]

    def get_next_step(self) -> Optional[tuple[int, ExecutionStep]]:
        """返回下一个 PENDING 步骤的 (index, step)。"""
        for i, step in enumerate(self.steps):
            if step.status == StepStatus.PENDING:
                return (i, step)
        return None

    def get_progress(self) -> int:
        """返回完成百分比 0-100。"""
        if not self.steps:
            return 0
        done = sum(
            1 for s in self.steps
            if s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
        )
        return int(done / len(self.steps) * 100)

    def get_execution_records(self) -> list[dict]:
        """返回可供 reflectOnExecution 使用的执行记录。"""
        return [
            {
                "stepId":               s.step_id,
                "description":          s.description,
                "success":              s.status == StepStatus.COMPLETED,
                "error":                s.error,
                "actualDurationMinutes": round(
                    (s.completed_at - s.started_at) / 60, 1
                ) if s.started_at and s.completed_at else None,
            }
            for s in self.steps
            if s.status in (StepStatus.COMPLETED, StepStatus.FAILED)
        ]

    def summary(self) -> str:
        """返回当前执行状态的文字摘要。"""
        total = len(self.steps)
        done = sum(1 for s in self.steps if s.status == StepStatus.COMPLETED)
        failed = sum(1 for s in self.steps if s.status == StepStatus.FAILED)
        pending = sum(1 for s in self.steps if s.status == StepStatus.PENDING)
        progress = self.get_progress()

        lines = [
            f"进度：{progress}%（{done}/{total} 步完成）",
        ]
        if failed:
            lines.append(f"失败：{failed} 步")
        next_item = self.get_next_step()
        if next_item:
            _, step = next_item
            lines.append(f"下一步：{step.description}")
        return "\n".join(lines)

    # --- serialization ---

    def to_dict(self) -> dict:
        return {
            "goal":         self.goal,
            "steps":        [s.to_dict() for s in self.steps],
            "created_at":   self.created_at,
            "completed_at": self.completed_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PlanExecution":
        obj = cls(
            goal=d.get("goal", ""),
            steps=[ExecutionStep.from_dict(s) for s in d.get("steps", [])],
            created_at=d.get("created_at", time.time()),
            completed_at=d.get("completed_at"),
        )
        return obj

    @classmethod
    def from_plan_steps(cls, goal: str, steps: list[str]) -> "PlanExecution":
        """从文本步骤列表创建执行追踪器。"""
        return cls(
            goal=goal,
            steps=[
                ExecutionStep(
                    step_id=f"step_{i+1}",
                    description=s.strip(),
                )
                for i, s in enumerate(steps)
                if s.strip()
            ],
        )
