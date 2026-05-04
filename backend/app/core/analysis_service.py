"""
AnalysisService — 移植自 Trae 的 package/dist/analysis/

提供结构化分析能力，在 Plan Mode 中生成高质量计划：
  - break_down_task()       任务分解（带优先级/时间估算/依赖）
  - reflect_on_plan()       计划反思（找漏洞/给改进建议）
  - reflect_on_execution()  执行后复盘
  - comprehensive_analyze() 5步递进分析（深度→分解→头脑风暴→摘要→反思）

与我们系统的集成点：
  - ExitPlanMode 调用 reflect_on_plan() 在提交审批前自动优化
  - plan_decision(approved=True) 后，step tracking 追踪每步
  - 执行完成后 reflect_on_execution() 复盘
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from app.models.adapters import ModelAdapter


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class PlanStep:
    description: str
    priority: str = "medium"          # high / medium / low
    estimated_minutes: int = 0
    dependencies: list[str] = field(default_factory=list)
    step_id: str = ""


@dataclass
class TaskBreakdown:
    goal: str
    steps: list[PlanStep]
    estimated_effort: str = ""
    complexity: str = "medium"        # low / medium / high
    dependencies: list[dict] = field(default_factory=list)


@dataclass
class PlanImprovement:
    issues: list[str]
    suggestions: list[str]
    revised_steps: Optional[list[str]] = None
    confidence: float = 0.7
    risks: list[str] = field(default_factory=list)


@dataclass
class ExecutionReflection:
    review: str
    improvements: list[str]
    alternative_approaches: list[str]
    lessons_learned: list[str]


@dataclass
class ComprehensiveAnalysis:
    original_query: str
    deep_analysis: dict
    task_breakdown: TaskBreakdown
    brainstorming: dict
    summarization: dict
    reflection: PlanImprovement
    final_recommendation: dict


# ---------------------------------------------------------------------------
# Prompts（直接移植自 Trae 的 prompts.js）
# ---------------------------------------------------------------------------

_SYSTEM = """
你是一个专业的智能分析助手，具备卓越的分析能力。

核心能力：
1. 深度分析：从复杂文本中提取关键信息、识别模式和趋势
2. 任务分解：将复杂任务分解为清晰、可执行的步骤
3. 逻辑推理：识别潜在问题、风险和优化机会
4. 结构化输出：以清晰、专业的格式呈现结果
5. 反思优化：回顾和改进已有计划

输出要求：
- 使用 Markdown 格式，结构清晰
- 对于 JSON 输出场景，确保格式正确，只输出 JSON，不要加额外说明
""".strip()

_TASK_BREAKDOWN_PROMPT = """
请将以下任务分解为详细的执行步骤：

任务：{task}

要求：
1. 步骤按逻辑顺序排列，每步有明确目标
2. 描述具体行动，避免模糊表述
3. 识别步骤间的依赖关系
4. 估算每步所需时间（分钟）
5. 设置优先级（high/medium/low）

只输出如下 JSON，不要其他内容：
{{
  "goal": "原始任务目标",
  "steps": [
    {{
      "id": "step_1",
      "description": "步骤描述",
      "estimatedMinutes": 30,
      "priority": "high",
      "dependencies": []
    }}
  ],
  "dependencies": [],
  "estimatedEffort": "约X小时",
  "complexity": "medium"
}}
""".strip()

_REFLECT_ON_PLAN_PROMPT = """
请回顾以下计划并提供改进建议：

计划目标：{goal}

当前步骤：
{steps}

执行记录（如有）：
{history}

反思维度：
1. 步骤完整性：是否有遗漏？
2. 逻辑顺序：顺序是否合理？
3. 风险识别：潜在风险有哪些？
4. 优化建议：如何改进？

只输出如下 JSON：
{{
  "issues": ["问题1", "问题2"],
  "suggestions": ["建议1", "建议2"],
  "revisedSteps": ["修订步骤1", "修订步骤2"],
  "risks": ["风险1"],
  "confidence": 0.8
}}
""".strip()

_REFLECT_ON_EXECUTION_PROMPT = """
请分析以下计划执行情况：

计划目标：{goal}

步骤记录：
{steps}

执行结果：
{records}

分析维度：
1. 执行效果评估
2. 偏差分析
3. 经验教训总结
4. 未来改进建议

只输出如下 JSON：
{{
  "review": "执行回顾",
  "improvements": ["改进点1"],
  "alternativeApproaches": ["替代方案1"],
  "lessonsLearned": ["经验教训1"]
}}
""".strip()

_COMPREHENSIVE_PROMPT = """
请对以下问题进行5步递进分析：

问题：{query}

## 第一步：深度分析
理解问题本质、背景、关键要素、约束条件。

## 第二步：任务分解
分阶段拆解解决方案（3-4个阶段），含时间和复杂度估算。

## 第三步：头脑风暴
针对每个阶段探索多种实现方案，给出优先级排序和最佳方案。

## 第四步：摘要
提炼核心洞见，关键发现，明确结论。

## 第五步：反思优化
识别潜在风险、成功关键因素、改进建议。

只输出如下 JSON（字段必须完整）：
{{
  "deepAnalysis": {{
    "summary": "",
    "keyPoints": [],
    "insights": [],
    "recommendations": [],
    "complexity": "medium"
  }},
  "taskBreakdown": {{
    "goal": "",
    "phases": [
      {{
        "name": "",
        "steps": [{{"description": "", "estimatedMinutes": 30, "priority": "high"}}]
      }}
    ],
    "estimatedEffort": "",
    "complexity": "medium"
  }},
  "brainstorming": {{
    "ideas": [],
    "prioritizedIdeas": [{{"idea": "", "score": 8, "reason": ""}}],
    "bestOption": "",
    "rationale": ""
  }},
  "summarization": {{
    "title": "",
    "abstract": "",
    "keyFindings": [],
    "conclusion": ""
  }},
  "reflection": {{
    "issues": [],
    "suggestions": [],
    "risks": [],
    "successFactors": []
  }},
  "finalRecommendation": {{
    "action": "",
    "reasoning": "",
    "expectedOutcome": "",
    "confidence": 0.85
  }}
}}
""".strip()


# ---------------------------------------------------------------------------
# AnalysisService
# ---------------------------------------------------------------------------

class AnalysisService:
    """
    结构化分析服务。

    adapter: 任意 ModelAdapter（AnthropicAdapter 等）
    model:   模型 ID，默认与 agent 保持一致
    """

    def __init__(self, adapter: "ModelAdapter", model: str) -> None:
        self._adapter = adapter
        self._model = model

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    async def break_down_task(self, task: str) -> TaskBreakdown:
        """将任务分解为带优先级和时间估算的步骤列表。"""
        prompt = _TASK_BREAKDOWN_PROMPT.format(task=task)
        raw = await self._call(prompt)
        data = self._parse_json(raw, {
            "goal": task,
            "steps": [],
            "estimatedEffort": "未知",
            "complexity": "medium",
            "dependencies": [],
        })
        steps = [
            PlanStep(
                description=s.get("description", ""),
                priority=s.get("priority", "medium"),
                estimated_minutes=s.get("estimatedMinutes", 0),
                dependencies=s.get("dependencies", []),
                step_id=s.get("id", f"step_{i+1}"),
            )
            for i, s in enumerate(data.get("steps", []))
        ]
        return TaskBreakdown(
            goal=data.get("goal", task),
            steps=steps,
            estimated_effort=data.get("estimatedEffort", ""),
            complexity=data.get("complexity", "medium"),
            dependencies=data.get("dependencies", []),
        )

    async def reflect_on_plan(
        self,
        goal: str,
        steps: list[str],
        execution_history: Optional[list[dict]] = None,
    ) -> PlanImprovement:
        """反思计划，找出漏洞并给出改进建议。"""
        steps_str = "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
        history_str = "无"
        if execution_history:
            history_str = "\n".join(
                f"{r.get('stepId', '?')}: {'成功' if r.get('success') else '失败'}"
                for r in execution_history
            )
        prompt = _REFLECT_ON_PLAN_PROMPT.format(
            goal=goal, steps=steps_str, history=history_str
        )
        raw = await self._call(prompt)
        data = self._parse_json(raw, {
            "issues": [], "suggestions": [], "confidence": 0.7,
            "revisedSteps": None, "risks": [],
        })
        return PlanImprovement(
            issues=data.get("issues", []),
            suggestions=data.get("suggestions", []),
            revised_steps=data.get("revisedSteps"),
            confidence=float(data.get("confidence", 0.7)),
            risks=data.get("risks", []),
        )

    async def reflect_on_execution(
        self,
        goal: str,
        steps: list[str],
        execution_records: list[dict],
    ) -> ExecutionReflection:
        """执行完成后复盘，提炼经验教训。"""
        steps_str = "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
        records_str = "\n".join(
            f"{r.get('stepId', '?')}: {'成功' if r.get('success') else '失败'} - {r.get('error', '完成')}"
            for r in execution_records
        )
        prompt = _REFLECT_ON_EXECUTION_PROMPT.format(
            goal=goal, steps=steps_str, records=records_str
        )
        raw = await self._call(prompt)
        data = self._parse_json(raw, {
            "review": "", "improvements": [],
            "alternativeApproaches": [], "lessonsLearned": [],
        })
        return ExecutionReflection(
            review=data.get("review", ""),
            improvements=data.get("improvements", []),
            alternative_approaches=data.get("alternativeApproaches", []),
            lessons_learned=data.get("lessonsLearned", []),
        )

    async def comprehensive_analyze(self, query: str) -> ComprehensiveAnalysis:
        """5步递进综合分析：深度→分解→头脑风暴→摘要→反思。"""
        prompt = _COMPREHENSIVE_PROMPT.format(query=query)
        raw = await self._call(prompt)
        data = self._parse_json(raw, {})

        tb_data = data.get("taskBreakdown", {})
        steps: list[PlanStep] = []
        for phase in tb_data.get("phases", []):
            for s in phase.get("steps", []):
                steps.append(PlanStep(
                    description=s.get("description", ""),
                    priority=s.get("priority", "medium"),
                    estimated_minutes=s.get("estimatedMinutes", 0),
                ))

        refl = data.get("reflection", {})

        return ComprehensiveAnalysis(
            original_query=query,
            deep_analysis=data.get("deepAnalysis", {}),
            task_breakdown=TaskBreakdown(
                goal=tb_data.get("goal", query),
                steps=steps,
                estimated_effort=tb_data.get("estimatedEffort", ""),
                complexity=tb_data.get("complexity", "medium"),
            ),
            brainstorming=data.get("brainstorming", {}),
            summarization=data.get("summarization", {}),
            reflection=PlanImprovement(
                issues=refl.get("issues", []),
                suggestions=refl.get("suggestions", []),
                risks=refl.get("risks", []),
            ),
            final_recommendation=data.get("finalRecommendation", {}),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _call(self, user_prompt: str) -> str:
        """Single model call with analysis system prompt."""
        from app.models.adapters import AgentResponse
        response: AgentResponse = await self._adapter.generate_response(
            messages=[{"role": "user", "content": user_prompt}],
            tools=[],
            model=self._model,
            system=_SYSTEM,
        )
        return response.text

    @staticmethod
    def _parse_json(text: str, default: Any) -> Any:
        """Extract and parse the first JSON object from model output."""
        # Try to find ```json block first
        code_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if code_match:
            text = code_match.group(1).strip()

        # Find first {...} block
        brace_match = re.search(r"\{[\s\S]*\}", text)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        # Try the whole thing
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            return default


# ---------------------------------------------------------------------------
# Plan formatter: convert analysis output to human-readable plan
# ---------------------------------------------------------------------------

def format_smart_plan(breakdown: TaskBreakdown, improvement: PlanImprovement) -> str:
    """
    将 TaskBreakdown + PlanImprovement 格式化为我们的标准计划 Markdown。
    供 ExitPlanMode 使用。
    """
    lines: list[str] = ["## 实现计划（AI 智能生成）", ""]

    # 概述
    lines += [
        f"**目标**：{breakdown.goal}",
        f"**复杂度**：{breakdown.complexity}",
        f"**预估工作量**：{breakdown.estimated_effort or '未知'}",
        "",
    ]

    # 步骤表
    lines += ["### 实现步骤", ""]
    lines += ["| # | 步骤 | 优先级 | 预估时间 |", "|---|------|--------|----------|"]
    for i, step in enumerate(breakdown.steps):
        priority_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(step.priority, "•")
        time_str = f"{step.estimated_minutes}分钟" if step.estimated_minutes else "-"
        lines.append(f"| {i+1} | {step.description} | {priority_icon} {step.priority} | {time_str} |")
    lines.append("")

    # 反思发现的问题
    if improvement.issues:
        lines += ["### ⚠️ 注意事项（AI 反思发现）", ""]
        for issue in improvement.issues:
            lines.append(f"- {issue}")
        lines.append("")

    # 风险
    if improvement.risks:
        lines += ["### 风险", ""]
        for risk in improvement.risks:
            lines.append(f"- {risk}")
        lines.append("")

    # 改进建议
    if improvement.suggestions:
        lines += ["### 优化建议", ""]
        for s in improvement.suggestions:
            lines.append(f"- {s}")
        lines.append("")

    return "\n".join(lines)
