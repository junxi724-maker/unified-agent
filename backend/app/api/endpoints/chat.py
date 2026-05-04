"""
Chat API endpoints.

POST /chat/send         – send a message, get a response (or plan approval prompt)
POST /chat/plan-decision – approve or reject a plan
GET  /chat/sessions     – list sessions
GET  /chat/session/{id} – get session detail
DELETE /chat/session/{id} – delete session
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.core.agent import AIAgent, AgentResult
from app.core.context import ContextManager
from app.core.plan_mode import PlanModeContext, PlanModeState

router = APIRouter()

# ---------------------------------------------------------------------------
# Singleton agent (shared across requests so session state is consistent)
# ---------------------------------------------------------------------------

_agent: Optional[AIAgent] = None


def get_agent() -> AIAgent:
    global _agent
    if _agent is None:
        import os
        _agent = AIAgent(
            default_model=os.getenv("DEFAULT_MODEL", "claude-sonnet-4-6"),
            working_dir=os.getenv("AGENT_WORKING_DIR", "."),
        )
    return _agent


def get_context_manager() -> ContextManager:
    return ContextManager()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    model: Optional[str] = None
    mode: Optional[str] = None  # "plan" to force plan mode


class PlanDecisionRequest(BaseModel):
    session_id: str
    approved: bool
    feedback: Optional[str] = ""
    model: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    status: str        # "done" | "plan_approval_required" | "question_for_user"
    text: str
    plan: Optional[str] = None
    question: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/send", response_model=ChatResponse)
async def send_message(
    request: ChatRequest,
    agent: AIAgent = Depends(get_agent),
) -> ChatResponse:
    """
    Send a message to the agent.

    Response status:
    - "done"                   → text contains the assistant reply
    - "plan_approval_required" → plan field contains the plan; call /plan-decision next
    - "question_for_user"      → question field contains the clarification needed
    """
    try:
        sid = request.session_id or "default"
        if request.mode == "plan":
            plan_ctx = agent._ctx.get_plan_mode_context(sid)
            plan_ctx.mode = PlanModeState.PLAN
            agent._ctx.save_plan_mode_context(sid, plan_ctx)

        result: AgentResult = await agent.process_message(
            message=request.message,
            session_id=sid,
            model=request.model,
        )
        return _to_response(result)
    except EnvironmentError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/plan-decision", response_model=ChatResponse)
async def plan_decision(
    request: PlanDecisionRequest,
    agent: AIAgent = Depends(get_agent),
) -> ChatResponse:
    """
    Approve or reject the agent's plan.

    - approved=true  → agent starts implementation
    - approved=false → agent revises the plan (feedback is optional but helpful)
    """
    try:
        result: AgentResult = await agent.plan_decision(
            session_id=request.session_id,
            approved=request.approved,
            feedback=request.feedback or "",
            model=request.model,
        )
        return _to_response(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions")
async def list_sessions(
    ctx: ContextManager = Depends(get_context_manager),
):
    return {"sessions": ctx.list_sessions()}


@router.get("/session/{session_id}")
async def get_session(
    session_id: str,
    ctx: ContextManager = Depends(get_context_manager),
):
    session = ctx.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.delete("/session/{session_id}")
async def delete_session(
    session_id: str,
    ctx: ContextManager = Depends(get_context_manager),
):
    ctx.delete_session(session_id)
    return {"message": "Session deleted"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_response(result: AgentResult) -> ChatResponse:
    return ChatResponse(
        session_id=result.session_id,
        status=result.status,
        text=result.text,
        plan=result.plan,
        question=result.question,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
