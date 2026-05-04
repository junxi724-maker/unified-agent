"""
ContextManager: session history + plan mode state, persisted to disk.

Each session is stored as two files:
  data/sessions/<id>.json      – conversation history
  data/sessions/<id>.plan.json – plan mode context
"""

from __future__ import annotations

import json
import os
from typing import Optional

from app.core.config import settings


class ContextManager:

    def __init__(self, data_dir: Optional[str] = None) -> None:
        base = data_dir or settings.DATA_DIR
        self._sessions_dir = os.path.join(base, "sessions")
        os.makedirs(self._sessions_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def get_session_history(self, session_id: str) -> list[dict]:
        path = self._history_path(session_id)
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_session_history(self, session_id: str, history: list[dict]) -> None:
        path = self._history_path(session_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Plan Mode context
    # ------------------------------------------------------------------

    def get_plan_mode_context(self, session_id: str):
        from app.core.plan_mode import PlanModeContext
        path = self._plan_path(session_id)
        if not os.path.exists(path):
            return PlanModeContext()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return PlanModeContext.from_dict(data)

    def save_plan_mode_context(self, session_id: str, ctx) -> None:
        path = self._plan_path(session_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(ctx.to_dict(), f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Session listing / deletion
    # ------------------------------------------------------------------

    def list_sessions(self) -> list[dict]:
        sessions = []
        for fname in os.listdir(self._sessions_dir):
            if not fname.endswith(".json") or fname.endswith(".plan.json"):
                continue
            sid = fname[:-5]
            history = self.get_session_history(sid)
            if not history:
                continue
            first_user = next(
                (m["content"] for m in history if m["role"] == "user"), ""
            )
            if isinstance(first_user, list):
                first_user = str(first_user)
            sessions.append({
                "session_id": sid,
                "message_count": len(history),
                "first_message": str(first_user)[:120],
            })
        return sessions

    def get_session(self, session_id: str) -> Optional[dict]:
        history = self.get_session_history(session_id)
        if not history:
            return None
        plan_ctx = self.get_plan_mode_context(session_id)
        return {
            "session_id": session_id,
            "history": history,
            "message_count": len(history),
            "plan_mode": plan_ctx.to_dict(),
        }

    def delete_session(self, session_id: str) -> None:
        for path in [self._history_path(session_id), self._plan_path(session_id)]:
            if os.path.exists(path):
                os.remove(path)

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    def _history_path(self, session_id: str) -> str:
        return os.path.join(self._sessions_dir, f"{session_id}.json")

    def _plan_path(self, session_id: str) -> str:
        return os.path.join(self._sessions_dir, f"{session_id}.plan.json")
