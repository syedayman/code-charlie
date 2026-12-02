"""
Chat memory for the Code Charlie agent, stored through Supabase's HTTPS API.

One row per chat in `code_charlie_streamlit_chat_state` holds the latest
graph state as JSON (messages + scope/clarification/rag fields). The app
never opens a direct Postgres connection: reads and writes go through the
same service-role `supabase-py` client used for retrieval and the sidebar.

Replaces the old LangGraph PostgresSaver checkpointer, which needed a
direct database connection (DATABASE_URL).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional

from langchain_core.messages import messages_from_dict, messages_to_dict
from langgraph.graph.message import add_messages

from core.supabase_client import get_supabase_client

logger = logging.getLogger(__name__)

TABLE_NAME = "code_charlie_streamlit_chat_state"


def _json_safe(value: Any) -> Any:
    """Round-trip through JSON so anything odd (datetimes, sets) becomes
    plain JSON instead of failing the save."""
    return json.loads(json.dumps(value, default=str))


def serialize_state(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Graph state -> JSON-ready dict. Messages keep their ids and metadata."""
    out: Dict[str, Any] = {}
    for key, value in state.items():
        if key == "messages":
            # add_messages converts plain dicts to LangChain messages and
            # assigns ids, exactly as the graph does.
            out[key] = messages_to_dict(add_messages([], list(value or [])))
        else:
            out[key] = _json_safe(value)
    return out


def deserialize_state(data: Mapping[str, Any]) -> Dict[str, Any]:
    """JSON dict from the table -> graph state."""
    state = dict(data)
    state["messages"] = messages_from_dict(state.get("messages") or [])
    return state


def load_state(session_id: str) -> Optional[Dict[str, Any]]:
    """Return the saved state for a chat, or None if it has none yet."""
    supabase = get_supabase_client()
    result = (
        supabase.table(TABLE_NAME)
        .select("state")
        .eq("session_id", session_id)
        .limit(1)
        .execute()
    )
    if not result.data:
        return None
    return deserialize_state(result.data[0]["state"])


def save_state(session_id: str, state: Mapping[str, Any]) -> None:
    """Insert or replace the saved state for a chat."""
    supabase = get_supabase_client()
    supabase.table(TABLE_NAME).upsert(
        {
            "session_id": session_id,
            "state": serialize_state(state),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        on_conflict="session_id",
    ).execute()
