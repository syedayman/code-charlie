-- Migration 002: code_charlie_streamlit_chat_state
--
-- Chat memory for the standalone Streamlit Code Charlie app, read and
-- written through Supabase's HTTPS API (service-role key). Replaces the
-- LangGraph PostgresSaver checkpoints, which needed a direct Postgres
-- connection (DATABASE_URL) from Streamlit Cloud.
--
-- One row per chat: the latest graph state as JSON (messages plus
-- scope / clarification / rag fields). Rows go away with their session.
--
-- RLS on with no policies: only the service-role key can read or write,
-- same as code_charlie_streamlit_sessions.

BEGIN;

CREATE TABLE IF NOT EXISTS public.code_charlie_streamlit_chat_state (
  session_id uuid PRIMARY KEY
    REFERENCES public.code_charlie_streamlit_sessions (id) ON DELETE CASCADE,
  state      jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.code_charlie_streamlit_chat_state ENABLE ROW LEVEL SECURITY;

COMMIT;
