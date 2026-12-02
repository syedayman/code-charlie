# Code Charlie — Streamlit App

Standalone compliance research chatbot for building codes (DBC, CIBSE, EN 81, BCO, ASME/ADA/IBC, HTM, ISO, DoH, BMU, CSI, Machinery Directive).

https://code-charlie.streamlit.app/

## Setup

Secrets (`.env` locally, Streamlit Cloud secrets in production) — see `.env.example`:

- `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` — KARR AI's Supabase project
- `OPENAI_API_KEY` (optional `GEN_MODEL`, `COMPLIANCE_EMBED_MODEL`, `COMPLIANCE_EMBED_DIMS`)
- `GATE_PASSWORD`, `GATE_USER_ID`

All data access goes through Supabase's HTTPS API — the app never opens a
direct Postgres connection, so no `DATABASE_URL` is needed:

- documents: `compliance_embeddings` + search RPCs
- chat list: `code_charlie_streamlit_sessions` (`migrations/001`)
- chat history: `code_charlie_streamlit_chat_state` (`migrations/002`)

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.
