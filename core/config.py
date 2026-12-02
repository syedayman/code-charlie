"""
Settings for the standalone Code Charlie Streamlit app.

Trimmed from KARR-AI's core/config.py — only what Code Charlie needs:
Supabase API keys, OpenAI keys, model names, and the password gate +
fixed "gate user" UUID.

All database access goes through Supabase's HTTPS API (supabase-py), so
there is no direct Postgres connection string.

Loads from .env locally and from Streamlit Cloud secrets in production
(secrets.toml is mirrored to env vars by the Streamlit runtime).
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Leftover keys in an old .env (e.g. DATABASE_URL) are ignored, not fatal.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Supabase (shared with KARR-AI: same project, same compliance_embeddings)
    SUPABASE_URL: str
    SUPABASE_SERVICE_ROLE_KEY: str

    # OpenAI
    OPENAI_API_KEY: str
    COMPLIANCE_EMBED_MODEL: str = "text-embedding-3-large"
    COMPLIANCE_EMBED_DIMS: int = 3072
    GEN_MODEL: str = "gpt-5.5"

    # Streamlit gate (single shared password)
    GATE_PASSWORD: str
    # Fixed UUID owning every Streamlit session. Generate once
    # (e.g. python -c "import uuid; print(uuid.uuid4())") and keep it.
    GATE_USER_ID: str


settings = Settings()
