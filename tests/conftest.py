import pytest

import connectors

SECRET_ENV_VARS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "GITHUB_TOKEN",
    "GITHUB_REPO",
    "DISCORD_WEBHOOK_URL",
)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch, tmp_path):
    connectors._STATUS_CACHE["ts"] = 0.0
    connectors._STATUS_CACHE["data"] = None
    monkeypatch.setattr(connectors, "AUDIT_LOG_PATH", tmp_path / "audit_log.jsonl")
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "checkpoints.db"))
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    for var in SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
