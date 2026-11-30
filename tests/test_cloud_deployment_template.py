"""Deployment-template and repository-hygiene verification for the
Streamlit Community Cloud follow-up.

Covers the task's hosted-configuration checklist against the REAL artifacts:

- ``.streamlit/secrets.toml.example`` exists, parses with ``tomllib``, has
  correct TOML types, contains the required keys, and every key maps to an
  actual ``Settings`` field (no undocumented fields, nothing silently
  ignored).
- No real credentials appear in the template - only ``YOUR_...`` /
  ``CHANGE_THIS_...`` placeholders or empty optional values.
- ``.gitignore`` keeps the populated secrets file out of Git while the
  ``.example`` template stays tracked.
- The template's hosted storage block points at the documented temporary
  location (absolute ``/tmp`` paths) instead of the repository directory.
- Pasting the template UNEDITED into Streamlit secrets fails closed with
  actionable validation errors (placeholder credentials are detected as
  missing) instead of raw provider errors at the first model call.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from config.settings import Settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = PROJECT_ROOT / ".streamlit" / "secrets.toml.example"
GITIGNORE = PROJECT_ROOT / ".gitignore"

#: Credential keys the current model configuration REQUIRES for a hosted
#: deployment (Cloudflare primary + OpenRouter first fallback).
REQUIRED_KEYS = (
    "PKTA_DEPLOYMENT_MODE",
    "DEMO_ACCESS_PASSWORD",
    "LLM_PRIMARY_PROVIDER",
    "LLM_FALLBACK_PROVIDERS",
    "CLOUDFLARE_ENABLED",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_MODEL",
    "CLOUDFLARE_BASE_URL",
    "OPENROUTER_ENABLED",
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_MODEL",
    # Hosted storage block.
    "DATA_DIR",
    "QDRANT_PATH",
    "SQLITE_PATH",
    "CHECKPOINT_DB_PATH",
)


def _load_template() -> dict:
    assert TEMPLATE.exists(), f"missing template: {TEMPLATE}"
    return tomllib.loads(TEMPLATE.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ structure
def test_template_exists_and_parses_with_tomllib():
    data = _load_template()
    assert isinstance(data, dict) and data


def test_required_keys_exist():
    missing = [k for k in REQUIRED_KEYS if k not in _load_template()]
    assert missing == []


def test_every_template_key_maps_to_a_settings_field():
    """No undocumented configuration keys: pasting the template never
    produces values the application silently ignores (extra=ignore)."""
    fields = {name.lower() for name in Settings.model_fields}
    data = _load_template()
    unmapped = [k for k, v in data.items()
               if not isinstance(v, dict) and k.lower() not in fields]
    assert unmapped == [], f"template keys with no Settings field: {unmapped}"


def test_toml_types_are_correct():
    """Booleans/integers/floats must be UNQUOTED TOML natives; quoting
    'true' would deliver a string and be rejected by validation."""
    data = _load_template()
    for key, value in data.items():
        if isinstance(value, dict):
            continue
        assert isinstance(value, (bool, int, float, str)), \
            f"{key}: unsupported TOML type {type(value)!r}"
    # Spot-check the fields with non-string types.
    assert data["CLOUDFLARE_ENABLED"] is True
    assert data["OPENROUTER_ENABLED"] is True
    assert data["WEB_SEARCH_ENABLED"] is False
    assert data["LANGSMITH_TRACING"] is False
    assert data["LANGSMITH_HIDE_INPUTS"] is True
    assert isinstance(data["MAX_DOCUMENTS"], int)
    assert isinstance(data["RETRIEVAL_MIN_SCORE"], float)
    assert isinstance(data["MODEL_TIMEOUT_SECONDS"], float)


# ------------------------------------------------------------------ contents
def test_no_real_credentials_in_template():
    """Every credential value is a placeholder or an empty optional key -
    nothing that looks like a live secret ships with the repository."""
    credential_keys = (
        "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
        "OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
        "TAVILY_API_KEY", "LANGSMITH_API_KEY", "DEMO_ACCESS_PASSWORD",
    )
    data = _load_template()
    for key in credential_keys:
        value = data[key]
        assert isinstance(value, str), f"{key} must be a string"
        filled = value.strip()
        assert filled == "" or _is_placeholder(filled), \
            f"{key} looks like a real credential: {value[:4]}***"


def _is_placeholder(value: str) -> bool:
    text = value.strip().upper()
    return any(marker in text for marker in
               ("YOUR_", "CHANGE_THIS", "REPLACE_ME", "XXXXXXXX"))


def test_required_credentials_use_placeholders_optional_are_empty():
    data = _load_template()
    # Required (Cloudflare + OpenRouter): obvious fill-me-in placeholders.
    assert _is_placeholder(data["CLOUDFLARE_ACCOUNT_ID"])
    assert _is_placeholder(data["CLOUDFLARE_API_TOKEN"])
    assert _is_placeholder(data["OPENROUTER_API_KEY"])
    assert _is_placeholder(data["DEMO_ACCESS_PASSWORD"])
    # Optional providers: empty strings keep them out of the chain.
    assert data["OPENAI_API_KEY"] == ""
    assert data["ANTHROPIC_API_KEY"] == ""
    assert data["TAVILY_API_KEY"] == ""
    assert data["LANGSMITH_API_KEY"] == ""


# ------------------------------------------------------------------- storage
def test_hosted_storage_paths_are_absolute_tmp():
    data = _load_template()
    for key in ("DATA_DIR", "QDRANT_PATH", "SQLITE_PATH", "CHECKPOINT_DB_PATH"):
        assert data[key].startswith("/tmp/"), \
            f"{key} should point at temporary hosted storage, got {data[key]}"
    assert data["DATA_DIR"] == "/tmp/pkta-demo-data"
    assert data["QDRANT_PATH"] == "/tmp/pkta-demo-data/qdrant"
    assert data["SQLITE_PATH"] == "/tmp/pkta-demo-data/app.db"
    assert data["CHECKPOINT_DB_PATH"] == "/tmp/pkta-demo-data/checkpoints.db"


# ------------------------------------------------------- repository hygiene
def test_gitignore_excludes_populated_secrets_but_keeps_the_example():
    text = GITIGNORE.read_text(encoding="utf-8")
    lines = [l.strip() for l in text.splitlines()]
    assert ".streamlit/secrets.toml" in lines
    assert ".streamlit/secrets.toml.example" not in lines
    # The other required exclusions from the deployment task.
    for pattern in (".env", "data/", "*.db", "__pycache__/", ".venv/", "venv/"):
        assert pattern in lines, f".gitignore misses {pattern}"
    # Optional-credential pattern is NOT banned (no !*.env-style traps for
    # the example file itself).


def test_example_template_is_tracked_style_secrets_only():
    """The template contains no populated secrets.toml anywhere next to it
    (guards against accidentally committing a filled-in copy)."""
    secrets_file = PROJECT_ROOT / ".streamlit" / "secrets.toml"
    assert not secrets_file.exists(), \
        ".streamlit/secrets.toml must never exist in the repository"


# ------------------------------------------------------------ fail closed
def test_pasted_unedited_template_fails_closed_with_actionable_errors():
    """Deployment safety net: a user who pastes the template WITHOUT
    filling in the placeholders gets precise validation errors (never raw
    provider errors, never a silently-broken demo).

    Mirrors ``StreamlitSecretsSettingsSource``: keys are matched to Settings
    fields case-insensitively, exactly as st.secrets values are.
    """
    data = _load_template()
    by_lower = {name.lower(): name for name in Settings.model_fields}
    kwargs = {}
    for key, value in data.items():
        if isinstance(value, dict):
            continue
        field_name = by_lower.get(str(key).strip().lower())
        if field_name is not None:
            kwargs[field_name] = value
    settings = Settings(**kwargs)
    errors, _warnings = settings.validate()
    joined = "\n".join(errors)
    # Demo gate: placeholder password detected.
    assert "DEMO_ACCESS_PASSWORD" in joined
    # Required primary-provider credentials: placeholders detected.
    assert "CLOUDFLARE_ACCOUNT_ID" in joined
    assert "CLOUDFLARE_API_TOKEN" in joined
    assert "OPENROUTER_API_KEY" in joined
    # No secret VALUE ever appears in a validation message - only names.
    for value in (data["DEMO_ACCESS_PASSWORD"], data["CLOUDFLARE_API_TOKEN"],
                  data["OPENROUTER_API_KEY"]):
        assert value not in joined
