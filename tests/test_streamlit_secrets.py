"""Configuration loading through Streamlit secrets / .env / env vars
(cloud-deployment follow-up).

Every test is offline: ``st.secrets`` is exercised through a REAL
``.streamlit/secrets.toml`` file placed in a temporary working directory
(the same code path Streamlit Community Cloud uses - only the file location
differs), and ``.env`` through a real dotenv file in the same directory.

Precedence under test (config/settings.py::settings_customise_sources):
    explicit process env vars  >  Streamlit secrets  >  local .env  >
    application defaults.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from config.settings import Settings, get_settings, reset_settings_cache
from config.streamlit_secrets import (
    StreamlitSecretsSettingsSource,
    read_streamlit_secrets,
    sync_third_party_env,
)

#: Environment variables owned by Settings that tests must keep isolated
#: from the surrounding machine.
_CLEAR_ENV = (
    "OPENROUTER_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TAVILY_API_KEY",
    "LANGSMITH_API_KEY", "LANGSMITH_TRACING", "LANGSMITH_PROJECT",
    "LANGSMITH_HIDE_INPUTS", "MAX_DOCUMENTS", "RETRIEVAL_TOP_K",
    "PKTA_DEPLOYMENT_MODE", "DEMO_ACCESS_PASSWORD", "LLM_PRIMARY_PROVIDER",
    "LLM_FALLBACK_PROVIDERS", "CLOUDFLARE_ENABLED", "WEB_SEARCH_ENABLED",
)


def _reset_streamlit_secrets_singleton() -> None:
    """Clear Streamlit's ``st.secrets`` singleton cache between tests.

    Streamlit parses secrets.toml ONCE per process and caches the result on
    a module-level singleton (``streamlit.runtime.secrets.secrets_singleton``).
    Without this reset one test's secrets file leaks into every later test
    in the same process (order-dependent failures: a fresh CWD with a new
    secrets.toml would still resolve through the stale cache).

    Uses Streamlit private API, fully guarded: if the internals move, the
    tests keep running (just with per-process caching again).
    """
    try:
        from streamlit.runtime.secrets import secrets_singleton
    except Exception:  # noqa: BLE001 - streamlit internals moved/absent
        return
    try:
        secrets_singleton._reset()
    except Exception:  # noqa: BLE001 - never fail a test over this
        pass


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    """Isolate the process environment and the working directory.

    Beyond deleting the credential variables and chdir-ing into a temporary
    workspace, this also:

    - resets Streamlit's st.secrets singleton cache (see the helper above),
      so each test parses ITS OWN .streamlit/secrets.toml;
    - restores the exact pre-test ``os.environ`` afterwards. Streamlit's
      secrets parse promotes every parsed secret into os.environ
      (``os.environ[k] = str(v)``); without the restore those values would
      leak credentials from one test into the next.
    """
    for name in _CLEAR_ENV:
        monkeypatch.delenv(name, raising=False)
    # Keep any real .env / .streamlit/secrets.toml from the development
    # checkout out of the picture.
    monkeypatch.chdir(tmp_path)
    _reset_streamlit_secrets_singleton()
    reset_settings_cache()
    environ_before = dict(os.environ)
    yield
    for key, value in environ_before.items():
        os.environ[key] = value
    for key in [k for k in os.environ if k not in environ_before]:
        del os.environ[key]
    reset_settings_cache()
    _reset_streamlit_secrets_singleton()


def _write_secrets(directory: Path, content: str) -> None:
    streamlit_dir = directory / ".streamlit"
    streamlit_dir.mkdir(exist_ok=True)
    (streamlit_dir / "secrets.toml").write_text(content, encoding="utf-8")


def _write_dotenv(directory: Path, content: str) -> None:
    (directory / ".env").write_text(content, encoding="utf-8")


# ---------------------------------------------------------------- basic reads
def test_local_dotenv_still_works():
    _write_dotenv(Path.cwd(), "OPENROUTER_API_KEY=from-dotenv\nMAX_DOCUMENTS=7\n")
    settings = Settings()
    assert settings.openrouter_api_key == "from-dotenv"
    assert settings.max_documents == 7


def test_streamlit_secrets_are_loaded():
    _write_secrets(
        Path.cwd(),
        'CLOUDFLARE_ACCOUNT_ID = "acct-from-secrets"\n'
        'CLOUDFLARE_API_TOKEN = "tok-from-secrets"\n',
    )
    settings = Settings()
    assert settings.cloudflare_account_id == "acct-from-secrets"
    assert settings.cloudflare_api_token == "tok-from-secrets"


def test_secrets_override_dotenv_but_not_env_vars(monkeypatch):
    """env var > st.secrets > .env (the documented precedence)."""
    _write_dotenv(Path.cwd(), "OPENROUTER_API_KEY=from-dotenv\n")
    _write_secrets(Path.cwd(), 'OPENROUTER_API_KEY = "from-secrets"\n')
    # 1. Secrets beat the .env file.
    assert Settings().openrouter_api_key == "from-secrets"
    # 2. An explicit process environment variable beats the secret.
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    assert Settings().openrouter_api_key == "from-env"


def test_explicit_env_var_set_before_first_secrets_parse_still_wins(monkeypatch):
    """Explicit env > secret even when the env var predates the first parse.

    Streamlit's lazy st.secrets parse promotes every secret into
    os.environ, unconditionally overwriting (``os.environ[k] = str(v)``).
    ``read_streamlit_secrets`` restores pre-existing values after the
    parse, so the documented precedence holds regardless of ordering.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-explicit-env")
    _write_secrets(Path.cwd(), 'OPENROUTER_API_KEY = "from-secrets"\n')
    assert Settings().openrouter_api_key == "from-explicit-env"
    # The promotion may not clobber the explicit value in os.environ either.
    assert os.environ["OPENROUTER_API_KEY"] == "from-explicit-env"


def test_secrets_override_application_defaults():
    _write_secrets(
        Path.cwd(),
        "MAX_DOCUMENTS = 25\nRETRIEVAL_TOP_K = 9\n"
        "RETRIEVAL_MIN_SCORE = 0.55\n",
    )
    settings = Settings()
    assert settings.max_documents == 25
    assert settings.retrieval_top_k == 9
    assert settings.retrieval_min_score == 0.55


def test_no_secrets_and_no_dotenv_uses_defaults():
    # The most common local situation: nothing configured at all.
    settings = Settings()
    assert settings.max_documents == 10
    assert settings.cloudflare_account_id is None
    assert settings.openrouter_api_key is None


def test_init_when_streamlit_secrets_unavailable():
    """No secrets file anywhere -> the source is an empty mapping, no error."""
    assert read_streamlit_secrets() == {}
    source = StreamlitSecretsSettingsSource(Settings)
    assert source() == {}


# ------------------------------------------------------------- typed TOML values
def test_secrets_boolean_parsing():
    _write_secrets(
        Path.cwd(),
        "CLOUDFLARE_ENABLED = false\nWEB_SEARCH_ENABLED = true\n"
        "LANGSMITH_TRACING = true\nLANGSMITH_HIDE_INPUTS = true\n",
    )
    settings = Settings()
    assert settings.cloudflare_enabled is False
    assert settings.web_search_enabled is True
    assert settings.langsmith_tracing is True
    assert settings.langsmith_hide_inputs is True


def test_secrets_int_and_float_values():
    _write_secrets(
        Path.cwd(),
        "MAX_FILE_SIZE_MB = 5\nMODEL_TIMEOUT_SECONDS = 33.5\n"
        "WEB_SEARCH_TIMEOUT_SECONDS = 9.5\n",
    )
    settings = Settings()
    assert settings.max_file_size_mb == 5
    assert settings.model_timeout_seconds == 33.5
    assert settings.web_search_timeout_seconds == 9.5


def test_optional_credentials_may_be_empty_strings():
    _write_secrets(
        Path.cwd(),
        'OPENAI_API_KEY = ""\nANTHROPIC_API_KEY = ""\nTAVILY_API_KEY = ""\n',
    )
    settings = Settings()
    # Empty optional secrets do NOT crash and count as "not configured".
    assert settings.web_search_available is False
    # The CONFIGURED chain keeps its default order (openrouter first); the
    # model gateway skips a provider at call time when its key is empty.
    # The empty Anthropic key means the legacy fallback is NOT appended.
    assert settings.fallback_provider_chain() == ["openrouter"]
    assert "anthropic" not in settings.fallback_provider_chain()


def test_missing_required_credentials_produce_errors():
    # Demo mode + primary cloudflare provider, nothing configured.
    _write_secrets(Path.cwd(), 'PKTA_DEPLOYMENT_MODE = "streamlit_cloud_demo"\n')
    settings = Settings()
    errors, _warnings = settings.validate()
    joined = "\n".join(errors)
    assert "DEMO_ACCESS_PASSWORD" in joined
    assert "CLOUDFLARE_ACCOUNT_ID" in joined


def test_placeholder_credentials_are_flagged_as_missing():
    # Values pasted from secrets.toml.example without being filled in.
    _write_secrets(
        Path.cwd(),
        'CLOUDFLARE_ACCOUNT_ID = "YOUR_CLOUDFLARE_ACCOUNT_ID"\n'
        'CLOUDFLARE_API_TOKEN = "YOUR_CLOUDFLARE_API_TOKEN"\n'
        'OPENROUTER_API_KEY = "YOUR_OPENROUTER_API_KEY"\n',
    )
    settings = Settings()
    errors, _warnings = settings.validate()
    joined = "\n".join(errors)
    assert joined.count("placeholder") >= 3


def test_unknown_secret_keys_are_ignored():
    # extra="ignore" semantics: unrelated keys never crash startup.
    _write_secrets(
        Path.cwd(),
        'SOME_UNRELATED_SECRET = "x"\nMAX_DOCUMENTS = 4\n',
    )
    settings = Settings()
    assert settings.max_documents == 4
    assert not hasattr(settings, "some_unrelated_secret")


def test_nested_toml_tables_are_skipped_not_fatal():
    # TOML table syntax: keys AFTER a [table] header belong to that table,
    # so a top-level scalar must come first to remain a Settings field.
    _write_secrets(Path.cwd(), "MAX_DOCUMENTS = 6\n[owner]\nname = 'ignored'\n")
    settings = Settings()
    # The top-level scalar loads normally...
    assert settings.max_documents == 6
    # ...and the nested [owner] table is skipped without crashing startup
    # (it maps to no Settings field and is never fatal).
    assert not hasattr(settings, "owner")


# ------------------------------------------------------------------- caching
def test_settings_cache_returns_same_instance():
    _write_dotenv(Path.cwd(), "OPENROUTER_API_KEY=cached-key\n")
    first = get_settings()
    second = get_settings()
    assert first is second


def test_settings_cache_resets_and_picks_up_new_values(monkeypatch):
    _write_dotenv(Path.cwd(), "OPENROUTER_API_KEY=old-key\n")
    assert get_settings().openrouter_api_key == "old-key"
    reset_settings_cache()
    monkeypatch.setenv("OPENROUTER_API_KEY", "new-key")
    assert get_settings().openrouter_api_key == "new-key"


# --------------------------------------------------- third-party env transfer
def test_sync_third_party_env_uses_setdefault(monkeypatch, capsys):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.setenv("LANGSMITH_PROJECT", "explicit-project")
    settings = Settings(
        langsmith_api_key="lskey-sekret",
        langsmith_tracing=True,
        langsmith_project="secrets-project",
        langsmith_hide_inputs=True,
    )
    transferred = sync_third_party_env(settings)
    assert os.environ["LANGSMITH_API_KEY"] == "lskey-sekret"
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    # An explicitly-set process env var keeps precedence.
    assert os.environ["LANGSMITH_PROJECT"] == "explicit-project"
    assert "LANGSMITH_PROJECT" not in transferred
    # Names are transferred, never values; nothing is printed.
    output = capsys.readouterr()
    assert "lskey-sekret" not in output.out + output.err


def test_sync_third_party_env_skips_unconfigured_values(monkeypatch):
    for name in ("LANGSMITH_API_KEY", "LANGSMITH_TRACING",
                 "LANGSMITH_PROJECT", "LANGSMITH_HIDE_INPUTS"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(langsmith_api_key=None)
    # The None API key is skipped entirely; the remaining fields have
    # non-empty DEFAULTS (tracing=False -> "false", the project name, and
    # hide_inputs=False -> "false"), which are transferred as harmless
    # strings - the LangSmith SDK stays inactive without a key.
    assert sync_third_party_env(settings) == [
        "LANGSMITH_TRACING", "LANGSMITH_PROJECT", "LANGSMITH_HIDE_INPUTS",
    ]
    assert "LANGSMITH_API_KEY" not in os.environ


# ------------------------------------------------------------ secret hygiene
def test_repr_never_leaks_credentials():
    settings = Settings(
        openai_api_key="sk-live-repr-leak",
        cloudflare_api_token="cf-live-repr-leak",
        demo_access_password="super-secret-pw",
        cloudflare_account_id="acct-visible",
    )
    text = repr(settings)
    for secret in ("sk-live-repr-leak", "cf-live-repr-leak", "super-secret-pw"):
        assert secret not in text
    assert "openai_api_key=<redacted>" in text
    # Non-secret fields remain visible (useful diagnostics).
    assert "'acct-visible'" in text


def test_validate_messages_never_contain_secret_values():
    settings = Settings(
        llm_primary_provider="cloudflare",
        cloudflare_account_id="acct-secret-xyz",
        cloudflare_api_token="tok-secret-xyz",
    )
    errors, warnings = settings.validate()
    blob = "\n".join(errors + warnings)
    assert "acct-secret-xyz" not in blob
    assert "tok-secret-xyz" not in blob


def test_get_settings_reads_secrets_from_streamlit_file():
    _write_secrets(
        Path.cwd(), 'PKTA_DEPLOYMENT_MODE = "streamlit_cloud_demo"\n'
        'DEMO_ACCESS_PASSWORD = "demo-pw-123"\n'
        "MAX_DOCUMENTS = 3\n",
    )
    settings = get_settings()
    assert settings.is_streamlit_demo is True
    assert settings.demo_access_password == "demo-pw-123"
    assert settings.max_documents == 3


def test_source_needs_streamlit_import_only():
    """The source degrades gracefully even if streamlit is missing."""
    saved = sys.modules.get("streamlit")
    try:
        sys.modules["streamlit"] = None  # simulate a broken import
        assert read_streamlit_secrets() == {}
    finally:
        if saved is not None:
            sys.modules["streamlit"] = saved
        else:  # pragma: no cover - streamlit is always installed in CI
            sys.modules.pop("streamlit", None)
