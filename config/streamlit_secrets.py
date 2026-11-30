"""Streamlit Community Cloud secrets integration for the Pydantic Settings
configuration (cloud-deployment follow-up).

Three pieces live here:

1. ``read_streamlit_secrets`` - a defensive reader around ``st.secrets``.
   It NEVER raises: outside a Streamlit runtime, or without a configured
   secrets file, it simply returns an empty mapping (local development keeps
   working unchanged).

2. ``StreamlitSecretsSettingsSource`` - a custom Pydantic settings source.
   Wired into ``Settings.settings_customise_sources`` (see
   ``config/settings.py``) so the resolved precedence is exactly:

       explicit init kwargs            (tests / direct construction)
           > process env vars          (explicit ``export`` beats everything)
           > Streamlit ``st.secrets``  (Streamlit Community Cloud Secrets)
           > local ``.env`` file       (local development)
           > application defaults

   Only keys that map to actual ``Settings`` fields (case-insensitively -
   the TOML file uses UPPER_SNAKE_CASE names such as ``CLOUDFLARE_API_TOKEN``)
   are surfaced; everything else is ignored (``extra="ignore`` semantics are
   preserved and unknown secrets can never crash startup).

3. ``sync_third_party_env`` - third-party SDKs (LangSmith) read their
   configuration directly from process environment variables, NOT from
   Pydantic.  This transfers the *resolved* settings values into
   ``os.environ`` with ``setdefault`` semantics BEFORE the model gateway /
   tracing clients are initialized, so secrets configured on Streamlit
   Community Cloud reach those SDKs.  Explicit process env vars always win
   (they have the higher precedence in the chain above), and secret values are
   never printed, logged, or written to disk.

Nothing in this module prints or persists secret values.
"""

from __future__ import annotations

import os
from typing import Any

from pydantic_settings import BaseSettings, PydanticBaseSettingsSource


def read_streamlit_secrets() -> dict[str, Any]:
    """Return the parsed ``st.secrets`` mapping, or {} when unavailable.

    Guards every failure mode:
    - Streamlit not importable (e.g. exotic test environments).
    - No secrets.toml configured anywhere -> ``StreamlitSecretNotFoundError``.
    - No Streamlit script-run context (bare Python / pytest) -> the Secrets
      object still reads the on-disk file, but any error must stay silent.
    - Malformed TOML / unreadable file -> exception swallowed, {} returned.

    Streamlit's lazy parse also PROMOTES every parsed secret into
    ``os.environ`` (``os.environ[k] = str(v)``, unconditionally).  This
    function snapshots the process environment before triggering the parse
    and restores any pre-existing value that the promotion overwrote, so the
    documented precedence - an explicit process env var ALWAYS beats a
    secret of the same name - holds no matter when Streamlit first parses
    the secrets file.  Keys the promotion newly adds (no pre-existing env
    var) are left in place: that is Streamlit's own subprocess-visibility
    feature and never conflicts with the precedence order.
    """
    try:
        from streamlit import secrets as st_secrets
    except Exception:  # noqa: BLE001 - streamlit truly absent
        return {}
    explicit_env = dict(os.environ)
    try:
        # Any access (len/get/items) triggers lazy parsing, which raises
        # StreamlitSecretNotFoundError when no secrets file exists.
        if len(st_secrets) == 0:
            return {}
        return dict(st_secrets)
    except Exception:  # noqa: BLE001 - secrets are always optional
        return {}
    finally:
        for key, value in explicit_env.items():
            if os.environ.get(key) != value:
                os.environ[key] = value


class StreamlitSecretsSettingsSource(PydanticBaseSettingsSource):
    """Pydantic settings source backed by Streamlit secrets.

    Follows the ``InitSettingsSource`` pattern (pydantic-settings' own
    built-in source that returns a precomputed mapping): ``__call__``
    returns ``{field_name: value}`` for every secret key that maps to an
    actual settings field; ``get_field_value`` is never consulted.
    """

    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        self._secrets = read_streamlit_secrets()

    def get_field_value(self, field, field_name: str):  # type: ignore[override]
        # Same pattern as InitSettingsSource: the value comes from __call__.
        return None, "", False

    def __call__(self) -> dict[str, Any]:
        secrets = self._secrets
        if not secrets:
            return {}
        # Case-insensitive index of the settings class' own field names:
        # ``CLOUDFLARE_API_TOKEN`` / ``cloudflare_api_token`` both resolve to
        # the ``cloudflare_api_token`` field.
        by_lower = {name.lower(): name for name in self.settings_cls.model_fields}
        matched: dict[str, Any] = {}
        for key, value in secrets.items():
            if isinstance(value, (dict, list)):
                # Nested TOML tables are not supported by the flat template;
                # silently skipped (never a crash).
                continue
            field_name = by_lower.get(str(key).strip().lower())
            if field_name is not None:
                matched[field_name] = value
        return matched


#: Settings attribute -> environment variable consumed by third-party SDKs.
#: Only the LangSmith SDK is in this category today; model credentials are
#: passed explicitly by ``ModelGateway`` and never touch the environment.
_THIRD_PARTY_ENV: dict[str, str] = {
    "langsmith_api_key": "LANGSMITH_API_KEY",
    "langsmith_tracing": "LANGSMITH_TRACING",
    "langsmith_project": "LANGSMITH_PROJECT",
    "langsmith_hide_inputs": "LANGSMITH_HIDE_INPUTS",
}


def sync_third_party_env(settings) -> list[str]:
    """Export the resolved LangSmith settings into ``os.environ``.

    Streamlit Community Cloud secrets reach the LangSmith SDK only through
    the process environment, so this runs BEFORE the model gateway and any
    tracing client is initialized (see ``app.py::main``).  ``setdefault``
    semantics keep the documented precedence: an explicit process env var is
    never overwritten by a secret.

    Returns the list of variable names that were transferred (names only -
    never values).  Empty-string values mean "not configured" and are
    skipped, matching the optional-credential behaviour everywhere else.
    """
    transferred: list[str] = []
    for attr, env_name in _THIRD_PARTY_ENV.items():
        value = getattr(settings, attr, None)
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            text = "true" if value else "false"
        else:
            text = str(value)
        if os.environ.get(env_name) is None:
            os.environ[env_name] = text
            transferred.append(env_name)
    return transferred
