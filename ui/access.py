"""Optional presentation access gate for the Streamlit Community Cloud demo
(cloud-deployment follow-up).

What this IS: a single shared password that unlocks a hosted demonstration
workspace for a live presentation.  Everyone who enters it sees - and shares -
the SAME documents, chats, tasks, and preferences.

What this is NOT (documented on the gate screen itself):
- Not individual accounts.
- Not per-user task/document/chat separation.
- Not multi-tenant security.
- Not protection against a determined attacker - it is a courtesy lock for
  a public link.

Behaviour contract (task requirements):
- Enabled only when ``PKTA_DEPLOYMENT_MODE = "streamlit_cloud_demo"``; local
  development is untouched and needs no password.
- Fail closed: demo mode without a configured password NEVER shows the app
  (the gate renders a configuration error and stops the script).
- Comparison uses ``hmac.compare_digest`` (constant time).
- The stored password is never displayed, logged, or included in any message.
- Successful authentication lives ONLY in the current Streamlit session
  (``st.session_state["pkta_demo_auth"]``) - page reloads re-lock the gate.
- A logout action clears the session flag.
- The gate runs BEFORE any heavyweight resource (Qdrant, SQLite, the
  embedding model, the model gateway) is initialized - see app.py::main.
"""

from __future__ import annotations

import hmac

import streamlit as st

#: Session-state flag: True once the visitor entered the correct password in
#: THIS browser session.  Deliberately session-scoped (not a cookie, not
#: server-side state) so a reload re-locks the demo.
AUTH_FLAG = "pkta_demo_auth"

#: Session-state flag: the temporary-storage notice was dismissed in this
#: session (it is then not repeated on every message/rerun).
NOTICE_DISMISSED = "pkta_demo_notice_dismissed"

#: The exact hosted-storage limitation message (also asserted by tests).
DEMO_STORAGE_NOTICE = (
    "Demo mode: documents, conversations, tasks, and saved preferences use "
    "temporary cloud storage. They may be cleared when the application "
    "restarts or redeploys. Do not upload confidential or personal "
    "documents."
)

_GATE_CSS = """
<style>
/* Centered, minimal access card on the dark theme background. */
.pkta-gate-wrap {display: flex; justify-content: center; margin-top: 8vh;}
.pkta-gate {
    width: 24rem; max-width: 92%;
    padding: 2rem 2rem 1.4rem 2rem;
    border: 1px solid #3d3d3d; border-radius: 14px;
    background-color: #2f2f2f;
}
.pkta-gate-logo {
    width: 44px; height: 44px; border-radius: 10px;
    background-color: #10a37f; color: #06251c;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 1.15rem; margin-bottom: 0.9rem;
}
.pkta-gate-title {font-size: 1.22rem; font-weight: 650; color: #ececec;}
.pkta-gate-sub {font-size: 0.82rem; color: #a6a6a6; margin: 0.3rem 0 1rem 0;
    overflow-wrap: anywhere;}
.pkta-gate-note {font-size: 0.72rem; color: #8f8f8f; margin-top: 1.1rem;
    border-top: 1px solid #3d3d3d; padding-top: 0.7rem;}
</style>
"""


def gate_required(settings) -> bool:
    """Whether the hosted demo access gate applies for this configuration."""
    return bool(settings.is_streamlit_demo)


def check_password(entered: str, expected: str) -> bool:
    """Constant-time password comparison (never length-leaking early exit)."""
    entered_bytes = (entered or "").encode("utf-8")
    expected_bytes = (expected or "").encode("utf-8")
    return hmac.compare_digest(entered_bytes, expected_bytes)


def render_access_gate(settings) -> bool:
    """Run the demo access gate.  Returns True when access is granted.

    ``app.py`` calls this BEFORE building the application container, so a
    visitor who has not unlocked the demo never triggers Qdrant, SQLite, the
    embedding-model download, or any model client.  The boolean return
    (instead of relying on ``st.stop`` alone) keeps the function testable
    outside a Streamlit script-run context.
    """
    if not settings.is_streamlit_demo:
        # Local development: no gate, no password, nothing changes.
        return True

    password = settings.demo_access_password
    if not password:
        # FAIL CLOSED: hosted demo mode without a configured password must
        # never render the application.
        st.error(
            "This deployment is locked: demo access is enabled "
            "(PKTA_DEPLOYMENT_MODE=streamlit_cloud_demo) but "
            "DEMO_ACCESS_PASSWORD is not configured. Add it to the "
            "Streamlit secrets (App settings → Advanced settings → Secrets) "
            "and restart the app."
        )
        st.stop()
        return False

    if st.session_state.get(AUTH_FLAG):
        return True

    st.markdown(_GATE_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="pkta-gate-wrap"><div class="pkta-gate">'
        '<div class="pkta-gate-logo">KT</div>'
        '<div class="pkta-gate-title">Knowledge &amp; Tasks</div>'
        '<div class="pkta-gate-sub">Shared demo workspace — enter the '
        "presentation password to continue.</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )
    with st.form("pkta_demo_gate", border=False):
        entered = st.text_input(
            "Access password",
            type="password",
            placeholder="demo password",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Unlock", type="primary",
                                          use_container_width=True)

    if submitted:
        if check_password(entered, password):
            st.session_state[AUTH_FLAG] = True
            # Full rerun so the gate disappears and the application boots.
            st.rerun()
            return True
        # Wrong password: re-prompt with a generic message (the expected
        # password is never echoed, hinted, or logged).
        st.error("Incorrect password. Ask the presenter for the demo access "
                 "password.")
    return False


def render_demo_notice(settings) -> None:
    """Dismissible hosted-storage notice (shown once per session).

    The warning explains the temporary-storage limitation of Streamlit
    Community Cloud without describing it as persistent, and - once
    dismissed - is not repeated on later reruns or messages.
    """
    if not settings.is_streamlit_demo:
        return
    if st.session_state.get(NOTICE_DISMISSED):
        return
    col_text, col_close = st.columns([7.5, 1.0])
    with col_text:
        st.warning(DEMO_STORAGE_NOTICE)
    with col_close:
        if st.button("Dismiss", key="pkta_demo_notice_close",
                     help="Hide this notice for the rest of the session"):
            st.session_state[NOTICE_DISMISSED] = True
            st.rerun()


def render_logout(settings) -> None:
    """Sidebar logout control for the hosted demo (shared password)."""
    if not settings.is_streamlit_demo:
        return
    st.divider()
    if st.button("Log out of demo", key="pkta_demo_logout",
                 use_container_width=True):
        st.session_state[AUTH_FLAG] = False
        # A clean full rerun re-renders the password gate.
        st.rerun()
