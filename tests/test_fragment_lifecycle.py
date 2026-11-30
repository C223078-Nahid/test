"""Fragment lifecycle contract tests (reliability follow-up).

Code-level canaries for the fragment architecture:

    1. The generation monitor is the ONE ``run_every`` fragment, called
       from a SINGLE fixed call site rendered on EVERY full-app rerun
       (app.py, after the page content) - the fix for the previously
       reported error:

           "The fragment with id ... does not exist anymore - it might
            have been removed during a preceding full-app rerun."

    2. The monitor is a PURE POLLER (reliability follow-up): it sends NO
       elements at all.  The previous design painted the thinking
       indicator into a module-global ``st.container()`` slot from inside
       the fragment - an outside-container write, the most fragile
       Streamlit feature in use (StreamlitInvalidLayoutContextError when
       the fragment did not write to the container during the last
       full-app run, stale container references after full reruns).  All
       generation-time UI (indicator, disabled composer, Stop) is now
       rendered by the MAIN script; the fragment only decides WHEN a
       full-app rerun is needed (completion / real phase change).
"""

from __future__ import annotations

from pathlib import Path

APP_SOURCE = Path("app.py").read_text(encoding="utf-8")
CHAT_SOURCE = Path("ui/chat.py").read_text(encoding="utf-8")


def test_exactly_one_fragment_in_the_application():
    """A single run_every fragment: the generation monitor."""
    import subprocess

    hits = subprocess.run(
        ["grep", "-rn", "^@st.fragment", "ui", "app.py"],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()
    assert len(hits) == 1, hits
    assert "ui/chat.py" in hits[0]


def test_monitor_fragment_has_stable_key():
    import ui.chat as chat_module

    source = Path("ui/chat.py").read_text(encoding="utf-8")
    decorator = source[
        source.index("@st.fragment") : source.index("def _generation_monitor")
    ]
    assert 'key="pkta_generation_monitor"' in decorator
    assert "run_every=0.5" in decorator
    assert callable(chat_module.render_generation_monitor)


def test_monitor_mounted_from_fixed_call_site_on_every_rerun():
    """The single call site must be rendered regardless of the active
    page - it lives in app.py's main() AFTER the page content, never
    inside a conditional page branch."""
    assert "render_generation_monitor(container)" in APP_SOURCE
    # The call is NOT inside the page dispatcher (which only runs for the
    # active page): it is a sibling call after _render_page.
    assert APP_SOURCE.index("_render_page(container, page)") < (
        APP_SOURCE.index("render_generation_monitor(container)")
    )


def test_monitor_writes_no_elements_and_uses_no_outside_containers():
    """The reliability fix: the monitor is a pure poller.

    - no ``st.container()``/``st.chat_message``/``st.markdown``/etc. writes
      inside the fragment body (only session_state + registry reads and
      ``st.rerun(scope="app")``);
    - no module-global paint slot (``_monitor_slot`` is gone);
    - the thinking indicator is rendered by the MAIN script in ``render()``.
    """
    body = CHAT_SOURCE[
        CHAT_SOURCE.index("def _generation_monitor(container) -> None"):
        CHAT_SOURCE.index("def render_generation_monitor(container) -> None")
    ]
    assert "_monitor_slot" not in CHAT_SOURCE  # the global slot is gone
    for forbidden in (
        "st.container()", "st.chat_message", "st.markdown", "st.write(",
        "st.empty()", "st.text(", "st.caption(", "st.button",
    ):
        assert forbidden not in body, f"monitor writes elements: {forbidden}"
    # The one allowed control-flow call from inside the fragment:
    assert 'st.rerun(scope="app")' in body


def test_thinking_indicator_rendered_by_main_script():
    """render() paints the working indicator between the transcript and
    the composer with the REAL current phase (updated via full reruns)."""
    render_body = CHAT_SOURCE[
        CHAT_SOURCE.index("def render(container) -> None:"):
    ]
    assert "_render_thinking(label)" in render_body
    assert 'with st.chat_message("assistant"):' in render_body


def test_no_containers_stored_in_session_state():
    """Streamlit element/container references must never be persisted in
    session_state (they are invalidated by full-app reruns)."""
    import subprocess

    hits = subprocess.run(
        ["grep", "-rn", "st.container()", "app.py", "ui"],
        capture_output=True, text=True,
    ).stdout
    for line in hits.strip().splitlines():
        # Containers are fine as local render variables; the forbidden
        # pattern is assigning them into st.session_state.
        assert "session_state" not in line, line
    session_hits = subprocess.run(
        ["grep", "-rn", "session_state\\[", "app.py", "ui"],
        capture_output=True, text=True,
    ).stdout
    for line in session_hits.splitlines():
        assert "st.container" not in line and "st.empty" not in line, line
        assert "chat_message" not in line, line


def test_monitor_reads_all_state_from_session_state():
    """The fragment's data (job token) comes from session_state, never
    from arguments other than the long-lived service container, or from
    module-global application state."""
    body = CHAT_SOURCE[
        CHAT_SOURCE.index("def _generation_monitor(container) -> None"):
        CHAT_SOURCE.index("def render_generation_monitor(container) -> None")
    ]
    assert 'st.session_state.get("pkta_processing")' in body
    assert 'st.session_state.get("pkta_thread")' in body


def test_scope_fragment_rerun_never_used_outside_fragments():
    """st.rerun(scope="fragment") is never used anywhere (the one
    full-app rerun from the monitor uses scope="app", valid from inside a
    fragment)."""
    import subprocess

    hits = subprocess.run(
        ["grep", "-rn", 'st.rerun(scope="fragment")', "app.py", "ui"],
        capture_output=True, text=True,
    ).stdout
    assert hits.strip() == ""

    assert 'st.rerun(scope="app")' in CHAT_SOURCE


def test_monitor_renders_nothing_when_idle():
    """The always-mounted fragment paints nothing when no job is active,
    so its permanent mount costs no visual space."""
    body = CHAT_SOURCE[
        CHAT_SOURCE.index("def _generation_monitor(container) -> None"):
        CHAT_SOURCE.index("def render_generation_monitor(container) -> None")
    ]
    # Idle session: no phase-check, no rerun (only the guarded transition
    # of a thread it was actually watching can trigger one).
    assert "if view.running:" in body
    assert "return" in body


def test_durable_execution_state_is_the_second_source():
    """Completion is detected from BOTH the in-memory registry and the
    durable ``generation_executions`` row (recovery for reloaded pages /
    second tabs / websocket resets)."""
    assert "_execution_view(" in CHAT_SOURCE
    assert "_durable_running_execution" in CHAT_SOURCE
    assert "active_job_for_thread" in CHAT_SOURCE
    from database.executions import ExecutionStore  # noqa: F401

    schema = Path("database/executions.py").read_text(encoding="utf-8")
    assert "generation_executions" in schema
    assert "reconcile_stale_running" in schema


def test_monitor_detects_running_to_finished_transitions():
    """The recovered-session completion fix: ``pkta_watching`` records the
    thread whose execution was last seen RUNNING; the RUNNING -> finished
    transition of that thread triggers the one completion rerun even when
    the session owns no job token (reloaded page / second tab)."""
    body = CHAT_SOURCE[
        CHAT_SOURCE.index("def _generation_monitor(container) -> None"):
        CHAT_SOURCE.index("def render_generation_monitor(container) -> None")
    ]
    assert "pkta_watching" in body
    assert "watched and watched == thread_id" in body
    assert "st.session_state[\"pkta_watching\"] = None" in body
    # The transition rerun is guarded so an idle session never reruns.
    assert "if view.running:" in body


def test_idempotency_guard_blocks_second_graph_execution():
    """Submissions on a thread with ANY running execution (own job, another
    session's job, recovered execution) are queued, never executed in
    parallel on the same LangGraph thread."""
    submit = CHAT_SOURCE[
        CHAT_SOURCE.index("def _submit_message"): CHAT_SOURCE.index(
            "def _maybe_start_queued"
        )
    ]
    assert "thread_is_generating" in submit
    assert "pkta_queued" in submit
    guard = Path("ui/generation.py").read_text(encoding="utf-8")
    assert "def thread_is_generating" in guard
    assert "def active_job_for_thread" in guard
