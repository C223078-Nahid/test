# Reliability Fix Report — Stuck "Generating response..." & WebSocket Lifecycle

This report documents the diagnosis and fix for the reported behaviour:

> After submitting a message, the chat interface remains stuck displaying
> "Generating response..." even though the response was generated and
> persisted. Navigating to another chat and returning makes the completed
> assistant response visible. The Windows console also showed a traceback:
> `RuntimeError: Unexpected ASGI message 'websocket.send', after sending
> 'websocket.close'.`

## 1. Actual root cause of the stuck-generation behaviour

Message submission, background execution, and persistence were already
correct: `ui/generation.py` ran the LangGraph workflow in a worker thread,
`final_response` appended the AIMessage to the checkpoint, and the result
was durable. The failure was in the **completion→UI notification path**,
which depended on a single, fragile chain:

1. the `@st.fragment(run_every=0.5)` monitor had to keep receiving
   frontend auto-rerun ticks;
2. each tick painted the live progress indicator into a module-global
   `st.container()` slot **created outside the fragment** (Streamlit's
   outside-container mechanism), which only works if the fragment also
   wrote to that container during the last full-app run;
3. the terminal transition then had to call `st.rerun(scope="app")`
   from inside the fragment.

Any break in that chain (a tick landing in the window where a
`st.rerun()` aborted the script before the fragment re-mounted; the
auto-rerun timer being disarmed by a websocket hiccup, a backgrounded
tab, or a platform-specific timing difference on Windows/Python 3.14; or
an exception inside the fragment run — which Streamlit swallows and
renders at the fragment's own position below the fold) left the job
un-consumed and the UI permanently showing "Generating response...":
the composer was disabled because `pkta_processing` still held a token
whose job was already terminal, and nothing ever triggered the rerun
that would consume it and render the persisted answer. Switching chats
executed `render()`, whose stale-job check consumed the terminal job and
re-rendered the transcript from the checkpoint — which is exactly why
"navigate away and come back" made the response appear.

The sandbox reproduction (Streamlit 1.67, Linux/Python 3.12, scripted
mock provider) confirmed the happy path worked there, i.e. the failure
was environmental/timing-dependent — and a second, *reproducible* variant
was found and fixed during verification: a session that reloaded while
an execution was running recovered the generating state but never
received the completion refresh, because the monitor only detected
"running", never the running→finished transition of a job it did not
own. That is the same failure class as the user's report.

## 2. The WebSocket exception

`starlette_websocket.py:_sender` logs `Error sending websocket payload:
RuntimeError: Unexpected ASGI message 'websocket.send', after sending
'websocket.close'` when the per-session sender task tries to deliver a
queued ForwardMsg after the ASGI websocket already closed — Streamlit's
own teardown race when a browser tab disconnects (close/refresh/network
hiccup) while messages are still being produced. It is a **symptom**, not
the cause of the stuck UI, and it is internal to Streamlit/Starlette —
not patchable at the application level (and per the task, not patched).
What the application CAN do — and now does — is stop producing
app-level UI traffic that has nowhere to go:

- the worker thread never calls a Streamlit API (it never did);
- the monitor fragment writes **no elements at all** between phase
  changes (the old design repainted the indicator twice a second, which
  also made send-after-close noise more likely);
- completion is recorded in durable storage, so a disconnected browser
  simply finds the result on reconnect.

## 3. Why switching chats made the response appear

`render()` has always re-read the thread from the LangGraph checkpoint
and consumed a terminal stale job on full-app reruns. Chat switching
triggers full-app reruns; the first one after completion therefore
rendered the persisted answer. The fix makes the SAME refresh happen
automatically, without navigation, and additionally lets ANY session
(reloaded page, new tab) recover the state.

## 4. Files and components modified

| File | Change |
|---|---|
| `database/executions.py` | NEW — `generation_executions` store: execution ids, statuses (`running/completed/failed/cancelled`), phases, provider/model, timestamps, error; startup reconciliation of orphaned RUNNING rows. |
| `core/lifecycle.py` | NEW — `[chat]`/`[ui]` lifecycle logging (execution started, phases, response persisted, terminal state, session notified / recovered), stderr handler like the existing `[error-diag]` logger. |
| `ui/generation.py` | Durable row written BEFORE the worker starts and closed AFTER the assistant message is persisted (mapping `DONE→completed` etc.); phase reporting also updates the row; worker-start failure closes the row; `active_job_for_thread()` and `thread_is_generating()` for recovery + idempotency. |
| `ui/chat.py` | Monitor fragment is now a PURE POLLER: no outside-container writes, no `_monitor_slot`, no element writes at all. Thinking indicator, disabled composer, and Stop are rendered by the MAIN script with the real phase. Completion detection: session token job, recovered job for the active thread, durable row; `pkta_watching` records the watched thread so the running→finished transition always triggers the completion rerun. Unified `_ExecutionView`. Stop works for recovered jobs. Idempotency guard queues instead of starting a second graph execution. |
| `app.py` | Wires `ExecutionStore` (schema + startup reconciliation), mounts `render_generation_monitor(container)`, attaches the lifecycle log handler. |
| `tests/test_fragment_lifecycle.py`, `tests/test_followup2_acceptance.py`, `tests/test_followup3_ui.py` | Updated to the new contracts (pure poller, no outside-container writes, DB-backed state, idempotency). |
| `tests/test_execution_state.py` | NEW — store CRUD/reconciliation, worker ordering guarantees, failure/cancel paths, idempotency guard, recovery view resolution. |
| `docs/architecture.md`, `README.md` | New §8.3 documenting the durable execution state and completion synchronisation. |

No dependency changes: the pinned matrix (Streamlit 1.67.0, LangGraph
1.2.24, Python 3.12 verified / 3.14.5+ per the existing README guidance)
is unchanged.

## 5. Generation-state management

States: `running → completed | failed | cancelled` (idle = no row / no
job). Each request: unique execution id → durable RUNNING row (with
thread id, user text, provider/model) → worker executes the graph →
assistant message persisted to the checkpoint → row closed. Failure
stores the user-safe error and preserves the message; Stop marks
`cancelled` and the graph emits the stopped marker. State is per
(thread_id, execution_id) — Chat 1 generating never affects Chat 2 (the
composer state resolves through the unified view for the ACTIVE thread
only).

## 6. Chat synchronisation after completion

Three independent, redundant paths: (1) the monitor fragment's terminal
consume + `st.rerun(scope="app")`; (2) the `pkta_watching` running→finished
transition rerun (covers recovered/foreign executions); (3) any full-app
rerun re-resolves the durable state (belt and braces). Phase changes
trigger one full rerun each so the indicator tracks real progress;
between changes the fragment sends nothing.

## 7. Verification summary

- pytest suite: **425 passed** (includes 16 new execution-state tests
  and the updated fragment-lifecycle contracts).
- Browser E2E against the running app (scripted mock provider):
  A normal completion without navigation; B chat switching during
  generation (no cross-chat leak, no duplicates); C browser
  reload mid-generation (background completion persisted; the reloaded
  session RECOVERED the generating state and auto-refreshed on
  completion); D page navigation during generation (exactly 2 model
  requests — no duplicates, no stuck state); E Stop (CANCELLED row,
  stopped marker, input restored, next request works); F all providers
  unavailable (friendly error, composer restored, next request works);
  G human approval preserved across chat switches, task saved exactly
  once; tab-close mid-generation (worker completed silently, ZERO
  websocket errors in the app log).
- Windows/Python 3.14: not executable in this sandbox; the existing
  README guidance (Python 3.12, or 3.14.5+ on Windows — 3.14.0–3.14.4
  carry CPython gh-148820) remains the recommendation, and the fix is
  platform-independent application logic.

## 8. Remaining limitations

- A single in-flight model HTTP call cannot be aborted (synchronous
  clients); Stop takes effect at the next safe point (documented).
- The rare Streamlit-internal "fragment ... does not exist anymore"
  warning can still appear when a tick lands in the abort window of an
  `st.rerun()`; it is benign and self-healing.
- The websocket send-after-close traceback itself remains a
  Streamlit/Starlette teardown artifact (logged, harmless); the app no
  longer amplifies it.
