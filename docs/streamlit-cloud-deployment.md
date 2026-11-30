# Deploying on Streamlit Community Cloud

A complete guide for deploying the Personal Knowledge & Task Assistant
(PKTA) on [Streamlit Community Cloud](https://share.streamlit.io/), written
for a first-time Streamlit deployer. It complements the README (which covers
local development) — nothing here changes how the app runs locally.

---

## 1. What you are deploying

| Item | Value on Community Cloud |
| --- | --- |
| Entry point | `app.py` (repository root) |
| Python version | **3.12** (the platform default and the version this project's test suite verifies) |
| Dependencies | `requirements.txt` (repository root, CPU-only PyTorch — no CUDA, no GPU) |
| Theme | the existing dark theme from `.streamlit/config.toml` (unchanged) |
| Secrets | the contents of `.streamlit/secrets.toml.example`, pasted into the platform's **Secrets** field |
| Access protection | a shared presentation password gate (`PKTA_DEPLOYMENT_MODE = "streamlit_cloud_demo"`) |
| Storage | temporary `/tmp/pkta-demo-data/` (SQLite + Qdrant local mode, per-session only) |

The provider chain is unchanged: **Cloudflare Workers AI GLM-4.7-Flash
(primary) → OpenRouter NVIDIA Nemotron 3 Ultra (first fallback) → optional
OpenAI/Anthropic**, with optional Tavily web search and LangSmith tracing.

---

## 2. Prepare the GitHub repository

Community Cloud deploys **from a public GitHub repository** (a private repo
requires a paid plan). You need `app.py` and `requirements.txt` at the
repository ROOT — not nested one folder deep.

Expected root structure (this project as pushed):

```
personal-knowledge-task-assistant/
│
├── app.py                 <- main file (root level)
├── requirements.txt       <- dependencies (root level)
├── README.md
├── pytest.ini
│
├── .streamlit/
│   ├── config.toml        <- dark theme (committed)
│   └── secrets.toml.example  <- template (committed; the filled-in copy is NOT)
│
├── config/
├── core/
├── database/
├── graph/
├── rag/
├── tools/
├── ui/
├── docs/
├── samples/
└── tests/
```

**Never commit these** (the project's `.gitignore` already excludes them):

- `.env` — local credentials
- `.streamlit/secrets.toml` — the filled-in secrets template
- `data/`, `*.db`, `*.sqlite3`, `*.db-wal`, `*.db-shm` — your local data
- Qdrant local files (inside `data/`)
- `.venv/`, `venv/`, `__pycache__/`

`.streamlit/secrets.toml.example` MUST stay tracked — it is the template,
not a secret. Verify before pushing:

```bash
git check-ignore .streamlit/secrets.toml     # -> prints the path (ignored)
git check-ignore .streamlit/secrets.toml.example   # -> prints nothing (tracked)
git ls-files | grep -E "\.env$|secrets\.toml$"     # -> no output (good)
```

### Command-line upload (no GitHub Desktop needed)

From the project root:

```bash
git init
git add .
git commit -m "PKTA: deployment-ready project"
git remote add origin https://github.com/<your-user>/<your-repo>.git
git branch -M main
git push -u origin main
```

If `git` is not installed, the GitHub web interface ("Add file → Upload
files") works too: drag the project folder's contents in so that `app.py`
sits at the root of the repository.

---

## 3. The secrets template

The application reads configuration from **Streamlit secrets** on the cloud
(`st.secrets`), with this precedence (highest first):

```
explicit process env vars  >  Streamlit secrets  >  local .env  >  defaults
```

Everything the hosted app needs is in the template:
**`.streamlit/secrets.toml.example`** — the same file this guide tells you
to paste into the platform's Secrets field.

### Filling it in

1. Open `.streamlit/secrets.toml.example`.
2. **REQUIRED — Cloudflare (primary model):**
   - `CLOUDFLARE_ACCOUNT_ID` — Cloudflare dashboard → any domain's
     **Overview** page (bottom right), or Workers AI → Use REST API.
   - `CLOUDFLARE_API_TOKEN` — dashboard → **Workers AI → Use REST API →
     Create a Workers AI API Token**.
3. **REQUIRED — OpenRouter (first fallback):** `OPENROUTER_API_KEY` — create
   a free key at <https://openrouter.ai/keys>.
4. **REQUIRED — demo gate:** `DEMO_ACCESS_PASSWORD` — a long, random,
   private password. Anyone who has it can use the shared demo workspace.
5. **Optional** (leave as-is if unused): `TAVILY_API_KEY`
   (<https://app.tavily.com>, web search), `LANGSMITH_API_KEY` (tracing),
   `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` (extra fallback providers).
6. Keep `PKTA_DEPLOYMENT_MODE = "streamlit_cloud_demo"` and the
   `/tmp/pkta-demo-data` storage paths as they are.

TOML is typed: booleans are `true`/`false` (unquoted), numbers unquoted,
strings quoted. A quoted `"true"` is a string and will be rejected.

### Local use of the same file (optional)

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit the copy; it is git-ignored and never committed
```

Never commit the filled-in file. If a secret ever lands in Git history,
removing it from the latest commit is NOT enough — **rotate that API key**
(the old value remains in earlier commits).

---

## 4. Deploy on Streamlit Community Cloud — exact steps

1. Open <https://share.streamlit.io/> and **Sign in with GitHub** (authorize
   Streamlit to read your repositories).
2. Select **Create app** ("Deploy an app" on some layouts).
3. Choose **Existing repo? / Paste the repository URL** and pick (or paste)
   the repository you pushed above.
4. Branch: `main` (or the branch you want to track).
5. Main file path: `app.py` (already at the repository root).
6. App name / URL slug: choose freely.
7. Open **Advanced settings**:
   - **Python version: 3.12** (matches the verified dependency matrix).
   - **Secrets field**: paste the ENTIRE contents of your completed
     `secrets.toml` (or the edited `.streamlit/secrets.toml.example`).
     The platform expects the TOML *contents* in this field — do NOT commit
     the file to GitHub.
8. **Deploy**.

The first build takes several minutes (see the next section). Watch the
progress bar; then the app URL opens.

---

## 5. First startup expectations

- **Dependency installation** (torch CPU wheel included) happens on the
  platform's build machine — expect a few minutes.
- **The embedding model downloads once** (~90 MB, sentence-transformers/
  all-MiniLM-L6-v2, CPU-only) into the container's cache on first use.
- The app **may restart during setup** — that is normal container warm-up.
- CPU-only by design: `requirements.txt` pins the PyTorch CPU wheel index
  (`--extra-index-url https://download.pytorch.org/whl/cpu`), so no CUDA /
  NVIDIA packages are pulled. Do not remove that line.
- With no browser open, resources stay idle; the embedding model is warmed
  in a background thread after the access gate unlocks.

Open **Manage app → Logs** (or the `⋮` menu → **Logs**) to follow all of
this live.

---

## 6. Hosted storage limitations (read before the demo)

The app boots with `PKTA_DEPLOYMENT_MODE = "streamlit_cloud_demo"`, which:

1. shows a dismissible notice — *"Demo mode: documents, conversations,
   tasks, and saved preferences use temporary cloud storage. They may be
   cleared when the application restarts or redeploys. Do not upload
   confidential or personal documents."*;
2. stores ALL data under the configured temporary paths
   (`/tmp/pkta-demo-data/`), never inside the repository:

```
/tmp/pkta-demo-data/
├── qdrant/          <- local-mode vector index
├── app.db           <- SQLite: chats, tasks, documents, memory, executions
└── checkpoints.db   <- LangGraph checkpoint database (approvals survive)
```

**`/tmp` does not survive container restarts or redeploys.** That is
acceptable for a live presentation where demo documents are uploaded during
the session. It is NOT permanent storage.

| Mode | Location | Persists? |
| --- | --- | --- |
| Local development | `./data/` | Yes — on your disk |
| Hosted demo (this) | `/tmp/pkta-demo-data/` | Only until restart/redeploy |
| Future durable cloud | external managed DB / hosted Qdrant | Yes — requires genuinely durable external storage, a deliberate migration when needed |

Do not describe the hosted data as persistent in your presentation — the
UI notice already says it is temporary. Storage initialization is modular
(`DATA_DIR` / `QDRANT_PATH` / `SQLITE_PATH` / `CHECKPOINT_DB_PATH` in the
secrets), so a durable external service can be wired in later without an
emergency refactor.

---

## 7. The demo access gate (what it is and is NOT)

With `PKTA_DEPLOYMENT_MODE = "streamlit_cloud_demo"`, visitors must enter
`DEMO_ACCESS_PASSWORD` before anything renders. Comparison is
constant-time (`hmac.compare_digest`); the stored password is never
displayed or logged; authentication lives only in the current browser
session; the sidebar offers **Log out of demo**; and the gate runs BEFORE
Qdrant, SQLite, the embedding model, or any model client initializes.

**Fail-closed:** demo mode with a missing/placeholder password shows
"This deployment is locked" and never exposes the app.

This is a shared presentation lock, NOT authentication. Everyone with the
password shares the same documents, chats, tasks, and preferences. It
provides no accounts, no per-user separation, no multi-tenant security.
Use only synthetic demo data on the cloud.

Local development (`PKTA_DEPLOYMENT_MODE = "local"`, the default) never
sees the gate and needs no password.

---

## 8. Smoke test after deployment (~5 minutes)

1. Open the deployed URL → the password gate appears.
2. Enter `DEMO_ACCESS_PASSWORD` → **Unlock** → the app loads with the
   temporary-storage notice.
3. Sidebar → **Documents** → upload a sample TXT
   (`samples/LearningGoals.txt` from the repository works).
4. New Chat → ask a question about the file, e.g. *"What learning goals are
   listed in my notes?"*
5. Verify the answer cites the document (the citation footer).
6. Ask: *"Propose a task to review the learning goals weekly."*
7. Approve the task proposal in the approval card.
8. Sidebar → **Tasks** → verify the task appears, exactly once.
9. While a response generates, click **Stop** → generation stops; the
   input is restored.
10. **Log out of demo** → the gate returns; the password is required
    again.

If step 4 or 6 fails with a provider error, open the deployment logs and
check the credentials (section 9).

---

## 9. Common deployment errors

| Symptom (in Logs or the app) | Cause → fix |
| --- | --- |
| Build fails while `pip install -r requirements.txt` runs | Check the log's pip lines; usually a transient network error — **Reboot app**. Verify Python 3.12 was selected. |
| Red banner: "...CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN (is/are) not set" / "still contains its template placeholder" | Secrets missing or not filled in: App settings → Advanced settings → Secrets → paste the COMPLETED template → Save → Reboot app. |
| Red banner about `OPENROUTER_API_KEY` | Same: fill the OpenRouter key in Secrets. |
| "This deployment is locked" | Demo mode has no usable `DEMO_ACCESS_PASSWORD` (missing or still `CHANGE_THIS_...`). Set it in Secrets and reboot. |
| App shows "Incorrect password" | The visitor's password differs from the one in Secrets — re-share the current one. |
| Everything resets after a redeploy | Expected: hosted `/tmp` storage is temporary (section 6). Re-upload demo documents. |
| `Invalid timeout: expected ... httpx2.Timeout` in logs | The deployed requirements.txt no longer pins `httpx2<2.17` — restore the pin (the provider tests enforce it). |
| First response very slow | Embedding-model download + warm-up on first use; subsequent responses are fast. |
| 429 / rate-limit from the free Nemotron fallback | Free-tier cap; the chain moves on automatically; configure `ANTHROPIC_API_KEY` for an extra fallback. |
| "No secrets found" warnings at boot | No Secrets configured at all — paste the template contents in Advanced settings. |

Identifying a missing credential vs. a broken dependency: a credential
problem shows as a red banner in the APP plus an explicit variable name in
the log's configuration lines; a dependency problem fails during the
"Installing dependencies" phase before the app ever boots.

---

## 10. Maintenance

- **Push an update:** commit to `main` and push; Community Cloud redeploys
  the app automatically (the container restarts; `/tmp` data is cleared).
- **Change secrets:** App settings → Advanced settings → Secrets → edit the
  TOML → Save; then **Reboot app** for a clean restart.
- **Restart / reboot:** the `⋮` menu → **Reboot app** (keeps secrets, clears
  ephemeral state).
- **Logs:** the `⋮` menu → **Logs** — dependency install, startup
  configuration checks, `[chat]`/`[ui]` lifecycle lines, and provider
  errors all appear there.
- **Verify the model provider:** ask any question and watch the Logs for
  the provider lifecycle lines; the Settings page in the app also shows the
  active provider chain without exposing keys.

---

## 11. How this was verified locally (Linux, Python 3.12)

The full deployment-readiness matrix was executed in this project's Linux
sandbox before delivery:

```bash
pip install -r requirements.txt     # CPU-only torch; no CUDA packages
python -m compileall .              # every module compiles
python -m pytest                     # 547 tests pass
streamlit run app.py                 # boots, serves HTTP 200
```

Hosted-mode checks on a live headless instance
(`PKTA_DEPLOYMENT_MODE=streamlit_cloud_demo`):

- the gate renders and blocks ALL heavyweight initialization (no data
  directories are created before unlock);
- correct password → app renders: temporary-storage notice, sidebar,
  **Log out of demo**; `/tmp/pkta-demo-data/{qdrant, app.db,
  checkpoints.db}` created on first use;
- missing password → fail-closed "This deployment is locked", nothing
  initialized;
- pasting the UNEDITED template → precise, actionable validation errors
  (placeholder credentials detected as missing; no raw provider errors).

No live Community Cloud account was available in the sandbox, so the final
cloud deployment itself is yours: the project is deployment-ready, and this
guide is the exact procedure.
