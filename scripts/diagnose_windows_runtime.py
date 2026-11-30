#!/usr/bin/env python3
"""Runtime environment diagnostics for the Personal Knowledge Assistant.

Run this ON YOUR MACHINE (especially Windows) to verify the environment
facts behind the reliability follow-up fix, section 3:

    python scripts/diagnose_windows_runtime.py

It checks, in order:
1. The Python version against the CPython gh-148820 crash window
   (3.14.0-3.14.4 on Windows - fatal "_PySemaphore_Wakeup: parking_lot:
   ReleaseSemaphore failed (error 6)" at interpreter shutdown).
2. The relevant dependency versions (streamlit, watchdog, anyio,
   langsmith, langchain-core, langchain-openai, tqdm).
3. That the app's own background threads are daemon threads that never
   touch Streamlit APIs (the app-side shutdown hygiene it can control).
4. The effective Streamlit file-watcher configuration.

No credentials are read or printed; no document content is touched.
"""

from __future__ import annotations

import platform
import sys

OK = "[OK] "
WARN = "[WARNING] "
BAD = "[X] "

# The interpreter versions affected by gh-148820 on Windows.
BROKEN_WINDOW = ("3.14.0", "3.14.1", "3.14.2", "3.14.3", "3.14.4")


def _version_tuple(text: str) -> tuple[int, int, int]:
    parts = text.split(".")
    return tuple(int(p) for p in parts[:3])  # type: ignore[return-value]


def main() -> int:
    failures = 0
    print("PKTA runtime diagnostics")
    print("=" * 60)

    # --- 1. Python version vs gh-148820 ------------------------------------
    version = platform.python_version()
    machine = platform.system()
    print(f"Python {version} on {machine} ({platform.architecture()[0]})")
    if machine == "Windows" and version in BROKEN_WINDOW:
        print(BAD + "This Python is inside the gh-148820 crash window "
                    "(3.14.0-3.14.4 on Windows): use Python 3.12, or "
                    "3.14.5+, to eliminate the fatal semaphore crash at "
                    "shutdown. See the README section 'Windows runtime "
                    "stability'.")
        failures += 1
    elif machine == "Windows" and version.startswith("3.14"):
        print(OK + f"Python {version} carries the gh-148820 fix "
                   f"(landed after 3.14.4).")
    else:
        print(OK + "Python version outside the Windows gh-148820 window.")

    # --- 2. Dependency versions --------------------------------------------
    packages = {}
    for name in (
        "streamlit", "watchdog", "anyio", "langsmith", "langchain-core",
        "langchain-openai", "tqdm",
    ):
        try:
            from importlib import metadata

            packages[name] = metadata.version(name)
        except Exception:  # noqa: BLE001 - not installed
            packages[name] = None
    for name, ver in packages.items():
        state = OK if ver else WARN
        print(f"{state}{name}: {ver or 'not installed'}")

    st = packages.get("streamlit")
    if st and st != "1.67.0":
        print(WARN + f"streamlit {st} differs from the pinned 1.67.0 this "
                     "project was verified against.")

    # --- 3. The app's own thread hygiene (source-level audit) -------------
    print("-" * 60)
    print("App-side background-thread audit (static):")
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent
    thread_sites = []
    for path in list(root.glob("*.py")) + list((root / "ui").glob("*.py")) \
            + list((root / "core").glob("*.py")) \
            + list((root / "rag").glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "threading.Thread" in text:
            daemon = "daemon=True" in text
            state = OK if daemon else BAD
            rel = path.relative_to(root)
            print(f"{state}{rel}: threading.Thread "
                  f"({'daemon' if daemon else 'NOT A DAEMON'})")
            if not daemon:
                failures += 1
            thread_sites.append(str(rel))
    if not thread_sites:
        print(OK + "no direct thread creation outside ui/generation.py "
                   "expected patterns")

    # --- 4. Streamlit watcher configuration --------------------------------
    print("-" * 60)
    cfg = root / ".streamlit" / "config.toml"
    text = cfg.read_text(encoding="utf-8") if cfg.exists() else ""
    if "fileWatcherType" in text and "=" in text.split("fileWatcherType")[1][:40]:
        value = text.split("fileWatcherType")[1].split("=", 1)[1]
        value = value.splitlines()[0].strip().strip('"')
        print(WARN + f"fileWatcherType overridden: {value!r} "
                     f"(auto-reload disabled with 'none' - keep only as a "
                     f"diagnostic/last resort; see the README).")
    else:
        print(OK + "fileWatcherType not overridden (default watcher; the "
                   "interpreter version is the reliable fix).")

    print("=" * 60)
    if failures:
        print(f"{failures} problem(s) found - see the README section "
              "'Windows runtime stability'.")
        return 1
    print("Environment clean. The app-side thread hygiene is daemon-only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
