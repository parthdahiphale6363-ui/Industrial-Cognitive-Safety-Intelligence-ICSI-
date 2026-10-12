# ICSI Platform — Hard Rules for Contributors
# Copy of the rules agreed on 2026-09-25. Every contributor must read this before touching the repo.

## HARD RULES (never break these)

1. **Do NOT modify existing files**, except:
   - (a) registering new FastAPI routers in `icsi/api_gateway.py`
   - (b) adding a small read-only helper if truly unavoidable.
   Tell the reviewer exactly what you changed and why.

2. **All new code** goes in NEW packages:
   `icsi/events/`, `icsi/investigation/`, `icsi/condition/`, `icsi/rules/`,
   `icsi/investigator/`, `icsi/synth/`, `icsi/causal/`, `icsi/adapt/`,
   plus scripts in `training/` and tests in `tests/`.

3. **Work on a git branch per phase** (`feat/<name>`). Never work on main.
   Commit after every small success.

4. **`smoke_test.py`** in the root must be run BEFORE and AFTER every change.
   If it fails, revert to the last good commit and fix before continuing.

5. **Do not install, upgrade or remove any dependency** without asking first.
   List new dependencies with exact versions and reason.
   Never upgrade numpy, torch, ultralytics or opencv-python on your own.

6. **Never run destructive commands** (rm -rf, git reset --hard, force push,
   dropping databases, deleting model files or data) without explicit approval.

7. **Never invent results.** Every number (accuracy, mAP, precision, recall, latency)
   must come from a script you ran, with the command and real output shown.
   If you could not run something, say so.

8. **Never hardcode secrets.** Use `.env` and `python-dotenv`. Never print API keys.
   (`groq_service.py` has a hardcoded key — that is a known legacy issue; do NOT copy it.)

9. **The Groq LLM must NEVER output executable code.**
   It outputs JSON validated against a strict pydantic schema.
   Invalid output is rejected or retried twice, then rejected.

10. **Every new module needs:**
    - Type hints
    - Docstrings
    - pytest tests
    - Error handling (no bare `except:`)
    - Logging (`logging.getLogger("icsi.<module>")`)
    - A README section documenting it

11. **Use metres, not pixels**, wherever geometry matters.
    If no camera calibration exists, add a per-camera calibration config (homography points)
    and label results "uncalibrated" until it is set.

12. **Every new feature must be behind a config flag** (default OFF or safe)
    so the existing pipeline behaves exactly as before when it is disabled.
    Flag file: `feature_flags.json` in the project root.

13. If anything is ambiguous or missing (data, weights, class names, camera info), **ASK**.
    Do not guess.

14. If a task fails **twice with the same error**, STOP, show the full traceback
    and diagnosis, and wait. Do not loop.

15. **Keep tasks small**: one module or one file group at a time.
    Do not attempt several phases at once.
