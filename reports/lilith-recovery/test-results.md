# Lilith Recovery — Test Results (2026-12-28)

## Baseline (before fixes)
- Backend: `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'`
  Ran 1868 tests in 209.8s — FAILED (failures=1, errors=3)
  (template conf drift x2, ws-init mock rot, world-state clock mock rot)
- Frontend: `npm test` — 493 pass, 0 fail
- Frontend orphan src tests (manual): 39 pass, 0 fail

## Final (after fixes, run by parent agent)
- Backend: `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'`
  **Ran 1927 tests in 162.4s — OK** (exit 0; +59 new regression tests)
- Frontend: `npm test` — **547 pass, 0 fail** (exit 0;
  493 baseline + 39 orphan now included + 15 new)
  Note: one heartbeat timer test flaked once under parallel load
  (546/547); made poll-based, then 547/547 on rerun.
- py_compile on all changed backend Python files: OK
- Ruff: not installed in venv; not run. Typecheck/build: not run
  (needs npm install incl. electron postinstall). Vendor error count
  remains UNVERIFIED.

## Focused batches during implementation (all OK)
- Memory integrity: 164 tests (14 new + attachment/character-memory/
  manager-consistency/explicit-persistence)
- Conversation: 102 focused + proactive_v2 70 + group attachment 11 +
  canonical/time 54 + stage4/session 46 + ws reliability/proactive 118
- Core: preference/voice-emotion/ws-init/world-state/proactive contract 61;
  avatar/config/voice-toggle/persistence 21

## Integration (local server, recovery code)
- Proxy Groq healthz OK; server HTTP 200 on localhost:12393.
- First WS chat failed: openai 3.76.1 (unbounded pin) vs httpx Timeout
  TypeError. Fixed by aligning venv to uv.lock (openai 2.15.0,
  httpx 0.28.1) and capping pyproject openai<3.
- edge-tts synthesis failed in this network (SSL wrong version to
  speech.platform.bing.com); turn waited 120s for playback completion
  from a raw probe client. With voice-output OFF + proper
  frontend-playback-complete reply, full turn succeeded:
  init set-model-and-conf (Mili Indonesia), heartbeat-ack,
  voice-output-state persisted:true, ai-final "Hai,saya siap membantu!".
  Voice output restored ON afterwards (persisted:true).
- Browser rendering check: see browser-device-acceptance.md.
- No physical device test, no audible provider test, no production test.

## Update 2026-12-28 12:49 WIB (Ferdi approved bundle rebuild)
- npm ci --ignore-scripts (812 packages) in web-main.
- Typecheck now run: 584 errors total, 582 in vendored WebSDK/MotionSync,
  2 in recovery task-queue.ts (fixed, definite-assignment). Frontend
  tests rerun after fix: 547/547 pass.
- build:web succeeded (vite, 1791 modules, 11.6s):
  assets/main-B7c_HcwI.js 2,082,089B containing voice-output-state,
  heartbeat-ack, stale-handshake guard, quota_exceeded toast markers
  (all absent from old bundle main-Cp0RfRG3.js).
- Bundle installed into backend frontend/ submodule on branch
  recovery/lilith-2026-12-28-static (only index.html + bundle swap).
  Server restarted (died under build RAM pressure) and verified serving
  the new bundle: index references main-B7c_HcwI.js, HTTP 200.
  Submodule pointer in backend repo is dirty until committed.
