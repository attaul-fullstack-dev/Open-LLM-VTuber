# Lilith Recovery — Initial State

Timestamp: 2026-12-28 11:49–12:00 WIB (Asia/Jakarta)
Brief: LILITH_PROJECT_RECOVERY_MASTER_BRIEF_2026-12-27.md (948 lines, read in full)
Machine: Muse VM, Ubuntu 24.04, 4 CPU cores, 7.8 GiB RAM, 150 GB disk (142 GB free), no GPU

## Repositories found

### Backend
- Path: ~/workspace/waifu-trial/ferdi-Open-LLM-VTuber (clone made 2026-12-28)
- Remote: https://github.com/attaul-fullstack-dev/Open-LLM-VTuber.git
- Branch at discovery: main, HEAD 5ecda1e "chore: commit uncommitted baseline artifacts and conf backups" (2026-12-19 21:15 WIB)
- Previous feature commit: d676f26 2026-11-01 (ElevenLabs eleven_v4_turbo migration)
- Working tree at discovery: clean except ignored local files (conf.yaml, .venv/, models/, logs/)
- History: clone was shallow; deepened by 300 commits during recovery (855 commits visible)
- Historical SHAs verified ancestors of HEAD: 9f5b9a1, 9f05a17, 0cae04b, 46f857b, d42e671, 91b192a, d146a56, e4ab958, 44fe3da, b3069f3
- Submodule: frontend @ 9334dc5 (attaul-fullstack-dev/Open-LLM-VTuber-Web, stage7-static-life-widget tip, 2026-10-29) — built static bundle only
- Source: 139 Python files under src/, tests: 97 files / 1868 test functions under tests/
- Recovery branch created: recovery/lilith-2026-12-28

### Frontend source
- Path: ~/workspace/waifu-trial/web-main (clone made 2026-12-28)
- Remote: https://github.com/attaul-fullstack-dev/Open-LLM-VTuber-Web.git
- Branch: main, HEAD 675cf12 "fix(voice): protect persisted Voice OFF from stale initial backend handshake" (2026-11-01)
- Other branches: stage6-final-integration 005447a (source, 2026-08-28), stage6-static-final-integration 21164de (static), stage7-static-life-widget 9334dc5 (static, = backend submodule), feat/mili-voice-output-toggle ab73d72, wip/shizuku-appearance f12c861, backups
- Tests: 41 files in tests/ (493 tests) + 3 orphan test files under src/ (39 tests) not covered by npm test glob
- node_modules not installed; test suite runs on Node 24 built-in runner without install
- Recovery branch created: recovery/lilith-2026-12-28

## Key discovery findings

1. The static bundle served by the backend (9334dc5, 2026-10-29) is OLDER than frontend source main (675cf12, 2026-11-01). Voice-output-state sync, stale-handshake guard, and TTS failure toasts from source are absent from the bundle. The locally running server therefore serves a frontend behind source.
2. Onboarding screen from the 27 Dec screenshot does not exist in frontend source, static bundle, or backend (zero grep hits for onboarding/greeting text/"Lilith"). It came from a build not present in these repositories. R-25 = NOT_FOUND in available code.
3. Production (Ferdi's VPS) was not inspected: no access credentials were provided and none were requested. Production revision/health = UNVERIFIED. Nothing was deployed, pushed, or merged.
4. Local server state at discovery: backend running on localhost:12393 (started 2026-12-28 with Ferdi's approval), conf.yaml generated from template with Groq LLM via local proxy 127.0.0.1:12394 (key in Secure Vault, not in files), edge_tts, sherpa_onnx ASR. This is a local proof only, not production, and not reachable from Ferdi's phone.
5. Historical reports present in repo: reports/overnight/ (Oct 11 evidence), PHASE14_FUTURE_INTENTION_CROSS_SESSION_REPORT.md, MILI_SERVER_STARTUP_SOP.md, docs/implementation/*. Brief-listed sources not found in tree: MILI_HANDOVER.md, MILI_PROJECT_BIBLE.md, MILI_CONTINUATION_BIBLE_2026-10-08.md, OVERNIGHT_MILI_SYSTEM_HARDENING_REPORT(1).md, MILI_3D_CHARACTER_SPEC*.md (recorded as unavailable, contents not invented).

## Baseline test results (before any fix)

- Backend: `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'`
  Ran 1868 tests in 209.8s — FAILED (failures=1, errors=3)
  - ERROR test_proactive_v2 x2: local conf.yaml (from template) lacks proactive_daily_hard_limit and other tuned keys — template drift
  - ERROR test_ws_init_disconnect.test_successful_connection_handshake: mock spec lacks voice_output_enabled (added 2026-11-01, test not updated)
  - FAIL test_world_state.test_fetch_returns_reconciled_snapshot: expected evening, got afternoon — test mocks world_state.datetime but canonical time_provider now supplies the clock, so mock no longer controls fetch path
- Frontend: `npm test` — 493 pass, 0 fail (12.7s)
- Frontend orphan src tests run manually — 39 pass, 0 fail
- Frontend typecheck/build: not run at baseline (needs npm install incl. electron postinstall); vendor error count UNVERIFIED
