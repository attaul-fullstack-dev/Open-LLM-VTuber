# Lilith Recovery — Task Ledger R-01..R-38

Date: 2026-12-28. Statuses use brief labels. Evidence detail in
issue-reproduction.md and implementation-log.md. Backend HEAD at start:
5ecda1e (main). Frontend source HEAD: 675cf12 (main). Static bundle:
9334dc5. Recovery branch both repos: recovery/lilith-2026-12-28.
No commit, push, merge, or deployment was performed.

| ID | Status after recovery pass | Evidence / action |
|---|---|---|
| R-01 | CONFIRMED_PRESENT | Rediscovery done; initial-state.md. All historical SHAs verified ancestors of HEAD. Production VPS UNVERIFIED (no access). |
| R-02 | CONFIRMED_FIXED | Explicit-save + STORED/FAILED receipts present (memory_receipt.py), 9f5b9a1 ancestor of HEAD, tests pass. |
| R-03 | PARTIAL -> improved | Corrupt-load overwrite fixed fail-closed (character + attachment), fsync added. Real production disk injection still not done (prohibited without approval). |
| R-04 | CONFIRMED_FIXED | List re-reads authoritative store; overview per category; tests pass. Episodic window bound is by design with search. |
| R-05 | CONFIRMED_FIXED | Exact delete present; TypeError overlap fallback removed; exact deletes first identical row only. Deleted nantii records NOT restored. |
| R-06 | PARTIAL -> improved | Backend retrieval fresh via stamp; attachment selection cache now generation-invalidated across agents. Memory Manager UI in another client still gets no push (needs broadcast design). |
| R-07 | PARTIAL -> improved | Lost-update lock (cross-process flock), summary index mapping, cascade failure signal fixed. MIME magic-byte verification still absent; svg allowed. |
| R-08 | PARTIAL -> improved | 1-10 images, X top-right present; sent-attachment clear in keep branch and capture+upload cap fixed. |
| R-09 | PARTIAL -> improved | Dedupe/cascade cross-session fixed. Purge still cannot erase transcript/summary/facts copies; reported honestly via complete:false. |
| R-10 | PARTIAL (gate NOT ACCEPTED) | Derivation present; substring false positives + negation/roleplay guard fixed. Phase 2A manual acceptance still required; not auto-passed. |
| R-11 | NOT_FOUND (correctly inactive) | No desires structure, no Phase 2B flag. Blocked on R-10 acceptance. |
| R-12 | CONFIRMED_PRESENT | Goal lifecycle correct, regression tests pass. |
| R-13 | CONFIRMED_PRESENT | Values/persona separation intact, no values store invented. |
| R-14 | PARTIAL -> improved | Transcript fail-closed confirmed; pending-row resync field loss (name/avatar/timestamp/type) fixed in frontend. |
| R-15 | BROKEN -> fixing | Think-tag leak, interrupt duplicate row, group ai-final absence proven; fixes in conversation pass. Divider spacing UNVERIFIED. |
| R-16 | PARTIAL, ROOT_CAUSE_UNPROVEN | Lifecycle/reconnect/recorder present. Frontend heartbeat sender added; uvicorn ws ping pinned. 1006 root cause still not proven; not claimed fixed. |
| R-17 | CONFIRMED_FIXED + REGRESSION_PASS | Four Oct-11 fixes present, 24/24 focused tests. Residual future-stamp gaps noted in issue-reproduction. |
| R-18 | PARTIAL -> improved | Budget per-character cache, uuid temp + lock + fsync in conversation pass. World-state cross-process CAS and save-retry still open. |
| R-19 | PARTIAL | ADL chain present, no extra LLM. Second reminder scheduler bypassing gate/budget remains a design decision for Ferdi; not merged unilaterally. |
| R-20 | PARTIAL -> improved | Due-parsing, timezone fallback, plan expiry, ordering fixes in conversation pass. Fake-clock purity and relative-word rendering remain partial. |
| R-21 | PARTIAL -> improved | Drag geometry/z-order present; clamp origin + load-clamp fixed. |
| R-22 | BROKEN -> fixed | Widget z60 over mobile drawer; now drops below drawer when mobile sidebar open. Needs device acceptance. |
| R-23 | PARTIAL | Event-driven fetch only; mood/state stale during idle by design (no polling test locks this). Clock/timezone correct. Push/polling is a product decision. |
| R-24 | PARTIAL -> improved | Resize re-clamp fixed. Pinch absent by design; magnet absent. Touch scroll inside panel still blocked by touchAction none. |
| R-25 | NOT_FOUND | Onboarding screen absent from frontend source, static bundle, and backend. Screenshot build not in these repos. Blocker: need that build/source. |
| R-26 | PARTIAL -> improved | Toggle present; backend persistence honesty + string bool parsing fixed; frontend quick-mute independence + stale confirmation guard fixed. Bundle still older than source. |
| R-27 | PARTIAL | Mapping present; emotion tags now gated to ElevenLabs v3 models only. Live provider rendering UNVERIFIED (no paid calls). Template TTS is edge_tts (tags no-op there). |
| R-28 | PARTIAL -> improved | TaskQueue clearQueue concurrency fixed. Load-race/claimant races identified, not browser-reproduced. |
| R-29 | CONFIRMED_FIXED -> hardened | Startup fail-soft present; remaining live2d_model=None deref sites guarded. |
| R-30 | PARTIAL -> improved | Config switch rollback snapshot added; failed avatar init clears stale model instead of reporting success with old avatar. |
| R-31 | CONFIRMED_FIXED | characters/en_nuke_debate.yaml shizuku-local -> shizuku; regression test validates all shipped references. |
| R-32 | BROKEN -> fixed | kScale exponential inflation made idempotent + clamped; animateEase RAF leak stopped. |
| R-33 | NOT_FOUND | No custom avatar asset, no Live2D/sprite mode switch. Needs approved product spec + asset. |
| R-34 | NOT_FOUND | Visual Self-Identity not implemented. Extra vision/provider calls need Ferdi approval. |
| R-35 | NOT_APPLICABLE | 3D/VRM draft only, not started. |
| R-36 | PARTIAL -> improved | Frontend tests 547/547 incl. 39 orphan tests now in npm test. Typecheck/build need npm install; vendor error count UNVERIFIED. |
| R-37 | REGRESSION_PASS (pending final full run) | Baseline backend 1868 (1F/3E), frontend 493/493. Final counts in test-results.md. |
| R-38 | BLOCKED | Production revision/health UNVERIFIED (no VPS access). Deploy/merge/push require Ferdi approval. Critical: 5 conf.yaml.backup_* files are tracked in the public repo; contents not opened; key rotation + history purge decision needed. |

## Additional discovered defects (separate rows)

| ID | Status | Evidence |
|---|---|---|
| X-01 | BROKEN (security) | conf.yaml.backup_* tracked in public GitHub repo since 5ecda1e. .gitignore now covers conf.yaml.backup*; removal/history rewrite/key rotation need Ferdi decision. |
| X-02 | PARTIAL | Static frontend bundle (9334dc5) older than source main (675cf12); served UI lacks Nov voice fixes. Rebuild+submodule update needs npm install approval/CI. |
| X-03 | CONFIRMED_FIXED | Template conf drift: proactive tuned keys missing from both config templates; added, local conf synced. |
| X-04 | CONFIRMED_FIXED | CORS allow_credentials with wildcard origin; set False (no auth cookies exist). |
| X-05 | UNVERIFIED | WebSocket has no authentication; anyone reaching the port can chat and delete memory. Acceptable only if port is private; auth design needs Ferdi decision. |
