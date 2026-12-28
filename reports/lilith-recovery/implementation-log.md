# Lilith Recovery — Implementation Log (2026-12-28)

Branch both repos: recovery/lilith-2026-12-28. No commit/push/merge/deploy.
Every fix below was verified present in code before changing, and has a
regression test. Test counts in test-results.md.

## Backend — memory & data integrity
- R-03: save_character_state / save_attachment_memories fail closed when the
  existing file is corrupt (bytes preserved, False returned); reset no longer
  phantom-succeeds on corrupt store; fsync file+dir in both atomic writers.
- R-05: removed TypeError->overlap delete fallback in websocket handler;
  exact delete removes first identical row only. nantii records not restored.
- R-07: attachment append/delete/clear/cascade under cross-process flock
  transaction lock; cascade returns -1 on save failure and handler reports
  attachment_cascade_failed; summary entries mapped by their index field.
- R-09: duplicate image from a new session refreshes stored session_uid.
- R-06: attachment selection cache invalidated across agents via generation
  counter bumped on delete/clear/cascade.

## Backend — conversation & transport
- R-15 think-tag: think/thinking/reasoning family (case-insensitive,
  attributes, self-closing, unclosed, partial tail) stripped before
  display/history/TTS; emotion extraction skipped inside think content.
- R-15 interrupt: cancel awaited (bounded), no duplicate ai row when the
  provisional row already persisted under the turn msg_id, finished task
  adds no rows.
- R-15 group: stable msg_id per member turn, canonical ai-final emitted per
  member whose row persisted, for/else log bug and first-responder metadata
  bug fixed, skip_history honored.
- R-18: proactive budget save uses uuid temp + per-file lock + fsync;
  budget cache keyed per character (conf_uid), evicted after persist when
  the character's last client disconnects.
- R-20: due parsing (duration/quantity not deltas, jam context required,
  invalid time undated not clamped, minggu depan +7d, tahun depan +1y),
  timezone fallback Asia/Jakarta instead of server-local, plan expiry
  (24h grace, past-due rendering), pending sort by parsed instant.
- R-16: uvicorn ws_ping_interval/timeout pinned at 20s. Not a 1006 fix claim.

## Backend — core
- R-31: characters/en_nuke_debate.yaml shizuku-local -> shizuku (+test that
  every shipped character reference resolves in model_dict.json).
- X-03: proactive tuned keys added to both config templates; local conf synced.
- R-10: preference keyword matching word-anchored with Indonesian prefixes;
  negation window and roleplay-frame guard. Phase 2A gate untouched.
- R-27: emotion audio tags gated to ElevenLabs v3 model ids only.
- R-29: live2d_model=None guards at initial messages, init-config,
  config-switch reply, emotion extraction.
- R-30: load_from_config snapshot/rollback of all subsystems + deep-copied
  configs; failed avatar init clears stale model.
- R-26: voice toggle checks persistence result, broadcasts persisted flag,
  parses string "false" correctly.
- X-04: CORS allow_credentials=False (wildcard origin, no auth cookies).
- X-01: .gitignore now covers conf.yaml.backup* (tracked backups untouched,
  contents never opened; removal/rotation is Ferdi's decision).
- Baseline test rot fixed: ws-init mock voice_output_enabled, world-state
  fetch test mocks canonical utcnow, voice-emotion fake declares v3 model,
  voice toggle expectations include persisted flag.

## Frontend (web-main)
- R-36: npm test includes src/**/*.test.ts (39 orphan tests now run).
- R-32: kScale idempotent via rawKScale + clamp 0.5-4.5; animateEase stops.
- R-28: TaskQueue clear detaches active task; new tasks wait for it to
  settle (no overlapping audio), anti-wedge semantics preserved.
- R-26: voice-output store no longer writes quick-mute; stale backend
  confirmation sequence guard.
- R-08: sent attachments cleared in both postSend branches; captured
  camera/screen images trimmed against combined cap 10 with toast (en/id/zh).
- R-21: Life State clamp uses offsetParent origin; load clamp without size.
- R-22: widget drops below mobile drawer (z20) when sidebar open on mobile.
- R-24: resize re-clamps anchor so panel+handle stay in viewport.
- R-14b: pending resync rows preserve name/avatar/timestamp/type end-to-end.
- R-16: frontend heartbeat sender (25s) with start/stop lifecycle +
  heartbeat-ack handling.
- Flaky heartbeat timer test made poll-based after failing under load.

## Not done, deliberately
- No production deploy/merge/push; no data deletion; no memory restore.
- No Phase 2B/desires, no custom avatar/sprite, no Visual Self-Identity,
  no 3D/VRM, no onboarding redesign (component absent), no second-scheduler
  merge, no paid ElevenLabs calls, no npm install/typecheck/build.
