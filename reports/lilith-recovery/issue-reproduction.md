# Lilith Recovery — Issue Reproduction Summary (2026-12-28)

Method: four read-only audit passes over backend + frontend source,
reconciled against the brief; every fix below was verified in current
code (file/function evidence in audit notes) before changing. Baseline
test failures reproduced by running both suites.

## Proven broken at baseline, now fixed
- Backend suite 1F/3E (template drift, mock rot, clock mock rot).
- Corrupt character/attachment store overwritten by next save (data loss).
- Exact-delete TypeError fallback re-enabled overlap deletion.
- Attachment lost-update concurrency; summary index mis-mapping;
  dedupe/cascade cross-session loss; cross-client selection cache stale.
- Think-tag content leaked to display/history; interrupt duplicated the
  AI row; group turns never emitted ai-final.
- Proactive budget per-client over per-character file; fixed temp path.
- Future-intention due parsing (duration/quantity/weekday/invalid time),
  server-local timezone fallback, plans pending forever, string sort.
- Preference derivation substring false positives (great/display/already/
  domain), no negation/roleplay guard.
- Emotion tags could attach to ElevenLabs v4; voice toggle claimed
  persistence on failed write; string "false" parsed truthy.
- live2d_model=None derefs on connect/config paths; config switch
  half-apply with stale avatar; shipped shizuku-local reference invalid.
- Frontend: kScale exponential inflation, TaskQueue overlap after clear,
  quick-mute overwritten by voice-output store, stale confirmation race,
  sent attachments resending, capture+upload cap overflow, Life State
  clamp origin/load gaps, widget over mobile drawer, resize off-viewport,
  pending resync field loss, missing heartbeat sender, orphan tests.
- Dependency drift: openai 3.x broke live chat (float+Timeout).

## Confirmed already fixed / present (not redone)
Explicit-save receipts, Memory Manager list consistency, exact delete
core, attachment stable ID/MIME/wipe honesty, goal lifecycle, values/
persona separation, transcript fail-closed, ADL/temporal/future-intention
core, Life State drag geometry, voice toggle core, avatar startup
fail-soft, decision-layer Oct-11 hardening (24/24 regression).

## Not reproduced / not found / unverified
- Onboarding dim options: component absent everywhere (R-25 NOT_FOUND).
- WebSocket 1006 root cause: still UNPROVEN; hardening only.
- Divider spacing: no expected value, UNVERIFIED.
- Production revision/health, ElevenLabs audible/emotion rendering,
  physical mobile gestures: UNVERIFIED (no access/device/paid calls).
