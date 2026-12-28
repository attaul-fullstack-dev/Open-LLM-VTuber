# Lilith Recovery — Remaining Blockers (2026-12-28)

Prioritized. None of these were bypassed; each needs Ferdi's decision,
access, or device acceptance.

1. **CRITICAL security (X-01):** five `conf.yaml.backup_*` files are tracked
   in the public GitHub backend repo (committed 2026-12-19). Contents were
   NOT opened during recovery. If they contain live API keys, anyone can
   read them. Needed: rotate every key that was in those files, then decide
   on history purge (force-push rewrite) vs repo privatization. `.gitignore`
   now prevents new backup commits.
2. **Production state (R-38):** VPS revision/health UNVERIFIED — no access
   was provided or requested. Deploy of recovery branch needs explicit
   approval; merge to main likewise.
3. **Onboarding screen (R-25):** the 27 Dec screenshot UI does not exist in
   frontend source, static bundle, or backend. Need the build/source that
   produced it before any diagnosis.
4. **Static bundle behind source (X-02):** served frontend 9334dc5
   (2026-10-29) lacks Nov voice fixes and all recovery frontend fixes.
   Rebuild needs npm install (electron postinstall) + submodule update;
   typecheck vendor-error count still UNVERIFIED for the same reason.
5. **Manual acceptance gates:** Preference Phase 2A (R-10) still NOT
   ACCEPTED; Phase 2B/desires must not activate before it. Life State
   mobile behavior (R-21/R-22/R-24), voice races (R-28), and visual quality
   need real-device acceptance; desktop emulation was not claimed as such.
6. **Product decisions:** second reminder scheduler bypassing proactive
   gate/budget (R-19); Life State idle staleness vs polling/push (R-23);
   pinch/magnet for Life State (R-24); Memory Manager cross-client push
   (R-06); WebSocket authentication (X-05); custom avatar/sprite mode and
   Visual Self-Identity specs/assets (R-33/R-34); 3D/VRM canon (R-35).
7. **Known residual gaps:** world-state cross-process CAS + save-retry
   (R-18); group interrupt dedupe; raw complete_response (incl. think) in
   agent internal memory; attachment MIME magic-byte checks; purge cannot
   erase transcript/summary/facts copies (reported, not silent); future
   activity_started_at/mood_set_at stamp repair (R-17 residual); episodic
   timestamp canonicalization details (R-20).
8. **Provider verification:** ElevenLabs emotion rendering and audible
   output UNVERIFIED — no paid synthesis without approval. Local proof used
   edge_tts + Groq LLM only.
9. **Phone access:** local server binds localhost only; reaching it from
   Ferdi's phone needs a tunnel/route decision. Not promised or set up.
