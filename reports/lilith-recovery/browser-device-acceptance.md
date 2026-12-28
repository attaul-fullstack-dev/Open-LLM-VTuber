# Lilith Recovery — Browser / Device Acceptance (2026-12-28)

- Cloud browser task to open http://localhost:12393/ stalled on an
  approval card and produced no screenshot; visual rendering in a real
  browser is therefore UNVERIFIED in this pass. No visual/device
  acceptance is claimed.
- HTTP evidence instead: index 200 (637B, title Open-LLM-Vtuber),
  main JS bundle 200 (2,067,066B), CSS 200 (41,637B),
  Live2D mao_pro model3.json 200.
- WebSocket integration probe (real protocol, same frames the frontend
  sends): init set-model-and-conf, heartbeat-ack, voice-output toggle
  persisted, text turn -> audio frames -> backend-synth-complete ->
  frontend-playback-complete -> ai-final with reply text. See
  test-results.md.
- Frontend behavior coverage is unit/contract tests (547) only.
  Mobile gestures, Life State drag/pinch on a real phone, audible TTS,
  and visual quality remain USER_ACCEPTED-pending on Ferdi's device.
- Served bundle is the older static build (9334dc5); recovery frontend
  fixes are not in the served UI until a rebuild is approved and done.
