# Lilith Recovery — Deployment Verification (2026-12-28)

- Production (Ferdi VPS): NOT inspected, NOT deployed to, revision and
  health UNVERIFIED. No access credentials were provided or requested.
- Local proof only: backend recovery code running on Muse VM
  localhost:12393 (HTTP 200), Groq LLM via local proxy 127.0.0.1:12394
  (key in Secure Vault, never in files), edge_tts (synthesis blocked by
  this network's SSL path), sherpa_onnx ASR model present.
- Static bundle served locally is still 9334dc5 (2026-10-29), older than
  frontend source; recovery frontend fixes are source-only until rebuild.
- Server/proxy are plain background processes, not services; a runtime
  restart on 2026-12-28 killed both and they were restarted manually.
  No 24/7 uptime is claimed. RAM headroom on this VM is ~0.1 GB with the
  server up.
- Phone access: not set up (localhost bind only).
- Update 12:49 WIB: frontend bundle rebuilt from recovery source and
  installed into frontend/ submodule working tree; local server serves
  main-B7c_HcwI.js. Still no commit/push/deploy.
