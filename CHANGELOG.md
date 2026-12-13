# Changelog

## 1.0.0 — 2026-12-13

- First release: 38-model catalogue (dense + MoE), 21 hardware profiles
  (consumer GPUs, Apple silicon, A100/H100, CPU-only), 8 GGUF-style
  quantisations, FP16/Q8/Q4 KV-cache sizing.
- Fit verdicts (GPU / partial offload with layer split / CPU / no),
  bandwidth-bound decode-speed estimates, largest-context solver,
  smallest-machine lookup.
- CLI (`recommend`, `check`, `quants`, `models`, `hardware`, `detect`,
  `serve`), web studio, MCP stdio server (4 tools), agent skill file.
- 20 automated tests, zero dependencies.
