# LF-8

**Which open-weight LLM actually runs on your hardware?**

LF-8 sizes every model in its catalogue against your machine — weights,
KV cache at your context length, and runtime overhead — picks the best
quantisation that fits, and estimates decode speed from memory bandwidth.
One command, no downloads, no API keys, zero dependencies.

Inspired by [AlexsJones/llmfit](https://github.com/AlexsJones/llmfit);
this is an original implementation with its own catalogue and math.

## Quick start

```sh
git clone https://github.com/tunnabri-ops/LF-8.git
cd LF-8

# What fits this machine? (detects your GPU via nvidia-smi + your RAM)
node src/cli.js recommend

# What fits a specific machine?
node src/cli.js recommend --hw "RTX 3060"
node src/cli.js recommend --vram 16 --ram 32 --ctx 32768 --tag code

# Will this exact model run?
node src/cli.js check "Qwen3 32B" --hw "RTX 4090 24"
node src/cli.js quants "Llama 3.1 70B" --hw "A100 80"

# Browse it
node src/cli.js serve        # web studio at http://localhost:4178
```

Example output:

```
Best fits for RTX 3060 12 GB (VRAM 12 GB, RAM 32 GB) at 8192 context:

#  Model                    Quant   Total     Verdict      ~tok/s  Quality  Max ctx on GPU
1  DeepSeek-R1 Distill 14B  Q4_K_M  11.16 GB  fits on GPU  29.2    62       9427
2  gpt-oss 20B              Q3_K_M  11.3 GB   fits on GPU  147.7   59       10286
3  Qwen3 14B                Q4_K_M  10.89 GB  fits on GPU  29.2    61       11313
```

## What it does

- **Catalogue**: 38 open-weight models (Llama, Qwen, DeepSeek distills,
  Gemma, Mistral, Phi, gpt-oss, …) including MoE models with their active
  parameter counts, and 21 hardware profiles (RTX 3060 → 5090, RX 7900 XTX,
  Apple M2 → M3 Ultra, A100/H100, CPU-only).
- **Honest sizing**: weights from bits-per-weight per quantisation
  (F16 → Q2_K), KV cache from layers × KV heads × head dimension × context
  (FP16, Q8 or Q4 KV), plus runtime overhead. Verdicts leave headroom:
  only 95% of VRAM and 85% of RAM count as usable.
- **Four verdicts**: fits on GPU, partial offload (with the layer split,
  e.g. `41/64 layers on GPU`), CPU/RAM only, or does not fit.
- **Speed estimates**: decode is bandwidth-bound, so tok/s ≈ bandwidth ×
  0.72 ÷ bytes read per token. MoE models only read their active experts,
  which is why a 30B-A3B can outrun a dense 14B. Partial offload blends
  GPU and RAM bandwidth by layer fraction.
- **Ranking modes**: `quality`, `balanced` (default) and `fast`, with
  use-case filters (`chat`, `code`, `reasoning`, `vision`).
- **Inverse questions**: largest context that stays fully on GPU, and the
  smallest catalogue machine that runs a given model+quant.
- **Three interfaces**: CLI (with `--json`), a web studio with sliders,
  and an MCP stdio server (`node src/mcp.js`, 4 tools) so coding agents
  can answer "what can I run locally?" themselves. `SKILL.md` included.

## Commands

| Command | What it does |
|---|---|
| `recommend` | Rank everything that fits (`--hw`, `--vram/--ram`, `--ctx`, `--tag`, `--mode`, `--partial`, `--limit`, `--json`) |
| `check <model>` | One model, one quant (`--quant`), full breakdown |
| `quants <model>` | Every quantisation of a model on a machine |
| `models` / `hardware` | Print the catalogues |
| `detect` | Show what LF-8 sees on this machine |
| `serve` | Web studio (`--port`) |

## Limits, stated plainly

- Sizes and speeds are **estimates** from public model-card figures
  (parameter, layer and KV-head counts, rounded). Real runtimes differ by
  a few percent; the headroom rules absorb most of that, but a model that
  "just fits" can still OOM with a different runtime or a busy desktop.
- The quality score is a rough relative ranking for sorting, not a
  benchmark. Two models a point apart are effectively tied.
- Speed assumes single-stream decode and 72% of peak memory bandwidth.
  Prompt processing, batching, speculative decoding, thermals and driver
  differences are not modelled.
- Detection covers NVIDIA (`nvidia-smi`) plus system RAM. AMD/Apple
  machines should use `--hw` or `--vram/--ram`.
- The catalogue is a snapshot, not a live feed. Adding a model is one
  entry in `src/lf8.js`.

## Tests

```sh
node --test   # 20 tests: sizing math, verdicts, MoE speed, ranking, CLI, MCP
```

## License

MIT
