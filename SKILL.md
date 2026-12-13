# LF-8 skill — which LLM fits this hardware?

Use this when someone asks which local/open-weight model they can run,
whether a model fits their GPU, what quantisation to download, or how
fast it will be.

## Run it

```sh
node src/cli.js recommend --hw "RTX 4070" --ctx 16384
node src/cli.js recommend --vram 12 --ram 32 --tag code --json
node src/cli.js check "Qwen3 32B" --quant Q4_K_M --hw "RTX 4090 24"
node src/cli.js quants "Llama 3.1 70B" --vram 24 --ram 64
```

No `--hw`/`--vram` means "detect this machine" (nvidia-smi + RAM).
Or use the MCP server (`node src/mcp.js`): `recommend_models`,
`check_fit`, `quant_table`, `list_catalogue`.

## How to answer

- Quote the verdict exactly: fits on GPU / partial offload (give the
  layer split) / CPU only / does not fit. Never upgrade a partial
  offload to "fits".
- Always state the context length the numbers assume; KV cache is often
  what pushes a model over the edge. Offer `--kv q8` as the lever.
- Present tok/s as an estimate ("roughly", "about"), never a promise.
- If nothing fits fully, rerun with `--partial` before saying no.
- For "best model for X", use `--tag` plus `--mode quality`; for
  interactive chat feel, `--mode balanced` or `fast`.
