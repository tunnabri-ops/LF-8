'use strict';
/*
 * LF-8 core: will this open-weight LLM actually run on my hardware?
 *
 * Pure math, no dependencies, runs in Node and in the browser.
 * Everything here is an estimate built from public model-card figures
 * (parameter counts, layer counts, KV-head counts). Real runtimes differ
 * by a few percent; the verdicts leave headroom for that.
 */

// ---------------------------------------------------------------- quants
// bits-per-weight including the scale/zero-point overhead of each scheme,
// as commonly reported for GGUF-style quantisation.
const QUANTS = [
  { id: 'F16',    bpw: 16.0, qualityLoss: 0,    label: 'F16 (full precision)' },
  { id: 'Q8_0',   bpw: 8.5,  qualityLoss: 0.5,  label: 'Q8_0 (near-lossless)' },
  { id: 'Q6_K',   bpw: 6.6,  qualityLoss: 1.5,  label: 'Q6_K' },
  { id: 'Q5_K_M', bpw: 5.7,  qualityLoss: 3,    label: 'Q5_K_M' },
  { id: 'Q4_K_M', bpw: 4.8,  qualityLoss: 5,    label: 'Q4_K_M (the usual sweet spot)' },
  { id: 'Q4_0',   bpw: 4.5,  qualityLoss: 6,    label: 'Q4_0' },
  { id: 'Q3_K_M', bpw: 3.9,  qualityLoss: 9,    label: 'Q3_K_M' },
  { id: 'Q2_K',   bpw: 2.6,  qualityLoss: 16,   label: 'Q2_K (last resort)' },
];

const KV_TYPES = [
  { id: 'f16', bytes: 2,   label: 'FP16 KV cache' },
  { id: 'q8',  bytes: 1,   label: 'Q8 KV cache' },
  { id: 'q4',  bytes: 0.5, label: 'Q4 KV cache' },
];

// ---------------------------------------------------------------- models
// params/active in billions. layers/kvHeads/headDim drive the KV-cache size.
// quality is a rough 0-100 relative capability score for ranking only.
const MODELS = [
  { name: 'TinyLlama 1.1B',        params: 1.1,  layers: 22, kvHeads: 4,  headDim: 64,  maxCtx: 2048,   quality: 18, tags: ['chat', 'tiny'] },
  { name: 'Llama 3.2 1B',          params: 1.24, layers: 16, kvHeads: 8,  headDim: 64,  maxCtx: 131072, quality: 30, tags: ['chat', 'tiny'] },
  { name: 'SmolLM2 1.7B',          params: 1.7,  layers: 24, kvHeads: 32, headDim: 64,  maxCtx: 8192,   quality: 34, tags: ['chat', 'tiny'] },
  { name: 'Llama 3.2 3B',          params: 3.21, layers: 28, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 42, tags: ['chat'] },
  { name: 'Phi-3 Mini 3.8B',       params: 3.8,  layers: 32, kvHeads: 32, headDim: 96,  maxCtx: 131072, quality: 46, tags: ['chat', 'reasoning'] },
  { name: 'Gemma 3 4B',            params: 4.3,  layers: 34, kvHeads: 4,  headDim: 256, maxCtx: 131072, quality: 48, tags: ['chat', 'vision'] },
  { name: 'Qwen2.5 7B',            params: 7.62, layers: 28, kvHeads: 4,  headDim: 128, maxCtx: 131072, quality: 55, tags: ['chat'] },
  { name: 'Mistral 7B',            params: 7.25, layers: 32, kvHeads: 8,  headDim: 128, maxCtx: 32768,  quality: 52, tags: ['chat'] },
  { name: 'Llama 3.1 8B',          params: 8.03, layers: 32, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 56, tags: ['chat'] },
  { name: 'Qwen3 8B',              params: 8.19, layers: 36, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 59, tags: ['chat', 'reasoning'] },
  { name: 'Qwen2.5-Coder 7B',      params: 7.62, layers: 28, kvHeads: 4,  headDim: 128, maxCtx: 131072, quality: 57, tags: ['code'] },
  { name: 'StarCoder2 7B',         params: 7.0,  layers: 32, kvHeads: 4,  headDim: 128, maxCtx: 16384,  quality: 47, tags: ['code'] },
  { name: 'DeepSeek-R1 Distill 7B',params: 7.62, layers: 28, kvHeads: 4,  headDim: 128, maxCtx: 131072, quality: 58, tags: ['reasoning'] },
  { name: 'Solar 10.7B',           params: 10.7, layers: 48, kvHeads: 8,  headDim: 128, maxCtx: 4096,   quality: 54, tags: ['chat'] },
  { name: 'Gemma 3 12B',           params: 12.2, layers: 48, kvHeads: 8,  headDim: 256, maxCtx: 131072, quality: 61, tags: ['chat', 'vision'] },
  { name: 'OLMo 2 13B',            params: 13.0, layers: 40, kvHeads: 40, headDim: 128, maxCtx: 4096,   quality: 52, tags: ['chat'] },
  { name: 'Qwen2.5 14B',           params: 14.8, layers: 48, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 63, tags: ['chat'] },
  { name: 'Qwen3 14B',             params: 14.8, layers: 40, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 66, tags: ['chat', 'reasoning'] },
  { name: 'Phi-4 14B',             params: 14.7, layers: 40, kvHeads: 10, headDim: 128, maxCtx: 16384,  quality: 64, tags: ['chat', 'reasoning'] },
  { name: 'Qwen2.5-Coder 14B',     params: 14.8, layers: 48, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 65, tags: ['code'] },
  { name: 'DeepSeek-R1 Distill 14B',params: 14.8,layers: 48, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 67, tags: ['reasoning'] },
  { name: 'StarCoder2 15B',        params: 15.0, layers: 40, kvHeads: 6,  headDim: 128, maxCtx: 16384,  quality: 52, tags: ['code'] },
  { name: 'DeepSeek-Coder-V2 Lite',params: 15.7, active: 2.4, layers: 27, kvHeads: 16, headDim: 128, maxCtx: 163840, quality: 60, tags: ['code', 'moe'] },
  { name: 'gpt-oss 20B',           params: 20.9, active: 3.6, layers: 24, kvHeads: 8,  headDim: 64,  maxCtx: 131072, quality: 68, tags: ['chat', 'reasoning', 'moe'] },
  { name: 'Codestral 22B',         params: 22.2, layers: 56, kvHeads: 8,  headDim: 128, maxCtx: 262144, quality: 63, tags: ['code'] },
  { name: 'Gemma 3 27B',           params: 27.4, layers: 62, kvHeads: 16, headDim: 128, maxCtx: 131072, quality: 70, tags: ['chat', 'vision'] },
  { name: 'Qwen3 30B-A3B',         params: 30.5, active: 3.3, layers: 48, kvHeads: 4,  headDim: 128, maxCtx: 262144, quality: 71, tags: ['chat', 'reasoning', 'moe'] },
  { name: 'Qwen2.5 32B',           params: 32.5, layers: 64, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 72, tags: ['chat'] },
  { name: 'Qwen3 32B',             params: 32.8, layers: 64, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 75, tags: ['chat', 'reasoning'] },
  { name: 'Qwen2.5-Coder 32B',     params: 32.5, layers: 64, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 74, tags: ['code'] },
  { name: 'DeepSeek-R1 Distill 32B',params: 32.8,layers: 64, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 76, tags: ['reasoning'] },
  { name: 'Command R 35B',         params: 35.0, layers: 64, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 68, tags: ['chat'] },
  { name: 'Mixtral 8x7B',          params: 46.7, active: 12.9, layers: 32, kvHeads: 8, headDim: 128, maxCtx: 32768, quality: 66, tags: ['chat', 'moe'] },
  { name: 'Llama 3.1 70B',         params: 70.6, layers: 80, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 80, tags: ['chat'] },
  { name: 'Qwen2.5 72B',           params: 72.7, layers: 80, kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 82, tags: ['chat'] },
  { name: 'gpt-oss 120B',          params: 116.8,active: 5.1, layers: 36, kvHeads: 8,  headDim: 64,  maxCtx: 131072, quality: 84, tags: ['chat', 'reasoning', 'moe'] },
  { name: 'DeepSeek V3',           params: 671,  active: 37,  layers: 61, kvHeads: 16, headDim: 128, maxCtx: 163840, quality: 90, tags: ['chat', 'moe'] },
  { name: 'Llama 3.1 405B',        params: 405,  layers: 126,kvHeads: 8,  headDim: 128, maxCtx: 131072, quality: 88, tags: ['chat'] },
];

// ---------------------------------------------------------------- hardware
// vramGB = memory usable for weights+KV. bandwidthGBs = memory bandwidth,
// the number that decides token speed. unified = Apple-silicon style pool.
const HARDWARE = [
  { name: 'CPU only, 16 GB RAM',    vramGB: 0,  ramGB: 16,  bandwidthGBs: 0,    ramBandwidthGBs: 35 },
  { name: 'CPU only, 32 GB RAM',    vramGB: 0,  ramGB: 32,  bandwidthGBs: 0,    ramBandwidthGBs: 45 },
  { name: 'CPU only, 64 GB RAM',    vramGB: 0,  ramGB: 64,  bandwidthGBs: 0,    ramBandwidthGBs: 60 },
  { name: 'RTX 3060 12 GB',         vramGB: 12, ramGB: 32,  bandwidthGBs: 360,  ramBandwidthGBs: 45 },
  { name: 'RTX 4060 8 GB',          vramGB: 8,  ramGB: 32,  bandwidthGBs: 272,  ramBandwidthGBs: 45 },
  { name: 'RTX 4060 Ti 16 GB',      vramGB: 16, ramGB: 32,  bandwidthGBs: 288,  ramBandwidthGBs: 45 },
  { name: 'RTX 4070 12 GB',         vramGB: 12, ramGB: 32,  bandwidthGBs: 504,  ramBandwidthGBs: 45 },
  { name: 'RTX 4070 Ti Super 16 GB',vramGB: 16, ramGB: 32,  bandwidthGBs: 672,  ramBandwidthGBs: 45 },
  { name: 'RTX 4080 16 GB',         vramGB: 16, ramGB: 32,  bandwidthGBs: 717,  ramBandwidthGBs: 45 },
  { name: 'RTX 4090 24 GB',         vramGB: 24, ramGB: 64,  bandwidthGBs: 1008, ramBandwidthGBs: 60 },
  { name: 'RTX 5090 32 GB',         vramGB: 32, ramGB: 64,  bandwidthGBs: 1792, ramBandwidthGBs: 60 },
  { name: 'RX 7900 XTX 24 GB',      vramGB: 24, ramGB: 64,  bandwidthGBs: 960,  ramBandwidthGBs: 60 },
  { name: 'Apple M2 16 GB',         vramGB: 12, ramGB: 16,  bandwidthGBs: 100,  ramBandwidthGBs: 100, unified: true },
  { name: 'Apple M4 24 GB',         vramGB: 18, ramGB: 24,  bandwidthGBs: 120,  ramBandwidthGBs: 120, unified: true },
  { name: 'Apple M4 Pro 48 GB',     vramGB: 38, ramGB: 48,  bandwidthGBs: 273,  ramBandwidthGBs: 273, unified: true },
  { name: 'Apple M3 Max 64 GB',     vramGB: 51, ramGB: 64,  bandwidthGBs: 400,  ramBandwidthGBs: 400, unified: true },
  { name: 'Apple M3 Ultra 192 GB',  vramGB: 160,ramGB: 192, bandwidthGBs: 800,  ramBandwidthGBs: 800, unified: true },
  { name: 'A100 40 GB',             vramGB: 40, ramGB: 128, bandwidthGBs: 1555, ramBandwidthGBs: 100 },
  { name: 'A100 80 GB',             vramGB: 80, ramGB: 128, bandwidthGBs: 1935, ramBandwidthGBs: 100 },
  { name: 'H100 80 GB',             vramGB: 80, ramGB: 192, bandwidthGBs: 3350, ramBandwidthGBs: 120 },
  { name: '2x RTX 4090 (48 GB)',    vramGB: 48, ramGB: 64,  bandwidthGBs: 1600, ramBandwidthGBs: 60 },
];

// ---------------------------------------------------------------- helpers
function findQuant(id) {
  const q = QUANTS.find((x) => x.id.toLowerCase() === String(id).toLowerCase());
  if (!q) throw new Error('unknown quant "' + id + '" (have: ' + QUANTS.map((x) => x.id).join(', ') + ')');
  return q;
}
function findKv(id) {
  const k = KV_TYPES.find((x) => x.id === String(id || 'f16').toLowerCase());
  if (!k) throw new Error('unknown KV type "' + id + '" (have: f16, q8, q4)');
  return k;
}
function findModel(query) {
  const q = String(query).toLowerCase();
  return MODELS.find((m) => m.name.toLowerCase() === q)
      || MODELS.find((m) => m.name.toLowerCase().includes(q))
      || null;
}
function findHardware(query) {
  const q = String(query).toLowerCase();
  return HARDWARE.find((h) => h.name.toLowerCase() === q)
      || HARDWARE.find((h) => h.name.toLowerCase().includes(q))
      || null;
}
function round(n, d) { const f = Math.pow(10, d == null ? 2 : d); return Math.round(n * f) / f; }

// ---------------------------------------------------------------- the math
function weightsGB(model, quant) {
  return model.params * quant.bpw / 8;
}
function activeWeightsGB(model, quant) {
  // MoE models only read their active experts per token.
  return (model.active || model.params) * quant.bpw / 8;
}
function kvCacheGB(model, ctx, kvType) {
  // 2 tensors (K and V) x layers x kvHeads x headDim x tokens x bytes
  return 2 * model.layers * model.kvHeads * model.headDim * ctx * kvType.bytes / 1e9;
}
function overheadGB(model, quant) {
  // runtime buffers, activations, fragmentation: fixed floor + small %
  return 0.4 + weightsGB(model, quant) * 0.03;
}

const VRAM_USABLE = 0.95;  // display/compositor/other apps take the rest
const RAM_USABLE = 0.85;   // the OS and everything else needs room too
const BANDWIDTH_EFFICIENCY = 0.72; // real decode rarely hits peak bandwidth

function estimateSpeed(model, quant, hw, gpuFraction) {
  const readGB = activeWeightsGB(model, quant);
  if (readGB <= 0) return 0;
  const gpuBw = hw.bandwidthGBs || 0;
  const ramBw = hw.ramBandwidthGBs || 45;
  let effectiveBw;
  if (gpuFraction >= 1 && gpuBw > 0) effectiveBw = gpuBw;
  else if (gpuFraction <= 0 || gpuBw === 0) effectiveBw = ramBw;
  else {
    // time per token = gpu part / gpu bw + cpu part / ram bw (harmonic blend)
    effectiveBw = 1 / (gpuFraction / gpuBw + (1 - gpuFraction) / ramBw);
  }
  return effectiveBw * BANDWIDTH_EFFICIENCY / readGB;
}

/*
 * Fit one model+quant on one machine at one context length.
 * Returns the full breakdown plus a verdict:
 *   'gpu'     everything on the GPU (fast)
 *   'partial' some layers offloaded to system RAM (usable, slower)
 *   'cpu'     runs from RAM only (slow but works)
 *   'no'      does not fit anywhere
 */
function fit(model, quantId, hw, opts) {
  opts = opts || {};
  const quant = typeof quantId === 'string' ? findQuant(quantId) : quantId;
  const kvType = findKv(opts.kv || 'f16');
  const ctx = Math.min(opts.ctx || 8192, model.maxCtx);
  const w = weightsGB(model, quant);
  const kv = kvCacheGB(model, ctx, kvType);
  const oh = overheadGB(model, quant);
  const total = w + kv + oh;
  const vramUsable = (hw.vramGB || 0) * VRAM_USABLE;
  const ramUsable = (hw.ramGB || 0) * RAM_USABLE;

  let verdict, gpuFraction;
  if (hw.vramGB > 0 && total <= vramUsable) {
    verdict = 'gpu'; gpuFraction = 1;
  } else if (hw.vramGB > 0 && total <= vramUsable + ramUsable && w > 0) {
    // KV + overhead stay on GPU, as many weight layers as fit go there too
    gpuFraction = Math.max(0, Math.min(1, (vramUsable - kv - oh) / w));
    verdict = gpuFraction > 0.05 ? 'partial' : 'cpu';
    if (verdict === 'cpu') gpuFraction = 0;
  } else if (total <= ramUsable) {
    verdict = 'cpu'; gpuFraction = 0;
  } else {
    verdict = 'no'; gpuFraction = 0;
  }

  const tokPerSec = verdict === 'no' ? 0 : estimateSpeed(model, quant, hw, gpuFraction);
  return {
    model: model.name, quant: quant.id, ctx,
    weightsGB: round(w), kvGB: round(kv), overheadGB: round(oh), totalGB: round(total),
    vramGB: hw.vramGB || 0, ramGB: hw.ramGB || 0,
    verdict, gpuFraction: round(gpuFraction, 3),
    gpuLayers: verdict === 'partial'
      ? Math.min(model.layers - 1, Math.round(gpuFraction * model.layers))
      : Math.round(gpuFraction * model.layers),
    layers: model.layers,
    tokPerSec: round(tokPerSec, 1),
    quality: round(model.quality - quant.qualityLoss, 1),
    headroomGB: round(vramUsable - total),
  };
}

/* Largest context (tokens) that still fits fully on the GPU at this quant. */
function maxContextOnGpu(model, quantId, hw, opts) {
  opts = opts || {};
  const quant = typeof quantId === 'string' ? findQuant(quantId) : quantId;
  const kvType = findKv(opts.kv || 'f16');
  const room = (hw.vramGB || 0) * VRAM_USABLE - weightsGB(model, quant) - overheadGB(model, quant);
  if (room <= 0) return 0;
  const perToken = 2 * model.layers * model.kvHeads * model.headDim * kvType.bytes / 1e9;
  return Math.min(model.maxCtx, Math.floor(room / perToken));
}

/* Best (highest-quality) quant of this model that fits fully on the GPU. */
function bestQuantFor(model, hw, opts) {
  opts = opts || {};
  for (const q of QUANTS) {
    const f = fit(model, q, hw, opts);
    if (f.verdict === 'gpu') return f;
  }
  if (opts.allowPartial) {
    for (const q of QUANTS) {
      const f = fit(model, q, hw, opts);
      if (f.verdict === 'partial' || f.verdict === 'cpu') return f;
    }
  }
  return null;
}

/*
 * Rank the whole catalogue for a machine.
 * opts: { ctx, kv, tag, mode: 'quality'|'balanced'|'fast', allowPartial, limit }
 */
function recommend(hw, opts) {
  opts = opts || {};
  const mode = opts.mode || 'balanced';
  const rows = [];
  for (const model of MODELS) {
    if (opts.tag && !model.tags.includes(opts.tag)) continue;
    const best = bestQuantFor(model, hw, opts);
    if (!best) continue;
    let score = best.quality;
    if (mode === 'balanced') score += Math.min(12, Math.log2(Math.max(1, best.tokPerSec)) * 2);
    if (mode === 'fast') score = best.quality * 0.5 + Math.min(50, best.tokPerSec);
    rows.push(Object.assign({}, best, {
      tags: model.tags, params: model.params, active: model.active || null,
      maxCtxOnGpu: maxContextOnGpu(model, best.quant, hw, opts),
      score: round(score, 1),
    }));
  }
  rows.sort((a, b) => b.score - a.score);
  return opts.limit ? rows.slice(0, opts.limit) : rows;
}

/* Every quant of one model on one machine, best quality first. */
function quantTable(model, hw, opts) {
  return QUANTS.map((q) => fit(model, q, hw, opts || {}));
}

/* Smallest machine in the catalogue that runs this model+quant on GPU. */
function smallestMachine(model, quantId, opts) {
  const sorted = HARDWARE.filter((h) => h.vramGB > 0).slice().sort((a, b) => a.vramGB - b.vramGB);
  for (const hw of sorted) {
    const f = fit(model, quantId, hw, opts || {});
    if (f.verdict === 'gpu') return { hardware: hw.name, fit: f };
  }
  return null;
}

const api = {
  QUANTS, KV_TYPES, MODELS, HARDWARE,
  findQuant, findKv, findModel, findHardware,
  weightsGB, activeWeightsGB, kvCacheGB, overheadGB,
  fit, maxContextOnGpu, bestQuantFor, recommend, quantTable, smallestMachine,
  estimateSpeed, round,
};
if (typeof module !== 'undefined' && module.exports) module.exports = api;
if (typeof window !== 'undefined') window.LF8 = api;
