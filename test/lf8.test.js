'use strict';
const { test } = require('node:test');
const assert = require('node:assert');
const lf8 = require('../src/lf8');
const cli = require('../src/cli');
const mcp = require('../src/mcp');

const rtx3060 = lf8.findHardware('RTX 3060');
const rtx4090 = lf8.findHardware('RTX 4090 24');
const cpu32 = lf8.findHardware('CPU only, 32');

test('catalogue is substantial and well-formed', () => {
  assert.ok(lf8.MODELS.length >= 35);
  assert.ok(lf8.HARDWARE.length >= 18);
  for (const m of lf8.MODELS) {
    assert.ok(m.params > 0 && m.layers > 0 && m.kvHeads > 0 && m.headDim > 0, m.name);
    assert.ok(m.quality >= 0 && m.quality <= 100, m.name);
    if (m.active) assert.ok(m.active < m.params, m.name);
  }
});

test('weights size follows bits-per-weight', () => {
  const m = lf8.findModel('Llama 3.1 8B');
  const q4 = lf8.findQuant('Q4_K_M');
  assert.ok(Math.abs(lf8.weightsGB(m, q4) - 8.03 * 4.8 / 8) < 0.001);
  assert.ok(lf8.weightsGB(m, lf8.findQuant('F16')) > lf8.weightsGB(m, lf8.findQuant('Q8_0')));
  assert.ok(lf8.weightsGB(m, lf8.findQuant('Q8_0')) > lf8.weightsGB(m, q4));
});

test('KV cache grows linearly with context and shrinks with KV quantisation', () => {
  const m = lf8.findModel('Llama 3.1 8B');
  const a = lf8.kvCacheGB(m, 8192, lf8.findKv('f16'));
  const b = lf8.kvCacheGB(m, 16384, lf8.findKv('f16'));
  assert.ok(Math.abs(b - 2 * a) < 1e-9);
  assert.ok(Math.abs(lf8.kvCacheGB(m, 8192, lf8.findKv('q8')) - a / 2) < 1e-9);
  assert.ok(Math.abs(lf8.kvCacheGB(m, 8192, lf8.findKv('q4')) - a / 4) < 1e-9);
});

test('an 8B Q4 fits a 12 GB card, a 70B Q4 does not fit fully', () => {
  const small = lf8.fit(lf8.findModel('Llama 3.1 8B'), 'Q4_K_M', rtx3060, { ctx: 8192 });
  assert.strictEqual(small.verdict, 'gpu');
  const big = lf8.fit(lf8.findModel('Llama 3.1 70B'), 'Q4_K_M', rtx3060, { ctx: 8192 });
  assert.notStrictEqual(big.verdict, 'gpu');
});

test('a 70B needs datacentre memory at Q4; even Q2 does not fit a 4090', () => {
  // 70.6B at Q4_K_M is ~42 GB of weights alone.
  const q4 = lf8.fit(lf8.findModel('Llama 3.1 70B'), 'Q4_K_M', rtx4090, { ctx: 4096 });
  assert.notStrictEqual(q4.verdict, 'gpu');
  const q2 = lf8.fit(lf8.findModel('Llama 3.1 70B'), 'Q2_K', rtx4090, { ctx: 4096 });
  assert.notStrictEqual(q2.verdict, 'gpu');
  const a100 = lf8.fit(lf8.findModel('Llama 3.1 70B'), 'Q4_K_M', lf8.findHardware('A100 80'), { ctx: 8192 });
  assert.strictEqual(a100.verdict, 'gpu');
});

test('partial offload reports a layer split between 0 and all layers', () => {
  const f = lf8.fit(lf8.findModel('Qwen3 32B'), 'Q4_K_M', rtx3060, { ctx: 8192 });
  assert.strictEqual(f.verdict, 'partial');
  assert.ok(f.gpuLayers > 0 && f.gpuLayers < f.layers);
  assert.ok(f.gpuFraction > 0 && f.gpuFraction < 1);
});

test('CPU-only machine gets cpu verdicts and no gpu verdicts', () => {
  const f = lf8.fit(lf8.findModel('Llama 3.1 8B'), 'Q4_K_M', cpu32, { ctx: 8192 });
  assert.strictEqual(f.verdict, 'cpu');
  assert.strictEqual(f.gpuLayers, 0);
  const rows = lf8.recommend(cpu32, { ctx: 8192 });
  assert.strictEqual(rows.length, 0); // recommend() is GPU-fit only by default
  const partial = lf8.recommend(cpu32, { ctx: 8192, allowPartial: true, limit: 5 });
  assert.ok(partial.length > 0);
  assert.ok(partial.every((r) => r.verdict === 'cpu'));
});

test('a model too big for VRAM+RAM is a plain no', () => {
  const f = lf8.fit(lf8.findModel('Llama 3.1 405B'), 'F16', rtx3060, { ctx: 8192 });
  assert.strictEqual(f.verdict, 'no');
  assert.strictEqual(f.tokPerSec, 0);
});

test('context is clamped to the model maximum', () => {
  const f = lf8.fit(lf8.findModel('TinyLlama'), 'Q4_K_M', rtx4090, { ctx: 999999 });
  assert.strictEqual(f.ctx, 2048);
});

test('speed estimate is bandwidth-bound and MoE reads only active weights', () => {
  const dense = lf8.fit(lf8.findModel('Qwen3 32B'), 'Q4_K_M', rtx4090, { ctx: 4096 });
  const moe = lf8.fit(lf8.findModel('Qwen3 30B-A3B'), 'Q4_K_M', rtx4090, { ctx: 4096 });
  assert.ok(moe.tokPerSec > dense.tokPerSec * 3, moe.tokPerSec + ' vs ' + dense.tokPerSec);
  const faster = lf8.fit(lf8.findModel('Llama 3.1 8B'), 'Q4_K_M',
    Object.assign({}, rtx3060, { bandwidthGBs: 720 }), { ctx: 4096 });
  const slower = lf8.fit(lf8.findModel('Llama 3.1 8B'), 'Q4_K_M', rtx3060, { ctx: 4096 });
  assert.ok(Math.abs(faster.tokPerSec - 2 * slower.tokPerSec) < 0.2);
});

test('bestQuantFor picks the highest quality that fits', () => {
  const best = lf8.bestQuantFor(lf8.findModel('Llama 3.1 8B'), rtx4090, { ctx: 8192 });
  assert.strictEqual(best.quant, 'F16');
  const tight = lf8.bestQuantFor(lf8.findModel('Qwen3 14B'), rtx3060, { ctx: 8192 });
  assert.ok(tight && tight.verdict === 'gpu');
  assert.ok(['Q5_K_M', 'Q4_K_M', 'Q4_0'].includes(tight.quant), tight.quant);
});

test('maxContextOnGpu is consistent with fit()', () => {
  const m = lf8.findModel('Llama 3.1 8B');
  const max = lf8.maxContextOnGpu(m, 'Q4_K_M', rtx3060, {});
  assert.ok(max > 8192);
  assert.strictEqual(lf8.fit(m, 'Q4_K_M', rtx3060, { ctx: max }).verdict, 'gpu');
  assert.notStrictEqual(lf8.fit(m, 'Q4_K_M', rtx3060, { ctx: Math.min(m.maxCtx, max + 4096) }).verdict, 'gpu');
});

test('recommend ranks, filters by tag and respects limit', () => {
  const rows = lf8.recommend(rtx4090, { ctx: 8192, limit: 5 });
  assert.strictEqual(rows.length, 5);
  for (let i = 1; i < rows.length; i++) assert.ok(rows[i - 1].score >= rows[i].score);
  const code = lf8.recommend(rtx4090, { ctx: 8192, tag: 'code' });
  assert.ok(code.length > 0 && code.every((r) => r.tags.includes('code')));
  assert.ok(rows.every((r) => r.verdict === 'gpu'));
});

test('recommend modes change the ordering sensibly', () => {
  const quality = lf8.recommend(rtx4090, { ctx: 8192, mode: 'quality', limit: 1 })[0];
  const fast = lf8.recommend(rtx4090, { ctx: 8192, mode: 'fast', limit: 1 })[0];
  assert.ok(quality.quality >= fast.quality);
  assert.ok(fast.tokPerSec >= quality.tokPerSec);
});

test('quantTable covers every quant, quality falling as size falls', () => {
  const rows = lf8.quantTable(lf8.findModel('Qwen3 8B'), rtx3060, { ctx: 8192 });
  assert.strictEqual(rows.length, lf8.QUANTS.length);
  for (let i = 1; i < rows.length; i++) {
    assert.ok(rows[i].totalGB < rows[i - 1].totalGB);
    assert.ok(rows[i].quality <= rows[i - 1].quality);
  }
});

test('smallestMachine finds a real machine or null', () => {
  const s = lf8.smallestMachine(lf8.findModel('Llama 3.1 8B'), 'Q4_K_M', { ctx: 8192 });
  assert.ok(s && s.fit.verdict === 'gpu');
  assert.strictEqual(lf8.smallestMachine(lf8.findModel('DeepSeek V3'), 'F16', { ctx: 8192 }), null);
});

test('unknown quant / KV type / model lookups fail clearly', () => {
  assert.throws(() => lf8.findQuant('Q9'), /unknown quant/);
  assert.throws(() => lf8.findKv('f32'), /unknown KV/);
  assert.strictEqual(lf8.findModel('no such model xyz'), null);
  assert.strictEqual(lf8.findHardware('no such gpu xyz'), null);
});

test('CLI arg parsing', () => {
  const a = cli.parseArgs(['check', 'Qwen3', '32B', '--hw', 'RTX 4090', '--partial']);
  assert.deepStrictEqual(a._, ['check', 'Qwen3', '32B']);
  assert.strictEqual(a.hw, 'RTX 4090');
  assert.strictEqual(a.partial, true);
});

test('hardware detection parses nvidia-smi output and survives its absence', () => {
  const fake = () => 'NVIDIA GeForce RTX 4070, 12282\n';
  const hw = cli.detectHardware(fake);
  assert.strictEqual(hw.vramGB, 12);
  assert.ok(hw.name.includes('RTX 4070'));
  const none = cli.detectHardware(() => { throw new Error('not found'); });
  assert.strictEqual(none.vramGB, 0);
  assert.ok(none.ramGB > 0);
});

test('MCP tools answer and reject unknown models', () => {
  const rec = mcp.callTool('recommend_models', { vramGB: 24, ramGB: 64, limit: 3 });
  assert.strictEqual(rec.length, 3);
  const fit = mcp.callTool('check_fit', { model: 'Llama 3.1 8B', quant: 'Q4_K_M', vramGB: 12 });
  assert.strictEqual(fit.verdict, 'gpu');
  assert.ok(fit.maxContextOnGpu > 0);
  assert.throws(() => mcp.callTool('check_fit', { model: 'nope', vramGB: 12 }), /not in catalogue/);
  const init = mcp.handle({ method: 'initialize' });
  assert.strictEqual(init.serverInfo.name, 'lf8');
  assert.strictEqual(mcp.handle({ method: 'tools/list' }).tools.length, 4);
});
