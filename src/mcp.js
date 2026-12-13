#!/usr/bin/env node
'use strict';
/* Minimal MCP stdio server (JSON-RPC 2.0, newline-delimited). Zero dependencies. */
const readline = require('readline');
const lf8 = require('./lf8');

const TOOLS = [
  {
    name: 'recommend_models',
    description: 'Rank open-weight LLMs that fit a machine (VRAM/RAM in GB), best quant per model, with size and estimated decode speed.',
    inputSchema: { type: 'object', properties: {
      vramGB: { type: 'number' }, ramGB: { type: 'number' }, bandwidthGBs: { type: 'number' },
      ctx: { type: 'number' }, tag: { type: 'string', enum: ['chat', 'code', 'reasoning', 'vision', 'moe', 'tiny'] },
      mode: { type: 'string', enum: ['quality', 'balanced', 'fast'] },
      allowPartial: { type: 'boolean' }, limit: { type: 'number' },
    }, required: ['vramGB'] },
  },
  {
    name: 'check_fit',
    description: 'Check one model at one quantisation on a machine: weights + KV cache + overhead, verdict (gpu/partial/cpu/no), estimated tok/s.',
    inputSchema: { type: 'object', properties: {
      model: { type: 'string' }, quant: { type: 'string' },
      vramGB: { type: 'number' }, ramGB: { type: 'number' }, bandwidthGBs: { type: 'number' },
      ctx: { type: 'number' }, kv: { type: 'string', enum: ['f16', 'q8', 'q4'] },
    }, required: ['model', 'vramGB'] },
  },
  {
    name: 'quant_table',
    description: 'Every quantisation of one model on a machine, best quality first.',
    inputSchema: { type: 'object', properties: {
      model: { type: 'string' }, vramGB: { type: 'number' }, ramGB: { type: 'number' }, ctx: { type: 'number' },
    }, required: ['model', 'vramGB'] },
  },
  {
    name: 'list_catalogue',
    description: 'List the model and hardware catalogue LF-8 knows about.',
    inputSchema: { type: 'object', properties: {} },
  },
];

function hwFrom(a) {
  return {
    name: 'custom', vramGB: Number(a.vramGB || 0), ramGB: Number(a.ramGB || 32),
    bandwidthGBs: Number(a.bandwidthGBs || 400), ramBandwidthGBs: 45,
  };
}

function callTool(name, a) {
  a = a || {};
  if (name === 'recommend_models') {
    return lf8.recommend(hwFrom(a), {
      ctx: a.ctx || 8192, tag: a.tag, mode: a.mode || 'balanced',
      allowPartial: !!a.allowPartial, limit: a.limit || 10,
    });
  }
  if (name === 'check_fit' || name === 'quant_table') {
    const model = lf8.findModel(a.model || '');
    if (!model) throw new Error('model not in catalogue: ' + a.model);
    const opts = { ctx: a.ctx || 8192, kv: a.kv || 'f16' };
    if (name === 'quant_table') return lf8.quantTable(model, hwFrom(a), opts);
    const f = lf8.fit(model, a.quant || 'Q4_K_M', hwFrom(a), opts);
    f.maxContextOnGpu = lf8.maxContextOnGpu(model, a.quant || 'Q4_K_M', hwFrom(a), opts);
    return f;
  }
  if (name === 'list_catalogue') {
    return {
      models: lf8.MODELS.map((m) => ({ name: m.name, params: m.params, active: m.active || null, maxCtx: m.maxCtx, tags: m.tags })),
      hardware: lf8.HARDWARE,
      quants: lf8.QUANTS.map((q) => q.id),
    };
  }
  throw new Error('unknown tool: ' + name);
}

function handle(msg) {
  if (msg.method === 'initialize') {
    return { protocolVersion: '2024-11-05', capabilities: { tools: {} }, serverInfo: { name: 'lf8', version: '1.0.0' } };
  }
  if (msg.method === 'tools/list') return { tools: TOOLS };
  if (msg.method === 'tools/call') {
    const result = callTool(msg.params.name, msg.params.arguments);
    return { content: [{ type: 'text', text: JSON.stringify(result, null, 2) }] };
  }
  if (msg.method === 'ping') return {};
  throw new Error('method not found: ' + msg.method);
}

if (require.main === module) {
  const rl = readline.createInterface({ input: process.stdin });
  rl.on('line', (line) => {
    if (!line.trim()) return;
    let msg;
    try { msg = JSON.parse(line); } catch (e) { return; }
    if (msg.id == null) return; // notification
    try {
      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: handle(msg) }) + '\n');
    } catch (e) {
      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, error: { code: -32000, message: e.message } }) + '\n');
    }
  });
}
module.exports = { TOOLS, callTool, handle };
