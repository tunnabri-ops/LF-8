#!/usr/bin/env node
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const { execFileSync } = require('child_process');
const lf8 = require('./lf8');

function parseArgs(argv) {
  const out = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) out[key] = argv[++i];
      else out[key] = true;
    } else out._.push(a);
  }
  return out;
}

function hardwareFrom(args) {
  if (args.hw) {
    const hw = lf8.findHardware(args.hw);
    if (!hw) throw new Error('unknown hardware "' + args.hw + '" — run: lf8 hardware');
    return Object.assign({}, hw);
  }
  if (args.vram != null || args.ram != null) {
    return {
      name: 'custom',
      vramGB: Number(args.vram || 0),
      ramGB: Number(args.ram || 32),
      bandwidthGBs: Number(args.bandwidth || 400),
      ramBandwidthGBs: Number(args['ram-bandwidth'] || 45),
    };
  }
  return detectHardware();
}

/* Best-effort local detection: nvidia-smi for VRAM, os for RAM. */
function detectHardware(runner) {
  const ramGB = Math.round(os.totalmem() / 1e9);
  let vramGB = 0, gpuName = null;
  const run = runner || ((cmd, a) => execFileSync(cmd, a, { encoding: 'utf8', timeout: 4000 }));
  try {
    const out = run('nvidia-smi', ['--query-gpu=name,memory.total', '--format=csv,noheader,nounits']);
    const first = String(out).trim().split('\n')[0];
    const parts = first.split(',').map((s) => s.trim());
    if (parts.length >= 2 && Number(parts[1]) > 0) {
      gpuName = parts[0];
      vramGB = Math.round(Number(parts[1]) / 1024);
    }
  } catch (e) { /* no NVIDIA GPU or no driver tools: CPU-only answer */ }
  const known = gpuName ? lf8.HARDWARE.find((h) => gpuName.toLowerCase().includes(h.name.split(' ')[1] || '\0') && Math.abs(h.vramGB - vramGB) <= 1) : null;
  return {
    name: gpuName ? gpuName + ' ' + vramGB + ' GB (detected)' : 'this machine (no GPU detected)',
    vramGB, ramGB,
    bandwidthGBs: known ? known.bandwidthGBs : 400,
    ramBandwidthGBs: 45,
  };
}

function verdictText(f) {
  if (f.verdict === 'gpu') return 'fits on GPU';
  if (f.verdict === 'partial') return 'partial offload (' + f.gpuLayers + '/' + f.layers + ' layers on GPU)';
  if (f.verdict === 'cpu') return 'CPU/RAM only';
  return 'does not fit';
}

function printTable(rows) {
  const widths = rows[0].map((_, i) => Math.max.apply(null, rows.map((r) => String(r[i]).length)));
  for (const r of rows) {
    console.log(r.map((c, i) => String(c).padEnd(widths[i])).join('  ').trimEnd());
  }
}

const HELP = `LF-8 — which open-weight LLM actually runs on your hardware?

Usage:
  lf8 recommend [--hw "RTX 4090"] [--vram 12 --ram 32] [--ctx 8192]
                [--tag code|chat|reasoning|vision] [--mode quality|balanced|fast]
                [--partial] [--limit 10] [--json]
  lf8 check <model> [--quant Q4_K_M] [--hw ...] [--ctx 8192] [--kv f16|q8|q4] [--json]
  lf8 quants <model> [--hw ...] [--ctx 8192]
  lf8 models [--tag code]
  lf8 hardware
  lf8 detect
  lf8 serve [--port 4178]

With no --hw/--vram, your own machine is detected (nvidia-smi + RAM).
All sizes and speeds are estimates; see README for the method and limits.`;

function main(argv) {
  const args = parseArgs(argv);
  const cmd = args._[0] || 'recommend';
  const ctx = args.ctx ? Number(args.ctx) : 8192;
  const opts = { ctx, kv: args.kv || 'f16' };

  if (cmd === 'help' || args.help) { console.log(HELP); return; }

  if (cmd === 'models') {
    const rows = [['Model', 'Params', 'Active', 'Max ctx', 'Tags']];
    for (const m of lf8.MODELS) {
      if (args.tag && !m.tags.includes(args.tag)) continue;
      rows.push([m.name, m.params + 'B', m.active ? m.active + 'B' : '—', String(m.maxCtx), m.tags.join(', ')]);
    }
    printTable(rows);
    return;
  }

  if (cmd === 'hardware') {
    const rows = [['Hardware', 'VRAM', 'RAM', 'Bandwidth']];
    for (const h of lf8.HARDWARE) rows.push([h.name, h.vramGB + ' GB', h.ramGB + ' GB', (h.bandwidthGBs || h.ramBandwidthGBs) + ' GB/s']);
    printTable(rows);
    return;
  }

  if (cmd === 'detect') {
    const hw = detectHardware();
    if (args.json) console.log(JSON.stringify(hw, null, 2));
    else console.log(hw.name + '\n  VRAM ' + hw.vramGB + ' GB · RAM ' + hw.ramGB + ' GB · assumed bandwidth ' + hw.bandwidthGBs + ' GB/s');
    return;
  }

  if (cmd === 'recommend') {
    const hw = hardwareFrom(args);
    const rows = lf8.recommend(hw, Object.assign({}, opts, {
      tag: args.tag, mode: args.mode || 'balanced',
      allowPartial: !!args.partial, limit: args.limit ? Number(args.limit) : 12,
    }));
    if (args.json) { console.log(JSON.stringify({ hardware: hw, ctx, results: rows }, null, 2)); return; }
    console.log('Best fits for ' + hw.name + ' (VRAM ' + hw.vramGB + ' GB, RAM ' + hw.ramGB + ' GB) at ' + ctx + ' context:\n');
    if (!rows.length) { console.log('Nothing in the catalogue fits. Try --partial or a smaller context.'); return; }
    const table = [['#', 'Model', 'Quant', 'Total', 'Verdict', '~tok/s', 'Quality', 'Max ctx on GPU']];
    rows.forEach((r, i) => table.push([
      String(i + 1), r.model, r.quant, r.totalGB + ' GB', verdictText(r),
      String(r.tokPerSec), String(r.quality), r.maxCtxOnGpu ? String(r.maxCtxOnGpu) : '—',
    ]));
    printTable(table);
    console.log('\nEstimates only — real speed depends on runtime, drivers and thermals.');
    return;
  }

  if (cmd === 'check' || cmd === 'quants') {
    const query = args._.slice(1).join(' ');
    if (!query) throw new Error('name a model, e.g. lf8 check "Qwen3 32B" --hw "RTX 4090"');
    const model = lf8.findModel(query);
    if (!model) throw new Error('model not in catalogue: "' + query + '" — run: lf8 models');
    const hw = hardwareFrom(args);
    if (cmd === 'quants') {
      const table = [['Quant', 'Weights', 'KV', 'Total', 'Verdict', '~tok/s', 'Quality']];
      for (const f of lf8.quantTable(model, hw, opts)) {
        table.push([f.quant, f.weightsGB + ' GB', f.kvGB + ' GB', f.totalGB + ' GB', verdictText(f), String(f.tokPerSec), String(f.quality)]);
      }
      console.log(model.name + ' on ' + hw.name + ' at ' + ctx + ' context:\n');
      printTable(table);
      return;
    }
    const quant = args.quant || 'Q4_K_M';
    const f = lf8.fit(model, quant, hw, opts);
    if (args.json) { console.log(JSON.stringify({ hardware: hw, fit: f }, null, 2)); return; }
    console.log(model.name + ' ' + f.quant + ' on ' + hw.name + ' at ' + f.ctx + ' context');
    console.log('  weights ' + f.weightsGB + ' GB + KV cache ' + f.kvGB + ' GB + overhead ' + f.overheadGB + ' GB = ' + f.totalGB + ' GB');
    console.log('  verdict: ' + verdictText(f) + (f.verdict !== 'no' ? ' · ~' + f.tokPerSec + ' tok/s decode' : ''));
    const maxCtx = lf8.maxContextOnGpu(model, quant, hw, opts);
    if (maxCtx) console.log('  largest context that stays fully on GPU: ' + maxCtx + ' tokens');
    const smallest = lf8.smallestMachine(model, quant, opts);
    if (smallest) console.log('  smallest catalogue machine that runs it fully on GPU: ' + smallest.hardware);
    return;
  }

  if (cmd === 'serve') {
    const port = Number(args.port || 4178);
    const root = path.join(__dirname, '..');
    const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' };
    http.createServer((req, res) => {
      const urlPath = req.url === '/' ? '/public/index.html' : req.url.split('?')[0];
      const file = path.normalize(path.join(root, urlPath));
      if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
        res.writeHead(404); res.end('not found'); return;
      }
      res.writeHead(200, { 'Content-Type': types[path.extname(file)] || 'text/plain' });
      res.end(fs.readFileSync(file));
    }).listen(port, () => console.log('LF-8 studio at http://localhost:' + port));
    return;
  }

  throw new Error('unknown command "' + cmd + '"\n\n' + HELP);
}

if (require.main === module) {
  try { main(process.argv.slice(2)); }
  catch (e) { console.error('error: ' + e.message); process.exit(1); }
}
module.exports = { parseArgs, detectHardware, verdictText, main };
