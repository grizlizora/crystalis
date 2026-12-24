// SPDX-License-Identifier: MIT
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dispatchInvdesTool } from './mcp-tools.ts';
import { CrystalisWorkerBridge } from './worker-bridge.ts';

function readNumFlag(argv: readonly string[], flag: string, fallback: number): number {
  const idx = argv.indexOf(flag);
  if (idx === -1 || idx + 1 >= argv.length) return fallback;
  const parsed = Number(argv[idx + 1]);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function readStrFlag(argv: readonly string[], flag: string, fallback: string): string {
  const idx = argv.indexOf(flag);
  if (idx === -1 || idx + 1 >= argv.length) return fallback;
  return argv[idx + 1];
}

async function readStdinUtf8(): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : Buffer.from(chunk));
  }
  return Buffer.concat(chunks).toString('utf8');
}

export async function runGatewayCli(
  argv: readonly string[],
  bridge: CrystalisWorkerBridge = new CrystalisWorkerBridge(),
): Promise<string> {
  const cmd = argv[0] ?? 'status';
  const seed = readNumFlag(argv, '--seed', 42);
  const n = readNumFlag(argv, '--n', 3);
  const system = readStrFlag(argv, '--system', 'cubic');
  const inputPath = readStrFlag(argv, '--input', '');
  const fmt = readStrFlag(argv, '--format', 'auto');
  const asCif = argv.includes('--cif');
  const map: Record<string, string> = {
    status: 'invdes_status',
    design: 'invdes_design',
    prune: 'invdes_prune_stratum',
    kinetics: 'invdes_check_kinetics',
    verify: 'invdes_verify_gate',
    evaluate: 'invdes_verify_gate',
    bench: 'invdes_bench_run',
  };
  const tool = map[cmd];
  if (!tool) throw new Error(`Unknown gateway CLI command: ${cmd}`);
  const params: Record<string, unknown> = { seed, n_candidates: n, crystal_system: system };
  if (cmd === 'design') {
    params.output_format = asCif ? 'cif' : (fmt === 'auto' ? 'cif' : fmt);
  }
  if (cmd === 'evaluate' || cmd === 'verify') {
    let raw = '';
    if (inputPath) {
      raw = inputPath === '-' ? await readStdinUtf8() : readFileSync(inputPath, 'utf8');
      if (!raw.trim()) throw new Error(`Empty structure input for --input ${inputPath}`);
    } else if (!process.stdin.isTTY) {
      raw = await readStdinUtf8();
    }
    if (raw.trim()) {
      params.structures = [raw];
      params.input_format = fmt;
    }
  }
  const out = await dispatchInvdesTool(bridge, tool, params);
  const text = out.content[0]?.text ?? '{}';
  if (out.isError) throw new Error(text);
  if (cmd === 'design' && (asCif || fmt === 'cif' || fmt === 'poscar' || fmt === 'vasp' || fmt === 'extxyz')) {
    const parsed = JSON.parse(text) as { exported?: unknown[]; cifs?: string[] };
    const list = parsed.exported ?? parsed.cifs ?? [];
    return list.map((x) => (typeof x === 'string' ? x : JSON.stringify(x))).join('\n');
  }
  return text;
}

const isDirectRun = fileURLToPath(import.meta.url) === resolve(process.argv[1] ?? '');
if (isDirectRun) {
  const bridge = new CrystalisWorkerBridge();
  runGatewayCli(process.argv.slice(2), bridge)
    .then((out) => {
      process.stdout.write(`${out}\n`);
      bridge.close();
    })
    .catch((err: unknown) => {
      process.stderr.write(`crystalis-gateway cli error: ${err instanceof Error ? err.message : String(err)}\n`);
      bridge.close();
      process.exitCode = 1;
    });
}
