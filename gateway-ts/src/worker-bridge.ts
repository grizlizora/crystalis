// SPDX-License-Identifier: MIT
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { existsSync } from 'node:fs';
import { delimiter, dirname, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

interface PendingCall {
  readonly resolve: (val: Record<string, unknown>) => void;
  readonly reject: (err: Error) => void;
  readonly timer: NodeJS.Timeout;
}

const MAX_STDERR_BYTES = 16_384;

export function resolveCrystalisPython(): string {
  if (process.env.CRYSTALIS_PYTHON) return process.env.CRYSTALIS_PYTHON;
  const here = dirname(fileURLToPath(import.meta.url));
  const candidates =
    process.platform === 'win32'
      ? [resolve(here, '../../.venv/Scripts/python.exe'), resolve(here, '../../.venv/bin/python'), 'python']
      : [resolve(here, '../../.venv/bin/python'), resolve(here, '../../.venv/Scripts/python.exe'), 'python3'];
  for (const cand of candidates) {
    if (cand === 'python' || cand === 'python3' || existsSync(cand)) return cand;
  }
  return 'python3';
}

export class CrystalisWorkerBridge {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private nextId = 1;
  private readonly pending = new Map<number, PendingCall>();
  private readonly pythonBin: string;
  private readonly timeoutMs: number;
  private stderrRing = '';
  private readonly onSignal: () => void;

  constructor(pythonBin: string = resolveCrystalisPython(), timeoutMs: number = 30_000) {
    this.pythonBin = pythonBin;
    this.timeoutMs = timeoutMs;
    this.onSignal = () => this.close();
    process.once('SIGINT', this.onSignal);
    process.once('SIGTERM', this.onSignal);
  }

  private rejectAll(err: Error): void {
    for (const [, p] of this.pending) {
      clearTimeout(p.timer);
      p.reject(err);
    }
    this.pending.clear();
  }

  private ensureStarted(): ChildProcessWithoutNullStreams {
    if (this.proc && !this.proc.killed && this.proc.exitCode === null) return this.proc;
    const here = dirname(fileURLToPath(import.meta.url));
    const pyRoot = resolve(here, '../../python');
    const env = {
      ...process.env,
      PYTHONPATH: process.env.PYTHONPATH ? `${pyRoot}${delimiter}${process.env.PYTHONPATH}` : pyRoot,
    };
    const child = spawn(this.pythonBin, ['-m', 'crystalis.cli', 'worker'], { stdio: ['pipe', 'pipe', 'pipe'], env });
    child.stderr.on('data', (chunk: Buffer) => {
      if (this.proc !== child) return;
      this.stderrRing = (this.stderrRing + chunk.toString('utf8')).slice(-MAX_STDERR_BYTES);
    });
    child.stdin.on('error', (err) => {
      if (this.proc !== child) return;
      this.rejectAll(new Error(`CRYSTALIS worker stdin error: ${err.message}`));
    });
    child.on('error', (err) => {
      if (this.proc !== child) return;
      this.rejectAll(new Error(`CRYSTALIS worker spawn error: ${err.message}`));
      this.proc = null;
    });
    const rl = createInterface({ input: child.stdout });
    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      try {
        const msg = JSON.parse(trimmed) as { id?: number; ok?: boolean; result?: Record<string, unknown>; error?: string };
        const handler = typeof msg.id === 'number' ? this.pending.get(msg.id) : undefined;
        if (!handler) return;
        clearTimeout(handler.timer);
        this.pending.delete(msg.id as number);
        if (msg.ok && msg.result) handler.resolve(msg.result);
        else handler.reject(new Error(msg.error ?? 'Unknown CRYSTALIS worker error'));
      } catch (err) {
        if (this.proc !== child) return;
        this.rejectAll(err instanceof Error ? err : new Error(String(err)));
      }
    });
    child.on('exit', (code) => {
      if (this.proc !== child) return;
      const detail = this.stderrRing.trim() ? ` (${this.stderrRing.trim().slice(-240)})` : '';
      this.rejectAll(new Error(`CRYSTALIS worker exited with code ${String(code)}${detail}`));
      this.proc = null;
    });
    this.proc = child;
    return child;
  }

  public call(method: string, params: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    const child = this.ensureStarted();
    const id = this.nextId++;
    return new Promise<Record<string, unknown>>((resolveFn, rejectFn) => {
      const timer = setTimeout(() => {
        const timeoutErr = new Error(`CRYSTALIS worker call '${method}' timed out after ${this.timeoutMs}ms`);
        this.pending.delete(id);
        rejectFn(timeoutErr);
        // Recycle wedged Python worker so subsequent calls respawn cleanly
        if (this.proc && !this.proc.killed) {
          this.proc.kill();
          this.proc = null;
        }
        this.rejectAll(timeoutErr);
      }, this.timeoutMs);
      this.pending.set(id, { resolve: resolveFn, reject: rejectFn, timer });
      child.stdin.write(`${JSON.stringify({ id, method, params })}\n`);
    });
  }

  public close(): void {
    process.off('SIGINT', this.onSignal);
    process.off('SIGTERM', this.onSignal);
    this.rejectAll(new Error('CRYSTALIS worker bridge closed'));
    if (this.proc && !this.proc.killed) {
      this.proc.stdin.end();
      this.proc.kill();
    }
    this.proc = null;
  }
}
