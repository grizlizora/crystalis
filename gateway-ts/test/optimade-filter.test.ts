// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import type { AddressInfo } from 'node:net';
import { dirname, resolve } from 'node:path';
import { after, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { createOptimadeRestServer } from '../src/optimade-rest.ts';
import { CrystalisWorkerBridge } from '../src/worker-bridge.ts';

const execFileAsync = promisify(execFile);

describe('CRYSTALIS Gateway P15 Market Formats, OPTIMADE Filter/Sort/Fields & Security', () => {
  const bridge = new CrystalisWorkerBridge();
  after(() => bridge.close());

  it('supports OPTIMADE v1.1 filter, sort, response_fields, 501 unsupported filter, SSE & 413 cap', async () => {
    const rest = createOptimadeRestServer(bridge);
    await new Promise<void>((r) => rest.listen(0, '127.0.0.1', () => r()));
    const port = (rest.address() as AddressInfo).port;
    try {
      const info = await (await fetch(`http://127.0.0.1:${port}/v1/info`)).json() as {
        data: { attributes: { available_api_versions: unknown[]; formats: string[]; available_endpoints: string[] } };
      };
      assert.ok(info.data.attributes.available_api_versions.length >= 1);
      assert.deepEqual(info.data.attributes.formats, ['json']);
      assert.ok(info.data.attributes.available_endpoints.includes('structures'));

      const sInfo = await (await fetch(`http://127.0.0.1:${port}/v1/info/structures`)).json() as {
        data: { properties: Record<string, unknown> };
      };
      assert.ok('_crystalis_space_group' in sInfo.data.properties);

      const filtered = await (
        await fetch(
          `http://127.0.0.1:${port}/v1/structures?filter=${encodeURIComponent('nelements >= 3')}&sort=-id&response_fields=chemical_formula_reduced,nelements`,
        )
      ).json() as { data: Array<{ id: string; attributes: Record<string, unknown> }> };
      assert.equal(filtered.data.length, 4);
      assert.equal(filtered.data[0].id, 'crystalis-3');
      assert.deepEqual(Object.keys(filtered.data[0].attributes).sort(), ['chemical_formula_reduced', 'nelements']);

      const unsupported = await fetch(
        `http://127.0.0.1:${port}/v1/structures?filter=${encodeURIComponent('nelements = 2 OR nsites = 4')}`,
      );
      assert.equal(unsupported.status, 501);

      // Multi-format design (POSCAR) + multi-format evaluate (CIF string & POSCAR string)
      const desRes = await (
        await fetch(`http://127.0.0.1:${port}/v1/design`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ n_candidates: 1, seed: 42, output_format: 'poscar' }),
        })
      ).json() as { cifs: string[]; exported: string[] };
      assert.match(desRes.exported[0], /Direct/);

      const evalRes = await (
        await fetch(`http://127.0.0.1:${port}/v1/evaluate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ structures: [desRes.cifs[0], desRes.exported[0]] }),
        })
      ).json() as { verdicts: Array<{ clean_passed: boolean }> };
      assert.equal(evalRes.verdicts.length, 2);

      // SSE stream
      const sseResp = await fetch(`http://127.0.0.1:${port}/v1/design`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ n_candidates: 2, seed: 42, stream: true }),
      });
      assert.equal(sseResp.status, 200);
      assert.match(sseResp.headers.get('content-type') ?? '', /text\/event-stream/);
      const sseText = await sseResp.text();
      assert.equal(sseText.split('data: ').length - 1, 2);

      // Invalid design params -> HTTP 400 (never 500); malformed percent-encoding -> HTTP 400
      const badDes = await fetch(`http://127.0.0.1:${port}/v1/design`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ n_candidates: 999 }),
      });
      assert.equal(badDes.status, 400);
      assert.equal((await fetch(`http://127.0.0.1:${port}/v1/structures/%E0%A4%A`)).status, 400);

      // REST /v1/evaluate accepts charges: null
      const nullQ = await fetch(`http://127.0.0.1:${port}/v1/evaluate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          structures: [{
            lattice: [[5, 0, 0], [0, 5, 0], [0, 0, 5]],
            species: ['Na', 'Cl'],
            frac_coords: [[0, 0, 0], [0.5, 0.5, 0.5]],
            charges: null,
          }],
        }),
      });
      assert.equal(nullQ.status, 200);

      // 413 Payload Too Large (> 1 MB)
      const huge = 'x'.repeat(1_100_000);
      const tooBig = await fetch(`http://127.0.0.1:${port}/v1/evaluate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pad: huge }),
      });
      assert.equal(tooBig.status, 413);
    } finally {
      rest.close();
    }
  });

  it('pipes gateway CLI hexagonal design --n 2 --cif directly into evaluate and rejects empty --input -', async () => {
    const cliPath = resolve(dirname(fileURLToPath(import.meta.url)), '../src/cli.ts');
    const { stdout } = await execFileAsync(
      'sh',
      [
        '-c',
        `"${process.execPath}" --experimental-strip-types "${cliPath}" design --system hexagonal --n 2 --seed 42 --cif | "${process.execPath}" --experimental-strip-types "${cliPath}" evaluate --seed 42`,
      ],
      { timeout: 25_000 },
    );
    const parsed = JSON.parse(stdout) as { verdicts: Array<{ clean_passed: boolean }> };
    assert.equal(parsed.verdicts.length, 2);
    assert.equal(typeof parsed.verdicts[0].clean_passed, 'boolean');
    await assert.rejects(
      execFileAsync('sh', ['-c', `printf "  \\n" | "${process.execPath}" --experimental-strip-types "${cliPath}" evaluate --input -`], { timeout: 15_000 }),
    );
  });
});
