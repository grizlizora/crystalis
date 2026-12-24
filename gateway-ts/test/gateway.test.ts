// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import type { AddressInfo } from 'node:net';
import { after, before, describe, it } from 'node:test';
import { runGatewayCli } from '../src/cli.ts';
import { loadMcpSdk } from '../src/dep-loader.ts';
import { startHttpMcpServer } from '../src/mcp-server.ts';
import { dispatchInvdesTool, INVDES_TOOL_DEFINITIONS } from '../src/mcp-tools.ts';
import { createOptimadeRestServer } from '../src/optimade-rest.ts';
import { CrystalisWorkerBridge } from '../src/worker-bridge.ts';

describe('CRYSTALIS Headless Gateway (MCP Lifecycle + OPTIMADE v1.1 + Security + CLI)', () => {
  let bridge: CrystalisWorkerBridge;

  before(() => {
    bridge = new CrystalisWorkerBridge();
  });

  after(() => {
    bridge.close();
  });

  it('loads standalone @modelcontextprotocol/sdk and exposes all 6 invdes_* tools', async () => {
    const sdk = await loadMcpSdk();
    assert.equal(typeof sdk.Server, 'function');
    assert.equal(typeof sdk.StdioServerTransport, 'function');
    assert.equal(INVDES_TOOL_DEFINITIONS.length, 6);
  });

  it('evaluates caller-supplied corrupted structures and rejects them via invdes_verify_gate', async () => {
    const badStruct = {
      formula: 'BadNaCl',
      space_group: 'P1',
      crystal_system: 'cubic',
      lattice: [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
      species: ['Na', 'Cl'],
      frac_coords: [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]],
      charges: [2.0, -1.0],
    };
    const gateRes = await dispatchInvdesTool(bridge, 'invdes_verify_gate', { structures: [badStruct] });
    assert.equal(gateRes.isError, undefined);
    const parsed = JSON.parse(gateRes.content[0].text) as {
      verdicts: Array<{ clean_passed: boolean; phi_hyb: number[] }>;
    };
    assert.equal(parsed.verdicts[0].clean_passed, false);
    assert.ok(parsed.verdicts[0].phi_hyb[0] > 0 && parsed.verdicts[0].phi_hyb[1] > 0);

    const kinRes = await dispatchInvdesTool(bridge, 'invdes_check_kinetics', {
      e_single: 0.8, k_ions: 3, d_over_l: 1 / 3, flow: [0.0, 0.0, 2.5, -2.5],
    });
    const kin = JSON.parse(kinRes.content[0].text) as { dirichlet_kernel: number; harm_frac: number };
    assert.ok(kin.dirichlet_kernel < 1e-12 && kin.harm_frac < 1e-10);
  });

  it('serves compliant OPTIMADE v1.1 endpoints, pagination, errors, and full MCP HTTP lifecycle', async () => {
    const restServer = createOptimadeRestServer(bridge);
    await new Promise<void>((r) => restServer.listen(0, '127.0.0.1', () => r()));
    const restPort = (restServer.address() as AddressInfo).port;
    const mcpHttp = await startHttpMcpServer(0, '127.0.0.1', bridge);
    const mcpPort = (mcpHttp.address() as AddressInfo).port;
    try {
      assert.equal((await fetch(`http://127.0.0.1:${restPort}/versions`)).status, 200);
      assert.equal((await fetch(`http://127.0.0.1:${restPort}/v1/info/structures`)).status, 200);

      const pageResp = await fetch(`http://127.0.0.1:${restPort}/v1/structures?page_limit=2&page_offset=1&filter=${encodeURIComponent('nelements >= 3')}`);
      const optJson = (await pageResp.json()) as {
        links: { next: string | null };
        meta: { api_version: string; provider: { name: string }; more_data_available: boolean };
        data: Array<{ id: string; attributes: { species: unknown[]; nperiodic_dimensions: number } }>;
      };
      assert.equal(optJson.meta.api_version, '1.1.0');
      assert.equal(optJson.meta.provider.name, 'CRYSTALIS');
      assert.equal(optJson.data.length, 2);
      assert.equal(optJson.meta.more_data_available, true);
      assert.ok(optJson.links.next && new URL(optJson.links.next, 'http://localhost').searchParams.get('filter') === 'nelements >= 3');
      assert.equal((await dispatchInvdesTool(bridge, 'invdes_status', [])).isError, true);
      assert.equal(optJson.data[0].attributes.nperiodic_dimensions, 3);
      assert.equal((await fetch(`http://127.0.0.1:${restPort}/v1/structures/${optJson.data[0].id}`)).status, 200);

      const badJsonResp = await fetch(`http://127.0.0.1:${restPort}/v1/design`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{not-json',
      });
      assert.equal(badJsonResp.status, 400);
      assert.ok(Array.isArray(((await badJsonResp.json()) as { errors: unknown[] }).errors));

      const badPage = await fetch(`http://127.0.0.1:${restPort}/v1/structures?page_limit=abc`);
      assert.equal(badPage.status, 400);

      const badEval = await fetch(`http://127.0.0.1:${restPort}/v1/evaluate`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ structures: [{ lattice: 'not-3x3' }] }),
      });
      assert.equal(badEval.status, 400);

      const initResp = await fetch(`http://127.0.0.1:${mcpPort}/mcp`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }),
      });
      assert.equal(((await initResp.json()) as { result: { serverInfo: { name: string } } }).result.serverInfo.name, 'crystalis-mcp');

      const notifResp = await fetch(`http://127.0.0.1:${mcpPort}/mcp`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }),
      });
      assert.equal(notifResp.status, 202);

      const nullMcp = await fetch(`http://127.0.0.1:${mcpPort}/mcp`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: 'null',
      });
      assert.equal(nullMcp.status, 400);
      assert.equal(((await nullMcp.json()) as { error: { code: number } }).error.code, -32600);

      const badMcp = await fetch(`http://127.0.0.1:${mcpPort}/mcp`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{bad',
      });
      assert.equal(badMcp.status, 400);
      assert.equal(((await badMcp.json()) as { error: { code: number } }).error.code, -32700);
    } finally {
      restServer.close();
      mcpHttp.close();
    }
  });

  it('runs unified CLI in JSON and CIF modes with populated PUZZLE_REGISTRY', async () => {
    const cifOut = await runGatewayCli(['design', '--n', '1', '--seed', '11', '--cif'], bridge);
    assert.ok(cifOut.includes('_atom_site_charge'));
    const statusOut = JSON.parse(await runGatewayCli(['status'], bridge)) as {
      engine: string; registry: { generators: string[]; surrogates: string[] };
    };
    assert.equal(statusOut.engine, 'crystalis');
    assert.ok(statusOut.registry.generators.length >= 1 && statusOut.registry.surrogates.length >= 1);
  });
});
