// SPDX-License-Identifier: MIT
import type { CrystalisWorkerBridge } from './worker-bridge.ts';

export interface McpToolDef {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: {
    readonly type: 'object';
    readonly properties: Record<string, Record<string, unknown>>;
    readonly additionalProperties: boolean;
  };
}

export const INVDES_TOOL_DEFINITIONS: readonly McpToolDef[] = [
  {
    name: 'invdes_design',
    description: 'Generate symmetry-respecting U(1)-neutral candidate crystals via Wyckoff orbits + Reynolds + ADMM.',
    inputSchema: {
      type: 'object',
      properties: {
        crystal_system: { type: 'string', description: 'cubic|tetragonal|hexagonal|orthorhombic|trigonal|monoclinic|triclinic' },
        space_group: { type: 'string' },
        n_candidates: { type: 'integer' },
        seed: { type: 'integer' },
        output_format: { type: 'string', description: 'cif|poscar|extxyz|optimade|pymatgen|json' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'invdes_prune_stratum',
    description: 'Prune candidate phase over (T, P)-box via analytical 4-Corner Tropical Theorem.',
    inputSchema: {
      type: 'object',
      properties: {
        cand: { type: 'array', items: { type: 'number' } },
        refs: { type: 'array', items: { type: 'array', items: { type: 'number' } } },
        t_range: { type: 'array', items: { type: 'number' } },
        p_range: { type: 'array', items: { type: 'number' } },
        margin_ev: { type: 'number' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'invdes_check_kinetics',
    description: 'Evaluate k-ion Dirichlet string barrier and weighted Physarum-Hodge H^1 projection.',
    inputSchema: {
      type: 'object',
      properties: {
        e_single: { type: 'number' },
        k_ions: { type: 'integer' },
        d_over_l: { type: 'number' },
        e_int: { type: 'number' },
        b1_t: { type: 'array', items: { type: 'array', items: { type: 'number' } } },
        b2: { type: 'array', items: { type: 'array', items: { type: 'number' } } },
        flow: { type: 'array', items: { type: 'number' } },
        physarum_steps: { type: 'integer' },
        decay: { type: 'number' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'invdes_verify_gate',
    description: 'Run 4-Mutation Anti-Gaming Gate and 0 K vs kinetic evaluation on supplied or generated structures.',
    inputSchema: {
      type: 'object',
      properties: {
        seed: { type: 'integer' },
        n_candidates: { type: 'integer' },
        effort_count: { type: 'integer' },
        input_format: { type: 'string', description: 'auto|cif|poscar|extxyz|optimade|pymatgen|json' },
        structures: { type: 'array', description: 'Array of CIF/POSCAR/extXYZ strings or OPTIMADE/pymatgen/CrystalState objects' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'invdes_bench_run',
    description: 'Execute hermetic LeMat-GenBench, MP X-S.U.N., and honest GS-4 ablation suite.',
    inputSchema: {
      type: 'object',
      properties: { seed: { type: 'integer' } },
      additionalProperties: false,
    },
  },
  {
    name: 'invdes_status',
    description: 'Report CRYSTALIS device capabilities, full puzzle registry, and optional MLIP/DFT backends.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
  },
];

const TOOL_TO_RPC: Readonly<Record<string, string>> = {
  invdes_design: 'design',
  invdes_prune_stratum: 'prune_stratum',
  invdes_check_kinetics: 'check_kinetics',
  invdes_verify_gate: 'verify_gate',
  invdes_bench_run: 'bench',
  invdes_status: 'status',
};

export async function dispatchInvdesTool(
  bridge: CrystalisWorkerBridge,
  toolName: string,
  rawArgs: unknown,
): Promise<{ content: Array<{ type: 'text'; text: string }>; isError?: boolean }> {
  const rpcMethod = TOOL_TO_RPC[toolName];
  if (!rpcMethod) {
    return { content: [{ type: 'text', text: JSON.stringify({ error: `Unknown tool: ${toolName}` }) }], isError: true };
  }
  if (Array.isArray(rawArgs)) {
    return { content: [{ type: 'text', text: JSON.stringify({ error: 'Tool arguments must be a JSON object' }) }], isError: true };
  }
  const params = typeof rawArgs === 'object' && rawArgs !== null && !Array.isArray(rawArgs)
    ? (rawArgs as Record<string, unknown>) : {};
  try {
    const result = await bridge.call(rpcMethod, params);
    return { content: [{ type: 'text', text: JSON.stringify(result, null, 2) }] };
  } catch (err) {
    return {
      content: [{ type: 'text', text: JSON.stringify({ error: err instanceof Error ? err.message : String(err) }) }],
      isError: true,
    };
  }
}
