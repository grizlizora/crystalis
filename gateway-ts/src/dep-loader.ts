// SPDX-License-Identifier: MIT
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export interface McpSdkBundle {
  readonly Server: new (info: Record<string, unknown>, opts: Record<string, unknown>) => {
    setRequestHandler(schema: unknown, handler: (req: unknown) => Promise<unknown>): void;
    connect(transport: unknown): Promise<void>;
  };
  readonly StdioServerTransport: new () => unknown;
  readonly ListToolsRequestSchema: unknown;
  readonly CallToolRequestSchema: unknown;
}

function candidateNodeModulesDirs(): string[] {
  const here = dirname(fileURLToPath(import.meta.url));
  const envDir = process.env.CRYSTALIS_NODE_MODULES;
  const dirs = [
    ...(envDir ? [resolve(envDir)] : []),
    resolve(here, '../node_modules'),
    resolve(here, '../../node_modules'),
  ];
  return dirs.filter((d) => existsSync(d));
}

async function loadFromLoader(
  loadMod: (rel: string) => Promise<Record<string, unknown>>,
): Promise<McpSdkBundle | null> {
  const [srv, stdio, types] = await Promise.all([
    loadMod('server/index.js'),
    loadMod('server/stdio.js'),
    loadMod('types.js'),
  ]);
  if (typeof srv.Server !== 'function' || typeof stdio.StdioServerTransport !== 'function') return null;
  if (types.ListToolsRequestSchema === undefined || types.CallToolRequestSchema === undefined) return null;
  return {
    Server: srv.Server as McpSdkBundle['Server'],
    StdioServerTransport: stdio.StdioServerTransport as McpSdkBundle['StdioServerTransport'],
    ListToolsRequestSchema: types.ListToolsRequestSchema,
    CallToolRequestSchema: types.CallToolRequestSchema,
  };
}

export async function loadMcpSdk(): Promise<McpSdkBundle> {
  try {
    const bare = await loadFromLoader(
      async (rel) => (await import(`@modelcontextprotocol/sdk/${rel}`)) as Record<string, unknown>,
    );
    if (bare !== null) return bare;
  } catch {
    // Fall through to local/env node_modules resolution.
  }
  for (const dir of candidateNodeModulesDirs()) {
    try {
      const loaded = await loadFromLoader(async (rel) => {
        const target = resolve(dir, '@modelcontextprotocol/sdk/dist/esm', rel);
        return (await import(pathToFileURL(target).href)) as Record<string, unknown>;
      });
      if (loaded !== null) return loaded;
    } catch {
      continue;
    }
  }
  throw new Error(
    'CRYSTALIS_DEP_MISSING: @modelcontextprotocol/sdk not found; run npm ci in gateway-ts or set CRYSTALIS_NODE_MODULES',
  );
}
