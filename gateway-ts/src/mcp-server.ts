// SPDX-License-Identifier: MIT
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadMcpSdk, type McpSdkBundle } from './dep-loader.ts';
import { dispatchInvdesTool, INVDES_TOOL_DEFINITIONS } from './mcp-tools.ts';
import { CrystalisWorkerBridge } from './worker-bridge.ts';

const MAX_BODY_BYTES = 1_048_576;

function sendRpc(res: ServerResponse, code: number, payload: Record<string, unknown>): void {
  const out = JSON.stringify(payload);
  res.writeHead(code, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(out) });
  res.end(out);
}

async function readBoundedBody(req: IncomingMessage): Promise<string> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const ch of req) {
    const buf = Buffer.from(ch);
    total += buf.length;
    if (total > MAX_BODY_BYTES) throw new Error('PAYLOAD_TOO_LARGE');
    chunks.push(buf);
  }
  return Buffer.concat(chunks).toString('utf8');
}

export async function startStdioMcpServer(
  bridge: CrystalisWorkerBridge = new CrystalisWorkerBridge(),
): Promise<InstanceType<McpSdkBundle['Server']>> {
  const sdk = await loadMcpSdk();
  const server = new sdk.Server({ name: 'crystalis-mcp', version: '0.1.0' }, { capabilities: { tools: {} } });
  server.setRequestHandler(sdk.ListToolsRequestSchema, async () => ({
    tools: INVDES_TOOL_DEFINITIONS.map((t) => ({ ...t })),
  }));
  server.setRequestHandler(sdk.CallToolRequestSchema, async (rawReq: unknown) => {
    const p = (rawReq as { params?: { name?: unknown; arguments?: unknown } }).params;
    return dispatchInvdesTool(bridge, typeof p?.name === 'string' ? p.name : '', p?.arguments);
  });
  await server.connect(new sdk.StdioServerTransport());
  let closed = false;
  const shutdown = () => { if (!closed) { closed = true; void server.close().finally(() => bridge.close()); } };
  process.stdin.once('end', shutdown).once('close', shutdown);
  return server;
}

export function startHttpMcpServer(
  port: number, host: string = process.env.CRYSTALIS_HOST ?? '127.0.0.1',
  bridge: CrystalisWorkerBridge = new CrystalisWorkerBridge(),
) {
  const server = createServer(async (req: IncomingMessage, res: ServerResponse) => {
    try {
      if (req.url !== '/mcp' || req.method !== 'POST') {
        return sendRpc(res, 404, { jsonrpc: '2.0', id: null, error: { code: -32601, message: 'Not found' } });
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse((await readBoundedBody(req)) || '{}');
      } catch (err) {
        const big = err instanceof Error && err.message === 'PAYLOAD_TOO_LARGE';
        return sendRpc(res, big ? 413 : 400, {
          jsonrpc: '2.0', id: null,
          error: { code: -32700, message: big ? 'Payload exceeds 1 MB limit' : 'Parse error: malformed JSON' },
        });
      }
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        return sendRpc(res, 400, { jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } });
      }
      const body = parsed as { id?: unknown; method?: unknown; params?: { name?: string; arguments?: unknown } };
      const id = body.id ?? null;
      if (typeof body.method !== 'string' || !body.method) {
        return sendRpc(res, 400, { jsonrpc: '2.0', id, error: { code: -32600, message: 'Invalid Request: method required' } });
      }
      if (body.method === 'initialize') {
        return sendRpc(res, 200, {
          jsonrpc: '2.0', id,
          result: { protocolVersion: '2025-03-26', capabilities: { tools: {} }, serverInfo: { name: 'crystalis-mcp', version: '0.1.0' } },
        });
      }
      if (body.method === 'notifications/initialized') { res.writeHead(202); return res.end(); }
      if (body.method === 'tools/list') {
        return sendRpc(res, 200, { jsonrpc: '2.0', id, result: { tools: INVDES_TOOL_DEFINITIONS } });
      }
      if (body.method === 'tools/call') {
        const result = await dispatchInvdesTool(bridge, String(body.params?.name ?? ''), body.params?.arguments);
        return sendRpc(res, 200, { jsonrpc: '2.0', id, result });
      }
      sendRpc(res, 400, { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${body.method}` } });
    } catch (err) {
      if (!res.headersSent) sendRpc(res, 500, { jsonrpc: '2.0', id: null, error: { code: -32603, message: String(err) } });
    }
  });
  server.requestTimeout = 30_000;
  return new Promise<typeof server>((resolveFn) => {
    server.listen(port, host, () => resolveFn(server));
  });
}

const isDirectRun = fileURLToPath(import.meta.url) === resolve(process.argv[1] ?? '');
if (isDirectRun) {
  const httpIdx = process.argv.indexOf('--http-port');
  const hostIdx = process.argv.indexOf('--host');
  const host = hostIdx !== -1 ? (process.argv[hostIdx + 1] ?? '127.0.0.1') : (process.env.CRYSTALIS_HOST ?? '127.0.0.1');
  if (httpIdx !== -1) {
    const port = Number(process.argv[httpIdx + 1] ?? 8090);
    if (!Number.isInteger(port) || port < 1 || port > 65535) {
      process.stderr.write(`crystalis-mcp invalid --http-port: ${String(process.argv[httpIdx + 1])}\n`);
      process.exitCode = 1;
    } else {
      const bridge = new CrystalisWorkerBridge();
      startHttpMcpServer(port, host, bridge)
        .then((srv) => {
          const stop = () => { srv.close(); bridge.close(); };
          process.once('SIGINT', stop);
          process.once('SIGTERM', stop);
        })
        .catch((err: unknown) => {
          process.stderr.write(`crystalis-mcp http error: ${String(err)}\n`);
          bridge.close();
          process.exitCode = 1;
        });
    }
  } else {
    startStdioMcpServer().catch((err: unknown) => {
      process.stderr.write(`crystalis-mcp stdio error: ${String(err)}\n`);
      process.exitCode = 1;
    });
  }
}
