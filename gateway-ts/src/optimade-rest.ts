// SPDX-License-Identifier: MIT
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildOpenApiSchema, buildOptimadeError, buildOptimadeMeta,
  buildStructuresInfoResponse, parseNonNegInt, validateEvaluateStructures,
} from './optimade-envelope.ts';
import {
  applyOptimadeFilter, applyOptimadeSort, applyResponseFields, UnsupportedFilterError,
} from './optimade-filter.ts';
import { CrystalisWorkerBridge } from './worker-bridge.ts';

const MAX_BODY_BYTES = 1_048_576;

function sendJson(res: ServerResponse, status: number, payload: unknown): void {
  const body = JSON.stringify(payload);
  res.writeHead(status, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) });
  res.end(body);
}

async function readJsonBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of req) {
    const buf = Buffer.from(chunk);
    if ((total += buf.length) > MAX_BODY_BYTES) throw new Error('PAYLOAD_TOO_LARGE');
    chunks.push(buf);
  }
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  if (!raw) return {};
  const parsed = JSON.parse(raw) as unknown;
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) throw new SyntaxError('JSON object required');
  return parsed as Record<string, unknown>;
}

async function handleStructuresGet(
  url: URL, rawUrl: string, getCatalog: () => Promise<Array<Record<string, unknown>>>, res: ServerResponse,
): Promise<void> {
  const limit = parseNonNegInt(url.searchParams.get('page_limit'), 10, 1, 50);
  const offset = parseNonNegInt(url.searchParams.get('page_offset'), 0, 0, 10000);
  if (limit === null || offset === null) return sendJson(res, 400, buildOptimadeError(400, 'Bad Request', 'Invalid pagination'));
  let all = [...(await getCatalog())];
  try { all = applyOptimadeFilter(all, url.searchParams.get('filter')); } catch (err) {
    if (err instanceof UnsupportedFilterError) return sendJson(res, 501, buildOptimadeError(501, 'Not Implemented', err.message));
    throw err;
  }
  all = applyOptimadeSort(all, url.searchParams.get('sort'));
  const slice = applyResponseFields(all.slice(offset, offset + limit), url.searchParams.get('response_fields'));
  const more = offset + slice.length < all.length;
  const nextQs = new URLSearchParams({ page_limit: String(limit), page_offset: String(offset + limit) });
  for (const k of ['filter', 'sort', 'response_fields']) {
    const v = url.searchParams.get(k);
    if (v !== null) nextQs.set(k, v);
  }
  sendJson(res, 200, { links: { next: more ? `/v1/structures?${nextQs.toString()}` : null }, meta: buildOptimadeMeta(rawUrl, slice.length, all.length, more), data: slice });
}

export function createOptimadeRestServer(bridge: CrystalisWorkerBridge): Server {
  let catalogPromise: Promise<Array<Record<string, unknown>>> | null = null;
  const getCatalog = (): Promise<Array<Record<string, unknown>>> =>
    (catalogPromise ??= bridge.call('design', { n_candidates: 4, seed: 42 }).then((d) => (d.optimade as Array<Record<string, unknown>>) ?? []).catch((e) => { catalogPromise = null; throw e; }));
  const server = createServer(async (req, res) => {
    const url = new URL(req.url ?? '/', 'http://localhost');
    const path = url.pathname;
    try {
      if (req.method === 'GET' && path === '/openapi.json') return sendJson(res, 200, buildOpenApiSchema());
      if (req.method === 'GET' && path === '/versions') return res.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8' }).end('version\n1\n');
      if (req.method === 'GET' && path === '/v1/info') {
        const status = await bridge.call('status');
        return sendJson(res, 200, { links: { next: null }, meta: buildOptimadeMeta('/v1/info', 1, 1, false), data: { id: '/', type: 'info', attributes: { api_version: '1.1.0', available_api_versions: [{ url: '/v1', version: '1.1.0' }], formats: ['json'], entry_types_by_format: { json: ['structures'] }, available_endpoints: ['info', 'structures'], _crystalis_status: status } } });
      }
      if (req.method === 'GET' && path === '/v1/info/structures') return sendJson(res, 200, buildStructuresInfoResponse());
      if (req.method === 'GET' && path === '/v1/structures') return await handleStructuresGet(url, req.url ?? path, getCatalog, res);
      if (req.method === 'GET' && path.startsWith('/v1/structures/')) {
        let id: string;
        try { id = decodeURIComponent(path.slice('/v1/structures/'.length)); } catch { return sendJson(res, 400, buildOptimadeError(400, 'Bad Request', 'Malformed URL encoding')); }
        const found = (await getCatalog()).find((item) => item.id === id);
        return found ? sendJson(res, 200, { links: { next: null }, meta: buildOptimadeMeta(path, 1, 1, false), data: found }) : sendJson(res, 404, buildOptimadeError(404, 'Not Found', `Structure '${id}' not found`));
      }
      if (req.method === 'POST' && (path === '/v1/design' || path === '/v1/evaluate')) {
        let body: Record<string, unknown>;
        try { body = await readJsonBody(req); } catch (err) {
          const code = err instanceof Error && err.message === 'PAYLOAD_TOO_LARGE' ? 413 : 400;
          return sendJson(res, code, buildOptimadeError(code, 'Bad Request', String(err)));
        }
        if (path === '/v1/design') {
          let designed: Record<string, unknown>;
          try { designed = await bridge.call('design', body); } catch (err) {
            return sendJson(res, 400, buildOptimadeError(400, 'Bad Request', err instanceof Error ? err.message : String(err)));
          }
          if (body.stream === true) {
            res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
            for (const item of (designed.optimade as unknown[]) ?? []) res.write(`data: ${JSON.stringify(item)}\n\n`);
            return res.end();
          }
          return sendJson(res, 200, designed);
        }
        const structErr = validateEvaluateStructures(body.structures);
        if (structErr !== null) return sendJson(res, 400, buildOptimadeError(400, 'Bad Request', structErr));
        try { return sendJson(res, 200, await bridge.call('verify_gate', body)); } catch (err) {
          return sendJson(res, 400, buildOptimadeError(400, 'Bad Request', err instanceof Error ? err.message : String(err)));
        }
      }
      return sendJson(res, 404, buildOptimadeError(404, 'Not Found', `Unknown endpoint: ${req.method} ${path}`));
    } catch (err) {
      return sendJson(res, 500, buildOptimadeError(500, 'Internal Server Error', err instanceof Error ? err.message : String(err)));
    }
  });
  server.requestTimeout = 30_000;
  return server;
}

if (fileURLToPath(import.meta.url) === resolve(process.argv[1] ?? '')) {
  const portIdx = process.argv.indexOf('--http-port');
  const rawPort = portIdx !== -1 ? process.argv[portIdx + 1] : (process.env.CRYSTALIS_PORT ?? '8080');
  const port = Number(rawPort);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    process.stderr.write(`crystalis-rest invalid port: ${String(rawPort)}\n`);
    process.exitCode = 1;
  } else {
    const host = process.env.CRYSTALIS_HOST ?? '127.0.0.1';
    const bridge = new CrystalisWorkerBridge(), server = createOptimadeRestServer(bridge);
    const stop = () => { server.close(); bridge.close(); };
    process.once('SIGINT', stop).once('SIGTERM', stop);
    server.listen(port, host, () => process.stdout.write(JSON.stringify({ listening: `http://${host}:${port}` }) + '\n'));
  }
}
