// SPDX-License-Identifier: MIT

export class UnsupportedFilterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'UnsupportedFilterError';
  }
}

type OptEntry = Record<string, unknown>;

function attrsOf(entry: OptEntry): Record<string, unknown> {
  const a = entry.attributes;
  return typeof a === 'object' && a !== null ? (a as Record<string, unknown>) : {};
}

function parseQuotedList(raw: string): string[] {
  const out: string[] = [];
  for (const part of raw.split(',')) {
    const trimmed = part.trim();
    const m = /^"([^"]+)"$/.exec(trimmed);
    if (!m) throw new UnsupportedFilterError(`Unsupported quoted value in filter: ${trimmed}`);
    out.push(m[1]);
  }
  return out;
}

function evalNumOp(lhs: number, op: string, rhs: number): boolean {
  if (op === '=') return lhs === rhs;
  if (op === '!=') return lhs !== rhs;
  if (op === '>') return lhs > rhs;
  if (op === '>=') return lhs >= rhs;
  if (op === '<') return lhs < rhs;
  if (op === '<=') return lhs <= rhs;
  throw new UnsupportedFilterError(`Unsupported numeric operator: ${op}`);
}

function matchClause(entry: OptEntry, clause: string): boolean {
  const attrs = attrsOf(entry);
  const elMatch = /^elements\s+HAS(?:\s+(ALL|ANY))?\s+(.+)$/i.exec(clause);
  if (elMatch) {
    const mode = (elMatch[1] ?? 'ALL').toUpperCase();
    const wanted = parseQuotedList(elMatch[2]);
    const present = new Set(Array.isArray(attrs.elements) ? (attrs.elements as string[]) : []);
    return mode === 'ANY' ? wanted.some((w) => present.has(w)) : wanted.every((w) => present.has(w));
  }
  const numMatch = /^(nelements|nsites)\s*(=|!=|>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)$/.exec(clause);
  if (numMatch) {
    const val = Number(attrs[numMatch[1]]);
    return Number.isFinite(val) && evalNumOp(val, numMatch[2], Number(numMatch[3]));
  }
  const strMatch = /^(chemical_formula_reduced|_crystalis_space_group)\s*(=|!=)\s*"([^"]*)"$/.exec(clause);
  if (strMatch) {
    const actual = String(attrs[strMatch[1]] ?? '');
    return strMatch[2] === '=' ? actual === strMatch[3] : actual !== strMatch[3];
  }
  throw new UnsupportedFilterError(`Unsupported OPTIMADE filter clause: ${clause}`);
}

export function applyOptimadeFilter(entries: OptEntry[], filterParam: string | null): OptEntry[] {
  if (!filterParam || !filterParam.trim()) return entries;
  if (/\b(OR|NOT)\b/i.test(filterParam) || /[()]/.test(filterParam)) {
    throw new UnsupportedFilterError(`Unsupported logical combinator in filter: ${filterParam}`);
  }
  const clauses = filterParam.split(/\s+AND\s+/i).map((c) => c.trim()).filter(Boolean);
  if (clauses.length === 0) return entries;
  return entries.filter((entry) => clauses.every((cl) => matchClause(entry, cl)));
}

export function applyOptimadeSort(entries: OptEntry[], sortParam: string | null): OptEntry[] {
  if (!sortParam || !sortParam.trim()) return entries;
  const keys = sortParam.split(',').map((k) => k.trim()).filter(Boolean);
  const copy = [...entries];
  copy.sort((a, b) => {
    for (const rawKey of keys) {
      const desc = rawKey.startsWith('-');
      const key = desc ? rawKey.slice(1) : rawKey;
      const va = key === 'id' ? a.id : attrsOf(a)[key];
      const vb = key === 'id' ? b.id : attrsOf(b)[key];
      let cmp = 0;
      if (typeof va === 'number' && typeof vb === 'number') cmp = va - vb;
      else cmp = String(va ?? '').localeCompare(String(vb ?? ''));
      if (cmp !== 0) return desc ? -cmp : cmp;
    }
    return 0;
  });
  return copy;
}

export function applyResponseFields(entries: OptEntry[], fieldsParam: string | null): OptEntry[] {
  if (!fieldsParam || !fieldsParam.trim()) return entries;
  const keep = new Set(fieldsParam.split(',').map((f) => f.trim()).filter(Boolean));
  return entries.map((entry) => {
    const attrs = attrsOf(entry);
    const projected: Record<string, unknown> = {};
    for (const k of keep) {
      if (k in attrs) projected[k] = attrs[k];
    }
    return { ...entry, attributes: projected };
  });
}
