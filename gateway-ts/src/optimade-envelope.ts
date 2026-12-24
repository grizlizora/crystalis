// SPDX-License-Identifier: MIT
export const OPTIMADE_PROVIDER = {
  name: 'CRYSTALIS',
  description: 'CRYSTALIS Inverse-Design Synthesis & Stability Engine',
  prefix: 'crystalis',
  homepage: 'https://github.com/crystalis-materials/crystalis',
} as const;

export function buildOptimadeMeta(
  representation: string,
  dataReturned: number,
  dataAvailable: number,
  moreDataAvailable: boolean,
): Record<string, unknown> {
  return {
    query: { representation },
    api_version: '1.1.0',
    time_stamp: new Date().toISOString(),
    data_returned: dataReturned,
    data_available: dataAvailable,
    more_data_available: moreDataAvailable,
    provider: OPTIMADE_PROVIDER,
    implementation: { name: 'crystalis-gateway', version: '0.1.0' },
  };
}

export function buildOptimadeError(status: number, title: string, detail: string): Record<string, unknown> {
  return {
    meta: buildOptimadeMeta('/', 0, 0, false),
    errors: [{ id: `err-${status}`, status: String(status), title, detail }],
  };
}

export function buildStructuresInfoResponse(): Record<string, unknown> {
  return {
    links: { next: null },
    meta: buildOptimadeMeta('/v1/info/structures', 1, 1, false),
    data: {
      description: 'CRYSTALIS OPTIMADE v1.1 structures endpoint',
      properties: {
        chemical_formula_reduced: { description: 'Reduced chemical formula', type: 'string' },
        elements: { description: 'Sorted unique element symbols', type: 'list' },
        nelements: { description: 'Number of distinct elements', type: 'integer' },
        nsites: { description: 'Number of sites in unit cell', type: 'integer' },
        lattice_vectors: { description: 'Row-vector 3x3 lattice matrix in Angstrom', type: 'list' },
        cartesian_site_positions: { description: 'Cartesian site coordinates in Angstrom', type: 'list' },
        species: { description: 'OPTIMADE species definitions', type: 'list' },
        species_at_sites: { description: 'Species name at each site', type: 'list' },
        elements_ratios: { description: 'Atomic fraction per element', type: 'list' },
        nperiodic_dimensions: { description: 'Number of periodic dimensions', type: 'integer' },
        dimension_types: { description: 'Periodicity flags per lattice vector', type: 'list' },
        _crystalis_space_group: { description: 'Hermann-Mauguin space group symbol', type: 'string' },
        _crystalis_crystal_system: { description: 'Bravais crystal system', type: 'string' },
        _crystalis_charges: { description: 'Site formal oxidation states', type: 'list' },
        _crystalis_energy_per_atom_0k: { description: '0 K energy per atom in eV', type: 'float' },
      },
    },
  };
}

export function buildOpenApiSchema(): Record<string, unknown> {
  return {
    openapi: '3.1.0',
    info: { title: 'CRYSTALIS OPTIMADE v1.1 & Inverse Design Gateway', version: '0.1.0' },
    paths: {
      '/versions': { get: { summary: 'Supported OPTIMADE API versions' } },
      '/v1/info': { get: { summary: 'OPTIMADE v1.1 provider metadata' } },
      '/v1/info/structures': { get: { summary: 'OPTIMADE v1.1 structure property metadata' } },
      '/v1/structures': { get: { summary: 'Paginated & filterable OPTIMADE v1.1 structures' } },
      '/v1/structures/{id}': { get: { summary: 'Fetch single OPTIMADE structure by id' } },
      '/v1/design': { post: { summary: 'Inverse crystal design (JSON, CIF/POSCAR/extXYZ/pymatgen, or SSE)' } },
      '/v1/evaluate': { post: { summary: '4-Mutation Gate on CIF/POSCAR/extXYZ/OPTIMADE/pymatgen/CrystalState' } },
    },
  };
}

export function parseNonNegInt(raw: string | null, fallback: number, min: number, max: number): number | null {
  if (raw === null) return fallback;
  if (!/^\d+$/.test(raw)) return null;
  const val = Number(raw);
  return Number.isSafeInteger(val) && val >= min && val <= max ? val : null;
}

export function validateEvaluateStructures(raw: unknown): string | null {
  if (raw === undefined) return null;
  if (!Array.isArray(raw)) return 'structures must be an array';
  for (const item of raw) {
    if (typeof item === 'string') {
      if (!item.trim()) return 'structure string must be non-empty';
      continue;
    }
    if (typeof item !== 'object' || item === null || Array.isArray(item)) {
      return 'each structure must be a structure string (CIF/POSCAR/extXYZ) or object';
    }
    const s = item as Record<string, unknown>;
    const isOpt = 'attributes' in s || 'lattice_vectors' in s;
    const isPmg = 'sites' in s || 'structure' in s;
    if (isOpt || isPmg) continue;
    if (!Array.isArray(s.lattice) || s.lattice.length !== 3) return 'structure.lattice must be a 3x3 array';
    if (!Array.isArray(s.species) || !Array.isArray(s.frac_coords)) {
      return 'structure requires species and frac_coords arrays';
    }
    if (s.charges !== undefined && s.charges !== null && !Array.isArray(s.charges)) {
      return 'structure.charges must be an array or null';
    }
  }
  return null;
}
