/* Read-only client for the local backend plus shared labels/formatters. */

export async function api(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({ error: `HTTP ${response.status}` }));
  if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
  return payload;
}

export const SEVERITIES = ['Major', 'Moderate', 'Minor', 'Unknown'];

export const TYPE_LABEL = {
  PharmaceuticalProduct: 'Registry product',
  RegistryIngredient: 'Registry ingredient',
  RegistryIngredientDescription: 'Unparsed ingredient description',
  DDInterDrug: 'DDInter drug',
  DrugInteraction: 'Source-reported interaction',
  ClinicalStudy: 'Clinical study',
  DataSource: 'Data source',
};

export const STATUS_LABEL = {
  source_reported: 'Source-reported interaction',
  no_record_in_downloaded_sources: 'No record found — unknown, not “safe”',
  no_record_coverage_incomplete: 'No record for mapped part — coverage incomplete',
  not_assessable: 'Not assessable — no mapped ingredients',
};

export const EXPANSION_EDGE_TYPES_WITHOUT_MENTIONS = [
  'CONTAINS_INGREDIENT', 'HAS_INGREDIENT_DESCRIPTION', 'MAPS_TO_DDINTER_DRUG', 'INVOLVES_DRUG',
  'CANDIDATE_EVIDENCE_FOR', 'FROM_SOURCE',
];

export const productName = (p) => `${p.latin_name || p.cyrillic_name || p.product_id}${p.strength ? ' ' + p.strength : ''}`;
export const humanize = (value) => String(value ?? '').replaceAll('_', ' ');
export const relationLabel = (value) => humanize(value).toLowerCase();

/** Map a graph node to the details endpoint that describes it. */
export function entityForNode(node) {
  switch (node.type) {
    case 'PharmaceuticalProduct': return { kind: 'product', key: node.product_id, graphId: node.id };
    case 'DDInterDrug': return { kind: 'drug', key: node.drug_id, graphId: node.id };
    case 'DrugInteraction': return { kind: 'interaction', key: node.pair_id || node.id, graphId: node.id };
    case 'ClinicalStudy': return { kind: 'study', key: node.nct_id, graphId: node.id };
    default: return { kind: 'node', key: node.id, graphId: node.id };
  }
}
