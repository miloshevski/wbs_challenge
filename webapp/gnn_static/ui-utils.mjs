const CYRILLIC = {
  а:'a', б:'b', в:'v', г:'g', д:'d', ѓ:'gj', е:'e', ж:'zh', з:'z', ѕ:'dz', и:'i', ј:'j',
  к:'k', л:'l', љ:'lj', м:'m', н:'n', њ:'nj', о:'o', п:'p', р:'r', с:'s', т:'t', ќ:'kj',
  у:'u', ф:'f', х:'h', ц:'c', ч:'ch', џ:'dzh', ш:'sh'
};
export function normalizeSearch(value) {
  return [...String(value).normalize('NFC').toLowerCase()].map(c => CYRILLIC[c] ?? c).join('')
    .normalize('NFKD').replace(/\p{M}/gu, '').replace(/[^a-z0-9]+/g, ' ').trim();
}
export function medicineSearchIndex(medicine) {
  return normalizeSearch([medicine.name, medicine.cyrillic, medicine.ingredient, medicine.atc_codes,
    medicine.brand_id, medicine.strength, ...(medicine.components || []).map(c => c.ingredient)].filter(Boolean).join(' '));
}
export function matchesSearch(index, query) {
  return normalizeSearch(query).split(' ').filter(Boolean).every(token => index.includes(token));
}
export function zoomViewport(view, factor, anchor = {x: view.x + view.width / 2, y: view.y + view.height / 2}) {
  const width = Math.max(220, Math.min(2200, view.width / factor));
  const ratio = width / view.width;
  return {x: anchor.x - (anchor.x - view.x) * ratio, y: anchor.y - (anchor.y - view.y) * ratio,
    width, height: view.height * ratio};
}
