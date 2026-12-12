'use strict';
const $ = id => document.getElementById(id);
const names = {none_documented: 'None documented', minor: 'Minor', moderate: 'Moderate', major: 'Major'};
let graphRevision = 0, graphZoom = 1, graphHeight = 520;
let medicines = [], byId = new Map(), chosen = {a: '', b: ''}, pending = false, revision = 0;
function resetResult() {
  revision++;
  $('result').hidden = true;
  $('request-error').hidden = true;
  updateGraph();
}
function refresh() {
  const left = byId.get(chosen.a), right = byId.get(chosen.b);
  const unavailable = [left, right].filter(m => m && !m.supported);
  $('predict').disabled = pending || !left || !right;
  $('swap').disabled = pending || !left || !right;
  $('selection-note').textContent = 'Every ingredient in the first medicine is assessed against every ingredient in the second.';
  if (unavailable.length) $('selection-note').textContent = 'Some ingredients are unresolved. You can inspect the assessment, but incomplete coverage will be shown explicitly.';
  for (const side of ['a', 'b']) {
    const item = byId.get(chosen[side]), detail = $(`detail-${side}`);
    detail.replaceChildren();
    if (!item) { detail.textContent = 'Select a medicine to see its active ingredient.'; continue; }
    const strong = document.createElement('strong');
    strong.textContent = item.ingredient;
    const small = document.createElement('small');
    small.textContent = `${item.cyrillic || item.name} · ${item.atc_codes.replaceAll('|', ', ') || 'ATC unavailable'} · ${item.brand_id}`;
    detail.append(strong, small);
    const coverage = document.createElement('small'); coverage.textContent = item.coverage; detail.append(coverage);
    if (!item.supported) { const reason = document.createElement('p'); reason.className = 'unsupported-note'; reason.textContent = `Incomplete mapping. ${item.unavailable_reason}`; detail.append(reason); }
  }
}
function renderOptions(side) {
  const query = $(`search-${side}`).value.trim().toLocaleLowerCase();
  const matches = medicines.filter(m => `${m.name} ${m.cyrillic} ${m.ingredient} ${m.atc_codes} ${m.brand_id}`.toLocaleLowerCase().includes(query));
  const visible = matches;
  const selected = byId.get(chosen[side]);
  if (selected && !visible.includes(selected)) visible.unshift(selected);
  const select = $(`medicine-${side}`);
  select.replaceChildren(new Option(matches.length ? '— Select a medicine —' : 'No medicines match your search', ''));
  for (const item of visible) select.add(new Option(`${item.name}${item.supported ? '' : item.can_assess ? ' [partial mapping]' : ' [unresolved]'} · ${item.strength || item.ingredient} · ${item.brand_id}`, item.brand_id));
  select.value = chosen[side];
  $(`count-${side}`).textContent = `${matches.length} found`;
}
async function load() {
  $('load-error').hidden = true;
  $('model-status').textContent = 'Loading trained model…';
  try {
    const response = await fetch('/api/medicines');
    if (!response.ok) throw new Error('Could not load the medicine list. Check that the GNN server is running.');
    const data = await response.json();
    medicines = data.medicines;
    byId = new Map(medicines.map(m => [m.brand_id, m]));
    $('model-status').textContent = `${data.model.ensemble_size}-model ensemble · Ready`;
    $('model-id').textContent = `Model ${data.model.id} · Offline inference`;
    $('catalog-count').textContent = `${medicines.length.toLocaleString()} ${data.full_registry ? 'registry' : 'eligible'} products · ${data.supported_count.toLocaleString()} fully mapped`;
    for (const side of ['a', 'b']) {
      $(`search-${side}`).disabled = false;
      $(`medicine-${side}`).disabled = false;
      renderOptions(side);
    }
    refresh();
  } catch (error) {
    $('model-status').textContent = 'Connection unavailable';
    $('catalog-count').textContent = 'Medicine list unavailable';
    $('load-message').textContent = error.message;
    $('load-error').hidden = false;
  }
}
for (const side of ['a', 'b']) {
  $(`search-${side}`).addEventListener('input', () => {
    chosen[side] = '';
    resetResult(); renderOptions(side); refresh();
  });
  $(`medicine-${side}`).addEventListener('change', event => {
    chosen[side] = event.target.value;
    resetResult(); refresh();
  });
}
$('swap').addEventListener('click', () => {
  [chosen.a, chosen.b] = [chosen.b, chosen.a];
  for (const side of ['a', 'b']) { $(`search-${side}`).value = ''; renderOptions(side); }
  resetResult(); refresh();
});
$('retry').addEventListener('click', load);
$('pair-form').addEventListener('submit', async event => {
  event.preventDefault();
  if ($('predict').disabled) return;
  resetResult();
  const requestRevision = revision;
  pending = true; refresh();
  $('predict').textContent = 'Assessing ingredients…';
  $('pair-form').setAttribute('aria-busy', 'true');
  try {
    const response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({medicine_a: chosen.a, medicine_b: chosen.b})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prediction failed. Please try again.');
    if (revision !== requestRevision) return;
    $('result').dataset.severity = data.severity || 'incomplete';
    $('result-heading').textContent = data.status === 'complete' ? names[data.severity] : data.status === 'partial' ? 'Partial assessment' : 'No assessable pairs';
    $('result-pair').textContent = data.medicines.map(m => `${m.name} (${m.ingredient})`).join(' + ');
    $('result-description').textContent = `${data.assessed_pairs} of ${data.total_pairs} ingredient pairs assessed. ${data.status === 'complete' ? 'Highest predicted severity across ingredient pairs: ' + names[data.severity] + '.' : data.highest_assessed_severity ? 'Highest among assessed pairs: ' + names[data.highest_assessed_severity] + '. This is not an overall product severity.' : 'Ingredient identity or shared-ingredient exposure could not be assessed by this interaction model.'}`;
    renderIngredientPairs(data);
    $('score-note').textContent = data.aggregation;
    $('score-bars').replaceChildren();
    for (const [label, value] of Object.entries(data.scores)) {
      const row = document.createElement('div');
      row.className = `score-row${label === data.severity ? ' winner' : ''}`;
      const heading = document.createElement('div'); heading.className = 'score-label';
      const name = document.createElement('span'); name.textContent = names[label];
      const number = document.createElement('span'); number.textContent = `${(value * 100).toFixed(1)}%`;
      heading.append(name, number);
      const meter = document.createElement('meter'); meter.min = 0; meter.max = 1; meter.value = value; meter.setAttribute('aria-label', `${names[label]} class score`);
      row.append(heading, meter); $('score-bars').append(row);
    }
    $('result').hidden = false;
  } catch (error) {
    if (revision !== requestRevision) return;
    $('request-error').textContent = error.message;
    $('request-error').hidden = false;
  } finally {
    pending = false;
    $('pair-form').removeAttribute('aria-busy');
    $('predict').textContent = 'Assess medicines ↗';
    refresh();
  }
});
load();

function svgElement(tag, attrs = {}) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  return element;
}
function setZoom(value) {
  graphZoom = Math.max(.6, Math.min(2, value));
  const width = 1000 / graphZoom, height = graphHeight / graphZoom;
  $('network').setAttribute('viewBox', `${500 - width / 2} ${graphHeight / 2 - height / 2} ${width} ${height}`);
}
function drawGraph(data) {
  const svg = $('network'); svg.replaceChildren();
  const positions = new Map();
  const products = data.nodes.filter(n => n.kind === 'product');
  const focus = data.nodes.filter(n => n.kind !== 'product' && n.selected);
  const neighbors = data.nodes.filter(n => !n.selected);
  products.forEach((n, i) => positions.set(n.id, {x: products.length === 1 ? 500 : 260 + i * 480, y: 70}));
  const columns = Math.min(4, focus.length), rows = Math.ceil(focus.length / 4);
  focus.forEach((n, i) => positions.set(n.id, {x: 1000 * ((i % columns) + 1) / (columns + 1), y: 210 + Math.floor(i / 4) * 100}));
  const neighborStart = 250 + rows * 100;
  neighbors.forEach((n, i) => positions.set(n.id, {x: 95 + (i % 5) * 200, y: neighborStart + Math.floor(i / 5) * 110}));
  graphHeight = Math.max(520, neighborStart + Math.ceil(neighbors.length / 5) * 110); setZoom(1);
  for (const edge of data.edges) {
    const from = positions.get(edge.source), to = positions.get(edge.target);
    const line = svgElement('line', {x1: from.x, y1: from.y, x2: to.x, y2: to.y, class: `edge ${edge.kind}`});
    const title = svgElement('title');
    title.textContent = {mapping: 'Registry product to ingredient', training: 'Graded training edge', query: 'Selected pair to predict (not an observed edge)'}[edge.kind];
    line.append(title); svg.append(line);
  }
  for (const node of data.nodes) {
    const pos = positions.get(node.id);
    const group = svgElement('g', {transform: `translate(${pos.x},${pos.y})`, class: `graph-node ${node.kind}${node.selected ? ' selected' : ''}`, tabindex: '0', role: 'button', 'aria-label': `${node.label}: ${node.detail}`});
    const shape = node.kind === 'product' ? svgElement('rect', {x: -85, y: -23, width: 170, height: 46, rx: 10}) : svgElement('circle', {r: node.selected ? 27 : 18});
    const title = svgElement('title'); title.textContent = `${node.label} · ${node.detail}`;
    const text = svgElement('text', {y: node.kind === 'product' ? 5 : 46, 'text-anchor': 'middle'});
    text.textContent = node.label.length > 24 ? node.label.slice(0, 22) + '…' : node.label;
    group.append(shape, title, text);
    const inspect = () => { $('graph-detail').textContent = `${node.label} · ${node.id} · ${node.detail || 'Registry product'}`; };
    group.addEventListener('click', inspect);
    group.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); inspect();} });
    svg.append(group);
  }
  $('graph-status').textContent = `Showing ${data.shown_neighbors} of ${data.total_neighbors} training neighbors. Shared neighbors appear first.`;
  $('graph-detail').textContent = 'Click a node to inspect it. ' + data.note;
}
async function updateGraph() {
  const current = ++graphRevision;
  if (!chosen.a && !chosen.b) {
    $('network').replaceChildren();
    $('graph-status').textContent = 'Select a medicine to explore its ingredient and training neighbors.';
    $('graph-detail').textContent = 'The graph uses the frozen model’s training edges, with at most ten neighboring ingredients.';
    return;
  }
  $('graph-status').textContent = 'Loading training graph…';
  try {
    const response = await fetch('/api/graph', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({medicine_a: chosen.a, medicine_b: chosen.b})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not load graph');
    if (current === graphRevision) drawGraph(data);
  } catch (error) {
    if (current === graphRevision) { $('network').replaceChildren(); $('graph-status').textContent = error.message; }
  }
}
$('zoom-in').addEventListener('click', () => setZoom(graphZoom * 1.2));
$('zoom-out').addEventListener('click', () => setZoom(graphZoom / 1.2));
$('zoom-reset').addEventListener('click', () => setZoom(1));

function renderIngredientPairs(data) {
  const container = $('ingredient-pairs'); container.replaceChildren();
  const heading = document.createElement('h3'); heading.textContent = 'Ingredient-by-ingredient assessment'; container.append(heading);
  const list = document.createElement('ul');
  for (const pair of [...data.ingredient_pairs, ...data.unassessed_pairs, ...data.shared_ingredients]) {
    const item = document.createElement('li');
    const title = document.createElement('strong'); title.textContent = `${pair.ingredient_a} + ${pair.ingredient_b}`;
    const outcome = document.createElement('span'); outcome.textContent = pair.severity ? names[pair.severity] : pair.reason;
    item.append(title, outcome); list.append(item);
  }
  container.append(list);
  for (const warning of data.warnings) { const p = document.createElement('p'); p.className = 'assessment-warning'; p.textContent = warning; container.append(p); }
}
