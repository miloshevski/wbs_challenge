import {medicineSearchIndex, matchesSearch, zoomViewport} from './ui-utils.mjs';
import {EmbeddingViewer} from './embedding-viewer.mjs';
const embeddingViewer = new EmbeddingViewer();
const $ = id => document.getElementById(id);
const names = {none_documented: 'None documented', minor: 'Minor', moderate: 'Moderate', major: 'Major'};
let graphRevision = 0, graphHeight = 520;
let graphFocus = null, graphHistory = [], inspectedNode = null;
let graphView = {x: 0, y: 0, width: 1000, height: 520};
let medicines = [], byId = new Map(), chosen = {a: '', b: ''}, pending = false, revision = 0;
function resetResult(resetGraph = true) {
  revision++;
  $('result').hidden = true;
  $('request-error').hidden = true;
  $('source-panel').hidden = true;
  $('coverage-panel').hidden = true;
  if (resetGraph) { graphHistory = []; graphFocus = null; updateGraph(); }
}
function refresh() {
  const left = byId.get(chosen.a), right = byId.get(chosen.b);
  embeddingViewer.updateSelection([left, right]);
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
  const query = $(`search-${side}`).value;
  const matches = medicines.filter(m => matchesSearch(m.searchIndex, query));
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
    medicines = data.medicines.map(m => ({...m, searchIndex: medicineSearchIndex(m)}));
    byId = new Map(medicines.map(m => [m.brand_id, m]));
    $('model-status').textContent = data.model.ensemble_size === 1 ? 'GraphSAGE · Ready' : `${data.model.ensemble_size}-model ensemble · Ready`;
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
  resetResult(false);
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
    renderEvidence(data);
    renderCoverage(data);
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

function svgElement(tag, attrs = {}) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  return element;
}
function applyView() {
  $('network').setAttribute('viewBox', `${graphView.x} ${graphView.y} ${graphView.width} ${graphView.height}`);
}
function fitGraph() {
  graphView = {x: -30, y: 0, width: 1060, height: graphHeight}; applyView();
}
function changeZoom(factor, anchor) {
  graphView = zoomViewport(graphView, factor, anchor); applyView();
}
function setZoom() { fitGraph(); }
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
    line.dataset.source = edge.source; line.dataset.target = edge.target;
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
    const inspect = () => {
      inspectedNode = node;
      $('graph-detail').textContent = `${node.label} · ${node.id} · ${node.detail || 'Registry product'}`;
      $('explore-node').disabled = node.kind !== 'drug';
      for (const other of svg.querySelectorAll('.graph-node')) other.classList.toggle('inspected', other === group);
      for (const line of svg.querySelectorAll('.edge')) {
        line.classList.toggle('highlight', line.dataset.source === node.id || line.dataset.target === node.id);
      }
    };
    group.addEventListener('click', inspect);
    group.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); inspect();} });
    svg.append(group);
  }
  $('graph-status').textContent = `Showing ${data.shown_neighbors} of ${data.total_neighbors} training neighbors. Shared neighbors appear first.`;
  $('graph-detail').textContent = 'Select a node to inspect its links or explore its neighbors. ' + data.note;
  inspectedNode = null; $('explore-node').disabled = true;
  $('graph-back').disabled = graphHistory.length === 0;
  const locationNode = data.nodes.find(n => n.id === graphFocus);
  $('graph-location').textContent = locationNode ? `Exploring: ${locationNode.label}` : 'Selected medicines';
}
async function updateGraph() {
  const current = ++graphRevision;
  if (!chosen.a && !chosen.b) {
    $('network').replaceChildren();
    inspectedNode = null; $('explore-node').disabled = true;
    $('graph-back').disabled = true; $('graph-location').textContent = 'Selected medicines';
    $('graph-status').textContent = 'Select a medicine to explore its ingredient and training neighbors.';
    $('graph-detail').textContent = 'The graph uses the frozen model’s training edges, with at most ten neighboring ingredients.';
    return;
  }
  $('graph-status').textContent = 'Loading training graph…';
  $('explore-node').disabled = true;
  try {
    const response = await fetch('/api/graph', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({medicine_a: chosen.a, medicine_b: chosen.b, focus_id: graphFocus, limit: Number($('neighbor-limit').value)})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not load graph');
    if (current === graphRevision) drawGraph(data);
  } catch (error) {
    if (current === graphRevision) { $('network').replaceChildren(); $('graph-status').textContent = error.message; }
  }
}
$('zoom-in').addEventListener('click', () => changeZoom(1.3));
$('zoom-out').addEventListener('click', () => changeZoom(1 / 1.3));
$('zoom-reset').addEventListener('click', fitGraph);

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

const evidenceLabels = {graded:'Source-reported grade', ungraded:'Source record: Unknown grade',
  no_record:'No record in local download', withheld:'Withheld benchmark pair', not_configured:'Evidence not loaded',
  unresolved:'Unresolved ingredient identity', shared_ingredient:'Shared ingredient; duplicate dose not assessed'};
function renderEvidence(data) {
  const container = $('source-records'); container.replaceChildren();
  for (const pair of data.source_evidence) {
    const row = document.createElement('article'); row.className = 'evidence-row';
    const title = document.createElement('h3'); title.textContent = `${pair.ingredient_a} + ${pair.ingredient_b}`;
    const evidence = pair.evidence;
    const status = document.createElement('p'); status.className = 'source-status';
    status.textContent = `${evidenceLabels[evidence.status]}${evidence.severity ? ': ' + names[evidence.severity] : ''}`;
    const note = document.createElement('p'); note.textContent = evidence.note;
    row.append(title, status, note);
    if (evidence.url) {
      const link = document.createElement('a'); link.href = evidence.url; link.target = '_blank'; link.rel = 'noopener noreferrer'; link.textContent = `${evidence.source} · download source`;
      const provenance = document.createElement('small');
      provenance.textContent = `Files: ${evidence.source_files.join(', ') || 'unspecified'} · ${evidence.source_record_count || '?'} record(s) · snapshot ${evidence.snapshot}`;
      row.append(link, provenance);
    }
    container.append(row);
  }
  $('source-panel').hidden = false;
}
function renderCoverage(data) {
  const container = $('coverage-content'); container.replaceChildren();
  const summary = document.createElement('p');
  summary.textContent = `${data.coverage.predicted_pairs} of ${data.coverage.total_pairs} cross-product ingredient pairs predicted. ${data.coverage.unmapped_pairs} unresolved pair(s); ${data.coverage.shared_pairs} shared-ingredient pair(s).`;
  container.append(summary);
  for (const medicine of data.medicines) {
    const heading = document.createElement('h3'); heading.textContent = `${medicine.name}: ${medicine.coverage}`; container.append(heading);
    const list = document.createElement('ul');
    for (const component of medicine.components) {
      const li = document.createElement('li');
      li.textContent = `${component.ingredient} — ${component.supported ? component.drug_id : 'unresolved'} · ${component.mapping_basis.replaceAll('_', ' ')} · route: ${component.route || 'unknown'}`;
      list.append(li);
    }
    container.append(list);
  }
  for (const [status, count] of Object.entries(data.coverage.source_statuses)) {
    const p = document.createElement('p'); p.textContent = `${evidenceLabels[status]}: ${count}`; container.append(p);
  }
  const note = document.createElement('p'); note.textContent = 'Ingredient mapping coverage, source-record coverage and model predictions are separate. Missing evidence never establishes safety.'; container.append(note);
  $('coverage-panel').hidden = false;
}


$('explore-node').addEventListener('click', () => {
  if (!inspectedNode || inspectedNode.kind !== 'drug') return;
  graphHistory.push(graphFocus); graphFocus = inspectedNode.id; updateGraph();
});
$('graph-back').addEventListener('click', () => {
  if (!graphHistory.length) return;
  graphFocus = graphHistory.pop(); updateGraph();
});
$('graph-home').addEventListener('click', () => { graphHistory = []; graphFocus = null; updateGraph(); });
$('neighbor-limit').addEventListener('change', updateGraph);
const network = $('network');
let pan = null;
function svgPoint(event) {
  const point = network.createSVGPoint(); point.x = event.clientX; point.y = event.clientY;
  return point.matrixTransform(network.getScreenCTM().inverse());
}
network.addEventListener('wheel', event => {
  event.preventDefault(); changeZoom(event.deltaY < 0 ? 1.15 : 1 / 1.15, svgPoint(event));
}, {passive: false});
network.addEventListener('pointerdown', event => {
  if (event.target.closest('.graph-node')) return;
  if (event.button !== 0) return;
  pan = {point: svgPoint(event)}; network.setPointerCapture(event.pointerId);
});
network.addEventListener('pointermove', event => {
  if (!pan) return;
  const current = svgPoint(event);
  graphView.x += pan.point.x - current.x; graphView.y += pan.point.y - current.y; applyView();
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) network.addEventListener(name, () => { pan = null; });
network.addEventListener('keydown', event => {
  if (event.target !== network) return;
  const directions = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1]};
  if (directions[event.key]) {
    event.preventDefault(); const [x,y] = directions[event.key]; graphView.x += x * graphView.width * .1; graphView.y += y * graphView.height * .1; applyView();
  } else if (['+','=', '-', '0'].includes(event.key)) {
    event.preventDefault(); if (event.key === '0') fitGraph(); else changeZoom(event.key === '-' ? 1 / 1.3 : 1.3);
  }
});
load();
