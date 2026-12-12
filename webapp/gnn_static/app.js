'use strict';
const $ = id => document.getElementById(id);
const names = {none_documented: 'None documented', minor: 'Minor', moderate: 'Moderate', major: 'Major'};
const descriptions = {
  none_documented: 'The model predicts the class used for pairs without a record in the reference source. This does not establish safety.',
  minor: 'The model predicts that the reference source would report a minor interaction.',
  moderate: 'The model predicts that the reference source would report a moderate interaction.',
  major: 'The model predicts that the reference source would report a major interaction.'
};
let medicines = [], byId = new Map(), chosen = {a: '', b: ''}, pending = false, revision = 0;
function resetResult() {
  revision++;
  $('result').hidden = true;
  $('request-error').hidden = true;
}
function refresh() {
  const left = byId.get(chosen.a), right = byId.get(chosen.b);
  const same = left && right && left.drug_id === right.drug_id;
  $('predict').disabled = pending || !left || !right || same;
  $('swap').disabled = pending || !left || !right;
  $('selection-note').textContent = same ? 'These products contain the same active ingredient. Choose a different ingredient.' : 'Select two medicines with different active ingredients.';
  for (const side of ['a', 'b']) {
    const item = byId.get(chosen[side]), detail = $(`detail-${side}`);
    detail.replaceChildren();
    if (!item) { detail.textContent = 'Select a medicine to see its active ingredient.'; continue; }
    const strong = document.createElement('strong');
    strong.textContent = item.ingredient;
    const small = document.createElement('small');
    small.textContent = `${item.cyrillic || item.name} · ${item.atc_codes.replaceAll('|', ', ') || 'ATC unavailable'} · ${item.brand_id}`;
    detail.append(strong, small);
  }
}
function renderOptions(side) {
  const query = $(`search-${side}`).value.trim().toLocaleLowerCase();
  const matches = medicines.filter(m => `${m.name} ${m.cyrillic} ${m.ingredient} ${m.atc_codes} ${m.brand_id}`.toLocaleLowerCase().includes(query));
  const visible = matches.slice(0, 100);
  const selected = byId.get(chosen[side]);
  if (selected && !visible.includes(selected)) visible.unshift(selected);
  const select = $(`medicine-${side}`);
  select.replaceChildren(new Option(matches.length ? '— Select a medicine —' : 'No medicines match your search', ''));
  for (const item of visible) select.add(new Option(`${item.name} · ${item.ingredient} · ${item.brand_id}`, item.brand_id));
  select.value = chosen[side];
  $(`count-${side}`).textContent = matches.length > 100 ? `First 100 of ${matches.length}` : `${matches.length} found`;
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
    $('catalog-count').textContent = `${medicines.length.toLocaleString()} eligible registry products`;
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
  $('predict').textContent = 'Predicting…';
  $('pair-form').setAttribute('aria-busy', 'true');
  try {
    const response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({medicine_a: chosen.a, medicine_b: chosen.b})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prediction failed. Please try again.');
    if (revision !== requestRevision) return;
    $('result').dataset.severity = data.severity;
    $('result-heading').textContent = names[data.severity];
    $('result-pair').textContent = data.medicines.map(m => `${m.name} (${m.ingredient})`).join(' + ');
    $('result-description').textContent = descriptions[data.severity];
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
    $('predict').textContent = 'Predict severity ↗';
    refresh();
  }
});
load();
