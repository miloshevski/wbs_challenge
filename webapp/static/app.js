/* Medication KG Explorer UI. All data comes from the local read-only backend. */
(function () {
  'use strict';

  // ----- helpers ---------------------------------------------------------------
  class Raw { constructor(value) { this.value = value; } }
  const raw = (value) => new Raw(value);
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  function html(strings, ...values) {
    let out = strings[0];
    values.forEach((value, i) => {
      if (value instanceof Raw) out += value.value;
      else if (Array.isArray(value)) out += value.map((v) => (v instanceof Raw ? v.value : esc(v))).join('');
      else if (value === null || value === undefined || value === false) out += '';
      else out += esc(value);
      out += strings[i + 1];
    });
    return raw(out);
  }
  const $ = (sel, root = document) => root.querySelector(sel);
  const debounce = (fn, ms) => { let t; return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); }; };

  async function api(path, options) {
    const response = await fetch(path, options);
    const payload = await response.json().catch(() => ({ error: `HTTP ${response.status}` }));
    if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
    return payload;
  }

  const SEVERITIES = ['Major', 'Moderate', 'Minor', 'Unknown'];
  const TYPE_LABEL = {
    PharmaceuticalProduct: 'Registry product', RegistryIngredient: 'Registry ingredient',
    RegistryIngredientDescription: 'Unparsed ingredient description', DDInterDrug: 'DDInter drug',
    DrugInteraction: 'Source-reported interaction', ClinicalStudy: 'Clinical study', DataSource: 'Data source',
  };
  const STATUS_LABEL = {
    source_reported: 'Source-reported interaction',
    no_record_in_downloaded_sources: 'No record found — unknown, not “safe”',
    no_record_coverage_incomplete: 'No record for mapped part — coverage incomplete',
    not_assessable: 'Not assessable — no mapped ingredients',
  };
  const sevBadge = (sev) => html`<span class="badge sev-${sev}" title="Severity as labelled by the DDInter source files">${sev} <small>(source)</small></span>`;
  const covBadge = (cov) => html`<span class="badge cov-${cov}" title="Parsed-ingredient mapping coverage">${cov} mapping</span>`;
  const pendingBadge = (text = 'pending review') => html`<span class="badge pending" title="Candidate link only; not reviewed, does not confirm or refute">${text}</span>`;
  const productName = (p) => `${p.latin_name || p.cyrillic_name || p.product_id}${p.strength ? ' ' + p.strength : ''}`;

  // ----- state -----------------------------------------------------------------
  const state = { current: [], proposed: null, lastCheck: null, anchors: new Set(), checkGraph: null, details: null };

  // ----- graph -----------------------------------------------------------------
  const graphStatus = $('#graph-status');
  const graph = new window.KGGraph($('#graph'), {
    onSelect: (node) => { updateGraphButtons(); showNode(node); },
    onExpand: (node) => expandNode(node.id),
    onStats: ({ nodes, edges, visible }) => {
      $('#graph-empty').hidden = nodes > 0;
      graphStatus.dataset.stats = nodes ? `${visible}/${nodes} nodes visible · ${edges} edges` : '';
      renderGraphStatus();
    },
  });
  let statusMessage = '';
  function renderGraphStatus() {
    graphStatus.textContent = [graphStatus.dataset.stats, statusMessage].filter(Boolean).join(' — ');
  }
  function setGraphMessage(message) { statusMessage = message; renderGraphStatus(); }

  function buildFilters() {
    const typeBox = $('#type-filters');
    typeBox.innerHTML = Object.entries(window.KGGraph.STYLE).map(([type, style]) => html`
      <label class="check"><input type="checkbox" data-type="${type}" ${raw(type === 'DataSource' ? '' : 'checked')}>
        <span class="swatch" style="background:${raw(style.color)}"></span>${TYPE_LABEL[type]}</label>`.value).join('');
    $('#severity-filters').innerHTML = SEVERITIES.map((sev) => html`
      <label class="check"><input type="checkbox" data-severity="${sev}" checked>
        <span class="swatch" style="background:${raw(window.KGGraph.SEVERITY_COLOR[sev])}"></span>${sev}</label>`.value).join('');
    document.querySelectorAll('#type-filters input, #severity-filters input').forEach((input) => input.addEventListener('change', applyFilters));
    applyFilters();
  }
  function activeSeverities() { return [...document.querySelectorAll('#severity-filters input:checked')].map((i) => i.dataset.severity); }
  function applyFilters() {
    const types = new Set([...document.querySelectorAll('#type-filters input:checked')].map((i) => i.dataset.type));
    const sevs = new Set(activeSeverities());
    graph.setFilter((node) => types.has(node.type) && (node.type !== 'DrugInteraction' || sevs.has(node.severity)));
  }

  function updateGraphButtons() {
    const selected = graph.selected;
    $('#expand-btn').disabled = !selected;
    $('#collapse-btn').disabled = !selected || ![...graph.nodes.values()].some((n) => n.addedBy === selected && !n.anchor);
  }

  async function expandNode(id, { more = false } = {}) {
    const node = graph.nodes.get(id);
    const params = new URLSearchParams();
    const limit = Number($('#expand-limit').value) * (more ? 4 : 1);
    params.set('limit', String(Math.min(limit, 300)));
    const sevs = activeSeverities();
    if (sevs.length && sevs.length < SEVERITIES.length) params.set('severities', sevs.join(','));
    if ($('#include-sources').checked) params.set('include_sources', '1');
    if ($('#skip-mentions').checked) {
      params.set('edge_types', ['CONTAINS_INGREDIENT', 'HAS_INGREDIENT_DESCRIPTION', 'MAPS_TO_DDINTER_DRUG', 'INVOLVES_DRUG',
        'CANDIDATE_EVIDENCE_FOR', 'FROM_SOURCE'].join(','));
    }
    setGraphMessage('Loading neighbourhood…');
    try {
      const hood = await api(`/api/neighborhood/${encodeURIComponent(id)}?${params}`);
      if (!node) graph.merge({ nodes: hood.nodes.filter((n) => n.id === id), edges: [] }, null, new Set([id]));
      const added = graph.merge(hood, id);
      const parts = Object.entries(hood.relations).map(([rel, c]) => `${rel.replaceAll('_', ' ').toLowerCase()} ${c.shown}/${c.total}`);
      setGraphMessage(`Expanded ${graph.nodes.get(id)?.data.label || id}: +${added.length} nodes (${parts.join(', ') || 'no further neighbours'})`);
      graph.select(id, true);
      updateGraphButtons();
      if (state.details && state.details.graphId === id) renderRelations(hood);
      return hood;
    } catch (error) {
      setGraphMessage(`Could not expand: ${error.message}`);
      return null;
    }
  }

  async function showInGraph(graphId) {
    if (!graph.nodes.has(graphId)) await expandNode(graphId);
    graph.select(graphId, true);
    graph.focus(graphId);
    updateGraphButtons();
  }

  $('#zoom-in').addEventListener('click', () => graph.zoomBy(1.25));
  $('#zoom-out').addEventListener('click', () => graph.zoomBy(0.8));
  $('#zoom-fit').addEventListener('click', () => graph.fit());
  $('#expand-btn').addEventListener('click', () => graph.selected && expandNode(graph.selected));
  $('#collapse-btn').addEventListener('click', () => {
    if (!graph.selected) return;
    const n = graph.collapse(graph.selected);
    setGraphMessage(`Collapsed ${n} node(s).`);
    updateGraphButtons();
  });
  $('#reset-graph').addEventListener('click', () => {
    if (state.checkGraph) { graph.setData(state.checkGraph, state.anchors); setGraphMessage('Showing the check subgraph.'); }
    else { graph.clear(); graph.applyFilter(); setGraphMessage(''); }
    updateGraphButtons();
  });

  // ----- comboboxes --------------------------------------------------------------
  function setupCombo(role) {
    const input = $(`#${role}-search`);
    const list = $(`#${role}-list`);
    let items = [], active = -1;
    const close = () => { list.hidden = true; input.setAttribute('aria-expanded', 'false'); active = -1; };
    const highlight = () => {
      [...list.querySelectorAll('li[data-index]')].forEach((li) => li.setAttribute('aria-selected', String(Number(li.dataset.index) === active)));
      const current = list.querySelector(`li[data-index="${active}"]`);
      if (current) { current.scrollIntoView({ block: 'nearest' }); input.setAttribute('aria-activedescendant', current.id); }
    };
    const choose = (index) => {
      const product = items[index];
      if (!product) return;
      if (role === 'current') addCurrent(product); else setProposed(product);
      input.value = ''; close();
    };
    const search = debounce(async () => {
      const q = input.value.trim();
      if (q.length < 2) { close(); return; }
      try {
        const result = await api(`/api/search?q=${encodeURIComponent(q)}&limit=25`);
        if (input.value.trim() !== q) return;
        const chosen = new Set([...state.current.map((p) => p.product_id), state.proposed?.product_id]);
        items = result.products.filter((p) => !chosen.has(p.product_id));
        active = items.length ? 0 : -1;
        list.innerHTML = items.length ? items.map((p, i) => html`
          <li id="${role}-opt-${i}" role="option" data-index="${i}">
            <span class="s-name">${productName(p)} ${covBadge(p.mapping_coverage)}</span>
            <span class="s-meta">${p.generic_name_multiple || '—'} · ${p.pharmacy_form || ''} · ATC ${p.code || '—'} · ${p.product_id}</span>
          </li>`.value).join('') + (result.total_matches > items.length
          ? html`<li class="s-more" aria-disabled="true">${result.total_matches} matches — refine the search to see more</li>`.value : '')
          : html`<li class="s-more" aria-disabled="true">No registry products match “${q}”.</li>`.value;
        list.hidden = false; input.setAttribute('aria-expanded', 'true');
        highlight();
      } catch (error) {
        list.innerHTML = html`<li class="s-more">Search failed: ${error.message}</li>`.value; list.hidden = false;
      }
    }, 180);
    input.addEventListener('input', search);
    input.addEventListener('focus', () => { if (input.value.trim().length >= 2) search(); });
    input.addEventListener('keydown', (event) => {
      if (list.hidden) return;
      if (event.key === 'ArrowDown') { event.preventDefault(); active = Math.min(items.length - 1, active + 1); highlight(); }
      else if (event.key === 'ArrowUp') { event.preventDefault(); active = Math.max(0, active - 1); highlight(); }
      else if (event.key === 'Enter') { event.preventDefault(); choose(active); }
      else if (event.key === 'Escape') { close(); }
    });
    list.addEventListener('mousedown', (event) => {
      const li = event.target.closest('li[data-index]');
      if (li) { event.preventDefault(); choose(Number(li.dataset.index)); }
    });
    input.addEventListener('blur', () => setTimeout(close, 120));
  }

  function chipHtml(product, role) {
    return html`<li class="chip"><button type="button" class="link" data-product="${product.product_id}" title="${productName(product)} — ${product.product_id}">${productName(product)}</button>
      <button type="button" class="x" data-remove="${product.product_id}" data-role="${role}" aria-label="Remove ${productName(product)}">×</button></li>`.value;
  }
  function renderChips() {
    $('#current-chips').innerHTML = state.current.map((p) => chipHtml(p, 'current')).join('');
    $('#proposed-chips').innerHTML = state.proposed ? chipHtml(state.proposed, 'proposed') : '';
    const ready = state.current.length > 0 && state.proposed;
    $('#check-btn').disabled = !ready;
    $('#check-hint').textContent = ready
      ? `Checks ${state.proposed.latin_name} against ${state.current.length} current medication(s) and lists interactions already among the current ones.`
      : 'Select at least one current medication and one proposed medication.';
    writeHash();
  }
  function addCurrent(product) {
    if (state.proposed?.product_id === product.product_id || state.current.some((p) => p.product_id === product.product_id)) return;
    if (state.current.length >= 25) { alert('At most 25 current medications.'); return; }
    state.current.push(product); renderChips();
  }
  function setProposed(product) {
    state.current = state.current.filter((p) => p.product_id !== product.product_id);
    state.proposed = product; renderChips();
  }
  document.addEventListener('click', (event) => {
    const remove = event.target.closest('[data-remove]');
    if (remove) {
      const id = remove.dataset.remove;
      if (remove.dataset.role === 'current') state.current = state.current.filter((p) => p.product_id !== id);
      else state.proposed = null;
      renderChips(); return;
    }
    const open = event.target.closest('[data-open]');
    if (open) { event.preventDefault(); openEntity(open.dataset.open, open.dataset.key); return; }
    const product = event.target.closest('[data-product]');
    if (product) { openEntity('product', product.dataset.product); }
  });

  // URL hash keeps a check shareable/bookmarkable: #proposed=MKROW…&current=MKROW…,MKROW…
  let hashReady = false;
  function writeHash() {
    if (!hashReady) return;
    const params = new URLSearchParams();
    if (state.proposed) params.set('proposed', state.proposed.product_id);
    if (state.current.length) params.set('current', state.current.map((p) => p.product_id).join(','));
    const hash = params.toString();
    history.replaceState(null, '', hash ? `#${hash}` : location.pathname);
  }
  async function loadSelection(proposed, current, run) {
    const fetchProduct = async (id) => (await api(`/api/product/${encodeURIComponent(id)}`)).product;
    try {
      state.proposed = proposed ? await fetchProduct(proposed) : null;
      state.current = [];
      for (const id of current) if (id !== proposed) state.current.push(await fetchProduct(id));
      renderChips();
      if (run && state.proposed && state.current.length) runCheck();
    } catch (error) {
      $('#results').innerHTML = html`<p class="error">Could not restore selection: ${error.message}</p>`.value;
    }
  }

  $('#check-btn').addEventListener('click', () => runCheck());
  $('#clear-btn').addEventListener('click', () => {
    state.current = []; state.proposed = null; state.lastCheck = null; state.checkGraph = null; state.anchors = new Set();
    renderChips(); $('#results').innerHTML = ''; graph.clear(); graph.applyFilter(); setGraphMessage('');
    $('#details').innerHTML = '<p class="muted">Select a node in the graph or an item in the results.</p>';
  });
  $('#example-btn').addEventListener('click', () => loadSelection('MKROW000172', ['MKROW000517'], true));

  // ----- check -------------------------------------------------------------------
  async function runCheck() {
    if (!state.proposed || !state.current.length) return;
    const results = $('#results');
    results.innerHTML = '<p class="loading">Checking downloaded sources…</p>';
    $('#check-btn').disabled = true;
    try {
      const result = await api('/api/check', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ proposed: state.proposed.product_id, current: state.current.map((p) => p.product_id) }),
      });
      state.lastCheck = result;
      results.innerHTML = renderResults(result).value;
      state.anchors = new Set(Object.keys(result.products).map((id) => 'product:' + id));
      state.checkGraph = result.graph;
      if (result.graph) {
        graph.setData(result.graph, state.anchors);
        setGraphMessage('Check subgraph: selected products, their ingredients, mapped DDInter drugs, reported interactions and candidate studies.');
      }
      openEntity('product', result.proposed);
    } catch (error) {
      results.innerHTML = html`<p class="error">Check failed: ${error.message}</p>`.value;
    } finally {
      $('#check-btn').disabled = false;
    }
  }

  function renderResults(result) {
    const products = result.products;
    const nameOf = (id) => productName(products[id].product);
    const s = result.summary;
    const sevStats = Object.entries(s.source_reported_records_by_severity);
    const summary = html`
      <div class="summary">
        <h3>${nameOf(result.proposed)} vs ${s.proposed_pairs_checked} current medication(s)</h3>
        <div class="stats">
          ${sevStats.length ? sevStats.map(([sev, n]) => html`<span class="badge sev-${sev}">${n} ${sev} (source)</span>`)
            : html`<span class="badge neutral">No source-reported records found</span>`}
          ${s.pending_study_candidates ? pendingBadge(`${s.pending_study_candidates} candidate stud${s.pending_study_candidates === 1 ? 'y' : 'ies'} · pending review`) : ''}
          ${s.products_with_coverage_gaps.length ? html`<span class="badge cov-Partial">${s.products_with_coverage_gaps.length} product(s) with mapping gaps</span>` : ''}
        </div>
        <p class="interpretation">${result.interpretation}</p>
      </div>`;
    const pairs = result.proposed_pairs.map((pair) => renderPair(pair, products));
    const currentPairs = result.current_pairs.length ? html`
      <details class="more">
        <summary>Already among current medications (${result.current_pairs.length} pair(s) with records or shared ingredients)</summary>
        <div class="records" style="margin-top:8px">${result.current_pairs.map((pair) => renderPair(pair, products))}</div>
      </details>` : '';
    const mappings = html`
      <details class="more">
        <summary>Ingredient mappings for all selected products</summary>
        ${Object.values(products).map((info) => html`<div style="margin-top:10px">
          <strong><button type="button" class="linklike" data-open="product" data-key="${info.product.product_id}">${productName(info.product)}</button></strong>
          ${covBadge(info.product.mapping_coverage)}${componentTable(info.components)}</div>`)}
      </details>`;
    return html`${summary}${pairs}${currentPairs}${mappings}`;
  }

  function renderPair(pair, products) {
    const a = products[pair.product_a_id], b = products[pair.product_b_id];
    const gaps = [a, b].filter((info) => info.coverage_gaps.length || info.coverage_notes.length);
    return html`
      <article class="pair status-${pair.status}">
        <header>
          <div class="pair-title">
            <button type="button" class="linklike" data-open="product" data-key="${a.product.product_id}">${productName(a.product)}</button>
            <span class="vs">+</span>
            <button type="button" class="linklike" data-open="product" data-key="${b.product.product_id}">${productName(b.product)}</button>
          </div>
          ${pair.highest_source_severity ? sevBadge(pair.highest_source_severity) : html`<span class="badge neutral">${STATUS_LABEL[pair.status]}</span>`}
        </header>
        <div class="pair-body">
          <p class="status-line">${pair.status_text}</p>
          ${pair.source_reported_interactions.length ? html`<div class="records">${pair.source_reported_interactions.map(renderRecord)}</div>` : ''}
          ${pair.shared_ddinter_identity_candidates.length ? html`<div class="gap-box"><strong>Shared ingredient identity:</strong>
            both products map to ${pair.shared_ddinter_identity_candidates.join(', ')} — possible duplication; review doses separately.</div>` : ''}
          ${gaps.length ? html`<div class="gap-box"><strong>Coverage gaps — these components were not checked:</strong>
            <ul>${gaps.map((info) => html`<li>${productName(info.product)} (${info.product.mapping_coverage}):
              ${info.coverage_gaps.map((g) => html`<span><em>${g.ingredient}</em> — ${g.match_status.toLowerCase()}, ${g.reason.replaceAll('_', ' ')}; </span>`)}
              ${info.coverage_notes.map((n) => html`<span>${n} </span>`)}</li>`)}</ul></div>` : ''}
        </div>
      </article>`;
  }

  function renderRecord(record) {
    const studies = record.candidate_studies || [];
    return html`
      <div class="record">
        <div class="record-head">
          ${sevBadge(record.severity)}
          <button type="button" class="linklike names" data-open="interaction" data-key="${record.interaction_id}">${record.drug_a_name} ↔ ${record.drug_b_name}</button>
        </div>
        <div class="prov">Source-reported by ${record.source} · ${record.source_record_count} source row(s) in ${String(record.source_files).split('|').join(', ')}
          · mapped to ${record.mapped_product_a_count} / ${record.mapped_product_b_count} registry products. No mechanism or management text in the bulk download.</div>
        ${studies.length ? html`<div class="studies-pending">
          <p>${pendingBadge()} ${studies.length} candidate stud${studies.length === 1 ? 'y' : 'ies'} co-mention this pair. Not reviewed: they do not confirm the interaction or its severity.</p>
          <ul>${studies.map((st) => html`<li><button type="button" class="linklike" data-open="study" data-key="${st.nct_id}">${st.nct_id}</button>
            <span class="muted">— ${st.link_basis.replaceAll('_', ' ')}</span></li>`)}</ul></div>` : ''}
      </div>`;
  }

  function componentTable(components) {
    if (!components.length) return html`<p class="muted">No parsed components.</p>`;
    return html`<div class="table-wrap"><table>
      <thead><tr><th>#</th><th>Registry ingredient</th><th>DDInter identity</th><th>Status</th></tr></thead>
      <tbody>${components.map((c) => html`<tr>
        <td>${c.component_index}</td>
        <td>${c.ingredient_label}<br><span class="muted">${c.parse_status.replaceAll('_', ' ')} · route ${c.product_route}</span></td>
        <td>${c.accepted ? html`<button type="button" class="linklike" data-open="drug" data-key="${c.ddinter_id}">${c.ddinter_name || c.ddinter_id}</button>
              <br><span class="muted">${c.ddinter_id} · source route ${c.source_route || '—'}</span>`
            : html`<span class="muted">${c.candidate_ids ? 'candidates: ' + c.candidate_ids : 'none'}</span>`}</td>
        <td>${c.accepted ? html`<span class="badge cov-Complete">${c.match_status}</span>` : html`<span class="badge cov-Unmapped">${c.match_status}</span>`}
          <br><span class="muted">${String(c.match_evidence).replaceAll('_', ' ')}</span></td></tr>`)}</tbody></table></div>`;
  }

  // ----- details panel -------------------------------------------------------------
  const details = $('#details');
  const linksList = (links) => html`<h4>Source links</h4><ul class="links">${links.map((l) => html`<li><a href="${l.url}" target="_blank" rel="noopener">${l.label}</a>${l.note ? html`<span class="muted">${l.note}</span>` : ''}</li>`)}</ul>`;
  const kv = (pairs) => html`<dl class="kv">${pairs.filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => html`<dt>${k}</dt><dd>${v}</dd>`)}</dl>`;
  const head = (type, title, badges) => html`<div class="d-head"><span class="d-type">${TYPE_LABEL[type] || type}</span><h3>${title}</h3>${badges ? html`<div class="d-badges">${badges}</div>` : ''}</div>`;
  const graphActions = (graphId, extra) => html`<div class="d-actions">
      <button type="button" class="btn small" data-graph-show="${graphId}">Show in graph</button>
      <button type="button" class="btn small" data-graph-expand="${graphId}">Expand neighbourhood</button>${extra || ''}</div>
      <div class="relations" id="relations"></div>`;

  details.addEventListener('click', async (event) => {
    const show = event.target.closest('[data-graph-show]');
    if (show) { await showInGraph(show.dataset.graphShow); return; }
    const expand = event.target.closest('[data-graph-expand]');
    if (expand) { await expandNode(expand.dataset.graphExpand); graph.focus(expand.dataset.graphExpand); return; }
    const more = event.target.closest('[data-graph-more]');
    if (more) { await expandNode(more.dataset.graphMore, { more: true }); return; }
    const asCurrent = event.target.closest('[data-as-current]');
    if (asCurrent && state.details?.product) { addCurrent(state.details.product); return; }
    const asProposed = event.target.closest('[data-as-proposed]');
    if (asProposed && state.details?.product) { setProposed(state.details.product); }
  });

  function renderRelations(hood) {
    const box = $('#relations');
    if (!box) return;
    const rows = Object.entries(hood.relations);
    box.innerHTML = rows.length ? html`<h4>Loaded neighbourhood</h4>${rows.map(([rel, c]) => html`<div class="row"><span>${rel.replaceAll('_', ' ').toLowerCase()}</span>
      <span>${c.shown} of ${c.total}${c.shown < c.total ? html` <button type="button" class="linklike" data-graph-more="${hood.center}">load more</button>` : ''}</span></div>`)}`.value
      : '<p class="muted">No neighbours with the current filters.</p>';
  }

  function showNode(node) {
    const map = { PharmaceuticalProduct: ['product', node.product_id], DDInterDrug: ['drug', node.drug_id],
      DrugInteraction: ['interaction', node.pair_id || node.id], ClinicalStudy: ['study', node.nct_id] };
    if (map[node.type]) openEntity(map[node.type][0], map[node.type][1], node.id);
    else openGeneric(node.id);
  }

  let detailsToken = 0;
  async function openEntity(kind, key, graphId) {
    const token = ++detailsToken;
    details.innerHTML = '<p class="loading">Loading…</p>';
    try {
      const data = await api(`/api/${kind}/${encodeURIComponent(key)}`);
      if (token !== detailsToken) return;
      state.details = { kind, graphId: data.graph_id || graphId, product: data.product };
      const render = { product: productDetails, drug: drugDetails, interaction: interactionDetails, study: studyDetails }[kind];
      details.innerHTML = render(data).value;
      details.scrollTop = 0;
      if (graph.nodes.has(state.details.graphId)) { graph.select(state.details.graphId, true); updateGraphButtons(); }
      if (!graph.nodes.size && kind === 'product') await showInGraph(state.details.graphId);
    } catch (error) {
      if (token === detailsToken) details.innerHTML = html`<p class="error">${error.message}</p>`.value;
    }
  }

  async function openGeneric(graphId) {
    const token = ++detailsToken;
    try {
      const data = await api(`/api/node/${encodeURIComponent(graphId)}`);
      if (token !== detailsToken) return;
      state.details = { kind: 'node', graphId };
      const n = data.node;
      const skip = new Set(['id', 'type', 'label']);
      details.innerHTML = html`${head(n.type, n.label || n.id)}
        ${n.type === 'RegistryIngredientDescription' ? html`<p class="note">Complex description kept unparsed for review. It is not asserted as a chemical ingredient and was not checked for interactions.</p>` : ''}
        ${n.type === 'RegistryIngredient' ? html`<p class="note">Registry ingredient with route context. Interaction lookup only uses accepted DDInter mappings.</p>` : ''}
        ${kv(Object.entries(n).filter(([k]) => !skip.has(k)).map(([k, v]) => [k.replaceAll('_', ' '), typeof v === 'object' ? JSON.stringify(v) : String(v)]))}
        ${kv(Object.entries(data.degree).map(([k, v]) => [k.replaceAll('_', ' ').toLowerCase(), String(v)]))}
        ${graphActions(graphId)}`.value;
    } catch (error) {
      if (token === detailsToken) details.innerHTML = html`<p class="error">${error.message}</p>`.value;
    }
  }

  function productDetails(data) {
    const p = data.product;
    return html`${head('PharmaceuticalProduct', productName(p), html`${covBadge(p.mapping_coverage)}<span class="badge neutral">route: ${p.route_context}</span>`)}
      ${p.cyrillic_name ? html`<p class="muted" style="margin:0">${p.cyrillic_name}</p>` : ''}
      ${kv([['Local ID', p.product_id], ['Ingredients (registry)', p.generic_name_multiple], ['ATC', p.code], ['Extended ATC', p.extended_atc],
        ['Form', p.pharmacy_form], ['Strength', p.strength], ['Package', p.drug_package], ['Issuance', p.mode_of_issuance],
        ['Manufacturer', p.string_agg], ['Approval holder', p.approval_carrier], ['Solution', [p.solution_number, p.solution_date].filter(Boolean).join(' · ')],
        ['Valid until', p.validity_date], ['EAN', p.ean_code], ['Mapped components', `${p.mapped_component_count} of ${p.component_count}`]])}
      <div class="d-actions">
        <button type="button" class="btn small" data-as-current>Add as current</button>
        <button type="button" class="btn small" data-as-proposed>Set as proposed</button>
      </div>
      <h4>Ingredient mapping</h4>${componentTable(data.components)}
      ${data.coverage_gaps.length || data.coverage_notes.length ? html`<div class="gap-box" style="margin-top:8px"><strong>Coverage gaps:</strong>
        <ul>${data.coverage_gaps.map((g) => html`<li>${g.ingredient}: ${g.match_status} (${g.reason.replaceAll('_', ' ')})</li>`)}
        ${data.coverage_notes.map((n) => html`<li>${n}</li>`)}</ul>Unchecked components can still interact; absence of records is not safety.</div>` : ''}
      <p class="note">Formulation, release mechanism and dose equivalence are not validated (formulation_validated = 0).</p>
      ${graphActions(data.graph_id)}
      ${linksList(data.source_links)}`;
  }

  function drugDetails(data) {
    const d = data.drug;
    const sev = Object.entries(data.local_interactions_by_severity);
    return html`${head('DDInterDrug', d.drug_name, html`<span class="badge neutral">${d.drug_id}</span><span class="badge neutral">source route: ${d.source_route}</span>`)}
      <h4>Local source-reported interactions</h4>
      <div class="d-badges">${sev.length ? sev.map(([s, n]) => html`<span class="badge sev-${s}">${n} ${s}</span>`) : html`<span class="badge neutral">none with both endpoints mapped</span>`}</div>
      <p class="muted" style="font-size:12px">${data.note}</p>
      ${kv([['Studies mentioning (lexical)', String(data.studies_mentioning)], ['Mapped registry products', String(data.mapped_product_count)]])}
      ${graphActions(data.graph_id)}
      <details class="more"><summary>Mapped registry products (${data.mapped_product_count})</summary>
        <ul class="links">${data.mapped_products.map((p) => html`<li><button type="button" class="linklike" data-open="product" data-key="${p.product_id}">${p.latin_name} ${p.strength || ''}</button>
          <span class="muted">${p.ingredient_label} · ${p.match_status} · ${p.pharmacy_form}</span></li>`)}</ul>
        ${data.mapped_product_count > data.mapped_products.length ? html`<p class="muted">Showing first ${data.mapped_products.length}.</p>` : ''}
      </details>
      ${linksList(data.source_links)}`;
  }

  function interactionDetails(data) {
    const r = data.interaction;
    return html`${head('DrugInteraction', `${r.drug_a_name} ↔ ${r.drug_b_name}`, html`${sevBadge(r.severity)}<span class="badge source">source-reported: ${r.source}</span>`)}
      ${kv([['Pair', r.pair_id], ['Source files', String(r.source_files).split('|').join(', ')], ['Source rows', r.source_record_count],
        ['Severity conflict', r.severity_conflict], ['Registry products', `${r.mapped_product_a_count} (${r.drug_a_name}) / ${r.mapped_product_b_count} (${r.drug_b_name})`],
        ['Evidence status', r.evidence_status]])}
      <div class="d-actions"><button type="button" class="btn small ghost" data-open="drug" data-key="${r.drug_a_id}">${r.drug_a_name}</button>
        <button type="button" class="btn small ghost" data-open="drug" data-key="${r.drug_b_id}">${r.drug_b_name}</button></div>
      <p class="note">${data.interpretation} The bulk download has no mechanism, management advice or per-record citation.</p>
      <h4>Candidate study evidence ${pendingBadge()}</h4>
      ${data.candidate_studies.length ? data.candidate_studies.map((e) => html`<div class="studies-pending" style="margin-bottom:8px">
          <strong><button type="button" class="linklike" data-open="study" data-key="${e.nct_id}">${e.nct_id}</button></strong> ${e.study_title || ''}
          ${kv([['Link basis', e.link_basis.replaceAll('_', ' ')], ['Shared fields', e.shared_field_paths.join(', ')],
            ['Shared arms', e.shared_arm_labels.join(', ')], ['PK outcome indices', e.study_level_pk_outcome_indices.length ? `${e.study_level_pk_outcome_indices.join(', ')} (study-level, not pair-specific)` : ''],
            ['Review', `${e.review_status} · supports interaction: ${e.supports_interaction} · supports severity: ${e.supports_source_severity}`]])}
          <a href="${e.study_url}" target="_blank" rel="noopener">Open on ClinicalTrials.gov</a></div>`)
        : html`<p class="muted">No candidate studies in the local snapshot. This says nothing about the interaction either way.</p>`}
      ${graphActions(data.graph_id)}
      ${linksList(data.source_links)}`;
  }

  function highlight(excerpt, term) {
    const text = String(excerpt || '');
    const i = text.toLowerCase().indexOf(String(term || '').toLowerCase());
    if (!term || i < 0) return html`${text}`;
    return html`${text.slice(0, i)}<mark>${text.slice(i, i + term.length)}</mark>${text.slice(i + term.length)}`;
  }

  function studyDetails(data) {
    const s = data.study, r = data.record || {};
    return html`${head('ClinicalStudy', `${s.nct_id}: ${r.brief_title || s.study_title}`, html`${pendingBadge()}<span class="badge neutral">${s.screening_tier.replaceAll('_', ' ')}</span>
        ${r.has_results ? html`<span class="badge neutral">results posted</span>` : ''}`)}
      <p class="note">${data.interpretation}</p>
      ${kv([['Status', r.overall_status], ['Phase', (r.phases || []).join(', ')], ['Type', r.study_type], ['Conditions', (r.conditions || []).join('; ')]])}
      ${r.brief_summary ? html`<details class="more"><summary>Brief summary</summary><p style="white-space:pre-wrap">${r.brief_summary}</p></details>` : ''}
      ${r.arm_groups && r.arm_groups.length ? html`<details class="more"><summary>Arms (${r.arm_groups.length}) and interventions (${r.interventions.length})</summary>
        <ul class="links">${r.arm_groups.map((a) => html`<li><strong>${a.label}</strong> <span class="muted">${a.type || ''} · ${(a.intervention_names || []).join(', ')}</span></li>`)}</ul>
        <ul class="links">${r.interventions.map((i) => html`<li>${i.type}: ${i.name}${i.description ? html`<span class="muted">${i.description}</span>` : ''}</li>`)}</ul></details>` : ''}
      <h4>Candidate interaction links ${pendingBadge()}</h4>
      ${data.candidate_pair_links.length ? data.candidate_pair_links.map((e) => html`<div class="studies-pending" style="margin-bottom:6px">
          <button type="button" class="linklike" data-open="interaction" data-key="${e.pair_id}">${e.drug_a_name} ↔ ${e.drug_b_name}</button>
          <span class="muted"> — ${e.link_basis.replaceAll('_', ' ')}${e.study_level_pk_outcome_indices.length ? ` · PK outcomes ${e.study_level_pk_outcome_indices.join(', ')} (not pair-specific)` : ''}</span></div>`)
        : html`<p class="muted">This study is not linked to any local interaction pair.</p>`}
      ${r.outcome_measures && r.outcome_measures.length ? html`<details class="more"><summary>Outcome measures (${r.outcome_measures.length})</summary>
        <ol start="0">${r.outcome_measures.map((o) => html`<li>${o.title} <span class="muted">(${o.type})</span></li>`)}</ol></details>` : ''}
      <details class="more"><summary>Drug mentions with field pointers (${data.mention_count})</summary>
        ${data.mentions.map((m) => html`<div class="mention"><strong>${m.matched_text}</strong>
          ${m.accepted_identity ? html`→ <button type="button" class="linklike" data-open="drug" data-key="${m.ddinter_id}">${m.drug_name || m.ddinter_id}</button>` : html`<span class="badge cov-Partial">ambiguous: ${m.candidate_ids || 'unresolved'}</span>`}
          <div class="mono muted">${m.field_path} [${m.start_char}, ${m.end_char})</div>
          <div class="excerpt">…${highlight(m.context_excerpt, m.matched_text)}…</div></div>`)}
      </details>
      ${graphActions(data.graph_id)}
      ${linksList(data.source_links)}
      <p class="muted" style="font-size:12px">Local record: <span class="mono">${s.record_path}</span></p>`;
  }

  // ----- boot ----------------------------------------------------------------------
  setupCombo('current');
  setupCombo('proposed');
  buildFilters();
  renderChips();
  api('/api/health').then((h) => {
    const c = h.counts;
    $('#dataset-info').textContent = `${c.products.toLocaleString()} registry products · ${c.drugs.toLocaleString()} DDInter drugs · ` +
      `${c.registry_interactions.toLocaleString()} locally mapped interaction pairs · ${c.studies.toLocaleString()} studies · ` +
      `${c.study_pair_evidence} candidate study/pair links (all pending)` + (h.graph ? ` · graph ${h.graph.nodes.toLocaleString()} nodes` : '');
  }).catch((error) => { $('#dataset-info').textContent = `Backend unavailable: ${error.message}`; });
  function restoreFromHash() {
    const initial = new URLSearchParams(location.hash.slice(1));
    if (initial.get('proposed') || initial.get('current')) {
      loadSelection(initial.get('proposed'), (initial.get('current') || '').split(',').filter(Boolean), true);
    }
  }
  window.addEventListener('hashchange', restoreFromHash);
  restoreFromHash();
  hashReady = true;
})();
