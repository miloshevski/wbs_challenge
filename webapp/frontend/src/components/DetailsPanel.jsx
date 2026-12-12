import { useEffect, useRef, useState } from 'react';
import { api, humanize, productName, relationLabel } from '../lib/api.js';
import { useExplorer } from '../lib/context.js';
import {
  ComponentTable, CovBadge, DetailsHead, Highlight, KeyValues, OpenLink, PendingBadge, SevBadge, SourceLinks,
} from './common.jsx';
import ModelSignalBox from './ModelSignals.jsx';

const PLACEHOLDER = <p className="muted">Select a node in the graph or an item in the results.</p>;

/** Fetches and renders details for `target` = { kind, key, graphId } (or null). */
export default function DetailsPanel({ target, hood, onLoaded }) {
  const [state, setState] = useState({ status: 'idle' });
  const panelRef = useRef(null);
  const onLoadedRef = useRef(onLoaded);
  onLoadedRef.current = onLoaded;

  useEffect(() => {
    if (!target) { setState({ status: 'idle' }); return undefined; }
    let cancelled = false;
    const path = target.kind === 'node' ? `/api/node/${encodeURIComponent(target.key)}` : `/api/${target.kind}/${encodeURIComponent(target.key)}`;
    if (target.kind !== 'node') setState({ status: 'loading' });
    api(path).then((data) => {
      if (cancelled) return;
      setState({ status: 'ready', data, kind: target.kind });
      if (panelRef.current) panelRef.current.scrollTop = 0;
      onLoadedRef.current?.(target, data);
    }).catch((error) => { if (!cancelled) setState({ status: 'error', error: error.message }); });
    return () => { cancelled = true; };
  }, [target]);

  let body = PLACEHOLDER;
  if (state.status === 'loading') body = <p className="loading">Loading…</p>;
  else if (state.status === 'error') body = <p className="error">{state.error}</p>;
  else if (state.status === 'ready') {
    const graphId = state.data.graph_id || target?.graphId;
    const relations = hood && hood.center === graphId ? hood : null;
    const props = { data: state.data, graphId, relations };
    body = {
      product: <ProductDetails {...props} />,
      drug: <DrugDetails {...props} />,
      interaction: <InteractionDetails {...props} />,
      study: <StudyDetails {...props} />,
      node: <NodeDetails {...props} />,
    }[state.kind];
  }

  return (
    <aside className="panel details" aria-labelledby="details-title" ref={panelRef}>
      <h2 id="details-title">Details</h2>
      <div id="details">{body}</div>
    </aside>
  );
}

function GraphActions({ graphId, relations }) {
  const { showInGraph, expandInGraph } = useExplorer();
  const rows = relations ? Object.entries(relations.relations) : [];
  return (
    <>
      <div className="d-actions">
        <button type="button" className="btn small" onClick={() => showInGraph(graphId)}>Show in graph</button>
        <button type="button" className="btn small" onClick={() => expandInGraph(graphId)}>Expand neighbourhood</button>
      </div>
      <div className="relations" id="relations">
        {relations && rows.length ? (
          <>
            <h4>Loaded neighbourhood</h4>
            {rows.map(([rel, c]) => (
              <div className="row" key={rel}>
                <span>{relationLabel(rel)}</span>
                <span>
                  {c.shown} of {c.total}
                  {c.shown < c.total ? (
                    <> <button type="button" className="linklike" onClick={() => expandInGraph(graphId, { more: true })}>load more</button></>
                  ) : null}
                </span>
              </div>
            ))}
          </>
        ) : null}
        {relations && !rows.length ? <p className="muted">No neighbours with the current filters.</p> : null}
      </div>
    </>
  );
}

function ProductDetails({ data, graphId, relations }) {
  const { addCurrent, setProposed } = useExplorer();
  const p = data.product;
  return (
    <>
      <DetailsHead type="PharmaceuticalProduct" title={productName(p)}
        badges={<><CovBadge coverage={p.mapping_coverage} /><span className="badge neutral">route: {p.route_context}</span></>} />
      {p.cyrillic_name ? <p className="muted" style={{ margin: 0 }}>{p.cyrillic_name}</p> : null}
      <KeyValues pairs={[
        ['Local ID', p.product_id], ['Ingredients (registry)', p.generic_name_multiple], ['ATC', p.code],
        ['Extended ATC', p.extended_atc], ['Form', p.pharmacy_form], ['Strength', p.strength], ['Package', p.drug_package],
        ['Issuance', p.mode_of_issuance], ['Manufacturer', p.string_agg], ['Approval holder', p.approval_carrier],
        ['Solution', [p.solution_number, p.solution_date].filter(Boolean).join(' · ')], ['Valid until', p.validity_date],
        ['EAN', p.ean_code], ['Mapped components', `${p.mapped_component_count} of ${p.component_count}`],
      ]} />
      <div className="d-actions">
        <button type="button" className="btn small" onClick={() => addCurrent(p)}>Add as current</button>
        <button type="button" className="btn small" onClick={() => setProposed(p)}>Set as proposed</button>
      </div>
      <h4>Ingredient mapping</h4>
      <ComponentTable components={data.components} />
      {data.coverage_gaps.length || data.coverage_notes.length ? (
        <div className="gap-box" style={{ marginTop: 8 }}>
          <strong>Coverage gaps:</strong>
          <ul>
            {data.coverage_gaps.map((g) => <li key={g.component_index}>{g.ingredient}: {g.match_status} ({humanize(g.reason)})</li>)}
            {data.coverage_notes.map((note) => <li key={note}>{note}</li>)}
          </ul>
          Unchecked components can still interact; absence of records is not safety.
        </div>
      ) : null}
      <p className="note">Formulation, release mechanism and dose equivalence are not validated (formulation_validated = 0).</p>
      <GraphActions graphId={graphId} relations={relations} />
      <SourceLinks links={data.source_links} />
    </>
  );
}

function DrugDetails({ data, graphId, relations }) {
  const d = data.drug;
  const sev = Object.entries(data.local_interactions_by_severity);
  return (
    <>
      <DetailsHead type="DDInterDrug" title={d.drug_name}
        badges={<><span className="badge neutral">{d.drug_id}</span><span className="badge neutral">source route: {d.source_route}</span></>} />
      <h4>Local source-reported interactions</h4>
      <div className="d-badges">
        {sev.length
          ? sev.map(([s, n]) => <span key={s} className={`badge sev-${s}`}>{n} {s}</span>)
          : <span className="badge neutral">none with both endpoints mapped</span>}
      </div>
      <p className="muted" style={{ fontSize: 12 }}>{data.note}</p>
      <KeyValues pairs={[
        ['Studies mentioning (lexical)', String(data.studies_mentioning)],
        ['Mapped registry products', String(data.mapped_product_count)],
      ]} />
      <GraphActions graphId={graphId} relations={relations} />
      <details className="more">
        <summary>Mapped registry products ({data.mapped_product_count})</summary>
        <ul className="links">
          {data.mapped_products.map((p) => (
            <li key={p.product_id}>
              <OpenLink kind="product" entityKey={p.product_id}>{p.latin_name} {p.strength || ''}</OpenLink>
              <span className="muted">{p.ingredient_label} · {p.match_status} · {p.pharmacy_form}</span>
            </li>
          ))}
        </ul>
        {data.mapped_product_count > data.mapped_products.length
          ? <p className="muted">Showing first {data.mapped_products.length}.</p> : null}
      </details>
      <SourceLinks links={data.source_links} />
    </>
  );
}

function InteractionDetails({ data, graphId, relations }) {
  const r = data.interaction;
  return (
    <>
      <DetailsHead type="DrugInteraction" title={`${r.drug_a_name} ↔ ${r.drug_b_name}`}
        badges={<><SevBadge severity={r.severity} /><span className="badge source">source-reported: {r.source}</span></>} />
      <KeyValues pairs={[
        ['Pair', r.pair_id], ['Source files', String(r.source_files).split('|').join(', ')], ['Source rows', r.source_record_count],
        ['Severity conflict', r.severity_conflict],
        ['Registry products', `${r.mapped_product_a_count} (${r.drug_a_name}) / ${r.mapped_product_b_count} (${r.drug_b_name})`],
        ['Evidence status', r.evidence_status],
      ]} />
      <div className="d-actions">
        <OpenLink kind="drug" entityKey={r.drug_a_id} className="btn small ghost">{r.drug_a_name}</OpenLink>
        <OpenLink kind="drug" entityKey={r.drug_b_id} className="btn small ghost">{r.drug_b_name}</OpenLink>
      </div>
      <p className="note">{data.interpretation} The bulk download has no mechanism, management advice or per-record citation.</p>
      <h4>Candidate study evidence <PendingBadge /></h4>
      {data.candidate_studies.length ? data.candidate_studies.map((e) => (
        <div key={e.evidence_id || e.nct_id} className="studies-pending" style={{ marginBottom: 8 }}>
          <strong><OpenLink kind="study" entityKey={e.nct_id}>{e.nct_id}</OpenLink></strong> {e.study_title || ''}
          <KeyValues pairs={[
            ['Link basis', humanize(e.link_basis)], ['Shared fields', e.shared_field_paths.join(', ')],
            ['Shared arms', e.shared_arm_labels.join(', ')],
            ['PK outcome indices', e.study_level_pk_outcome_indices.length
              ? `${e.study_level_pk_outcome_indices.join(', ')} (study-level, not pair-specific)` : ''],
            ['Review', `${e.review_status} · supports interaction: ${e.supports_interaction} · supports severity: ${e.supports_source_severity}`],
          ]} />
          <a href={e.study_url} target="_blank" rel="noopener">Open on ClinicalTrials.gov</a>
        </div>
      )) : <p className="muted">No candidate studies in the local snapshot. This says nothing about the interaction either way.</p>}
      <h4>Model estimate</h4>
      <ModelSignalBox modelSignals={data.model_signal} model={data.model} title="Side-effect profile signal for this pair" />
      <GraphActions graphId={graphId} relations={relations} />
      <SourceLinks links={data.source_links} />
    </>
  );
}

function StudyDetails({ data, graphId, relations }) {
  const s = data.study;
  const r = data.record || {};
  return (
    <>
      <DetailsHead type="ClinicalStudy" title={`${s.nct_id}: ${r.brief_title || s.study_title}`}
        badges={<>
          <PendingBadge /><span className="badge neutral">{humanize(s.screening_tier)}</span>
          {r.has_results ? <span className="badge neutral">results posted</span> : null}
        </>} />
      <p className="note">{data.interpretation}</p>
      <KeyValues pairs={[
        ['Status', r.overall_status], ['Phase', (r.phases || []).join(', ')], ['Type', r.study_type],
        ['Conditions', (r.conditions || []).join('; ')],
      ]} />
      {r.brief_summary ? (
        <details className="more"><summary>Brief summary</summary><p style={{ whiteSpace: 'pre-wrap' }}>{r.brief_summary}</p></details>
      ) : null}
      {r.arm_groups && r.arm_groups.length ? (
        <details className="more">
          <summary>Arms ({r.arm_groups.length}) and interventions ({r.interventions.length})</summary>
          <ul className="links">
            {r.arm_groups.map((a, i) => (
              <li key={i}><strong>{a.label}</strong> <span className="muted">{a.type || ''} · {(a.intervention_names || []).join(', ')}</span></li>
            ))}
          </ul>
          <ul className="links">
            {r.interventions.map((iv, i) => (
              <li key={i}>{iv.type}: {iv.name}{iv.description ? <span className="muted">{iv.description}</span> : null}</li>
            ))}
          </ul>
        </details>
      ) : null}
      <h4>Candidate interaction links <PendingBadge /></h4>
      {data.candidate_pair_links.length ? data.candidate_pair_links.map((e) => (
        <div key={e.evidence_id || e.pair_id} className="studies-pending" style={{ marginBottom: 6 }}>
          <OpenLink kind="interaction" entityKey={e.pair_id}>{e.drug_a_name} ↔ {e.drug_b_name}</OpenLink>
          <span className="muted"> — {humanize(e.link_basis)}
            {e.study_level_pk_outcome_indices.length ? ` · PK outcomes ${e.study_level_pk_outcome_indices.join(', ')} (not pair-specific)` : ''}</span>
        </div>
      )) : <p className="muted">This study is not linked to any local interaction pair.</p>}
      {r.outcome_measures && r.outcome_measures.length ? (
        <details className="more">
          <summary>Outcome measures ({r.outcome_measures.length})</summary>
          <ol start="0">{r.outcome_measures.map((o) => <li key={o.index}>{o.title} <span className="muted">({o.type})</span></li>)}</ol>
        </details>
      ) : null}
      <details className="more">
        <summary>Drug mentions with field pointers ({data.mention_count})</summary>
        {data.mentions.map((m, i) => (
          <div className="mention" key={i}>
            <strong>{m.matched_text}</strong>{' '}
            {m.accepted_identity
              ? <>→ <OpenLink kind="drug" entityKey={m.ddinter_id}>{m.drug_name || m.ddinter_id}</OpenLink></>
              : <span className="badge cov-Partial">ambiguous: {m.candidate_ids || 'unresolved'}</span>}
            <div className="mono muted">{m.field_path} [{m.start_char}, {m.end_char})</div>
            <div className="excerpt">…<Highlight text={m.context_excerpt} term={m.matched_text} />…</div>
          </div>
        ))}
      </details>
      <GraphActions graphId={graphId} relations={relations} />
      <SourceLinks links={data.source_links} />
      <p className="muted" style={{ fontSize: 12 }}>Local record: <span className="mono">{s.record_path}</span></p>
    </>
  );
}

const NODE_SKIP_KEYS = new Set(['id', 'type', 'label']);

function NodeDetails({ data, graphId, relations }) {
  const n = data.node;
  return (
    <>
      <DetailsHead type={n.type} title={n.label || n.id} />
      {n.type === 'RegistryIngredientDescription' ? (
        <p className="note">Complex description kept unparsed for review. It is not asserted as a chemical ingredient and was not checked for interactions.</p>
      ) : null}
      {n.type === 'RegistryIngredient' ? (
        <p className="note">Registry ingredient with route context. Interaction lookup only uses accepted DDInter mappings.</p>
      ) : null}
      <KeyValues pairs={Object.entries(n).filter(([k]) => !NODE_SKIP_KEYS.has(k))
        .map(([k, v]) => [humanize(k), typeof v === 'object' ? JSON.stringify(v) : String(v)])} />
      <KeyValues pairs={Object.entries(data.degree).map(([k, v]) => [relationLabel(k), String(v)])} />
      <GraphActions graphId={graphId} relations={relations} />
    </>
  );
}
