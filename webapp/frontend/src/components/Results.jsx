import { humanize, productName, STATUS_LABEL } from '../lib/api.js';
import { ComponentTable, CovBadge, OpenLink, PendingBadge, SevBadge } from './common.jsx';
import ModelSignalBox, { ModelNote } from './ModelSignals.jsx';

const plural = (n) => (n === 1 ? 'y' : 'ies');

export default function Results({ result }) {
  const { products, summary: s } = result;
  const sevStats = Object.entries(s.source_reported_records_by_severity);
  return (
    <>
      <div className="summary">
        <h3>{productName(products[result.proposed].product)} vs {s.proposed_pairs_checked} current medication(s)</h3>
        <div className="stats">
          {sevStats.length
            ? sevStats.map(([sev, n]) => <span key={sev} className={`badge sev-${sev}`}>{n} {sev} (source)</span>)
            : <span className="badge neutral">No source-reported records found</span>}
          {s.pending_study_candidates
            ? <PendingBadge>{s.pending_study_candidates} candidate stud{plural(s.pending_study_candidates)} · pending review</PendingBadge>
            : null}
          {s.products_with_coverage_gaps.length
            ? <span className="badge cov-Partial">{s.products_with_coverage_gaps.length} product(s) with mapping gaps</span>
            : null}
          {s.undocumented_model_signals
            ? <span className="badge model">{s.undocumented_model_signals} model signal(s) without a source record</span>
            : null}
        </div>
        <p className="interpretation">{result.interpretation}</p>
        <ModelNote model={result.model} />
      </div>
      {result.proposed_pairs.map((pair) => <PairCard key={pair.product_b_id} pair={pair} products={products} model={result.model} />)}
      {result.current_pairs.length ? (
        <details className="more">
          <summary>Already among current medications ({result.current_pairs.length} pair(s) with records or shared ingredients)</summary>
          <div className="records" style={{ marginTop: 8 }}>
            {result.current_pairs.map((pair) => (
              <PairCard key={`${pair.product_a_id}|${pair.product_b_id}`} pair={pair} products={products} model={result.model} />
            ))}
          </div>
        </details>
      ) : null}
      <details className="more">
        <summary>Ingredient mappings for all selected products</summary>
        {Object.values(products).map((info) => (
          <div key={info.product.product_id} style={{ marginTop: 10 }}>
            <strong><OpenLink kind="product" entityKey={info.product.product_id}>{productName(info.product)}</OpenLink></strong>
            {' '}<CovBadge coverage={info.product.mapping_coverage} />
            <ComponentTable components={info.components} />
          </div>
        ))}
      </details>
    </>
  );
}

function PairCard({ pair, products, model }) {
  const a = products[pair.product_a_id];
  const b = products[pair.product_b_id];
  const gaps = [a, b].filter((info) => info.coverage_gaps.length || info.coverage_notes.length);
  return (
    <article className={`pair status-${pair.status}`}>
      <header>
        <div className="pair-title">
          <OpenLink kind="product" entityKey={a.product.product_id}>{productName(a.product)}</OpenLink>
          <span className="vs">+</span>
          <OpenLink kind="product" entityKey={b.product.product_id}>{productName(b.product)}</OpenLink>
        </div>
        {pair.highest_source_severity
          ? <SevBadge severity={pair.highest_source_severity} />
          : <span className="badge neutral">{STATUS_LABEL[pair.status]}</span>}
      </header>
      <div className="pair-body">
        <p className="status-line">{pair.status_text}</p>
        {pair.source_reported_interactions.length ? (
          <div className="records">
            {pair.source_reported_interactions.map((record) => <RecordCard key={record.pair_id} record={record} />)}
          </div>
        ) : null}
        {pair.shared_ddinter_identity_candidates.length ? (
          <div className="gap-box">
            <strong>Shared ingredient identity:</strong> both products map to{' '}
            {pair.shared_ddinter_identity_candidates.join(', ')} — possible duplication; review doses separately.
          </div>
        ) : null}
        {gaps.length ? (
          <div className="gap-box">
            <strong>Coverage gaps — these components were not checked:</strong>
            <ul>
              {gaps.map((info) => (
                <li key={info.product.product_id}>
                  {productName(info.product)} ({info.product.mapping_coverage}):{' '}
                  {info.coverage_gaps.map((g) => (
                    <span key={g.component_index}><em>{g.ingredient}</em> — {g.match_status.toLowerCase()}, {humanize(g.reason)}; </span>
                  ))}
                  {info.coverage_notes.map((note) => <span key={note}>{note} </span>)}
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        <ModelSignalBox modelSignals={pair.model_signals} model={model} compact />
      </div>
    </article>
  );
}

function RecordCard({ record }) {
  const studies = record.candidate_studies || [];
  return (
    <div className="record">
      <div className="record-head">
        <SevBadge severity={record.severity} />
        <OpenLink kind="interaction" entityKey={record.interaction_id} className="linklike names">
          {record.drug_a_name} ↔ {record.drug_b_name}
        </OpenLink>
      </div>
      <div className="prov">
        Source-reported by {record.source} · {record.source_record_count} source row(s) in{' '}
        {String(record.source_files).split('|').join(', ')} · mapped to {record.mapped_product_a_count} /{' '}
        {record.mapped_product_b_count} registry products. No mechanism or management text in the bulk download.
      </div>
      {studies.length ? (
        <div className="studies-pending">
          <p>
            <PendingBadge /> {studies.length} candidate stud{plural(studies.length)} co-mention this pair. Not reviewed: they do
            not confirm the interaction or its severity.
          </p>
          <ul>
            {studies.map((study) => (
              <li key={study.nct_id}>
                <OpenLink kind="study" entityKey={study.nct_id}>{study.nct_id}</OpenLink>
                <span className="muted"> — {humanize(study.link_basis)}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
