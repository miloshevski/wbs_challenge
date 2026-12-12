import { useCallback, useEffect, useRef, useState } from 'react';
import Header from '../components/Header.jsx';
import MedicationCombo from '../components/MedicationCombo.jsx';
import { api, productName } from '../lib/api.js';

const CLASSES = ['major', 'moderate', 'minor', 'none_documented'];
const CLASS_LABEL = { major: 'Major', moderate: 'Moderate', minor: 'Minor', none_documented: 'None documented' };
const CLASS_HINT = {
  major: 'Resembles interactions the source grades as major.',
  moderate: 'Resembles interactions the source grades as moderate.',
  minor: 'Resembles interactions the source grades as minor.',
  none_documented: 'Resembles pairs with no record in the source — this is not evidence of safety.',
};
const STATUS_CLASS = { training_pair: 'model', held_out_test_pair: 'pending', unseen_pair: 'neutral', same_ingredient: 'cov-Partial' };
// Read before any render so writing an empty selection cannot erase a shared link.
const INITIAL_HASH = typeof window === 'undefined' ? '' : window.location.hash;

const percent = (value) => `${(value * 100).toFixed(1)}%`;
const notCovered = (query) => `No medicine in the challenge release matches “${query}”. Only single-ingredient, `
  + 'systemic, fully mapped medicines whose interactions are fully listed in the downloaded source are covered.';

function SeverityBadge({ severity, large = false }) {
  const cls = severity === 'none_documented' ? 'neutral' : `sev-${CLASS_LABEL[severity]}`;
  return <span className={`badge ${cls}${large ? ' badge-large' : ''}`}>{CLASS_LABEL[severity]}</span>;
}

function SelectedBrand({ product, onClear, label }) {
  if (!product) return null;
  return (
    <ul className="chips" aria-label={label}>
      <li className="chip">
        <span className="chip-text" title={`${productName(product)} — ${product.product_id}`}>
          {productName(product)} <span className="muted">· {product.generic_name_multiple}</span>
        </span>
        <button type="button" className="x" aria-label={`Remove ${productName(product)}`} onClick={onClear}>×</button>
      </li>
    </ul>
  );
}

function DrugCard({ brand, drug }) {
  return (
    <div className="gnn-drug">
      <div className="d-type">{brand.latin_name} {brand.strength}</div>
      <strong>{drug.drug_name}</strong> <span className="muted">{drug.drug_id}</span>
      <dl className="kv">
        <dt>ATC</dt><dd>{drug.atc_codes.join(', ') || '—'}</dd>
        <dt>Training interactions</dt><dd>{drug.training_interactions}</dd>
        <dt>Registry brands</dt><dd>{drug.brand_count}</dd>
      </dl>
    </div>
  );
}

function Prediction({ result }) {
  if (result.same_drug) {
    return (
      <>
        <div className="gnn-cards"><DrugCard brand={result.brand_a} drug={result.drug_a} /><DrugCard brand={result.brand_b} drug={result.drug_b} /></div>
        <div className="gap-box"><strong>Same active ingredient.</strong> {result.pair_status_text}</div>
      </>
    );
  }
  const ordered = [...CLASSES].sort((a, b) => result.probabilities[b] - result.probabilities[a]);
  return (
    <>
      <div className="gnn-headline">
        <div>
          <div className="d-type">Predicted class (model estimate)</div>
          <SeverityBadge severity={result.prediction} large />
        </div>
        <p className="muted">{CLASS_HINT[result.prediction]}</p>
      </div>
      <div className="gnn-probs" role="table" aria-label="Class probabilities">
        {ordered.map((cls) => (
          <div className="gnn-prob-row" role="row" key={cls}>
            <span role="cell" className="gnn-prob-label">{CLASS_LABEL[cls]}</span>
            <span role="cell" className="gnn-bar"><span className={`gnn-fill fill-${cls}`} style={{ width: percent(result.probabilities[cls]) }} /></span>
            <span role="cell" className="gnn-prob-value">{percent(result.probabilities[cls])}</span>
          </div>
        ))}
      </div>
      <p className="model-meta">
        Mean of the seed ensemble{result.seed_agreement ? '; all seeds agree.' : '; seeds disagree on the top class — treat as uncertain.'}
      </p>
      <div className="d-badges" style={{ margin: '10px 0' }}>
        <span className={`badge ${STATUS_CLASS[result.pair_status] || 'neutral'}`}>{result.pair_status.replaceAll('_', ' ')}</span>
        {result.training_label ? <span className="muted">training label: <SeverityBadge severity={result.training_label} /></span> : null}
      </div>
      <p className="status-line">{result.pair_status_text}</p>
      <div className="gnn-cards"><DrugCard brand={result.brand_a} drug={result.drug_a} /><DrugCard brand={result.brand_b} drug={result.drug_b} /></div>
      <h4>Shared training neighbours</h4>
      <p className="model-meta">
        {result.shared_training_neighbors.count
          ? `${result.shared_training_neighbors.count} drug(s) have a graded training interaction with both: ${result.shared_training_neighbors.examples.join(', ')}${result.shared_training_neighbors.count > result.shared_training_neighbors.examples.length ? ', …' : ''}.`
          : 'No drug has a graded training interaction with both.'}
      </p>
    </>
  );
}

export default function GnnApp() {
  const [status, setStatus] = useState(null);
  const [first, setFirst] = useState(null);
  const [second, setSecond] = useState(null);
  const [state, setState] = useState({ status: 'idle' });
  const ready = useRef(false);

  useEffect(() => {
    api('/api/gnn/status').then(setStatus).catch((error) => setStatus({ available: false, reason: error.message }));
  }, []);

  // Restore a shared selection (#a=MKROW…&b=MKROW…) on load and when the hash is changed externally.
  useEffect(() => {
    const restore = (hash) => {
      const params = new URLSearchParams(hash.replace(/^#/, ''));
      const ids = [params.get('a'), params.get('b')];
      if (!ids[0] || !ids[1]) return;
      Promise.all(ids.map((id) => api(`/api/gnn/brands?q=${encodeURIComponent(id)}&limit=1`)))
        .then(([a, b]) => { setFirst(a.products[0] || null); setSecond(b.products[0] || null); })
        .catch(() => {});
    };
    restore(INITIAL_HASH);
    ready.current = true;
    const onHashChange = () => restore(window.location.hash);
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  useEffect(() => {
    if (!ready.current) return;
    const params = new URLSearchParams();
    if (first) params.set('a', first.product_id);
    if (second) params.set('b', second.product_id);
    const hash = params.toString();
    window.history.replaceState(null, '', hash ? `#${hash}` : window.location.pathname);
  }, [first, second]);

  const predict = useCallback(async (a, b) => {
    setState({ status: 'loading' });
    try {
      const result = await api(`/api/gnn/predict?a=${encodeURIComponent(a.product_id)}&b=${encodeURIComponent(b.product_id)}`);
      setState({ status: 'ready', result });
    } catch (error) {
      setState({ status: 'error', error: error.message });
    }
  }, []);

  // Predict as soon as both medicines are chosen (prediction is fast and read-only).
  useEffect(() => {
    if (first && second) predict(first, second);
    else setState({ status: 'idle' });
  }, [first, second, predict]);

  const exclude = new Set([first?.product_id, second?.product_id]);
  const metrics = status?.metrics;
  return (
    <>
      <Header active="gnn" title="Severity Model" subtitle="GraphSAGE reference for the interaction-severity challenge">
        <strong>Research prototype — not clinical advice.</strong>{' '}
        Predictions are model estimates. <em>None documented</em> means no record in the source, never “safe”.
      </Header>
      <main className="gnn-layout">
        <section className="panel" aria-labelledby="gnn-input-title">
          <h2 id="gnn-input-title">Choose two medicines</h2>
          {status && !status.available ? <p className="error">Model unavailable: {status.reason}</p> : null}
          <div className="field">
            <label htmlFor="gnn-a-search">First medicine</label>
            <MedicationCombo role="gnn-a" endpoint="/api/gnn/brands" excludeIds={exclude} onChoose={setFirst} emptyText={notCovered}
              placeholder="Search brand, ingredient or ATC…" />
            <SelectedBrand product={first} onClear={() => setFirst(null)} label="First medicine" />
          </div>
          <div className="field">
            <label htmlFor="gnn-b-search">Second medicine</label>
            <MedicationCombo role="gnn-b" endpoint="/api/gnn/brands" excludeIds={exclude} onChoose={setSecond} emptyText={notCovered}
              placeholder="Search brand, ingredient or ATC…" />
            <SelectedBrand product={second} onClear={() => setSecond(null)} label="Second medicine" />
          </div>
          <div className="actions">
            <button type="button" className="btn" disabled={!first || !second}
              onClick={() => { setFirst(second); setSecond(first); }}>Swap</button>
            <button type="button" className="btn ghost" onClick={() => { setFirst(null); setSecond(null); }}>Clear</button>
            {first && second ? (
              <a className="btn ghost" href={`/#proposed=${first.product_id}&current=${second.product_id}`}>Open in explorer</a>
            ) : null}
          </div>
          <p className="hint">
            {status?.available
              ? `Covers ${status.brands.toLocaleString()} brands of ${status.drugs} drugs in the challenge release (single-ingredient, systemic, fully mapped, fully listed in the source download).`
              : 'Only medicines in the challenge release can be predicted.'}
          </p>
          {metrics ? (
            <div className="model-box" style={{ marginTop: 14 }}>
              <p className="model-title"><span className="badge model">model</span> <strong>2-layer GraphSAGE, 3 seeds</strong></p>
              <p className="model-note">
                Held-out private test macro-F1 {metrics.private_macro_f1?.toFixed(3)} (95% CI {metrics.private_macro_f1_95ci?.[0]?.toFixed(3)}–{metrics.private_macro_f1_95ci?.[1]?.toFixed(3)}).
                Per class: {CLASSES.map((c) => `${CLASS_LABEL[c]} ${metrics.private_per_class_f1?.[c]?.toFixed(2)}`).join(', ')}.
                Minor is the least reliable class.
              </p>
            </div>
          ) : null}
        </section>
        <section className="panel" aria-labelledby="gnn-result-title" aria-live="polite">
          <h2 id="gnn-result-title">Predicted severity</h2>
          {state.status === 'idle' ? <p className="muted">Select two medicines to see the model's prediction.</p> : null}
          {state.status === 'loading' ? <p className="loading">Predicting…</p> : null}
          {state.status === 'error' ? <p className="error">{state.error}</p> : null}
          {state.status === 'ready' ? <Prediction result={state.result} /> : null}
          {status?.note ? <p className="note">{status.note}</p> : null}
        </section>
      </main>
    </>
  );
}
