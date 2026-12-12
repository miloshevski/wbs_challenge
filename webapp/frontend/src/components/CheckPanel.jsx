import { productName } from '../lib/api.js';
import { useExplorer } from '../lib/context.js';
import MedicationCombo from './MedicationCombo.jsx';
import Results from './Results.jsx';

function Chip({ product, onRemove }) {
  const { openEntity } = useExplorer();
  const name = productName(product);
  return (
    <li className="chip">
      <button type="button" className="link" title={`${name} — ${product.product_id}`}
        onClick={() => openEntity('product', product.product_id)}>{name}</button>
      <button type="button" className="x" aria-label={`Remove ${name}`} onClick={onRemove}>×</button>
    </li>
  );
}

export default function CheckPanel({ current, proposed, check, onRun, onClear, onExample }) {
  const { addCurrent, setProposed, removeCurrent, clearProposed } = useExplorer();
  const excludeIds = new Set([...current.map((p) => p.product_id), proposed?.product_id]);
  const ready = current.length > 0 && !!proposed;
  return (
    <section className="panel inputs" aria-labelledby="check-title">
      <h2 id="check-title">Interaction check</h2>

      <div className="field">
        <label htmlFor="current-search">Current medications</label>
        <MedicationCombo role="current" excludeIds={excludeIds} onChoose={addCurrent} />
        <ul className="chips" aria-label="Selected current medications">
          {current.map((p) => <Chip key={p.product_id} product={p} onRemove={() => removeCurrent(p.product_id)} />)}
        </ul>
      </div>

      <div className="field">
        <label htmlFor="proposed-search">Proposed new medication</label>
        <MedicationCombo role="proposed" excludeIds={excludeIds} onChoose={setProposed} />
        <ul className="chips" aria-label="Selected proposed medication">
          {proposed ? <Chip product={proposed} onRemove={clearProposed} /> : null}
        </ul>
      </div>

      <div className="actions">
        <button className="btn primary" type="button" disabled={!ready || check.status === 'loading'} onClick={onRun}>
          Check interactions
        </button>
        <button className="btn" type="button" onClick={onClear}>Clear</button>
        <button className="btn ghost" type="button" title="Load the AKTIFEN + ASPIRIN example rows" onClick={onExample}>Example</button>
      </div>
      <p className="hint">
        {ready
          ? `Checks ${proposed.latin_name} against ${current.length} current medication(s) and lists interactions already among the current ones.`
          : 'Select at least one current medication and one proposed medication.'}
      </p>

      <div id="results" aria-live="polite">
        {check.status === 'loading' ? <p className="loading">Checking downloaded sources…</p> : null}
        {check.status === 'error' ? <p className="error">{check.error}</p> : null}
        {check.status === 'ready' ? <Results result={check.result} /> : null}
      </div>
    </section>
  );
}
