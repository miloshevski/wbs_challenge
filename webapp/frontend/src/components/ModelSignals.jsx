import { humanize } from '../lib/api.js';
import { OpenLink } from './common.jsx';

const MAX_VISIBLE = 4;

const FEATURE_LABEL = {
  log_effects_sum: 'profile sizes (control)',
  log_effects_absdiff: 'profile size difference (control)',
  jaccard: 'profile overlap',
  cosine: 'profile similarity',
  log_shared_boxed: 'shared boxed warnings',
  log_shared_warning: 'shared warnings',
};
const featureLabel = (name) => FEATURE_LABEL[name] || humanize(name.replace(/^both_/, 'shared '));
const ordinal = (value) => {
  const n = Math.max(1, Math.min(99, Math.floor(value * 100)));
  const suffix = n % 10 === 1 && n !== 11 ? 'st' : n % 10 === 2 && n !== 12 ? 'nd' : n % 10 === 3 && n !== 13 ? 'rd' : 'th';
  return `${n}${suffix}`;
};

export function ModelNote({ model }) {
  const evaluation = evaluationText(model);
  return model ? <p className="interpretation model-note"><ModelBadge /> {model.note}{evaluation ? ` ${evaluation}` : ''}</p> : null;
}

export function ModelBadge() {
  return (
    <span className="badge model" title="Model estimate from label side-effect profiles; not a documented interaction">
      model estimate
    </span>
  );
}

function evaluationText(model) {
  if (!model || model.presence_auroc_unseen_drug == null) return null;
  return `Evaluated on unseen drugs: AUROC ${model.presence_auroc_unseen_drug.toFixed(2)} for documented interactions `
    + `(profile-size control ${model.presence_auroc_size_only?.toFixed(2) ?? '—'}), `
    + `${model.major_auroc_unseen_drug?.toFixed(2) ?? '—'} for Major vs Moderate/Minor.`;
}

function SignalRow({ signal, scoredPairs }) {
  const percentile = Math.max(0, Math.min(1, signal.signal_percentile));
  return (
    <li className="model-row">
      <div className="model-row-head">
        <strong>{signal.drug_a_name} + {signal.drug_b_name}</strong>
        {signal.documented_in_download ? (
          <span className="muted">
            {' '}· also source-reported{signal.source_severity ? ` (${signal.source_severity})` : ''} —{' '}
            <OpenLink kind="interaction" entityKey={signal.pair_id}>record</OpenLink>
          </span>
        ) : <span className="muted"> · no downloaded DDInter record</span>}
      </div>
      <div className="meter" role="img" aria-label={`Signal percentile ${ordinal(percentile)}`}>
        <span style={{ width: `${(percentile * 100).toFixed(1)}%` }} />
      </div>
      <div className="model-meta">
        Signal {ordinal(percentile)} percentile{scoredPairs ? ` of ${scoredPairs.toLocaleString()} registry pairs` : ''}
        {' '}· Major-likeness {signal.major_if_interacting.toFixed(2)} · {signal.shared_effects} shared label effects
      </div>
      {signal.shared_risk_categories.length ? (
        <div className="d-badges" style={{ marginTop: 4 }}>
          {signal.shared_risk_categories.map((c) => <span key={c} className="badge model-cat">{humanize(c)}</span>)}
        </div>
      ) : null}
      {signal.top_signal_features.length ? (
        <div className="model-meta">
          Drivers: {signal.top_signal_features.map((f) => `${featureLabel(f.feature)} (+${f.contribution.toFixed(2)})`).join(', ')}
        </div>
      ) : null}
    </li>
  );
}

/** Model-estimated signals, always rendered apart from source-reported records. */
export default function ModelSignalBox({ modelSignals, model, title = 'Side-effect profile signal', compact = false }) {
  if (!modelSignals) return null;
  if (!modelSignals.available) {
    return <p className="muted" style={{ fontSize: 12, margin: 0 }}>{modelSignals.note}</p>;
  }
  const { signals, pairs_without_profiles: missing } = modelSignals;
  const visible = signals.slice(0, MAX_VISIBLE);
  const hidden = signals.slice(MAX_VISIBLE);
  const evaluation = evaluationText(model);
  return (
    <div className="model-box">
      <p className="model-title"><ModelBadge /> <strong>{title}</strong></p>
      {compact
        ? <p className="model-note">Not a documented interaction; a low or missing signal is not safety.</p>
        : <p className="model-note">{modelSignals.note}{evaluation ? ` ${evaluation}` : ''}</p>}
      {signals.length ? (
        <ul className="model-list">
          {visible.map((s) => <SignalRow key={s.pair_id} signal={s} scoredPairs={model?.scored_pairs} />)}
        </ul>
      ) : <p className="model-meta">Not scored: no ingredient pair has accepted mappings and side-effect profiles on both sides.</p>}
      {hidden.length ? (
        <details className="more">
          <summary>{hidden.length} more ingredient pair(s)</summary>
          <ul className="model-list">
            {hidden.map((s) => <SignalRow key={s.pair_id} signal={s} scoredPairs={model?.scored_pairs} />)}
          </ul>
        </details>
      ) : null}
      {missing.length ? (
        <p className="model-meta">{missing.length} mapped ingredient pair(s) have no profile on one side and were not scored.</p>
      ) : null}
    </div>
  );
}
