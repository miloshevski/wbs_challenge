import { useExplorer } from '../lib/context.js';
import { humanize, TYPE_LABEL } from '../lib/api.js';

export function SevBadge({ severity }) {
  return (
    <span className={`badge sev-${severity}`} title="Severity as labelled by the DDInter source files">
      {severity} <small>(source)</small>
    </span>
  );
}

export function CovBadge({ coverage }) {
  return <span className={`badge cov-${coverage}`} title="Parsed-ingredient mapping coverage">{coverage} mapping</span>;
}

export function PendingBadge({ children = 'pending review' }) {
  return (
    <span className="badge pending" title="Candidate link only; not reviewed, does not confirm or refute">{children}</span>
  );
}

/** Underlined text button that opens an entity in the details panel. */
export function OpenLink({ kind, entityKey, className = 'linklike', children }) {
  const { openEntity } = useExplorer();
  return (
    <button type="button" className={className} onClick={() => openEntity(kind, entityKey)}>{children}</button>
  );
}

export function KeyValues({ pairs }) {
  const shown = pairs.filter(([, value]) => value !== undefined && value !== null && value !== '');
  return (
    <dl className="kv">
      {shown.map(([key, value]) => (
        <div key={key} style={{ display: 'contents' }}>
          <dt>{key}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function DetailsHead({ type, title, badges }) {
  return (
    <div className="d-head">
      <span className="d-type">{TYPE_LABEL[type] || type}</span>
      <h3>{title}</h3>
      {badges ? <div className="d-badges">{badges}</div> : null}
    </div>
  );
}

export function SourceLinks({ links }) {
  return (
    <>
      <h4>Source links</h4>
      <ul className="links">
        {links.map((link) => (
          <li key={link.url + link.label}>
            <a href={link.url} target="_blank" rel="noopener">{link.label}</a>
            {link.note ? <span className="muted">{link.note}</span> : null}
          </li>
        ))}
      </ul>
    </>
  );
}

export function ComponentTable({ components }) {
  if (!components.length) return <p className="muted">No parsed components.</p>;
  return (
    <div className="table-wrap">
      <table>
        <thead><tr><th>#</th><th>Registry ingredient</th><th>DDInter identity</th><th>Status</th></tr></thead>
        <tbody>
          {components.map((c) => (
            <tr key={c.component_index}>
              <td>{c.component_index}</td>
              <td>
                {c.ingredient_label}<br />
                <span className="muted">{humanize(c.parse_status)} · route {c.product_route}</span>
              </td>
              <td>
                {c.accepted ? (
                  <>
                    <OpenLink kind="drug" entityKey={c.ddinter_id}>{c.ddinter_name || c.ddinter_id}</OpenLink>
                    <br /><span className="muted">{c.ddinter_id} · source route {c.source_route || '—'}</span>
                  </>
                ) : (
                  <span className="muted">{c.candidate_ids ? 'candidates: ' + c.candidate_ids : 'none'}</span>
                )}
              </td>
              <td>
                <span className={`badge ${c.accepted ? 'cov-Complete' : 'cov-Unmapped'}`}>{c.match_status}</span>
                <br /><span className="muted">{humanize(c.match_evidence)}</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Highlights the first case-insensitive occurrence of `term` inside `text`. */
export function Highlight({ text, term }) {
  const value = String(text || '');
  const index = term ? value.toLowerCase().indexOf(String(term).toLowerCase()) : -1;
  if (index < 0) return value;
  return (
    <>
      {value.slice(0, index)}<mark>{value.slice(index, index + term.length)}</mark>{value.slice(index + term.length)}
    </>
  );
}
