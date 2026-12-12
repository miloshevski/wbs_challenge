import { useEffect, useRef, useState } from 'react';
import { api, productName } from '../lib/api.js';
import { CovBadge } from './common.jsx';

const DEBOUNCE_MS = 180;

/** Accessible search combobox over registry products. */
export default function MedicationCombo({ role, excludeIds, onChoose, endpoint = '/api/search', placeholder = 'Search name, ingredient, ATC, MKROW…',
  emptyText = (query) => `No registry products match “${query}”.` }) {
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);
  const [result, setResult] = useState(null); // { items, total, error, query }
  const [active, setActive] = useState(-1);
  const [focusTick, setFocusTick] = useState(0);
  const listRef = useRef(null);
  const excludeRef = useRef(excludeIds);
  excludeRef.current = excludeIds;

  const trimmed = query.trim();

  useEffect(() => {
    if (trimmed.length < 2) { setOpen(false); setActive(-1); return undefined; }
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const data = await api(`${endpoint}?q=${encodeURIComponent(trimmed)}&limit=25`, { signal: controller.signal });
        const items = data.products.filter((p) => !excludeRef.current.has(p.product_id));
        setResult({ items, total: data.total_matches, query: trimmed });
        setActive(items.length ? 0 : -1);
        setOpen(true);
      } catch (error) {
        if (error.name === 'AbortError') return;
        setResult({ items: [], total: 0, error: error.message, query: trimmed });
        setOpen(true);
      }
    }, DEBOUNCE_MS);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [trimmed, focusTick, endpoint]);

  useEffect(() => {
    if (!open || active < 0) return;
    listRef.current?.querySelector(`li[data-index="${active}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [open, active]);

  const items = result?.items ?? [];
  const close = () => { setOpen(false); setActive(-1); };
  const choose = (index) => {
    const product = items[index];
    if (!product) return;
    onChoose(product);
    setQuery('');
    close();
  };

  const onKeyDown = (event) => {
    if (!open) return;
    if (event.key === 'ArrowDown') { event.preventDefault(); setActive((i) => Math.min(items.length - 1, i + 1)); }
    else if (event.key === 'ArrowUp') { event.preventDefault(); setActive((i) => Math.max(0, i - 1)); }
    else if (event.key === 'Enter') { event.preventDefault(); choose(active); }
    else if (event.key === 'Escape') { close(); }
  };

  const listId = `${role}-list`;
  return (
    <div className="combo" data-role={role}>
      <input
        id={`${role}-search`} type="search" autoComplete="off" placeholder={placeholder}
        role="combobox" aria-expanded={open} aria-controls={listId} aria-autocomplete="list"
        aria-activedescendant={open && active >= 0 ? `${role}-opt-${active}` : undefined}
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        onFocus={() => setFocusTick((t) => t + 1)}
        onKeyDown={onKeyDown}
        onBlur={() => setTimeout(close, 120)}
      />
      <ul id={listId} className="suggestions" role="listbox" hidden={!open} ref={listRef}>
        {result?.error ? <li className="s-more">Search failed: {result.error}</li> : null}
        {!result?.error && items.length === 0 ? (
          <li className="s-more" aria-disabled="true">{emptyText(result?.query)}</li>
        ) : null}
        {items.map((p, i) => (
          <li
            key={p.product_id} id={`${role}-opt-${i}`} role="option" data-index={i} aria-selected={i === active}
            onMouseDown={(event) => { event.preventDefault(); choose(i); }}
          >
            <span className="s-name">{productName(p)} <CovBadge coverage={p.mapping_coverage} /></span>
            <span className="s-meta">
              {p.generic_name_multiple || '—'} · {p.pharmacy_form || ''} · ATC {p.code || '—'} · {p.product_id}
            </span>
          </li>
        ))}
        {items.length > 0 && result.total > items.length ? (
          <li className="s-more" aria-disabled="true">{result.total} matches — refine the search to see more</li>
        ) : null}
      </ul>
    </div>
  );
}
