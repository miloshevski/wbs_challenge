import { useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import KGGraph, { SEVERITY_COLOR, STYLE } from '../graph/KGGraph.js';
import { api, EXPANSION_EDGE_TYPES_WITHOUT_MENTIONS, relationLabel, SEVERITIES, TYPE_LABEL } from '../lib/api.js';

const NODE_TYPES = Object.keys(STYLE);
const DEFAULT_TYPES = NODE_TYPES.filter((type) => type !== 'DataSource');

/**
 * Wraps the imperative SVG engine. React owns toolbar, filters and status; the engine owns the SVG.
 * Parent components drive it through `ref` (setData, expand, show, select, clear, setMessage).
 */
export default function GraphPanel({ ref, onNodeSelect, onExpanded, onReset }) {
  const svgRef = useRef(null);
  const engineRef = useRef(null);
  const handlersRef = useRef({ onNodeSelect, onExpanded });
  handlersRef.current = { onNodeSelect, onExpanded };

  const [types, setTypes] = useState(() => new Set(DEFAULT_TYPES));
  const [severities, setSeverities] = useState(() => new Set(SEVERITIES));
  const [skipMentions, setSkipMentions] = useState(false);
  const [includeSources, setIncludeSources] = useState(false);
  const [limit, setLimit] = useState(25);
  const [stats, setStats] = useState({ nodes: 0, edges: 0, visible: 0 });
  const [message, setMessage] = useState('');
  const [selection, setSelection] = useState({ id: null, canCollapse: false });

  const optionsRef = useRef({ severities, skipMentions, includeSources, limit });
  optionsRef.current = { severities, skipMentions, includeSources, limit };

  const refreshSelection = useCallback(() => {
    const engine = engineRef.current;
    const id = engine?.selected ?? null;
    const canCollapse = !!id && [...engine.nodes.values()].some((n) => n.addedBy === id && !n.anchor);
    setSelection((prev) => (prev.id === id && prev.canCollapse === canCollapse ? prev : { id, canCollapse }));
  }, []);

  const expand = useCallback(async (id, { more = false } = {}) => {
    const engine = engineRef.current;
    const opts = optionsRef.current;
    const params = new URLSearchParams();
    params.set('limit', String(Math.min(opts.limit * (more ? 4 : 1), 300)));
    if (opts.severities.size && opts.severities.size < SEVERITIES.length) params.set('severities', [...opts.severities].join(','));
    if (opts.includeSources) params.set('include_sources', '1');
    if (opts.skipMentions) params.set('edge_types', EXPANSION_EDGE_TYPES_WITHOUT_MENTIONS.join(','));
    setMessage('Loading neighbourhood…');
    try {
      const hood = await api(`/api/neighborhood/${encodeURIComponent(id)}?${params}`);
      if (!engine.nodes.has(id)) engine.merge({ nodes: hood.nodes.filter((n) => n.id === id), edges: [] }, null, new Set([id]));
      const added = engine.merge(hood, id);
      const parts = Object.entries(hood.relations).map(([rel, c]) => `${relationLabel(rel)} ${c.shown}/${c.total}`);
      setMessage(`Expanded ${engine.nodes.get(id)?.data.label || id}: +${added.length} nodes (${parts.join(', ') || 'no further neighbours'})`);
      engine.select(id, true);
      refreshSelection();
      handlersRef.current.onExpanded?.(hood);
      return hood;
    } catch (error) {
      setMessage(`Could not expand: ${error.message}`);
      return null;
    }
  }, [refreshSelection]);

  // Create the engine once; it lives for the component's lifetime.
  useEffect(() => {
    const engine = new KGGraph(svgRef.current, {
      onSelect: (node) => handlersRef.current.onNodeSelect?.(node),
      onSelectionChange: () => refreshSelection(),
      onExpand: (node) => { expand(node.id); },
      onStats: (next) => setStats(next),
    });
    engineRef.current = engine;
    return () => { engine.destroy(); engineRef.current = null; };
  }, [expand, refreshSelection]);

  // Push visibility filters into the engine whenever they change.
  useEffect(() => {
    engineRef.current?.setFilter((node) => types.has(node.type) && (node.type !== 'DrugInteraction' || severities.has(node.severity)));
  }, [types, severities]);

  useImperativeHandle(ref, () => ({
    setData(data, anchors) { engineRef.current.setData(data, anchors); refreshSelection(); },
    clear() { engineRef.current.clear(); engineRef.current.applyFilter(); setMessage(''); refreshSelection(); },
    has: (id) => !!engineRef.current?.nodes.has(id),
    isEmpty: () => !engineRef.current?.nodes.size,
    select(id) { engineRef.current.select(id, true); refreshSelection(); },
    focus: (id) => engineRef.current.focus(id),
    expand,
    async show(id) {
      if (!engineRef.current.nodes.has(id)) await expand(id);
      engineRef.current.select(id, true);
      engineRef.current.focus(id);
      refreshSelection();
    },
    setMessage,
  }), [expand, refreshSelection]);

  const toggle = (setter, value) => setter((prev) => {
    const next = new Set(prev);
    if (next.has(value)) next.delete(value); else next.add(value);
    return next;
  });

  const engine = () => engineRef.current;
  const statsText = stats.nodes ? `${stats.visible}/${stats.nodes} nodes visible · ${stats.edges} edges` : '';
  const statusText = [statsText, message].filter(Boolean).join(' — ');

  return (
    <section className="panel graph-panel" aria-labelledby="graph-title">
      <div className="graph-head">
        <h2 id="graph-title">Knowledge graph</h2>
        <div className="toolbar" role="toolbar" aria-label="Graph controls">
          <button className="icon-btn" type="button" title="Zoom in" aria-label="Zoom in" onClick={() => engine().zoomBy(1.25)}>+</button>
          <button className="icon-btn" type="button" title="Zoom out" aria-label="Zoom out" onClick={() => engine().zoomBy(0.8)}>−</button>
          <button className="icon-btn" type="button" title="Fit to view" aria-label="Fit to view" onClick={() => engine().fit()}>⤢</button>
          <button className="btn small" type="button" disabled={!selection.id} title="Load neighbours of the selected node"
            onClick={() => selection.id && expand(selection.id)}>Expand selected</button>
          <button className="btn small" type="button" disabled={!selection.canCollapse}
            title="Remove nodes added by expanding the selected node"
            onClick={() => {
              if (!selection.id) return;
              const removed = engine().collapse(selection.id);
              setMessage(`Collapsed ${removed} node(s).`);
              refreshSelection();
            }}>Collapse</button>
          <button className="btn small ghost" type="button" title="Return to the check subgraph"
            onClick={() => { onReset?.(); refreshSelection(); }}>Reset</button>
        </div>
      </div>
      <details className="filters" open>
        <summary>Filters &amp; legend</summary>
        <div className="filter-grid">
          <fieldset>
            <legend>Node types</legend>
            <div className="checks">
              {NODE_TYPES.map((type) => (
                <label key={type} className="check">
                  <input type="checkbox" checked={types.has(type)} onChange={() => toggle(setTypes, type)} />
                  <span className="swatch" style={{ background: STYLE[type].color }} />{TYPE_LABEL[type]}
                </label>
              ))}
            </div>
          </fieldset>
          <fieldset>
            <legend>Source severity (interaction nodes)</legend>
            <div className="checks">
              {SEVERITIES.map((sev) => (
                <label key={sev} className="check">
                  <input type="checkbox" checked={severities.has(sev)} onChange={() => toggle(setSeverities, sev)} />
                  <span className="swatch" style={{ background: SEVERITY_COLOR[sev] }} />{sev}
                </label>
              ))}
            </div>
          </fieldset>
          <fieldset>
            <legend>Expansion</legend>
            <label className="check">
              <input type="checkbox" checked={skipMentions} onChange={(e) => setSkipMentions(e.target.checked)} /> Skip lexical study mentions
            </label>
            <label className="check">
              <input type="checkbox" checked={includeSources} onChange={(e) => setIncludeSources(e.target.checked)} /> Include data-source hubs
            </label>
            <label className="check">Per relation limit
              <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
                {[10, 25, 60, 150].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
          </fieldset>
        </div>
        <p className="legend-edges">
          <span className="edge-sample solid" /> structural / source-reported
          <span className="edge-sample dashed" /> candidate study evidence (pending review)
          <span className="edge-sample dotted" /> lexical study mention
        </p>
      </details>
      <div className="graph-wrap">
        <svg ref={svgRef} id="graph" role="img"
          aria-label="Interactive knowledge graph. Drag to pan, scroll to zoom, click a node for details, double-click to expand." />
        <div className="graph-empty" hidden={stats.nodes > 0}>
          <p>Run a check, or pick a medication, to load its neighbourhood.</p>
          <p className="hint">Only the relevant neighbourhood is loaded. Scroll to zoom · drag background to pan · click for details · double-click to expand.</p>
        </div>
        <div className="graph-status" aria-live="polite">{statusText}</div>
      </div>
    </section>
  );
}

