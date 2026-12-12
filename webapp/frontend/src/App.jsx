import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import CheckPanel from './components/CheckPanel.jsx';
import DetailsPanel from './components/DetailsPanel.jsx';
import Footer from './components/Footer.jsx';
import GraphPanel from './components/GraphPanel.jsx';
import Header from './components/Header.jsx';
import { api, entityForNode } from './lib/api.js';
import { ExplorerContext } from './lib/context.js';

const MAX_CURRENT = 25;
const EXAMPLE = { proposed: 'MKROW000172', current: ['MKROW000517'] };
// Captured before any render so writing the hash for an empty selection cannot erase a shared link.
const INITIAL_HASH = typeof window === 'undefined' ? '' : window.location.hash;

function parseHash(hash) {
  const params = new URLSearchParams(hash.replace(/^#/, ''));
  return { proposed: params.get('proposed'), current: (params.get('current') || '').split(',').filter(Boolean) };
}

export default function App() {
  const [current, setCurrent] = useState([]);
  const [proposed, setProposedState] = useState(null);
  const [check, setCheck] = useState({ status: 'idle' });
  const [target, setTarget] = useState(null);
  const [hood, setHood] = useState(null);
  const graphRef = useRef(null);
  const checkGraphRef = useRef(null); // { graph, anchors } of the latest check
  const selectionRef = useRef({ current, proposed });
  selectionRef.current = { current, proposed };
  const hashReady = useRef(false);

  // ----- selection ----------------------------------------------------------------
  const addCurrent = useCallback((product) => {
    const { current: list, proposed: prop } = selectionRef.current;
    if (prop?.product_id === product.product_id || list.some((p) => p.product_id === product.product_id)) return;
    if (list.length >= MAX_CURRENT) { window.alert(`At most ${MAX_CURRENT} current medications.`); return; }
    setCurrent((prev) => [...prev, product]);
  }, []);
  const setProposed = useCallback((product) => {
    setCurrent((prev) => prev.filter((p) => p.product_id !== product.product_id));
    setProposedState(product);
  }, []);
  const removeCurrent = useCallback((id) => setCurrent((prev) => prev.filter((p) => p.product_id !== id)), []);
  const clearProposed = useCallback(() => setProposedState(null), []);

  // ----- details and graph ----------------------------------------------------------
  const openEntity = useCallback((kind, key, graphId) => setTarget({ kind, key, graphId }), []);
  const showInGraph = useCallback((graphId) => graphRef.current?.show(graphId), []);
  const expandInGraph = useCallback(async (graphId, options) => {
    await graphRef.current?.expand(graphId, options);
    if (!options?.more) graphRef.current?.focus(graphId);
  }, []);
  const onNodeSelect = useCallback((node) => setTarget(entityForNode(node)), []);
  const onDetailsLoaded = useCallback((loaded, data) => {
    const graph = graphRef.current;
    const graphId = data.graph_id || loaded.graphId;
    if (!graph || !graphId) return;
    if (graph.has(graphId)) graph.select(graphId);
    else if (graph.isEmpty() && loaded.kind === 'product') graph.show(graphId);
  }, []);
  const resetGraph = useCallback(() => {
    const graph = graphRef.current;
    if (checkGraphRef.current) {
      graph.setData(checkGraphRef.current.graph, checkGraphRef.current.anchors);
      graph.setMessage('Showing the check subgraph.');
    } else {
      graph.clear();
    }
  }, []);

  // ----- check ----------------------------------------------------------------------
  const runCheck = useCallback(async (selection = selectionRef.current) => {
    const { current: list, proposed: prop } = selection;
    if (!prop || !list.length) return;
    setCheck({ status: 'loading' });
    try {
      const result = await api('/api/check', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ proposed: prop.product_id, current: list.map((p) => p.product_id) }),
      });
      setCheck({ status: 'ready', result });
      const anchors = new Set(Object.keys(result.products).map((id) => 'product:' + id));
      checkGraphRef.current = result.graph ? { graph: result.graph, anchors } : null;
      if (result.graph) {
        graphRef.current.setData(result.graph, anchors);
        graphRef.current.setMessage('Check subgraph: selected products, their ingredients, mapped DDInter drugs, reported interactions and candidate studies.');
      }
      openEntity('product', result.proposed);
    } catch (error) {
      setCheck({ status: 'error', error: `Check failed: ${error.message}` });
    }
  }, [openEntity]);

  const loadSelection = useCallback(async ({ proposed: proposedId, current: currentIds }, run) => {
    const fetchProduct = async (id) => (await api(`/api/product/${encodeURIComponent(id)}`)).product;
    try {
      const ids = currentIds.filter((id) => id !== proposedId);
      const [prop, ...list] = await Promise.all([proposedId ? fetchProduct(proposedId) : null, ...ids.map(fetchProduct)]);
      setProposedState(prop);
      setCurrent(list);
      if (run && prop && list.length) runCheck({ proposed: prop, current: list });
    } catch (error) {
      setCheck({ status: 'error', error: `Could not restore selection: ${error.message}` });
    }
  }, [runCheck]);

  const clearAll = useCallback(() => {
    setCurrent([]); setProposedState(null); setCheck({ status: 'idle' }); setTarget(null); setHood(null);
    checkGraphRef.current = null;
    graphRef.current?.clear();
  }, []);

  // ----- URL hash: #proposed=MKROW…&current=MKROW…,MKROW… ----------------------------------
  useEffect(() => {
    if (!hashReady.current) return;
    const params = new URLSearchParams();
    if (proposed) params.set('proposed', proposed.product_id);
    if (current.length) params.set('current', current.map((p) => p.product_id).join(','));
    const hash = params.toString();
    window.history.replaceState(null, '', hash ? `#${hash}` : window.location.pathname);
  }, [current, proposed]);

  useEffect(() => {
    const initial = parseHash(INITIAL_HASH);
    if (initial.proposed || initial.current.length) loadSelection(initial, true);
    hashReady.current = true;
    const onHashChange = () => {
      const next = parseHash(window.location.hash);
      if (next.proposed || next.current.length) loadSelection(next, true);
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, [loadSelection]);

  const context = useMemo(() => ({
    openEntity, showInGraph, expandInGraph, addCurrent, setProposed, removeCurrent, clearProposed,
  }), [openEntity, showInGraph, expandInGraph, addCurrent, setProposed, removeCurrent, clearProposed]);

  return (
    <ExplorerContext value={context}>
      <Header />
      <main className="layout">
        <CheckPanel current={current} proposed={proposed} check={check}
          onRun={() => runCheck()} onClear={clearAll} onExample={() => loadSelection(EXAMPLE, true)} />
        <GraphPanel ref={graphRef} onNodeSelect={onNodeSelect} onExpanded={setHood} onReset={resetGraph} />
        <DetailsPanel target={target} hood={hood} onLoaded={onDetailsLoaded} />
      </main>
      <Footer />
    </ExplorerContext>
  );
}
