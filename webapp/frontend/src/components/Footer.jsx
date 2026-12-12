import { useEffect, useState } from 'react';
import { api } from '../lib/api.js';

function describe(health) {
  const c = health.counts;
  return `${c.products.toLocaleString()} registry products · ${c.drugs.toLocaleString()} DDInter drugs · `
    + `${c.registry_interactions.toLocaleString()} locally mapped interaction pairs · ${c.studies.toLocaleString()} studies · `
    + `${c.study_pair_evidence} candidate study/pair links (all pending)`
    + (health.graph ? ` · graph ${health.graph.nodes.toLocaleString()} nodes` : '');
}

export default function Footer() {
  const [info, setInfo] = useState('Loading dataset summary…');
  useEffect(() => {
    let cancelled = false;
    api('/api/health')
      .then((health) => { if (!cancelled) setInfo(describe(health)); })
      .catch((error) => { if (!cancelled) setInfo(`Backend unavailable: ${error.message}`); });
    return () => { cancelled = true; };
  }, []);
  return (
    <footer className="foot">
      <span>{info}</span>
      <span>Sources: <a href="https://ddinter2.scbdd.com/download/" target="_blank" rel="noopener">DDInter 2.0</a> (CC BY-NC-SA 4.0) ·{' '}
        <a href="https://clinicaltrials.gov/" target="_blank" rel="noopener">ClinicalTrials.gov</a> ·{' '}
        <a href="https://lekovi.zdravstvo.gov.mk/drugsregister/overview" target="_blank" rel="noopener">MK registry</a></span>
    </footer>
  );
}
