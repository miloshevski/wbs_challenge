const PAGES = [
  { id: 'explorer', href: '/', label: 'Interaction explorer' },
  { id: 'gnn', href: '/gnn.html', label: 'Severity model (GNN)' },
];

export default function Header({ active = 'explorer', title = 'Medication KG Explorer',
  subtitle = 'North Macedonia registry · DDInter 2.0 downloads · ClinicalTrials.gov snapshot', children }) {
  return (
    <header className="topbar">
      <div className="brand">
        <span className="logo" aria-hidden="true">⬡</span>
        <div>
          <h1>{title}</h1>
          <p className="sub">{subtitle}</p>
          <nav className="page-nav" aria-label="Pages">
            {PAGES.map((page) => (
              <a key={page.id} href={page.href} aria-current={page.id === active ? 'page' : undefined}>{page.label}</a>
            ))}
          </nav>
        </div>
      </div>
      <p className="disclaimer" role="note">
        {children ?? (
          <>
            <strong>Research prototype — not clinical advice.</strong>{' '}
            Missing mappings or missing interaction records are <em>unknown</em>, never “safe”.{' '}
            Study links are candidates pending review.
          </>
        )}
      </p>
    </header>
  );
}
