export default function Header() {
  return (
    <header className="topbar">
      <div className="brand">
        <span className="logo" aria-hidden="true">⬡</span>
        <div>
          <h1>Medication KG Explorer</h1>
          <p className="sub">North Macedonia registry · DDInter 2.0 downloads · ClinicalTrials.gov snapshot</p>
        </div>
      </div>
      <p className="disclaimer" role="note">
        <strong>Research prototype — not clinical advice.</strong>{' '}
        Missing mappings or missing interaction records are <em>unknown</em>, never “safe”.{' '}
        Study links are candidates pending review.
      </p>
    </header>
  );
}
