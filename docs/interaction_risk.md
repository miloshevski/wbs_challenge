# Side-effect-based interaction-risk baseline

A research baseline that estimates which drug pairs look like documented
interactions, and which documented interactions look like `Major` ones, from
each drug's **label side-effect profile**. Outputs are model-estimated
signals. They are not documented interactions, not probabilities of harm, and a
low score never means a combination is safe.

## Run

```bash
make onsides   # download OnSIDES v3.1.1 (85 MB) into data/raw/onsides/
make risk      # build profiles, evaluate, score registry pairs (~3 minutes)
.venv/bin/python scripts/check_interaction_risk.py MKROW000172 MKROW000517
```

`make risk` needs `make graph` outputs (DDInter pairs and registry mappings). It
calls the NLM RxNav API once per unmatched DDInter name and caches the answers in
`data/raw/rxnav/rxcui_exact_name.json`. Use
`.venv/bin/python -m scripts.build_interaction_risk --offline` to reuse that cache.

## Dataset choice

| Dataset | What it adds | Licence | Decision |
| --- | --- | --- | --- |
| **OnSIDES v3.1.1** (Tatonetti lab, April 2026) | 7.1M label drug–effect pairs, 4,097 ingredients, US/EU/UK/JP labels, with adverse-reaction, boxed-warning and warnings/precautions sections | CC BY 4.0 data, MIT code | **Used** for drug profiles; much newer and broader than SIDER 4.1 (2015) |
| SIDER 4.1 | Older label side effects and frequencies | CC BY-SA 4.0 associations | Kept for the existing frequency work; superseded here |
| TWOSIDES / nSIDES | Pair-level FAERS adverse-event signals (≈59k pairs) | No licence stated on the download page; 738 MB; lab notes it is out of date | Not used. Best candidate for pair-level outcomes once its licence is clarified |
| Enzyme-resolved DDI dataset (Zenodo) | Enzyme/transporter mechanisms for about 1,900 pairs | CC BY-NC-SA 4.0 | Candidate for pharmacokinetic features |
| DrugBank | Mechanisms, enzymes, targets | Restrictive academic licence | Not used |

Sources:
- [OnSIDES](https://github.com/tatonetti-lab/onsides) (Belloni, Tatonetti et al., *Med* 2025, doi:10.1016/j.medj.2025.100642)
- [OffSIDES and TwoSIDES](https://tatonettilab.org/offsides/)
- [Zenodo enzyme-resolved DDI dataset](https://zenodo.org/records/24542538)
- [RxNav API](https://rxnav.nlm.nih.gov/)

## Method

1. **Profiles.** Only OnSIDES labels whose products contain exactly one RxNorm
   ingredient are used, because combination labels cannot be attributed to one
   ingredient. For each ingredient and MedDRA term, `support` is the share of
   that ingredient's labels that list the term. A term belongs to the profile
   when its support is at least 20%. The section (AR/BW/WP) flags are kept.
2. **Identity.** A DDInter entity maps to an OnSIDES ingredient by complete
   case-insensitive name equality. Otherwise it maps through an NLM RxNav
   exact-name lookup (`search=0`, no approximate matching) that returns exactly
   one RxCUI present in OnSIDES (for example salbutamol → albuterol). The
   following are rejected:
   - route-specific DDInter variants;
   - ambiguous results;
   - ingredients claimed by two DDInter entities.

   Rejections are recorded in `data/processed/onsides_ddinter_mapping.csv`.
3. **Pair features** (all interpretable):
   - profile sizes (control);
   - Jaccard and cosine profile similarity;
   - counts of effects shared in boxed warnings and in warnings/precautions;
   - for each curated pharmacodynamic category in `config/risk_categories.json`
     (bleeding, QT prolongation, serotonin toxicity, CNS/respiratory depression,
     hypotension, bradycardia, potassium, glucose, kidney, liver, marrow,
     seizures, muscle, anticholinergic, acidosis), the smaller of the two drugs'
     category support.
4. **Labels.**
   - *Documented interaction*: a pair present in the DDInter download versus
     an unlabeled pair. The universe is restricted to pairs where at least one
     drug has a complete download listing, meaning all of its pairs appear in
     a single ATC-group file. This is a heuristic for "its own group file was
     downloaded".
   - *Severity*: `Major` versus `Moderate`/`Minor` among documented pairs.
     `Unknown` severities are excluded.
5. **Model.** L2-regularised logistic regression (NumPy, IRLS) on standardised
   features. Training uses class balancing, and unlabeled pairs are subsampled
   3:1 only during training.
6. **Evaluation.** 5-fold cross-validation, disjoint by drug. Models train on
   pairs where both drugs are outside the test fold. Test pairs are reported as
   *one-new* (one unseen drug) and *both-new* (both unseen). This avoids
   leakage through shared ingredients. The `size_only` model is the control for
   drug popularity and label length.

## Current results

Measured values are in `reports/interaction_risk_summary.json` and
`reports/interaction_risk_report.md`. In the first run:

- **Mapping:** 1,163 DDInter drugs got profiles (1,121 by exact name, 42 via
  RxNav). 413 of the 505 registry-mapped drugs have profiles.
- **Universe:** 518,623 pairs, of which 94,042 are documented.
- **Documented interaction:** AUROC 0.60 / AP 0.27 for unseen drugs, versus
  0.56 / 0.22 for `size_only`; the base rate is 0.18.
- **Major vs Moderate/Minor:** AUROC 0.64 / AP 0.34, versus 0.60 / 0.28 for
  `size_only`; the base rate is 0.22.
- **Strongest features:** shared CNS/respiratory depression, myelosuppression,
  QT prolongation, warnings/precautions overlap and liver toxicity. For
  severity, QT prolongation, liver toxicity, bleeding and serotonin toxicity
  weigh most.
- **Undocumented registry pairs:** the highest-scoring ones include well-known
  interactions absent from the partial download, such as SSRI combinations,
  tramadol with SSRIs/SNRIs, two NSAIDs, and fluoroquinolone pairs (QT).
  Because the download lacks some ATC groups, such pairs are review
  candidates, not discoveries.

The signal is modest. Side effects alone do not capture pharmacokinetic
interactions, which are a large share of DDIs.

## Outputs

| File | Content |
| --- | --- |
| `data/intermediate/interaction_risk.sqlite` | Mapping, profiles, registry pair signals, coefficients |
| `data/processed/interaction_risk_registry_pairs.csv.gz` | All 85k scored registry drug pairs with documented status, signal, percentile, `major_if_interacting`, shared categories and top contributing features |
| `data/previews/interaction_risk_undocumented_top.csv` | Top 1,000 undocumented pairs for review |
| `reports/interaction_risk_summary.json`, `reports/interaction_risk_report.md` | Metrics, coefficients, limitations |
| `reports/onsides_sources.json` | OnSIDES archive checksum and members |

## Limitations and next steps

- **No true negatives.** DDInter absences are unknown, so scores rank pairs
  rather than estimate absolute risk.
- **Missing mechanisms.** Add enzyme/transporter features (Zenodo dataset,
  CYP450 substrate data) to cover pharmacokinetic interactions.
- **Pair-level outcomes.** Add TWOSIDES or an own disproportionality analysis
  of openFDA FAERS once licensing is settled.
- **Exposure not modelled.** Label effects ignore dose, route, duration and
  patient factors. Route-specific products have no profile.
- **Not for clinical use.** Keep model signals visually separate from
  source-reported interactions in any UI and require expert review.
