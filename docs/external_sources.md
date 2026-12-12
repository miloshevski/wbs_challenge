# Additional public sources

These downloads fill the gaps in mapping, mechanisms, pair-level outcomes and
local labelling. Everything stays under `data/raw/` (ignored by Git), and every
script resumes from its cache.

| Source | Script | Contents | Licence / terms |
| --- | --- | --- | --- |
| FDA DDI tables | `scripts/download_open_sources.py fda_ddi_tables` | CYP and transporter substrates, inhibitors and inducers (index and clinical examples) | US Government work |
| Zenodo enzyme-resolved DDI v2.4.0 | `... zenodo_enzyme` | 1,900 DDInter pairs with enzyme/transporter mechanisms and 3,072 enzyme attributions | CC BY-NC-SA 4.0 |
| TWOSIDES | `... twosides` | FAERS drug-pair adverse-event signals (PRR, counts), RxNorm IDs | No licence stated: local research use only, do not redistribute |
| OnSIDES v3.1.1 | `scripts/download_onsides.py` | Label side effects (see [interaction_risk.md](interaction_risk.md)) | CC BY 4.0 |
| NLM RxNav | `scripts/download_rxnav.py` | Exact-name RxCUIs, term types, related ingredient (IN) / salt (PIN) / multi-ingredient (MIN) concepts for every registry ingredient and DDInter name | NLM RxNav terms of service |
| North Macedonia register | `scripts/download_mk_registry.py [list details documents]` | Current online register list, detail pages, patient leaflets and summary/report PDFs | Public government pages; dataset licence not stated |

Load the downloads into one queryable database:

```bash
.venv/bin/python -m scripts.prepare_external_sources   # -> data/intermediate/external_sources.sqlite
```

The loader matches drugs to DDInter in three ways and never fuzzy-matches:
- DDInter name equality;
- the accepted OnSIDES/RxNorm mapping from `make risk`;
- a cached NLM exact-name lookup that leads to that mapping.

Unmatched rows are kept with `identity_method=unmatched`. Measured counts are in
`reports/external_sources_summary.json`, `reports/rxnav_summary.json`,
`reports/open_sources_manifest.json` and `reports/mk_registry_manifest.json`.

## What each source fixes

- **RxNav IN/PIN relations.** RxNorm's own salt-to-ingredient links (e.g.
  `metoprolol tartrate` PIN → `metoprolol` IN) give a sourced alternative to
  salt stripping. They are stored for review only. Using them to accept
  mappings changes the project rule in `CLAUDE.md` and needs an explicit
  decision.
- **FDA and Zenodo tables.** They supply pharmacokinetic mechanism features,
  such as a strong CYP3A inhibitor combined with a sensitive CYP3A substrate,
  that label side effects cannot capture.
- **TWOSIDES.** Pair-level outcome signals from spontaneous reports. They are
  confounded and disproportionality-based. Use them as features or review
  hints, never as proof.
- **Register documents.** Macedonian leaflets and summaries hold local
  interaction text. Online register IDs are linked to the local snapshot by
  EAN, which is still to be done. They are not the `MKROW` IDs.

## What could not be downloaded here

- **DDInter per-drug interaction lists.** The site has an interaction endpoint
  per drug that includes mechanism flags. Bulk requests to it were blocked by
  this session's automated permission policy, so they were not made. DDInter's
  terms allow personal, non-commercial and scholarly downloads. Options:
  - ask the DDInter team for a full export with mechanism and management text;
  - or explicitly allow that request pattern and rerun.
- **DrugBank** needs an account and licence agreement.
- **openFDA FAERS bulk files** are hundreds of GB. TWOSIDES is the practical
  pre-computed alternative.
