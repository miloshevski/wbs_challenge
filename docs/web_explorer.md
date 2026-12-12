# Web explorer

A local browser UI over the medication knowledge graph. It is a research
prototype for inspecting source records, not a clinical decision tool.

## Run

Requires the built graph (`make graph`) or an imported v2 data bundle.

```bash
make serve                 # http://127.0.0.1:8765/
make serve PORT=9000
.venv/bin/python -m webapp.server --host 127.0.0.1 --port 8765
```

The backend uses only the Python standard library. At startup it verifies the
`data/processed/knowledge_graph/` parts against `manifest.json` (about one
second; `--skip-checksums` disables this) and opens
`data/intermediate/medication_kg.sqlite` read-only for every request. The UI
uses no external scripts, fonts or CDNs. It binds to localhost by default.

## Frontend (React + Vite)

The UI source is in `webapp/frontend/` (React 19, Vite). The production build is
written to `webapp/static/` and committed, so `make serve` works without Node.js.
Rebuild after changing the frontend:

```bash
cd webapp/frontend
npm ci
npm run build      # writes ../static/ (index.html + hashed assets)
npm run dev        # http://localhost:5173/, proxies /api to a running `make serve`
```

Layout: `src/App.jsx` holds selection/check state and URL-hash sync;
`src/components/` contains the check panel, results, graph panel and details
panel; `src/graph/KGGraph.js` is the dependency-free SVG force-graph engine that
`GraphPanel` drives imperatively; `src/styles.css` is the shared stylesheet.

A check can be bookmarked or shared as a URL hash, for example
`http://127.0.0.1:8765/#proposed=MKROW000172&current=MKROW000517`.

## What the UI shows

- **Inputs:** search registry products by Latin/Cyrillic name, ingredient text,
  ATC code, EAN or `MKROW` ID. Choose up to 25 current medications and one
  proposed medication.
- **Results:** the proposed product is checked against each current product.
  Each pair has one of four statuses:

  | Status | Meaning |
  | --- | --- |
  | `source_reported` | At least one DDInter record exists for a mapped ingredient pair. Severity is the source label (Major/Moderate/Minor/Unknown). |
  | `no_record_in_downloaded_sources` | Both products are completely mapped and no record exists in the downloaded CSVs. This is **unknown coverage**, not safety. |
  | `no_record_coverage_incomplete` | No record for the mapped ingredients, but some components are unmapped and were not checked. |
  | `not_assessable` | At least one product has no accepted ingredient mapping. |

  Coverage gaps (unmapped/ambiguous components, unparsed descriptions, unclear
  route context) and shared DDInter identities (possible duplication) are shown
  per pair. Pairs already present among current medications are listed
  separately.
- **Study evidence:** candidate studies are displayed in dashed grey boxes and
  dashed graph edges, labelled *pending review*. They show the link basis,
  shared fields/arms and study-level PK outcome indices (not pair-specific).
  They never change the source severity or count as confirmation.
- **Model signals (optional):** when `make risk` has been run, each pair also
  shows a dotted blue *model estimate* box with side-effect-profile signals per
  ingredient pair (percentile among scored registry pairs, Major-likeness,
  shared risk categories and the strongest drivers), plus the drug-disjoint
  evaluation metrics. They are kept apart from source records and never change
  a pair's status. Missing or low signals are not safety. Interaction details
  show the same box. See [interaction_risk.md](interaction_risk.md).
- **Graph:** a check loads only its subgraph: the selected products, their
  ingredients, mapped DDInter drugs, reported interactions and candidate
  studies. Scroll to zoom, drag the background to pan, drag nodes to pin them,
  click to select and double-click (or **Expand selected**, or Shift+Enter) to
  load a node's neighbours. Expansion is capped per relation type, sorted by
  severity, and reports `shown/total`, with a **load more** link in the details
  panel. **Collapse** removes nodes added by expanding the selected node.
  Filters hide node types and interaction severities. Data-source hubs and
  lexical study mentions can be excluded from expansion.
- **Details:** product registry fields and ingredient mapping evidence; DDInter
  drug mapped products and local severity counts; interaction provenance and
  candidate studies; study summary, arms, outcomes, candidate pair links and
  every drug mention with its JSON field pointer and zero-based end-exclusive
  offsets. Source links point to the online registry overview, DDInter download
  and terms pages, and ClinicalTrials.gov study pages. `MKROW` IDs are local row
  IDs, not online registry IDs, so no per-product registry link is generated.

## API

All endpoints are read-only JSON.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Table and graph counts, interpretation and source links |
| `GET /api/search?q=TEXT&limit=20` | Product search (casefolded, Cyrillic-aware) |
| `POST /api/check` `{"proposed": ID, "current": [IDs]}` | Interaction check with pair statuses, coverage gaps and subgraph |
| `GET /api/check?proposed=ID&current=ID,ID` | Same as above |
| `GET /api/product/MKROW…` | Product, components, mapping candidates and gaps |
| `GET /api/drug/DDInter…` | DDInter drug, mapped products and local severity counts |
| `GET /api/interaction/PAIR_OR_INTERACTION_ID` | Interaction record and candidate studies |
| `GET /api/study/NCT…` | Study summary, mentions and candidate pair links |
| `GET /api/node/GRAPH_ID` | Raw graph node attributes and degree by relation |
| `GET /api/neighborhood/GRAPH_ID?limit=&severities=&edge_types=&node_types=&include_sources=` | Capped one-hop neighbourhood |
| `GET /api/gnn/status` | Whether the severity model is loaded, coverage and held-out metrics |
| `GET /api/gnn/brands?q=TEXT&limit=20` | Search brands in the challenge release only |
| `GET /api/gnn/predict?a=MKROW…&b=MKROW…` | Predicted severity class, class probabilities, pair status and context |

`make test` includes backend tests using a synthetic database and graph
(`tests/test_webapp.py`), and a tiny synthetic release and model
(`tests/test_gnn_webapp.py`, skipped when PyTorch is not installed).

## Severity model page (`/gnn.html`)

A second page, linked from the header, lets you pick two medicines and see
the challenge GraphSAGE reference's prediction (`docs/challenge_spec.md`).

- **Requirements:** PyTorch from `requirements-gnn.txt` and a trained model
  (`make challenge-gnn`, which writes
  `data/challenge/v1/reference/gnn_model.pt`). Without them the page explains
  why predictions are unavailable, and the explorer works as before.
- **Coverage:** only brands in the challenge release can be chosen. That means
  single-ingredient, systemic, fully mapped products of drugs whose DDInter
  listing is complete: 1,813 brands of 245 drugs. Other medicines, for example
  many CNS drugs, are reported as not covered.
- **What it shows:**
  - the predicted class and the probability of each class (mean of the seed
    ensemble), with a warning when the seeds disagree;
  - the pair status: *training pair* (its public label is shown), *held-out
    test pair* (the label stays hidden; the server never reads it) or
    *unseen pair*;
  - each drug's ATC codes and training interaction count, plus shared
    training neighbours;
  - the model's held-out private macro-F1 per class.

  Two brands of the same ingredient are reported as possible duplication,
  without a prediction.
- **Safety:** predictions are model estimates. `None documented` means no
  record in the source, never "safe".
- **Shareable links:** a selection is stored in the URL, e.g.
  `/gnn.html#a=MKROW004405&b=MKROW005648`.

To serve the page from another checkout or worktree while reading data from
the main checkout:

```bash
.venv/bin/python -m webapp.server --port 8766 --data-root /path/to/main/checkout
```
