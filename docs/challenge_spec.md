# Challenge specification (draft v0.1)

**Predicting the source-reported severity of interactions between medicines
registered in North Macedonia**

Status: draft for review. Counts are from release `v1`, built by
`scripts/build_challenge_dataset.py` (seed 20261212). The audit is in
`reports/challenge_dataset_audit.json`. Items marked **DECISION** need an
owner's choice before release.

---

## 1. Task

Participants receive two medicines from the North Macedonian register,
identified by brand name, and predict the severity class of their documented
interaction:

| Class | Meaning |
| --- | --- |
| `major` | The source reports a major interaction |
| `moderate` | The source reports a moderate interaction |
| `minor` | The source reports a minor interaction |
| `none_documented` | No interaction record exists in the reference source for this pair, although both drugs are comprehensively covered there |

> **Safety statement (must appear in the task text).** `none_documented`
> means *no record was found in the reference source*. It does not mean the
> combination is safe. Predictions from this challenge are research outputs.
> They must not be used for prescribing, dispensing or any patient-specific
> decision.

### Why this is a link-prediction task

Drugs (active ingredients) are nodes and documented interactions are typed
edges. Each test pair joins two drugs that both appear in the training graph,
but the pair itself never appears in any public file. A lookup table of
training interactions therefore cannot answer the test. A model must
generalise from structure (shared neighbours, drug classes) and from drug
attributes such as ATC codes.

### Preferred technology

Graph neural networks (GNNs) are the preferred technology because the task is
missing-link prediction on a drug graph. The reference solution is a small GNN
(Section 8). Participants may use any method, offline (Section 7): feature-based
machine learning, knowledge-graph rules, embeddings or hybrids. Feature models
built on graph-derived features can be competitive. The challenge does not
claim that GNNs are superior, only that they suit the problem.

---

## 2. Data sources and licences

| Source | Use in the challenge | Licence |
| --- | --- | --- |
| North Macedonia medicines register (supplied snapshot, 5,836 rows) | Brand → active ingredient → ATC code | **DECISION / risk:** upstream licence not yet confirmed with the Ministry of Health / MALMED |
| DDInter 2.0 bulk downloads | Interaction severity labels | CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike) |
| Project ingredient mapping (`config/ingredient_aliases.json` + documented rules) | Brand → DDInter drug identity | Released with the data under the same terms |

Consequences:

- **Licence of the released data.** The training data inherits CC BY-NC-SA 4.0.
  DCAT-AP can describe that licence, but the release is not "open data" in the
  strict sense because of the non-commercial clause. This must be stated.
- **No DrugBank.** DrugBank data is not used or redistributed.
- **Approved optional resources.** Participants may use these public files,
  shipped in the offline bundle:
  - OnSIDES v3.1.1 label side effects (CC BY 4.0);
  - FDA tables of CYP/transporter substrates, inhibitors and inducers (US
    Government work).

  Other external data is not allowed (Section 7).

---

## 3. Entities and eligibility

The challenge uses only unambiguous, systemically administered, single-ingredient
medicines, so that every brand maps to exactly one drug node:

1. Registry products with `mapping_coverage = Complete`, `route_context =
   systemic` and exactly one parsed component.
2. That component is mapped to a DDInter entity whose `source_route` is
   `unspecified`. Route-specific variants such as ophthalmic or topical are
   excluded.
3. Mapping uses complete normalised names and documented synonyms only, with no
   fuzzy matching or salt stripping (see `docs/knowledge_graph.md`).
4. **The drug is listing-complete** in the DDInter download (Section 4.2).
5. The drug can be reached through at least one brand name that maps to it
   alone. Brand names shared by two drugs are never used in test inputs.

Release v1: **1,813 brand products → 245 drug nodes**. Rules 1–3 alone would
give 3,543 brands → 426 drugs; rule 4 is what reduces it (see Section 4.2).

Combination products are excluded from v1 (**DECISION** for v2: label =
highest severity over component pairs).

---

## 4. Labels

### 4.1 Graded classes

For each unordered pair of eligible drugs present in the DDInter download, the
label is the DDInter `Level`. If a pair has several source records, the most
severe one is used (no conflicts exist in the current snapshot).

| Source level | Challenge class | Pairs (current snapshot) |
| --- | --- | --- |
| Major | `major` | 1,387 |
| Moderate | `moderate` | 3,255 |
| Minor | `minor` | 205 |
| Unknown | **excluded** from train and test | 3,485 |

`Unknown` is the source's own level and cannot be mapped to a grade, so those
pairs are removed entirely, not relabelled.

### 4.2 `none_documented`

The local DDInter download consists of eight ATC-group files and does not cover
the whole database. Many real interactions are missing from it. For example,
two SSRIs are absent because neither group file was published. Absent pairs
therefore cannot be treated as "no interaction" without a coverage control.

Rule: a pair is a `none_documented` candidate only if:
- it is absent from all downloaded files, and
- **both** drugs are *listing-complete*, meaning every downloaded record
  involving that drug appears in one ATC-group file. This is a heuristic for
  "the drug's own group file was downloaded and lists all its interactions".

Release v1: 21,558 candidate pairs. `none_documented` pairs are sampled at
**1:1 with the graded pairs** (4,847) using a fixed seed (**DECISION**: ratio).

**Why every drug must be listing-complete (rule 4 in Section 3).** In a first
build, graded pairs could involve any drug, but `none_documented` pairs could
only involve listing-complete drugs. Completeness itself then predicted the
class: the rule "both drugs complete → `none_documented`, else `moderate`"
scored macro-F1 0.38 on test, against 0.17 for the best constant guess. That is
a property of the download, not of pharmacology. Restricting every pair to
listing-complete drugs removes it: the same rule now scores 0.167, equal to the
best constant. The audit check `coverage_shortcut_uninformative` fails the
build if this shortcut ever beats the best constant by more than 0.02.
`--drug-scope all` rebuilds the larger, artifact-prone variant for comparison
only.

Known limitation, published with the data: the listing-complete heuristic and
DDInter's own coverage limits mean some `none_documented` pairs are
undocumented real interactions.

**DECISION / risk.** A complete DDInter export (requested from the DDInter
team) would remove the heuristic and the artifact where pairs are absent only
because neither drug's group file was downloaded. Until then, a model could
partly learn "both drugs belong to unpublished ATC groups". The both-complete
rule is designed to block that.

### 4.3 Final class distribution (expected)

| Class | Train | Test | Test public / private |
| --- | --- | --- | --- |
| `none_documented` | 3,878 | 969 | stratified 30 / 70 |
| `moderate` | 2,604 | 651 | |
| `major` | 1,110 | 277 | |
| `minor` | 164 | 41 | |
| **Total** | **7,756** | **1,938** (581 public, 1,357 private) | |

All 245 drugs occur in training, and every test drug has at least 3 training
pairs. `minor` has only 41 test pairs (about 29 private), so its F1 is noisy.
The bootstrap interval in Section 9 must be reported. **DECISION:** a fuller
DDInter export would raise this number.

---

## 5. Split strategy

The split is transductive: every test drug appears in training, and no test
pair appears anywhere public.

1. **Unit of splitting = unordered ingredient pair.** All brands of a drug
   collapse to one node, so a pair can never leak between splits through
   different brand names.
2. **Stratified random split** by class: 80% train, 20% test, with a fixed and
   published seed.
3. **Coverage repair.** If a test pair contains a drug with fewer than 3
   training pairs, move that pair to training and draw a replacement test pair
   of the same class. Repeat until every test drug has at least 3 training
   pairs.
4. **Test leaderboard parts.** The test set is split 30/70 (stratified) into:
   - a **public leaderboard** part, scored during the competition;
   - a **private** part, used for the final ranking.
5. **Test inputs at brand level.** For each test pair, one brand per drug is
   drawn uniformly from its eligible brands with a fixed seed. Test files
   never contain ingredient names or IDs. Participants map brands to
   ingredients using the released registry and mapping table.
6. **Leakage checks** (scripted; the build fails if any check fails):
   - no test ingredient pair appears in train;
   - no train/test overlap after brand → ingredient mapping;
   - every test drug has at least 3 training pairs;
   - class proportions are within ±1 percentage point between splits;
   - the `Unknown` pairs, which are excluded, appear in no file;
   - no duplicate or self pairs, and unique pair IDs;
   - test inputs carry only brand fields;
   - all four classes are present in test;
   - the coverage shortcut is uninformative (Section 4.2).
7. **Reproducibility.** Rebuilding with the same seed gives byte-identical
   files; `manifest.json` lists SHA-256 checksums.

---

## 6. Formats

### 6.1 Released files

| File | Public | Content |
| --- | --- | --- |
| `registry.csv` | yes | Snapshot rows for eligible products: `brand_id` (`MKROW…`), `brand_latin`, `brand_cyrillic`, `atc_code`, `pharmaceutical_form`, `strength` |
| `brand_to_drug.csv` | yes | `brand_id`, `drug_id` (DDInter ID), `drug_name`, `match_status`, `match_evidence` |
| `drugs.csv` | yes | `drug_id`, `drug_name`, `atc_codes` (pipe-separated ATC codes from the registry) |
| `train.csv` | yes | `drug_a_id`, `drug_b_id`, `drug_a_name`, `drug_b_name`, `severity` |
| `test_input.jsonl` | yes | Brand-level pairs without labels |
| `test_labels.csv` | **no** | `pair_id`, `severity`, `leaderboard` (`public` / `private`) |
| `sample_submission.jsonl` | yes | Valid submission predicting `moderate` everywhere |

The pair order inside a row is irrelevant; IDs are written in sorted order.

### 6.2 Input (one JSON object per line)

```json
{"pair_id": "p00001", "drug_a": "VOTUBIA", "drug_b": "TRAJENTA", "brand_a_id": "MKROW001094", "brand_b_id": "MKROW005141"}
```

`drug_a` and `drug_b` are Latin brand names. `brand_a_id` and `brand_b_id`
identify the exact registry row, because one brand name can have several
strengths or forms.

### 6.3 Output (one JSON object per line, same `pair_id`s)

```json
{"pair_id": "p00001", "severity": "major"}
```

Validation rules:
- every test `pair_id` appears exactly once;
- `severity` is one of the four classes, lower case;
- any other key is ignored.

Invalid submissions score 0 and are not ranked.

### 6.4 Solved example (illustrative, from training data)

| Step | Value |
| --- | --- |
| Input | `{"pair_id": "ex1", "drug_a": "AKTIFEN", "drug_b": "ASPIRIN", "brand_a_id": "MKROW000172", "brand_b_id": "MKROW000517"}` |
| Brand → drug | AKTIFEN → `DDInter900` Ibuprofen; ASPIRIN → `DDInter20` Acetylsalicylic acid |
| Training evidence | DDInter lists Acetylsalicylic acid ↔ Ibuprofen as **Major** |
| Output | `{"pair_id": "ex1", "severity": "major"}` |

This pair is shown only to illustrate the format and is part of training. Test
pairs are, by construction, never in `train.csv`.

---

## 7. Rules: why lookup is not possible

DDInter is publicly accessible, so test labels could be looked up online. The
challenge therefore runs as an **offline code competition**:

- **Code, not predictions.** Teams submit code plus a container definition, not
  prediction files.
- **Offline run.** The organisers run submissions without network access, given
  only the released files and the approved optional resources (Section 2).
- **Limits.** CPU only, 8 GB RAM, 60 minutes wall time (**DECISION**).
- **Banned data.** Hard-coded external interaction data (DDInter, DrugBank,
  drugs.com, label text, LLM-generated interaction lists) is prohibited.
  Winning code is reviewed and must be reproducible from the released data with
  a fixed seed.
- **LLMs.** They may be used offline only, and only with models whose weights
  ship in the container. Their outputs are subject to the same no-lookup rule.

### 7.1 Container interface (course rules §2.4)

Every solution, including the reference, is a Docker image that reads the
inputs and writes predictions:

| Item | Contract |
| --- | --- |
| Inputs | The public release, mounted **read-only** at `/data` (`registry.csv`, `brand_to_drug.csv`, `drugs.csv`, `train.csv`, `test_input.jsonl`). For evaluation, the organisers mount the same files; the hidden labels are never mounted. |
| Output | `/output/predictions.jsonl`, one `{"pair_id", "severity"}` object per input pair (Section 6.3). |
| Command | The image's default entrypoint, with no arguments, must produce the output. |
| Run | `docker run --rm --network none --cpus 2 --memory 8g -v <public>:/data:ro -v <out>:/output <image>`, 60 minutes wall time. |
| Scoring | `scripts/evaluate_submission.py /output/predictions.jsonl` (Section 9). |

### 7.2 Phases (course rules §2.3)

| Phase | Allowed technologies per solution | Notes |
| --- | --- | --- |
| **Pure AI** | Exactly **one** of: knowledge graphs, large language models, traditional machine learning, deep neural networks, graph neural networks, information retrieval | The approved optional resources in Section 2 are *data*, not technologies, and may be used in either phase. |
| **Hybrid AI** | **Two or more** of the technologies above, combined | Examples: knowledge-graph features + GNN; retrieval over side-effect profiles + ML classifier. |

The reference solution (Section 8) is a Pure AI solution using the preferred
technology, graph neural networks. It does not take part in the ranking. A
team's normalised score is `max(0, min(1, (s − b)/(m − b)))`, where `b` is the
reference's private macro-F1. If no solution beats `b`, every team scores 0 on
this challenge.

---

## 8. Reference solution (preferred technology)

A deliberately small model that other teams should be able to beat:

- **Graph:** undirected, 245 nodes, with message-passing edges from
  graded training pairs only. `none_documented` training pairs are used as
  supervision, not as edges.
- **Node features:** multi-hot ATC prefixes at levels 1–4, e.g. `N`, `N02`,
  `N02B`, `N02BA`, plus log degree.
- **Encoder:** 2-layer GraphSAGE with mean aggregation, hidden size 64, ReLU and
  dropout 0.2.
- **Decoder:** an MLP on `[h_a * h_b, |h_a - h_b|]`, outputting 4 classes and
  symmetric by construction.
- **Training:** class-weighted cross-entropy, Adam with learning rate 1e-2, 200
  epochs. Early stopping on a validation split carved from train only (10%,
  stratified). Results are averaged over 3 fixed seeds.
- **Fixed in advance:** the configuration is not tuned on test or leaderboard
  data, and is published with its train-only validation score.
- **Leakage control:** each epoch, graded training pairs are split 70/30
  into message edges and supervision edges, so no supervised pair sees its own
  edge during message passing. Test pairs never have one either. At
  prediction time, all graded training pairs are message edges.
- **Implementation:** `scripts/gnn_reference.py`, plain PyTorch 2.15 on CPU
  (`requirements-gnn.txt`, optional; the rest of the project does not need
  it). Runs are deterministic: a rerun gives a byte-identical submission in
  about 15 seconds.
- **Container:** `Dockerfile.reference` (Python 3.14.10, numpy 2.5.5, pandas
  3.1.2, CPU torch 2.15.0, non-root). The entrypoint is
  `scripts/gnn_container.py`; it trains the fixed ensemble from `/data` at
  start-up, so no weights ship in the image. Verified offline with
  `--network none --cpus 1 --memory 2g`: 13.6 s, predictions byte-identical
  to the reference run, private macro-F1 0.7606.

  ```bash
  docker build -f Dockerfile.reference -t wbs-severity-reference .
  docker run --rm --network none -v "$PWD/data/challenge/v1/public:/data:ro" \
    -v "$PWD/out:/output" wbs-severity-reference
  ```

### Reference result (release v1)

| Model | Validation macro-F1 (3 seeds, train-only split) | Private macro-F1 | 95% CI | Public | F1 none / minor / moderate / major |
| --- | --- | --- | --- | --- | --- |
| GraphSAGE reference | 0.715 ± 0.015 | **0.761** | 0.727–0.801 | 0.767 | 0.89 / 0.54 / 0.78 / 0.83 |
| Best classic baseline (ATC + label profile) | — | 0.598 | 0.572–0.625 | 0.590 | 0.75 / 0.26 / 0.69 / 0.69 |

The configuration above was fixed before any test score was computed and has
not been changed since. The validation score (0.715) and test score (0.761)
agree, so the test split is not unusually easy for this model.

**Degree signal (expected, not a leak).** A model using only the two drugs'
training degrees reaches macro-F1 0.386 against 0.167 for a constant guess.
Drugs with many documented interactions are more likely to have another one.
Because `none_documented` pairs are a uniform sample of *all* undocumented
pairs among eligible drugs, this reflects the real population rather than a
sampling artifact. It also partly reflects that well-studied drugs have more
documented interactions. Teams can exploit it legitimately.

**Decided (2026-12-12): keep the reference as is (option A).** The original question was whether it is beatable enough. At 0.76 the simple GNN is
well above the classic baselines, and its weakest class is `minor` (0.54).
Strong teams have room to improve through typed edges (severity-aware message
passing), approved side-effect features, ensembles and calibration of
`minor`, so the reference seems beatable. The risk is that no team beats it
and everyone scores 0. Options:
- **A — keep as is.** This is the recommendation: the configuration is plain
  and untuned.
- **B — publish a weaker reference.** For example, ATC features only without
  the degree feature, or a single seed. Choose this before release, without
  looking at test scores again.
- **Baselines reported alongside:** a majority class (`moderate`) predictor, a
  stratified random predictor, and logistic regression on ATC-pair features.
  These show where the reference stands.

---

## 9. Evaluation

**Primary metric: macro-F1** over the four classes, computed on the private test
part.

```text
F1_c = 2 · P_c · R_c / (P_c + R_c)   for c in {none_documented, minor, moderate, major}
macro-F1 = mean(F1_none_documented, F1_minor, F1_moderate, F1_major)
```

- **Class set.** The average runs over classes present in the true labels
  or in the predictions. A present class that is never predicted, or a
  predicted class that is absent, scores 0. Every v1 test part contains all
  four classes, so in practice the mean is over all four.
- **Reported with each score:** per-class precision, recall and F1, the
  confusion matrix, and a 95% bootstrap interval (1,000 resamples of test pairs,
  stratified).
- **Ties.** Scores equal to 4 decimals are ranked by earlier submission.
- **Implementation:** `scripts/evaluate_submission.py SUBMISSION.jsonl
  [--json report.json]`. Invalid files score 0 and list every error.
  The bootstrap uses 1,000 resamples drawn within each true class, with a
  fixed seed.

### Baselines (release v1, private part)

Fixed configurations, public files only (`scripts/challenge_baselines.py`,
`reports/challenge_baselines.md`):

| Baseline | Macro-F1 | 95% CI | F1 none / minor / moderate / major |
| --- | --- | --- | --- |
| Always `moderate` (sample submission) | 0.126 | — | 0 / 0 / 0.50 / 0 |
| Always `none_documented` | 0.167 | — | 0.67 / 0 / 0 / 0 |
| Random, training class frequencies | 0.253 | 0.235–0.273 | 0.51 / 0 / 0.35 / 0.16 |
| Logistic regression: ATC-pair features + training degree | 0.437 | 0.415–0.461 | 0.66 / 0.09 / 0.48 / 0.52 |
| Same + each drug's training label profile (leave-one-out) | 0.598 | 0.572–0.625 | 0.75 / 0.26 / 0.69 / 0.69 |

Constant predictions have no interval, because the class-stratified bootstrap
keeps class counts fixed.

**What the baselines show.**
- **The task is learnable but not trivial.** ATC codes alone lift macro-F1 from
  0.25 (random) to 0.44.
- **Neighbour labels carry most of the signal.** Adding each drug's training
  label profile reaches 0.60, so how a drug's other pairs are labelled matters
  more than ATC codes. This is the "drugs that look alike interact alike"
  signal a GNN aggregates, and a classic model with hand-made graph features
  captures much of it.
- **`minor` stays hard** (F1 ≤ 0.26), with only 41 test pairs.

**DECISION: which baselines to publish.**
- *Option A:* publish only the trivial baselines and the GNN reference. Teams
  then discover graph-feature models themselves.
- *Option B:* publish all of them. Teams see that 0.60 is reachable with
  classic machine learning, which raises the bar.

Either way, the reference must stay beatable: if the GNN reference scores
around the 0.60 baseline, strong teams will need graph or hybrid methods to
win.
- **Beating the reference.** A team beats it when its private macro-F1 is above
  the reference's private macro-F1. If no team does, all teams score 0. The
  reference is not tuned toward a target value.
- **Leaderboard use.** The public part is used only for interim feedback, and
  the number of public submissions per day is limited (**DECISION**: 3).

---

## 10. DCAT-AP metadata

Generated, not hand-written: `scripts/build_dcat_catalog.py` writes
`public/catalog.jsonld` (DCAT-AP 3, JSON-LD) from the release manifest. It
ships inside the public package (`scripts/package_public_release.py`). The v1
catalogue parses as RDF (169 triples). It contains:
- 3 datasets;
- 6 public distributions, each with byte size and SHA-256 checksum;
- licence, access-rights, theme, spatial and language authority URIs;
- provenance and the safety statement.

**Values only the organisers can supply are never invented.** They are passed
as options and reported as open items until set; `--strict` fails while any
remain:

| Option | Fills | Status |
| --- | --- | --- |
| `--publisher` | `dct:publisher` | **open**: team name |
| `--contact` | `dcat:contactPoint` (vCard e-mail) | **open** |
| `--base-url` | `dcat:accessURL` / `dcat:downloadURL` of each file | **open**: set once the package is uploaded |
| `--spec-url` | `dct:conformsTo` | **open**: public URL of this specification |
| `--registry-license` | registry `dct:license` | **open**: awaiting the register publisher |
| `--landing-page` | `dcat:landingPage` | optional |

```bash
.venv/bin/python -m scripts.build_dcat_catalog --version v1 --strict \
  --publisher "…" --contact team@… --base-url https://…/v1/ --spec-url https://…/challenge_spec.md
.venv/bin/python -m scripts.package_public_release --version v1   # -> dist/wbs-severity-v1-public.zip
```

Three `dcat:Dataset` records are published in one `dcat:Catalog`.

| Property | Registry dataset | Training dataset | Test-label dataset |
| --- | --- | --- | --- |
| `dct:title` | North Macedonia medicines register – challenge snapshot | Medicine interaction severity – training pairs | Medicine interaction severity – hidden test labels |
| `dct:description` | Eligible brand products with ATC codes and brand→ingredient mapping | Ingredient pairs with severity classes derived from DDInter 2.0 | Hidden labels for evaluation |
| `dct:identifier` | Persistent ID (**DECISION**) | … | … |
| `dcat:keyword` | medicines, ATC, North Macedonia | drug–drug interaction, link prediction, GNN | evaluation |
| `dcat:theme` | `http://publications.europa.eu/resource/authority/data-theme/HEAL` | HEAL | HEAL |
| `dct:publisher` | Challenge organiser (**DECISION**) | same | same |
| `dcat:contactPoint` | vCard email (**DECISION**) | same | same |
| `dct:issued` / `dct:modified` | release dates | release dates | release dates |
| `dct:spatial` | `http://publications.europa.eu/resource/authority/country/MKD` | MKD | MKD |
| `dct:language` | MKD and ENG language URIs | ENG | ENG |
| `dct:license` | **DECISION** (pending registry terms) | `https://creativecommons.org/licenses/by-nc-sa/4.0/` | same as training |
| `dct:accessRights` | PUBLIC | PUBLIC | NON_PUBLIC |
| `dct:provenance` | Supplied snapshot, row-position IDs | DDInter 2.0 bulk CSVs (8 ATC groups), mapping rules v1 | Same build as training |
| `dct:conformsTo` | Schema in this spec, §6.1 | §6.1 | §6.1 |
| `adms:versionInfo` | `1.0` | `1.0` | `1.0` |
| `dcat:distribution` | CSV: `dcat:downloadURL`, `dcat:mediaType text/csv`, `dcat:byteSize`, `spdx:checksum` (SHA-256) | CSV + JSONL | not distributed |

Each distribution also carries `dct:license`, `dct:format` (EU file-type URI)
and `dct:rights`, the last holding the safety statement from Section 1.

---

## 11. Open risks and checks before release

| Risk | Status | Action |
| --- | --- | --- |
| Lookup of public DDInter labels | Mitigated by the offline code competition | Build the sandbox and review winning code |
| Partial DDInter coverage → `none_documented` artifacts | Partly mitigated (both-complete rule) | Request the full DDInter export, then rebuild |
| `Unknown` severity | Excluded | Report the excluded count |
| Small `minor` class (205 pairs, 41 in test) | Stratified split | Report the bootstrap interval; seek a fuller DDInter export |
| Coverage artifact in `none_documented` | Removed: listing-complete drugs only; audit check | Keep the check in every rebuild |
| Registry licence | **Open** | Confirm with the Ministry of Health / MALMED |
| Non-commercial licence of the labels | Accepted (CC BY-NC-SA) | State it in DCAT-AP and the rules |
| Reference too strong or too weak | Fixed configuration | Report baselines; do not tune on test |
| Combination and non-systemic products | Excluded in v1 | Extend in v2 with an aggregation rule |

## 12. Compliance with the course rules (ВБС 26/27 Правилник §2.2–2.4)

| Rule | Requirement | Where | Status |
| --- | --- | --- | --- |
| §2.2 | Task description, input/output format, at least one solved example | §1, §6 | ✅ |
| §2.2 | Preferred technology and justification | §1, §8 | ✅ GNN |
| §2.2 | Publicly available training dataset | [Public Drive folder](https://drive.google.com/drive/folders/1aWvtJsA3sMWnKuA-2YJvU_hDzWQyJgtV) (anyone with the link) and [GitHub release `challenge-data-v1`](https://github.com/miloshevski/wbs_challenge/releases/tag/challenge-data-v1): `wbs-severity-v1-public.zip` (SHA-256 `7d992368…53686`) and `catalog.jsonld` | ✅ published 2026-12-13 on both; anonymous downloads verified byte-identical |
| §2.2 | Non-public test dataset | `hidden/test_labels.csv`, never packaged | ✅ |
| §2.2 | DCAT-AP metadata: source, licence, description | §10, `catalog.jsonld` (publisher: Aleksandar Miloshevski; access URL: the public folder) | ⚠️ contact point, specification URL and registry licence still **open** |
| §2.2 | Evaluation metric and procedure | §9, `scripts/evaluate_submission.py` | ✅ macro-F1 |
| §2.2 | Simple reference solution with the preferred technology | §8, `scripts/gnn_reference.py` | ✅ private macro-F1 0.761 |
| §2.3 | Pure AI / Hybrid AI phases | §7.2 | ✅ |
| §2.4 | Solutions as Docker containers reading inputs and writing predictions | §7.1, `Dockerfile.reference` | ✅ built and run offline |
| §2.4 | Evaluation on the hidden test set with the predefined metric | §7.1, §9 | ✅ |

## 13. Next steps

1. ~~`scripts/build_challenge_dataset.py`~~: done (release v1).
2. ~~`scripts/evaluate_submission.py`~~ and ~~baselines~~: done.
3. ~~Reference GraphSAGE and baselines~~: done.
4. ~~DCAT-AP catalogue~~, ~~public package~~, ~~reference container~~: done.
5. ~~Upload the public package~~: done (public Drive folder above; the
   catalogue uses `--package-url` with the folder link). Still to add:
   `--contact` and `--spec-url`. Then rebuild the package and upload it to the
   same folder, replacing the old files.
6. Confirm the registry licence and pass `--registry-license`.
7. ~~Agree one specification and reference on `main`~~: done. This
   specification and `scripts/gnn_reference.py` are the official versions on
   `main`. The independent Codex pipeline (`docs/gnn_solution.md`) remains as
   an alternative. Its own split has the coverage shortcut
   (`docs/review_codex_gnn_main.md`), so it is not the challenge reference.
