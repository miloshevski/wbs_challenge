# Submitting our challenge (ВБС 26/27)

This is a checklist for submitting our challenge through the course. The
background is in [TEAM_GUIDE.md](TEAM_GUIDE.md); the full specification is
[challenge_spec.md](challenge_spec.md).

> Check the actual course submission form for its exact fields and file
> formats. This list follows the course rules (Правилник §2.2–2.4).

---

## 1. What to submit

| # | Item | What to give | Where it is |
| --- | --- | --- | --- |
| 1 | **Challenge specification**: task, formats, solved example, technology, metric, phases, Docker rules | `challenge_spec.md` exported to PDF (or the link) | [docs/challenge_spec.md](https://github.com/miloshevski/wbs_challenge/blob/main/docs/challenge_spec.md) |
| 2 | **Public training data** | Links, not files | [GitHub release `challenge-data-v1`](https://github.com/miloshevski/wbs_challenge/releases/tag/challenge-data-v1) and the [public Drive folder](https://drive.google.com/drive/folders/1aWvtJsA3sMWnKuA-2YJvU_hDzWQyJgtV) (`wbs-severity-v1-public.zip`) |
| 3 | **DCAT-AP metadata** | `catalog.jsonld`, attached or linked | In the Drive folder and the GitHub release |
| 4 | **Reference solution** (preferred technology: GNN) | Repository link + `Dockerfile.reference` + score | [Repository](https://github.com/miloshevski/wbs_challenge): `scripts/ensemble_solution.py` |
| 5 | **Evaluation procedure** | Metric and evaluator script | `scripts/evaluate_submission.py` (macro-F1, spec §9) |

**Reference score `b` = private macro-F1 0.7979** (95% CI 0.759–0.839). It
is a GraphSAGE + R-GCN ensemble, chosen on a train-only validation split.

**Never submit or publish** `data/challenge/v1/hidden/test_labels.csv`. The
rules require the test set to stay non-public. If the course staff run the
scoring themselves, ask them how they want to receive the labels privately.

---

## 2. Before you submit

- [ ] **Fix the catalogue** (`catalog.jsonld`):
  - add a contact email;
  - add the public spec URL;
  - remove the checksum of the hidden labels file.
- [ ] **Re-publish** the package and catalogue: rebuild, upload to the same Drive
  folder and GitHub release, and check that the downloads match.
- [ ] **Registry licence:** confirm it with MALMED / the Ministry of Health. If it
  isn't confirmed in time, say in the submission that it is pending.
- [ ] **Check the reference runs** from a fresh clone (step 3 below).
- [ ] **Export the spec to PDF** if the form asks for a document.

The first three items are the only open requirement (the DCAT-AP row in spec
§12). Everything else is done.

---

## 3. How to verify the reference (anyone on the team)

You need Docker and the public data, unzipped into
`data/challenge/v1/public/`.

```bash
git clone https://github.com/miloshevski/wbs_challenge.git
cd wbs_challenge
docker build -f Dockerfile.reference -t wbs-severity-reference .
mkdir -p out
docker run --rm --network none --cpus 1 --memory 2g \
  -v "$PWD/data/challenge/v1/public:/data:ro" -v "$PWD/out:/output" wbs-severity-reference
```

**Expected:**
- **Output:** `out/predictions.jsonl` with 1,938 lines, in about 40 seconds.
- **Repeatable:** the result is the same on every run.
- **Scoring:** only the organiser can score, because it needs the hidden labels:

  ```bash
  .venv/bin/python -m scripts.evaluate_submission out/predictions.jsonl
  ```

  Expected private macro-F1 **0.7979**.

---

## 4. What other teams must do (summary for the form)

- **Task:** given two medicines registered in North Macedonia, predict the
  source-reported interaction severity: `none_documented`, `minor`, `moderate`
  or `major`.
- **Input/output:** JSON Lines; one `{"pair_id", "severity"}` per input pair.
- **Metric:** macro-F1 on the private test part (1,357 pairs). There is also a
  public leaderboard part of 581 pairs.
- **Submission:** a Docker image that reads `/data` (read-only) and writes
  `/output/predictions.jsonl`. It runs offline: CPU only, 8 GB RAM, 60 minutes.
- **Phases:**
  - **Pure AI:** one technology.
  - **Hybrid AI:** two or more technologies combined.
- **Scoring:** `max(0, min(1, (s − b)/(m − b)))` with `b` = 0.7979.
- **Banned:** external interaction data (DDInter, DrugBank, drugs.com, label
  texts, LLM-generated interaction lists).
- **Allowed extra data:** OnSIDES side effects and the FDA CYP/transporter
  tables.

---

## 5. Who did what

| Part | Owner |
| --- | --- |
| Knowledge graph, explorer, challenge dataset, evaluator, GraphSAGE member, release | Aleksandar Miloshevski |
| R-GCN member (severity-typed edges, ATC nodes) | Stefan Velkov |

Add the other team members and their parts before submitting.
