# Review: Codex GNN merge into `main`

Reviewed commit: `3b7a810` "Merge Codex GNN implementation and interactive
explorer into main". Reviewed 2026-12-13. The merge is local only; `origin/main`
is still at `cecb05e`.

This review is read-only. Nothing on `main`, on `codex/gnn-severity` or in
`/tmp/wbs-codex-gnn` was changed. The check below can be rerun with
`scripts/check_coverage_shortcut.py` (branch `gnn-severity-ui`).

## Summary

The merge adds an independent, careful GraphSAGE pipeline and a capable UI.
Its strengths:

- validation pairs are excluded from message passing and degree features;
- each seed is refitted on all training pairs;
- protected benchmark pairs are blocked in the evidence service;
- hashed manifests;
- an offline CLI.

**One blocking issue: the challenge split leaks the class through DDInter
download coverage.** Because of it, the recorded private macro-F1 of 0.790
cannot be read as pharmacological skill. It is also not comparable to the
other reference, which scores 0.761 on a split without the leak. (Since 2026-12-13 the
official reference is a GraphSAGE + R-GCN ensemble at 0.798.)

## Blocking: coverage shortcut in the challenge split

**Cause.** `scripts/gnn_dataset.py` follows draft v0.1 of
`docs/challenge_spec.md`:
- graded pairs may involve any of the 427 eligible drugs;
- `none_documented` pairs come only from the 245 *listing-complete* drugs.

So whether a drug is listing-complete partly determines the class.

**Evidence.** Codex test labels
(`/tmp/wbs-codex-gnn/data/gnn_challenge/test_labels.csv`), private part,
3,383 pairs:

| Check | Value |
| --- | --- |
| Rule "both drugs listing-complete → `none_documented`, else `moderate`": macro-F1 | **0.386** |
| Best constant prediction: macro-F1 | 0.167 |
| Shortcut F1 for `none_documented` / `moderate` | 0.834 / 0.709 |
| Graded test pairs where both drugs are listing-complete | 39.7% (every `none_documented` pair: 100%) |
| Drugs in the test split / listing-complete among them | 404 / 245 |
| Codex GNN private per-class F1 (none / minor / moderate / major) | 0.937 / 0.594 / 0.849 / 0.779 |

The coverage rule alone more than doubles the constant baseline. The GNN's
strongest class is the one the shortcut predicts. Its node features
(ATC codes, degree) and learned embeddings can identify listing-complete drugs.

**Same check on the `gnn-severity-challenge` release v1:**
- shortcut 0.167, equal to the best constant;
- all 245 drugs are listing-complete;
- 100% of graded pairs have two listing-complete drugs.

**Reproduce:**

```bash
.venv/bin/python -m scripts.check_coverage_shortcut \
  /tmp/wbs-codex-gnn/data/gnn_challenge/test_labels.csv --part private
# exit code 1 = shortcut informative; 0 = clean
```

**Recommended fix (for the Codex pipeline):**
1. In `scripts/gnn_dataset.py`, restrict eligible drugs to listing-complete
   ones **before** building both graded and `none_documented` pairs.
2. Add an audit check that fails the build when the shortcut beats the best
   constant by more than 0.02.
3. Rebuild, retrain and re-evaluate. Expect fewer pairs (about 9.7k instead of
   about 24k) and a small `minor` class (about 41 test pairs).
4. Re-run the expanded app model (`build_gnn_products.py`). Its
   `none_documented` sampling uses the same listing-completeness control, so it
   likely has the same bias. This affects the app's class scores but not the
   source-evidence panel.

## Other findings

| # | Severity | Finding |
| --- | --- | --- |
| 1 | High | **`docs/challenge_spec.md` on `main` is the early draft (v0.1).** It lacks the listing-complete drug scope, the release v1 counts, the evaluator rules, the baselines and the reference result. The current spec is on `gnn-severity-challenge`. |
| 2 | Medium | **Two parallel GNN solutions now exist.** One is on `main` (`scripts/gnn_severity.py`, `webapp/gnn_server.py`, port 8766). The other is on unmerged branches (`scripts/gnn_reference.py`, `/gnn.html` in the explorer). Their datasets, seeds and splits differ; scores must not be compared across them. Choose one reference for the challenge. |
| 3 | Medium | **Merge conflicts to expect** when bringing the other branches in: `docs/challenge_spec.md`, `requirements-gnn.txt` (pinned `torch==2.15.0+cpu` vs ranged plus a lock file), `Makefile`, `.gitignore`. |
| 4 | Medium | **The Docker image was never built.** Codex notes this. The offline code-competition rule depends on it; build and run it once with `--network none` before release. |
| 5 | Low | **Combination products use an unvalidated rule.** They are scored as the maximum over ingredient pairs. The doc states this is exploratory and unvalidated; keep that label in the UI. |
| 6 | Low | **Codex recomputes the majority baseline as `none_documented`.** That is correct for a 1:1 sampled split. It differs from the spec draft's `moderate` sample submission; align the spec. |
| 7 | Info | **Data fixes not on `main` yet.** The route-rule fix for effervescent powders and granules (Tylol Hot duplication warning, commit `9e93534` on `gnn-severity-ui`) is not on `main`. Neither the Codex app nor `main`'s explorer has it. |
| 8 | Info | **`main` is not pushed.** Teammates cloning from GitHub get neither GNN. |

## What was not checked

- Codex's tests were not run, because doing so would require checking out
  `main` in another worktree.
- Its checkpoint was not retrained or its predictions reproduced.
- The UI was not opened.

Findings rely on its recorded `reports/gnn/test_metrics.json`, its released
labels and the source code on `main`.
