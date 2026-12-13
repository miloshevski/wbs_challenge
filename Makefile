PYTHON ?= .venv/bin/python

.PHONY: help pipeline build validate report test preview check-sources data-bundle split-bundle import-data clinicaltrials graph validate-graph serve onsides risk challenge-data challenge-baselines challenge-gnn challenge-rgcn challenge-reference

help:
	@echo "make pipeline       Build, validate, and report"
	@echo "make test           Run matching and frequency rule tests"
	@echo "make preview        Create editor-sized CSV parts and a preview"
	@echo "make check-sources  Check official source URLs (network required)"
	@echo "make data-bundle    Package data and reports for Drive"
	@echo "make split-bundle   Split the ZIP into upload-sized parts and a manifest"
	@echo "make import-data BUNDLE=/path/to/data.zip"
	@echo "make clinicaltrials Download/resume full interaction-study JSONs with posted results"
	@echo "make graph          Map registry drugs, link study candidates and export the knowledge graph"
	@echo "make onsides        Download the OnSIDES label side-effect release (CC BY 4.0)"
	@echo "make risk           Build and evaluate the side-effect interaction-risk baseline"
	@echo "make challenge-data Build the severity challenge release and leakage audit"
	@echo "make challenge-baselines Score fixed baselines with the challenge evaluator"
	@echo "make challenge-reference Train and score the reference ensemble (GraphSAGE + R-GCN)"
	@echo "make challenge-gnn  Train and score the GraphSAGE member (needs requirements-gnn.txt)"
	@echo "make challenge-rgcn Train and score the R-GCN member (needs requirements-gnn.txt)"
	@echo "make serve          Start the local web explorer on http://127.0.0.1:8765/"

pipeline:
	$(PYTHON) scripts/build_dataset.py
	$(PYTHON) scripts/validate_dataset.py
	$(PYTHON) scripts/report.py

build:
	$(PYTHON) scripts/build_dataset.py

validate:
	$(PYTHON) scripts/validate_dataset.py

report:
	$(PYTHON) scripts/report.py

test:
	$(PYTHON) -m unittest discover -s tests -v

preview:
	$(PYTHON) scripts/split_csv.py

check-sources:
	$(PYTHON) scripts/check_sources.py

DATA_BUNDLE ?= dist/wbs-data-v2.zip
data-bundle:
	$(PYTHON) scripts/data_bundle.py pack "$(DATA_BUNDLE)"

split-bundle:
	$(PYTHON) scripts/data_bundle.py split "$(DATA_BUNDLE)"

import-data:
	@test -n "$(BUNDLE)" || (echo 'Provide BUNDLE=/path/to/data.zip'; exit 1)
	$(PYTHON) scripts/data_bundle.py import "$(BUNDLE)"

clinicaltrials:
	$(PYTHON) scripts/download_clinicaltrials.py

graph:
	$(PYTHON) scripts/build_medication_graph.py
	$(PYTHON) scripts/validate_medication_graph.py

validate-graph:
	$(PYTHON) scripts/validate_medication_graph.py

PORT ?= 8765
serve:
	$(PYTHON) -m webapp.server --port $(PORT)

onsides:
	$(PYTHON) scripts/download_onsides.py

risk:
	$(PYTHON) -m scripts.build_interaction_risk

challenge-data:
	$(PYTHON) -m scripts.build_challenge_dataset

challenge-baselines:
	$(PYTHON) -m scripts.challenge_baselines

challenge-gnn:
	$(PYTHON) -m scripts.gnn_reference

challenge-rgcn:
	$(PYTHON) -m scripts.rgcn_solution

.PHONY: gnn-ui
GNN_PORT ?= 8766
gnn-ui:
	$(PYTHON) -m webapp.gnn_server --port $(GNN_PORT)

challenge-reference:
	$(PYTHON) -m scripts.ensemble_solution
