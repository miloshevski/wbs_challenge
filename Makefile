PYTHON ?= .venv/bin/python

.PHONY: help pipeline build validate report test preview check-sources data-bundle import-data

help:
	@echo "make pipeline       Build, validate, and report"
	@echo "make test           Run matching and frequency rule tests"
	@echo "make preview        Create editor-sized CSV parts and a preview"
	@echo "make check-sources  Check official source URLs (network required)"
	@echo "make data-bundle    Package data and reports for Drive"
	@echo "make import-data BUNDLE=/path/to/data.zip"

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

DATA_BUNDLE ?= dist/wbs-data-v1.zip
data-bundle:
	$(PYTHON) scripts/data_bundle.py pack "$(DATA_BUNDLE)"

import-data:
	@test -n "$(BUNDLE)" || (echo 'Provide BUNDLE=/path/to/data.zip'; exit 1)
	$(PYTHON) scripts/data_bundle.py import "$(BUNDLE)"
