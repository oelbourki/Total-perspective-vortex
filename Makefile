# Total Perspective Vortex - Makefile

# Configuration
PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip

# Common args
SUBJECT ?= 1
RUN ?= 3
DATASET ?= eegbci
DATA_DIR ?=
L_FREQ ?= 8.0
H_FREQ ?= 30.0
NOTCH ?=

.PHONY: help venv install install-clean install-py clean env print-env \
        clean-tests py-tests clean-benchmark-quick clean-benchmark-full \
        py-benchmark-quick py-benchmark-full py-train-csp py-train-dl

help:
	@echo "Targets:"
	@echo "  venv                  - Create virtual environment at $(VENV)"
	@echo "  install-clean         - Install clean_tpv requirements (root requirements.txt)"
	@echo "  install-py            - Install py_tpv (PyTorch/Lightning) requirements"
	@echo "  clean-tests           - Run end-to-end tests for clean_tpv"
	@echo "  py-tests              - Run end-to-end tests for py_tpv"
	@echo "  clean-benchmark-quick - Quick benchmark for clean_tpv"
	@echo "  clean-benchmark-full  - Full benchmark for clean_tpv"
	@echo "  py-benchmark-quick    - Quick benchmark for py_tpv"
	@echo "  py-benchmark-full     - Full benchmark for py_tpv"
	@echo "  py-train-csp          - Train py_tpv CSP pipeline"
	@echo "  py-train-dl           - Train py_tpv DL (Lightning) pipeline"
	@echo "Variables (override with VAR=value): SUBJECT RUN DATASET DATA_DIR L_FREQ H_FREQ NOTCH"

print-env:
	@echo "PYTHON=$(PYTHON) VENV=$(VENV)"
	@echo "SUBJECT=$(SUBJECT) RUN=$(RUN) DATASET=$(DATASET) DATA_DIR=$(DATA_DIR)"
	@echo "L_FREQ=$(L_FREQ) H_FREQ=$(H_FREQ) NOTCH=$(NOTCH)"

venv:
	$(PYTHON) -m venv $(VENV)
	@echo "Activate: source $(VENV)/bin/activate"

install-clean: venv
	$(PIP) install -r requirements.txt

install-py: venv
	$(PIP) install -r py_tpv/requirements.txt

clean-tests:
	bash scripts/run_all_tests.sh --subject $(SUBJECT) --run $(RUN) --dataset $(DATASET) $(if $(DATA_DIR),--data-dir $(DATA_DIR),) --l-freq $(L_FREQ) --h-freq $(H_FREQ) $(if $(NOTCH),--notch $(NOTCH),) --quick-benchmark

py-tests:
	bash scripts/run_all_tests_py.sh --subject $(SUBJECT) --dataset $(DATASET) $(if $(DATA_DIR),--data-dir $(DATA_DIR),) --l-freq $(L_FREQ) --h-freq $(H_FREQ) $(if $(NOTCH),--notch $(NOTCH),) --quick-benchmark

clean-benchmark-quick:
	$(PYTHON) -m clean_tpv.benchmark --subject $(SUBJECT) --quick --dataset $(DATASET) $(if $(DATA_DIR),--data-dir $(DATA_DIR),) --l-freq $(L_FREQ) --h-freq $(H_FREQ) $(if $(NOTCH),--notch $(NOTCH),)

clean-benchmark-full:
	$(PYTHON) -m clean_tpv.benchmark --subject $(SUBJECT) --dataset $(DATASET) $(if $(DATA_DIR),--data-dir $(DATA_DIR),) --l-freq $(L_FREQ) --h-freq $(H_FREQ) $(if $(NOTCH),--notch $(NOTCH),)

py-benchmark-quick:
	$(PYTHON) -m py_tpv.benchmark --subject $(SUBJECT) --quick --dataset $(DATASET) $(if $(DATA_DIR),--data-dir $(DATA_DIR),) --l-freq $(L_FREQ) --h-freq $(H_FREQ) $(if $(NOTCH),--notch $(NOTCH),)

py-benchmark-full:
	$(PYTHON) -m py_tpv.benchmark --subject $(SUBJECT) --dataset $(DATASET) $(if $(DATA_DIR),--data-dir $(DATA_DIR),) --l-freq $(L_FREQ) --h-freq $(H_FREQ) $(if $(NOTCH),--notch $(NOTCH),)

py-train-csp:
	$(PYTHON) -m py_tpv.cli $(SUBJECT) train --pipeline csp --dataset $(DATASET) $(if $(DATA_DIR),--data-dir $(DATA_DIR),) --l-freq $(L_FREQ) --h-freq $(H_FREQ) $(if $(NOTCH),--notch $(NOTCH),)

py-train-dl:
	$(PYTHON) -m py_tpv.cli $(SUBJECT) train --pipeline dl --dataset $(DATASET) $(if $(DATA_DIR),--data-dir $(DATA_DIR),) --l-freq $(L_FREQ) --h-freq $(H_FREQ) $(if $(NOTCH),--notch $(NOTCH),) --max-epochs 20 --batch-size 64


