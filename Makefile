# Single-tape experiment — analysis pipeline.
# Run from the repo root.

PYTHON ?= .venv/bin/python
ifeq ($(wildcard $(PYTHON)),)
  PYTHON := python3
endif

export PYTHONPATH := src/build

.PHONY: payments panels summary all help

help:
	@echo "Targets:"
	@echo "  make payments ID=20261201_Pilot   Write data/payments/payments_<id>.xlsx and session_log_<id>.yaml"
	@echo "  make panels                        Write data/processed/{rounds,participants,order_flow}.csv"
	@echo "  make summary                       Print summary statistics and results; save output/tables/pilot_summary.json"
	@echo "  make all ID=20261201_Pilot         payments, panels, then summary"

payments:
	@test -n "$(ID)" || (echo "Usage: make payments ID=20261201_Pilot"; exit 1)
	$(PYTHON) src/build/process_payments.py --session $(ID)

panels:
	$(PYTHON) src/build/process_panels.py

summary:
	$(PYTHON) src/analysis/pilot_summary.py

all: payments panels summary
