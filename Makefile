# Binomial-asset experiment — analysis pipeline.
# Run from the repo root.

PYTHON ?= .venv/bin/python
ifeq ($(wildcard $(PYTHON)),)
  PYTHON := python3
endif

export PYTHONPATH := src/build

.PHONY: payments panels help

help:
	@echo "Targets:"
	@echo "  make payments ID=20261127_Pilot   Write data/payments/payments_<id>.xlsx"
	@echo "  make panels                        Write data/processed/{rounds,participants,order_flow}.csv"

payments:
	@test -n "$(ID)" || (echo "Usage: make payments ID=20261127_Pilot"; exit 1)
	$(PYTHON) src/build/process_payments.py --session $(ID)

panels:
	$(PYTHON) src/build/process_panels.py
