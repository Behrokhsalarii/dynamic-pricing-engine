# Reproducible pipeline: data -> features -> validate -> fit -> policy -> score -> notebook -> test.
# Requires Python 3.13 with the pinned packages in requirements-dev.txt. Run `make all` from the repository root.

PYTHON ?= python
export MPLCONFIGDIR ?= /tmp/dp-matplotlib
export PYTHONHASHSEED := 0
export PYTHONPATH := src

.PHONY: all install data features validate fit policy score notebook test lint clean-outputs

all: data features validate fit policy score notebook test

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

# Download the three NYC TLC trip-record months and the zone lookup; verify each SHA-256 pin.
data:
	$(PYTHON) scripts/download_data.py

# Aggregate the raw months, build the request-time modelling frame, and run the elasticity identification audit.
features:
	$(PYTHON) scripts/run_data_stages.py --stages aggregate,frame,identification

# Check digests, reconciliation, train/test separation and feature bans before any model is fitted.
validate:
	$(PYTHON) scripts/validate_data.py

# Tune on training months, run repeated day-grouped CV, lock the March test, write the bundle.
fit:
	$(PYTHON) scripts/run_model_stage.py

# Verify the policy alpha, trigger table and test evaluation agree with the bundle.
policy:
	$(PYTHON) scripts/check_policy.py

# Price example requests in a fresh process that loads only the bundle.
score:
	$(PYTHON) scripts/score_examples.py

# Execute the thin notebook in place so committed outputs match the current code.
notebook:
	$(PYTHON) -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/01_pricing_report.ipynb

test:
	$(PYTHON) -m pytest -q

lint:
	ruff check src scripts tests
	ruff format --check src scripts tests
	mypy src

clean-outputs:
	rm -rf outputs models
