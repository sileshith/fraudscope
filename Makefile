PYTHON ?= python3
export OMP_NUM_THREADS ?= 2
export OPENBLAS_NUM_THREADS ?= 2

.PHONY: test demo serve gnn

test:
	$(PYTHON) -m pytest

demo:
	$(PYTHON) -m fraudscope.cli demo

serve:
	$(PYTHON) -m uvicorn fraudscope.service:create_app --factory --host 127.0.0.1 --port 8000 --workers 1

gnn:
	$(PYTHON) scripts/run_gnn.py
