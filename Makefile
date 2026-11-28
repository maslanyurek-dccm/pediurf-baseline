PY ?= python
all:
	$(PY) run_all.py
test:
	PYTHONPATH=src $(PY) -m pytest -q tests
