.PHONY: setup lint test tiny-e2e
PYTHON ?= python3

setup:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check baps_qat tests

test:
	$(PYTHON) -m pytest -q

tiny-e2e:
	$(PYTHON) -m pytest -q tests/test_end_to_end_tiny.py
