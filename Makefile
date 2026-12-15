PYTHON ?= python

.PHONY: help install test lint smoke etl-demo clean

help:
	@echo "install   create venv and install the package in editable mode"
	@echo "test      run the test suite (no protected data required)"
	@echo "lint      ruff check"
	@echo "smoke     integrate a demo heparin schedule and check mass balance"
	@echo "etl-demo  build DuckDB tables from the open demo CSVs (data/demo/...)"
	@echo "clean     remove caches and build artifacts"

install:
	uv venv --python 3.12
	uv pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	ruff check .

smoke:
	$(PYTHON) scripts/smoke_heparin.py

etl-demo:
	$(PYTHON) -m data_harmonization.cli

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage build dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
