.PHONY: install test test-cov lint generate-data ingest dq-report clean help

PYTHON := python
PROJECT_DIR := $(shell pwd)

help:
	@echo "erm-analytics-platform — available targets:"
	@echo "  install        Install package and dev dependencies"
	@echo "  generate-data  Generate synthetic risk, assessment, and action plan data"
	@echo "  ingest         Run the full pipeline in mock mode"
	@echo "  test           Run the test suite"
	@echo "  test-cov       Run tests with coverage report"
	@echo "  lint           Run ruff linter"
	@echo "  dq-report      Run data quality checks and calibration audit"
	@echo "  clean          Remove generated outputs and cache"

install:
	pip install -e ".[dev,notebooks]"

generate-data:
	$(PYTHON) data/synthetic/generate_risks.py
	$(PYTHON) data/synthetic/generate_assessments.py
	$(PYTHON) data/synthetic/generate_action_plans.py
	@echo "Synthetic data written to data/synthetic/"

ingest:
	$(PYTHON) pipeline/run.py --mode mock

test:
	pytest

test-cov:
	pytest --cov=pipeline --cov=models --cov=metrics --cov=quality \
	       --cov-report=term-missing --cov-report=html:htmlcov

lint:
	ruff check pipeline models metrics quality tests data/synthetic

dq-report:
	$(PYTHON) -m quality.calibration_audit
	$(PYTHON) -m quality.completeness_report
	@echo "Reports written to output/"

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
	rm -rf output/*.parquet output/*.md
	@echo "Cleaned."
