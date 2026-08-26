.PHONY: install test verify

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

verify:
	python scripts/verify_repository.py
