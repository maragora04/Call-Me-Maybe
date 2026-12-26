PYTHON = uv run python

.DEFAULT_GOAL: help
.PHONY: install run debug clean lint lint-strict help

help:
	@echo "Available commands:"
	@echo "  make install      Install dependencies (uv sync)"
	@echo "  make run          Run the program (pass options with ARGS=\"...\")"
	@echo "  make debug        Run the program under pdb"
	@echo "  make lint         Run flake8 and mypy"
	@echo "  make lint-strict  Run flake8 and mypy --strict"
	@echo "  make clean        Remove caches"

install:
	curl -LsSf https://astral.sh/uv/install.sh | sh
	uv sync

run:
	$(PYTHON) -m src $(ARGS)

debug:
	$(PYTHON) -m pdb -m src $(ARGS)

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -prune -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
