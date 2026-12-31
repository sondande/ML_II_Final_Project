# Every target runs tools pinned in uv.lock.
RUN := uv run --frozen

.PHONY: sync run lint typecheck security test-fast test integrity mutants audit hooks verify

sync:
	uv sync --frozen

run:
	$(RUN) streamlit run streamlit_app.py

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	$(RUN) yamllint -s .pre-commit-config.yaml .yamllint.yaml lint ci
	$(RUN) rumdl check .

typecheck:
	$(RUN) mypy

security:
	$(RUN) bandit -c pyproject.toml -q -r src scripts streamlit_app.py
	$(RUN) semgrep scan --metrics off --disable-version-check --config lint/semgrep --error --quiet .
	$(RUN) semgrep --metrics off --test lint/semgrep

test-fast:
	$(RUN) python scripts/hooks/affected_tests.py

test:
	$(RUN) pytest -q --no-testmon --cov --cov-report=term

integrity:
	$(RUN) python scripts/check_test_integrity.py

mutants:
	$(RUN) python tests/mutants/run_mutants.py

audit:
	$(RUN) pre-commit run pip-audit --all-files --hook-stage manual

hooks:
	$(RUN) pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push

# The full gate: what CI runs, and what must be green after the last edit.
verify:
	$(RUN) pre-commit run --all-files
	$(RUN) pre-commit run --all-files --hook-stage pre-push
