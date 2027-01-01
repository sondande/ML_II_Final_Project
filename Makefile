# Every target runs tools pinned in uv.lock.
RUN := uv run --frozen

.PHONY: sync run lint typecheck security test-fast test integrity mutants audit hooks verify

sync:
	uv sync --frozen
	npm ci --ignore-scripts

run:
	$(RUN) streamlit run streamlit_app.py

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	$(RUN) yamllint -s .pre-commit-config.yaml .yamllint.yaml lint ci
	$(RUN) rumdl check .
	$(RUN) clang-format --dry-run -Werror web/wasm/face.cpp
	$(RUN) shellcheck web/wasm/build.sh
	npm run lint

typecheck:
	$(RUN) mypy
	npm run types

security:
	$(RUN) bandit -c pyproject.toml -q -r src scripts streamlit_app.py web/tools
	$(RUN) semgrep scan --metrics off --disable-version-check --config lint/semgrep --error --quiet .
	$(RUN) semgrep --metrics off --test lint/semgrep

test-fast:
	$(RUN) python scripts/hooks/affected_tests.py

test:
	npm run test
	npm run build
	$(RUN) pytest -q --no-testmon --cov --cov-report=term

integrity:
	$(RUN) python scripts/check_test_integrity.py

mutants:
	$(RUN) python tests/mutants/run_mutants.py

audit:
	$(RUN) pre-commit run pip-audit --all-files --hook-stage manual
	npm audit --omit=dev --audit-level=high

hooks:
	$(RUN) pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push

# The full gate: what CI runs, and what must be green after the last edit.
verify:
	$(RUN) pre-commit run --all-files
	$(RUN) pre-commit run --all-files --hook-stage pre-push
