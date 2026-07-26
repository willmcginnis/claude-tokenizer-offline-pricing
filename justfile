# justfile — run `just check` before declaring any task done.
# Per ~/.claude/skills/python-conventions/SKILL.md.

export RUFF_CACHE_DIR := ".cache/ruff"
export PIP_CACHE_DIR := ".cache/pip"
export PRE_COMMIT_HOME := ".cache/pre-commit"
export UV_CACHE_DIR := ".cache/uv"

default:
    @just --list

# Full battery, fail-fast. THE canonical pre-declare-done command.
# ast-grep is deliberately absent: this is a tier-1 single-purpose research
# harness with no layered adapter tree for the rules to police (python-conventions
# § "Structural architecture rules" permits tier-0/1 to skip it).
check: ruff pyright pyrefly vulture bandit test reasons coverage-justification

reasons:
    check-exclusion-reasons .

coverage-justification:
    check-coverage-justification .

ruff:
    .venv/bin/ruff check .
    .venv/bin/ruff format --check .

pyright:
    .venv/bin/pyright

pyrefly:
    .venv/bin/pyrefly check

vulture:
    .venv/bin/vulture

bandit:
    .venv/bin/bandit -c pyproject.toml -q -r src scripts

test:
    .venv/bin/coverage run --branch -m pytest
    .venv/bin/coverage report --fail-under=100

fix:
    .venv/bin/ruff check --fix .
    .venv/bin/ruff format .

bootstrap:
    uv venv .venv
    uv pip install -e . ruff pyright pyrefly vulture bandit pytest hypothesis coverage pre-commit
    @echo "Bootstrapped. Then: .venv/bin/pre-commit install"

# ---- the validation run -------------------------------------------------

# Phase A: seeded 200-line sample vs the oracle.
phase-a *ARGS:
    .venv/bin/python scripts/run_validation.py phase-a {{ARGS}}

# Phase B: full file — whole-file 1:1 plus every line.
phase-b *ARGS:
    .venv/bin/python scripts/run_validation.py phase-b {{ARGS}}

# Boundary-type K calibration (must run before phase-a/phase-b).
calibrate *ARGS:
    .venv/bin/python scripts/run_validation.py calibrate {{ARGS}}

# Slot liveness check — which credential slots answer count_tokens right now.
slots:
    .venv/bin/python scripts/run_validation.py slots
