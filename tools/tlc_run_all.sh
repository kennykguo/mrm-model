#!/usr/bin/env bash
# One command for the whole TLC evaluation (archive/tlc/ca25c5e/docs/TLC_PORT_SPEC_AND_PLAN.md 0): the scenario matrix of
# experiments/reference-matrix.yaml (every experiment x controller, Monte Carlo campaign, model-trust corners), then the
# report local/tlc/results.md (+ .json). Run time depends on the controllers and the number of worlds.
#   tools/tlc_run_all.sh [extra tools/tlc_matrix.py arguments, e.g. --only tlc,pi_lock_c --no-corners]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec "$PY" tools/memguard.py -- "$PY" -m tools.tlc_matrix experiments/reference-matrix.yaml "$@"
