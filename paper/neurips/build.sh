#!/usr/bin/env bash
# Build the NeurIPS PDF. Figures are copied from reports/figures — the
# regenerable source of truth (scripts/evaluations/paper_pack.py) — never
# edited here.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p figures
for f in accuracy_ladder reasoning_length_ratio at_budget_rate swe_agent_board seed_stability; do
  cp "../../reports/figures/${f}.pdf" figures/
done
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex | tail -3
echo "built: $(pwd)/main.pdf"
