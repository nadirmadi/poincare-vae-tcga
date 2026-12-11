#!/bin/bash
# 11 dec. 2026 : recalcul de la hierarchie avec trois categories disjointes, a partir des latent.npz existants
# (aucun entrainement). Les anciens fichiers sont gardes dans tcga/archive_hierarchie_v1/. Script historique.
set -euo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$W"
PY="${PYTHON:-$W/venv-gpu/bin/python}"; T=tcga; A=$T/archive_hierarchie_v1
[ ! -e $A ] || { echo "$A existe deja" >&2; exit 1; }
mkdir -p $A
mv $T/hierarchy.csv $T/hierarchy_summary.csv $A/
RUNS=$(ls -d pvae/experiments/tcga/*/*/ | sort)
[ "$(echo "$RUNS" | wc -l)" = 32 ] || { echo "32 runs attendus" >&2; exit 1; }
$PY $T/hierarchy.py $RUNS > /dev/null
$PY $T/hierarchy_summary.py
$PY $T/make_results_md.py
echo FIN_HIERARCHIE
