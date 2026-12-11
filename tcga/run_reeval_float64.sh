#!/bin/bash
# 11 dec. 2026 : re-evaluation des 32 encodeurs geles en float64 (precision de leur entrainement), apres la
# correction de evaluate.py (qui recreait les modeles en float32). AUCUN VAE n'est re-entraine.
# Les anciens fichiers sont gardes dans tcga/archive_eval_float32/. Script historique : tel qu'il a ete lance.
set -euo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$W"
PY="${PYTHON:-$W/venv-gpu/bin/python}"; T=tcga
A=$T/archive_eval_float32
[ ! -e $A ] || { echo "$A existe deja" >&2; exit 1; }
mkdir -p $A
for f in results.csv summary.csv summary_seeds.csv hierarchy.csv hierarchy_summary.csv; do mv $T/$f $A/; done
cp figures/latent_*.png $A/
RUNS=$(ls -d pvae/experiments/tcga/*/*/ | sort)
[ "$(echo "$RUNS" | wc -l)" = 32 ] || { echo "32 runs attendus" >&2; exit 1; }
for R in $RUNS; do $PY $T/evaluate.py "$R" 2>&1 | grep -v Warn | tail -1; done      # reecrit aussi latent.npz (float64)
$PY $T/summarize.py > /dev/null; $PY $T/summarize_seeds.py > /dev/null
$PY $T/hierarchy.py $RUNS > /dev/null; $PY $T/hierarchy_summary.py > /dev/null
fig () { R=$(ls -d pvae/experiments/tcga/$1/*/); $PY $T/plot_latent.py $R $2 > /dev/null && cp ${R}latent_2d.png figures/$3; }
fig vae_d2_s1 "" latent_vae_d2_s1.png
fig pvae_d2_c1_nb_s1 1.0 latent_pvae_d2_c1_nobounds.png
fig pvae_d2_c1 1.0 latent_pvae_d2_c1.png
fig pvae_d2_c0.3 0.3 latent_pvae_d2_c0.3.png
fig pvae_d2_c3 3.0 latent_pvae_d2_c3.png
$PY - << 'EOF'
import pandas as pd
pd.set_option('display.width', 250)
for f, k in [('summary_seeds.csv', ['model', 'task', 'classifier']), ('hierarchy_summary.csv', ['model'])]:
    o, n = pd.read_csv(f'tcga/archive_eval_float32/{f}'), pd.read_csv(f'tcga/{f}')
    m = o.merge(n, on=k, suffixes=('_f32', '_f64'))
    cols = [c for c in o.columns if c not in k and o[c].dtype != object]
    print(f'== {f} : {len(o)} lignes avant, {len(n)} apres, {len(m)} appariees')
    for c in cols:
        d = (m[c + '_f64'] - m[c + '_f32']).abs()
        print(f'   {c:10s} ecart max {d.max():.4f}', '' if d.max() < 0.005 else m.loc[d.idxmax(), k].tolist())
EOF
echo FIN_REEVAL
