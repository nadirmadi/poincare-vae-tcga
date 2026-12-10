#!/bin/bash
# Reproduit TOUTES les experiences du projet, dans l'ordre ou elles ont ete faites (environ 3 h sur un V100S).
# Les commandes sont celles de tcga/run_all.sh, run_seeds.sh, run_night.sh et run_steps.sh (scripts historiques),
# regroupees et sans la normale riemannienne (abandonnee : trop lente).
# Usage : cd ~/workdir && bash reproduce_all.sh        (FORCE=1 pour ecraser des resultats existants)
set -uo pipefail
W=$HOME/workdir; PY=$W/venv-gpu/bin/python; T=$W/tcga
if [ -f $T/results.csv ] && [ "${FORCE:-0}" != 1 ]; then
  echo "tcga/results.csv existe deja : les scripts AJOUTENT des lignes aux CSV."
  echo "Sauvegarder / deplacer les resultats actuels, ou relancer avec FORCE=1 (les CSV seront effaces)."; exit 1
fi
rm -f $T/results.csv $T/test_metrics.csv $T/finetune_results.csv $T/hierarchy.csv
log () { echo "=== $(date +%H:%M) $*"; }

log "0. preparation des donnees"
$PY $T/prepare_tcga.py

cd $W/pvae
log "1. reproduction MNIST (commandes du README de pvae : float32, sans bornes)"
MN="--model mnist --enc Wrapped --latent-dim 2 --hidden-dim 600 --lr 5e-4 --epochs 80 --save-freq 80 --batch-size 128 --iwae-samples 5000 --seed 1"
PVAE_F64=0 PVAE_BOUNDS=0 $PY pvae/main.py $MN --manifold Euclidean --prior Normal --posterior Normal --dec Wrapped \
  --name mnist/vae_d2_s1 > /tmp/mnist_vae.out 2>&1
PVAE_F64=0 PVAE_BOUNDS=0 $PY pvae/main.py $MN --manifold PoincareBall --c 0.7 --prior WrappedNormal --posterior WrappedNormal \
  --dec Geo --name mnist/pvae_c0.7_geo_d2_s1 > /tmp/mnist_pvae.out 2>&1
grep -h 'mlik' experiments/mnist/*/*/run.log | tail -2

log "2. pre-entrainement SSL sur TCGA (float64) + evaluation encodeur gele"
export PVAE_F64=1
COMMON="--model csv --data-params tcga_pretrain --data-size 2000 --enc Wrapped --dec Wrapped --hidden-dim 256 --num-hidden-layers 2 --epochs 150 --save-freq 50 --lr 1e-3 --batch-size 128 --iwae-samples 500"
HYP="--manifold PoincareBall --prior WrappedNormal --posterior WrappedNormal"
run () {  # $1 = nom du run, la suite = options
  NAME=$1; shift; log "$NAME"
  $PY pvae/main.py $COMMON --name tcga/$NAME "$@" > /tmp/$NAME.out 2>&1
  R=$(ls -td experiments/tcga/$NAME/*/ | head -1)
  $PY $T/evaluate.py $R 2>&1 | grep -v Warn | tail -3
}
export PVAE_BOUNDS=0        # sans bornes (n'agit que sur le PVAE ; le VAE n'est jamais borne)
for S in 1 2 3; do for D in 2 5 10; do
  run vae_d${D}_s$S --seed $S --manifold Euclidean --prior Normal --posterior Normal --latent-dim $D
  run pvae_d${D}_c1_nb_s$S --seed $S $HYP --c 1.0 --latent-dim $D       # PVAE final, sans bornes
done; done
# historique : PVAE avec bornes et ablations (faites avec les bornes)
export PVAE_BOUNDS=1
for D in 2 5 10; do
  run pvae_d${D}_c1 --seed 1 $HYP --c 1.0 --latent-dim $D
  for S in 2 3; do run pvae_d${D}_c1_s$S --seed $S $HYP --c 1.0 --latent-dim $D; done
  run pvae_d${D}_c1_geo --seed 1 $HYP --c 1.0 --latent-dim $D --dec Geo
done
run pvae_d2_c0.3 --seed 1 $HYP --c 0.3 --latent-dim 2
run pvae_d2_c3 --seed 1 $HYP --c 3.0 --latent-dim 2
unset PVAE_BOUNDS

log "3. tableaux encodeur gele"
$PY $T/summarize.py > /dev/null; $PY $T/summarize_seeds.py

log "4. hierarchie et figures"
$PY $T/hierarchy.py $(ls -d experiments/tcga/*/*/) > /dev/null; $PY $T/hierarchy_summary.py
mkdir -p $W/figures
fig () { R=$(ls -td experiments/tcga/$1/*/ | head -1); $PY $T/plot_latent.py $R $2 > /dev/null && cp ${R}latent_2d.png $W/figures/$3; }
fig vae_d2_s1 "" latent_vae_d2_s1.png
fig pvae_d2_c1_nb_s1 1.0 latent_pvae_d2_c1_nobounds.png
fig pvae_d2_c1 1.0 latent_pvae_d2_c1.png
fig pvae_d2_c0.3 0.3 latent_pvae_d2_c0.3.png
fig pvae_d2_c3 3.0 latent_pvae_d2_c3.png

log "5. metriques generatives sur le vrai test (K_IWAE=500, N_ELBO=10)"
$PY $T/test_nll.py $(ls -d experiments/tcga/*/*/) 2>&1 | grep -v Warn | tail -3

log "6. convergence et decoupage interne"
$PY $T/convergence.py 2>&1 | grep -v Warn | tail -3
$PY $T/split_check.py $(for n in vae_d2_s1 vae_d2_s2 vae_d2_s3 pvae_d2_c1 pvae_d2_c1_s2 pvae_d2_c1_s3 pvae_d2_c1_nb_s1 pvae_d2_c1_geo vae_d10_s1 pvae_d10_c1; do ls -td experiments/tcga/$n/*/ | head -1; done) 2>&1 | grep -v Warn | tail -3

log "7. fine-tuning : probe / finetune / scratch (108 entrainements) + reference sur les genes"
$PY $T/finetune.py --raw 2>&1 | grep -v Warn
$PY $T/finetune.py $(ls -d experiments/tcga/vae_d*_s*/*/ experiments/tcga/pvae_d*_c1_nb_s*/*/) 2>&1 | grep -v Warn | tail -3

log "8. verification finale et tableaux"
$PY $T/verify.py 2>&1 | grep -v Warn > $T/verify.log
cd $W && $PY tcga/make_results_md.py
log "FIN (resultats : RESULTATS.md)"
