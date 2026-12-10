#!/bin/bash
# Serie d'experiences VAE vs PVAE sur TCGA (pre-entrainement puis evaluation)
cd ~/workdir/pvae
PY=~/workdir/venv-gpu/bin/python
export PVAE_F64=1
COMMON="--model csv --data-params tcga_pretrain --data-size 2000 --enc Wrapped --dec Wrapped --hidden-dim 256 --num-hidden-layers 2 --epochs 150 --save-freq 50 --lr 1e-3 --batch-size 128 --iwae-samples 500 "
run () {  # $1 = nom, reste = options
  NAME=$1; shift
  echo "=== $(date +%H:%M) $NAME"
  $PY pvae/main.py $COMMON --name tcga/$NAME "$@" > /tmp/$NAME.out 2>&1
  R=$(ls -td experiments/tcga/$NAME/*/ | head -1)
  grep -E 'Test loss|Error' $R/run.log /tmp/$NAME.out | tail -2
  $PY ~/workdir/tcga/evaluate.py $R 2>&1 | grep -v Warn
}
# --- Etape 1 : reproduction MNIST (commandes exactes du README de l'article, float32, sans bornes)
for M in 'vae --manifold Euclidean --prior Normal --posterior Normal --dec Wrapped' 'pvae_c0.7_geo --manifold PoincareBall --c 0.7 --prior WrappedNormal --posterior WrappedNormal --dec Geo'; do
  set -- $M; N=$1; shift
  echo "=== $(date +%H:%M) mnist/${N}_d2_s1"
  PVAE_F64=0 PVAE_BOUNDS=0 $PY pvae/main.py --model mnist "$@" --enc Wrapped --latent-dim 2 --hidden-dim 600 --lr 5e-4 --epochs 80 --save-freq 80 --batch-size 128 --iwae-samples 5000 --seed 1 --name mnist/${N}_d2_s1 > /tmp/mnist_$N.out 2>&1
  R=$(ls -td experiments/mnist/${N}_d2_s1/*/ | head -1); grep -E 'Test loss|Error' $R/run.log /tmp/mnist_$N.out | tail -2
done
# --- Etape 4 : PVAE TCGA en float64 SANS bornes
export PVAE_BOUNDS=0
for S in 1 2 3; do for D in 2 5 10; do
  run pvae_d${D}_c1_nb_s$S --seed $S --manifold PoincareBall --c 1.0 --prior WrappedNormal --posterior WrappedNormal --latent-dim $D
done; done
echo "=== $(date +%H:%M) FIN"
