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
for S in 1 2 3; do for D in 2 5 10; do
  run vae_d${D}_s$S --seed $S --manifold Euclidean --prior Normal --posterior Normal --latent-dim $D
  [ $S -gt 1 ] && run pvae_d${D}_c1_s$S --seed $S --manifold PoincareBall --c 1.0 --prior WrappedNormal --posterior WrappedNormal --latent-dim $D
done; done
# ablation du decodeur (gyroplans), graine 1
for D in 2 5 10; do
  run pvae_d${D}_c1_geo --seed 1 --dec Geo --manifold PoincareBall --c 1.0 --prior WrappedNormal --posterior WrappedNormal --latent-dim $D
done
echo "=== $(date +%H:%M) FIN"
