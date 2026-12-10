#!/bin/bash
# Serie d'experiences VAE vs PVAE sur TCGA (pre-entrainement puis evaluation)
cd ~/workdir/pvae
PY=~/workdir/venv-gpu/bin/python
export PVAE_F64=1
COMMON="--model csv --data-params tcga_pretrain --data-size 2000 --enc Wrapped --dec Wrapped --hidden-dim 256 --num-hidden-layers 2 --epochs 150 --save-freq 50 --lr 1e-3 --batch-size 128 --iwae-samples 500 --seed 1"
run () {  # $1 = nom, reste = options
  NAME=$1; shift
  echo "=== $(date +%H:%M) $NAME"
  $PY pvae/main.py $COMMON --name tcga/$NAME "$@" > /tmp/$NAME.out 2>&1
  R=$(ls -td experiments/tcga/$NAME/*/ | head -1)
  grep -E 'Test loss|Error' $R/run.log /tmp/$NAME.out | tail -2
  $PY ~/workdir/tcga/evaluate.py $R 2>&1 | grep -v Warn
}
for D in 2 5 10; do
  run vae_d$D  --manifold Euclidean --prior Normal --posterior Normal --latent-dim $D
  run pvae_d${D}_c1 --manifold PoincareBall --c 1.0 --prior WrappedNormal --posterior WrappedNormal --latent-dim $D
done
run pvae_d2_c0.3 --manifold PoincareBall --c 0.3 --prior WrappedNormal --posterior WrappedNormal --latent-dim 2
run pvae_d2_c3 --manifold PoincareBall --c 3.0 --prior WrappedNormal --posterior WrappedNormal --latent-dim 2
run pvae_d2_c1_riem --manifold PoincareBall --c 1.0 --prior RiemannianNormal --posterior RiemannianNormal --latent-dim 2
echo "=== $(date +%H:%M) FIN"
