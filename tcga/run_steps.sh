#!/bin/bash
# Etapes 3, 5 et 2 (aucun nouveau pre-entrainement : on reutilise les modeles deja entraines)
cd ~/workdir/pvae; PY=~/workdir/venv-gpu/bin/python; T=~/workdir/tcga
echo "=== $(date +%H:%M) etape 3 : metriques sur le vrai jeu de test"
$PY $T/test_nll.py $(ls -d experiments/tcga/*/*/) 2>&1 | grep -v Warn | tail -40
echo "=== $(date +%H:%M) etape 5a : convergence"
$PY $T/convergence.py 2>&1 | grep -v Warn
echo "=== $(date +%H:%M) etape 5b : decoupage interne par patient"
$PY $T/split_check.py $(for n in vae_d2_s1 vae_d2_s2 vae_d2_s3 pvae_d2_c1 pvae_d2_c1_s2 pvae_d2_c1_s3 pvae_d2_c1_nb_s1 pvae_d2_c1_geo vae_d10_s1 pvae_d10_c1; do ls -td experiments/tcga/$n/*/ | head -1; done) 2>&1 | grep -v Warn | tail -15
echo "=== $(date +%H:%M) etape 2 : fine-tuning"
$PY $T/finetune.py --raw 2>&1 | grep -v Warn
$PY $T/finetune.py $(ls -d experiments/tcga/vae_d*_s*/*/ experiments/tcga/pvae_d*_c1_nb_s*/*/) 2>&1 | grep -v Warn
echo "=== $(date +%H:%M) FIN"
