#!/bin/bash
# Reproduit TOUTES les experiences du projet (environ 3 h sur un V100S), sans jamais toucher aux resultats existants.
#
# Usage (depuis n'importe quel dossier) :
#   bash reproduce_all.sh                 # reproduction complete
#   QUICK=1 bash reproduce_all.sh         # test rapide de toute la chaine (2 epochs, 1 graine, d = 2 ; ~7 min sur V100S)
#   TAG=mon_essai bash reproduce_all.sh   # nom du dossier de sortie (defaut : repro_AAAAMMJJ_HHMMSS)
#   PYTHON=/chemin/python bash reproduce_all.sh   (defaut : venv-gpu/bin/python du projet, sinon python3)
#
# Securites :
#  * set -euo pipefail + trap : le script s'arrete a la premiere erreur et indique la ligne fautive ;
#  * chaque execution ecrit dans un dossier NEUF : reproductions/<TAG>/ (CSV, figures, journaux, RESULTATS.md)
#    et pvae/experiments/<TAG>/ (modeles). Les resultats du projet (tcga/*.csv, figures/, pvae/experiments/tcga)
#    ne sont jamais modifies, et un ancien checkpoint ne peut pas etre reutilise : chaque run doit produire
#    exactement un nouveau dossier, avec model.rar et la ligne finale « mlik » dans run.log ;
#  * les donnees sont regenerees dans reproductions/<TAG>/prep et comparees octet par octet a tcga/X.npy et
#    tcga/meta.csv (arret si elles different) ;
#  * les CSV sont ecrits avec un schema de colonnes fixe (tcga/paths.py : safe_append) ;
#  * a la fin, le nombre de runs et de lignes de chaque CSV est verifie.
# Les commandes reprennent tcga/run_all.sh, run_seeds.sh, run_night.sh et run_steps.sh (scripts historiques),
# sans la normale riemannienne (abandonnee : trop lente).
set -Eeuo pipefail
shopt -s inherit_errexit
trap 'echo "!!! ERREUR ligne $LINENO (code $?) : arret. Journal : ${OUT:-?}/reproduce.log" >&2' ERR

W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"; elif [ -x "$W/venv-gpu/bin/python" ]; then PY="$W/venv-gpu/bin/python"; else PY="$(command -v python3)"; fi
T="$W/tcga"
QUICK="${QUICK:-0}"
TAG="${TAG:-repro_$(date +%Y%m%d_%H%M%S)}"; [ "$QUICK" = 1 ] && TAG="${TAG}_quick"
OUT="$W/reproductions/$TAG"
EXP="$W/pvae/experiments/$TAG"
if [ -e "$OUT" ] || [ -e "$EXP" ]; then echo "$OUT ou $EXP existe deja : choisir un autre TAG" >&2; exit 1; fi
mkdir -p "$OUT/logs" "$OUT/resultats" "$OUT/figures"
exec > >(tee -a "$OUT/reproduce.log") 2>&1

export PVAE_RESULTS_DIR="$OUT/resultats" PVAE_EXP_TCGA="$EXP/tcga" PVAE_EXP_MNIST="$EXP/mnist"
export PVAE_FIG_DIR="$OUT/figures" RESULTATS_MD="$OUT/RESULTATS.md" WORKDIR="$W"
if [ "$QUICK" = 1 ]; then
  SEEDS="1"; DIMS="2"; EP=2; SAVE=2; IW=10; MN_EP=1; MN_IW=10
  export K_IWAE=10 N_ELBO=1 FT_MAX_EP=2
else
  SEEDS="1 2 3"; DIMS="2 5 10"; EP=150; SAVE=50; IW=500; MN_EP=80; MN_IW=5000
fi
log () { echo "=== $(date '+%F %T') $*"; }
log "debut : projet $W, python $PY, sortie $OUT, modeles $EXP, QUICK=$QUICK"
$PY -c "import torch; print('torch', torch.__version__, '| GPU :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun (CPU)')"
git -C "$W" rev-parse HEAD 2>/dev/null | sed 's/^/commit du depot : /' || echo "commit du depot : inconnu (pas de .git)"

log "0. donnees (regenerees dans $OUT/prep puis comparees)"
PREP_OUT="$OUT/prep" $PY "$T/prepare_tcga.py" | tee "$OUT/logs/prepare.out"
for f in tcga/X.npy tcga/meta.csv pvae/data/tcga_pretrain.csv; do
  if [ -f "$W/$f" ]; then
    cmp -s "$OUT/prep/$f" "$W/$f" || { echo "$f regenere DIFFERENT de celui du projet : arret" >&2; exit 1; }
    echo "   $f identique a celui du projet"
  else
    mkdir -p "$(dirname "$W/$f")"; cp "$OUT/prep/$f" "$W/$f"; echo "   $f absent du projet : copie depuis $OUT/prep"
  fi
done
[ -f "$T/info.json" ] || cp "$OUT/prep/tcga/info.json" "$T/info.json"
[ -f "$T/standardization.npz" ] || cp "$OUT/prep/tcga/standardization.npz" "$T/standardization.npz"

cd "$W/pvae"
# lance pvae/main.py et renvoie le dossier du run cree ; verifie qu'il est unique, neuf et complet
train () {  # $1 = sous-dossier (mnist|tcga), $2 = nom, la suite = options de main.py
  local SUB=$1 NAME=$2; shift 2
  local DIR="$EXP/$SUB/$NAME"
  [ ! -e "$DIR" ] || { echo "$DIR existe deja" >&2; return 1; }
  log "entrainement $SUB/$NAME" >&2
  $PY pvae/main.py "$@" --name "$TAG/$SUB/$NAME" > "$OUT/logs/${SUB}_$NAME.out" 2>&1
  local N; N=$(find "$DIR" -mindepth 1 -maxdepth 1 -type d | wc -l)
  [ "$N" = 1 ] || { echo "$DIR : $N dossiers de run au lieu de 1" >&2; return 1; }
  local R; R=$(find "$DIR" -mindepth 1 -maxdepth 1 -type d)
  [ -s "$R/model.rar" ] || { echo "$R : model.rar manquant" >&2; return 1; }
  grep -q 'mlik' "$R/run.log" || { echo "$R : entrainement incomplet (pas de ligne mlik)" >&2; return 1; }
  echo "$R"
}

log "1. reproduction MNIST (commandes du README de pvae : float32, sans bornes)"
MN="--model mnist --enc Wrapped --latent-dim 2 --hidden-dim 600 --lr 5e-4 --epochs $MN_EP --save-freq $MN_EP --batch-size 128 --iwae-samples $MN_IW --seed 1"
(
  export PVAE_F64=0 PVAE_BOUNDS=0
  train mnist vae_d2_s1 $MN --manifold Euclidean --prior Normal --posterior Normal --dec Wrapped > /dev/null
  train mnist pvae_c0.7_geo_d2_s1 $MN --manifold PoincareBall --c 0.7 --prior WrappedNormal --posterior WrappedNormal \
    --dec Geo > /dev/null
)
grep -h 'mlik' "$EXP"/mnist/*/*/run.log | tail -2

log "2. pre-entrainement SSL sur TCGA (float64) + evaluation de l'encodeur gele"
export PVAE_F64=1
COMMON="--model csv --data-params tcga_pretrain --data-size 2000 --enc Wrapped --dec Wrapped --hidden-dim 256 --num-hidden-layers 2 --epochs $EP --save-freq $SAVE --lr 1e-3 --batch-size 128 --iwae-samples $IW"
HYP="--manifold PoincareBall --prior WrappedNormal --posterior WrappedNormal"
run () {  # $1 = nom, la suite = options propres (placees APRES $COMMON : argparse garde la derniere valeur,
          # donc --dec Geo remplace bien le --dec Wrapped de $COMMON)
  local NAME=$1; shift
  local R; R=$(train tcga "$NAME" $COMMON "$@")
  $PY "$T/evaluate.py" "$R" > "$OUT/logs/evaluate_$NAME.out" 2>&1
  tail -2 "$OUT/logs/evaluate_$NAME.out"
}
export PVAE_BOUNDS=0        # sans bornes (n'agit que sur le PVAE ; le VAE n'est jamais borne)
NVAE=0; NPVAE=0
for S in $SEEDS; do for D in $DIMS; do
  run vae_d${D}_s$S --seed $S --manifold Euclidean --prior Normal --posterior Normal --latent-dim $D; NVAE=$((NVAE+1))
  run pvae_d${D}_c1_nb_s$S --seed $S $HYP --c 1.0 --latent-dim $D; NPVAE=$((NPVAE+1))      # PVAE final, sans bornes
done; done
# historique : PVAE avec bornes et ablations (faites avec les bornes)
export PVAE_BOUNDS=1
for D in $DIMS; do
  for S in $SEEDS; do
    if [ "$S" = 1 ]; then N=pvae_d${D}_c1; else N=pvae_d${D}_c1_s$S; fi
    run $N --seed $S $HYP --c 1.0 --latent-dim $D; NPVAE=$((NPVAE+1))
  done
  run pvae_d${D}_c1_geo --seed 1 $HYP --c 1.0 --latent-dim $D --dec Geo; NPVAE=$((NPVAE+1))
done
run pvae_d2_c0.3 --seed 1 $HYP --c 0.3 --latent-dim 2; NPVAE=$((NPVAE+1))
run pvae_d2_c3 --seed 1 $HYP --c 3.0 --latent-dim 2; NPVAE=$((NPVAE+1))
unset PVAE_BOUNDS
NRUN=$((NVAE+NPVAE))
RUNS=$(find "$EXP/tcga" -mindepth 2 -maxdepth 2 -type d | sort)

log "3. tableaux encodeur gele"
$PY "$T/summarize.py" > /dev/null; $PY "$T/summarize_seeds.py" > "$OUT/logs/summarize_seeds.out"

log "4. hierarchie et figures"
$PY "$T/hierarchy.py" $RUNS > "$OUT/logs/hierarchy.out"; $PY "$T/hierarchy_summary.py" > /dev/null
fig () { local R; R=$(find "$EXP/tcga/$1" -mindepth 1 -maxdepth 1 -type d); $PY "$T/plot_latent.py" "$R" $2 > /dev/null; cp "$R/latent_2d.png" "$PVAE_FIG_DIR/$3"; }
fig vae_d2_s1 "" latent_vae_d2_s1.png
fig pvae_d2_c1_nb_s1 1.0 latent_pvae_d2_c1_nobounds.png
fig pvae_d2_c1 1.0 latent_pvae_d2_c1.png
fig pvae_d2_c0.3 0.3 latent_pvae_d2_c0.3.png
fig pvae_d2_c3 3.0 latent_pvae_d2_c3.png

log "5. metriques generatives sur le vrai test (K_IWAE=${K_IWAE:-500}, N_ELBO=${N_ELBO:-10})"
$PY "$T/test_nll.py" $RUNS > "$OUT/logs/test_nll.out" 2>&1; tail -1 "$OUT/logs/test_nll.out"

log "6. convergence et decoupage interne"
$PY "$T/convergence.py" > "$OUT/logs/convergence.out" 2>&1
SPL=""; for n in vae_d2_s1 pvae_d2_c1 pvae_d2_c1_nb_s1 pvae_d2_c1_geo; do SPL="$SPL $(find "$EXP/tcga/$n" -mindepth 1 -maxdepth 1 -type d)"; done
$PY "$T/split_check.py" $SPL > "$OUT/logs/split_check.out" 2>&1; tail -3 "$OUT/logs/split_check.out"

log "7. fine-tuning : probe / finetune / scratch + reference sur les genes pretraites"
$PY "$T/finetune.py" --raw > "$OUT/logs/finetune_raw.out" 2>&1
FT=$(find "$EXP/tcga" -mindepth 2 -maxdepth 2 -type d \( -path '*/vae_d*_s*/*' -o -path '*/pvae_d*_c1_nb_s*/*' \) | sort)
$PY "$T/finetune.py" $FT > "$OUT/logs/finetune.out" 2>&1; tail -1 "$OUT/logs/finetune.out"

log "8. verification et tableaux"
$PY "$T/verify.py" > "$OUT/resultats/verify.log" 2>&1
$PY "$T/make_results_md.py"

log "9. controle des effectifs"
count () { $PY -c "import pandas as pd,sys; print(len(pd.read_csv(sys.argv[1])))" "$PVAE_RESULTS_DIR/$1"; }
check () {  # $1 = libelle, $2 = obtenu, $3 = attendu
  if [ "$2" = "$3" ]; then echo "   OK  $1 : $2"; else echo "   !!  $1 : $2 au lieu de $3" >&2; exit 1; fi
}
ND=$(echo $DIMS | wc -w); NS=$(echo $SEEDS | wc -w)
check "runs TCGA" "$(echo "$RUNS" | wc -l)" "$NRUN"
check "runs MNIST" "$(find "$EXP/mnist" -mindepth 2 -maxdepth 2 -type d | wc -l)" 2
check "lignes results.csv (VAE x4, PVAE x6, PCA x4 par dimension)" "$(count results.csv)" "$((NVAE*4 + NPVAE*6 + ND*4))"
check "lignes test_metrics.csv" "$(count test_metrics.csv)" "$NRUN"
check "configurations distinctes dans results.csv (VAE+PVAE+PCA)" \
      "$($PY -c "import pandas as pd,sys; print(pd.read_csv(sys.argv[1]).model.nunique())" "$PVAE_RESULTS_DIR/results.csv")" "$((ND*4 + 2 + ND))"
check "lignes Geo dans results.csv" \
      "$($PY -c "import pandas as pd,sys; print(pd.read_csv(sys.argv[1]).model.str.endswith('_Geo').sum())" "$PVAE_RESULTS_DIR/results.csv")" "$((ND*6))"
check "lignes hierarchy.csv" "$(count hierarchy.csv)" "$NRUN"
check "lignes finetune_results.csv (2 references + 2 modeles x dims x graines x 3 modes x 2 taches)" \
      "$(count finetune_results.csv)" "$((2 + 2*ND*NS*3*2))"
log "FIN : resultats dans $OUT (RESULTATS.md, resultats/, figures/, logs/), modeles dans $EXP"
