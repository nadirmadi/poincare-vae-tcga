#!/bin/bash
# Installation du projet Poincare VAE / TCGA depuis un environnement propre.
# Prerequis : Linux x86_64, GPU NVIDIA (pilote compatible CUDA 12.6), python3.12, git.
# Le projet peut etre n'importe ou (git clone, ZIP GitHub ou archive) : les scripts trouvent leur dossier tout seuls.
# Usage : bash install.sh        (depuis le dossier du projet ou ailleurs)
set -euo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$W"
[ -f README.md ] && [ -d tcga ] && [ -d patches ] || { echo "install.sh doit etre dans le dossier du projet (README.md, tcga/, patches/)"; exit 1; }

echo "== 1. environnement virtuel venv-gpu (Python 3.12)"
[ -d venv-gpu ] || python3.12 -m venv venv-gpu
PY="$W/venv-gpu/bin/python"; PIP="$W/venv-gpu/bin/pip"
$PIP install --upgrade pip
# torch compile pour CUDA 12.6 : derniere serie qui contient encore le code du V100 (sm_70)
$PIP install -r requirements.txt -c constraints.txt --extra-index-url https://download.pytorch.org/whl/cu126

echo "== 2. geoopt (commit exige par pvae) + desactivation de torch.jit (patches/geoopt_jit.patch)"
[ -d geoopt/.git ] || git clone https://github.com/geoopt/geoopt.git geoopt
cd geoopt
if git diff --quiet; then
  git checkout -q 010f5bdf6d6cf217fb47a767e2d93e39369e4cb2
  git apply ../patches/geoopt_jit.patch
fi
$PIP install . --no-deps          # le mode editable (-e) ne s'importe pas avec cette version
cd "$W"

echo "== 3. pvae (code de l'article) + nos corrections (patches/pvae_tcga_final.patch)"
if [ ! -f pvae/pvae/main.py ]; then
  git clone https://github.com/emilemathieu/pvae.git pvae
  cd pvae && git checkout -q c04ec2149fc4d37fd83946a366780816c0cbe3c0 && git apply ../patches/pvae_tcga_final.patch && cd "$W"
else
  echo "   pvae/ deja present (archive du projet, deja corrige) : rien a faire"
fi
mkdir -p pvae/data pvae/experiments

echo "== 4. donnees TCGA"
mkdir -p data
# Telechargement facultatif (gdown) : jamais d'ecrasement d'un fichier deja present, une seule source par fichier,
# puis verification des empreintes SHA-256 des fichiers utilises pour nos resultats (data_checksums.sha256).
if [ ! -f data/label.parquet ] || [ ! -f data/mRNA_coding.omics.parquet ]; then
  if ! $PY -m gdown --folder https://drive.google.com/drive/folders/1FzvH_hLan5-ISk38I_XBVojcvRQ1h_WR -O data/drive; then
    echo "   !! gdown a echoue (quota Google, reseau ou dossier modifie) : telechargement manuel necessaire"
  fi
  for f in label.parquet mRNA_coding.omics.parquet; do
    [ -f "data/$f" ] && continue
    n=$(find data/drive -type f -name "$f" 2>/dev/null | wc -l)
    if [ "$n" = 1 ]; then cp -n "$(find data/drive -type f -name "$f")" "data/$f"
    elif [ "$n" -gt 1 ]; then echo "   !! plusieurs fichiers $f trouves dans data/drive : choisir a la main"
    fi
  done
fi
if [ -f data/label.parquet ] && [ -f data/mRNA_coding.omics.parquet ]; then
  if sha256sum -c --quiet data_checksums.sha256; then
    echo "   donnees presentes et identiques a celles du projet (SHA-256 verifie)"
  else
    echo "   !! ATTENTION : les fichiers de data/ different de ceux utilises pour nos resultats (SHA-256)."
    echo "      tcga/prepare_tcga.py produira d'autres donnees ; reproduce_all.sh s'arretera a la comparaison."
  fi
else
  echo "   !! telecharger a la main label.parquet et mRNA_coding.omics.parquet dans $W/data (voir README, section Donnees)"
fi

echo "== 5. noyau Jupyter pour demo.ipynb"
$PY -m ipykernel install --user --name venv-gpu --display-name "Python (venv-gpu, PVAE)"

echo "== 6. verification"
cd "$W/pvae"
$PY - << 'EOF'
import sys, torch, numpy, geoopt
sys.path[:0] = ['.', 'pvae']
import models, objectives
print('torch', torch.__version__, '| CUDA disponible :', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| numpy', numpy.__version__)
print('geoopt et pvae importes : OK')
EOF
echo "Installation terminee. Etapes suivantes : venv-gpu/bin/python tcga/prepare_tcga.py (si tcga/X.npy manque), puis demo.ipynb ou bash reproduce_all.sh"
