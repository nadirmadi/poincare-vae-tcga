# Poincaré VAE sur TCGA : reproduction et adaptation

Projet d'évaluation, M2 Systèmes Autonomiques (Université d'Évry Paris-Saclay), sujet n°6 de `Projets_2627.xlsx`,
encadrant M. Hamidi. Binôme : Nadir MADI, Faressi Elhadj MADANI.

Article : E. Mathieu, C. Le Lan, C. J. Maddison, R. Tomioka, Y. W. Teh,
*Continuous Hierarchical Representations with Poincaré Variational Auto-Encoders*, NeurIPS 2019.
Code d'origine : <https://github.com/emilemathieu/pvae>.

Objectifs demandés : comparer un VAE euclidien et un Poincaré VAE (reconstruction, espace latent, classification)
sur TCGA ; classification du type de cancer et du sous-type ; découpage en (1) pré-entraînement,
(2) fine-tuning, (3) test ; pré-entraînement auto-supervisé (SSL) sur TCGA puis fine-tuning sur TCGA.

---

## 1. Résumé en quelques lignes

* **Reproduction de l'article (MNIST, dimension 2, une graine, 80 epochs comme le README de pvae)** :
  VAE 144,51 (article 144,5) ; P-VAE c = 0,7 avec décodeur gyroplan 143,40 (article 143,8).
  Les valeurs sont du même ordre et l'ordre VAE > P-VAE est retrouvé.
* **TCGA, partie générative** : sur le vrai jeu de test (1870 échantillons, patients jamais vus), le PVAE et le VAE
  ont une log-vraisemblance très proche ; avec le décodeur standard, le VAE est égal ou légèrement meilleur
  (d = 10 : 2109,3 contre 2109,7, écart inférieur à l'écart-type ; d = 2 : 2214,7 contre 2223,5).
  Le décodeur gyroplan (`--dec Geo`) n'aide qu'en dimension 2, où il donne la meilleure valeur (2211,3, une graine).
* **TCGA, classification** :
  * type de cancer : meilleur score = **PVAE d = 10 entraîné sans pré-entraînement (scratch) : 96,9 % ± 0,2**
    (F1 macro 0,964), devant le PVAE pré-entraîné puis fine-tuné (96,7 %) et la régression logistique sur
    les 2000 gènes (96,5 %). Les écarts entre ces trois valeurs sont petits (de l'ordre de l'écart-type).
  * sous-type : meilleur score = **régression logistique sur les 2000 gènes : 78,0 %** (F1 macro 0,681) ;
    meilleur modèle profond : PVAE d = 10 scratch, 72,9 % ± 0,8.
* **Effet du pré-entraînement SSL : il dépend de la configuration, on ne peut pas le généraliser.**
  Il aide nettement le PVAE en dimension 2 (type : 75,7 % contre 70,9 %, meilleur pour les 3 graines) et un peu
  la dimension 5 pour les sous-types (PVAE 60,4 % contre 55,2 % ; VAE 67,1 % contre 65,1 %, écarts proches de
  l'écart-type) ; il n'aide pas le VAE en dimension 2 (88,5 % contre 90,2 %) ; aucun effet en dimension 10.
* **Espace latent** : la hiérarchie est visible dans tous les modèles (distance moyenne : même sous-type < même type
  < types différents) ; les tissus sains sont plus loin du centre que les tumeurs, dans tous les modèles.
  Le PVAE ne donne pas une hiérarchie plus marquée que le VAE sur ces données.

Tous les chiffres viennent des fichiers de `tcga/` ; `RESULTATS.md` (régénéré par `tcga/make_results_md.py`)
contient tous les tableaux.

---

## 2. Contenu

```
workdir/
├── README.md                     ce fichier
├── RESULTATS.md                  tous les tableaux de résultats (généré)
├── NOTES_installation.md         journal chronologique de tout le travail (problèmes, corrections, résultats)
├── install.sh                    installation complète depuis un environnement propre
├── reproduce_all.sh              relance TOUTES les expériences dans l'ordre
├── requirements.txt              versions exactes des bibliothèques utilisées par le projet
├── requirements_freeze_mydocker.txt   pip freeze complet de l'environnement MyDocker (référence)
├── constraints.txt               numpy==1.26.4 (contrainte pour l'installation)
├── demo.ipynb                    notebook de démonstration (aucun entraînement)
├── patches/
│   ├── pvae_tcga_final.patch     TOUTES nos modifications de pvae (git diff sur le commit c04ec21)
│   ├── geoopt_jit.patch          modification de geoopt (git diff sur le commit 010f5bd)
│   ├── pvae_v1_9dec.patch        état intermédiaire (9 déc., avant la version 2) - historique
│   ├── evaluate_v1.py, hierarchy_v1.py, hierarchy_avant_nobounds.csv   anciennes versions - historique
├── pvae_corrections.patch        premier patch (historique, remplacé par patches/pvae_tcga_final.patch)
├── data/                         label.parquet, mRNA_coding.omics.parquet (non fournis : voir §4)
├── figures/                      espaces latents 2D, courbes de convergence
├── tcga/                         nos scripts et nos résultats (CSV, journaux)
├── pvae/                         code de l'article (modifié) ; pvae/experiments/ = modèles entraînés
├── explore_tcga.py, streamlit/   fichiers d'exploration antérieurs (non utilisés par les scripts de résultats)
└── geoopt/                       bibliothèque geoopt (version exigée par pvae, modifiée)
```

Scripts de `tcga/` (dans l'ordre d'utilisation) :

| Script | Rôle | Sortie |
|---|---|---|
| `prepare_tcga.py` | jointure expression / étiquettes, log(1+x), découpage par patient 60/20/20, 2000 gènes les plus variables et z-score calculés sur le pré-entraînement seulement | `tcga/X.npy`, `meta.csv`, `info.json`, `pvae/data/tcga_pretrain.csv` |
| `evaluate.py` | encode tous les échantillons (μ de q(z\|x)), régression logistique, kNN euclidien et kNN hyperbolique entraînés sur le fine-tuning, testés sur le test ; ajoute une référence PCA | `tcga/results.csv`, `latent.npz` dans chaque run |
| `summarize.py`, `summarize_seeds.py` | tableaux récapitulatifs (moyenne ± écart-type sur les graines) | `summary.csv`, `summary_seeds.csv` |
| `hierarchy.py`, `hierarchy_summary.py` | rayons sains / tumeurs, rapports de distances sous-type / type / inter-types | `hierarchy.csv`, `hierarchy_summary.csv` |
| `plot_latent.py` | figure de l'espace latent 2D (test) | `figures/latent_*.png` |
| `test_nll.py` | reconstruction, KL, -ELBO, NLL IWAE sur le vrai test | `test_metrics.csv` |
| `convergence.py` | courbes de perte, variation sur les 20 dernières epochs | `convergence.csv`, `figures/convergence.png` |
| `split_check.py` | vérifie le découpage interne 70/30 de pvae au niveau patient | `split_check.csv` |
| `finetune.py` | probe / finetune / scratch avec la même tête linéaire ; `--raw` = régression logistique sur les gènes | `finetune_results.csv` |
| `verify.py` | vérification finale (poids, initialisation, unicité des runs, IWAE, sonde) | `verify.log`, `finetune_summary.csv` |
| `make_results_md.py` | génère `RESULTATS.md` | `RESULTATS.md` |
| `make_demo_notebook.py` | génère `demo.ipynb` | `demo.ipynb` |
| `audit.py`, `patch_v2.py` | outils ponctuels de l'audit du 9 déc. (historique ; `patch_v2.py` est déjà inclus dans le patch final) | |
| `run_all.sh`, `run_seeds.sh`, `run_night.sh`, `run_steps.sh` | scripts tels qu'ils ont réellement été lancés (historique) ; `reproduce_all.sh` les remplace | |

---

## 3. Environnement utilisé et installation

### 3.1 Environnement testé

* MyDocker (CentraleSupélec), image « IA GPU - Torch - python3.12 », GPU **Tesla V100S-PCIE-32GB**.
* Python 3.12.3 ; environnement virtuel `~/workdir/venv-gpu`.
* Bibliothèques principales (liste exacte dans `requirements.txt`) :

| Bibliothèque | Version utilisée | Version du dépôt pvae (2019-2022) |
|---|---|---|
| torch | 2.14.1+cu126 | 1.3.1 |
| torchvision | 0.29.1+cu126 | 0.4.2 |
| numpy | 1.26.4 | 1.22.0 |
| scipy | 1.17.1 | 1.3.2 |
| scikit-learn | 1.9.1 | 0.21.3 |
| pandas / pyarrow | 2.3.3 / 25.0.1 | (non utilisés) |
| matplotlib / seaborn | 3.11.1 / 0.13.2 | - / 0.9.0 |
| geoopt | commit `010f5bdf6d6cf217fb47a767e2d93e39369e4cb2` (modifié) | même commit |
| pvae | commit `c04ec2149fc4d37fd83946a366780816c0cbe3c0` (modifié) | - |

Pourquoi ces choix :
* **torch compilé pour CUDA 12.6** : le torch fourni par l'image ne contient plus de code pour l'architecture du V100
  (sm_70) et plante avec `CUBLAS_STATUS_ARCH_MISMATCH` ; la version cu126 la contient encore.
* **numpy 1.26.4** (dernière série 1.x, fixée par `constraints.txt`) : le code de 2019 (geoopt, pvae) n'a pas été
  écrit pour numpy 2 ; nous sommes restés sur numpy 1.x pour limiter les incompatibilités.
* **geoopt au commit 010f5bd** : c'est la version exigée par pvae (API de 2019). Le décorateur `@torch.jit.script`
  de deux fichiers utilise `torch.solve` et `torch.qr`, supprimés des versions récentes de torch : il est
  commenté (`patches/geoopt_jit.patch`) ; les fonctions restent identiques, seulement non compilées.
* geoopt doit être installé avec `pip install . --no-deps` (l'installation en mode éditable ne s'importe pas).

Remarque : sur MyDocker le venv a été créé avec `--system-site-packages`, il voit donc aussi les paquets de l'image
(`requirements_freeze_mydocker.txt`, 265 lignes). `requirements.txt` ne garde que les bibliothèques réellement
utilisées par le projet, avec leurs versions exactes ; c'est ce fichier qu'utilise `install.sh`.

### 3.2 Installation depuis un environnement propre

Prérequis : Linux x86_64, GPU NVIDIA avec un pilote compatible CUDA 12.6, Python 3.12, git.
Les scripts utilisent des chemins fixes : **le projet doit se trouver dans `~/workdir`**.

```bash
mkdir -p ~/workdir && cd ~/workdir
tar xzf pvae_tcga_projet.tar.gz --strip-components=1     # archive du projet
bash install.sh
```

`install.sh` fait, dans l'ordre :
1. crée `venv-gpu` (Python 3.12) et installe `requirements.txt` (index PyTorch cu126) ;
2. clone geoopt, se place sur le commit 010f5bd, applique `patches/geoopt_jit.patch`, installe avec `--no-deps` ;
3. si `pvae/` n'est pas déjà présent (archive), clone pvae, se place sur le commit c04ec21 et applique
   `patches/pvae_tcga_final.patch` ;
4. télécharge les données TCGA si elles manquent (§4) ;
5. installe le noyau Jupyter `venv-gpu` pour le notebook ;
6. vérifie que torch voit le GPU et que geoopt et pvae s'importent.

---

## 4. Données

Source : dossier Google Drive indiqué dans `Projets_2627.xlsx` (sujets TCGA de M. Hamidi) :
<https://drive.google.com/drive/folders/1FzvH_hLan5-ISk38I_XBVojcvRQ1h_WR>.
Fichiers utilisés, à placer dans `~/workdir/data/` :

* `label.parquet` : 10374 échantillons, colonnes `sampleID`, `patient`, `sample_type` (Tumour / Normal),
  `cancer_type` (18 types de tumeur + Normal), `subtype` (73 sous-types) ;
* `mRNA_coding.omics.parquet` : 9349 échantillons × 19887 gènes (expression ARNm), colonne `caseID`.

`install.sh` essaie `gdown --folder` ; si Google refuse (quota), télécharger les deux fichiers à la main.

Préparation : `venv-gpu/bin/python tcga/prepare_tcga.py`

1. jointure : `sampleID` = 16 premiers caractères de `caseID` ;
2. `log(1 + x)` ;
3. **découpage par patient** (`StratifiedGroupKFold`, 5 plis, `random_state=0`, stratifié sur le type) :
   pré-entraînement 60 % (5609 échantillons, 5181 patients), fine-tuning 20 % (1870, 1728 patients),
   test 20 % (1870, 1726 patients) ; 8680 tumeurs et 669 tissus sains au total ;
   un patient n'apparaît que dans une seule partie (vérifié par une assertion) ;
4. 2000 gènes les plus variables, **calculés sur le pré-entraînement seulement** ;
5. z-score avec les moyennes et écarts-types **du pré-entraînement seulement**, valeurs bornées à [-10, 10] ;
6. sous-types valides (67 classes) : tumeurs dont le sous-type est connu et ne finit pas par `.NA` ; pour la classification,
   on garde les sous-types présents au moins 3 fois dans le fine-tuning.

Le pré-entraînement (SSL = entraînement du VAE, sans étiquette) n'utilise que la partie pré-entraînement.
Les classifieurs sont entraînés sur la partie fine-tuning ; la partie test n'est utilisée qu'à la fin.

---

## 5. Reproduire les expériences

Tout relancer : `bash reproduce_all.sh` (à lancer dans un `~/workdir` sans résultats : les scripts **ajoutent**
des lignes aux CSV ; le script refuse de démarrer si `tcga/results.csv` existe déjà, sauf avec `FORCE=1`).
Les sorties de chaque entraînement vont dans `/tmp/<nom>.out` et dans `pvae/experiments/<...>/run.log`.

Durées observées sur V100S (horaires des journaux `tcga/run_*.log`) : un pré-entraînement TCGA (150 epochs) prend
1 à 2 min pour le VAE et 3 à 4 min pour le PVAE float64 ; MNIST 13 min (VAE) et 36 min (P-VAE gyroplan) ;
NLL de test des 32 modèles 1 min ; les 108 fine-tunings 11 min. Au total, environ 3 heures. Les étapes et commandes :

### 5.1 Reproduction MNIST (article, commandes du README de pvae)

```bash
cd ~/workdir/pvae
export PVAE_F64=0 PVAE_BOUNDS=0          # comme l'article : float32, sans nos bornes
COMMON="--model mnist --enc Wrapped --latent-dim 2 --hidden-dim 600 --lr 5e-4 --epochs 80 --save-freq 80 \
        --batch-size 128 --iwae-samples 5000 --seed 1"
../venv-gpu/bin/python pvae/main.py $COMMON --manifold Euclidean --prior Normal --posterior Normal --dec Wrapped --name mnist/vae_d2_s1
../venv-gpu/bin/python pvae/main.py $COMMON --manifold PoincareBall --c 0.7 --prior WrappedNormal --posterior WrappedNormal \
       --dec Geo --name mnist/pvae_c0.7_geo_d2_s1
```
Résultat : dernière ligne `mlik` de `experiments/mnist/*/*/run.log`.

### 5.2 Pré-entraînement SSL sur TCGA

Options communes (identiques pour le VAE et le PVAE, fixées a priori, sans réglage sur le test) :
```
--model csv --data-params tcga_pretrain --data-size 2000 --enc Wrapped --dec Wrapped --hidden-dim 256
--num-hidden-layers 2 --epochs 150 --save-freq 50 --lr 1e-3 --batch-size 128 --iwae-samples 500
```
Tous les modèles TCGA sont entraînés en **float64** (`PVAE_F64=1`). Chaque entraînement est suivi de `evaluate.py`.

| Expériences | Noms des runs | Options propres | Graines |
|---|---|---|---|
| VAE euclidien | `vae_d{2,5,10}_s{1,2,3}` | `--manifold Euclidean --prior Normal --posterior Normal` | 1, 2, 3 |
| **PVAE final (sans bornes)** | `pvae_d{2,5,10}_c1_nb_s{1,2,3}` | `PVAE_BOUNDS=0 --manifold PoincareBall --c 1.0 --prior WrappedNormal --posterior WrappedNormal` | 1, 2, 3 |
| PVAE avec bornes (historique) | `pvae_d{2,5,10}_c1`, `pvae_d{2,5,10}_c1_s{2,3}` | idem avec `PVAE_BOUNDS=1` | 1 ; 2, 3 |
| Ablation courbure (avec bornes) | `pvae_d2_c0.3`, `pvae_d2_c3` | `--c 0.3` / `--c 3.0` | 1 |
| Ablation décodeur gyroplan (avec bornes) | `pvae_d{2,5,10}_c1_geo` | `--dec Geo` | 1 |

### 5.3 Analyses (aucun nouvel entraînement de VAE)

```bash
cd ~/workdir/pvae; PY=~/workdir/venv-gpu/bin/python; T=~/workdir/tcga
$PY $T/summarize.py; $PY $T/summarize_seeds.py                       # encodeur gelé + sklearn
$PY $T/hierarchy.py $(ls -d experiments/tcga/*/*/); $PY $T/hierarchy_summary.py
$PY $T/plot_latent.py <run_d2> <c>                                  # figures (c absent pour le VAE)
$PY $T/test_nll.py $(ls -d experiments/tcga/*/*/)                    # vrai test, K_IWAE=500, N_ELBO=10
$PY $T/convergence.py
$PY $T/split_check.py <runs>                                         # découpage interne de pvae
$PY $T/finetune.py --raw                                             # régression logistique sur les gènes
$PY $T/finetune.py $(ls -d experiments/tcga/vae_d*_s*/*/ experiments/tcga/pvae_d*_c1_nb_s*/*/)   # 108 fine-tunings
$PY $T/verify.py > $T/verify.log
cd ~/workdir && $PY tcga/make_results_md.py
```

`finetune.py` : pour chaque modèle et chaque tâche, trois modes avec la même tête linéaire
(entrée : log₀(μ), application logarithme à l'origine, identité pour le VAE) et les mêmes réglages
(Adam, lr 1e-3, weight decay 1e-5, lots de 64, 200 epochs au plus, arrêt précoce de patience 20 sur le F1 macro
d'une validation = 15 % des **patients** du fine-tuning) :
* `probe` : encodeur pré-entraîné gelé ;
* `finetune` : encodeur pré-entraîné, tout est entraîné (la courbure c reste fixe) ;
* `scratch` : même architecture initialisée au hasard (graine du run), sans pré-entraînement.
6 configurations × 3 graines × 3 modes × 2 tâches = 108 entraînements.

### 5.4 Démonstration

```bash
cd ~/workdir && venv-gpu/bin/python -m nbconvert --to notebook --execute --inplace demo.ipynb
```
ou ouvrir `demo.ipynb` dans VSCode / Jupyter avec le noyau `venv-gpu`. Le notebook ne ré-entraîne rien
(environ 1 min 40 sur MyDocker) : il charge les modèles déjà entraînés, encode les données en direct, trace le disque de
Poincaré, calcule des distances hyperboliques, classe un patient du test et affiche les tableaux de résultats.

---

## 6. Modifications du code d'origine

### 6.1 pvae (`patches/pvae_tcga_final.patch`, 7 fichiers, 24 lignes ajoutées, 7 retirées)

| Fichier | Modification | Raison |
|---|---|---|
| `datasets/datasets.py` | `astype(float)` / `astype(int)` au lieu de `np.float` / `np.int` | supprimés dans numpy ≥ 1.24 |
| `distributions/riemannian_normal.py` | `int(manifold.dim)` | la dimension était un tenseur GPU, erreur cuda / cpu |
| `distributions/hyperspherical_uniform.py` | `torch.tensor([(float(dim) + 1) / 2])` | même problème |
| `ops/manifold_layers.py` | `expand(*input.shape[:-1], out_features, in_features)` | le décodeur gyroplan (`--dec Geo`) plantait avec les versions récentes de torch |
| `models/tabular.py` | pas de heatmap au-delà de 100 variables ; `PVAE_SAVE_SPLIT` sauvegarde les indices du découpage interne | le tracé de 2000 gènes bloquait l'entraînement ; vérification du découpage (§8.1) |
| `main.py` | `PVAE_F64=1` → `torch.set_default_dtype(torch.float64)` ; `Distribution.set_default_validate_args(False)` ; options enregistrées dans `args` | float64 (§6.3) ; la validation des distributions (active depuis torch 1.8) rejetait la RelaxedBernoulli de MNIST |
| `models/architectures.py` (`EncWrapped`, `EncMob`) | bornes optionnelles `PVAE_BOUNDS=1` (PVAE seulement) : ‖μ‖ tangent ≤ 3, σ ≤ 1 | tentative contre l'instabilité float32 ; **désactivées pour le modèle final** |

Variables d'environnement ajoutées : `PVAE_F64` (0 par défaut = comportement d'origine), `PVAE_BOUNDS`
(1 par défaut ; `0` = code d'origine), `PVAE_SAVE_SPLIT` (chemin où sauver les indices du découpage interne).
Avec `PVAE_F64=0 PVAE_BOUNDS=0`, le comportement numérique est celui de l'article (utilisé pour MNIST).

### 6.2 Adaptation à TCGA

pvae lit des données tabulaires via `--model csv --data-params <nom>` (fichier `pvae/data/<nom>.csv`, avec en-tête,
dernière colonne = étiquette ignorée par le VAE). Vraisemblance : loi normale sur les 2000 gènes standardisés.
Encodeur et décodeur : MLP à 2 couches cachées de 256 neurones ; pour le PVAE, μ est envoyé sur la boule par
l'application exponentielle à l'origine (encodeur « Wrapped »), a priori et a posteriori normales enveloppées.

### 6.3 Historique du problème numérique (float32, bornes, float64)

1. Premier entraînement du PVAE sur TCGA en float32 : KL ≈ -9·10⁸. L'optimiseur exploitait une erreur d'arrondi :
   près du bord de la boule, log q(z|x) recalculé via l'application logarithme devient faux en float32.
2. Corrections ajoutées le 9 déc. : passage en float64 **et** bornes sur l'encodeur. Les bornes ont aussi été
   appliquées par erreur au VAE, ce qui a écrasé son espace latent en d = 10 (tous les μ au rayon 3) : bornes
   limitées au PVAE et VAE ré-entraîné.
3. Étape 4 (10 déc.) : PVAE ré-entraîné en float64 **sans bornes** (3 graines × 3 dimensions) : l'entraînement
   est stable et les résultats sont équivalents. **Les bornes sont donc inutiles ; le PVAE final est le PVAE
   float64 sans bornes** (`_nb_`, `_nobounds`). Les runs avec bornes sont gardés comme historique et pour les ablations.

---

## 7. Résultats

Voir `RESULTATS.md` (tableaux complets) et `NOTES_installation.md` (journal). Points principaux :

| Mesure | Meilleur | Remarque |
|---|---|---|
| MNIST NLL, d = 2 | P-VAE 143,40 (article 143,8) ; VAE 144,51 (article 144,5) | une graine |
| TCGA NLL test, d = 10 | VAE 2109,3 ; PVAE sans bornes 2109,7 | écart inférieur à l'écart-type entre graines |
| Type, encodeur gelé + logreg sklearn | VAE d10 94,3 % ; PVAE d10 sans bornes 93,9 % | |
| **Type, toutes méthodes** | **PVAE d10 scratch 96,9 % ± 0,2** | finetune 96,7 %, gènes bruts 96,5 % |
| **Sous-type, toutes méthodes** | **logreg sur les 2000 gènes 78,0 %** | meilleur réseau : PVAE d10 scratch 72,9 % |
| Effet du SSL | positif pour PVAE d2 (type) et d5 (sous-type), négatif pour VAE d2, nul en d10 | voir détail par graine |
| PCA de même dimension | nettement plus faible en d = 2 et 5 | les VAE apprennent une meilleure représentation compacte |

---

## 8. Limites scientifiques identifiées pendant les audits

### 8.1 Découpage interne de pvae (validation 70/30)
`main.py` coupe le fichier de pré-entraînement en 70 % / 30 % avec `random_split` **par échantillon** : environ
10,6 % des échantillons de cette validation interne ont un autre échantillon du même patient dans l'entraînement
interne (`tcga/split_check.csv`). **Cela n'a influencé ni les poids ni les hyperparamètres** : pvae sauvegarde le
modèle à chaque epoch et nous utilisons la dernière epoch (pas de choix du meilleur checkpoint, pas d'arrêt précoce),
et les hyperparamètres ont été fixés a priori. La fuite touche seulement les valeurs « test loss / mlik » affichées
dans les journaux de pvae ; nous ne les utilisons pas : les métriques génératives rapportées sont calculées sur le
**vrai test** par `test_nll.py`. Les découpages pré-entraînement / fine-tuning / test sont, eux, faits par patient.
Conséquence secondaire : le VAE n'est entraîné que sur 70 % de la partie pré-entraînement (3926 échantillons sur 5609),
les 30 % restants ne servant qu'à cet affichage.

### 8.2 Sonde linéaire PyTorch (mode `probe`)
La sonde PyTorch de `finetune.py` est nettement moins bonne qu'une régression logistique sklearn sur exactement les
mêmes représentations, même sans standardisation (VAE d2 : 58,7 % contre 81,9 % ; PVAE d2 : 48,2 % contre 77,0 %).
La cause est l'optimisation de la sonde (Adam, lr 1e-3, arrêt précoce), pas la standardisation (`verify.log`, point 7).
**Pour mesurer la qualité d'un encodeur gelé, il faut citer les résultats sklearn** (`summary_seeds.csv`) ; le mode
`probe` ne sert qu'à contrôler que l'encodeur gelé ne change pas. Les modes `finetune` et `scratch` utilisent la
même tête et les mêmes réglages : leur comparaison reste équitable.

### 8.3 Nombre d'échantillons IWAE
Sur TCGA, la NLL est estimée avec K = 500 échantillons d'importance (et l'ELBO avec 10 tirages), contre 5000 dans
l'article pour MNIST. L'estimateur IWAE donne une borne supérieure de -log p(x) qui se resserre quand K augmente :
les valeurs absolues sont donc légèrement pessimistes. Tous les modèles TCGA utilisent le même K = 500 et les mêmes
1870 échantillons de test, la comparaison entre modèles reste équitable ; un K plus grand changerait surtout la
valeur absolue. Les valeurs ne sont pas comparables à celles de MNIST (autre type de données, 2000 variables continues).

### 8.4 Variabilité et tests statistiques
3 graines par configuration principale, une seule graine pour les ablations (courbure, décodeur gyroplan) et pour
MNIST ; un seul découpage patient (`random_state=0`) : la variance due au découpage n'est pas mesurée. Pas de test
statistique formel. Les écarts de quelques dixièmes de point (par exemple 96,9 % contre 96,5 %) sont de l'ordre de
l'écart-type : on ne peut pas conclure qu'une méthode est meilleure. La régression logistique sur les gènes est
déterministe (une seule valeur, sans écart-type). Les calculs sur GPU ne sont pas parfaitement déterministes : une
nouvelle exécution peut donner des valeurs légèrement différentes.

### 8.5 Hyperparamètres et convergence
Mêmes hyperparamètres pour le VAE et le PVAE, fixés a priori (pas de recherche d'hyperparamètres, courbure c = 1
pour le modèle principal). La perte varie encore de 0,03 à 0,3 % sur les 20 dernières epochs (`convergence.csv`) :
les modèles sont proches de la convergence mais pas totalement stabilisés.

### 8.6 Ablations faites avec les bornes
Les ablations sur la courbure (c = 0,3 ; 3) et le décodeur gyroplan ont été faites avec le PVAE à bornes, avant de
montrer que les bornes étaient inutiles ; elles se comparent donc au PVAE à bornes (`pvae_d*_c1`), pas au PVAE final.

### 8.7 Ce qui n'a pas été fait
* Normale riemannienne (`RiemannianNormal`) : trop lente sur TCGA (plus de 3 minutes sans finir la première epoch :
  échantillonnage par rejet sur CPU), abandonnée.
* Les autres expériences de l'article (arbres synthétiques, graphes, autres dimensions et courbures sur MNIST)
  n'ont pas été reproduites.
* Les modèles fine-tunés ne sont pas sauvegardés (seulement leurs scores).

---

## 9. Différences entre notre reproduction et l'article

| Point | Article | Nous |
|---|---|---|
| Données | arbres synthétiques (diffusion branchante), MNIST, graphes | MNIST (une configuration) + **TCGA** (nouveau) |
| MNIST | plusieurs dimensions et courbures, moyenne sur plusieurs runs | d = 2, c = 0,7, décodeur gyroplan, une graine, 80 epochs |
| Logiciels | torch 1.3.1, geoopt 2019 | torch 2.14.1 (cu126), geoopt 2019 sans compilation JIT, pvae corrigé (patch de 7 fichiers) |
| Précision | float32 | float32 pour MNIST ; float64 pour TCGA (instabilité en float32 sur TCGA) |
| Encodeur | sans bornes | sans bornes pour les modèles finaux ; bornes testées puis abandonnées |
| Évaluation | NLL IWAE (K = 5000) | MNIST : K = 5000 ; TCGA : K = 500 sur un vrai test par patient, + classification, fine-tuning, hiérarchie |
| Validation | jeu de test du dataset | découpage interne de pvae conservé pour l'affichage seulement ; test séparé par patient |

---

## 10. Utilisation de l'IA

Conformément aux consignes, nous déclarons avoir utilisé un assistant d'IA (Claude, Anthropic) pendant ce projet :
aide à la compréhension de l'article, à l'installation de l'environnement, à l'écriture et à la correction des
scripts, à l'audit scientifique des résultats et à la rédaction de cette documentation. Les choix expérimentaux,
la vérification des résultats et leur interprétation ont été discutés et validés par le binôme.
*(À adapter par le binôme avant le rendu.)*
