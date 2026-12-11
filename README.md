# Poincaré VAE sur TCGA : reproduction et adaptation

Projet d'évaluation, M2 Systèmes Autonomiques (Université d'Évry Paris-Saclay), sujet n°6 de `Projets_2627.xlsx`,
encadrant M. Hamidi. Binôme : Nadir MADI, Faressi Elhadj MADANI.

Article : E. Mathieu, C. Le Lan, C. J. Maddison, R. Tomioka, Y. W. Teh,
*Continuous Hierarchical Representations with Poincaré Variational Auto-Encoders*, NeurIPS 2019.
Code d'origine : <https://github.com/emilemathieu/pvae> (commit `c04ec21`).

## En bref

Nous avons fait tourner le code de l'article sur les versions actuelles de PyTorch, retrouvé ses résultats MNIST, puis
adapté le **Poincaré VAE** (espace latent hyperbolique) et un **VAE euclidien** à des données d'expression génique de
cancers (**TCGA** : 9349 échantillons, 2000 gènes retenus, 18 types de tumeurs et 61 sous-types utilisés en
classification). Les deux modèles sont **pré-entraînés sans étiquette** (SSL), puis comparés sur la reconstruction,
l'espace latent et la classification du type et du sous-type (encodeur gelé, vrai fine-tuning, ou entraînement sans
pré-entraînement), avec un découpage **par patient** pré-entraînement / fine-tuning / test.

* **MNIST (d = 2, une graine)** : VAE 144,51 (article 144,5) ; P-VAE 143,40 (article 143,8).
* **TCGA, vraisemblance** : P-VAE et VAE très proches (d = 10 : 2109,7 contre 2109,3).
* **Type de cancer** : meilleur score P-VAE d = 10 sans pré-entraînement, 96,9 % ± 0,2 (F1 macro 0,964), proche du
  P-VAE fine-tuné (96,7 %) et d'une régression logistique sur les gènes prétraités (96,5 %).
* **Sous-type** : la régression logistique sur les 2000 gènes prétraités reste la meilleure (78,0 %, F1 0,681).
* **SSL** : pas de bénéfice systématique (utile pour le P-VAE en d = 2, pas pour le VAE en d = 2, pas d'écart mesurable en d = 10).
* **Difficulté principale** : instabilité numérique du P-VAE en float32 sur TCGA (KL ≈ −9·10⁸), résolue en float64.

| VAE euclidien (d = 2) | Poincaré VAE (d = 2, c = 1) |
|---|---|
| ![VAE](figures/latent_vae_d2_s1.png) | ![P-VAE](figures/latent_pvae_d2_c1_nobounds.png) |

Espaces latents des échantillons du **test** (patients jamais vus), une couleur par type de cancer.
Autres figures : `figures/` (convergence, autres courbures) et `results/mnist/` (reconstructions MNIST).

---

## Quick Start

### Prérequis

* **Matériel** : GPU NVIDIA conseillé (testé sur Tesla V100S 32 Go, MyDocker CentraleSupélec) ; environ 10 Go de
  disque (environnement Python ~6,5 Go, données ~0,8 Go, modèles ~0,4 Go) ; 16 Go de RAM conseillés pour le
  prétraitement (matrice 9349 × 19887). Le notebook et les scripts basculent sur le CPU sans GPU, mais nous ne les
  avons pas testés sur CPU.
* **Logiciel** : Linux x86_64, Python 3.12, git, pilote NVIDIA compatible CUDA 12.6 ; bibliothèques de
  `requirements.txt` (torch 2.14.1+cu126, numpy 1.26.4, scikit-learn 1.9.1, …) installées par `install.sh`.
* Le projet peut être placé **dans n'importe quel dossier** : les scripts trouvent leur dossier tout seuls
  (`tcga/paths.py`) ; il n'est plus nécessaire d'utiliser `~/workdir`.

### Récupérer le projet

Depuis git :
```bash
git clone https://github.com/nadirmadi/poincare-vae-tcga.git
cd poincare-vae-tcga
bash install.sh
```

Depuis le ZIP GitHub (bouton *Code → Download ZIP*) : le dossier n'a pas de `.git`, ce qui ne pose plus de problème
(`pvae/main.py` écrit « unknown » à la place du commit dans `args.txt`).
```bash
unzip poincare-vae-tcga-main.zip
cd poincare-vae-tcga-main
bash install.sh
```

`install.sh` crée `venv-gpu/`, installe les bibliothèques, télécharge geoopt au bon commit et le corrige, installe le
noyau Jupyter, puis essaie de télécharger les données TCGA (§ Données).

### Fichiers absents du dépôt GitHub (à récupérer séparément)

Le dépôt ne contient **ni les données, ni les modèles pré-entraînés** (trop lourds, et données qui ne sont pas à nous).
Le notebook en a besoin :

| Fichier | Taille | Comment l'obtenir |
|---|---|---|
| `data/label.parquet`, `data/mRNA_coding.omics.parquet` | ~800 Mo | dossier Google Drive du sujet (§ Données) ; `install.sh` essaie `gdown` |
| `tcga/X.npy` (données prétraitées) | 72 Mo | `venv-gpu/bin/python tcga/prepare_tcga.py` à partir des deux fichiers Parquet (~30 s). Le résultat est **identique octet par octet** à celui de nos expériences (vérifié le 11 déc. 2026 avec `cmp`) |
| `pvae/experiments/tcga/<run>/<date>/model.rar` (+ `args.rar`, `run.log`, …) | 9 Mo par run | archive **`pvae_tcga_modeles.tar.gz`** à joindre à la *Release* GitHub du dépôt (onglet *Releases*) ; à décompresser à la racine du projet : `tar xzf pvae_tcga_modeles.tar.gz` |
| `checkpoints_finetune/*.pt` (5 modèles fine-tunés) | 12 Mo | inclus dans le dépôt ; recréables avec la commande du § Reproduire, étape 7 |

**Redistribution des données (vérifiée le 11 déc. 2026).** Les niveaux d'expression ARNm et les annotations
cliniques de TCGA sont des données dérivées en **accès ouvert** au NCI Genomic Data Commons (seules les données brutes,
les génotypes et les mutations non validées sont en accès contrôlé). Le GDC n'impose aucune restriction à l'analyse ou
à la publication des données ouvertes, à part l'interdiction de toute tentative de ré-identification des participants,
et demande de citer la source. Sources : <https://gdc.cancer.gov/analyze-data/data-analysis-policies>,
<https://gdc.cancer.gov/about-gdc/gdc-faqs>,
<https://www.cancer.gov/ccg/research/genome-sequencing/tcga/using-tcga-data/types>.
Ce que publie le dépôt : `tcga/meta.csv` (identifiants TCGA anonymisés, type de tissu, type et sous-type de cancer,
partie du découpage) et, dans le notebook, les 20 premières lignes des étiquettes (mêmes colonnes ; les colonnes
cliniques de `label.parquet`, survie et statut vital, ne sont pas affichées) et 20 × 10 valeurs d'expression.
Ce que nous ne publions pas : les fichiers Parquet et `tcga/X.npy`, car ce sont des fichiers préparés et distribués par
l'enseignant, dont l'origine exacte (version, normalisation) n'est pas documentée ; `tcga/X.npy` se régénère exactement
à partir des fichiers Parquet (empreintes SHA-256 dans `data_checksums.sha256`). Avant de rendre le dépôt **public**,
confirmer avec M. Hamidi qu'il accepte la publication de `meta.csv` et des extraits du notebook. Les modèles sont mis en
Release plutôt que dans git à cause de leur taille.

Archive des modèles : `pvae_tcga_modeles.tar.gz` est créée par
```bash
tar czf pvae_tcga_modeles.tar.gz pvae/experiments/tcga pvae/experiments/mnist
```
(dans notre environnement MyDocker ; elle contient les 32 runs TCGA et les 2 runs MNIST, avec leurs journaux).

### Exécuter uniquement le notebook de démonstration

Une fois `install.sh` lancé, les données préparées et les modèles décompressés :
```bash
venv-gpu/bin/python tcga/prepare_tcga.py              # seulement si tcga/X.npy manque
venv-gpu/bin/python -m nbconvert --to notebook --execute --inplace demo.ipynb
```
ou ouvrir `demo.ipynb` dans Jupyter / VS Code avec le noyau « Python (venv-gpu, PVAE) ». Le notebook ne ré-entraîne
**aucun VAE** ; il entraîne seulement des classifieurs légers (régressions logistiques) et relit les modèles
fine-tunés ; environ 1 à 2 minutes sur GPU. Sa première cellule indique les fichiers manquants. Les sections marquées
★ forment un parcours de 4 à 5 minutes pour la soutenance. Sans les fichiers, on peut lire ses sorties directement
sur GitHub (le notebook est enregistré exécuté).

### Reproduire tous les entraînements

```bash
bash reproduce_all.sh                 # environ 3 h sur V100S
QUICK=1 bash reproduce_all.sh         # test rapide de toute la chaîne (2 epochs, 1 graine, d = 2 ; ~7 min)
```
Chaque exécution écrit dans des dossiers **neufs** : `reproductions/<TAG>/` (CSV, figures, `RESULTATS.md`, journaux
détaillés) et `pvae/experiments/<TAG>/` (modèles) ; les résultats du dépôt (`tcga/*.csv`, `figures/`,
`pvae/experiments/tcga/`) ne sont jamais modifiés. Le script s'arrête à la première erreur, vérifie que les données
régénérées sont identiques à `tcga/X.npy`, que chaque entraînement produit exactement un nouveau run complet (aucun
ancien checkpoint réutilisé), écrit les CSV avec un schéma de colonnes fixe et contrôle à la fin le nombre de runs et
de lignes de chaque CSV. Détails : § 5.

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
    les 2000 gènes prétraités (96,5 %). Les écarts entre ces trois valeurs sont de l'ordre de l'écart-type :
    ils ne permettent pas de classer ces méthodes (et ne démontrent pas non plus qu'elles sont équivalentes).
  * sous-type : meilleur score = **régression logistique sur les 2000 gènes prétraités : 78,0 %** (F1 macro 0,681) ;
    meilleur modèle profond : PVAE d = 10 scratch, 72,9 % ± 0,8. La régression logistique est entraînée sur toute la
    partie fine-tuning, les réseaux sur 85 % seulement (15 % des patients servent à l'arrêt précoce) : elle dispose
    donc d'environ 15 % d'exemples étiquetés de plus.
* **Effet du pré-entraînement SSL : pas de bénéfice systématique ; il dépend de la configuration.**
  Il aide nettement le PVAE en dimension 2 (type : 75,7 % contre 70,9 %, meilleur pour les 3 graines) et un peu
  la dimension 5 pour les sous-types (PVAE 60,4 % contre 55,2 % ; VAE 67,1 % contre 65,1 %, écarts proches de
  l'écart-type) ; il n'aide pas le VAE en dimension 2 (88,5 % contre 90,2 %) ; en dimension 10, pas d'écart mesurable
  (écarts inférieurs à l'écart-type entre graines).
* **Espace latent** : la hiérarchie est visible dans tous les modèles (distance moyenne, trois catégories disjointes :
  même type et même sous-type < même type et autre sous-type < types différents) ; les tissus sains sont plus loin du
  centre que les tumeurs, dans tous les modèles. TCGA n'est pas une hiérarchie strictement arborescente : quatre
  sous-types (GI.CIN, GI.GS, GI.HM-SNV, GI.MSI) sont partagés par COAD et STAD.
  Le PVAE ne donne pas une hiérarchie plus marquée que le VAE sur ces données.

Tous les chiffres viennent des fichiers de `tcga/` (encodeurs gelés ré-évalués en float64 le 11 déc. 2026, voir § 6.4) ; `RESULTATS.md` (régénéré par `tcga/make_results_md.py`)
contient tous les tableaux.

---

## 2. Contenu

```
./                                (dossier du projet : n'importe où)
├── README.md                     ce fichier
├── RESULTATS.md                  tous les tableaux de résultats (généré par tcga/make_results_md.py)
├── NOTES_installation.md         journal chronologique de tout le travail (problèmes, corrections, résultats)
├── install.sh                    installation complète depuis un environnement propre
├── reproduce_all.sh              relance TOUTES les expériences dans un dossier neuf (QUICK=1 : test rapide)
├── requirements.txt              versions exactes des bibliothèques utilisées par le projet
├── requirements_freeze_mydocker.txt   pip freeze complet de l'environnement MyDocker (référence)
├── constraints.txt               numpy==1.26.4 (contrainte pour l'installation)
├── demo.ipynb                    notebook de démonstration (exécuté ; aucun VAE ré-entraîné)
├── checkpoints_finetune/         5 encodeurs + têtes fine-tunés (tcga/finetune.py --save-dir), utilisés par le notebook
├── results/mnist/                résultats MNIST légers : mnist_results.json, reconstructions, images générées
├── figures/                      espaces latents 2D, courbes de convergence, figures du notebook
├── tcga/                         nos scripts et nos résultats (CSV, journaux)
│   └── archive_eval_float32/     résultats de l'encodeur gelé AVANT la ré-évaluation float64 (historique)
├── patches/
│   ├── pvae_tcga_final.patch     TOUTES nos modifications de pvae (git diff sur le commit c04ec21)
│   ├── geoopt_jit.patch          modification de geoopt (git diff sur le commit 010f5bd)
│   ├── pvae_v1_9dec.patch        état intermédiaire (9 déc., avant la version 2) - historique
│   ├── evaluate_v1.py, hierarchy_v1.py, hierarchy_avant_nobounds.csv   anciennes versions - historique
├── pvae_corrections.patch        premier patch (historique, remplacé par patches/pvae_tcga_final.patch)
├── pvae/                         code de l'article (modifié) ; pvae/experiments/ = modèles (absents de GitHub)
├── explore_tcga.py               exploration initiale des données (non utilisé par les scripts de résultats)
├── data/                         label.parquet, mRNA_coding.omics.parquet (absents de GitHub : § 4)
└── geoopt/                       bibliothèque geoopt, téléchargée et corrigée par install.sh (absente de GitHub)
```

Scripts de `tcga/` (dans l'ordre d'utilisation) :

| Script | Rôle | Sortie |
|---|---|---|
| `paths.py` | chemins du projet (portables) et écriture des CSV avec un schéma de colonnes fixe (`safe_append`) | |
| `prepare_tcga.py` | contrôles (NaN, infinis, négatifs, identifiants dupliqués), jointure expression / étiquettes, log(1+x), découpage par patient 60/20/20, 2000 gènes les plus variables et z-score calculés sur le pré-entraînement seulement | `tcga/X.npy`, `meta.csv`, `info.json`, `standardization.npz`, `pvae/data/tcga_pretrain.csv` |
| `evaluate.py` | encode tous les échantillons (μ de q(z\|x), modèle recréé dans sa précision d'entraînement, float64), régression logistique, kNN euclidien et kNN hyperbolique entraînés sur le fine-tuning, testés sur le test ; ajoute une référence PCA | `tcga/results.csv`, `latent.npz` dans chaque run |
| `precision_check.py` | compare l'encodage et les scores en float32 et float64 (aucun entraînement) | `precision_check.csv`, `precision_check_latent.csv` |
| `summarize.py`, `summarize_seeds.py` | tableaux récapitulatifs (moyenne ± écart-type sur les graines) | `summary.csv`, `summary_seeds.csv` |
| `hierarchy.py`, `hierarchy_summary.py` | rayons sains / tumeurs ; distances moyennes entre tumeurs du test (1111) en trois catégories disjointes : même type et sous-type / même type, autre sous-type / types différents | `hierarchy.csv`, `hierarchy_summary.csv` (anciens : `tcga/archive_hierarchie_v1/`) |
| `plot_latent.py` | figure de l'espace latent 2D (test) | `figures/latent_*.png` |
| `test_nll.py` | reconstruction, KL, -ELBO, NLL IWAE sur le vrai test | `test_metrics.csv` |
| `convergence.py` | courbes de perte, variation sur les 20 dernières epochs | `convergence.csv`, `figures/convergence.png` |
| `split_check.py` | vérifie le découpage interne 70/30 de pvae au niveau patient | `split_check.csv` |
| `finetune.py` | probe / finetune / scratch avec la même tête linéaire ; `--raw` = régression logistique sur les 2000 gènes prétraités ; `--save-dir` sauvegarde encodeur + tête ; schéma CSV fixe (12 colonnes) | `finetune_results.csv`, `checkpoints_finetune/` |
| `verify.py` | vérification finale (poids, initialisation, unicité des runs, IWAE, sonde) | `verify.log`, `finetune_summary.csv` |
| `make_results_md.py` | génère `RESULTATS.md` | `RESULTATS.md` |
| `make_demo_notebook.py` | génère `demo.ipynb` | `demo.ipynb` |
| `export_mnist_results.py` | copie les résultats MNIST dans un dossier léger | `results/mnist/` |
| `run_reeval_float64.sh` | ré-évaluation float64 des 32 encodeurs gelés du 11 déc. (historique, tel que lancé) | `tcga/*.csv`, `tcga/archive_eval_float32/` |
| `audit.py`, `patch_v2.py` | outils ponctuels de l'audit du 9 déc. (historique ; `patch_v2.py` est déjà inclus dans le patch final) | |
| `run_all.sh`, `run_seeds.sh`, `run_night.sh`, `run_steps.sh` | scripts tels qu'ils ont réellement été lancés (historique, chemins `~/workdir` d'origine) ; `reproduce_all.sh` les remplace | |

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

Voir le Quick Start (git clone ou ZIP, puis `bash install.sh`). `install.sh` fait, dans l'ordre :
1. crée `venv-gpu` (Python 3.12) et installe `requirements.txt` (index PyTorch cu126) ;
2. clone geoopt, se place sur le commit 010f5bd, applique `patches/geoopt_jit.patch`, installe avec `--no-deps` ;
3. si `pvae/` n'est pas déjà présent, clone pvae, se place sur le commit c04ec21 et applique
   `patches/pvae_tcga_final.patch` (dans le dépôt GitHub, `pvae/` est déjà présent et déjà corrigé) ;
4. télécharge les données TCGA si elles manquent (§ 4) ;
5. installe le noyau Jupyter `venv-gpu` pour le notebook ;
6. vérifie que torch voit le GPU et que geoopt et pvae s'importent.

**Ce qui a été réellement testé** : l'environnement MyDocker décrit au § 3.1 (installé pas à pas les 8-10 déc.,
puis toutes les expériences) ; le 11 déc., une copie du projet hors de `~/workdir` (chemins portables), la
régénération des données (identiques octet par octet), `QUICK=1 bash reproduce_all.sh` (test minimal : VAE, P-VAE,
P-VAE Geo et MNIST entraînés 1 à 2 epochs, puis toute la chaîne d'analyse) de bout en bout (journal : `tcga/test_reproduce_quick_11dec.log`, tous les contrôles « OK ») et le notebook depuis un
noyau neuf. **`install.sh` n'a pas été relancé dans un environnement
entièrement vierge** (nouvelle machine, sans le venv existant) : cette étape n'est pas vérifiée.

---

## 4. Données

Source : dossier Google Drive indiqué dans `Projets_2627.xlsx` (sujets TCGA de M. Hamidi) :
<https://drive.google.com/drive/folders/1FzvH_hLan5-ISk38I_XBVojcvRQ1h_WR>.
Fichiers utilisés, à placer dans `data/` (dossier du projet) :

* `label.parquet` : 10374 échantillons, colonnes `sampleID`, `patient`, `sample_type` (Tumour / Normal),
  `cancer_type` (18 types de tumeur + Normal), `subtype` (73 sous-types) ;
* `mRNA_coding.omics.parquet` : 9349 échantillons × 19887 gènes (expression ARNm), colonne `caseID`.

Les sous-types ne forment pas un arbre strict : GI.CIN, GI.GS, GI.HM-SNV et GI.MSI (sous-types gastro-intestinaux)
apparaissent à la fois dans COAD et dans STAD. Les étiquettes de classification ne sont pas modifiées (une même
étiquette GI.CIN désigne une seule classe) ; seule la mesure de hiérarchie en tient compte (§ 8.9).

`install.sh` essaie `gdown --folder` ; si Google refuse (quota), télécharger les deux fichiers à la main.

Préparation : `venv-gpu/bin/python tcga/prepare_tcga.py` (environ 30 s)

0. contrôles : aucun `caseID` ni `sampleID` dupliqué dans l'expression, aucun nom de gène dupliqué, aucune valeur NaN,
   infinie ou négative, pas d'étiquettes contradictoires pour un même `sampleID` (le script s'arrête sinon ; sur nos
   fichiers : tout est conforme, valeurs de 0 à 293 869, 12,3 % de zéros) ;
1. jointure : `sampleID` = 16 premiers caractères de `caseID` ;
2. `log(1 + x)` ;
3. **découpage par patient** (`StratifiedGroupKFold`, 5 plis, `random_state=0`, stratifié sur le type) :
   pré-entraînement 60 % (5609 échantillons, 5181 patients), fine-tuning 20 % (1870, 1728 patients),
   test 20 % (1870, 1726 patients) ; 8680 tumeurs et 669 tissus sains au total ;
   un patient n'apparaît que dans une seule partie (vérifié par une assertion) ;
4. 2000 gènes les plus variables, **calculés sur le pré-entraînement seulement** ;
5. z-score avec les moyennes et écarts-types **du pré-entraînement seulement**, valeurs bornées à [-10, 10] ;
6. sous-types valides (67 classes) : tumeurs dont le sous-type est connu et ne finit pas par `.NA` ; pour la classification,
   on garde les **61 sous-types** présents au moins 3 fois dans le fine-tuning (1093 exemples de fine-tuning, 1088 de
   test ; 23 échantillons du test, appartenant à 6 sous-types plus rares, sont exclus). Ces 61 classes ne sont pas toutes présentes
   dans la validation interne du fine-tuning ni dans le test ; le F1 macro de scikit-learn est calculé sur les
   classes présentes dans les vraies étiquettes ou les prédictions ;
7. `tcga/standardization.npz` : ordre des gènes, moyennes et écarts-types (de log(1+x), pré-entraînement), borne ;
   un nouvel échantillon se prétraite par `clip((log1p(x[genes]) - mean) / std, -10, 10)`.

Les données ou le découpage n'ont pas été modifiés le 11 déc. : la nouvelle version du script régénère exactement les
mêmes fichiers (`cmp` sur `X.npy`, `meta.csv`, `info.json`, `tcga_pretrain.csv`).

Le pré-entraînement (SSL = entraînement du VAE, sans étiquette) n'utilise que la partie pré-entraînement.
Les classifieurs sont entraînés sur la partie fine-tuning ; aucun réglage d'entraînement n'a été choisi sur le test.
Le test a cependant déjà été **consulté** au cours du projet, au moment de choisir les modèles finaux (§ 8.4).

---

## 5. Reproduire les expériences

Tout relancer : `bash reproduce_all.sh` (environ 3 h sur V100S ; `QUICK=1` pour un test rapide de la chaîne :
2 epochs, une graine, d = 2, K_IWAE = 10, fine-tuning de 2 epochs ; `TAG=nom` pour nommer la sortie ;
`PYTHON=...` pour un autre interpréteur). Fonctionnement :
* `set -Eeuo pipefail` et un `trap` : arrêt à la première erreur, avec la ligne fautive ;
* sorties dans des dossiers **neufs** : `reproductions/<TAG>/` (journal complet `reproduce.log`, sortie de chaque
  étape et de chaque entraînement dans `logs/`, CSV dans `resultats/`, `figures/`, `RESULTATS.md`) et
  `pvae/experiments/<TAG>/` (modèles) ; les fichiers du dépôt ne sont pas modifiés (variables `PVAE_RESULTS_DIR`,
  `PVAE_EXP_TCGA`, `PVAE_FIG_DIR`, `RESULTATS_MD` lues par `tcga/paths.py`) ;
* données régénérées dans `reproductions/<TAG>/prep/` et comparées octet par octet à celles du projet (arrêt si elles
  diffèrent ; copiées si elles manquent) ;
* chaque entraînement doit créer exactement un nouveau dossier de run, avec `model.rar` et la ligne finale `mlik` dans
  `run.log` : un ancien checkpoint ne peut pas être évalué à sa place ;
* CSV écrits avec un schéma de colonnes fixe (`safe_append` refuse d'écrire sous un en-tête différent) ;
* contrôle final : nombre de runs TCGA (32) et MNIST (2), lignes de `results.csv` (186), `test_metrics.csv` (32),
  `hierarchy.csv` (32), `finetune_results.csv` (110).

Durées observées sur V100S (horaires des journaux `tcga/run_*.log`) : un pré-entraînement TCGA (150 epochs) prend
1 à 2 min pour le VAE et 3 à 4 min pour le PVAE float64 ; MNIST 13 min (VAE) et 36 min (P-VAE gyroplan) ;
NLL de test des 32 modèles 1 min ; les 108 fine-tunings 11 min. Les étapes et commandes, lancées depuis le dossier
du projet :

### 5.1 Reproduction MNIST (article, commandes du README de pvae)

```bash
cd pvae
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
PY=venv-gpu/bin/python; RUNS=$(ls -d pvae/experiments/tcga/*/*/)
for R in $RUNS; do $PY tcga/evaluate.py $R; done                    # encodeur gelé + sklearn (float64)
$PY tcga/summarize.py; $PY tcga/summarize_seeds.py
$PY tcga/hierarchy.py $RUNS; $PY tcga/hierarchy_summary.py
$PY tcga/plot_latent.py <run_d2> <c>                                # figures (c absent pour le VAE)
$PY tcga/test_nll.py $RUNS                                          # vrai test, K_IWAE=500, N_ELBO=10
$PY tcga/convergence.py
$PY tcga/split_check.py <runs>                                      # découpage interne de pvae
$PY tcga/finetune.py --raw                                          # régression logistique sur les gènes prétraités
$PY tcga/finetune.py $(ls -d pvae/experiments/tcga/vae_d*_s*/*/ pvae/experiments/tcga/pvae_d*_c1_nb_s*/*/)   # 108 fine-tunings
$PY tcga/finetune.py --modes finetune --save-dir checkpoints_finetune $(ls -d pvae/experiments/tcga/pvae_d10_c1_nb_s1/*/ pvae/experiments/tcga/vae_d10_s1/*/)
$PY tcga/finetune.py --modes finetune --tasks type --save-dir checkpoints_finetune $(ls -d pvae/experiments/tcga/pvae_d2_c1_nb_s1/*/)
$PY tcga/verify.py > tcga/verify.log
$PY tcga/make_results_md.py; $PY tcga/export_mnist_results.py
```
(les deux commandes `--save-dir` ont été relancées le 11 déc. avec `--out` vers un fichier temporaire : elles
redonnent exactement les valeurs de `finetune_results.csv` pour ces 5 entraînements.)

`finetune.py` : pour chaque modèle et chaque tâche, trois modes avec la même tête linéaire
(entrée : log₀(μ), application logarithme à l'origine, identité pour le VAE) et les mêmes réglages
(Adam, lr 1e-3, weight decay 1e-5, lots de 64, 200 epochs au plus, arrêt précoce de patience 20 sur le F1 macro
d'une validation = 15 % des **patients** du fine-tuning) :
* `probe` : encodeur pré-entraîné gelé ;
* `finetune` : encodeur pré-entraîné, entraîné avec la tête (la courbure c reste fixe) ; la tête ne lit que μ, donc la
  branche σ (`fc22`) ne reçoit pas de gradient et n'est pas modifiée (vérifié par `verify.py`, point 1) ;
* `scratch` : même architecture initialisée au hasard (graine du run), sans pré-entraînement.
6 configurations × 3 graines × 3 modes × 2 tâches = 108 entraînements. Les réseaux sont entraînés sur 85 % de la partie
fine-tuning (type : 1474 exemples, validation 262 ; sous-type : 929, validation 164), la régression logistique `--raw`
sur 100 % (1736 et 1093).

### 5.4 Démonstration

```bash
venv-gpu/bin/python tcga/make_demo_notebook.py        # régénère demo.ipynb (facultatif)
venv-gpu/bin/python -m nbconvert --to notebook --execute --inplace demo.ipynb
```
ou ouvrir `demo.ipynb` avec le noyau `venv-gpu`. Le notebook ne ré-entraîne aucun VAE ; il entraîne seulement des
classifieurs légers (régressions logistiques) et relit les modèles fine-tunés de `checkpoints_finetune/`. Contenu :
exploration des données (Parquet ou, à défaut, données prétraitées), reproduction MNIST, architecture, espaces
latents, géométrie et hiérarchie, voisins hyperboliques, classification du type et du sous-type, prédiction d'un
modèle fine-tuné, reconstruction (MSE), graphiques de résultats tirés des CSV. Sections ★ = parcours de 4-5 min.

---

## 6. Modifications du code d'origine

### 6.1 pvae (`patches/pvae_tcga_final.patch`, 7 fichiers, 31 lignes ajoutées, 9 retirées)

| Fichier | Modification | Raison |
|---|---|---|
| `datasets/datasets.py` | `astype(float)` / `astype(int)` au lieu de `np.float` / `np.int` | supprimés dans numpy ≥ 1.24 |
| `distributions/riemannian_normal.py` | `int(manifold.dim)` | la dimension était un tenseur GPU, erreur cuda / cpu |
| `distributions/hyperspherical_uniform.py` | `torch.tensor([(float(dim) + 1) / 2])` | même problème |
| `ops/manifold_layers.py` | `expand(*input.shape[:-1], out_features, in_features)` | le décodeur gyroplan (`--dec Geo`) plantait avec les versions récentes de torch |
| `models/tabular.py` | pas de heatmap au-delà de 100 variables ; `PVAE_SAVE_SPLIT` sauvegarde les indices du découpage interne | le tracé de 2000 gènes bloquait l'entraînement ; vérification du découpage (§8.1) |
| `main.py` | `PVAE_F64=1` → `torch.set_default_dtype(torch.float64)` ; `Distribution.set_default_validate_args(False)` ; options enregistrées dans `args` ; commit git lu sans erreur si le dossier n'a pas de `.git` (« unknown ») | float64 (§6.3) ; la validation des distributions (active depuis torch 1.8) rejetait la RelaxedBernoulli de MNIST ; fonctionnement depuis le ZIP GitHub |
| `models/architectures.py` (`EncWrapped`, `EncMob`) | bornes optionnelles `PVAE_BOUNDS=1` (PVAE seulement) : ‖μ‖ tangent ≤ 3, σ ≤ 1 | tentative contre l'instabilité float32 ; **désactivées pour le modèle final** |

Variables d'environnement ajoutées : `PVAE_F64` (0 par défaut = comportement d'origine), `PVAE_BOUNDS`
(1 par défaut ; `0` = code d'origine), `PVAE_SAVE_SPLIT` (chemin où sauver les indices du découpage interne).
Avec `PVAE_F64=0 PVAE_BOUNDS=0`, le comportement numérique est celui de l'article (utilisé pour MNIST).

### 6.2 Adaptation à TCGA

pvae lit des données tabulaires via `--model csv --data-params <nom>` (fichier `pvae/data/<nom>.csv`, avec en-tête,
dernière colonne = étiquette ignorée par le VAE). Vraisemblance : loi normale sur les 2000 gènes standardisés.
Seul μ (branche `fc21`) sert de représentation pour la classification et la hiérarchie ; σ (branche `fc22`) ne sert
qu'au tirage de z et à la KL pendant le pré-entraînement. Encodeur et décodeur : MLP à 2 couches cachées de 256 neurones ; pour le PVAE, μ est envoyé sur la boule par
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
   Ce choix a été fait après avoir regardé, entre autres, les métriques sur le test (§ 8.4).

### 6.4 Précision numérique à chaque étape

| Étape | Précision | Remarque |
|---|---|---|
| Prétraitement (`prepare_tcga.py`) | float32 | `X.npy` est en float32 (log(1+x), z-score) |
| MNIST, entraînement et NLL | float32 | comme l'article (`PVAE_F64=0`) |
| Pré-entraînement TCGA (VAE et P-VAE) | **float64** | `PVAE_F64=1` ; en float32 le P-VAE est instable (§ 6.3) |
| NLL / ELBO sur le test (`test_nll.py`) | float64 | précision de l'entraînement (relue dans `args.rar`) |
| Encodeur gelé (`evaluate.py`, `hierarchy.py`, figures) | float64 depuis le 11 déc. | avant : modèle recréé en float32 (voir ci-dessous) |
| Fine-tuning (`finetune.py`) | float32 | choix explicite, justifié ci-dessous |
| Notebook | float64 (modèles pré-entraînés), float32 (modèles fine-tunés) | comme les scripts |

**Correction du 11 déc. 2026.** `evaluate.py` recréait les modèles en float32 (les poids float64 étaient convertis
au chargement), alors que `test_nll.py` et le notebook restauraient le float64. En float32, geoopt projette μ à
l'intérieur du rayon (1 − 4·10⁻³)/√c, soit d_c(0, μ) ≤ 6,2 pour c = 1 mais seulement ≤ 3,6 pour c = 3, alors que les
μ entraînés en float64 vont jusqu'à 6. `tcga/precision_check.py` a comparé les deux précisions sur les 32 runs
(`tcga/precision_check*.csv`) : pour 31 runs, les écarts sont négligeables (moins de 0,3 point d'accuracy et
de 0,9 point de F1 sur chaque score ; 0,05 point au plus sur les moyennes de `summary_seeds.csv`) ; pour le P-VAE c = 3 (ablation,
une graine), le kNN hyperbolique passe de 0,785 à **0,719** sur le type (F1 0,754 → 0,652) et de 0,504 à 0,489 sur
le sous-type, et ses distances au centre changent. `evaluate.py` est corrigé (précision de l'entraînement) et les
32 encodeurs gelés ont été ré-évalués (`tcga/run_reeval_float64.sh`, sans ré-entraîner de VAE) : `results.csv`,
`summary*.csv`, `hierarchy*.csv`, `latent.npz` et les figures de `figures/` sont à jour ; les anciennes versions sont
dans `tcga/archive_eval_float32/`. Les conclusions ne changent pas (c = 3 était déjà la courbure la moins bonne).

**Pourquoi le fine-tuning reste en float32.** L'instabilité venait de log q(z|x), recalculé à partir de z par
l'application logarithme près du bord : ce terme n'existe pas en classification (perte = entropie croisée sur
log₀(μ)). La projection float32 ne touche que les μ très proches du bord (99 % des μ des modèles finaux sont à
d < 5, maximum observé 6,5 pour un seul run), et les 108 fine-tunings et la référence ont été faits dans le même
réglage, la comparaison reste équitable.

---

## 7. Résultats

Voir `RESULTATS.md` (tableaux complets) et `NOTES_installation.md` (journal). Points principaux :

| Mesure | Meilleur | Remarque |
|---|---|---|
| MNIST NLL, d = 2 | P-VAE 143,40 (article 143,8) ; VAE 144,51 (article 144,5) | une graine |
| TCGA NLL test, d = 10 | VAE 2109,3 ; PVAE sans bornes 2109,7 | écart inférieur à l'écart-type entre graines |
| Type, encodeur gelé + logreg sklearn | VAE d10 94,3 % ; PVAE d10 sans bornes 93,9 % | float64 ; inchangé par la ré-évaluation |
| **Type, toutes méthodes** | **PVAE d10 scratch 96,9 % ± 0,2** | finetune 96,7 %, logreg sur les gènes prétraités 96,5 % |
| **Sous-type, toutes méthodes** | **logreg sur les 2000 gènes 78,0 %** | meilleur réseau : PVAE d10 scratch 72,9 % |
| Effet du SSL | pas de bénéfice systématique : positif pour PVAE d2 (type) et d5 (sous-type), négatif pour VAE d2, pas d'écart mesurable en d10 | voir détail par graine |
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

### 8.4 Utilisation du jeu de test, variabilité et tests statistiques
Le test est séparé par patient et aucun réglage d'entraînement (hyperparamètres, nombre d'epochs, arrêt précoce) n'a
été choisi dessus. Il a cependant été **consulté plusieurs fois** pendant le projet : les bornes appliquées par erreur
au VAE ont été retirées après avoir vu leurs effets sur des résultats qui l'incluaient (c'était une erreur de code,
mais elle a été repérée ainsi), et le choix du P-VAE final sans bornes a été fait après avoir comparé des métriques
de test. Les résultats ne sont donc pas ceux d'un test « vu une seule fois ».

3 graines par configuration principale, une seule graine pour les ablations (courbure, décodeur gyroplan) et pour
MNIST ; un seul découpage patient (`random_state=0`) : la variance due au découpage n'est pas mesurée. Pas de test
statistique formel. Les écarts de quelques dixièmes de point (par exemple 96,9 % contre 96,5 %) sont de l'ordre de
l'écart-type : on ne peut pas conclure qu'une méthode est meilleure, ni, à l'inverse, que les méthodes sont
équivalentes (3 graines ne le permettent pas). La régression logistique sur les gènes est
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
* Les 108 modèles fine-tunés ne sont pas sauvegardés (seulement leurs scores) ; 5 d'entre eux ont été ré-entraînés
  à l'identique avec `--save-dir` pour la démonstration (`checkpoints_finetune/`).

### 8.8 `drop_last` dans les DataLoader de pvae
`models/tabular.py` (code d'origine) crée les deux DataLoader avec `drop_last=True` (lots de 128). Effets :
* entraînement interne (3926 échantillons) : 30 lots complets par epoch, les 86 derniers échantillons du mélange de
  l'epoch ne sont pas vus ; comme le mélange change à chaque epoch, tous les échantillons sont vus au fil des epochs ;
* validation interne (1683 échantillons) : 13 lots, 19 échantillons jamais évalués ; de plus la moyenne affichée est
  divisée par la taille complète du jeu (`len(dataset)`), donc les « test loss / mlik » des journaux de pvae sont
  légèrement sous-estimées en valeur absolue (facteur 1664 / 1683).
Ces valeurs internes ne sont utilisées nulle part dans nos résultats : les métriques génératives rapportées viennent
de `test_nll.py`, qui évalue les 1870 échantillons du vrai test sans `drop_last`. Nous n'avons pas modifié ce
comportement, pour rester fidèles au code de l'article.

---

### 8.9 Mesure de hiérarchie : catégories disjointes (correction du 11 déc. 2026)
La première version de `hierarchy.py` définissait « même sous-type » par la seule égalité de l'étiquette de sous-type.
Comme GI.CIN, GI.GS, GI.HM-SNV et GI.MSI sont partagés par COAD et STAD, 2630 paires de tumeurs du test (sur 1111
tumeurs à sous-type valide) étaient comptées à la fois dans « même sous-type » et dans « types différents ». La version
actuelle utilise trois catégories disjointes : même type **et** même sous-type ; même type et sous-type différent ;
types différents. Recalcul à partir des représentations latentes existantes (`latent.npz`), sans aucun
ré-entraînement ; anciens fichiers dans `tcga/archive_hierarchie_v1/` (et colonne `st_ancien`). Le rapport « même
sous-type » change de 0,03 au plus (par exemple VAE d = 2 : 0,167 → 0,140 ; P-VAE d = 2 : 0,202 → 0,185) ; les
conclusions sont inchangées (st < ty < 1 pour tous les modèles ; pas de hiérarchie plus marquée pour le P-VAE).
Les étiquettes de classification ne sont pas modifiées. Les sous-types partagés montrent que TCGA n'est pas une
hiérarchie strictement arborescente, ce qui limite aussi l'intérêt attendu d'un espace hyperbolique.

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

Conformément aux consignes, nous déclarons avoir utilisé des assistants d'IA (Claude, Anthropic ; un audit du dépôt
a aussi été demandé à ChatGPT) pendant ce projet : aide à la compréhension de l'article, à l'installation de
l'environnement, à l'écriture et à la correction des scripts, à l'audit scientifique des résultats et à la rédaction
de cette documentation. Les choix expérimentaux,
la vérification des résultats et leur interprétation ont été discutés et validés par le binôme.
*(À adapter par le binôme avant le rendu.)*
