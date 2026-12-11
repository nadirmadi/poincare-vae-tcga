# Installation et corrections (8 dec 2026)
- Python a utiliser : ~/workdir/venv-gpu/bin/python (PyTorch 2.14.1+cu126, compatible V100)
- Le PyTorch systeme (nv26.08) ne supporte pas le V100 (sm_70) : CUBLAS_STATUS_ARCH_MISMATCH
- geoopt : commit 010f5bd (2019), decorateurs torch.jit.script desactives dans geoopt/linalg (torch.solve/torch.qr supprimes)
- datasets.py : np.float/np.int -> float/int (NumPy recent)
- riemannian_normal.py + hyperspherical_uniform.py : dim sur GPU -> int/float (erreur cuda/cpu)
- manifold_layers.py (GeodesicLayer) : expand(*input.shape[:-1], ...) (bug quand z est 2D)
- CSVDataset ignore la 1re ligne : mettre un en-tete dans le CSV TCGA

# Donnees TCGA et adaptation (9 dec 2026)
- Fichiers : data/label.parquet (10374 echantillons, 19 cancer_type dont Normal, 73 subtypes) et data/mRNA_coding.omics.parquet (9349 x 19887 genes)
- Jointure : les 16 premiers caracteres de caseID = sampleID (9349 / 9349 retrouves)
- Valeurs brutes non transformees (max 293869, 12 % de zeros) -> log(1+x)
- Decoupage PAR PATIENT (StratifiedGroupKFold, seed 0) : pretrain 5609 / finetune 1870 / test 1870 echantillons, aucun patient partage
- 2000 genes les plus variables + z-score, calcules sur le pre-entrainement uniquement (pas de fuite)
- Sous-types : vides pour OV, CESC, SARC ; '.NA' exclus ; 5587 tumeurs avec sous-type, 67 classes
- Script : tcga/prepare_tcga.py ; CSV pvae : pvae/data/tcga_pretrain.csv (avec en-tete)

# Probleme numerique decouvert sur TCGA (PVAE)
- Symptome : KL estimee tres negative (-9e8), perte de test absurde
- Cause : log q(z|x) est recalcule a partir de z via logmap ; en float32, pres du bord de la boule, l'erreur d'arrondi depasse sigma -> densite fausse ; l'encodeur l'exploite
- Solutions : (1) calcul en float64 (PVAE_F64=1, patch dans main.py) ; (2) bornes dans l'encodeur : norme tangente de mu <= 3, sigma <= 1 (architectures.py), appliquees aux deux modeles
- tabular.py : figures de reconstruction desactivees au-dela de 100 variables (heatmap 64x2000 trop lente)

# Evaluation
- tcga/evaluate.py : encode mu, classifieurs entraines sur finetune, testes sur test ; taches type (tumeurs, 18 classes) et sous-type
- Classifieurs : regression logistique (sur log0(mu) pour le PVAE), kNN-15 euclidien, kNN-15 hyperbolique (PVAE) ; reference PCA de meme dimension
- Series : tcga/run_all.sh ; resultats : tcga/results.csv ; journal : tcga/run_all.log

# Premiers resultats (9 dec, 150 epochs, 1 seule graine) - voir tcga/summary.csv
- Type de cancer (acc / F1 macro, test) : d2 VAE kNN 0.870/0.858, PVAE c1 kNN 0.866/0.844 ; d5 VAE 0.923, PVAE 0.906 ; d10 VAE logreg 0.939/0.932, PVAE 0.940/0.932 ; PCA d2 0.51, d10 0.889
- Sous-type (logreg) : d10 VAE 0.709/0.557, PVAE 0.706/0.539
- NLL test : d2 VAE 2188.8 / PVAE 2192.9 ; d10 2090.5 / 2089.3
- Courbure (d2, kNN type) : c=0.3 0.848, c=1 0.866, c=3 0.835
- Conclusion provisoire : PVAE ~ VAE (ecarts de l'ordre du bruit), les deux >> PCA en petite dimension
- RiemannianNormal : trop lente (>3 min sans finir la 1re epoch, echantillonnage par rejet sur CPU) -> abandonnee pour l'instant

# Correction du protocole + resultats sur 3 graines (9 dec, soir)
- Les bornes de l'encodeur (norme tangente de mu <= 3, sigma <= 1) ne s'appliquent plus qu'au PVAE : en d10 elles collaient tous les mu du VAE au rayon 3. VAE relance sans bornes (graines 1-3) ; PVAE graines 1-3 ; ablation Geo graine 1
- Tableau complet : tcga/summary_seeds.csv (moyenne +/- ecart-type)
- Type de cancer, accuracy : d2 kNN VAE 0.870+/-0.007 / PVAE 0.871+/-0.004 ; d5 kNN 0.911+/-0.001 / 0.911+/-0.007 ; d10 logreg 0.943+/-0.001 / 0.938+/-0.002 ; PCA d2 0.51, d10 0.889
- Sous-type, logreg d10 : VAE 0.710+/-0.006 / PVAE 0.713+/-0.008
- NLL test : d2 2189.5 / 2195.6 ; d5 2112.9 / 2116.7 ; d10 2089.8 / 2091.5 (VAE / PVAE)
- Decodeur Geo (graine 1) : NLL moins bonne (d2 2184.4, d5 2139.9, d10 2152.9) ; type kNN d2 0.876, d5 0.908, d10 0.920
- Hierarchie (tcga/hierarchy.csv) : sous-type < type < inter-types pour tous les modeles ; tissus sains plus loin du centre que les tumeurs pour TOUS les modeles (pas specifique a l'hyperbolique)
- Conclusion : PVAE = VAE a l'ecart-type pres sur TCGA ; les deux >> PCA en petite dimension

# Journal des modifications - 10 dec (nuit), suite a l'audit
- Sauvegarde avant modification : patches/pvae_v1_9dec.patch, patches/evaluate_v1.py, patches/hierarchy_v1.py
- Patch v2 (tcga/patch_v2.py) :
  * bornes de l'encodeur PVAE rendues optionnelles : PVAE_BOUNDS=1 (defaut, = runs du 9 dec) / 0 (modele original de l'article)
  * main.py enregistre PVAE_F64 et PVAE_BOUNDS dans args (pvae_f64, pvae_bounds) ; les scripts d'evaluation relisent ces options
  * tabular.py : PVAE_SAVE_SPLIT=<fichier.npy> sauvegarde les indices du decoupage interne 70/30 (verification par patient)
  * evaluate.py / hierarchy.py : suffixes _nobounds / Geo dans les noms de configuration
- main.py : torch.distributions.Distribution.set_default_validate_args(False). Raison : PyTorch >= 1.8 verifie les
  parametres des distributions ; pvae (ecrit pour PyTorch 1.3, ou cette verification n'existait pas) donne des logits
  a RelaxedBernoulli pour MNIST -> ValueError. On retrouve exactement le comportement d'origine.
- Nouveaux scripts : tcga/test_nll.py (etape 3), tcga/finetune.py (etape 2), tcga/audit.py, tcga/run_night.sh
- run_night.sh (lance 23h44) : MNIST VAE puis PVAE c=0.7 Geo (commandes exactes du README de l'article : 80 epochs,
  IWAE 5000, float32, sans bornes, graine 1) ; puis PVAE TCGA float64 SANS bornes, d2/d5/d10, graines 1-3

# Resultats du 10 dec (nuit) - etapes 1 a 5
## Etape 1 : reproduction MNIST (reglages exacts du README, 1 graine, PyTorch 2.14)
- VAE d2 : NLL test 144.51 (article : 144.5) ; PVAE c=0.7 dec Geo d2 : 143.40 (article, Wrapped c=0.7 : 143.8)
- Meme conclusion que l'article : PVAE meilleur que le VAE en dimension 2 (ecart 1.1 contre 0.7 dans l'article)
## Etape 4 : PVAE float64 SANS bornes (3 graines) : entrainement stable, resultats identiques a la version bornee
- -> c'est le float64 qui corrige le bug numerique ; les bornes etaient inutiles. Modele principal retenu : PVAE sans bornes
## Etape 3 : metriques sur le VRAI jeu de test (tcga/test_metrics_summary.csv, NLL IWAE K=500)
- NLL d2 : VAE 2214.7+/-4.5 | PVAE 2221.1+/-2.4 | PVAE sans bornes 2223.5+/-4.0
- NLL d5 : VAE 2137.1+/-0.2 | PVAE 2139.9+/-1.4 | sans bornes 2137.6+/-1.1
- NLL d10 : VAE 2109.3+/-0.5 | PVAE 2110.8+/-0.4 | sans bornes 2109.7+/-0.7
- Geo (1 graine) : d2 2211.3 (meilleur), d5 2167.2, d10 2174.6 (moins bons) ; c=0.3 2229.8 ; c=3 2226.1
## Etape 5a : convergence (tcga/convergence.csv, figures/convergence.png) : la perte baisse encore de ~0.1-0.2 % sur les
   20 dernieres epochs (pas de plateau strict), de la meme facon pour VAE et PVAE -> comparaison equitable
## Etape 5b : decoupage interne 70/30 (tcga/split_check.csv) : decoupage IDENTIQUE pour VAE, PVAE, sans bornes et Geo a
   graine et dimension egales ; ~10.6 % des echantillons de validation interne (178/1683) ont leur patient dans
   l'entrainement interne -> concerne seulement les NLL de validation des journaux, pas l'etape 3 (vrai test)
## Etape 2 : fine-tuning (tcga/finetune_summary.csv ; brut d'origine : finetune_results_brut.csv)
- Type (acc) : RAW logreg 2000 genes 0.965 ; d10 VAE finetune 0.956 / scratch 0.958 / probe 0.921 ;
  d10 PVAE finetune 0.967 / scratch 0.969 / probe 0.919 ; d2 VAE 0.885 / 0.902 / 0.623 ; d2 PVAE 0.757 / 0.709 / 0.497
- Sous-type (acc / F1) : RAW 0.780 / 0.681 ; d10 VAE finetune 0.715 / scratch 0.717 ; d10 PVAE 0.718 / 0.729
- Conclusions : le pre-entrainement SSL n'ameliore pas la classification une fois l'encodeur fine-tune (finetune ~ scratch),
  et la regression logistique sur les genes bruts est la meilleure reference ; en d2 le PVAE se fine-tune moins bien
- Limite : la sonde lineaire torch (probe, sans standardisation) est moins bonne que la logreg sklearn de evaluate.py
- Defaut corrige : finetune.py a ecrit --raw puis les autres lignes avec des colonnes differentes dans le meme CSV ;
  fichier reconstruit (aucune valeur perdue, 2 + 108 lignes)

# Verification finale (10 dec, 2h) - tcga/verify.py, sortie : tcga/verify.log
1. Poids : probe -> 0/10 tenseurs de l'encodeur modifies ; finetune -> 6/10 modifies (couches cachees + fc21 ; fc22 = sigma
   et la courbure ne recoivent pas de gradient, c'est normal). Controle reproduit les valeurs du CSV (0.587 / 0.904).
2. Scratch : poids differents des poids pre-entraines, reproductibles a graine egale, differents entre graines.
3. 108 fine-tunings : 108 combinaisons uniques (6 configs x 3 graines x 3 modes x 2 taches), 0 doublon de metriques,
   chaque ligne pointe vers le run pre-entraine de la meme graine.
5. NLL test : 32 modeles, K_IWAE = 500, N_ELBO = 10, 1870 echantillons de test pour chaque modele.
6. main.py sauvegarde le modele a CHAQUE epoch (lignes 178-179) : le modele final est la derniere epoch, aucune selection
   de checkpoint ni arret precoce ; la validation interne ne sert qu'a afficher test loss / mlik. La fuite de 10.6 %
   n'a donc influence ni les poids ni les hyperparametres ; elle ne touche que les NLL "validation" des journaux,
   remplacees par les NLL sur le vrai test (etape 3).
7. Sonde torch (probe) nettement moins bonne que la logreg sklearn, MEME sans standardisation (VAE d2 : 0.587 contre
   0.819 ; PVAE d2 : 0.482 contre 0.770). Cause : optimisation insuffisante (Adam lr 1e-3, early stopping), pas la
   standardisation. -> pour l'encodeur gele, utiliser la logreg sklearn (evaluate.py / summary_seeds.csv).
8. Figures et hierarchie completees avec le PVAE sans bornes : figures/latent_pvae_d2_c1_nobounds.png ;
   hierarchy.csv regenere (ancien : patches/hierarchy_avant_nobounds.csv) ; memes conclusions.
# Conclusion SSL nuancee (par graine) :
- PVAE d2 type : finetune > scratch pour les 3 graines (0.760/0.771/0.739 contre 0.732/0.730/0.665) -> SSL utile
- VAE d2 type : scratch >= finetune pour les 3 graines (0.910/0.897/0.900 contre 0.904/0.861/0.888)
- Sous-type d5 : finetune > scratch (PVAE 0.604 vs 0.552 ; VAE 0.671 vs 0.651, ecarts proches de l'ecart-type)
- d10 : aucune difference ; la logreg sur les 2000 genes reste la meilleure (type 0.965, sous-type 0.780)

# Etapes 6 et 7 (10 dec, 11h30-13h) : documentation, reproductibilite, notebook (aucune nouvelle experience)
- MyDocker s'etait arrete dans la nuit (minuteur) : environnement relance, workdir intact.
- README.md : installation, donnees, commandes de chaque experience, modifications du code, resultats, limites, differences
  avec l'article, declaration d'usage de l'IA (a adapter par le binome).
- RESULTATS.md genere par tcga/make_results_md.py (tableaux lus dans les CSV, aucun calcul nouveau).
- install.sh (installation depuis un environnement propre) ; reproduce_all.sh (toutes les experiences dans l'ordre,
  sans la normale riemannienne) ; tcga/hierarchy_summary.py (remplace la commande python -c du 10 dec).
- requirements.txt : versions exactes des bibliotheques utilisees ; requirements_freeze_mydocker.txt : pip freeze complet
  (le venv voit aussi les paquets de l'image : --system-site-packages).
- patches/pvae_tcga_final.patch (git diff complet de pvae) et patches/geoopt_jit.patch (git diff de geoopt).
- demo.ipynb genere par tcga/make_demo_notebook.py, execute sans erreur (1 min 38) ; figures extraites :
  figures/demo_1.png (VAE vs disque de Poincare), demo_2.png (echantillon sur le disque), demo_3.png (reconstruction).
  Valeurs recalculees en direct identiques a verify.log (logreg sklearn graine 1 : VAE d2 0.779, PVAE d2 0.794,
  VAE d10 0.944, PVAE d10 0.938) ; distance au centre PVAE d2 graine 1 : sains 2.96, tumeurs 2.32.
- Correction de lecture : meilleur score type = PVAE d10 scratch 0.969 +/- 0.002 (et non la logreg 0.965) ;
  meilleur sous-type = logreg sur les genes 0.780.

# Finalisation (11 dec 2026, apres un audit externe du depot) : aucun VAE re-entraine
- Copie de travail : ~/projet_final (le dossier ~/workdir n'a pas ete modifie ; sauvegarde des CSV :
  archives/sauvegarde_avant_finalisation_20261211_0101.tar.gz et archives/md5_csv_avant_finalisation.txt).
- Chemins portables : tcga/paths.py (dossier du projet = parent de tcga/ ; PVAE_RESULTS_DIR, PVAE_EXP_TCGA,
  PVAE_FIG_DIR, RESULTATS_MD pour ecrire ailleurs). install.sh et reproduce_all.sh trouvent leur dossier tout seuls.
- finetune.py : schema CSV fixe de 12 colonnes pour --raw et les autres modes (avant : --raw ecrivait 8 colonnes et les
  autres modes 12 dans un autre ordre, d'ou finetune_results_brut.csv decale, corrige a la main le 10 dec.) ;
  safe_append refuse d'ecrire sous un en-tete different (teste sur une copie de finetune_results_brut.csv : refus,
  fichier inchange) ; options --out, --save-dir, --tasks, --modes ; float32 documente.
- evaluate.py recreait les modeles en float32 : precision_check.py (32 runs) -> ecarts negligeables sauf PVAE c = 3
  (kNN hyperbolique type 0.785 -> 0.719). evaluate.py corrige (precision de l'entrainement) ; 32 encodeurs geles
  re-evalues (tcga/run_reeval_float64.sh) ; anciens fichiers dans tcga/archive_eval_float32/.
- main.py : commit git facultatif (ZIP sans .git) ; split_check.py : plus de fichier /tmp perime, erreur si main.py echoue.
- prepare_tcga.py : controles NaN / inf / negatifs / doublons / etiquettes contradictoires (tout conforme),
  tcga/standardization.npz ; regenere X.npy, meta.csv, info.json, tcga_pretrain.csv identiques octet par octet.
- reproduce_all.sh reecrit : arret a la premiere erreur, dossiers neufs reproductions/<TAG> et pvae/experiments/<TAG>,
  verification des runs (un seul dossier neuf, model.rar, ligne mlik), comparaison des donnees, controle des effectifs ;
  QUICK=1 pour un test rapide.
- 5 fine-tunings relances avec --save-dir (checkpoints_finetune/) : valeurs identiques a finetune_results.csv.
- results/mnist/ (json + images) ; notebook enrichi (exploration, MNIST, architecture, sous-type en direct, modele
  fine-tune, MSE, graphiques des CSV) ; README (Quick Start, procedures, fichiers a recuperer, precision par etape,
  drop_last, test consulte) ; dossier streamlit/ supprime (Hello World inutilise).

# Corrections ciblees (11 dec 2026, apres un second audit) : aucun entrainement relance
- Hierarchie : 4 sous-types partages par COAD et STAD (GI.CIN, GI.GS, GI.HM-SNV, GI.MSI ; l'audit en citait 3).
  hierarchy.py utilise 3 categories disjointes (meme type ET meme sous-type / meme type autre sous-type / types
  differents) ; 2630 paires COAD/STAD etaient comptees deux fois ; recalcul depuis latent.npz ; anciens fichiers dans
  tcga/archive_hierarchie_v1/ ; st change de 0.03 au plus, conclusions inchangees. 1111 tumeurs du test (pas 1500).
- Sous-types : 23 echantillons du test (6 classes rares) exclus, et non 6 echantillons.
- make_results_md.py : epochs et echantillons IWAE MNIST lus dans args.json (corrects en mode QUICK).
- install.sh : echec gdown signale, pas d'ecrasement, source unique, verification SHA-256 (data_checksums.sha256).
- Notebook : reconstruction dans le parcours de soutenance ; seules les colonnes utilisees de label.parquet affichees
  (pas de survie / statut vital) ; texte hierarchie mis a jour. README : redistribution (politique GDC), hierarchie.
