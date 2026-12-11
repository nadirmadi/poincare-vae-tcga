# Resultats du projet Poincare VAE sur TCGA

Fichier genere automatiquement par `tcga/make_results_md.py` a partir des CSV de `tcga/`. Moyenne et ecart-type sur les graines quand il y en a plusieurs (n = nombre de graines).


## 1. Reproduction MNIST (article, Table 2, dimension 2)

Valeur = -log p(x) estimee par IWAE sur le jeu de test MNIST a la derniere epoch ; nombre d epochs et d echantillons IWAE lus dans args.json de chaque run (80 et 5000 pour nos resultats ; moins en mode QUICK=1, valeurs alors non comparables a l article). Une seule graine. Article : VAE 144.5, P-VAE (c = 0.7, Wrapped, decodeur Geo) 143.8.

| run | epochs | iwae_samples | nll_iwae_test |
|---|---|---|---|
| pvae_c0.7_geo_d2_s1 | 80 | 5000 | 143.40 |
| vae_d2_s1 | 80 | 5000 | 144.51 |

## 2. Encodeur gele + classifieur sklearn (tcga/summary_seeds.csv)

Classifieurs entraines sur la partie fine-tuning, evalues sur le test. logreg = regression logistique (sur log0(mu) pour le PVAE, standardisee), knn15 = 15 plus proches voisins euclidiens, knn15_hyp = distance hyperbolique. C est la bonne mesure "encodeur gele" (voir limites : sonde PyTorch).


### Tache : type

| model | classifier | n | acc | acc_std | f1 | f1_std |
|---|---|---|---|---|---|---|
| PCA_d10 | knn15 | 1 | 0.868 |  | 0.853 |  |
| PCA_d10 | logreg | 1 | 0.889 |  | 0.875 |  |
| PCA_d2 | knn15 | 1 | 0.510 |  | 0.456 |  |
| PCA_d2 | logreg | 1 | 0.502 |  | 0.389 |  |
| PCA_d5 | knn15 | 1 | 0.789 |  | 0.764 |  |
| PCA_d5 | logreg | 1 | 0.779 |  | 0.757 |  |
| PVAE_d10_c1.0_WrappedNormal | knn15 | 3 | 0.928 | 0.003 | 0.919 | 0.004 |
| PVAE_d10_c1.0_WrappedNormal | knn15_hyp | 3 | 0.905 | 0.013 | 0.895 | 0.012 |
| PVAE_d10_c1.0_WrappedNormal | logreg | 3 | 0.938 | 0.001 | 0.930 | 0.001 |
| PVAE_d10_c1.0_WrappedNormal_Geo | knn15 | 1 | 0.920 |  | 0.908 |  |
| PVAE_d10_c1.0_WrappedNormal_Geo | knn15_hyp | 1 | 0.919 |  | 0.910 |  |
| PVAE_d10_c1.0_WrappedNormal_Geo | logreg | 1 | 0.927 |  | 0.915 |  |
| PVAE_d10_c1.0_WrappedNormal_nobounds | knn15 | 3 | 0.929 | 0.002 | 0.919 | 0.002 |
| PVAE_d10_c1.0_WrappedNormal_nobounds | knn15_hyp | 3 | 0.921 | 0.006 | 0.911 | 0.007 |
| PVAE_d10_c1.0_WrappedNormal_nobounds | logreg | 3 | 0.939 | 0.004 | 0.931 | 0.004 |
| PVAE_d2_c0.3_WrappedNormal | knn15 | 1 | 0.848 |  | 0.825 |  |
| PVAE_d2_c0.3_WrappedNormal | knn15_hyp | 1 | 0.842 |  | 0.819 |  |
| PVAE_d2_c0.3_WrappedNormal | logreg | 1 | 0.775 |  | 0.710 |  |
| PVAE_d2_c1.0_WrappedNormal | knn15 | 3 | 0.871 | 0.004 | 0.854 | 0.008 |
| PVAE_d2_c1.0_WrappedNormal | knn15_hyp | 3 | 0.857 | 0.002 | 0.840 | 0.005 |
| PVAE_d2_c1.0_WrappedNormal | logreg | 3 | 0.828 | 0.014 | 0.787 | 0.021 |
| PVAE_d2_c1.0_WrappedNormal_Geo | knn15 | 1 | 0.876 |  | 0.859 |  |
| PVAE_d2_c1.0_WrappedNormal_Geo | knn15_hyp | 1 | 0.872 |  | 0.856 |  |
| PVAE_d2_c1.0_WrappedNormal_Geo | logreg | 1 | 0.742 |  | 0.700 |  |
| PVAE_d2_c1.0_WrappedNormal_nobounds | knn15 | 3 | 0.861 | 0.016 | 0.841 | 0.019 |
| PVAE_d2_c1.0_WrappedNormal_nobounds | knn15_hyp | 3 | 0.854 | 0.016 | 0.836 | 0.021 |
| PVAE_d2_c1.0_WrappedNormal_nobounds | logreg | 3 | 0.819 | 0.023 | 0.777 | 0.035 |
| PVAE_d2_c3.0_WrappedNormal | knn15 | 1 | 0.836 |  | 0.811 |  |
| PVAE_d2_c3.0_WrappedNormal | knn15_hyp | 1 | 0.719 |  | 0.652 |  |
| PVAE_d2_c3.0_WrappedNormal | logreg | 1 | 0.802 |  | 0.752 |  |
| PVAE_d5_c1.0_WrappedNormal | knn15 | 3 | 0.911 | 0.007 | 0.902 | 0.007 |
| PVAE_d5_c1.0_WrappedNormal | knn15_hyp | 3 | 0.880 | 0.009 | 0.869 | 0.007 |
| PVAE_d5_c1.0_WrappedNormal | logreg | 3 | 0.905 | 0.008 | 0.893 | 0.009 |
| PVAE_d5_c1.0_WrappedNormal_Geo | knn15 | 1 | 0.908 |  | 0.894 |  |
| PVAE_d5_c1.0_WrappedNormal_Geo | knn15_hyp | 1 | 0.900 |  | 0.888 |  |
| PVAE_d5_c1.0_WrappedNormal_Geo | logreg | 1 | 0.899 |  | 0.886 |  |
| PVAE_d5_c1.0_WrappedNormal_nobounds | knn15 | 3 | 0.913 | 0.007 | 0.903 | 0.007 |
| PVAE_d5_c1.0_WrappedNormal_nobounds | knn15_hyp | 3 | 0.904 | 0.011 | 0.893 | 0.010 |
| PVAE_d5_c1.0_WrappedNormal_nobounds | logreg | 3 | 0.910 | 0.009 | 0.898 | 0.012 |
| VAE_d10 | knn15 | 3 | 0.928 | 0.002 | 0.919 | 0.004 |
| VAE_d10 | logreg | 3 | 0.943 | 0.001 | 0.936 | 0.001 |
| VAE_d2 | knn15 | 3 | 0.870 | 0.007 | 0.850 | 0.010 |
| VAE_d2 | logreg | 3 | 0.792 | 0.035 | 0.742 | 0.043 |
| VAE_d5 | knn15 | 3 | 0.911 | 0.001 | 0.899 | 0.002 |
| VAE_d5 | logreg | 3 | 0.908 | 0.004 | 0.895 | 0.006 |

### Tache : subtype

| model | classifier | n | acc | acc_std | f1 | f1_std |
|---|---|---|---|---|---|---|
| PCA_d10 | knn15 | 1 | 0.573 |  | 0.332 |  |
| PCA_d10 | logreg | 1 | 0.610 |  | 0.381 |  |
| PCA_d2 | knn15 | 1 | 0.369 |  | 0.164 |  |
| PCA_d2 | logreg | 1 | 0.318 |  | 0.077 |  |
| PCA_d5 | knn15 | 1 | 0.560 |  | 0.325 |  |
| PCA_d5 | logreg | 1 | 0.510 |  | 0.251 |  |
| PVAE_d10_c1.0_WrappedNormal | knn15 | 3 | 0.667 | 0.009 | 0.450 | 0.015 |
| PVAE_d10_c1.0_WrappedNormal | knn15_hyp | 3 | 0.635 | 0.016 | 0.428 | 0.021 |
| PVAE_d10_c1.0_WrappedNormal | logreg | 3 | 0.713 | 0.008 | 0.551 | 0.011 |
| PVAE_d10_c1.0_WrappedNormal_Geo | knn15 | 1 | 0.623 |  | 0.392 |  |
| PVAE_d10_c1.0_WrappedNormal_Geo | knn15_hyp | 1 | 0.633 |  | 0.436 |  |
| PVAE_d10_c1.0_WrappedNormal_Geo | logreg | 1 | 0.651 |  | 0.462 |  |
| PVAE_d10_c1.0_WrappedNormal_nobounds | knn15 | 3 | 0.660 | 0.011 | 0.449 | 0.014 |
| PVAE_d10_c1.0_WrappedNormal_nobounds | knn15_hyp | 3 | 0.640 | 0.002 | 0.424 | 0.007 |
| PVAE_d10_c1.0_WrappedNormal_nobounds | logreg | 3 | 0.707 | 0.001 | 0.542 | 0.006 |
| PVAE_d2_c0.3_WrappedNormal | knn15 | 1 | 0.567 |  | 0.306 |  |
| PVAE_d2_c0.3_WrappedNormal | knn15_hyp | 1 | 0.567 |  | 0.309 |  |
| PVAE_d2_c0.3_WrappedNormal | logreg | 1 | 0.378 |  | 0.126 |  |
| PVAE_d2_c1.0_WrappedNormal | knn15 | 3 | 0.581 | 0.002 | 0.334 | 0.012 |
| PVAE_d2_c1.0_WrappedNormal | knn15_hyp | 3 | 0.571 | 0.004 | 0.313 | 0.020 |
| PVAE_d2_c1.0_WrappedNormal | logreg | 3 | 0.368 | 0.007 | 0.113 | 0.009 |
| PVAE_d2_c1.0_WrappedNormal_Geo | knn15 | 1 | 0.572 |  | 0.301 |  |
| PVAE_d2_c1.0_WrappedNormal_Geo | knn15_hyp | 1 | 0.563 |  | 0.297 |  |
| PVAE_d2_c1.0_WrappedNormal_Geo | logreg | 1 | 0.422 |  | 0.121 |  |
| PVAE_d2_c1.0_WrappedNormal_nobounds | knn15 | 3 | 0.578 | 0.011 | 0.336 | 0.023 |
| PVAE_d2_c1.0_WrappedNormal_nobounds | knn15_hyp | 3 | 0.569 | 0.011 | 0.320 | 0.009 |
| PVAE_d2_c1.0_WrappedNormal_nobounds | logreg | 3 | 0.361 | 0.019 | 0.103 | 0.018 |
| PVAE_d2_c3.0_WrappedNormal | knn15 | 1 | 0.556 |  | 0.316 |  |
| PVAE_d2_c3.0_WrappedNormal | knn15_hyp | 1 | 0.489 |  | 0.229 |  |
| PVAE_d2_c3.0_WrappedNormal | logreg | 1 | 0.374 |  | 0.127 |  |
| PVAE_d5_c1.0_WrappedNormal | knn15 | 3 | 0.636 | 0.011 | 0.418 | 0.021 |
| PVAE_d5_c1.0_WrappedNormal | knn15_hyp | 3 | 0.606 | 0.013 | 0.388 | 0.018 |
| PVAE_d5_c1.0_WrappedNormal | logreg | 3 | 0.608 | 0.002 | 0.368 | 0.014 |
| PVAE_d5_c1.0_WrappedNormal_Geo | knn15 | 1 | 0.614 |  | 0.398 |  |
| PVAE_d5_c1.0_WrappedNormal_Geo | knn15_hyp | 1 | 0.595 |  | 0.361 |  |
| PVAE_d5_c1.0_WrappedNormal_Geo | logreg | 1 | 0.590 |  | 0.344 |  |
| PVAE_d5_c1.0_WrappedNormal_nobounds | knn15 | 3 | 0.639 | 0.008 | 0.420 | 0.015 |
| PVAE_d5_c1.0_WrappedNormal_nobounds | knn15_hyp | 3 | 0.630 | 0.008 | 0.413 | 0.020 |
| PVAE_d5_c1.0_WrappedNormal_nobounds | logreg | 3 | 0.621 | 0.007 | 0.389 | 0.025 |
| VAE_d10 | knn15 | 3 | 0.664 | 0.005 | 0.451 | 0.008 |
| VAE_d10 | logreg | 3 | 0.710 | 0.006 | 0.555 | 0.022 |
| VAE_d2 | knn15 | 3 | 0.577 | 0.003 | 0.329 | 0.010 |
| VAE_d2 | logreg | 3 | 0.381 | 0.008 | 0.110 | 0.006 |
| VAE_d5 | knn15 | 3 | 0.646 | 0.017 | 0.429 | 0.026 |
| VAE_d5 | logreg | 3 | 0.623 | 0.017 | 0.393 | 0.019 |

## 3. Fine-tuning avec / sans pre-entrainement SSL (tcga/finetune_results.csv)

probe = encodeur SSL gele + tete lineaire PyTorch ; finetune = encodeur SSL + tete, tout entraine ; scratch = meme architecture initialisee au hasard (sans SSL) ; raw = regression logistique sur les 2000 genes. PVAE = modeles float64 sans bornes.


### Tache : type

| config | mode | n | acc | acc_std | f1 | f1_std |
|---|---|---|---|---|---|---|
| PVAE_d10_c1.0_nobounds | scratch | 3 | 0.969 | 0.002 | 0.964 | 0.002 |
| PVAE_d10_c1.0_nobounds | finetune | 3 | 0.967 | 0.001 | 0.962 | 0.001 |
| RAW_2000genes_logreg | raw | 1 | 0.965 |  | 0.960 |  |
| PVAE_d5_c1.0_nobounds | scratch | 3 | 0.965 | 0.003 | 0.960 | 0.003 |
| PVAE_d5_c1.0_nobounds | finetune | 3 | 0.961 | 0.003 | 0.956 | 0.004 |
| VAE_d10 | scratch | 3 | 0.958 | 0.005 | 0.953 | 0.005 |
| VAE_d10 | finetune | 3 | 0.956 | 0.003 | 0.951 | 0.003 |
| VAE_d5 | finetune | 3 | 0.954 | 0.003 | 0.947 | 0.004 |
| VAE_d5 | scratch | 3 | 0.951 | 0.004 | 0.945 | 0.005 |
| VAE_d10 | probe | 3 | 0.921 | 0.014 | 0.909 | 0.018 |
| PVAE_d10_c1.0_nobounds | probe | 3 | 0.919 | 0.004 | 0.907 | 0.004 |
| VAE_d2 | scratch | 3 | 0.902 | 0.006 | 0.890 | 0.009 |
| VAE_d2 | finetune | 3 | 0.885 | 0.022 | 0.868 | 0.026 |
| VAE_d5 | probe | 3 | 0.884 | 0.004 | 0.861 | 0.004 |
| PVAE_d5_c1.0_nobounds | probe | 3 | 0.877 | 0.009 | 0.856 | 0.012 |
| PVAE_d2_c1.0_nobounds | finetune | 3 | 0.757 | 0.016 | 0.635 | 0.024 |
| PVAE_d2_c1.0_nobounds | scratch | 3 | 0.709 | 0.038 | 0.569 | 0.036 |
| VAE_d2 | probe | 3 | 0.623 | 0.031 | 0.481 | 0.033 |
| PVAE_d2_c1.0_nobounds | probe | 3 | 0.497 | 0.059 | 0.344 | 0.060 |

### Tache : subtype

| config | mode | n | acc | acc_std | f1 | f1_std |
|---|---|---|---|---|---|---|
| RAW_2000genes_logreg | raw | 1 | 0.780 |  | 0.681 |  |
| PVAE_d10_c1.0_nobounds | scratch | 3 | 0.729 | 0.008 | 0.562 | 0.016 |
| PVAE_d10_c1.0_nobounds | finetune | 3 | 0.718 | 0.014 | 0.552 | 0.050 |
| VAE_d10 | scratch | 3 | 0.717 | 0.025 | 0.558 | 0.035 |
| VAE_d10 | finetune | 3 | 0.715 | 0.013 | 0.561 | 0.026 |
| VAE_d5 | finetune | 3 | 0.671 | 0.026 | 0.474 | 0.036 |
| VAE_d5 | scratch | 3 | 0.651 | 0.025 | 0.463 | 0.045 |
| VAE_d10 | probe | 3 | 0.619 | 0.053 | 0.397 | 0.106 |
| PVAE_d5_c1.0_nobounds | finetune | 3 | 0.604 | 0.044 | 0.314 | 0.063 |
| PVAE_d10_c1.0_nobounds | probe | 3 | 0.560 | 0.035 | 0.294 | 0.040 |
| PVAE_d5_c1.0_nobounds | scratch | 3 | 0.552 | 0.059 | 0.261 | 0.053 |
| VAE_d5 | probe | 3 | 0.515 | 0.021 | 0.220 | 0.034 |
| VAE_d2 | scratch | 3 | 0.472 | 0.022 | 0.231 | 0.030 |
| VAE_d2 | finetune | 3 | 0.451 | 0.028 | 0.240 | 0.034 |
| PVAE_d5_c1.0_nobounds | probe | 3 | 0.303 | 0.137 | 0.081 | 0.055 |
| PVAE_d2_c1.0_nobounds | scratch | 3 | 0.295 | 0.012 | 0.052 | 0.007 |
| PVAE_d2_c1.0_nobounds | finetune | 3 | 0.294 | 0.020 | 0.052 | 0.009 |
| VAE_d2 | probe | 3 | 0.182 | 0.120 | 0.032 | 0.023 |
| PVAE_d2_c1.0_nobounds | probe | 3 | 0.146 | 0.129 | 0.023 | 0.020 |

### Detail par graine (accuracy) : effet du pre-entrainement SSL

| task | config | seed | finetune | scratch | finetune - scratch |
|---|---|---|---|---|---|
| subtype | PVAE_d10_c1.0_nobounds | 1 | 0.703 | 0.733 | -0.030 |
| subtype | PVAE_d10_c1.0_nobounds | 2 | 0.723 | 0.733 | -0.009 |
| subtype | PVAE_d10_c1.0_nobounds | 3 | 0.729 | 0.720 | 0.009 |
| subtype | PVAE_d2_c1.0_nobounds | 1 | 0.272 | 0.283 | -0.011 |
| subtype | PVAE_d2_c1.0_nobounds | 2 | 0.312 | 0.308 | 0.004 |
| subtype | PVAE_d2_c1.0_nobounds | 3 | 0.300 | 0.295 | 0.005 |
| subtype | PVAE_d5_c1.0_nobounds | 1 | 0.554 | 0.494 | 0.061 |
| subtype | PVAE_d5_c1.0_nobounds | 2 | 0.640 | 0.612 | 0.028 |
| subtype | PVAE_d5_c1.0_nobounds | 3 | 0.617 | 0.550 | 0.067 |
| subtype | VAE_d10 | 1 | 0.710 | 0.731 | -0.020 |
| subtype | VAE_d10 | 2 | 0.705 | 0.688 | 0.017 |
| subtype | VAE_d10 | 3 | 0.729 | 0.732 | -0.003 |
| subtype | VAE_d2 | 1 | 0.433 | 0.478 | -0.045 |
| subtype | VAE_d2 | 2 | 0.483 | 0.490 | -0.006 |
| subtype | VAE_d2 | 3 | 0.436 | 0.447 | -0.011 |
| subtype | VAE_d5 | 1 | 0.694 | 0.679 | 0.015 |
| subtype | VAE_d5 | 2 | 0.643 | 0.632 | 0.011 |
| subtype | VAE_d5 | 3 | 0.675 | 0.642 | 0.032 |
| type | PVAE_d10_c1.0_nobounds | 1 | 0.968 | 0.967 | 0.001 |
| type | PVAE_d10_c1.0_nobounds | 2 | 0.967 | 0.968 | -0.001 |
| type | PVAE_d10_c1.0_nobounds | 3 | 0.966 | 0.971 | -0.005 |
| type | PVAE_d2_c1.0_nobounds | 1 | 0.760 | 0.732 | 0.028 |
| type | PVAE_d2_c1.0_nobounds | 2 | 0.771 | 0.730 | 0.040 |
| type | PVAE_d2_c1.0_nobounds | 3 | 0.739 | 0.665 | 0.074 |
| type | PVAE_d5_c1.0_nobounds | 1 | 0.957 | 0.962 | -0.005 |
| type | PVAE_d5_c1.0_nobounds | 2 | 0.963 | 0.964 | -0.002 |
| type | PVAE_d5_c1.0_nobounds | 3 | 0.963 | 0.968 | -0.005 |
| type | VAE_d10 | 1 | 0.959 | 0.963 | -0.004 |
| type | VAE_d10 | 2 | 0.956 | 0.959 | -0.003 |
| type | VAE_d10 | 3 | 0.953 | 0.953 | 0.001 |
| type | VAE_d2 | 1 | 0.904 | 0.910 | -0.005 |
| type | VAE_d2 | 2 | 0.861 | 0.897 | -0.036 |
| type | VAE_d2 | 3 | 0.888 | 0.900 | -0.012 |
| type | VAE_d5 | 1 | 0.951 | 0.946 | 0.005 |
| type | VAE_d5 | 2 | 0.954 | 0.954 | 0.001 |
| type | VAE_d5 | 3 | 0.957 | 0.954 | 0.003 |

## 4. Metriques generatives sur le vrai test (tcga/test_metrics.csv)

Par echantillon de test (1870 echantillons, patients jamais vus) ; recon = -log p(x|z), kl = estimation Monte Carlo de KL(q(z|x) || p(z)), nll_iwae = -log p(x) (IWAE, K echantillons). Plus bas = meilleur. Les configurations PVAE sans le suffixe _nobounds ont ete entrainees avec les bornes.

| config | n | recon | kl | neg_elbo | nll_iwae | nll_std | K | n_test |
|---|---|---|---|---|---|---|---|---|
| VAE_d10 | 3 | 2093.0 | 25.1 | 2118.1 | 2109.3 | 0.5 | 500 | 1870 |
| PVAE_d10_c1.0_nobounds | 3 | 2094.4 | 24.7 | 2119.1 | 2109.7 | 0.7 | 500 | 1870 |
| PVAE_d10_c1.0 | 3 | 2095.7 | 26.0 | 2121.7 | 2110.8 | 0.4 | 500 | 1870 |
| VAE_d5 | 3 | 2130.1 | 16.3 | 2146.4 | 2137.1 | 0.2 | 500 | 1870 |
| PVAE_d5_c1.0_nobounds | 3 | 2130.2 | 16.2 | 2146.5 | 2137.5 | 1.1 | 500 | 1870 |
| PVAE_d5_c1.0 | 3 | 2132.5 | 18.2 | 2150.7 | 2139.9 | 1.4 | 500 | 1870 |
| PVAE_d5_c1.0_Geo | 1 | 2157.2 | 17.8 | 2175.0 | 2167.2 |  | 500 | 1870 |
| PVAE_d10_c1.0_Geo | 1 | 2157.2 | 24.2 | 2181.4 | 2174.6 |  | 500 | 1870 |
| PVAE_d2_c1.0_Geo | 1 | 2213.5 | 11.6 | 2225.2 | 2211.3 |  | 500 | 1870 |
| VAE_d2 | 3 | 2217.5 | 9.7 | 2227.2 | 2214.7 | 4.5 | 500 | 1870 |
| PVAE_d2_c1.0 | 3 | 2224.1 | 10.2 | 2234.3 | 2221.1 | 2.4 | 500 | 1870 |
| PVAE_d2_c1.0_nobounds | 3 | 2227.3 | 9.9 | 2237.2 | 2223.5 | 4.0 | 500 | 1870 |
| PVAE_d2_c3.0 | 1 | 2229.5 | 12.1 | 2241.7 | 2226.1 |  | 500 | 1870 |
| PVAE_d2_c0.3 | 1 | 2231.5 | 11.7 | 2243.2 | 2229.8 |  | 500 | 1870 |

## 5. Hierarchie dans l espace latent (tcga/hierarchy_summary.csv)

r_sain / r_tum = distance moyenne au centre (geometrie du modele) des tissus sains / tumeurs ; st = distance moyenne entre echantillons du meme type ET du meme sous-type, ty = meme type mais autre sous-type, divisees par la distance moyenne entre types differents (= 1) : trois categories disjointes. Hierarchie respectee si st < ty < 1. st_ancien = ancienne definition (meme etiquette de sous-type, qui melait des paires COAD/STAD partageant GI.CIN, GI.GS, GI.HM-SNV ou GI.MSI) ; 1111 tumeurs du test.

| model | n | r_sain | r_tum | st | st_sd | ty | ty_sd | st_ancien |
|---|---|---|---|---|---|---|---|---|
| PVAE c=0.3 d2 | 1 | 3.437 | 2.821 | 0.146 |  | 0.241 |  | 0.151 |
| PVAE c=1.0 d10 | 3 | 3.106 | 2.983 | 0.691 | 0.015 | 0.794 | 0.015 | 0.702 |
| PVAE c=1.0 d10 Geo | 1 | 2.800 | 2.440 | 0.617 |  | 0.689 |  | 0.644 |
| PVAE c=1.0 d10 nobounds | 3 | 3.062 | 2.753 | 0.679 | 0.006 | 0.783 | 0.005 | 0.698 |
| PVAE c=1.0 d2 | 3 | 3.169 | 2.362 | 0.189 | 0.013 | 0.297 | 0.024 | 0.204 |
| PVAE c=1.0 d2 Geo | 1 | 3.939 | 2.880 | 0.283 |  | 0.414 |  | 0.305 |
| PVAE c=1.0 d2 nobounds | 3 | 2.883 | 2.313 | 0.185 | 0.004 | 0.289 | 0.018 | 0.202 |
| PVAE c=1.0 d5 | 3 | 3.457 | 3.076 | 0.554 | 0.054 | 0.667 | 0.061 | 0.565 |
| PVAE c=1.0 d5 Geo | 1 | 3.210 | 2.968 | 0.497 |  | 0.611 |  | 0.514 |
| PVAE c=1.0 d5 nobounds | 3 | 3.136 | 2.540 | 0.472 | 0.006 | 0.589 | 0.021 | 0.502 |
| PVAE c=3.0 d2 | 1 | 3.136 | 2.517 | 0.351 |  | 0.470 |  | 0.334 |
| VAE d10 | 3 | 3.833 | 3.365 | 0.501 | 0.002 | 0.636 | 0.001 | 0.530 |
| VAE d2 | 3 | 2.529 | 2.186 | 0.140 | 0.006 | 0.210 | 0.012 | 0.167 |
| VAE d5 | 3 | 3.313 | 2.720 | 0.322 | 0.007 | 0.445 | 0.017 | 0.353 |

## 6. Convergence (variation relative de la perte sur les 20 dernieres epochs)

| config | seed | epochs | loss_final | variation_20_dernieres_pct | variation_ep50_150_pct |
|---|---|---|---|---|---|
| PVAE_d10_c1.0 | 1 | 150 | 2040.310 | 0.168 | 1.541 |
| PVAE_d10_c1.0 | 2 | 150 | 2039.130 | 0.127 | 1.455 |
| PVAE_d10_c1.0 | 3 | 150 | 2043.280 | 0.149 | 1.430 |
| PVAE_d10_c1.0_Geo | 1 | 150 | 2128.650 | 0.033 | 0.550 |
| PVAE_d10_c1.0_nobounds | 1 | 150 | 2040.550 | 0.163 | 1.496 |
| PVAE_d10_c1.0_nobounds | 2 | 150 | 2038.710 | 0.099 | 1.444 |
| PVAE_d10_c1.0_nobounds | 3 | 150 | 2040.160 | 0.156 | 1.496 |
| PVAE_d2_c0.3 | 1 | 150 | 2141.920 | 0.176 | 1.584 |
| PVAE_d2_c1.0 | 1 | 150 | 2138.000 | 0.191 | 1.625 |
| PVAE_d2_c1.0 | 2 | 150 | 2142.620 | 0.248 | 1.680 |
| PVAE_d2_c1.0 | 3 | 150 | 2140.000 | 0.288 | 1.583 |
| PVAE_d2_c1.0_Geo | 1 | 150 | 2129.880 | 0.162 | 1.462 |
| PVAE_d2_c1.0_nobounds | 1 | 150 | 2138.100 | 0.269 | 1.709 |
| PVAE_d2_c1.0_nobounds | 2 | 150 | 2141.400 | 0.217 | 1.645 |
| PVAE_d2_c1.0_nobounds | 3 | 150 | 2139.590 | 0.275 | 1.610 |
| PVAE_d2_c3.0 | 1 | 150 | 2144.170 | 0.169 | 1.581 |
| PVAE_d5_c1.0 | 1 | 150 | 2070.970 | 0.148 | 1.481 |
| PVAE_d5_c1.0 | 2 | 150 | 2067.720 | 0.165 | 1.512 |
| PVAE_d5_c1.0 | 3 | 150 | 2074.950 | 0.153 | 1.436 |
| PVAE_d5_c1.0_Geo | 1 | 150 | 2113.910 | 0.083 | 0.983 |
| PVAE_d5_c1.0_nobounds | 1 | 150 | 2069.250 | 0.154 | 1.472 |
| PVAE_d5_c1.0_nobounds | 2 | 150 | 2067.710 | 0.147 | 1.523 |
| PVAE_d5_c1.0_nobounds | 3 | 150 | 2066.210 | 0.161 | 1.521 |
| VAE_d10 | 1 | 150 | 2035.530 | 0.128 | 1.342 |
| VAE_d10 | 2 | 150 | 2032.310 | 0.083 | 1.304 |
| VAE_d10 | 3 | 150 | 2033.930 | 0.109 | 1.282 |
| VAE_d2 | 1 | 150 | 2131.460 | 0.233 | 1.586 |
| VAE_d2 | 2 | 150 | 2134.610 | 0.179 | 1.594 |
| VAE_d2 | 3 | 150 | 2130.560 | 0.206 | 1.550 |
| VAE_d5 | 1 | 150 | 2061.550 | 0.132 | 1.431 |
| VAE_d5 | 2 | 150 | 2060.840 | 0.147 | 1.417 |
| VAE_d5 | 3 | 150 | 2060.570 | 0.170 | 1.443 |

## 7. Decoupage interne 70/30 de pvae au niveau patient

| run | seed | manifold | dec | n_train | n_val | val_patients | val_samples_patient_in_train | pct | split_hash |
|---|---|---|---|---|---|---|---|---|---|
| vae_d2_s1 | 1 | Euclidean | Wrapped | 3926 | 1683 | 1653 | 178 | 10.580 | -5895195086893421735 |
| vae_d2_s2 | 2 | Euclidean | Wrapped | 3926 | 1683 | 1644 | 175 | 10.400 | -5795278952114235969 |
| vae_d2_s3 | 3 | Euclidean | Wrapped | 3926 | 1683 | 1645 | 180 | 10.700 | -4740216761919072820 |
| pvae_d2_c1 | 1 | PoincareBall | Wrapped | 3926 | 1683 | 1653 | 178 | 10.580 | -5895195086893421735 |
| pvae_d2_c1_s2 | 2 | PoincareBall | Wrapped | 3926 | 1683 | 1644 | 175 | 10.400 | -5795278952114235969 |
| pvae_d2_c1_s3 | 3 | PoincareBall | Wrapped | 3926 | 1683 | 1645 | 180 | 10.700 | -4740216761919072820 |
| pvae_d2_c1_nb_s1 | 1 | PoincareBall | Wrapped | 3926 | 1683 | 1653 | 178 | 10.580 | -5895195086893421735 |
| pvae_d2_c1_geo | 1 | PoincareBall | Geo | 3926 | 1683 | 1653 | 178 | 10.580 | -5895195086893421735 |
| vae_d10_s1 | 1 | Euclidean | Wrapped | 3926 | 1683 | 1647 | 178 | 10.580 | 6433773572960086990 |
| pvae_d10_c1 | 1 | PoincareBall | Wrapped | 3926 | 1683 | 1647 | 178 | 10.580 | 6433773572960086990 |
