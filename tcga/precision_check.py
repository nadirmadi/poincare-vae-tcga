"""Controle float32 / float64 de l'evaluation des encodeurs geles (aucun entrainement).
Usage : python tcga/precision_check.py <run> [<run> ...]
Pour chaque run : encode toutes les donnees avec le modele recree en float32 (ce que faisait evaluate.py avant le
11 dec. 2026) puis en float64 (precision de l'entrainement), et compare :
  - l'ecart maximal entre les mu, et pour le PVAE l'ecart maximal de distance au centre d_c(0, mu) ;
  - la part des mu au-dela de d = 6 (zone ou la projection float32 de geoopt agit : d <= 6,2) ;
  - les scores des classifieurs de evaluate.py (logreg, kNN, kNN hyperbolique ; type et sous-type).
Sorties : <PVAE_RESULTS_DIR ou tcga>/precision_check.csv (scores) et precision_check_latent.csv (ecarts).
Les fichiers results.csv et latent.npz ne sont pas modifies.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import evaluate as ev
from paths import R

rows, lat = [], []
for run in sys.argv[1:]:
    run = run.rstrip('/')
    Z32, a = ev.load_run(run, 'float32')
    Z64, _ = ev.load_run(run, 'float64')
    hyp = a.manifold == 'PoincareBall'
    c = float(a.c) if hyp else None
    name = ev.model_name(a)
    info = dict(model=name, run=os.path.basename(run), seed=a.seed, pvae_f64_enregistre=getattr(a, 'pvae_f64', 'absent'),
                max_abs_dmu=float(np.abs(Z32.astype(np.float64) - Z64).max()))
    if hyp:
        r32 = 2 * np.arctanh(np.clip(np.sqrt(c) * np.linalg.norm(Z32.astype(np.float64), axis=1), 0, 1 - 1e-15)) / np.sqrt(c)
        r64 = 2 * np.arctanh(np.clip(np.sqrt(c) * np.linalg.norm(Z64, axis=1), 0, 1 - 1e-15)) / np.sqrt(c)
        info.update(max_abs_drayon=float(np.abs(r32 - r64).max()), rayon64_max=float(r64.max()),
                    part_rayon64_sup_6=float((r64 > 6).mean()), rayon64_p99=float(np.quantile(r64, .99)))
    lat.append(info)
    s32, s64 = ev.classify(Z32, name, c), ev.classify(Z64, name, c)
    for x, y in zip(s32, s64):
        assert (x['task'], x['classifier']) == (y['task'], y['classifier'])
        rows.append(dict(model=name, run=os.path.basename(run), seed=a.seed, task=x['task'], classifier=x['classifier'],
                         acc_f32=x['acc'], acc_f64=y['acc'], f1_f32=x['f1_macro'], f1_f64=y['f1_macro'],
                         d_acc=round(y['acc'] - x['acc'], 4), d_f1=round(y['f1_macro'] - x['f1_macro'], 4)))
    print(info, flush=True)

df, dl = pd.DataFrame(rows), pd.DataFrame(lat)
df.to_csv(f'{R}/precision_check.csv', index=False)
dl.to_csv(f'{R}/precision_check_latent.csv', index=False)
pd.set_option('display.width', 250)
print(dl.to_string(index=False))
print('\nEcart float64 - float32 (points), sur', len(df), 'scores : acc max |d| = %.4f, F1 max |d| = %.4f'
      % (df['d_acc'].abs().max(), df['d_f1'].abs().max()))
print(df.groupby('classifier')[['d_acc', 'd_f1']].agg(['mean', lambda v: v.abs().max()]).round(4).to_string())
