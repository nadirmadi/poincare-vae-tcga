"""Analyse de la hierarchie dans l'espace latent (echantillons de test).
Usage : python hierarchy.py <run> [<run> ...]   (apres evaluate.py, qui cree latent.npz)
Avec la geometrie du modele (distance hyperbolique pour le PVAE, euclidienne sinon) :
 1. rayon (distance au centre) moyen des tissus sains vs des tumeurs ;
 2. distances moyennes entre paires : meme sous-type / meme type mais autre sous-type / types differents,
    divisees par la derniere (hierarchie bien rendue : sous-type < type < inter-types).
"""
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, D, R, E, EM, FIG, safe_append


def dist_matrix(Z, c):
    if c is None:
        return np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
    n2 = (Z ** 2).sum(1)
    d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    den = np.clip((1 - c * n2)[:, None] * (1 - c * n2)[None], 1e-12, None)
    return np.arccosh(np.clip(1 + 2 * c * d2 / den, 1, None)) / np.sqrt(c)


def radius(Z, c):
    r = np.linalg.norm(Z, axis=1)
    return r if c is None else 2 * np.arctanh(np.clip(np.sqrt(c) * r, 0, 1 - 1e-12)) / np.sqrt(c)


rows = []
for run in sys.argv[1:]:
    run = run.rstrip('/')
    a = json.load(open(f'{run}/args.json'))
    c = float(a['c']) if a['manifold'] == 'PoincareBall' else None
    d = np.load(f'{run}/latent.npz', allow_pickle=True)
    te = d['split'] == 'test'
    Z, ct, st, sty = d['mu'][te].astype(np.float64), d['cancer_type'][te], d['subtype'][te], d['sample_type'][te]
    r = radius(Z, c)
    row = dict(model=('PVAE c=' + str(c) if c else 'VAE') + f" d{a['latent_dim']}" + (' Geo' if a['dec'] == 'Geo' else '') + (' nobounds' if c and a.get('pvae_bounds', '1') == '0' else ''), seed=a['seed'],
               rayon_sain=r[sty == 'Normal'].mean(), rayon_tumeur=r[sty == 'Tumour'].mean())
    ok = (sty == 'Tumour') & (st != '') & ~pd.Series(st).str.endswith('.NA').to_numpy()
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(ok)
    idx = rng.choice(idx, min(len(idx), 1500), replace=False)
    D = dist_matrix(Z[idx], c)
    same_t = ct[idx][:, None] == ct[idx][None]
    same_s = st[idx][:, None] == st[idx][None]
    off = ~np.eye(len(idx), dtype=bool)
    inter = D[~same_t].mean()
    row.update(meme_soustype=D[same_s & off].mean() / inter,
               meme_type_autre_soustype=D[same_t & ~same_s].mean() / inter, inter_types=1.0)
    rows.append(row)

df = pd.DataFrame(rows).round(3)
print(df.to_string(index=False))
out = f'{R}/hierarchy.csv'
safe_append(df, out)
