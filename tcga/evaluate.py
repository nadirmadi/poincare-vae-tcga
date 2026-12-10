"""Evaluation d'un modele pvae entraine sur TCGA.
Usage : python evaluate.py <dossier_du_run> [<dossier_du_run> ...]
Encode tous les echantillons (moyenne mu de q(z|x)), entraine des classifieurs sur la partie
fine-tuning et les evalue sur la partie test, pour deux taches :
  - type de cancer (tumeurs uniquement, 18 classes)
  - sous-type (tumeurs avec un sous-type connu)
Ajoute les resultats a tcga/results.csv, sauvegarde latent.npz dans le run.
Une reference PCA (meme dimension) est ajoutee pour comparaison.
"""
import json, os, re, sys
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

W = os.environ.get('WORKDIR', os.path.expanduser('~/workdir'))
X = np.load(f'{W}/tcga/X.npy')
meta = pd.read_csv(f'{W}/tcga/meta.csv', keep_default_na=False)
split = meta['split'].to_numpy()
tumour = (meta['sample_type'] == 'Tumour').to_numpy()
st_ok = meta['subtype_valid'].astype(str).eq('True').to_numpy()


def poincare_dist(A, B, c):
    """Distance hyperbolique (boule de Poincare, courbure -c) entre toutes les lignes de A et de B."""
    a2 = (A ** 2).sum(1)[:, None]
    b2 = (B ** 2).sum(1)[None, :]
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    den = np.clip((1 - c * a2) * (1 - c * b2), 1e-9, None)
    return np.arccosh(1 + 2 * c * d2 / den) / np.sqrt(c)


def log0(Z, c):
    """Application logarithme a l'origine : boule -> espace tangent (plat)."""
    n = np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)
    return np.arctanh(np.clip(np.sqrt(c) * n, 0, 1 - 1e-6)) * Z / (np.sqrt(c) * n)


def tasks():
    ft, te = split == 'finetune', split == 'test'
    yield 'type', ft & tumour, te & tumour, meta['cancer_type'].to_numpy()
    y = meta['subtype'].to_numpy()
    tr, ts = ft & st_ok, te & st_ok
    counts = pd.Series(y[tr]).value_counts()
    seen = set(counts[counts >= 3].index)
    keep = np.array([v in seen for v in y])
    yield 'subtype', tr & keep, ts & keep, y


def classify(Z, name, c=None):
    rows = []
    for task, tr, ts, y in tasks():
        clfs = {
            'logreg': make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            'knn15': KNeighborsClassifier(15),
        }
        feats = {'logreg': Z, 'knn15': Z}
        if c is not None:
            feats['logreg'] = log0(Z, c)
            clfs['knn15_hyp'] = KNeighborsClassifier(15, metric='precomputed')
        for k, clf in clfs.items():
            if k == 'knn15_hyp':
                clf.fit(poincare_dist(Z[tr], Z[tr], c), y[tr])
                pred = clf.predict(poincare_dist(Z[ts], Z[tr], c))
            else:
                clf.fit(feats[k][tr], y[tr])
                pred = clf.predict(feats[k][ts])
            rows.append(dict(model=name, task=task, classifier=k, n_test=int(ts.sum()),
                             acc=round(accuracy_score(y[ts], pred), 4),
                             f1_macro=round(f1_score(y[ts], pred, average='macro'), 4)))
    return rows


def load_run(run):
    import torch
    sys.path[:0] = [f'{W}/pvae', f'{W}/pvae/pvae']
    import models
    args = torch.load(f'{run}/args.rar', weights_only=False)
    os.environ['PVAE_BOUNDS'] = getattr(args, 'pvae_bounds', '1')  # memes bornes qu'a l'entrainement
    model = getattr(models, f'VAE_{args.model}')(args)
    model.load_state_dict(torch.load(f'{run}/model.rar', weights_only=False, map_location='cpu'))
    model.eval()
    with torch.no_grad():
        mu = model.enc(torch.from_numpy(X))[0].numpy()
    return mu, args


def mlik_of(run):
    txt = open(f'{run}/run.log').read()
    m = re.findall(r'mlik: (-?[\d.]+)', txt)
    return float(m[-1]) if m else np.nan


all_rows = []
res_path = f'{W}/tcga/results.csv'
for run in sys.argv[1:]:
    run = run.rstrip('/')
    Z, a = load_run(run)
    hyp = a.manifold == 'PoincareBall'
    name = f"{'PVAE' if hyp else 'VAE'}_d{a.latent_dim}" + (f"_c{a.c}_{a.posterior}" if hyp else '') + ('_Geo' if a.dec == 'Geo' else '') + ('_nobounds' if hyp and getattr(a, 'pvae_bounds', '1') == '0' else '')
    np.savez(f'{run}/latent.npz', mu=Z, split=split, cancer_type=meta['cancer_type'].to_numpy(),
             subtype=meta['subtype'].to_numpy(), sample_type=meta['sample_type'].to_numpy())
    rows = classify(Z, name, float(a.c) if hyp else None)
    for r in rows:
        r.update(run=os.path.basename(run), seed=a.seed, dec=a.dec, latent_dim=a.latent_dim, manifold=a.manifold,
                 c=float(a.c) if hyp else 0.0, mlik=mlik_of(run))
    all_rows += rows
    done = pd.read_csv(res_path) if os.path.exists(res_path) else pd.DataFrame(columns=['model'])
    pca_name = f'PCA_d{a.latent_dim}'
    if pca_name not in set(done['model']) and pca_name not in {r['model'] for r in all_rows}:
        P = PCA(a.latent_dim, random_state=0).fit(X[split == 'pretrain']).transform(X).astype(np.float32)
        for r in classify(P, pca_name):
            r.update(run='pca', latent_dim=a.latent_dim, manifold='PCA', c=np.nan, mlik=np.nan)
            all_rows.append(r)

df = pd.DataFrame(all_rows)
if os.path.exists(res_path): df = df.reindex(columns=pd.read_csv(res_path, nrows=0).columns)
df.to_csv(res_path, mode='a', header=not os.path.exists(res_path), index=False)
print(df[['model', 'task', 'classifier', 'acc', 'f1_macro', 'mlik']].to_string(index=False))
