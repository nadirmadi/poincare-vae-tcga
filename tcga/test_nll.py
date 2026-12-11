"""Etape 3 : metriques generatives sur le VRAI jeu de test TCGA (partie 'test' de meta.csv : 1870 echantillons,
aucun patient vu pendant le pre-entrainement).
Pour chaque run, avec les fonctions de l'article (pvae/objectives.py) :
  recon    = -log p(x|z)            (moyenne sur N_ELBO tirages, par echantillon)
  kl       = log q(z|x) - log p(z)  (estimation Monte Carlo, comme a l'entrainement)
  neg_elbo = recon + kl
  nll_iwae = -log p(x) estime par echantillonnage d'importance (K_IWAE tirages)
Les options du run (float64, bornes) sont relues dans args.rar.
Usage : python test_nll.py <run> [<run> ...]   ->  ajoute a tcga/test_metrics.csv
"""
import os, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, D, R, E, EM, FIG, safe_append
sys.path[:0] = [f'{W}/pvae', f'{W}/pvae/pvae']
import models, objectives

torch.distributions.Distribution.set_default_validate_args(False)
K_IWAE = int(os.environ.get('K_IWAE', 500))
N_ELBO = int(os.environ.get('N_ELBO', 10))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
X = np.load(f'{D}/X.npy')
meta = pd.read_csv(f'{D}/meta.csv', keep_default_na=False)
te = (meta['split'] == 'test').to_numpy()

rows = []
for run in sys.argv[1:]:
    run = run.rstrip('/')
    torch.set_default_dtype(torch.float32)
    a = torch.load(f'{run}/args.rar', weights_only=False)
    f64 = getattr(a, 'pvae_f64', '1') == '1'        # tous les runs TCGA ont ete faits en float64
    bounds = getattr(a, 'pvae_bounds', '1')
    os.environ['PVAE_BOUNDS'] = bounds
    torch.set_default_dtype(torch.float64 if f64 else torch.float32)
    torch.manual_seed(0)
    model = getattr(models, f'VAE_{a.model}')(a)
    model.load_state_dict(torch.load(f'{run}/model.rar', weights_only=False, map_location='cpu'))
    model = model.to(dev).eval()
    x_all = torch.from_numpy(X[te]).to(dev, torch.get_default_dtype())
    rec = kl = nll = 0.0
    with torch.no_grad():
        for xb in x_all.split(256):
            for _ in range(N_ELBO):
                _, _, lpx_z, kld, _ = objectives.vae_objective(model, xb, K=1, components=True)
                rec += -lpx_z.sum().item() / N_ELBO
                kl += kld.sum().item() / N_ELBO
            nll += objectives.iwae_objective(model, xb, K_IWAE).item()
    n = x_all.shape[0]
    hyp = a.manifold == 'PoincareBall'
    cfg = ('PVAE' if hyp else 'VAE') + f'_d{a.latent_dim}' + (f'_c{a.c}' if hyp else '') + \
          ('_Geo' if a.dec == 'Geo' else '') + ('_nobounds' if hyp and bounds == '0' else '')
    rows.append(dict(config=cfg, seed=a.seed, run=os.path.basename(run), n_test=n, recon=rec / n, kl=kl / n,
                     neg_elbo=(rec + kl) / n, nll_iwae=nll / n, K_iwae=K_IWAE, n_elbo=N_ELBO))
    print(rows[-1], flush=True)

out = f'{R}/test_metrics.csv'
safe_append(pd.DataFrame(rows), out)
