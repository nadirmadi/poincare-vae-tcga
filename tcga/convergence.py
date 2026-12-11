"""Etape 5a : courbes de convergence (perte d'entrainement par epoch, fichier losses.rar de chaque run).
Critere : variation relative de la perte d'entrainement sur les 20 dernieres epochs.
Sorties : figures/convergence.png et tcga/convergence.csv
"""
import glob, json, os
import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, D, R, E, EM, FIG, safe_append
os.makedirs(FIG, exist_ok=True)
rows, curves = [], {}
for f in sorted(glob.glob(f'{E}/*/*/losses.rar')):
    run = os.path.dirname(f); a = json.load(open(f'{run}/args.json'))
    l = np.array(torch.load(f, weights_only=False)['train_loss'])
    hyp = a['manifold'] == 'PoincareBall'
    cfg = ('PVAE' if hyp else 'VAE') + f"_d{a['latent_dim']}" + (f"_c{a['c']}" if hyp else '') + \
          ('_Geo' if a['dec'] == 'Geo' else '') + ('_nobounds' if hyp and a.get('pvae_bounds', '1') == '0' else '')
    last = l[-20:]
    rows.append(dict(config=cfg, seed=a['seed'], epochs=len(l), loss_final=round(l[-1], 2),
                     variation_20_dernieres_pct=round(100 * (last[0] - last[-1]) / abs(last[0]), 3),
                     variation_ep50_150_pct=round(100 * (l[49] - l[-1]) / abs(l[49]), 3) if len(l) >= 150 else np.nan))
    if a['seed'] == 1:
        curves[cfg] = l
df = pd.DataFrame(rows).sort_values(['config', 'seed'])
df.to_csv(f'{R}/convergence.csv', index=False)
print(df.groupby('config')[['loss_final', 'variation_20_dernieres_pct', 'variation_ep50_150_pct']].mean().round(3).to_string())

dims = [d for d in [2, 5, 10] if any(f'_d{d}' in c for c in curves)]   # dimensions presentes (QUICK=1 : d = 2)
fig, axes = plt.subplots(1, len(dims), figsize=(5 * len(dims), 4), squeeze=False)
for ax, d in zip(axes[0], dims):
    for cfg, l in curves.items():
        if f'_d{d}' in cfg and ('_c1.0' in cfg or cfg.startswith('VAE')):
            ax.plot(np.arange(1, len(l) + 1), l, label=cfg, lw=1)
    ax.set_title(f'Dimension latente {d} (graine 1)'); ax.set_xlabel('epoch'); ax.set_ylabel('-ELBO (entrainement)')
    ax.set_ylim(None, np.percentile(np.concatenate([l for c, l in curves.items() if f'_d{d}' in c]), 95))
    ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{FIG}/convergence.png', dpi=130)
print('Ecrit : figures/convergence.png, tcga/convergence.csv')
