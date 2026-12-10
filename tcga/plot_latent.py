"""Figure de l'espace latent 2D d'un run (apres evaluate.py, qui cree latent.npz).
Usage : python plot_latent.py <dossier_du_run> [c]
"""
import sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

run = sys.argv[1].rstrip('/')
c = float(sys.argv[2]) if len(sys.argv) > 2 else None
d = np.load(f'{run}/latent.npz', allow_pickle=True)
Z, sp, ct = d['mu'], d['split'], d['cancer_type']
assert Z.shape[1] == 2, 'figure possible seulement en dimension 2'
m = sp == 'test'
fig, ax = plt.subplots(figsize=(8, 8))
cmap = plt.get_cmap('tab20')
for i, t in enumerate(sorted(set(ct[m]))):
    k = m & (ct == t)
    ax.scatter(Z[k, 0], Z[k, 1], s=6, color='black' if t == 'Normal' else cmap(i % 20),
               label=t.replace('TCGA-', ''), alpha=0.8)
if c:
    ax.add_patch(plt.Circle((0, 0), 1 / np.sqrt(c), fill=False, lw=1.5, color='grey'))
    r = 1.05 / np.sqrt(c)
    ax.set_xlim(-r, r); ax.set_ylim(-r, r)
ax.set_aspect('equal')
ax.set_title(f'Espace latent 2D (test) - {"PVAE, c=" + str(c) if c else "VAE euclidien"}')
ax.legend(markerscale=3, fontsize=7, ncol=2, loc='upper left', bbox_to_anchor=(1.01, 1))
plt.savefig(f'{run}/latent_2d.png', dpi=150, bbox_inches='tight')
print('Ecrit :', f'{run}/latent_2d.png')
