"""Construit demo.ipynb : notebook de demonstration pour la soutenance (aucun entrainement).
Usage : cd ~/workdir && venv-gpu/bin/python tcga/make_demo_notebook.py
        venv-gpu/bin/python -m nbconvert --to notebook --execute --inplace demo.ipynb
(le noyau Jupyter 'venv-gpu' est installe par install.sh : python -m ipykernel install --user --name venv-gpu)
"""
import os
import nbformat as nbf

W = os.path.expanduser('~/workdir')
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# Démonstration : VAE euclidien et Poincaré VAE sur TCGA

Projet M2 Systèmes Autonomiques (Évry Paris-Saclay), Nadir MADI et Faressi Elhadj MADANI, encadrant M. Hamidi.
Article : Mathieu et al., *Continuous Hierarchical Representations with Poincaré Variational Auto-Encoders*, NeurIPS 2019.

Ce notebook **ne ré-entraîne rien** (moins d'une minute) : il charge les modèles déjà pré-entraînés
(`pvae/experiments/tcga/.../model.rar`), encode les données en direct et affiche les résultats.

1. Données et découpage par patient
2. Chargement des modèles (pré-entraînement auto-supervisé)
3. Espace latent 2D : plan euclidien et disque de Poincaré
4. Géométrie hyperbolique : distance au centre et hiérarchie
5. Classification en direct (encodeur gelé)
6. Un échantillon du test, pas à pas
7. Reconstruction
8. Résultats complets (MNIST, fine-tuning, vraisemblance)
9. Ce qu'il faut retenir
""")

code(r"""
import glob, os, re, sys, warnings
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from IPython.display import display, Markdown
warnings.filterwarnings('ignore')

W = os.path.expanduser('~/workdir')
sys.path[:0] = [f'{W}/pvae', f'{W}/pvae/pvae']
import models                                         # code de l'article (pvae), avec nos corrections
torch.distributions.Distribution.set_default_validate_args(False)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
pd.set_option('display.width', 200)

X = np.load(f'{W}/tcga/X.npy')                        # 2000 gènes, log(1+x) puis z-score (stats du pré-entraînement)
meta = pd.read_csv(f'{W}/tcga/meta.csv', keep_default_na=False)
split, ct, st = meta['split'].to_numpy(), meta['cancer_type'].to_numpy(), meta['sample_type'].to_numpy()
te, ft, tum = split == 'test', split == 'finetune', st == 'Tumour'
print('Appareil :', dev, '| matrice X :', X.shape)
""")

md(r"""
## 1. Données et découpage par patient

Découpage 60 / 20 / 20 **par patient** (un patient n'est que dans une seule partie), stratifié sur le type de cancer.
La sélection des 2000 gènes et la standardisation sont calculées sur la partie pré-entraînement seulement.
""")

code(r"""
tab = pd.crosstab(meta['split'], meta['sample_type'], margins=True, margins_name='total')
tab['patients'] = meta.groupby('split')['patient'].nunique()
tab.loc['total', 'patients'] = meta['patient'].nunique()
display(tab.loc[['pretrain', 'finetune', 'test', 'total']])
print('Patients présents dans plus d\'une partie :', int((meta.groupby('patient')['split'].nunique() > 1).sum()))
print('Types de tumeur :', meta.loc[tum, 'cancer_type'].nunique(),
      '| sous-types valides :', meta.loc[meta['subtype_valid'].astype(str) == 'True', 'subtype'].nunique())
""")

md(r"""
## 2. Chargement des modèles pré-entraînés

Le pré-entraînement auto-supervisé (SSL) est l'entraînement du VAE lui-même : reconstruire l'expression des gènes
sans aucune étiquette, sur la partie pré-entraînement. On charge quatre modèles (graine 1) : VAE euclidien et
Poincaré VAE (courbure c = 1, float64, sans bornes) en dimension 2 et 10. On encode chaque échantillon par la
moyenne μ de q(z|x) (un point du plan, ou un point de la boule de Poincaré).
""")

code(r"""
def load(name):
    run = sorted(glob.glob(f'{W}/pvae/experiments/tcga/{name}/*/'))[-1]
    a = torch.load(f'{run}/args.rar', weights_only=False)
    torch.set_default_dtype(torch.float64 if getattr(a, 'pvae_f64', '1') == '1' else torch.float32)
    m = getattr(models, f'VAE_{a.model}')(a)
    m.load_state_dict(torch.load(f'{run}/model.rar', weights_only=False, map_location='cpu'))
    return m.to(dev).eval(), a


def encode(m, a):
    os.environ['PVAE_BOUNDS'] = getattr(a, 'pvae_bounds', '1')
    with torch.no_grad():
        xt = torch.from_numpy(X).to(dev, torch.get_default_dtype())
        return torch.cat([m.enc(b)[0] for b in xt.split(1024)]).cpu().numpy()


mods = {}
for name in ['vae_d2_s1', 'pvae_d2_c1_nb_s1', 'vae_d10_s1', 'pvae_d10_c1_nb_s1']:
    m, a = load(name)
    mods[name] = (m, a, encode(m, a))
    print(f"{name:20s} variété={a.manifold:12s} dim={a.latent_dim:3d} c={a.c} "
          f"float64={getattr(a, 'pvae_f64', '1 (non enregistré, PVAE_F64=1 dans run_seeds.sh)')} "
          f"bornes={getattr(a, 'pvae_bounds', '-') if a.manifold == 'PoincareBall' else 'sans objet'}")
""")

md(r"""
## 3. Espace latent 2D : plan euclidien et disque de Poincaré

Échantillons du **test** uniquement (patients jamais vus), couleur = type de cancer, noir = tissu sain.
Pour le PVAE, le cercle gris est le bord de la boule (rayon 1/√c = 1) : il est à distance hyperbolique infinie
du centre, ce qui laisse « beaucoup de place » près du bord pour des structures arborescentes.
""")

code(r"""
types = sorted(set(ct[te])); cmap = plt.get_cmap('tab20')
fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
for ax, name, title in [(axes[0], 'vae_d2_s1', 'VAE euclidien (d = 2)'),
                        (axes[1], 'pvae_d2_c1_nb_s1', 'Poincaré VAE (d = 2, c = 1)')]:
    Z = mods[name][2]
    for i, t in enumerate(types):
        k = te & (ct == t)
        ax.scatter(Z[k, 0], Z[k, 1], s=5, alpha=.8, color='black' if t == 'Normal' else cmap(i % 20),
                   label=t.replace('TCGA-', ''))
    if name.startswith('pvae'):
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='grey', lw=1.5))
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_aspect('equal'); ax.set_title(title)
axes[1].legend(markerscale=3, fontsize=7, ncol=2, loc='upper left', bbox_to_anchor=(1.01, 1))
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Géométrie hyperbolique : distance au centre et hiérarchie

Dans la boule de Poincaré, la distance au centre est d(0, z) = 2 artanh(√c ‖z‖) / √c : elle tend vers l'infini près du bord.
L'article suggère que le centre code les concepts généraux et le bord les concepts spécifiques.
On la calcule en direct pour les tissus sains et les tumeurs du test, puis on affiche les mesures de hiérarchie
calculées sur tous les modèles (`tcga/hierarchy_summary.csv`).
""")

code(r"""
def poincare_radius(Z, c=1.0):
    return 2 * np.arctanh(np.clip(np.sqrt(c) * np.linalg.norm(Z, axis=1), 0, 1 - 1e-12)) / np.sqrt(c)

r = poincare_radius(mods['pvae_d2_c1_nb_s1'][2])
print('PVAE d = 2, distance hyperbolique moyenne au centre (test) : tissus sains %.2f | tumeurs %.2f'
      % (r[te & (st == 'Normal')].mean(), r[te & tum].mean()))
display(Markdown('**Hiérarchie** : st = distance moyenne entre échantillons du même sous-type, ty = même type mais '
                 'autre sous-type, rapportées à la distance moyenne entre types différents (= 1). '
                 'Hiérarchie respectée si st < ty < 1. r_sain / r_tum = distance au centre.'))
display(pd.read_csv(f'{W}/tcga/hierarchy_summary.csv'))
""")

md(r"""
## 5. Classification en direct (encodeur gelé)

L'encodeur pré-entraîné est gelé. Une régression logistique est entraînée sur la partie **fine-tuning** et évaluée
sur le **test** (type de cancer, 18 classes). Pour le PVAE, on classe log₀(μ), l'image de μ dans l'espace tangent
à l'origine (un espace plat où une régression logistique a du sens).
""")

code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score


def log0(Z, c=1.0):
    n = np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)
    return np.arctanh(np.clip(np.sqrt(c) * n, 0, 1 - 1e-6)) * Z / (np.sqrt(c) * n)


clfs, res = {}, []
for name in ['vae_d2_s1', 'pvae_d2_c1_nb_s1', 'vae_d10_s1', 'pvae_d10_c1_nb_s1']:
    Z = mods[name][2]
    F = log0(Z) if name.startswith('pvae') else Z
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(F[ft & tum], ct[ft & tum])
    p = clf.predict(F[te & tum]); clfs[name] = clf
    res.append(dict(modele=name, accuracy=accuracy_score(ct[te & tum], p),
                    f1_macro=f1_score(ct[te & tum], p, average='macro')))
display(pd.DataFrame(res).round(3))
print('Référence : régression logistique sur les 2000 gènes = 0.965 (tcga/finetune_results.csv)')
""")

md(r"""
## 6. Un échantillon du test, pas à pas

On tire un échantillon tumoral du test, on prédit son type avec le PVAE d = 10, on cherche ses 5 plus proches
voisins (distance hyperbolique) parmi les échantillons du fine-tuning, et on le place sur le disque 2D.
""")

code(r"""
rng = np.random.default_rng(7)
i = rng.choice(np.flatnonzero(te & tum))
Z10 = mods['pvae_d10_c1_nb_s1'][2]
print('Échantillon :', meta['sampleID'][i], '| vrai type :', ct[i], '| sous-type :', meta['subtype'][i])
print('Type prédit (PVAE d = 10, régression logistique sur log0(mu)) :', clfs['pvae_d10_c1_nb_s1'].predict(log0(Z10[i:i + 1]))[0])


def pdist(a, B, c=1.0):
    d2 = ((B - a) ** 2).sum(1)
    den = (1 - c * (a ** 2).sum()) * (1 - c * (B ** 2).sum(1))
    return np.arccosh(np.clip(1 + 2 * c * d2 / den, 1, None)) / np.sqrt(c)


cand = np.flatnonzero(ft)
d = pdist(Z10[i], Z10[cand]); o = np.argsort(d)[:5]
display(pd.DataFrame({'voisin (fine-tuning)': meta['sampleID'].to_numpy()[cand[o]], 'type': ct[cand[o]],
                      'sous-type': meta['subtype'].to_numpy()[cand[o]], 'distance hyperbolique': d[o].round(3)}))

Z2 = mods['pvae_d2_c1_nb_s1'][2]
fig, ax = plt.subplots(figsize=(6.5, 6.5))
ax.scatter(Z2[te, 0], Z2[te, 1], s=3, c='lightgrey', label='test')
k = te & (ct == ct[i]); ax.scatter(Z2[k, 0], Z2[k, 1], s=6, label=ct[i])
ax.scatter(Z2[i, 0], Z2[i, 1], marker='*', s=350, c='red', edgecolors='black', label='échantillon choisi')
ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='grey'))
ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect('equal'); ax.legend(loc='lower left')
ax.set_title('Position sur le disque de Poincaré (d = 2)'); plt.show()
""")

md(r"""
## 7. Reconstruction (partie générative)

Le décodeur renvoie une loi normale sur les 2000 gènes ; on compare sa moyenne aux vraies valeurs (z-scores)
sur les échantillons du test (un tirage de z, graine fixée).
""")

code(r"""
torch.manual_seed(0)
idx = np.flatnonzero(te); j = int(np.flatnonzero(idx == i)[0])
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, name in zip(axes, ['vae_d10_s1', 'pvae_d10_c1_nb_s1']):
    m, a, _ = mods[name]
    os.environ['PVAE_BOUNDS'] = getattr(a, 'pvae_bounds', '1')
    with torch.no_grad():
        xt = torch.from_numpy(X[idx]).to(dev, torch.get_default_dtype())
        rec = torch.cat([m(b, K=1)[1].mean.squeeze(0) for b in xt.split(512)]).cpu().numpy()
    corr = np.mean([np.corrcoef(X[idx][k], rec[k])[0, 1] for k in range(len(idx))])
    ax.scatter(X[i], rec[j], s=3, alpha=.5)
    ax.plot([-4, 4], [-4, 4], color='grey', lw=1)
    ax.set_xlabel('expression réelle (z-score)'); ax.set_ylabel('reconstruction')
    ax.set_title(f'{name} : corrélation moyenne sur le test = {corr:.3f}')
plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Résultats complets

Tableaux lus dans les fichiers de résultats (calculés par les scripts de `tcga/`, voir `RESULTATS.md`).
""")

code(r"""
rows = []
for log in sorted(glob.glob(f'{W}/pvae/experiments/mnist/*/*/run.log')):
    v = re.findall(r'mlik: (-?[\d.]+)', open(log).read())
    rows.append(dict(modele=log.split('/')[-3], NLL_test_nous=abs(float(v[-1])) if v else np.nan))
mn = pd.DataFrame(rows); mn['NLL_article'] = mn['modele'].map({'vae_d2_s1': 144.5, 'pvae_c0.7_geo_d2_s1': 143.8})
display(Markdown('**Reproduction MNIST** (d = 2, IWAE 5000 échantillons, une graine)')); display(mn.round(2))

r = pd.read_csv(f'{W}/tcga/finetune_results.csv')
for task, lab in [('type', 'type de cancer'), ('subtype', 'sous-type')]:
    t = r[r.task == task].groupby(['config', 'mode']).acc.agg(['mean', 'std']).round(3)
    t = t.apply(lambda x: f"{x['mean']:.3f}" + ('' if pd.isna(x['std']) else f" ± {x['std']:.3f}"), axis=1).unstack('mode')
    display(Markdown(f'**Fine-tuning, tâche {lab}** : accuracy sur le test, moyenne ± écart-type sur 3 graines '
                     '(probe = encodeur SSL gelé + tête PyTorch, finetune = encodeur SSL entraîné, '
                     'scratch = sans SSL, raw = régression logistique sur les 2000 gènes)'))
    display(t.fillna(''))

m = pd.read_csv(f'{W}/tcga/test_metrics.csv')
a = m.groupby('config').agg(graines=('seed', 'size'), recon=('recon', 'mean'), kl=('kl', 'mean'),
                            nll_iwae=('nll_iwae', 'mean'), ecart_type=('nll_iwae', 'std')).round(1).sort_values('nll_iwae')
display(Markdown('**Vraisemblance sur le vrai test TCGA** (par échantillon, IWAE K = 500, plus bas = meilleur)'))
display(a)
""")

md(r"""
## 9. Ce qu'il faut retenir

* **Reproduction** : sur MNIST (d = 2) on retrouve les valeurs de l'article (VAE 144,5 ; P-VAE 143,4 contre 143,8).
* **Vraisemblance sur TCGA** : PVAE et VAE très proches ; le décodeur gyroplan n'aide qu'en dimension 2.
* **Type de cancer** : meilleur score = PVAE d = 10 entraîné sans pré-entraînement (96,9 % ± 0,2), très proche du
  PVAE pré-entraîné puis fine-tuné (96,7 %) et de la régression logistique sur les gènes (96,5 %).
* **Sous-type** : la régression logistique sur les 2000 gènes reste la meilleure (78,0 %) ; meilleur réseau 72,9 %.
* **Pré-entraînement SSL** : son effet dépend de la configuration. Il aide le PVAE en dimension 2 (75,7 % contre
  70,9 %, pour les 3 graines) et un peu la dimension 5 pour les sous-types ; il n'aide pas le VAE en dimension 2 ;
  aucun effet en dimension 10.
* **Espace latent** : hiérarchie visible (même sous-type < même type < types différents) et tissus sains plus loin du
  centre, pour le VAE comme pour le PVAE ; la géométrie hyperbolique ne la rend pas plus marquée sur ces données.
* **Limites** (détail dans le README) : 3 graines et un seul découpage patient, ablations sur une graine,
  NLL avec K = 500, sonde PyTorch mal optimisée (on utilise sklearn pour l'encodeur gelé), validation interne de
  pvae par échantillon (sans effet sur l'entraînement).
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'venv-gpu', 'display_name': 'Python (venv-gpu, PVAE)', 'language': 'python'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, f'{W}/demo.ipynb')
print('Ecrit :', f'{W}/demo.ipynb')
