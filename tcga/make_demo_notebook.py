"""Construit demo.ipynb : notebook de demonstration pour la soutenance.
Le notebook ne re-entraine aucun VAE : il charge les modeles pre-entraines, encode les donnees en direct et
entraine seulement des classifieurs legers (regressions logistiques, quelques secondes). Les modeles fine-tunes
sont relus depuis checkpoints_finetune/ (crees par tcga/finetune.py --save-dir).
Usage : venv-gpu/bin/python tcga/make_demo_notebook.py
        venv-gpu/bin/python -m nbconvert --to notebook --execute --inplace demo.ipynb
(noyau Jupyter 'venv-gpu' installe par install.sh : python -m ipykernel install --user --name venv-gpu)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W
import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# Démonstration : VAE euclidien et Poincaré VAE sur TCGA

Projet M2 Systèmes Autonomiques (Évry Paris-Saclay), Nadir MADI et Faressi Elhadj MADANI, encadrant M. Hamidi.
Article : Mathieu et al., *Continuous Hierarchical Representations with Poincaré Variational Auto-Encoders*, NeurIPS 2019.

Ce notebook **ne ré-entraîne aucun VAE** : il charge les VAE déjà pré-entraînés, encode les données en direct et
entraîne seulement des **classifieurs légers** (régressions logistiques, quelques secondes). Les modèles
**fine-tunés** sont relus depuis `checkpoints_finetune/`. Durée totale : environ 1 à 2 minutes sur GPU.

**Parcours pour la soutenance (4 à 5 minutes)** : les sections marquées ★ suffisent
(0, 1.1, 1.4, 2, 4, 6, 7, 8, 9 et 10 ; la reconstruction, demandée par le sujet, en fait partie). Les autres sont **facultatives** (détails, à montrer si on pose la question).

| | Section | Contenu |
|---|---|---|
| ★ | 0 | Configuration, fichiers nécessaires |
| ★ | 1 | Données : fichiers Parquet, dimensions, distributions, découpage par patient (1.2, 1.3 facultatives) |
| ★ | 2 | Reproduction MNIST (article) |
| | 3 | Architecture VAE / P-VAE (facultative) |
| ★ | 4 | Espace latent 2D : plan euclidien et disque de Poincaré |
| | 5 | Géométrie hyperbolique, hiérarchie, voisins hyperboliques (facultative) |
| ★ | 6 | Classification en direct (encodeur gelé) : type et sous-type |
| ★ | 7 | Vrai fine-tuning : prédiction d'un modèle fine-tuné |
| ★ | 8 | Reconstruction et MSE |
| ★ | 9 | Résultats expérimentaux (graphiques tirés des CSV) |
| ★ | 10 | Ce qu'il faut retenir |
""")

md("## 0. Configuration ★")
code(r"""
import argparse, glob, json, os, re, sys, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
warnings.filterwarnings('ignore')

# dossier du projet : celui du notebook (ou la variable WORKDIR) ; aucun chemin fixe
W = os.path.abspath(os.environ.get('WORKDIR', '.'))
assert os.path.isdir(f'{W}/tcga'), 'lancer le notebook depuis le dossier du projet (ou definir WORKDIR)'
sys.path[:0] = [f'{W}/pvae', f'{W}/pvae/pvae']
import models                                         # code de l'article (pvae), avec nos corrections
torch.distributions.Distribution.set_default_validate_args(False)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
MODELS = ['vae_d2_s1', 'pvae_d2_c1_nb_s1', 'vae_d10_s1', 'pvae_d10_c1_nb_s1']

def run_dir(name):
    r = sorted(glob.glob(f'{W}/pvae/experiments/tcga/{name}/*/'))
    return r[-1] if r else None

need = {'tcga/X.npy (données prétraitées)': os.path.exists(f'{W}/tcga/X.npy'),
        'data/*.parquet (données brutes, facultatif)': os.path.exists(f'{W}/data/label.parquet'),
        'modèles pré-entraînés (4 runs)': all(run_dir(n) and os.path.exists(run_dir(n) + 'model.rar') for n in MODELS),
        'checkpoints_finetune/ (modèles fine-tunés)': bool(glob.glob(f'{W}/checkpoints_finetune/*.pt'))}
display(pd.Series(need, name='présent'))
assert need['tcga/X.npy (données prétraitées)'] and need['modèles pré-entraînés (4 runs)'], \
    'fichiers manquants : voir README, section « Récupérer les modèles et X.npy »'

X = np.load(f'{W}/tcga/X.npy')                        # 2000 gènes, log(1+x) puis z-score (stats du pré-entraînement)
meta = pd.read_csv(f'{W}/tcga/meta.csv', keep_default_na=False)
info = json.load(open(f'{W}/tcga/info.json'))
split, ct, st = meta['split'].to_numpy(), meta['cancer_type'].to_numpy(), meta['sample_type'].to_numpy()
sub = meta['subtype'].to_numpy()
te, ft, tum = split == 'test', split == 'finetune', st == 'Tumour'
print('Appareil :', dev, '| torch', torch.__version__, '| matrice X :', X.shape)
""")

md(r"""
## 1. Exploration des données

### 1.1 Les deux fichiers Parquet ★

Le dossier Drive du sujet fournit deux fichiers :
* `label.parquet` : une ligne par échantillon (prélèvement), avec le patient, le type de tissu (tumeur ou sain),
  le type de cancer et le sous-type moléculaire ;
* `mRNA_coding.omics.parquet` : une ligne par échantillon (`caseID`) et une colonne par gène codant (19 887 gènes).
  Les noms de colonnes sont des **identifiants Ensembl** (`ENSG…`, un identifiant stable par gène humain).
  Les valeurs sont des niveaux d'expression ARNm **non transformés** (pas de logarithme : de 0 à environ 3·10⁵,
  12 % de zéros) ; la normalisation exacte appliquée en amont n'est pas documentée dans le dossier Drive.

Si les fichiers Parquet ne sont pas présents (ils ne sont pas dans le dépôt GitHub), on affiche les mêmes
informations à partir des fichiers prétraités `tcga/meta.csv` et `tcga/X.npy`.
On n'affiche que les colonnes utilisées par le projet (identifiants anonymisés TCGA, type de tissu, type, sous-type) :
`label.parquet` contient aussi des données cliniques (survie, statut vital) que le projet n'utilise pas.
""")
code(r"""
if need['data/*.parquet (données brutes, facultatif)']:
    import pyarrow.parquet as pq
    lab = pd.read_parquet(f'{W}/data/label.parquet')
    sch = pq.read_schema(f'{W}/data/mRNA_coding.omics.parquet')
    nrows = pq.ParquetFile(f'{W}/data/mRNA_coding.omics.parquet').metadata.num_rows
    cols = ['caseID'] + [c for c in sch.names if c != 'caseID'][:10]
    expr20 = pq.read_table(f'{W}/data/mRNA_coding.omics.parquet', columns=cols).slice(0, 20).to_pandas()
    print(f'label.parquet : {lab.shape[0]} lignes x {lab.shape[1]} colonnes')
    print('colonnes :', list(lab.columns), '(seules les colonnes utilisées sont affichées)')
    display(Markdown('**20 premières lignes des étiquettes** (`label.parquet`)'))
    display(lab[['sampleID', 'patient', 'sample_type', 'cancer_type', 'subtype']].head(20))
    print(f'mRNA_coding.omics.parquet : {nrows} échantillons x {len(sch.names) - 1} gènes (+ caseID)')
    display(Markdown('**20 premières lignes, 10 premiers gènes** (valeurs brutes)')); display(expr20)
else:
    print('Fichiers Parquet absents : affichage à partir des données prétraitées (tcga/meta.csv, tcga/X.npy).')
    display(Markdown('**20 premières lignes des étiquettes** (`tcga/meta.csv`)'))
    display(meta[['caseID', 'sampleID', 'patient', 'sample_type', 'cancer_type', 'subtype']].head(20))
    display(Markdown('**20 premières lignes, 10 premiers gènes retenus** (valeurs prétraitées : log(1+x) puis z-score)'))
    display(pd.DataFrame(X[:20, :10], columns=info['genes'][:10], index=meta['caseID'][:20]).round(3))
""")

md(r"""
### 1.2 Dimensions et prétraitement (facultatif)

`tcga/prepare_tcga.py` : contrôles (aucun NaN, aucune valeur infinie ou négative, aucun identifiant dupliqué),
jointure par `sampleID` (16 premiers caractères de `caseID`), log(1 + x), découpage par patient, puis les
**2000 gènes les plus variables** et le z-score, calculés **sur le pré-entraînement seulement**.
Les statistiques de standardisation sont sauvegardées dans `tcga/standardization.npz` pour prétraiter un nouvel
échantillon exactement de la même façon.
""")
code(r"""
dims = pd.DataFrame({'étape': ['expression brute', 'après jointure et sélection des gènes (X.npy)'],
                     'échantillons': [9349, X.shape[0]], 'variables': [19887, X.shape[1]]})
display(dims)
print('Exemples de gènes retenus (les plus variables) :', info['genes'][:5])
print('X : moyenne %.3f, écart-type %.3f sur le pré-entraînement (z-score), min %.1f, max %.1f'
      % (X[split == 'pretrain'].mean(), X[split == 'pretrain'].std(), X.min(), X.max()))
if os.path.exists(f'{W}/tcga/standardization.npz'):
    s = np.load(f'{W}/tcga/standardization.npz')
    print('standardization.npz :', {k: s[k].shape for k in s.files})
""")

md("### 1.3 Distribution des types et des sous-types (facultatif)")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
tab = pd.crosstab(meta.loc[tum, 'cancer_type'].str.replace('TCGA-', ''), meta.loc[tum, 'split'])
tab = tab.loc[tab.sum(1).sort_values(ascending=False).index, ['pretrain', 'finetune', 'test']]
tab.plot.bar(stacked=True, ax=axes[0], width=.8, color=['#3b6ea8', '#e0a030', '#c0504d'])
axes[0].set_title('Tumeurs par type de cancer et par partie (18 types)'); axes[0].set_ylabel("nombre d'échantillons")
valid = meta['subtype_valid'].astype(str) == 'True'
vc = meta.loc[valid, 'subtype'].value_counts()
axes[1].bar(range(len(vc)), vc.values, color='#3b6ea8'); axes[1].set_yscale('log')
axes[1].set_title(f'Sous-types valides : {len(vc)} classes, très déséquilibrées (échelle log)')
axes[1].set_xlabel('sous-types, du plus fréquent au plus rare'); axes[1].set_ylabel('échantillons')
plt.tight_layout(); plt.show()
print('5 sous-types les plus fréquents :', vc.head(5).to_dict())
print('Sous-types les plus rares :', vc.tail(5).to_dict())
""")

md(r"""
### 1.4 Découpage par patient ★

Un patient peut avoir plusieurs échantillons (par exemple une tumeur et un tissu sain). Le découpage 60 / 20 / 20 est
donc fait **par patient** (`StratifiedGroupKFold`, stratifié sur le type) : un patient n'est que dans **une seule**
partie, sinon le modèle pourrait reconnaître le patient plutôt que le cancer.
* **pré-entraînement** : entraînement des VAE sans étiquette (SSL) ;
* **fine-tuning** : entraînement des classifieurs ;
* **test** : évaluation finale.
""")
code(r"""
tab = pd.crosstab(meta['split'], meta['sample_type'], margins=True, margins_name='total')
tab['patients'] = meta.groupby('split')['patient'].nunique()
tab.loc['total', 'patients'] = meta['patient'].nunique()
display(tab.loc[['pretrain', 'finetune', 'test', 'total']])
print("Patients présents dans plus d'une partie :", int((meta.groupby('patient')['split'].nunique() > 1).sum()))
print('Types de tumeur :', meta.loc[tum, 'cancer_type'].nunique(),
      '| sous-types valides :', meta.loc[meta['subtype_valid'].astype(str) == 'True', 'subtype'].nunique())
""")

md(r"""
## 2. Reproduction de l'article sur MNIST ★

Commandes du README de pvae (dimension 2, 80 epochs, NLL estimée par IWAE avec 5000 échantillons, une graine,
float32, sans bornes). Résultats lus dans `results/mnist/mnist_results.json` (fichier léger créé par
`tcga/export_mnist_results.py`, présent dans le dépôt même sans les dossiers d'entraînement).
""")
code(r"""
mn = json.load(open(f'{W}/results/mnist/mnist_results.json'))['runs']
t = pd.DataFrame(mn).T[['manifold', 'c', 'dec', 'latent_dim', 'epochs', 'iwae_samples', 'nll_iwae_test', 'nll_article']]
t['écart'] = (t['nll_iwae_test'].astype(float) - t['nll_article'].astype(float)).round(2)
display(t)
fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
for k, (name, lab) in enumerate([('vae_d2_s1', 'VAE'), ('pvae_c0.7_geo_d2_s1', 'P-VAE (c = 0,7, Geo)')]):
    for j, (kind, title) in enumerate([('recon', 'haut : originaux, bas : reconstructions'), ('gen_means', 'images générées')]):
        ax = axes[2 * k + j]; f = f'{W}/results/mnist/{name}_{kind}.png'
        if os.path.exists(f):
            ax.imshow(plt.imread(f), cmap='gray')
        ax.set_title(f'{lab}\n{title}', fontsize=10); ax.axis('off')
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Architecture VAE / P-VAE (facultatif)

Les deux modèles ont **la même architecture** ; seul l'espace latent change.
L'encodeur produit μ (branche `fc21`) et σ (branche `fc22`, softplus) ; on tire z = μ + σ·ε (VAE) ou on utilise la
normale enveloppée sur la boule de Poincaré (P-VAE, μ envoyé sur la boule par exp₀).
Le décodeur relit z (après log₀ pour le P-VAE, décodeur « Wrapped ») et renvoie une loi normale sur les 2000 gènes.
""")
code(r"""
fig, ax = plt.subplots(figsize=(15, 3.6)); ax.axis('off'); ax.set_xlim(0, 15); ax.set_ylim(0, 3.6)
def box(x, y, w, h, txt, col):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=col, ec='black', lw=1)); ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=9)
def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), zorder=5,
                arrowprops=dict(arrowstyle='-|>', lw=1.3, color='black', shrinkA=0, shrinkB=0, mutation_scale=12))
box(0.1, 1.4, 1.3, .8, 'x\n2000 gènes', '#eeeeee'); box(1.8, 1.4, 1.4, .8, 'Linéaire 256\n+ ReLU', '#dde6f3')
box(3.6, 1.4, 1.4, .8, 'Linéaire 256\n+ ReLU', '#dde6f3')
box(5.5, 2.3, 2.1, .8, 'μ (fc21, d)\nP-VAE : exp₀(μ) ∈ 𝔹ᵈ', '#f6dcd9'); box(5.5, 0.5, 2.1, .8, 'σ (fc22, d)\nsoftplus', '#f6dcd9')
box(8.1, 1.4, 2.3, .8, 'z ∈ ℝᵈ (VAE) ou 𝔹ᵈ\n(normale enveloppée)', '#e2f0d9')
box(10.8, 1.4, 1.5, .8, 'P-VAE : log₀(z)\nLinéaire 256 + ReLU', '#dde6f3'); box(12.6, 1.4, 1.1, .8, 'Linéaire 256\n+ ReLU', '#dde6f3')
box(13.95, 1.4, 1.0, .8, 'x̂\n2000', '#eeeeee')
for a in [(1.4, 1.8, 1.8, 1.8), (3.2, 1.8, 3.6, 1.8), (5.0, 1.9, 5.5, 2.6), (5.0, 1.7, 5.5, 0.9), (7.6, 2.6, 8.1, 1.9),
          (7.6, 0.9, 8.1, 1.7), (10.4, 1.8, 10.8, 1.8), (12.3, 1.8, 12.6, 1.8), (13.7, 1.8, 13.95, 1.8)]:
    arrow(*a)
ax.text(3.4, 3.3, 'encodeur q(z | x)', ha='center', fontsize=11); ax.text(12.3, 3.3, 'décodeur p(x | z)', ha='center', fontsize=11)
ax.text(9.25, 0.6, 'd ∈ {2, 5, 10} ; c = 1 pour le P-VAE', ha='center', fontsize=9, style='italic')
plt.show()
""")

md(r"""
## 4. Chargement des modèles et espace latent 2D ★

Le pré-entraînement auto-supervisé (SSL) est l'entraînement du VAE lui-même : reconstruire l'expression des gènes
sans aucune étiquette, sur la partie pré-entraînement. On charge quatre modèles (graine 1) : VAE euclidien et
Poincaré VAE (c = 1, sans bornes) en dimension 2 et 10, **dans la précision de leur entraînement (float64)**, et on
encode chaque échantillon par la moyenne μ de q(z|x).

Figure : échantillons du **test** uniquement (patients jamais vus), couleur = type de cancer, noir = tissu sain.
Pour le P-VAE, le cercle gris est le bord de la boule (rayon 1/√c = 1), à distance hyperbolique infinie du centre.
""")
code(r"""
def load(name):
    run = run_dir(name)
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
for name in MODELS:
    m, a = load(name)
    mods[name] = (m, a, encode(m, a))
    print(f"{name:20s} variété={a.manifold:12s} dim={a.latent_dim:3d} c={a.c} précision={torch.get_default_dtype()} "
          f"bornes={getattr(a, 'pvae_bounds', '-') if a.manifold == 'PoincareBall' else 'sans objet'}")

types = sorted(set(ct[te])); cmap = plt.get_cmap('tab20')
fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
for ax, name, title in [(axes[0], 'vae_d2_s1', 'VAE euclidien (d = 2)'), (axes[1], 'pvae_d2_c1_nb_s1', 'Poincaré VAE (d = 2, c = 1)')]:
    Z = mods[name][2]
    for i, t in enumerate(types):
        k = te & (ct == t)
        ax.scatter(Z[k, 0], Z[k, 1], s=5, alpha=.8, color='black' if t == 'Normal' else cmap(i % 20), label=t.replace('TCGA-', ''))
    if name.startswith('pvae'):
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='grey', lw=1.5)); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_aspect('equal'); ax.set_title(title)
axes[1].legend(markerscale=3, fontsize=7, ncol=2, loc='upper left', bbox_to_anchor=(1.01, 1))
plt.tight_layout(); plt.show()
""")

md(r"""
## 5. Géométrie hyperbolique, hiérarchie et voisins (facultatif)

Distance au centre : d(0, z) = 2 artanh(√c ‖z‖) / √c, qui tend vers l'infini près du bord. Les mesures de hiérarchie
(calculées sur tous les modèles, `tcga/hierarchy_summary.csv`) comparent les distances moyennes entre échantillons
du même type **et** du même sous-type (st), du même type mais d'un autre sous-type (ty) et de types différents (= 1),
trois catégories disjointes : la hiérarchie est respectée si st < ty < 1. TCGA n'est pas un arbre strict : quatre
sous-types (GI.CIN, GI.GS, GI.HM-SNV, GI.MSI) sont partagés par COAD et STAD ; ces paires COAD/STAD ne comptent que
dans « types différents » (la colonne st_ancien donne l'ancienne mesure, qui les mélangeait aussi à st). Enfin, on cherche les 5 plus proches voisins **hyperboliques** d'un
échantillon du test parmi le fine-tuning.
""")
code(r"""
def poincare_radius(Z, c=1.0):
    return 2 * np.arctanh(np.clip(np.sqrt(c) * np.linalg.norm(Z, axis=1), 0, 1 - 1e-15)) / np.sqrt(c)

def pdist(a, B, c=1.0):
    d2 = ((B - a) ** 2).sum(1); den = (1 - c * (a ** 2).sum()) * (1 - c * (B ** 2).sum(1))
    return np.arccosh(np.clip(1 + 2 * c * d2 / den, 1, None)) / np.sqrt(c)

r = poincare_radius(mods['pvae_d2_c1_nb_s1'][2])
print('P-VAE d = 2, distance hyperbolique moyenne au centre (test) : tissus sains %.2f | tumeurs %.2f'
      % (r[te & (st == 'Normal')].mean(), r[te & tum].mean()))
display(pd.read_csv(f'{W}/tcga/hierarchy_summary.csv'))

rng = np.random.default_rng(7); i = rng.choice(np.flatnonzero(te & tum)); Z10 = mods['pvae_d10_c1_nb_s1'][2]
cand = np.flatnonzero(ft); d = pdist(Z10[i], Z10[cand]); o = np.argsort(d)[:5]
print('Échantillon du test :', meta['sampleID'][i], '| type :', ct[i], '| sous-type :', sub[i])
display(pd.DataFrame({'voisin (fine-tuning)': meta['sampleID'].to_numpy()[cand[o]], 'type': ct[cand[o]],
                      'sous-type': sub[cand[o]], 'distance hyperbolique (P-VAE d = 10)': d[o].round(3)}))
""")

md(r"""
## 6. Classification en direct, encodeur gelé ★

L'encodeur pré-entraîné est **gelé** ; une régression logistique (quelques secondes) est entraînée sur la partie
**fine-tuning** et évaluée sur le **test**. Pour le P-VAE, on classe log₀(μ), l'image de μ dans l'espace tangent
à l'origine. Deux tâches, avec **les mêmes critères que `tcga/evaluate.py`** :
* **type de cancer** : tumeurs, 18 classes ;
* **sous-type** : tumeurs dont le sous-type est connu ; on garde les **61 sous-types** présents au moins 3 fois dans
  le fine-tuning (23 échantillons du test, appartenant à 6 sous-types plus rares, sont exclus). Ces 61 classes ne
  sont pas forcément toutes présentes dans le test : le F1 macro est calculé sur les classes présentes dans les
  vraies étiquettes ou les prédictions du test.
""")
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score


def log0(Z, c=1.0):
    n = np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12, None)
    return np.arctanh(np.clip(np.sqrt(c) * n, 0, 1 - 1e-15)) * Z / (np.sqrt(c) * n)


def task_masks():                                     # identique a tcga/evaluate.py et tcga/finetune.py
    yield 'type', ft & tum, te & tum, ct
    ok = meta['subtype_valid'].astype(str).eq('True').to_numpy()
    counts = pd.Series(sub[ft & ok]).value_counts(); seen = set(counts[counts >= 3].index)
    keep = np.array([v in seen for v in sub])
    yield 'subtype', ft & ok & keep, te & ok & keep, sub


TASKS = {t: (tr, ts, y) for t, tr, ts, y in task_masks()}
for t, (tr, ts, y) in TASKS.items():
    print(f'{t:8s} : {len(set(y[tr]))} classes retenues | {tr.sum()} exemples de fine-tuning | {ts.sum()} exemples de test '
          f'| classes présentes dans le test : {len(set(y[ts]))}')

clfs, res = {}, []
for name in MODELS:
    Z = mods[name][2]; F = log0(Z) if name.startswith('pvae') else Z
    for t, (tr, ts, y) in TASKS.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(F[tr], y[tr])
        p = clf.predict(F[ts]); clfs[name, t] = clf
        res.append(dict(modele=name, tache=t, accuracy=accuracy_score(y[ts], p), f1_macro=f1_score(y[ts], p, average='macro')))
display(pd.DataFrame(res).pivot(index='modele', columns='tache', values=['accuracy', 'f1_macro']).round(3))
print('Référence (tcga/finetune_results.csv) : régression logistique sur les 2000 gènes prétraités : '
      'type 0,965 (F1 0,960) ; sous-type 0,780 (F1 0,681)')

F10 = log0(mods['pvae_d10_c1_nb_s1'][2])
print('\nExemples de prédictions (P-VAE d = 10, encodeur gelé), 4 échantillons du test qui ont un sous-type retenu :')
ex = np.flatnonzero(TASKS['subtype'][1])[[3, 50, 300, 700]]
display(pd.DataFrame({'échantillon': meta['sampleID'].to_numpy()[ex], 'vrai type': ct[ex],
                      'type prédit': clfs['pvae_d10_c1_nb_s1', 'type'].predict(F10[ex]),
                      'vrai sous-type': sub[ex], 'sous-type prédit': clfs['pvae_d10_c1_nb_s1', 'subtype'].predict(F10[ex])}))
""")

md(r"""
## 7. Vrai fine-tuning ★

Trois modes, avec **la même tête linéaire** (entrée log₀(μ)) et les mêmes réglages (`tcga/finetune.py`) :
* **probe** : encodeur pré-entraîné **gelé**, seule la tête est entraînée ;
* **finetune** : encodeur pré-entraîné **entraîné avec la tête** (sauf la courbure c, fixe ; la branche σ ne reçoit
  pas de gradient puisque la tête ne lit que μ) ;
* **scratch** : même architecture **initialisée au hasard**, sans pré-entraînement.

Arrêt précoce sur le F1 macro d'une validation formée de 15 % des **patients** du fine-tuning. Les meilleurs
encodeurs et têtes de quelques configurations ont été sauvegardés dans `checkpoints_finetune/`
(`tcga/finetune.py --save-dir`) ; on les relit ici et on prédit le test **sans aucun entraînement**.
""")
code(r"""
def load_finetuned(path):
    ck = torch.load(path, weights_only=False, map_location='cpu')
    a = argparse.Namespace(**ck['args'])
    os.environ['PVAE_BOUNDS'] = getattr(a, 'pvae_bounds', '1')
    torch.set_default_dtype(torch.float32)            # le fine-tuning est fait en float32 (voir tcga/finetune.py)
    enc = getattr(models, f'VAE_{a.model}')(a).enc
    enc.load_state_dict(ck['encoder'])
    head = nn.Linear(enc.manifold.coord_dim, len(ck['classes'])); head.load_state_dict(ck['head'])
    return enc.to(dev).eval(), head.to(dev).eval(), ck


rows = []
for path in sorted(glob.glob(f'{W}/checkpoints_finetune/*.pt')):
    enc, head, ck = load_finetuned(path)
    tr, ts, y = TASKS[ck['task']]; idx = np.flatnonzero(ts)
    with torch.no_grad():
        logits = head(enc.manifold.logmap0(enc(torch.from_numpy(X[idx]).float().to(dev))[0]))
    pred = np.array(ck['classes'])[logits.argmax(1).cpu().numpy()]
    rows.append(dict(fichier=os.path.basename(path), tache=ck['task'], mode=ck['mode'],
                     accuracy=accuracy_score(y[idx], pred), f1_macro=f1_score(y[idx], pred, average='macro'),
                     accuracy_enregistree=ck['metrics']['acc'], epoch_retenue=ck['metrics']['best_epoch']))
    if ck['task'] == 'subtype' and 'PVAE' in path:
        k = np.flatnonzero(np.isin(idx, ex))
        prob = torch.softmax(logits, 1).max(1).values.cpu().numpy()
        print(f'Prédictions du modèle fine-tuné {os.path.basename(path)} sur les mêmes échantillons :')
        display(pd.DataFrame({'échantillon': meta['sampleID'].to_numpy()[idx[k]], 'vrai sous-type': y[idx[k]],
                              'sous-type prédit': pred[k], 'probabilité': prob[k].round(2)}))
display(pd.DataFrame(rows).round(4))
""")

md(r"""
## 8. Reconstruction ★

Le décodeur renvoie une loi normale sur les 2000 gènes ; on compare sa moyenne aux vraies valeurs (z-scores) sur
**les mêmes échantillons du test** pour le VAE et le P-VAE (un tirage de z, graine fixée) : erreur quadratique
moyenne (MSE) par gène, corrélation moyenne par échantillon, et un échantillon tracé en détail.
""")
code(r"""
torch.set_default_dtype(torch.float64)              # modeles pre-entraines : float64
idx = np.flatnonzero(te); k0 = 3; rows = []
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, name in zip(axes, ['vae_d10_s1', 'pvae_d10_c1_nb_s1']):
    m, a, _ = mods[name]
    os.environ['PVAE_BOUNDS'] = getattr(a, 'pvae_bounds', '1'); torch.manual_seed(0)
    dt = next(m.parameters()).dtype
    with torch.no_grad():
        xt = torch.from_numpy(X[idx]).to(dev, dt)
        rec = torch.cat([m(b, K=1)[1].mean.squeeze(0) for b in xt.split(512)]).cpu().numpy()
    mse = float(((X[idx] - rec) ** 2).mean())
    corr = float(np.mean([np.corrcoef(X[idx][k], rec[k])[0, 1] for k in range(len(idx))]))
    rows.append(dict(modele=name, n_test=len(idx), MSE_par_gene=mse, correlation_moyenne=corr,
                     MSE_echantillon_trace=float(((X[idx[k0]] - rec[k0]) ** 2).mean())))
    ax.scatter(X[idx[k0]], rec[k0], s=3, alpha=.5); ax.plot([-4, 4], [-4, 4], color='grey', lw=1)
    ax.set_xlabel('expression réelle (z-score)'); ax.set_ylabel('reconstruction'); ax.set_title(f'{name} : MSE {mse:.3f}')
plt.tight_layout(); plt.show()
display(pd.DataFrame(rows).round(4))
""")

md(r"""
## 9. Résultats expérimentaux ★

Graphiques construits **uniquement** à partir des fichiers CSV du projet (`tcga/`) ; barres d'erreur = écart-type
sur 3 graines (régression logistique sur les gènes : une seule valeur, déterministe).
""")
code(r"""
S = pd.read_csv(f'{W}/tcga/summary_seeds.csv'); FTR = pd.read_csv(f'{W}/tcga/finetune_results.csv')
TM = pd.read_csv(f'{W}/tcga/test_metrics.csv')
dims_ = [2, 5, 10]; C = {'PCA': '#8c8c8c', 'VAE': '#3b6ea8', 'PVAE': '#c0504d'}

# (a) encodeur gele + regression logistique sklearn : ACP / VAE / P-VAE, accuracy et F1, type et sous-type
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
for j, (task, met) in enumerate([('type', 'acc'), ('type', 'f1'), ('subtype', 'acc'), ('subtype', 'f1')]):
    ax = axes[j]
    for k, (lab, pat) in enumerate([('PCA', 'PCA_d{}'), ('VAE', 'VAE_d{}'), ('PVAE', 'PVAE_d{}_c1.0_WrappedNormal_nobounds')]):
        v = [S[(S.model == pat.format(d)) & (S.task == task) & (S.classifier == 'logreg')] for d in dims_]
        ax.bar(np.arange(3) + (k - 1) * .27, [x[met].iloc[0] for x in v], .27, yerr=[np.nan_to_num(x[met + '_std'].iloc[0]) for x in v],
               color=C[lab], label=lab, capsize=2)
    ax.set_xticks(range(3), [f'd = {d}' for d in dims_]); ax.set_ylim(0, 1)
    ax.set_title(f"{'type' if task == 'type' else 'sous-type'} : {'accuracy' if met == 'acc' else 'F1 macro'}")
axes[0].legend(); fig.suptitle('Encodeur gelé + régression logistique (test)', y=1.02); plt.tight_layout(); plt.show()

# (b) fine-tuning : modes probe / finetune / scratch, accuracy et F1 macro, type et sous-type
cfg = [('VAE_d2', 'VAE d2'), ('VAE_d5', 'VAE d5'), ('VAE_d10', 'VAE d10'), ('PVAE_d2_c1.0_nobounds', 'P-VAE d2'),
       ('PVAE_d5_c1.0_nobounds', 'P-VAE d5'), ('PVAE_d10_c1.0_nobounds', 'P-VAE d10')]
MC = {'probe': '#c8c8c8', 'finetune': '#3b6ea8', 'scratch': '#e0a030'}
fig, axes = plt.subplots(2, 2, figsize=(16, 7))
for r_, task in enumerate(['type', 'subtype']):
    raw = FTR[(FTR['mode'] == 'raw') & (FTR.task == task)].iloc[0]
    for c_, met in enumerate(['acc', 'f1_macro']):
        ax = axes[r_, c_]
        for k, mode in enumerate(['probe', 'finetune', 'scratch']):
            g = [FTR[(FTR.config == cf) & (FTR['mode'] == mode) & (FTR.task == task)][met] for cf, _ in cfg]
            ax.bar(np.arange(6) + (k - 1) * .27, [x.mean() for x in g], .27, yerr=[x.std() for x in g], color=MC[mode], label=mode, capsize=2)
        ax.axhline(raw[met], color='green', ls='--', lw=1.2, label='logreg 2000 gènes prétraités')
        ax.set_xticks(range(6), [l for _, l in cfg]); ax.set_ylim(0, 1)
        ax.set_title(f"{'type' if task == 'type' else 'sous-type'} : {'accuracy' if met == 'acc' else 'F1 macro'}")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.04), frameon=False)
fig.suptitle('Fine-tuning (moyenne ± écart-type, 3 graines)', y=1.08); plt.tight_layout(); plt.show()

# (c) effet du pre-entrainement SSL : finetune - scratch par graine
fig, axes = plt.subplots(1, 2, figsize=(14, 3.6))
for ax, task in zip(axes, ['type', 'subtype']):
    for k, (cf, lab) in enumerate(cfg):
        a_ = FTR[(FTR.config == cf) & (FTR.task == task)].pivot_table(index='seed', columns='mode', values='acc')
        dlt = 100 * (a_['finetune'] - a_['scratch'])
        ax.scatter([k] * len(dlt), dlt, color='#c0504d' if 'PVAE' in cf else '#3b6ea8'); ax.hlines(dlt.mean(), k - .3, k + .3, color='black')
    ax.axhline(0, color='grey', lw=.8); ax.set_xticks(range(6), [l for _, l in cfg])
    ax.set_title(f"{'type' if task == 'type' else 'sous-type'} : accuracy(finetune) - accuracy(scratch), en points")
plt.tight_layout(); plt.show()

# (d) NLL sur le vrai test selon la dimension latente
fig, ax = plt.subplots(figsize=(6, 3.6))
for lab, pat, col in [('VAE', 'VAE_d{}', C['VAE']), ('P-VAE (final, sans bornes)', 'PVAE_d{}_c1.0_nobounds', C['PVAE'])]:
    v = [TM[TM.config == pat.format(d)]['nll_iwae'] for d in dims_]
    ax.errorbar(dims_, [x.mean() for x in v], yerr=[x.std() for x in v], marker='o', capsize=3, label=lab, color=col)
ax.set_xlabel('dimension latente d'); ax.set_ylabel('NLL IWAE (K = 500) par échantillon'); ax.set_xticks(dims_)
ax.set_title('Vraisemblance sur le test (plus bas = meilleur)'); ax.legend(); plt.tight_layout(); plt.show()

t = FTR[FTR['mode'] != 'raw'].groupby(['task', 'config', 'mode'])[['acc', 'f1_macro']].agg(['mean', 'std']).round(3)
display(Markdown('**Tableau complet du fine-tuning** (moyenne et écart-type sur 3 graines)')); display(t)
""")

md(r"""
## 10. Ce qu'il faut retenir ★

* **Reproduction** : sur MNIST (d = 2, une graine) on retrouve des valeurs proches de l'article (VAE 144,51 contre
  144,5 ; P-VAE 143,40 contre 143,8).
* **Vraisemblance sur TCGA** : P-VAE et VAE très proches ; le décodeur gyroplan n'aide qu'en dimension 2 (une graine).
* **Type de cancer** : meilleur score = P-VAE d = 10 entraîné sans pré-entraînement (96,9 % ± 0,2, F1 0,964), proche
  du P-VAE pré-entraîné puis fine-tuné (96,7 %) et de la régression logistique sur les 2000 gènes prétraités (96,5 %) ;
  ces écarts sont de l'ordre de l'écart-type et ne permettent pas de classer les méthodes.
* **Sous-type** : la régression logistique sur les 2000 gènes prétraités reste la meilleure (78,0 %, F1 0,681) ;
  elle utilise environ 15 % d'exemples étiquetés de plus que les réseaux (pas de validation). Meilleur réseau 72,9 %.
* **Pré-entraînement SSL** : pas de bénéfice systématique. Il aide le P-VAE en dimension 2 (75,7 % contre 70,9 %,
  pour les 3 graines) et un peu la dimension 5 pour les sous-types ; il n'aide pas le VAE en dimension 2 ; pas
  d'écart mesurable en dimension 10.
* **Espace latent** : hiérarchie visible (même type et sous-type < même type < types différents ; TCGA n'est pas un
  arbre strict, 4 sous-types étant partagés par COAD et STAD) et tissus sains plus loin du
  centre, pour le VAE comme pour le P-VAE ; la géométrie hyperbolique ne la rend pas plus marquée sur ces données.
* **Limites** (détail dans le README) : 3 graines et un seul découpage patient, ablations sur une graine, NLL avec
  K = 500, test déjà consulté lors du choix des modèles finaux, validation interne de pvae par échantillon.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'venv-gpu', 'display_name': 'Python (venv-gpu, PVAE)', 'language': 'python'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, f'{W}/demo.ipynb')
print('Ecrit :', f'{W}/demo.ipynb')
