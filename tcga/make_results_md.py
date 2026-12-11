"""Regenere RESULTATS.md a partir des fichiers de resultats (aucun calcul nouveau, seulement des tableaux).
Usage : python tcga/make_results_md.py  ->  RESULTATS.md (ou $RESULTATS_MD)
"""
import glob, json, os, re
import numpy as np, pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, D, R, E, EM, FIG, safe_append
T = R                     # dossier des CSV de resultats (tcga/ par defaut)
out = []


def md(df, digits=3):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == 'f':
            df[c] = df[c].map(lambda v: '' if pd.isna(v) else f'{v:.{digits}f}')
    cols = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join(str(v) for v in r.values) + ' |')
    return '\n'.join(lines)


def section(title, text=''):
    out.append(f'\n## {title}\n')
    if text:
        out.append(text + '\n')


out.append('# Resultats du projet Poincare VAE sur TCGA\n')
out.append('Fichier genere automatiquement par `tcga/make_results_md.py` a partir des CSV de `tcga/`. '
           'Moyenne et ecart-type sur les graines quand il y en a plusieurs (n = nombre de graines).\n')

# 1. MNIST
section('1. Reproduction MNIST (article, Table 2, dimension 2)',
        'Valeur = -log p(x) estimee par IWAE sur le jeu de test MNIST a la derniere epoch ; nombre d epochs et '
        'd echantillons IWAE lus dans args.json de chaque run (80 et 5000 pour nos resultats ; moins en mode QUICK=1, '
        'valeurs alors non comparables a l article). Une seule graine. Article : VAE 144.5, P-VAE (c = 0.7, Wrapped, '
        'decodeur Geo) 143.8.')
rows = []
for log in sorted(glob.glob(f'{EM}/*/*/run.log')):
    m = re.findall(r'mlik: (-?[\d.]+)', open(log).read())
    a = json.load(open(os.path.join(os.path.dirname(log), 'args.json')))
    rows.append(dict(run=log.split('/')[-3], epochs=a['epochs'], iwae_samples=a['iwae_samples'],
                     nll_iwae_test=abs(float(m[-1])) if m else np.nan))
if rows:
    out.append(md(pd.DataFrame(rows), 2))

# 2. encodeur gele
f = f'{T}/summary_seeds.csv'
if os.path.exists(f):
    s = pd.read_csv(f)
    section('2. Encodeur gele + classifieur sklearn (tcga/summary_seeds.csv)',
            'Classifieurs entraines sur la partie fine-tuning, evalues sur le test. logreg = regression logistique '
            '(sur log0(mu) pour le PVAE, standardisee), knn15 = 15 plus proches voisins euclidiens, '
            'knn15_hyp = distance hyperbolique. C est la bonne mesure "encodeur gele" (voir limites : sonde PyTorch).')
    for task in ['type', 'subtype']:
        out.append(f'\n### Tache : {task}\n')
        out.append(md(s[s.task == task][['model', 'classifier', 'n', 'acc', 'acc_std', 'f1', 'f1_std']]))

# 3. fine-tuning
f = f'{T}/finetune_results.csv'
if os.path.exists(f):
    r = pd.read_csv(f)
    g = r.groupby(['task', 'config', 'mode']).agg(n=('acc', 'size'), acc=('acc', 'mean'), acc_std=('acc', 'std'),
                                                    f1=('f1_macro', 'mean'), f1_std=('f1_macro', 'std')).reset_index()
    section('3. Fine-tuning avec / sans pre-entrainement SSL (tcga/finetune_results.csv)',
            'probe = encodeur SSL gele + tete lineaire PyTorch ; finetune = encodeur SSL + tete, tout entraine ; '
            'scratch = meme architecture initialisee au hasard (sans SSL) ; raw = regression logistique sur les '
            '2000 genes. PVAE = modeles float64 sans bornes.')
    for task in ['type', 'subtype']:
        out.append(f'\n### Tache : {task}\n')
        t = g[g.task == task].drop(columns='task').sort_values('acc', ascending=False)
        out.append(md(t))
    ft = r[r['mode'].isin(['finetune', 'scratch'])]
    p = ft.pivot_table(index=['task', 'config', 'seed'], columns='mode', values='acc').reset_index()
    p['finetune - scratch'] = p['finetune'] - p['scratch']
    out.append('\n### Detail par graine (accuracy) : effet du pre-entrainement SSL\n')
    out.append(md(p))

# 4. NLL test
f = f'{T}/test_metrics.csv'
if os.path.exists(f):
    m = pd.read_csv(f)
    a = m.groupby('config').agg(n=('seed', 'size'), recon=('recon', 'mean'), kl=('kl', 'mean'),
                                neg_elbo=('neg_elbo', 'mean'), nll_iwae=('nll_iwae', 'mean'),
                                nll_std=('nll_iwae', 'std'), K=('K_iwae', 'first'),
                                n_test=('n_test', 'first')).reset_index().sort_values('nll_iwae')
    section('4. Metriques generatives sur le vrai test (tcga/test_metrics.csv)',
            'Par echantillon de test (1870 echantillons, patients jamais vus) ; recon = -log p(x|z), '
            'kl = estimation Monte Carlo de KL(q(z|x) || p(z)), nll_iwae = -log p(x) (IWAE, K echantillons). '
            'Plus bas = meilleur. Les configurations PVAE sans le suffixe _nobounds ont ete entrainees avec les bornes.')
    out.append(md(a, 1))

# 5. hierarchie
f = f'{T}/hierarchy_summary.csv'
if os.path.exists(f):
    section('5. Hierarchie dans l espace latent (tcga/hierarchy_summary.csv)',
            'r_sain / r_tum = distance moyenne au centre (geometrie du modele) des tissus sains / tumeurs ; '
            'st = distance moyenne entre echantillons du meme type ET du meme sous-type, ty = meme type mais autre sous-type, '
            'divisees par la distance moyenne entre types differents (= 1) : trois categories disjointes. Hierarchie respectee '
            'si st < ty < 1. st_ancien = ancienne definition (meme etiquette de sous-type, qui melait des paires COAD/STAD '
            'partageant GI.CIN, GI.GS, GI.HM-SNV ou GI.MSI) ; 1111 tumeurs du test.')
    out.append(md(pd.read_csv(f)))

# 6. convergence et decoupage interne
for name, title in [('convergence.csv', '6. Convergence (variation relative de la perte sur les 20 dernieres epochs)'),
                    ('split_check.csv', '7. Decoupage interne 70/30 de pvae au niveau patient')]:
    f = f'{T}/{name}'
    if os.path.exists(f):
        section(title)
        out.append(md(pd.read_csv(f)))

OUT = os.environ.get('RESULTATS_MD', f'{W}/RESULTATS.md')
open(OUT, 'w').write('\n'.join(out) + '\n')
print('Ecrit :', OUT)
