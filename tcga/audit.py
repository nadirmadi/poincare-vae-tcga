"""Audit du projet (aucun entrainement) : tailles des ensembles, metriques d'entrainement,
saturation des bornes de l'encodeur PVAE."""
import glob, json, os, re, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, D, R, E, EM, FIG, safe_append
meta = pd.read_csv(f'{D}/meta.csv', keep_default_na=False)

print('== 1. Tailles des ensembles')
t = meta.groupby('split').agg(echantillons=('sampleID', 'size'), patients=('patient', 'nunique'),
                              tumeurs=('sample_type', lambda s: (s == 'Tumour').sum()),
                              sains=('sample_type', lambda s: (s == 'Normal').sum()),
                              soustype_valide=('subtype_valid', lambda s: (s.astype(str) == 'True').sum()))
print(t.to_string())
print('patients partages entre ensembles :', int((meta.groupby('patient')['split'].nunique() > 1).sum()))
ft = meta[(meta.split == 'finetune') & (meta.subtype_valid.astype(str) == 'True')]['subtype'].value_counts()
kept = set(ft[ft >= 3].index)
te = meta[(meta.split == 'test') & (meta.subtype_valid.astype(str) == 'True')]
print('sous-types : classes gardees', len(kept), '| test evalue', int(te.subtype.isin(kept).sum()), '/', len(te))
print('types (tumeurs) :', meta[meta.sample_type == 'Tumour'].cancer_type.nunique())

print('\n== 2. Metriques d\'entrainement (derniere epoch) et validation interne pvae')
rows = []
for f in glob.glob(f'{E}/*/*/run.log'):
    run = os.path.dirname(f); a = json.load(open(f'{run}/args.json'))
    txt = open(f).read()
    ep = re.findall(r'Epoch: (\d+) Loss: (-?[\d.]+) Recon: (-?[\d.]+) KL: (-?[\d.]+)', txt)
    tl = re.findall(r'Test loss: (-?[\d.]+) mlik: (-?[\d.]+)', txt)
    if not ep or not tl: continue
    cfg = ('PVAE' if a['manifold'] == 'PoincareBall' else 'VAE') + f"_d{a['latent_dim']}" + \
          (f"_c{a['c']}" if a['manifold'] == 'PoincareBall' else '') + ('_Geo' if a['dec'] == 'Geo' else '')
    rows.append(dict(config=cfg, seed=a['seed'], epochs=int(ep[-1][0]), train_loss=float(ep[-1][1]),
                     train_recon=float(ep[-1][2]), train_kl=float(ep[-1][3]),
                     val_loss=float(tl[-1][0]), val_nll_iwae=float(tl[-1][1])))
m = pd.DataFrame(rows)
m.to_csv(f'{R}/training_metrics.csv', index=False)
agg = m.groupby('config').agg(n=('seed', 'size'), **{k: (k, 'mean') for k in
      ['train_recon', 'train_kl', 'train_loss', 'val_loss', 'val_nll_iwae']},
      val_nll_std=('val_nll_iwae', 'std')).round(2)
print(agg.to_string())

print('\n== 3. Saturation des bornes de l\'encodeur (PVAE, tous les echantillons)')
import torch
sys.path[:0] = [f'{W}/pvae', f'{W}/pvae/pvae']
import models
X = torch.from_numpy(np.load(f'{D}/X.npy'))
for run in sorted(glob.glob(f'{E}/pvae_*/*/')):
    a = torch.load(f'{run}/args.rar', weights_only=False)
    model = getattr(models, f'VAE_{a.model}')(a)
    model.load_state_dict(torch.load(f'{run}/model.rar', weights_only=False, map_location='cpu'))
    model.eval()
    with torch.no_grad():
        e = model.enc.enc(X)
        u = model.enc.fc21(e)
        s = torch.nn.functional.softplus(model.enc.fc22(e))
    print(os.path.basename(os.path.dirname(run.rstrip('/'))),
          f"| mu au plafond (|u|>=3) : {(u.norm(dim=-1) >= 3).float().mean():.1%}",
          f"| sigma au plafond (>=1) : {(s >= 1).float().mean():.1%}",
          f"| sigma median : {s.median():.3f}")
