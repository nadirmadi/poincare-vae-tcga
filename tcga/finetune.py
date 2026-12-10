"""Etape 2 : vrai fine-tuning et comparaison avec / sans pre-entrainement SSL.
Usage : python finetune.py <run> [<run> ...]     (runs pre-entraines VAE ou PVAE)
        python finetune.py --raw                 (reference sans apprentissage de representation)
Pour chaque run et chaque tache (type, sous-type), trois modes avec la MEME tete lineaire et les MEMES reglages :
  probe    : encodeur pre-entraine (SSL) GELE + tete lineaire            (= ce qui avait ete fait avant)
  finetune : encodeur pre-entraine (SSL) + tete, tout est entraine        (vrai fine-tuning)
  scratch  : meme architecture, encodeur initialise au hasard (SANS SSL) + tete, tout est entraine
Entree de la tete : log0(mu) (espace tangent a l'origine ; identite pour le VAE euclidien).
Donnees : la partie 'finetune' est coupee par PATIENT en 85 % entrainement / 15 % validation (early stopping
sur le F1 macro de validation). La partie 'test' n'est utilisee qu'une fois, a la fin.
--raw : regression logistique sur les 2000 genes (entrainee sur toute la partie 'finetune').
Reglages fixes a priori (aucun reglage sur le test) : Adam, lr 1e-3, weight decay 1e-5, lots de 64,
200 epochs maximum, patience 20.
Resultats ajoutes a tcga/finetune_results.csv
"""
import copy, os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

W = os.path.expanduser('~/workdir')
sys.path[:0] = [f'{W}/pvae', f'{W}/pvae/pvae']
LR, WD, BS, MAX_EP, PAT = 1e-3, 1e-5, 64, 200, 20
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
X = np.load(f'{W}/tcga/X.npy')
meta = pd.read_csv(f'{W}/tcga/meta.csv', keep_default_na=False)
split = meta['split'].to_numpy()
tumour = (meta['sample_type'] == 'Tumour').to_numpy()
st_ok = meta['subtype_valid'].astype(str).eq('True').to_numpy()
patients = meta['patient'].to_numpy()


def tasks():
    ft, te = split == 'finetune', split == 'test'
    yield 'type', ft & tumour, te & tumour, meta['cancer_type'].to_numpy()
    y = meta['subtype'].to_numpy()
    tr, ts = ft & st_ok, te & st_ok
    counts = pd.Series(y[tr]).value_counts()
    seen = set(counts[counts >= 3].index)            # meme filtre que evaluate.py
    keep = np.array([v in seen for v in y])
    yield 'subtype', tr & keep, ts & keep, y


def inner_split(idx):
    """Validation = 15 % des PATIENTS de la partie fine-tuning."""
    g = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=0)
    a, b = next(g.split(idx, groups=patients[idx]))
    return idx[a], idx[b]


def build(a, seed, run=None):
    import models
    os.environ['PVAE_BOUNDS'] = getattr(a, 'pvae_bounds', '1')
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(seed)                          # initialisation aleatoire reproductible (mode scratch)
    model = getattr(models, f'VAE_{a.model}')(a)
    if run is not None:
        model.load_state_dict(torch.load(f'{run}/model.rar', weights_only=False, map_location='cpu'))
    return model.enc.to(dev), model.enc.manifold


def train_eval(enc, manifold, mode, tr_all, ts, y, seed):
    tr, va = inner_split(np.flatnonzero(tr_all))
    ts = np.flatnonzero(ts)
    classes = sorted(set(y[np.flatnonzero(tr_all)]))
    cmap = {c: i for i, c in enumerate(classes)}
    ylab = np.array([cmap.get(v, -1) for v in y])
    Xd = torch.from_numpy(X).float().to(dev)
    Yd = torch.from_numpy(ylab).long().to(dev)
    for n, p in enc.named_parameters():          # la courbure c (dans enc.manifold) reste fixe
        p.requires_grad = mode != 'probe' and 'manifold' not in n
    torch.manual_seed(seed)
    head = nn.Linear(manifold.coord_dim, len(classes)).to(dev)
    params = list(head.parameters()) + [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=LR, weight_decay=WD)

    def logits(idx):
        mu = enc(Xd[idx])[0]
        return head(manifold.logmap0(mu))

    g = torch.Generator().manual_seed(seed)
    best_f1, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(MAX_EP):
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for b in range(0, len(perm), BS):
            idx = perm[b:b + BS]
            loss = F.cross_entropy(logits(idx), Yd[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pv = logits(va).argmax(1).cpu().numpy()
        f1v = f1_score(ylab[va], pv, average='macro')
        if f1v > best_f1:
            best_f1, best_ep, bad = f1v, ep + 1, 0
            best_state = (copy.deepcopy(head.state_dict()), copy.deepcopy(enc.state_dict()))
        else:
            bad += 1
            if bad >= PAT:
                break
    head.load_state_dict(best_state[0]); enc.load_state_dict(best_state[1])
    with torch.no_grad():
        pt = logits(ts).argmax(1).cpu().numpy()
    return dict(acc=accuracy_score(ylab[ts], pt), f1_macro=f1_score(ylab[ts], pt, average='macro'),
                best_epoch=best_ep, val_f1=best_f1, n_train=len(tr), n_val=len(va), n_test=len(ts))


rows = []
if sys.argv[1:] == ['--raw']:
    for task, tr, ts, y in tasks():
        clf = LogisticRegression(max_iter=3000).fit(X[tr], y[tr])
        p = clf.predict(X[ts])
        rows.append(dict(config='RAW_2000genes_logreg', seed=0, mode='raw', task=task,
                         acc=accuracy_score(y[ts], p), f1_macro=f1_score(y[ts], p, average='macro'),
                         n_train=int(tr.sum()), n_test=int(ts.sum())))
        print(rows[-1], flush=True)
else:
    for run in sys.argv[1:]:
        run = run.rstrip('/')
        a = torch.load(f'{run}/args.rar', weights_only=False)
        hyp = a.manifold == 'PoincareBall'
        cfg = ('PVAE' if hyp else 'VAE') + f'_d{a.latent_dim}' + (f'_c{a.c}' if hyp else '') + \
              ('_Geo' if a.dec == 'Geo' else '') + \
              ('_nobounds' if hyp and getattr(a, 'pvae_bounds', '1') == '0' else '')
        for task, tr, ts, y in tasks():
            for mode in ['probe', 'finetune', 'scratch']:
                enc, man = build(a, a.seed, None if mode == 'scratch' else run)
                r = train_eval(enc, man, mode, tr, ts, y, a.seed)
                r.update(config=cfg, seed=a.seed, mode=mode, task=task, run=os.path.basename(run))
                rows.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

out = f'{W}/tcga/finetune_results.csv'
pd.DataFrame(rows).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
