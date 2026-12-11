"""Etape 2 : vrai fine-tuning et comparaison avec / sans pre-entrainement SSL.
Usage : python tcga/finetune.py [options] <run> [<run> ...]   (runs pre-entraines VAE ou PVAE)
        python tcga/finetune.py --raw [--out FICHIER]        (reference sans apprentissage de representation)
Options :
  --out FICHIER      CSV ou ajouter les resultats (defaut : <PVAE_RESULTS_DIR ou tcga>/finetune_results.csv)
  --save-dir DOSSIER sauvegarde, pour chaque entrainement, le meilleur encodeur + la tete (fichier .pt)
  --tasks type,subtype   --modes probe,finetune,scratch   (sous-ensembles ; defaut : tout)
Pour chaque run et chaque tache (type, sous-type), trois modes avec la MEME tete lineaire et les MEMES reglages :
  probe    : encodeur pre-entraine (SSL) GELE + tete lineaire
  finetune : encodeur pre-entraine (SSL) + tete, l'encodeur est entraine (sauf la courbure c, fixe)
  scratch  : meme architecture, encodeur initialise au hasard (SANS SSL) + tete, tout est entraine
Entree de la tete : log0(mu) (espace tangent a l'origine ; identite pour le VAE euclidien). La tete ne lit que mu :
la branche sigma de l'encodeur (fc22) ne recoit donc aucun gradient et n'est pas modifiee par le fine-tuning.
Donnees : la partie 'finetune' est coupee par PATIENT en 85 % entrainement / 15 % validation (early stopping
sur le F1 macro de validation). La partie 'test' sert a l'evaluation finale.
--raw : regression logistique sur les 2000 genes PRETRAITES (log(1+x), 2000 genes les plus variables, z-score ;
sans reduction latente), entrainee sur TOUTE la partie 'finetune' (pas de validation : elle voit donc environ 15 %
d'exemples etiquetes de plus que les reseaux).
Reglages fixes a priori : Adam, lr 1e-3, weight decay 1e-5, lots de 64, 200 epochs maximum, patience 20.

Precision : les VAE TCGA ont ete pre-entraines en float64 ; ici l'encodeur est recree en float32 et les poids
float64 sont convertis en float32 au chargement. Ce choix est acceptable pour la classification supervisee :
(1) l'instabilite float32 observee pendant le pre-entrainement venait de log q(z|x) (densite recalculee via
l'application logarithme pres du bord de la boule), terme qui n'intervient pas ici : la perte est une entropie
croisee sur log0(mu) ; (2) en float32, geoopt projette mu a l'interieur du rayon (1 - 4e-3)/sqrt(c), soit
d_c(0, mu) <= 6,2 : cela ne touche que les rares mu tres pres du bord (99 % des mu des modeles finaux sont a
d < 5) ; (3) les 108 fine-tunings et la reference ont ete faits dans ce meme reglage, la comparaison reste
equitable. tcga/precision_check.py mesure l'effet float32 / float64 sur les representations gelees.

Schema du CSV (fixe, identique pour --raw et les autres modes) : voir COLUMNS ci-dessous.
"""
import argparse, copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, D, R, safe_append
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

sys.path[:0] = [f'{W}/pvae', f'{W}/pvae/pvae']
COLUMNS = ['config', 'seed', 'mode', 'task', 'acc', 'f1_macro', 'n_train', 'n_test',
           'best_epoch', 'val_f1', 'n_val', 'run']
LR, WD, BS, PAT = 1e-3, 1e-5, 64, 20
MAX_EP = int(os.environ.get('FT_MAX_EP', 200))      # 200 pour les resultats ; reduit seulement pour les tests rapides
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
X = np.load(f'{D}/X.npy')
meta = pd.read_csv(f'{D}/meta.csv', keep_default_na=False)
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
    seen = set(counts[counts >= 3].index)            # meme filtre que evaluate.py : classes vues >= 3 fois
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
    torch.set_default_dtype(torch.float32)           # choix explicite, voir la docstring
    torch.manual_seed(seed)                          # initialisation aleatoire reproductible (mode scratch)
    model = getattr(models, f'VAE_{a.model}')(a)
    if run is not None:
        model.load_state_dict(torch.load(f'{run}/model.rar', weights_only=False, map_location='cpu'))
    return model.enc.to(dev), model.enc.manifold


def train_eval(enc, manifold, mode, tr_all, ts, y, seed, return_model=False):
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
    res = dict(acc=accuracy_score(ylab[ts], pt), f1_macro=f1_score(ylab[ts], pt, average='macro'),
               best_epoch=best_ep, val_f1=best_f1, n_train=len(tr), n_val=len(va), n_test=len(ts))
    if return_model:
        return res, head, classes
    return res


def config_name(a):
    hyp = a.manifold == 'PoincareBall'
    return ('PVAE' if hyp else 'VAE') + f'_d{a.latent_dim}' + (f'_c{a.c}' if hyp else '') + \
           ('_Geo' if a.dec == 'Geo' else '') + \
           ('_nobounds' if hyp and getattr(a, 'pvae_bounds', '1') == '0' else '')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('runs', nargs='*')
    p.add_argument('--raw', action='store_true')
    p.add_argument('--out', default=f'{R}/finetune_results.csv')
    p.add_argument('--save-dir', default=None)
    p.add_argument('--tasks', default='type,subtype')
    p.add_argument('--modes', default='probe,finetune,scratch')
    o = p.parse_args()
    if o.raw == bool(o.runs):
        p.error('donner soit --raw, soit une liste de runs')
    want_tasks, want_modes = o.tasks.split(','), o.modes.split(',')
    rows = []
    if o.raw:
        for task, tr, ts, y in tasks():
            if task not in want_tasks:
                continue
            clf = LogisticRegression(max_iter=3000).fit(X[tr], y[tr])
            pr = clf.predict(X[ts])
            rows.append(dict(config='RAW_2000genes_logreg', seed=0, mode='raw', task=task,
                             acc=accuracy_score(y[ts], pr), f1_macro=f1_score(y[ts], pr, average='macro'),
                             n_train=int(tr.sum()), n_test=int(ts.sum())))
            print(rows[-1], flush=True)
    else:
        for run in o.runs:
            run = run.rstrip('/')
            a = torch.load(f'{run}/args.rar', weights_only=False)
            cfg = config_name(a)
            for task, tr, ts, y in tasks():
                if task not in want_tasks:
                    continue
                for mode in want_modes:
                    enc, man = build(a, a.seed, None if mode == 'scratch' else run)
                    r, head, classes = train_eval(enc, man, mode, tr, ts, y, a.seed, return_model=True)
                    r.update(config=cfg, seed=a.seed, mode=mode, task=task, run=os.path.basename(run))
                    rows.append(r)
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
                    if o.save_dir:
                        os.makedirs(o.save_dir, exist_ok=True)
                        f = f'{o.save_dir}/{cfg}_s{a.seed}_{task}_{mode}.pt'
                        torch.save(dict(encoder=enc.state_dict(), head=head.state_dict(), classes=classes,
                                        args=vars(a), pretrained_run=os.path.relpath(run, W), task=task,
                                        mode=mode, metrics=r, dtype='float32'), f)
                        print('  sauvegarde :', f, flush=True)
    # schema fixe : les memes 12 colonnes, dans le meme ordre, quel que soit le mode (--raw laisse 4 colonnes vides)
    safe_append(pd.DataFrame(rows), o.out, COLUMNS)
    print('Ecrit :', o.out, f'({len(rows)} lignes)')


if __name__ == '__main__':
    main()
