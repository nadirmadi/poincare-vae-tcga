"""Etape 5b : verification du decoupage interne 70/30 de pvae (validation interne) au niveau PATIENT.
Pour chaque run donne, on rejoue main.py avec les memes arguments, les memes options (float64, bornes) et la meme
graine, mais avec 0 epoch : le generateur aleatoire suit exactement le meme chemin, donc random_split produit
exactement le meme decoupage, sans aucun entrainement. Les indices sont sauvegardes (PVAE_SAVE_SPLIT) puis compares.
Usage : python split_check.py <run> [<run> ...]   -> tcga/split_check.csv
"""
import os, shlex, subprocess, sys
import numpy as np, pandas as pd, torch

W = os.path.expanduser('~/workdir')
PY = f'{W}/venv-gpu/bin/python'
meta = pd.read_csv(f'{W}/tcga/meta.csv', keep_default_na=False)
pre = meta[meta['split'] == 'pretrain'].reset_index(drop=True)   # meme ordre que tcga_pretrain.csv
pat = pre['patient'].to_numpy()

rows = []
for run in sys.argv[1:]:
    run = run.rstrip('/')
    a = torch.load(f'{run}/args.rar', weights_only=False)
    cmd = shlex.split(open(f'{run}/args.txt').read().splitlines()[1])
    i = cmd.index('--epochs'); cmd[i + 1] = '0'
    i = cmd.index('--name'); cmd[i + 1] = 'audit_split'
    out = f'/tmp/split_{os.path.basename(run)}.npy'
    env = dict(os.environ, PVAE_F64=getattr(a, 'pvae_f64', '1'), PVAE_BOUNDS=getattr(a, 'pvae_bounds', '1'),
               PVAE_SAVE_SPLIT=out)
    subprocess.run([PY, 'pvae/main.py'] + cmd, cwd=f'{W}/pvae', env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    tr = np.load(out)
    va = np.setdiff1d(np.arange(len(pre)), tr)
    shared = np.isin(pat[va], pat[tr])
    rows.append(dict(run=os.path.basename(os.path.dirname(run)), seed=a.seed, manifold=a.manifold, dec=a.dec,
                     n_train=len(tr), n_val=len(va), val_patients=len(set(pat[va])),
                     val_samples_patient_in_train=int(shared.sum()), pct=round(100 * shared.mean(), 2),
                     split_hash=hash(tuple(np.sort(tr)[:50]))))
    print(rows[-1], flush=True)

df = pd.DataFrame(rows)
df.to_csv(f'{W}/tcga/split_check.csv', index=False)
print(df.to_string(index=False))
subprocess.run(['rm', '-rf', f'{W}/pvae/experiments/audit_split'])
