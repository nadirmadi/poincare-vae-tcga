"""Verification finale (10 dec). Aucun pre-entrainement relance ; seulement 2 fine-tunings de controle (point 1).
Points : 1 poids probe/finetune | 2 init scratch | 3 unicite des 108 runs | 4 tableau complet | 5 IWAE / n_test
         6 role de la validation interne pvae | 7 sonde torch vs logreg sklearn | 8 runs utilises par figures/hierarchie
"""
import copy, glob, json, os, re, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, D, R, E, EM, FIG, safe_append
pd.set_option('display.width', 250)
src = open(f'{W}/tcga/finetune.py').read().split("\nif __name__ == '__main__':")[0]
exec(src)                                   # charge X, meta, tasks(), inner_split(), build(), train_eval() sans rien lancer


def same(sd1, sd2):
    return all(torch.equal(sd1[k].cpu(), sd2[k].cpu()) for k in sd1)


def run_dir(name):
    return sorted(glob.glob(f'{E}/{name}/*/'))[-1].rstrip('/')


print('== 1. Les poids changent-ils ? (VAE d2 graine 1, tache type)')
run = run_dir('vae_d2_s1'); a = torch.load(f'{run}/args.rar', weights_only=False)
task, tr, ts, y = next(tasks())
for mode in ['probe', 'finetune']:
    enc, man = build(a, a.seed, run)
    before = copy.deepcopy(enc.state_dict())
    pre = torch.load(f'{run}/model.rar', weights_only=False, map_location='cpu')
    pre_enc = {k[4:]: v for k, v in pre.items() if k.startswith('enc.')}
    print(f'  {mode}: poids charges = poids pre-entraines :', same(before, {k: pre_enc[k].float() for k in before}))
    r = train_eval(enc, man, mode, tr, ts, y, a.seed)
    after = enc.state_dict()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    print(f'  {mode}: tenseurs modifies apres entrainement : {len(changed)} / {len(before)}', changed[:4],
          '| acc', round(r['acc'], 4))

print('\n== 2. Mode scratch : initialisation aleatoire ?')
e1, _ = build(a, a.seed, None); e2, _ = build(a, a.seed, None); e3, _ = build(a, a.seed + 100, None)
print('  scratch == pre-entraine :', same(e1.state_dict(), {k: pre_enc[k].float() for k in e1.state_dict()}))
print('  scratch graine 1 == scratch graine 1 (reproductible) :', same(e1.state_dict(), e2.state_dict()))
print('  scratch graine 1 == scratch graine 101 :', same(e1.state_dict(), e3.state_dict()))

print('\n== 3. Les 108 fine-tunings')
f = pd.read_csv(f'{R}/finetune_results.csv')
ft = f[f['mode'] != 'raw']
print('  lignes :', len(ft), '| combinaisons uniques (config, graine, mode, tache) :',
      len(ft.drop_duplicates(['config', 'seed', 'mode', 'task'])))
print('  graines par config :', ft.groupby('config')['seed'].apply(lambda s: sorted(set(s))).to_dict())
dup = ft.duplicated(['acc', 'f1_macro', 'val_f1', 'best_epoch'], keep=False)
print('  lignes avec metriques strictement identiques a une autre :', int(dup.sum()))
ok = True
for _, r in ft.iterrows():
    d = glob.glob(f"{E}/*/{r['run']}")
    aa = json.load(open(d[0] + '/args.json')) if d else None
    if not aa or aa['seed'] != r['seed']:
        ok = False
print('  chaque ligne pointe vers un run existant de la meme graine :', ok)

print('\n== 4. Tableau complet (moyenne +/- ecart-type sur 3 graines)')
g = f.groupby(['task', 'config', 'mode'])
t = g.agg(n=('acc', 'size'), acc=('acc', 'mean'), acc_sd=('acc', 'std'), f1=('f1_macro', 'mean'),
          f1_sd=('f1_macro', 'std')).round(3)
print(t.to_string()); t.to_csv(f'{R}/finetune_summary.csv')
print('  valeurs par graine, PVAE d2 type (finetune / scratch) :')
print(ft[(ft.config.str.startswith('PVAE_d2')) & (ft.task == 'type') & (ft['mode'] != 'probe')]
      .pivot_table(index='seed', columns='mode', values='acc').round(3).to_string())
print('  valeurs par graine, VAE d2 type :')
print(ft[(ft.config == 'VAE_d2') & (ft.task == 'type') & (ft['mode'] != 'probe')]
      .pivot_table(index='seed', columns='mode', values='acc').round(3).to_string())

print('\n== 5. NLL sur le vrai test')
m = pd.read_csv(f'{R}/test_metrics.csv')
print('  modeles :', len(m), '| K_iwae :', sorted(m.K_iwae.unique()), '| n_elbo :', sorted(m.n_elbo.unique()),
      '| n_test :', sorted(m.n_test.unique()), '| test dans meta :', int((meta.split == 'test').sum()))

print('\n== 6. Role de la validation interne dans main.py (lignes pertinentes)')
for i, line in enumerate(open(f'{W}/pvae/pvae/main.py').read().splitlines(), 1):
    if re.search(r'save_model|save_vars|def test|test\(epoch|best|early', line):
        print(f'  {i}: {line.strip()}')

print('\n== 7. Sonde lineaire torch vs regression logistique sklearn (meme encodeur, tache type)')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
rows = []
for name in ['vae_d2_s1', 'pvae_d2_c1_nb_s1', 'vae_d10_s1', 'pvae_d10_c1_nb_s1']:
    if not glob.glob(f'{E}/{name}/*/'):
        continue                            # run absent (reproduction rapide QUICK=1)
    run = run_dir(name); a = torch.load(f'{run}/args.rar', weights_only=False)
    enc, man = build(a, a.seed, run)
    with torch.no_grad():
        Z = man.logmap0(enc(torch.from_numpy(X).float().to(dev))[0]).cpu().numpy()
    task, trm, tsm, y = next(tasks())
    tr85, va = inner_split(np.flatnonzero(trm)); tsi = np.flatnonzero(tsm); tr100 = np.flatnonzero(trm)
    res = dict(run=name)
    for lab, idx, std in [('sk_100%_standardise', tr100, True), ('sk_85%_standardise', tr85, True),
                          ('sk_85%_brut', tr85, False)]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)) if std else LogisticRegression(max_iter=5000)
        res[lab] = round(accuracy_score(y[tsi], clf.fit(Z[idx], y[idx]).predict(Z[tsi])), 3)
    p = ft[(ft['run'] == os.path.basename(run)) & (ft['mode'] == 'probe') & (ft.task == 'type')]
    res['torch_probe_85%_brut'] = round(float(p.acc.iloc[0]), 3) if len(p) else np.nan
    res['norme_moy_features'] = round(float(np.linalg.norm(Z, axis=1).mean()), 2)
    rows.append(res)
print(pd.DataFrame(rows).to_string(index=False))

print('\n== 8. Runs utilises par les figures et la hierarchie')
print('  figures :', sorted(os.listdir(f'{FIG}')))
h = pd.read_csv(f'{R}/hierarchy.csv')
print('  configurations dans hierarchy.csv :', sorted(h.model.unique()))
