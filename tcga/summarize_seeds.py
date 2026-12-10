"""Moyenne +/- ecart-type sur les graines (tcga/results.csv) -> tcga/summary_seeds.csv"""
import os, pandas as pd
W = os.path.expanduser('~/workdir')
df = pd.read_csv(f'{W}/tcga/results.csv')
df = df.drop_duplicates(['model', 'task', 'classifier', 'seed'], keep='last')
g = df.groupby(['model', 'task', 'classifier'])
s = g.agg(n=('acc', 'size'), acc=('acc', 'mean'), acc_std=('acc', 'std'),
          f1=('f1_macro', 'mean'), f1_std=('f1_macro', 'std'), nll=('mlik', 'mean')).reset_index()
s['acc +/- std'] = s['acc'].map('{:.3f}'.format) + ' +/- ' + s['acc_std'].fillna(0).map('{:.3f}'.format)
s['F1 +/- std'] = s['f1'].map('{:.3f}'.format) + ' +/- ' + s['f1_std'].fillna(0).map('{:.3f}'.format)
pd.set_option('display.width', 250)
for task in ['type', 'subtype']:
    print(f'\n=== tache : {task}')
    print(s[s.task == task][['model', 'classifier', 'n', 'acc +/- std', 'F1 +/- std', 'nll']]
          .round(1).to_string(index=False))
s.to_csv(f'{W}/tcga/summary_seeds.csv', index=False)
