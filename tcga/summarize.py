"""Tableau recapitulatif de tcga/results.csv (accuracy / F1 macro sur le test)."""
import os, pandas as pd
W = os.path.expanduser('~/workdir')
df = pd.read_csv(f'{W}/tcga/results.csv').drop_duplicates(['model', 'task', 'classifier'], keep='last')
df['score'] = df['acc'].map('{:.3f}'.format) + ' / ' + df['f1_macro'].map('{:.3f}'.format)
t = df.pivot_table(index='model', columns=['task', 'classifier'], values='score', aggfunc='first')
t.columns = [a + '_' + b for a, b in t.columns]
nll = df.groupby('model')['mlik'].first().round(1).rename('NLL test')
out = t.join(nll).sort_index()
pd.set_option('display.width', 250)
print(out.to_string())
out.to_csv(f'{W}/tcga/summary.csv')
