"""Pretraitement de TCGA pour le projet PVAE.
- jointure expression / etiquettes (16 premiers caracteres de caseID = sampleID)
- log(1 + x)
- decoupage PAR PATIENT, stratifie sur cancer_type : 60 % pre-entrainement, 20 % fine-tuning, 20 % test
- selection des N_GENES genes les plus variables, calculee sur le pre-entrainement seulement
- standardisation (z-score) avec les moyennes / ecarts-types du pre-entrainement
Sorties : tcga/X.npy, tcga/meta.csv, tcga/info.json, pvae/data/tcga_pretrain.csv
"""
import json, os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

W = os.environ.get('WORKDIR', os.path.expanduser('~/workdir'))
N_GENES = int(os.environ.get('N_GENES', 2000))

lab = pd.read_parquet(f'{W}/data/label.parquet')
om = pd.read_parquet(f'{W}/data/mRNA_coding.omics.parquet')
genes = [c for c in om.columns if c != 'caseID']
om['sampleID'] = om['caseID'].str[:16]
meta = om[['caseID', 'sampleID']].merge(
    lab.drop_duplicates('sampleID')[['sampleID', 'patient', 'sample_type', 'cancer_type', 'subtype']],
    on='sampleID', how='left')
assert meta['patient'].notna().all(), 'echantillons sans etiquette'
X = np.log1p(om[genes].to_numpy(np.float32))
del om

# decoupage par patient (aucun patient dans deux parties), stratifie sur le type
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
fold = np.empty(len(meta), int)
for k, (_, idx) in enumerate(sgkf.split(X, meta['cancer_type'], groups=meta['patient'])):
    fold[idx] = k
meta['split'] = np.select([fold == 0, fold == 1], ['test', 'finetune'], 'pretrain')
assert meta.groupby('patient')['split'].nunique().max() == 1, 'fuite : patient dans deux parties'
pre = (meta['split'] == 'pretrain').to_numpy()

# genes les plus variables + z-score (statistiques du pre-entrainement uniquement)
keep = np.argsort(X[pre].var(0))[::-1][:N_GENES]
X = X[:, keep]
genes = [genes[i] for i in keep]
mu, sd = X[pre].mean(0), X[pre].std(0) + 1e-6
X = np.clip((X - mu) / sd, -10, 10).astype(np.float32)

types = sorted(meta['cancer_type'].unique())
meta['type_id'] = meta['cancer_type'].map({t: i for i, t in enumerate(types)})
st = meta['subtype'].fillna('')
meta['subtype_valid'] = (meta['sample_type'] == 'Tumour') & (st != '') & ~st.str.endswith('.NA')

os.makedirs(f'{W}/tcga', exist_ok=True)
np.save(f'{W}/tcga/X.npy', X)
meta.to_csv(f'{W}/tcga/meta.csv', index=False)
json.dump({'genes': genes, 'types': types, 'n_genes': N_GENES}, open(f'{W}/tcga/info.json', 'w'))

# CSV pour pvae : pre-entrainement uniquement ; en-tete obligatoire (CSVDataset saute la 1re ligne)
os.makedirs(f'{W}/pvae/data', exist_ok=True)
csv = pd.DataFrame(X[pre], columns=genes)
csv['label'] = meta.loc[pre, 'type_id'].to_numpy()
csv.to_csv(f'{W}/pvae/data/tcga_pretrain.csv', index=False, float_format='%.4f')

print('Echantillons :', len(meta), '| genes gardes :', N_GENES, '| X :', X.shape)
print(pd.crosstab(meta['split'], meta['sample_type'], margins=True).to_string())
print('Patients par partie :', meta.groupby('split')['patient'].nunique().to_dict())
print('Sous-types valides (tumeurs) :', int(meta['subtype_valid'].sum()), '| classes :',
      meta.loc[meta['subtype_valid'], 'subtype'].nunique())
print('Ecrit : tcga/X.npy, tcga/meta.csv, tcga/info.json, pvae/data/tcga_pretrain.csv')
