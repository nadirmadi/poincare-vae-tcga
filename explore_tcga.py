import pandas as pd, numpy as np
l = pd.read_parquet('data/label.parquet')
m = pd.read_parquet('data/mRNA_coding.omics.parquet')
print('cles omics:', m['caseID'].head(3).tolist())
print(l[['sampleID','cases','patient','sample_type','subtype']].head(3).to_string())
for col in ['sampleID', 'cases', 'patient']:
    print('caseID dans labels.'+col, m['caseID'].isin(l[col]).sum(), '/', len(m), '| doublons caseID', m['caseID'].duplicated().sum())
print(l['sample_type'].value_counts(dropna=False).to_string())
print(l['cancer_type'].value_counts().to_string())
print('subtype manquants', l['subtype'].isna().sum())
print(l.groupby('cancer_type')['subtype'].agg(['nunique', lambda s: s.isna().sum()]).T.to_string())
X = m.drop(columns='caseID').to_numpy(dtype=np.float32)
print('min', X.min(), 'max', X.max(), 'mediane', np.median(X), 'NaN', np.isnan(X).sum(), 'zeros', round(float((X == 0).mean()), 3))
