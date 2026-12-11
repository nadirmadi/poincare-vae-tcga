"""Pretraitement de TCGA pour le projet PVAE.
- controles des donnees brutes : identifiants dupliques, valeurs NaN, infinies ou negatives (arret si probleme)
- jointure expression / etiquettes (16 premiers caracteres de caseID = sampleID)
- log(1 + x)
- decoupage PAR PATIENT, stratifie sur cancer_type : 60 % pre-entrainement, 20 % fine-tuning, 20 % test
- selection des N_GENES genes les plus variables, calculee sur le pre-entrainement seulement
- standardisation (z-score) avec les moyennes / ecarts-types du pre-entrainement, bornee a [-10, 10]
Sorties (dans $PREP_OUT si defini, sinon dans le projet) :
  tcga/X.npy, tcga/meta.csv, tcga/info.json, tcga/standardization.npz, pvae/data/tcga_pretrain.csv
standardization.npz contient tout ce qu'il faut pour pretraiter un NOUVEL echantillon de la meme facon :
  genes (ordre des colonnes), mean, std (de log(1+x) sur le pre-entrainement, std deja augmente de 1e-6), clip.
  x_nouveau = clip((log1p(expression[genes]) - mean) / std, -10, 10)
PREP_OUT sert a verifier la reproductibilite sans toucher aux fichiers existants (reproduce_all.sh compare
X.npy et meta.csv regeneres aux fichiers du projet).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

N_GENES = int(os.environ.get('N_GENES', 2000))
OUT = os.path.abspath(os.environ.get('PREP_OUT') or W)
CLIP = 10.0

lab = pd.read_parquet(f'{W}/data/label.parquet')
om = pd.read_parquet(f'{W}/data/mRNA_coding.omics.parquet')
genes = [c for c in om.columns if c != 'caseID']

# ---- controles des donnees brutes (le pretraitement s'arrete si l'un d'eux echoue)
problems = []
if om['caseID'].duplicated().any():
    problems.append(f"{int(om['caseID'].duplicated().sum())} caseID dupliques dans l'expression")
if len(set(genes)) != len(genes):
    problems.append('noms de genes dupliques')
om['sampleID'] = om['caseID'].str[:16]
if om['sampleID'].duplicated().any():
    problems.append(f"{int(om['sampleID'].duplicated().sum())} sampleID dupliques dans l'expression")
raw = om[genes].to_numpy(np.float32)                 # meme conversion que pour X ci-dessous
n_nan, n_inf, n_neg = int(np.isnan(raw).sum()), int(np.isinf(raw).sum()), int((raw < 0).sum())
if n_nan or n_inf or n_neg:
    problems.append(f'valeurs NaN={n_nan}, infinies={n_inf}, negatives={n_neg}')
# etiquettes : un meme sampleID peut apparaitre plusieurs fois ; on verifie que ses etiquettes sont identiques
cols = ['sampleID', 'patient', 'sample_type', 'cancer_type', 'subtype']
dup_lab = int(lab['sampleID'].duplicated().sum())
conflicts = int((lab[cols].astype(str).drop_duplicates().groupby('sampleID').size() > 1).sum())
if conflicts:
    problems.append(f'{conflicts} sampleID avec des etiquettes contradictoires')
print(f'Controles : expression {raw.shape[0]} x {raw.shape[1]}, min {raw.min():g}, max {raw.max():g}, '
      f'zeros {np.mean(raw == 0):.1%} ; NaN {n_nan}, inf {n_inf}, negatives {n_neg} ; '
      f'etiquettes : {len(lab)} lignes, {dup_lab} sampleID repetes (etiquettes identiques), {conflicts} conflits')
if problems:
    sys.exit('ARRET, donnees non conformes : ' + ' ; '.join(problems))

meta = om[['caseID', 'sampleID']].merge(lab.drop_duplicates('sampleID')[cols], on='sampleID', how='left')
assert meta['patient'].notna().all(), 'echantillons sans etiquette'
assert len(meta) == len(om), 'la jointure a change le nombre d\'echantillons'
X = np.log1p(raw)
del om, raw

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
X = np.clip((X - mu) / sd, -CLIP, CLIP).astype(np.float32)
assert np.isfinite(X).all()

types = sorted(meta['cancer_type'].unique())
meta['type_id'] = meta['cancer_type'].map({t: i for i, t in enumerate(types)})
st = meta['subtype'].fillna('')
meta['subtype_valid'] = (meta['sample_type'] == 'Tumour') & (st != '') & ~st.str.endswith('.NA')

os.makedirs(f'{OUT}/tcga', exist_ok=True)
np.save(f'{OUT}/tcga/X.npy', X)
meta.to_csv(f'{OUT}/tcga/meta.csv', index=False)
json.dump({'genes': genes, 'types': types, 'n_genes': N_GENES}, open(f'{OUT}/tcga/info.json', 'w'))
np.savez(f'{OUT}/tcga/standardization.npz', genes=np.array(genes), mean=mu, std=sd, clip=CLIP,
         note="x = clip((log1p(expression) - mean) / std, -clip, clip) ; stats de la partie pretrain")

# CSV pour pvae : pre-entrainement uniquement ; en-tete obligatoire (CSVDataset saute la 1re ligne)
os.makedirs(f'{OUT}/pvae/data', exist_ok=True)
csv = pd.DataFrame(X[pre], columns=genes)
csv['label'] = meta.loc[pre, 'type_id'].to_numpy()
csv.to_csv(f'{OUT}/pvae/data/tcga_pretrain.csv', index=False, float_format='%.4f')

print('Echantillons :', len(meta), '| genes gardes :', N_GENES, '| X :', X.shape)
print(pd.crosstab(meta['split'], meta['sample_type'], margins=True).to_string())
print('Patients par partie :', meta.groupby('split')['patient'].nunique().to_dict())
print('Sous-types valides (tumeurs) :', int(meta['subtype_valid'].sum()), '| classes :',
      meta.loc[meta['subtype_valid'], 'subtype'].nunique())
print(f'Ecrit dans {OUT} : tcga/X.npy, tcga/meta.csv, tcga/info.json, tcga/standardization.npz, '
      'pvae/data/tcga_pretrain.csv')
