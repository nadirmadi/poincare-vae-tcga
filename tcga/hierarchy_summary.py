"""Moyenne (et ecart-type) des mesures de hierarchie par modele : tcga/hierarchy.csv -> tcga/hierarchy_summary.csv"""
import os, pandas as pd
W = os.path.expanduser('~/workdir')
pd.set_option('display.width', 250)
h = pd.read_csv(f'{W}/tcga/hierarchy.csv')
a = h.groupby('model').agg(n=('seed', 'size'), r_sain=('rayon_sain', 'mean'), r_tum=('rayon_tumeur', 'mean'),
                           st=('meme_soustype', 'mean'), st_sd=('meme_soustype', 'std'),
                           ty=('meme_type_autre_soustype', 'mean'), ty_sd=('meme_type_autre_soustype', 'std')).round(3)
print(a.to_string())
a.to_csv(f'{W}/tcga/hierarchy_summary.csv')
