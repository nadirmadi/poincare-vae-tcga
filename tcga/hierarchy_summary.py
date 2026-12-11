"""Moyenne (et ecart-type) des mesures de hierarchie par modele : tcga/hierarchy.csv -> tcga/hierarchy_summary.csv
st = meme type et meme sous-type, ty = meme type et sous-type different (categories disjointes, inter-types = 1)."""
import os, pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, D, R, E, EM, FIG, safe_append
pd.set_option('display.width', 250)
h = pd.read_csv(f'{R}/hierarchy.csv')
a = h.groupby('model').agg(n=('seed', 'size'), r_sain=('rayon_sain', 'mean'), r_tum=('rayon_tumeur', 'mean'),
                           st=('meme_type_meme_soustype', 'mean'), st_sd=('meme_type_meme_soustype', 'std'),
                           ty=('meme_type_autre_soustype', 'mean'), ty_sd=('meme_type_autre_soustype', 'std'),
                           st_ancien=('ancien_meme_soustype', 'mean')).round(3)
print(a.to_string())
a.to_csv(f'{R}/hierarchy_summary.csv')
