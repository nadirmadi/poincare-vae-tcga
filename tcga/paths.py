"""Chemins du projet et écriture sûre des CSV (utilisé par tous les scripts de tcga/).

Le dossier du projet est le dossier parent de tcga/ : le projet peut être cloné n'importe où
(il n'est plus obligatoire de le placer dans ~/workdir). Variables d'environnement facultatives :
  WORKDIR            dossier du projet (défaut : parent de tcga/)
  PVAE_RESULTS_DIR   dossier où écrire les CSV de résultats (défaut : tcga/) ; reproduce_all.sh
                     l'utilise pour écrire dans un dossier neuf sans toucher aux résultats existants
  PVAE_EXP_TCGA      dossier des runs TCGA de pvae (défaut : pvae/experiments/tcga)
  PVAE_EXP_MNIST     dossier des runs MNIST de pvae (défaut : pvae/experiments/mnist)
  PVAE_FIG_DIR       dossier des figures (défaut : figures/)
Les données d'entrée (X.npy, meta.csv, info.json) sont toujours lues dans tcga/.
"""
import os
import pandas as pd

W = os.path.abspath(os.environ.get('WORKDIR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(W, 'tcga')                                            # données prétraitées (entrées)
R = os.path.abspath(os.environ.get('PVAE_RESULTS_DIR') or D)           # CSV de résultats (sorties)
E = os.path.abspath(os.environ.get('PVAE_EXP_TCGA') or os.path.join(W, 'pvae', 'experiments', 'tcga'))
EM = os.path.abspath(os.environ.get('PVAE_EXP_MNIST') or os.path.join(W, 'pvae', 'experiments', 'mnist'))
FIG = os.path.abspath(os.environ.get('PVAE_FIG_DIR') or os.path.join(W, 'figures'))
os.makedirs(R, exist_ok=True)


def safe_append(df, path, columns=None):
    """Ajoute les lignes de df à un CSV en garantissant un schéma de colonnes fixe.

    - columns : liste ordonnée des colonnes (le schéma) ; par défaut, les colonnes de df.
    - si le fichier existe, son en-tête doit être exactement ce schéma, sinon on refuse d'écrire
      (au lieu d'ajouter des lignes décalées sous un mauvais en-tête, ce qui corrompait le fichier).
    - les colonnes absentes de df sont laissées vides ; une colonne de df hors schéma est une erreur.
    """
    columns = list(columns if columns is not None else df.columns)
    extra = [c for c in df.columns if c not in columns]
    if extra:
        raise ValueError(f'{path} : colonnes hors schéma {extra}')
    if os.path.exists(path) and os.path.getsize(path) > 0:
        head = list(pd.read_csv(path, nrows=0).columns)
        if head != columns:
            raise ValueError(f'{path} : en-tête existant {head} différent du schéma {columns} ; '
                             'aucune ligne écrite (déplacer le fichier ou choisir un autre --out)')
        header = False
    else:
        header = True
    df.reindex(columns=columns).to_csv(path, mode='a', header=header, index=False)
    return path
