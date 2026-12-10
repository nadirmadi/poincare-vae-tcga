"""Patch v2 (10 dec) : options PVAE_BOUNDS, enregistrement des options dans args, sauvegarde du decoupage interne."""
import os
W = os.path.expanduser('~/workdir')


def edit(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        assert s.count(old) >= 1, (path, old[:60])
        s = s.replace(old, new)
    open(path, 'w').write(s)
    print('modifie :', path)


B = "os.environ.get('PVAE_BOUNDS', '1') == '1'"
edit(f'{W}/pvae/pvae/models/architectures.py', [
    ("if type(self.manifold).__name__ == 'PoincareBall': mu = mu",
     f"if type(self.manifold).__name__ == 'PoincareBall' and {B}: mu = mu"),
    ("clamp(max=1.0 if type(self.manifold).__name__ == 'PoincareBall' else 1e9)",
     f"clamp(max=1.0 if (type(self.manifold).__name__ == 'PoincareBall' and {B}) else 1e9)"),
    ("import torch\n", "import os\nimport torch\n"),
])
edit(f'{W}/pvae/pvae/main.py', [
    ("torch.set_default_dtype(torch.float64)\n",
     "torch.set_default_dtype(torch.float64)\n"
     "# [projet TCGA] options enregistrees avec le run (relues par les scripts d'evaluation)\n"
     "args.pvae_f64 = os.environ.get('PVAE_F64', '0'); args.pvae_bounds = os.environ.get('PVAE_BOUNDS', '1')\n"),
])
edit(f'{W}/pvae/pvae/models/tabular.py', [
    ("        dataset = CSVDataset(*args)\n        n_train, n_test = _validate_shuffle_split(len(dataset), test_size=None, train_size=0.7)\n"
     "        train_dataset, test_dataset = torch.utils.data.random_split(dataset, [n_train, n_test])\n",
     "        dataset = CSVDataset(*args)\n        n_train, n_test = _validate_shuffle_split(len(dataset), test_size=None, train_size=0.7)\n"
     "        train_dataset, test_dataset = torch.utils.data.random_split(dataset, [n_train, n_test])\n"
     "        # [projet TCGA] sauvegarde optionnelle du decoupage interne (verification par patient)\n"
     "        if os.environ.get('PVAE_SAVE_SPLIT'):\n"
     "            import numpy as _np; _np.save(os.environ['PVAE_SAVE_SPLIT'], _np.array(train_dataset.indices))\n"),
])
s = open(f'{W}/pvae/pvae/models/tabular.py').read()
if not s.startswith('import os'):
    open(f'{W}/pvae/pvae/models/tabular.py', 'w').write('import os\n' + s)
edit(f'{W}/tcga/evaluate.py', [
    ("    args = torch.load(f'{run}/args.rar', weights_only=False)\n",
     "    args = torch.load(f'{run}/args.rar', weights_only=False)\n"
     "    os.environ['PVAE_BOUNDS'] = getattr(args, 'pvae_bounds', '1')  # memes bornes qu'a l'entrainement\n"),
    ("+ ('_Geo' if a.dec == 'Geo' else '')",
     "+ ('_Geo' if a.dec == 'Geo' else '') + ('_nobounds' if hyp and getattr(a, 'pvae_bounds', '1') == '0' else '')"),
])
edit(f'{W}/tcga/hierarchy.py', [
    ("+ (' Geo' if a['dec'] == 'Geo' else ''), seed=",
     "+ (' Geo' if a['dec'] == 'Geo' else '') + (' nobounds' if c and a.get('pvae_bounds', '1') == '0' else ''), seed="),
])
print('patch v2 OK')
