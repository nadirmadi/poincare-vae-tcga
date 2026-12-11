"""Exporte les resultats MNIST dans un dossier leger et autonome : results/mnist/
(les dossiers de runs pvae/experiments/ ne sont pas dans le depot GitHub : pvae/.gitignore exclut experiments/*).
Contenu : mnist_results.json (NLL IWAE de notre reproduction, valeurs de l'article, reglages, duree),
          <run>_recon.png   (1re ligne : 8 images originales du test ; 2e ligne : leurs reconstructions),
          <run>_gen_means.png (moyennes p(x|z) pour z tire de l'a priori : images generees)
Usage : python tcga/export_mnist_results.py
"""
import glob, json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import W, EM

OUT = f'{W}/results/mnist'
os.makedirs(OUT, exist_ok=True)
ARTICLE = {'vae_d2_s1': 144.5, 'pvae_c0.7_geo_d2_s1': 143.8}   # Mathieu et al. 2019, tableau MNIST, d = 2
res = {'source': 'pvae/experiments/mnist/*/*/run.log (derniere ligne mlik, IWAE)', 'runs': {}}
for log in sorted(glob.glob(f'{EM}/*/*/run.log')):
    run = os.path.dirname(log); name = os.path.basename(os.path.dirname(run))
    txt = open(log).read()
    ml = re.findall(r'mlik: (-?[\d.]+)', txt)
    a = json.load(open(f'{run}/args.json'))
    res['runs'][name] = dict(nll_iwae_test=abs(float(ml[-1])) if ml else None, nll_article=ARTICLE.get(name),
                             manifold=a['manifold'], c=a.get('c'), dec=a['dec'], latent_dim=a['latent_dim'],
                             epochs=a['epochs'], iwae_samples=a['iwae_samples'], seed=a['seed'],
                             float64=a.get('pvae_f64', '0'), bornes=a.get('pvae_bounds', '-'))
    for src, dst in [('recon_{:03d}.png', 'recon'), ('gen_means_{:03d}.png', 'gen_means')]:
        f = f"{run}/{src.format(a['epochs'])}"
        if os.path.exists(f):
            shutil.copy(f, f'{OUT}/{name}_{dst}.png')
json.dump(res, open(f'{OUT}/mnist_results.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False)); print('Ecrit :', OUT, sorted(os.listdir(OUT)))
