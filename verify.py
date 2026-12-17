"""Check published quantities independently of the plotting functions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from calibration import fit_scales
from draws import posterior_at

base = Path('data/modeling')
fit = base/'hierarchical_all_movies/exp_power_ar1_fixed_c1/refined'
def read(path):
    return json.loads(Path(path).read_text())

def check_assets(strict):
    files = read('results/published.json')
    assert len(files)==228
    for name,sha in files.items():
        path = Path(name)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            if strict or path.suffix!='.png':
                raise ValueError('Changed asset: '+name)
            print('Inspect platform-dependent PNG difference:',name)
    catalog = read(base/'movie_explorer/catalog.json')['movies']
    assert len(catalog)==len({m['title'] for m in catalog})==206
    obs = []
    for movie in catalog:
        record = read(base/'movie_explorer'/movie['file'])
        assert record['title']==movie['title']
        obs.extend(record['observed'])
    assert len(obs)==42710 and obs.count(None)==37
    edges = read('data/sources/edges.json')
    scales,_ = fit_scales(edges, root=1)
    jobs = read('data/sources/trends.json')
    assert len(jobs)==485 and len(scales)==448
    for job in jobs:
        if job['kind']!='decay_validation':
            np.testing.assert_allclose(scales[job['id']],job['scale'],rtol=1e-8)
    print('Weekly calibration, 206 films, 42,673 observations and 37 latent weeks verified.')

def check_estimates():
    years = read(base/'blog_figures/movie_decay_by_year.json')
    peaks = read(base/'blog_figures/movie_peak_decay.json')
    pairs = read(base/'blog_figures/movie_sequels.json')
    rates = np.array([m[1:] for m in years['movies']])
    x = rates[:,0]
    top = np.array([m['peak'] for m in read(base/'movie_explorer/catalog.json')['movies']])
    assert round(float(top.max()/top.min()),2)==106.45
    log_peak = np.log2(top/top.min())
    centered = log_peak-log_peak.mean()
    with posterior_at(fit) as post:
        assert post.movie.values.tolist()==[m[0] for m in years['movies']]
        for i,key in enumerate(['rate','power_exponent']):
            draws = post[key].values.reshape(-1,206)
            assert draws.shape==(14000,206)
            y = np.median(draws,axis=0)
            np.testing.assert_allclose(y,rates[:,i+1],rtol=1e-12)
            slope,intercept = np.polyfit(x,y,1)
            np.testing.assert_allclose(slope,years[key]['slope'],rtol=1e-11)
            direction=(draws@(x-x.mean())) * (-1 if i==0 else 1)
            assert int((direction>0).sum())==[13999,14000][i]
            residual = draws-draws.mean(axis=1,keepdims=True)
            corr = (residual@centered)/(np.linalg.norm(residual,axis=1)*np.linalg.norm(centered))
            saved = peaks[key]['posterior_correlation']
            np.testing.assert_allclose(np.quantile(corr,[.05,.5,.95]),
                [saved[k] for k in ('lower_90','median','upper_90')],atol=1e-12)
            ends = slope*np.array([2004,2024])+intercept
            duration = np.log(2)/ends if i==0 else 4**(1/ends)-1
            np.testing.assert_array_equal(duration.round(2),[[1.24,2.30],[8.43,4.71]][i])
            example = np.median(y)+pairs['adjusted']['estimates'][i][1]
            assert round(100*np.mean(y<example))==[24,96][i]
            print(key, '2004/2024:',ends,'durations:',duration,'peak correlation:',saved['median'])
    assert len(pairs['pairs'])==25
    for mode,n in [('adjusted',19),('unadjusted',15)]:
        assert sum(p[mode][0]<0<p[mode][1] for p in pairs['pairs'])==n
    for model,count in [('k_bma',8),('k_bma_budget',32),('lambda_bma_budget',16)]:
        result = read(base/model/'results.json')
        weights = result['models']
        assert len(weights)==count
        for c in result['coefficients']:
            pip=sum(m['posterior_model_probability'] for m in weights if c['predictor'] in m['predictors'].split(' + '))
            np.testing.assert_allclose(pip,c['inclusion_probability'],atol=1e-12)
    print('56 candidate models and 25 pairs verified.')

def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,float):
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-9)
    else:
        assert a==b

def refits():
    for run in ['k_bma','k_bma_budget','lambda_bma_budget','original_sequel']:
        original = read(base/run/'results.json')
        new = read(Path('refits')/run/'results.json')
        if run=='original_sequel':
            for key in ['k','lambda']:
                for mode in ['adjusted','unadjusted']:
                    for name in ['coefficients','effect']:
                        compare(original['outcomes'][key][mode][name],new['outcomes'][key][mode][name])
        else:
            compare(original['coefficients'],new['coefficients'])
            for data in [original,new]:
                data['weights']={r['predictors']:r['posterior_model_probability'] for r in data['models']}
            compare(original['weights'],new['weights'])
        print('Matched refit:',run)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict',action='store_true')
    parser.add_argument('--refits',action='store_true')
    args=parser.parse_args()
    check_assets(args.strict)
    check_estimates()
    if args.refits:refits()
