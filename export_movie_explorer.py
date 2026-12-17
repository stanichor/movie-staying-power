"""Export the accepted fixed-c movie fit for the blog's curve explorer.

Pointwise posterior medians and 90% equal-tailed baseline intervals match the
saved fit figures. No refitting, imputed observations or extrapolation.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from shutil import copy2

import numpy as np
from draws import posterior_at

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1'
OUT = ROOT/'data/modeling/movie_explorer'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576), b''):
            result.update(block)
    return result.hexdigest()


def rounded(values):
    return [float(f'{v:.8g}') for v in values]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')


def fallback(catalog):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    entry = next(row for row in catalog['movies'] if row['title']=='Frozen (2013)')
    data = json.loads((OUT/entry['file']).read_text())
    weeks = np.arange(data['first_week'], data['first_week']+len(data['observed']))
    exponential = np.array(data['exponential']); power = np.array(data['power_law'])
    observed = np.array([np.nan if value is None else value for value in data['observed']])
    total = np.array(data['total'])
    with plt.rc_context({'font.family':'DejaVu Sans', 'font.size':12,
                         'axes.spines.top':False, 'axes.spines.right':False}):
        fig, ax = plt.subplots(figsize=(10,6), layout='constrained')
        ax.plot(weeks, total, lw=2.3, color='#216b94', label='Fitted total')
        ax.plot(weeks, exponential, lw=1.6, ls='--', color='#216b94', label='Exponential')
        ax.plot(weeks, power, lw=1.6, ls=':', color='#216b94', label='Power law')
        ax.set(xlabel='Weeks since peak interest', ylabel='Interest (own peak = 100)',
               xlim=(0, weeks[-1]), ylim=(0, total.max()*1.08))
        ax.set_title('Frozen (2013)', loc='left', fontsize=19, weight='bold')
        ax.grid(color='#e3e8eb'); ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=3, loc='upper right', fontsize=10)
        fig.get_layout_engine().set(rect=(0, .055, 1, .945))
        fig.text(.02, .018, 'Source: Google Trends · U.S. web searches', fontsize=9, color='#58646D')
        fig.text(.98, .018, 'stanichor.net · Dec 2026', ha='right', fontsize=9, color='#58646D')
        target = ROOT/'images/movie_explorer/frozen.png'; target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=160, facecolor='white'); plt.close(fig)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, help='Also copy public assets to this Jekyll checkout')
    args = parser.parse_args()
    selected = json.loads((BASE/'selected_run.json').read_text())
    fit = BASE/selected['attempt']
    record = json.loads((fit/'run.json').read_text())
    summary = json.loads((fit/'summary.json').read_text())
    assert record['diagnostics']['passes_basic_checks']
    assert selected['posterior_sha256'] == record['posterior_sha256']
    sources = {str(p.relative_to(ROOT)):digest(p) for p in
               [BASE/'selected_run.json', fit/'run.json', fit/'summary.json', fit/'weekly_posterior.csv', *fit.glob('*.npz')]}
    grouped = defaultdict(list)
    with (fit/'weekly_posterior.csv').open() as stream:
        for row in csv.DictReader(stream):
            grouped[row['movie']].append(row)
    catalog = {'version':2, 'movies':[], 'curve_statistic':'posterior median',
               'reference':'Frozen (2013)', 'time_axis':'weeks since recorded peak',
               'units':'recorded movie peak = 100', 'posterior_draws':14000,
               'curve_posterior_draws':summary['curve_posterior_draws']}
    manifest = {'sources':sources, 'movies':{}, 'fit_performed':False,
                'curve_statistic':'Pointwise posterior medians, using the same evenly spaced joint draws as the saved fit figures. Median components need not sum to median total.',
                'interval':'Pointwise 5th and 95th posterior percentiles of the baseline, not a predictive interval or simultaneous band; excludes Google sampling/linking uncertainty.',
                'parameter_statistic':'Medians and 5th/95th percentiles over all 14,000 retained joint draws. Half-life computed per draw before summarizing.',
                'missing_values':'Null observed values remain unobserved; fitted baselines are available at those weeks.',
                'range':'Only retained fitted calendar weeks; no pre-release data or extrapolated extensions.',
                'shared_scale':'Multiply own-peak values by the original linked weekly peak / 100; Frozen peak = 100.'}
    assert len(summary['movies']) == len(grouped) == 206
    with posterior_at(fit) as posterior:
        assert set(posterior.movie.values.tolist()) == set(grouped)
        count = int(posterior.sizes['chain']*posterior.sizes['draw'])
        assert count == catalog['posterior_draws']
        selected_draws = np.linspace(0, count-1, summary['curve_posterior_draws'], dtype=int)
        for index, info in enumerate(summary['movies']):
            title = info['movie']
            rows = grouped[title]
            weeks = np.array([int(row['weeks_after_peak']) for row in rows])
            np.testing.assert_array_equal(weeks, np.arange(weeks[0], weeks[0]+len(rows)))
            assert len(rows) == info['calendar_weeks']
            p = posterior.sel(movie=title)
            arrays = {key:np.asarray(p[key].transpose('chain','draw')).ravel() for key in
                      ['rate','power_exponent','weight','log_level']}
            parameter_values = {'rate':arrays['rate'], 'power_exponent':arrays['power_exponent'],
                                'weight':arrays['weight'], 'half_life':np.log(2)/arrays['rate']}
            parameters = {name:dict(zip(['lower_90','median','upper_90'], rounded(np.quantile(values,[.05,.5,.95]))))
                          for name,values in parameter_values.items()}
            for name, original in [('half_life','exp_half_life'),('power_exponent','power_exponent'),('weight','weight')]:
                np.testing.assert_allclose(list(parameters[name].values()),
                    [info['parameters'][original][key] for key in ['lower_90','median','upper_90']], rtol=1e-7)
            rate, power, weight, level = [arrays[key][selected_draws,None] for key in
                                         ['rate','power_exponent','weight','log_level']]
            assert np.all(rate > 0) and np.all(power > 0) and np.all((weight > 0) & (weight < 1))
            log_exp = np.log(weight)
            log_power = np.log1p(-weight)
            reference = np.logaddexp(log_exp-rate*129, log_power-power*np.log(130))
            exp_draws = np.exp(level-reference+log_exp-rate*weeks)
            power_draws = np.exp(level-reference+log_power-power*np.log1p(weeks))
            exponential = np.median(exp_draws, axis=0)
            power_law = np.median(power_draws, axis=0)
            lower, total, upper = np.quantile(exp_draws+power_draws,[.05,.5,.95],axis=0)
            for values,key in [(lower,'baseline_lower_90'),(total,'baseline_median'),(upper,'baseline_upper_90')]:
                np.testing.assert_allclose(values,[float(row[key]) for row in rows],rtol=1e-11)
            assert np.isfinite(total).all()
            assert np.all(np.diff(total) <= 1e-10)
            # Independently evaluate the model formula at the first, middle and final week.
            for j in [0, len(rows)//2, len(rows)-1]:
                direct = np.exp(level[:,0])*(weight[:,0]*np.exp(-rate[:,0]*weeks[j])+
                    (1-weight[:,0])*np.power(1.+weeks[j], -power[:,0]))/(
                    weight[:,0]*np.exp(-rate[:,0]*129)+(1-weight[:,0])*np.power(130., -power[:,0]))
                np.testing.assert_allclose(np.quantile(direct,[.05,.5,.95]),[lower[j],total[j],upper[j]], rtol=1e-11)
            observed = [float(row['interest_own_peak_100']) if row['observed_positive']=='True' else None for row in rows]
            assert sum(x is None for x in observed) == info['missing_weeks']
            identifier = f'movie-{index+1:03d}'
            data = {'version':2, 'id':identifier, 'title':title, 'peak_date':info['peak_week'],
                    'first_week':int(weeks[0]), 'observed':[None if x is None else float(f'{x:.8g}') for x in observed],
                    'exponential':rounded(exponential), 'power_law':rounded(power_law),
                    'total':rounded(total), 'lower_90':rounded(lower), 'upper_90':rounded(upper),
                    'parameters':parameters}
            entry = {'id':identifier, 'title':title, 'file':f'movies/{identifier}.json',
                     'peak':info['normalization_linked_peak'], 'peak_date':info['peak_week'],
                     'first_week':int(weeks[0]), 'last_week':int(weeks[-1])}
            write_json(OUT/entry['file'], data)
            catalog['movies'].append(entry)
            manifest['movies'][identifier] = {'title':title, 'weeks':len(rows),
                'observed':len(rows)-info['missing_weeks'], 'missing':info['missing_weeks'],
                'sha256':digest(OUT/entry['file'])}
    catalog['movies'].sort(key=lambda row:row['title'].casefold())
    assert sum(row['observed'] for row in manifest['movies'].values()) == 42673
    assert sum(row['missing'] for row in manifest['movies'].values()) == 37
    assert next(row['peak'] for row in catalog['movies'] if row['title']=='Frozen (2013)') == 100
    write_json(OUT/'catalog.json', catalog)
    image = fallback(catalog)
    manifest['fallback_image'] = {'file':str(image.relative_to(ROOT)), 'sha256':digest(image)}
    manifest['catalog_sha256'] = digest(OUT/'catalog.json')
    manifest['script_sha256'] = digest(Path(__file__))
    write_json(OUT/'manifest.json', manifest)
    if args.site:
        destination = args.site/'assets/data/movie-staying-power'
        for entry in catalog['movies']:
            target = destination/entry['file']; target.parent.mkdir(parents=True, exist_ok=True)
            copy2(OUT/entry['file'], target)
        copy2(OUT/'catalog.json', destination/'catalog.json')
        image_target = args.site/'assets/images/movie-staying-power/frozen-explorer.png'
        image_target.parent.mkdir(parents=True, exist_ok=True)
        copy2(image, image_target)
    print(json.dumps({'movies':len(catalog['movies']), 'observations':42673, 'missing':37,
                      'posterior_draws':count, 'output':str(OUT), 'site':str(args.site) if args.site else None}))


if __name__=='__main__':
    main()
