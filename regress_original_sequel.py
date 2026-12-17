"""Paired robust regressions of first-sequel differences in lambda and k."""
import csv
import json
from pathlib import Path
import time

import numpy as np

from regress_k_bma import SCALES, digest, integrate_model, weighted_quantiles

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'refits/original_sequel'
CONTROLS = ['year', 'log2_peak', 'adjusted_imdb_rating', 'log10_budget']
# First film of a named series/reboot and its FIRST sequel. No later installments,
# prequels, crossovers, or replacement of an absent first sequel with a later one.
PAIRS = [
    ('The Incredibles (2004)', 'Incredibles 2 (2018)'),
    ('National Treasure (2004)', 'National Treasure: Book of Secrets (2007)'),
    ('Batman Begins (2005)', 'The Dark Knight (2008)'),
    ('Madagascar (2005)', 'Madagascar: Escape 2 Africa (2008)'),
    ('Cars (2006)', 'Cars 2 (2011)'),
    ('Casino Royale (2006)', 'Quantum of Solace (2008)'),
    ('Transformers (2007)', 'Transformers: Revenge of the Fallen (2009)'),
    ('Alvin and the Chipmunks (2007)', 'Alvin and the Chipmunks: The Squeakquel (2009)'),
    ('Iron Man (2008)', 'Iron Man 2 (2010)'),
    ('Twilight (2008)', 'The Twilight Saga: New Moon (2009)'),
    ('Avatar (2009)', 'Avatar: The Way of Water (2022)'),
    ('The Hangover (2009)', 'The Hangover Part II (2011)'),
    ('Sherlock Holmes (2009)', 'Sherlock Holmes: A Game of Shadows (2011)'),
    ('Despicable Me (2010)', 'Despicable Me 2 (2013)'),
    ('The Avengers (2012)', 'Avengers: Age of Ultron (2015)'),
    ('The Hunger Games (2012)', 'The Hunger Games: Catching Fire (2013)'),
    ('The Hobbit: An Unexpected Journey (2012)', 'The Hobbit: The Desolation of Smaug (2013)'),
    ('Frozen (2013)', 'Frozen II (2019)'),
    ('Guardians of the Galaxy (2014)', 'Guardians of the Galaxy Vol. 2 (2017)'),
    ('Inside Out (2015)', 'Inside Out 2 (2024)'),
    ('Deadpool (2016)', 'Deadpool 2 (2018)'),
    ('Sing (2016)', 'Sing 2 (2021)'),
    ('Wonder Woman (2017)', 'Wonder Woman 1984 (2020)'),
    ('Spider-Man: Homecoming (2017)', 'Spider-Man: Far from Home (2019)'),
    ('Black Panther (2018)', 'Black Panther: Wakanda Forever (2022)'),
    ('Sonic the Hedgehog (2020)', 'Sonic the Hedgehog 2 (2022)'),
]


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(values, weights):
    low, median, high = weighted_quantiles(values, weights)
    return dict(mean=float(weights @ values), median=median, lower_90=low,
                upper_90=high, probability_positive=float(weights[values > 0].sum()),
                probability_negative=float(weights[values < 0].sum()))


def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    from controls import joined
    sources = [ROOT/'private/controls.csv']
    rows = joined()
    by_name = {r['movie']:r for r in rows}
    selected_path = ROOT/'data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined/variables_by_year.csv'
    catalogue = json.loads((ROOT / 'movies_2004_2024.json').read_text())
    titles = {f'{title} ({row["year"]})' for row in catalogue for title in row['movies']}
    assert len(PAIRS) == len(set(PAIRS)) == 26
    assert all(a in titles and b in titles for a, b in PAIRS)
    assert len({title for pair in PAIRS for title in pair}) == 52
    pairs = []
    diffs = []
    for original, sequel in PAIRS:
        missing = [name for name in [original, sequel] if name not in by_name]
        pairs.append(dict(original=original, sequel=sequel,
                          included=not missing, exclusion='; '.join(missing)))
        if missing:
            continue
        a, b = by_name[original], by_name[sequel]
        row = dict(original=original, sequel=sequel)
        row.update({f'delta_{key}': float(b[key]) - float(a[key])
                    for key in ['lambda', 'k'] + CONTROLS})
        assert row['delta_year'] > 0
        diffs.append(row)
    assert len(diffs) == 25
    assert [p['sequel'] for p in pairs if not p['included']] == ['Sherlock Holmes: A Game of Shadows (2011)']
    write_csv('pairs.csv', pairs)
    write_csv('paired_differences.csv', diffs)
    selected_names = {name for row in diffs for name in [row['original'], row['sequel']]}
    write_csv('movie_inputs.csv', [row for row in rows if row['movie'] in selected_names])
    # Reuse the 206-movie SDs so coefficient priors retain their previous meaning.
    # Do NOT center pair differences: zero must mean identical covariates.
    sd = np.array([np.std([float(row[c]) for row in rows], ddof=1) for c in CONTROLS])
    raw = np.array([[row['delta_' + c] for c in CONTROLS] for row in diffs])
    x = raw / sd
    design = np.column_stack([np.ones(len(x)), x])
    assert np.linalg.matrix_rank(design) == 5
    coefficients = []
    results = {}
    for outcome in ['lambda', 'k']:
        y = np.array([row['delta_' + outcome] for row in diffs])
        results[outcome] = {}
        for adjusted in [False, True]:
            name = 'adjusted' if adjusted else 'unadjusted'
            fit = integrate_model(y, x, [adjusted] * len(CONTROLS), 15, 8)
            samples, weights = fit['points'], fit['weights']
            effect = summarize(samples[:, 0], weights)
            coefs = [dict(outcome=outcome, model=name, predictor='sequel', **effect)]
            if adjusted:
                coefs += [dict(outcome=outcome, model=name, predictor=c,
                               **summarize(samples[:, j + 1] / sd[j], weights))
                          for j, c in enumerate(CONTROLS)]
            coefficients += coefs
            sensitivity = []
            for scale in SCALES:
                logw = fit['model'].logtarget(samples, scale) - fit['model'].logtarget(samples)
                w = weights * np.exp(logw - logw.max())
                w /= w.sum()
                sensitivity.append(dict(control_prior_sd=scale, importance_ess=float(1 / (w @ w)),
                                        **summarize(samples[:, 0], w)))
            replicate = []
            block = 2**15
            for j in range(8):
                w = weights[j * block:(j + 1) * block].copy()
                w /= w.sum()
                replicate.append(summarize(samples[j * block:(j + 1) * block, 0], w))
            numerical_check = dict(
                effect_mean_range=np.ptp([r['mean'] for r in replicate]).item(),
                effect_lower_90_range=np.ptp([r['lower_90'] for r in replicate]).item(),
                effect_upper_90_range=np.ptp([r['upper_90'] for r in replicate]).item(),
                probability_positive_range=np.ptp([r['probability_positive'] for r in replicate]).item())
            assert max(numerical_check.values()) < .01, numerical_check
            results[outcome][name] = dict(effect=effect, coefficients=coefs,
                validation={**fit['validation'], **numerical_check},
                control_prior_sensitivity=sensitivity,
                residual_scale=summarize(np.exp(samples[:, -1]), weights))
            print(json.dumps(dict(outcome=outcome, model=name, **effect,
                                  validation=results[outcome][name]['validation'])), flush=True)
    write_csv('coefficients.csv', coefficients)
    result = dict(pairs=25, movies=50, controls=CONTROLS, k_controls_lambda=False,
        difference_direction='first sequel minus original', outcomes=results,
        covariate_sd_from_all_206_movies=dict(zip(CONTROLS, sd.tolist())),
        priors=dict(sequel_difference='Normal(0, 1)',
                    controls='Normal(0, 0.25) per full-cohort predictor SD',
                    residual_scale='HalfNormal(0.25)', residual_distribution='StudentT(nu=4)'),
        year_gap=dict(min=float(raw[:, 0].min()), max=float(raw[:, 0].max()),
                      median=float(np.median(raw[:, 0]))),
        sources={str(p.relative_to(ROOT)): digest(p) for p in sources + [selected_path, ROOT / 'movies_2004_2024.json']},
        interpretation='Conditional association in selected high-grossing original/first-sequel pairs. '
        'First-stage posterior medians, linked peaks, ratings and budgets are treated as fixed. '
        'No propagation of their uncertainty. Not a causal sequel effect; peak, rating and budget can be mediators. '
        'Year-adjusted sequel effect extrapolates to a zero release-year gap.',
        computation='Existing validated Student-t regression importance integration; '
        '8 independent scrambled Sobol sets of 32768 points per fit. All controls forced in; no BMA.',
        elapsed_seconds=time.monotonic() - started)
    (OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
if __name__ == '__main__':
    main()
